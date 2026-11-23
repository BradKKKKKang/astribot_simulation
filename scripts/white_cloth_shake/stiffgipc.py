"""One-way MJWarp fingertip coupling to the native StiffGIPC shell solver."""

from dataclasses import dataclass
from importlib.resources import files
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import newton
import numpy as np
from isaaclab_newton.physics.newton_manager import NewtonManager
from newton._src.solvers.coupled.interface import CouplingInterface
from newton.solvers import SolverBase
from scipy.spatial.transform import Rotation
from stiff_physics.engine import Config, Engine

from .prepare import FINGERS


class StiffGIPCTowelManager(NewtonManager):
    @classmethod
    def _create_solver(cls, model, solver_cfg):
        return StiffTowel(model, solver_cfg.material)


def pose_matrix(pose):
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    transform[:3, 3] = pose[:3]
    return transform


def apply_pose(matrix, vertices):
    return vertices @ matrix[:3, :3].T + matrix[:3, 3]


@dataclass
class JawDrive:
    link: int
    driver: int
    collider: int
    joint: int
    inverse_initial_pose: np.ndarray


class StiffTowel(SolverBase, CouplingInterface):
    def __init__(self, model, material):
        super().__init__(model)
        if (
            not self.device.is_cuda
            or model.world_count > 1
            or not model.tri_count
            or model.tet_count
        ):
            raise ValueError(
                "The StiffGIPC towel demo requires one CUDA world with a triangular shell"
            )
        self.material = material
        self.engine = None

    def initialize(self, state, dt):
        m = self.material
        self.dt = dt
        self.max_jaw_error = 0.0
        model = self.model
        poses = state.body_q.numpy()
        shapes = model.shape_transform.numpy()
        scales = model.shape_scale.numpy()
        body_ids = model.shape_body.numpy()
        types = model.shape_type.numpy()
        flags = model.shape_flags.numpy()
        mu = model.shape_material_mu.numpy()
        (table,) = [
            i for i, label in enumerate(model.shape_label) if label.endswith("/TabletopContact")
        ]
        table_pose = pose_matrix(poses[body_ids[table]]) @ pose_matrix(shapes[table])
        if types[table] != newton.GeoType.BOX or not np.allclose(
            table_pose[:3, :3], np.eye(3), atol=1e-6
        ):
            raise ValueError("The towel benchmark requires a horizontal axis-aligned tabletop")
        self.table_xy = table_pose[:2, 3]
        self.half_extents = scales[table, :2]
        self.table_margin = float("inf")
        self.parameters = dict(
            dt=dt,
            cuda_device=self.device.ordinal,
            gravity=model.gravity.numpy()[0].tolist(),
            ground_normal=(0, 0, 1),
            ground_offset=float(table_pose[2, 3] + scales[table, 2]),
            gd_friction_rate=float(np.sqrt(mu[table] * m["friction"])),
            absolute_dhat=m["contact_offset_m"],
            friction_rate=m["friction"],
            cloth_young_modulus=m["youngs_modulus_pa"],
            bend_young_modulus=m["bend_stiffness_pa"],
            poisson_rate=m["poissons_ratio"],
            semi_implicit_enabled=True,
            semi_implicit_beta_tol=0.05,
            newton_tol=0.05,
            cloth_density=m["areal_density_kg_m2"] / m["thickness_m"],
            cloth_thickness=m["thickness_m"],
        )
        # The native loader caches METIS permutations by mesh number and vertex count.
        # Keep each scene's cache private, with the wheel's original ABD settings.
        self.asset_cache = TemporaryDirectory(prefix="stiffgipc-towel-")
        assets = Path(self.asset_cache.name)
        (assets / "scene").symlink_to(
            files("stiff_physics").joinpath("data", "scene"), target_is_directory=True
        )
        engine = self.engine = Engine(Config(assets_dir=str(assets) + "/", **self.parameters))
        engine.native.set_log_level(0)
        self.drives = []
        for i, body in enumerate(body_ids):
            if not flags[i] & int(newton.ShapeFlags.COLLIDE_PARTICLES):
                continue
            kind = newton.GeoType(int(types[i]))
            if body < 0 or i == table:
                continue  # The native plane represents the tabletop within its measured footprint.
            name = model.body_label[body].rsplit("/", 1)[-1]
            if kind not in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH) or name not in FINGERS:
                raise ValueError(f"Unexpected towel proxy {name} ({kind.name})")
            mesh = model.shape_source[i]
            vertices = np.asarray(mesh.vertices) * scales[i]
            faces = np.asarray(mesh.indices).reshape(-1, 3)
            link = pose_matrix(poses[body])
            world = apply_pose(link @ pose_matrix(shapes[i]), vertices)
            collider = engine.abd_body_count
            engine.load_mesh_from_data(world, faces, dimensions=2, body_type="ABD")
            engine.set_body_friction(collider, float(mu[i]))
            # A collision-free fixed driver pulls a dynamic jaw through a weld. IPC
            # sees the jaw displacement during line search and in the friction solve.
            anchor = world.mean(axis=0)
            driver = engine.abd_body_count
            tetra = np.array([[0, 0, 0], [0.002, 0, 0], [0, 0.002, 0], [0, 0, 0.002]])
            boundary = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]
            engine.load_mesh_from_data(
                tetra + anchor, boundary, dimensions=2, body_type="ABD", boundary_type="Fixed"
            )
            joint = engine.add_fixed_joint(driver, collider, anchor, [1, 0, 0], [0, 1, 0])
            self.drives.append(JawDrive(int(body), driver, collider, joint, np.linalg.inv(link)))
        if len(self.drives) != 2:
            raise ValueError(f"Expected two jaw meshes and one tabletop, got {model.shape_label}")
        # Only cloth-rigid and cloth self-contact belong to the destination solve.
        rigid_count = engine.abd_body_count
        for a, b in combinations(range(rigid_count), 2):
            engine.add_collision_exclusion(a, b)
        for jaw in self.drives:
            engine.add_collision_exclusion(jaw.driver, rigid_count)
            engine.add_ground_collision_skip(jaw.driver)
        rest = model.particle_q.numpy()
        engine.load_mesh_from_data(rest, model.tri_indices.numpy(), dimensions=2)
        engine.finalize()
        self.cloth = engine.get_fem_body(0)
        # The wheel rounds in-memory shell rest coordinates to about 1 micrometre.
        if not np.allclose(self.cloth.get_vertices(), rest, atol=1e-6, rtol=0):
            raise ValueError("StiffGIPC changed the input towel vertex order or rest pose")
        self.driver_ids = [jaw.driver for jaw in self.drives]
        self.jaw_ids = [jaw.collider for jaw in self.drives]
        self.driver_rest = engine.get_abd_body_transforms(self.driver_ids)
        self.jaw_rest = engine.get_abd_body_transforms(self.jaw_ids)
        for jaw in self.drives:
            engine.native.set_body_apply_gravity(jaw.collider, False)
            engine.native.set_fixed_joint_strength(jaw.joint, 1e4)

        points = state.particle_q.numpy()
        self.engine.teleport_fem_vertices(points, state.particle_qd.numpy())
        if not np.array_equal(self.cloth.get_vertices(), points):
            raise ValueError("StiffGIPC did not accept the Isaac Lab cloth state in input order")
        self.engine.reset_transient_contact_state()

    def reset(self, state, world_mask=None, flags=None):
        if self.engine is not None and (world_mask is None or world_mask.numpy().any()):
            self.engine = self.cloth = None

    def coupling_rewind_proxy_body(self, *args, **kwargs):
        pass  # The staggered source already supplies the measured end pose.

    def coupling_harvest_proxy_wrenches(self, *args, **kwargs):
        pass  # The benchmark uses one-way coupling.

    def step(self, state_in, state_out, control, contacts, dt):
        if self.engine is None:
            self.initialize(state_in, dt)
        elif dt != self.dt:
            raise ValueError("StiffGIPC requires a fixed physics timestep")
        poses = state_in.body_q.numpy()
        targets = self.driver_rest.copy()
        goal_centres = []
        for i, jaw in enumerate(self.drives):
            delta = pose_matrix(poses[jaw.link]) @ jaw.inverse_initial_pose
            # StiffGIPC's affine basis occupies rows; its translation is the COM.
            targets[i, :3, :3] = delta[:3, :3].T
            targets[i, :3, 3] = apply_pose(delta, self.driver_rest[i, :3, 3])
            goal_centres.append(apply_pose(delta, self.jaw_rest[i, :3, 3]))
        self.engine.teleport_abd_bodies(self.driver_ids, targets)
        self.engine.step()
        centres = self.engine.get_abd_body_transforms(self.jaw_ids)[:, :3, 3]
        self.max_jaw_error = max(
            self.max_jaw_error, float(np.linalg.norm(centres - goal_centres, axis=1).max())
        )
        state_out.assign(state_in)
        points = self.cloth.get_vertices().astype(np.float32)
        margin = float((self.half_extents - np.abs(points[:, :2] - self.table_xy)).min())
        self.table_margin = min(self.table_margin, margin)
        if not np.isfinite(margin) or margin < self.parameters["absolute_dhat"]:
            raise ValueError("Towel left the valid footprint of the tabletop contact plane")
        state_out.particle_q.assign(points)
        state_out.particle_qd.assign(self.cloth.get_vertex_velocities().astype(np.float32))
