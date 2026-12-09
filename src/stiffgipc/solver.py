"""One-way MJWarp fingertip coupling to the native StiffGIPC shell solver."""

from contextlib import chdir
from dataclasses import dataclass
from importlib.resources import files
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import newton
import numpy as np
import warp as wp
from isaaclab_newton.physics.newton_manager import NewtonManager
from newton._src.solvers.coupled.interface import CouplingInterface
from newton.solvers import SolverBase
from scipy.spatial.transform import Rotation
from stiff_physics.engine import Config, Engine
import src.stiffgipc as runtime

from .material import (
    configure_native_runtime,
    load_table,
    mesh_load_lock,
    native_material,
    opposing_body_mu,
)


@wp.kernel
def _copy_shell_positions(vertices: wp.array(dtype=wp.vec3d), indices: wp.array(dtype=int),
                          positions: wp.array(dtype=wp.vec3), table_inverse: wp.transform, half_size: wp.vec2,
                          min_margin: wp.array(dtype=float)):
    i = wp.tid()
    p = wp.vec3(vertices[indices[i]])
    positions[i] = p
    local = wp.transform_point(table_inverse, p)
    margin = wp.min(half_size[0] - wp.abs(local[0]), half_size[1] - wp.abs(local[1]))
    if not wp.isfinite(p):
        margin = -wp.inf
    wp.atomic_min(min_margin, 0, margin)


class StiffGIPCManager(NewtonManager):
    @classmethod
    def _create_solver(cls, model, solver_cfg):
        return StiffGIPCTowelSolver(model, solver_cfg.material, solver_cfg.profile,
                                    solver_cfg.pad_names, solver_cfg.support_suffix, solver_cfg.support_orientation_wxyz)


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


class StiffGIPCTowelSolver(SolverBase, CouplingInterface):
    def __init__(self, model, material, profile, pad_names, support_suffix, support_orientation_wxyz=None):
        super().__init__(model)
        if (
            not self.device.is_cuda
            or model.world_count > 1
            or not model.tri_count
            or model.tet_count
        ):
            raise ValueError(
                "StiffGIPC requires one CUDA world with a triangular shell"
            )
        self.material = material
        self.profile = profile
        self.pad_names = pad_names
        self.support_suffix = support_suffix
        self.support_orientation_wxyz = support_orientation_wxyz
        self.engine = None
        self.measure_jaw_error = True

    def initialize(self, state, dt):
        m = self.material
        self.source_dt = dt
        self.stride = round(self.profile["dt"] / dt)
        if self.stride < 1 or not np.isclose(self.stride * dt, self.profile["dt"], atol=1e-10, rtol=1e-6):
            raise ValueError("StiffGIPC dt must be a positive integer multiple of the source timestep")
        self.phase_step = 0
        self.iterations = []
        self.cap_hits = 0
        self.max_jaw_error = 0.0
        model = self.model
        poses = state.body_q.numpy()
        shapes = model.shape_transform.numpy()
        scales = model.shape_scale.numpy()
        body_ids = model.shape_body.numpy()
        types = model.shape_type.numpy()
        flags = model.shape_flags.numpy()
        (table,) = [
            i for i, label in enumerate(model.shape_label) if label.endswith(self.support_suffix)
        ]
        table_pose = pose_matrix(shapes[table])
        if body_ids[table] >= 0:
            table_pose = pose_matrix(poses[body_ids[table]]) @ table_pose
        if types[table] == newton.GeoType.BOX:
            half = scales[table]
        elif types[table] in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH):
            # The baked Supports mesh excludes the legs and trim. Its local
            # bounding box retains the panel thickness and full collision extent.
            points = np.asarray(model.shape_source[table].vertices) * scales[table]
            if self.support_orientation_wxyz is not None:
                # An asset can bake the panel rotation into its vertex coordinates.
                # Measure the scaled collision mesh along the calibrated surface axes.
                axes = Rotation.from_quat(self.support_orientation_wxyz, scalar_first=True).as_matrix()
                points = points @ table_pose[:3, :3].T @ axes
                table_pose[:3, :3] = axes
            low, high = points.min(0), points.max(0)
            half = (high - low) / 2
            table_pose[:3, 3] = apply_pose(table_pose, (low + high) / 2)
        else:
            raise ValueError("Unsupported tabletop collision geometry")
        self.table_pose = table_pose
        self.table_half = half
        inv = np.linalg.inv(table_pose)
        self.table_inverse = wp.transform(inv[:3, 3], Rotation.from_matrix(inv[:3, :3]).as_quat())
        self.half_extents = wp.vec2(half[:2])
        self.min_table_margin = wp.array([np.inf], dtype=float, device=self.device)
        self.parameters = dict(
            **native_material(self.profile, m),
            cuda_device=self.device.ordinal,
            gravity=model.gravity.numpy()[0].tolist(),
            ground_normal=(0, 0, 1),
            ground_offset=0.,
        )
        # The native loader caches METIS permutations by mesh number and vertex count.
        # Keep each scene's cache private, with the wheel's original ABD settings.
        self.asset_cache = TemporaryDirectory(prefix="stiffgipc-towel-")
        assets = Path(self.asset_cache.name)
        (assets / "scene").symlink_to(
            files("stiff_physics").joinpath("data", "scene"), target_is_directory=True
        )
        configure_native_runtime()
        config = Config(assets_dir=str(assets) + "/", **self.parameters)
        self.newton_cap = config.native.newton_iter_cap
        engine = self.engine = Engine(config)
        engine.native.set_log_level(0)
        rest = model.particle_q.numpy()
        with mesh_load_lock():
            self.drives = []
            found = []
            for i, body in enumerate(body_ids):
                if not flags[i] & int(newton.ShapeFlags.COLLIDE_PARTICLES):
                    continue
                kind = newton.GeoType(int(types[i]))
                if body < 0 or i == table:
                    continue
                name = model.body_label[body].rsplit("/", 1)[-1]
                if name not in self.pad_names:
                    continue
                found.append(name)
                if kind not in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH):
                    raise ValueError(f"Unexpected towel proxy {name} ({kind.name})")
                mesh = model.shape_source[i]
                vertices = np.asarray(mesh.vertices) * scales[i]
                faces = np.asarray(mesh.indices).reshape(-1, 3)
                link = pose_matrix(poses[body])
                world = apply_pose(link @ pose_matrix(shapes[i]), vertices)
                collider = engine.abd_body_count
                engine.load_mesh_from_data(world, faces, dimensions=2, body_type="ABD")
                engine.set_body_friction(collider, opposing_body_mu(self.profile["cloth_pad_mu"], self.profile["cloth_cloth_mu"]))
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
            if sorted(found) != sorted(self.pad_names):
                raise ValueError(f"Expected one mesh per fingertip {self.pad_names}, got {found}")
            # Only cloth-rigid and cloth self-contact belong to the destination solve.
            rigid_count = engine.abd_body_count
            for a, b in combinations(range(rigid_count), 2):
                engine.add_collision_exclusion(a, b)
            table_id = load_table(engine, table_pose[:3, 3], half, self.profile, table_pose[:3, :3])
            for jaw in self.drives:
                engine.add_collision_exclusion(jaw.collider, table_id)
                engine.add_collision_exclusion(jaw.driver, table_id)
                engine.add_collision_exclusion(jaw.driver, table_id + 1)
                engine.add_ground_collision_skip(jaw.driver)
            engine.load_mesh_from_data(rest, model.tri_indices.numpy(), dimensions=2)
            engine.finalize()
        self.cloth = engine.get_fem_body(0)
        # The wheel rounds in-memory shell rest coordinates to about 1 micrometre.
        native_rest = self.cloth.get_vertices()
        if not np.allclose(native_rest, rest, atol=1e-6, rtol=0):
            raise ValueError("StiffGIPC changed the input towel vertex order or rest pose")
        # The raw buffer includes the ABDs and stores FEM vertices in METIS
        # order. Match the unique rest vertices before applying the initial pose.
        offset = self.cloth.vertex_offset
        raw_rest = self._vertex_buffer()[offset:offset + len(rest)].numpy()
        native_order = np.lexsort(raw_rest.T)
        input_order = np.lexsort(native_rest.T)
        if (len(np.unique(native_rest, axis=0)) != len(rest)
                or not np.array_equal(raw_rest[native_order], native_rest[input_order])):
            raise ValueError("Cannot map native device vertices to the prepared towel topology")
        indices = np.empty(len(rest), dtype=np.int32)
        indices[input_order] = offset + native_order
        self.vertex_indices = wp.array(indices, device=self.device)
        self.driver_ids = [jaw.driver for jaw in self.drives]
        self.jaw_ids = [jaw.collider for jaw in self.drives]
        self.driver_rest = engine.get_abd_body_transforms(self.driver_ids)
        self.jaw_rest = engine.get_abd_body_transforms(self.jaw_ids)
        for jaw in self.drives:
            engine.native.set_body_apply_gravity(jaw.collider, False)
            engine.native.set_fixed_joint_strength(jaw.joint, self.profile.get("jaw_weld_strength", 1e4))

        points = state.particle_q.numpy()
        self.engine.teleport_fem_vertices(points, state.particle_qd.numpy())
        if not np.array_equal(self.cloth.get_vertices(), points):
            raise ValueError("StiffGIPC did not accept the Isaac Lab cloth state in input order")
        self.engine.reset_transient_contact_state()
        self.initial_native_frames = engine.native.get_total_frames_done()
        self.previous_iterations = engine.native.get_total_newton_iters()

    def _vertex_buffer(self):
        return wp.array(ptr=self.engine.get_vertices_device_ptr(), dtype=wp.vec3d,
                        shape=self.engine.vertex_count, device=self.device)

    @property
    def table_margin(self):
        margin = float(self.min_table_margin.numpy()[0])
        if not np.isfinite(margin):
            raise ValueError("Nonfinite StiffGIPC towel vertex")
        return margin

    def reset(self, state, world_mask=None, flags=None):
        if world_mask is None or world_mask.numpy().any():
            self.engine = self.cloth = None
            if getattr(self, "asset_cache", None) is not None:
                self.asset_cache.cleanup()
                self.asset_cache = None

    def coupling_rewind_proxy_body(self, *args, **kwargs):
        pass  # The staggered source already supplies the measured end pose.

    def coupling_harvest_proxy_wrenches(self, *args, **kwargs):
        pass  # The benchmark uses one-way coupling.

    def step(self, state_in, state_out, control, contacts, dt):
        if self.engine is None:
            self.initialize(state_in, dt)
        elif dt != self.source_dt:
            raise ValueError("StiffGIPC requires a fixed physics timestep")
        self.phase_step = (self.phase_step + 1) % self.stride
        if self.phase_step:
            state_out.assign(state_in)
            return
        poses = state_in.body_q.numpy()
        targets = self.driver_rest.copy()
        goal_centres = []
        for i, jaw in enumerate(self.drives):
            delta = pose_matrix(poses[jaw.link]) @ jaw.inverse_initial_pose
            # StiffGIPC's affine basis occupies rows; its translation is the COM.
            targets[i, :3, :3] = delta[:3, :3].T
            targets[i, :3, 3] = apply_pose(delta, self.driver_rest[i, :3, 3])
            if self.measure_jaw_error:
                goal_centres.append(apply_pose(delta, self.jaw_rest[i, :3, 3]))
        self.engine.teleport_abd_bodies(self.driver_ids, targets)
        # The native wheel opens timeCost.txt relative to cwd during the synchronous step.
        if runtime.managed_workdir is not None:
            self.engine.step()
        else:
            with chdir(self.asset_cache.name):
                self.engine.step()
        total = self.engine.native.get_total_newton_iters()
        self.iterations.append(total - self.previous_iterations)
        self.cap_hits += int(self.iterations[-1] >= self.newton_cap)
        self.previous_iterations = total
        if self.measure_jaw_error:
            centres = self.engine.get_abd_body_transforms(self.jaw_ids)[:, :3, 3]
            self.max_jaw_error = max(
                self.max_jaw_error, float(np.linalg.norm(centres - goal_centres, axis=1).max())
            )
        state_out.assign(state_in)
        # The pinned wheel only exposes a host getter for velocities. Reading
        # them also completes the native step before Warp consumes its buffer.
        state_out.particle_qd.assign(self.cloth.get_vertex_velocities().astype(np.float32))
        wp.launch(_copy_shell_positions, dim=len(self.vertex_indices), device=self.device,
                  inputs=[self._vertex_buffer(), self.vertex_indices, state_out.particle_q,
                          self.table_inverse, self.half_extents, self.min_table_margin])
