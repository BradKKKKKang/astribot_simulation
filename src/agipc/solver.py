"""Newton cloth solver using in-solve algebraic coarsening and fine IPC contact."""

import cupy as cp
import numpy as np
import newton
import warp as wp
from cupyx.scipy import sparse
from newton.solvers import SolverBase
from newton._src.solvers.coupled.interface import CouplingInterface
from scipy.spatial.transform import Rotation

from .coarsen import direction, locality_order, prolongation
from .contact import SurfaceContact
from .energy import ClothEnergy, lagged_friction


def geometry(model, cloth_faces):
    """Rigid collision surfaces in link-local coordinates and cloth connectivity."""
    G, M = newton.GeoType, newton.Mesh
    n = model.particle_count
    faces, coords, bodies = [cloth_faces], [], []
    planes = []
    worlds = [model.particle_world.numpy()]
    types, flags, body_ids, scales, transforms, shape_worlds = (
        getattr(model, k).numpy()
        for k in (
            "shape_type",
            "shape_flags",
            "shape_body",
            "shape_scale",
            "shape_transform",
            "shape_world",
        )
    )
    for i, kind in enumerate(types):
        if not flags[i] & int(newton.ShapeFlags.COLLIDE_PARTICLES):
            continue
        scale = scales[i]
        opts = dict(compute_inertia=False, compute_normals=False, compute_uvs=False)
        kind = G(int(kind))
        if kind == G.PLANE:
            if min(scale[:2]) <= 0:
                # Three link-local anchors describe an infinite plane. Its
                # contact stencil projects each cloth vertex analytically.
                anchors = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
                pose = transforms[i]
                coords.append(Rotation.from_quat(pose[3:]).apply(anchors) + pose[:3])
                planes.append((n, n + 1, n + 2))
                n += 3
                bodies.extend([body_ids[i]] * 3)
                worlds.append(np.full(3, shape_worlds[i], dtype="i"))
                continue
            vertices = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * scale * 0.5
            indices = np.array([[0, 1, 2], [0, 2, 3]])
        elif kind in (G.MESH, G.CONVEX_MESH):
            mesh = model.shape_source[i]
            vertices = np.asarray(mesh.vertices, dtype=float) * scale
            indices = np.asarray(mesh.indices).reshape(-1, 3)
        else:
            if kind == G.BOX:
                mesh = M.create_box(*scale, duplicate_vertices=False, **opts)
            elif kind == G.SPHERE:
                mesh = M.create_sphere(scale[0], num_latitudes=12, num_longitudes=24, **opts)
            elif kind == G.ELLIPSOID:
                mesh = M.create_ellipsoid(*scale, num_latitudes=12, num_longitudes=24, **opts)
            elif kind in (G.CYLINDER, G.CAPSULE, G.CONE):
                fn = {
                    G.CYLINDER: M.create_cylinder,
                    G.CAPSULE: M.create_capsule,
                    G.CONE: M.create_cone,
                }[kind]
                mesh = fn(scale[0], scale[1], up_axis=newton.Axis.Z, **opts)
            else:
                raise ValueError(f"AGIPC cloth collision does not yet support {kind.name}")
            vertices = np.asarray(mesh.vertices, dtype=float)
            indices = np.asarray(mesh.indices).reshape(-1, 3)
        unique, inverse = np.unique(vertices, axis=0, return_inverse=True)
        tri = inverse.reshape(-1)[indices]
        tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 0] != tri[:, 2]) & (tri[:, 1] != tri[:, 2])]
        if not len(tri):
            continue
        xform = transforms[i]
        coords.append(Rotation.from_quat(xform[3:]).apply(unique) + xform[:3])
        faces.append(tri + n)
        n += len(unique)
        bodies.extend([body_ids[i]] * len(unique))
        worlds.append(np.full(len(unique), shape_worlds[i], dtype="i"))
    fs = np.concatenate(faces).astype("i")
    edges = np.unique(np.sort(np.concatenate((fs[:, :2], fs[:, 1:], fs[:, ::2])), axis=1), axis=0)
    return (
        cp.asarray(np.concatenate(coords) if coords else np.empty((0, 3)), dtype="d"),
        cp.asarray(bodies, dtype="i"),
        fs,
        edges,
        np.concatenate(worlds),
        planes,
    )


def rotate(q, x):
    cross = 2 * cp.cross(q[:, :3], x)
    return x + q[:, 3, None] * cross + cp.cross(q[:, :3], cross)


class SolverAGIPC(SolverBase, CouplingInterface):
    def __init__(
        self,
        model,
        *,
        activation_distance=0.002,
        barrier_stiffness=3000.0,
        strain_threshold=5e-5,
        velocity_tolerance=0.002,
        max_iterations=30,
        self_contact=True,
    ):
        super().__init__(model)
        if not self.device.is_cuda:
            raise ValueError("AGIPC requires a CUDA device")
        self.h, self.stiffness, self.threshold = (
            activation_distance,
            barrier_stiffness,
            strain_threshold,
        )
        self.tol, self.iterations = velocity_tolerance, max_iterations
        if (
            any(
                not np.isfinite(v) or v <= 0
                for v in (activation_distance, barrier_stiffness, velocity_tolerance)
            )
            or max_iterations < 1
        ):
            raise ValueError(
                "AGIPC requires positive finite distances, stiffness, tolerance and iteration count"
            )
        if not np.isfinite(strain_threshold) or strain_threshold < 0:
            raise ValueError("AGIPC strain threshold must be finite and non-negative")
        self.n = model.particle_count
        self.last_stats = {}
        with cp.cuda.Device(self.device.ordinal):
            if not model.tri_count or model.tet_count:
                raise ValueError("AGIPC requires particles belonging to triangular cloth surfaces")
            fs = model.tri_indices.numpy().reshape(-1, 3)
            if len(np.unique(fs)) != self.n:
                raise ValueError("AGIPC requires particles belonging to triangular cloth surfaces")
            self.rest = cp.asarray(model.particle_q.numpy(), dtype="d")
            self.energy = ClothEnergy(model, fs)
            self.order = locality_order(fs, self.n)
            self.local, self.bodies, faces, edges, worlds, planes = geometry(model, fs)
            self.contact = SurfaceContact(
                faces, edges, worlds, self.n, self.device, self_contact, planes
            )
            self.vertex_worlds = cp.asarray(worlds)
            self.worlds = cp.asarray(np.maximum(model.particle_world.numpy(), 0))
            self.free = cp.asarray(
                (model.particle_inv_mass.numpy() > 0) & (model.particle_flags.numpy() & 1 != 0)
            )
            self.last_rigid = None
            self.last_cloth = None

    def reset(self, state, world_mask=None, flags=None):
        world_mask = self._normalize_reset_world_mask(world_mask)
        with (
            cp.cuda.Device(self.device.ordinal),
            cp.cuda.Stream.from_external(wp.get_stream(self.device)),
        ):
            selected = cp.asarray(world_mask) if world_mask is not None else None
            if self.last_cloth is not None and (
                flags is None or flags & newton.StateFlags.PARTICLE_Q
            ):
                if selected is None:
                    self.last_cloth = None
                else:
                    mask = selected[self.vertex_worlds[: self.n]]
                    self.last_cloth[mask] = cp.asarray(state.particle_q)[mask]
            if self.last_rigid is not None and (flags is None or flags & newton.StateFlags.BODY_Q):
                if selected is None:
                    self.last_rigid = None
                else:
                    mask = selected[self.vertex_worlds[self.n :]]
                    self.last_rigid[mask] = self.rigid_points(state)[mask]
                    if self.model.body_count:
                        self.wrench[selected[cp.asarray(self.model.body_world)]] = 0.0

    def coupling_rewind_proxy_body(self, *args, **kwargs):
        # The staggered coupler supplies the measured end pose. Rigid proxies
        # are prescribed collision boundaries throughout the nonlinear solve.
        pass

    def coupling_harvest_proxy_wrenches(self, body_local_to_proxy_global, out_body_f, **kwargs):
        if self.last_rigid is None:
            return
        with (
            cp.cuda.Device(self.device.ordinal),
            cp.cuda.Stream.from_external(wp.get_stream(self.device)),
        ):
            ids = cp.asarray(body_local_to_proxy_global)
            mask = ids >= 0
            cp.add.at(cp.asarray(out_body_f), ids[mask], self.wrench[mask].astype("f"))

    def rigid_points(self, state):
        if state.body_q is None or not len(self.bodies):
            return self.local
        q = cp.asarray(state.body_q)[cp.maximum(self.bodies, 0)].astype("d")
        return cp.where(
            (self.bodies >= 0)[:, None], rotate(q[:, 3:], self.local) + q[:, :3], self.local
        )

    def step(self, state_in, state_out, control, contacts, dt):
        with (
            cp.cuda.Device(self.device.ordinal),
            cp.cuda.Stream.from_external(wp.get_stream(self.device)),
        ):
            state_out.assign(state_in)
            cloth = cp.asarray(state_in.particle_q).astype("d")
            if self.last_cloth is not None:
                # Newton publishes float32 state. Preserve the high-precision
                # contact gap except on nodes explicitly changed by a caller.
                edited = (cloth != self.last_cloth.astype("f")).any(1)
                cloth = cp.where(edited[:, None], cloth, self.last_cloth)
            vel = cp.asarray(state_in.particle_qd).astype("d")
            target = self.rigid_points(state_in)
            rigid = target if self.last_rigid is None else self.last_rigid
            old = cp.concatenate((cloth, rigid))
            x = old.copy()
            gravity = cp.asarray(self.model.gravity)[self.worlds]
            force = cp.asarray(state_in.particle_f) if state_in.particle_f is not None else 0.0
            predicted = (
                cloth
                + dt * vel
                + dt * dt * (gravity + force / cp.maximum(self.energy.mass[:, None], 1e-20))
            )
            friction = None
            previous = None
            min_alpha = 1.0
            residual = 0.0
            for it in range(self.iterations):
                # Advance prescribed boundaries through CCD before each solve.
                # Re-equilibrate the cloth whenever the full boundary move is infeasible.
                remaining = target - x[self.n :]
                if remaining.size and float(cp.max(cp.abs(remaining))) > 1e-12:
                    move = cp.concatenate((cp.zeros_like(cloth), remaining))
                    # Extend boundary motion into nearby cloth for a feasible
                    # initial guess. The subsequent free solve imposes no pins.
                    ids, w, _, gaps = self.contact.active(x, 2 * self.h)
                    mixed = (ids < self.n).any(1) & (ids >= self.n).any(1)
                    ids, w, gaps = ids[mixed], w[mixed], gaps[mixed]
                    if len(ids):
                        weights = cp.abs(w)
                        rigid_weights = weights * (ids >= self.n)
                        motion = (rigid_weights[:, :, None] * move[ids]).sum(1)
                        motion /= cp.maximum(rigid_weights.sum(1, keepdims=True), 1e-20)
                        influence = weights * (ids < self.n) / cp.maximum(gaps[:, None], 1e-8) ** 2
                        cloth_ids = cp.minimum(ids, self.n - 1)
                        norm = cp.bincount(
                            cloth_ids.ravel(), weights=influence.ravel(), minlength=self.n
                        )
                        for axis in range(3):
                            move[: self.n, axis] = cp.bincount(
                                cloth_ids.ravel(),
                                weights=(influence * motion[:, axis, None]).ravel(),
                                minlength=self.n,
                            ) / cp.maximum(norm, 1e-20)
                    move[: self.n] *= self.free[:, None]
                    boundary_alpha = self.contact.stepsize(x, move, 0.0)
                    x += boundary_alpha * move
                if it == 0:
                    friction = lagged_friction(
                        self.contact, x, old, self.h, self.stiffness, self.model.soft_contact_mu, dt
                    )
                E, g, H, strain = self.energy.assemble(
                    x, predicted, dt, self.contact, self.h, self.stiffness, friction
                )
                if not bool(self.free.all()):
                    mask = cp.repeat(self.free, 3).astype("d")
                    M = sparse.diags(mask, format="csr")
                    H = M @ H @ M + sparse.diags(1 - mask, format="csr")
                    g *= mask
                # The first iterate uses the step-start strain, including when a
                # caller restores a checkpoint. Later tags compare consecutive iterates.
                delta = cp.zeros_like(strain) if previous is None else strain - previous
                hot = (
                    delta[:, 0] ** 2 + delta[:, 1] ** 2 + 2 * delta[:, 2] ** 2
                ) > self.threshold**2
                if not bool(self.free.all()):
                    hot |= (~self.free[self.energy.faces]).any(1)
                P = prolongation(self.rest, self.energy.faces, hot, self.order)
                dx = direction(H, g, P)
                previous = strain
                residual = float(cp.abs(dx).max()) / dt
                end_error = float(cp.abs(target - x[self.n :]).max()) if remaining.size else 0.0
                if residual < 1e-10 and end_error < 1e-10:
                    break
                dx = cp.concatenate((dx, cp.zeros_like(target)))
                alpha = self.contact.stepsize(x, dx, 0.0)
                feasible = alpha
                while alpha > 1e-12:
                    trial = x + alpha * dx
                    trial_E = self.energy.assemble(
                        trial, predicted, dt, self.contact, self.h, self.stiffness, friction, False
                    )
                    if float(trial_E) <= float(E) + 1e-14:
                        break
                    alpha *= 0.5
                if alpha <= 1e-12:
                    ids, _, _, gaps = self.contact.active(x, self.h)
                    nearest = int(cp.argmin(gaps)) if len(gaps) else None
                    contact_info = (
                        (ids[nearest].tolist(), float(gaps[nearest]))
                        if nearest is not None
                        else None
                    )
                    raise ArithmeticError(
                        f"AGIPC line search stalled at iteration {it}: residual={residual:g}, "
                        f"CCD={feasible:g}, g.d={float(g @ dx[:self.n].ravel()):g}, "
                        f"boundary error={end_error:g}, closest={contact_info}"
                    )
                x = trial
                min_alpha = min(min_alpha, alpha)
                if residual < self.tol and end_error < 1e-10:
                    break
            if remaining.size and float(cp.max(cp.abs(target - x[self.n :]))) > 1e-8:
                raise ArithmeticError(
                    "AGIPC could not advance moving collision geometry to its target"
                )
            self.last_stats = dict(
                iterations=it + 1,
                residual_m_s=residual,
                coarse_dofs=P.shape[1],
                fine_dofs=P.shape[0],
                minimum_step=min_alpha,
                converged=residual < self.tol,
            )
            cp.asarray(state_out.particle_q)[:] = x[: self.n]
            cp.asarray(state_out.particle_qd)[:] = (x[: self.n] - cloth) / dt
            self.last_rigid = target.copy()
            self.last_cloth = x[: self.n].copy()
            self.wrench = cp.zeros((self.model.body_count, 6), dtype="d")
            if self.model.body_count:
                ids, w, norm, d = self.contact.active(x, self.h)
                h = d - self.h
                normal_force = self.stiffness * (2 * h * cp.log(d / self.h) + h * h / d)
                self.accumulate_wrench(x, ids, w, norm * normal_force[:, None], state_in)
                if friction is not None:
                    ids, w, n, force, anchor, eps = friction
                    disp = (w[:, :, None] * (x[ids] - anchor)).sum(1)
                    tangent = disp - n * (disp * n).sum(1)[:, None]
                    traction = (
                        -force[:, None]
                        * tangent
                        / cp.sqrt((tangent * tangent).sum(1) + eps**2)[:, None]
                    )
                    self.accumulate_wrench(x, ids, w, traction, state_in)

    def accumulate_wrench(self, x, ids, w, force, state):
        vertices = ids.ravel()
        active = vertices >= self.n
        rigid_ids = vertices[active]
        body = self.bodies[rigid_ids - self.n]
        mask = body >= 0
        body = body[mask]
        f = (w[:, :, None] * force[:, None, :]).reshape(-1, 3)[active][mask]
        pose = cp.asarray(state.body_q)[body]
        com = pose[:, :3] + rotate(pose[:, 3:], cp.asarray(self.model.body_com)[body])
        cp.add.at(self.wrench[:, :3], body, f)
        cp.add.at(self.wrench[:, 3:], body, cp.cross(x[rigid_ids[mask]] - com, f))
