"""VBD manager for cloth and volume deformables driven by measured MJWarp poses."""
import numpy as np
import warp as wp
from isaaclab_newton.physics.vbd_manager import NewtonVBDManager
from newton import GeoType, ShapeFlags
from newton.solvers import SolverVBD

from .towel_vbd_cfg import PadVBDSolverCfg as PadVBDSolverCfg


@wp.kernel(enable_backward=False)
def _enter_local_particles(
    particle_world: wp.array[wp.int32],
    world_offsets: wp.array[wp.vec3],
    local_q: wp.array[wp.vec3],
    particle_q: wp.array[wp.vec3],
):
    i = wp.tid()
    w = particle_world[i]
    if w < 0:
        return
    off = world_offsets[w]
    w_q = particle_q[i]
    l_q = local_q[i]
    # Exact float32 round-trip check: an external reset or write invalidates the cached local pose.
    if w_q[0] != l_q[0] + off[0] or w_q[1] != l_q[1] + off[1] or w_q[2] != l_q[2] + off[2]:
        l_q = w_q - off
        local_q[i] = l_q
    particle_q[i] = l_q


@wp.kernel(enable_backward=False)
def _exit_local_particles(
    particle_world: wp.array[wp.int32],
    world_offsets: wp.array[wp.vec3],
    local_q: wp.array[wp.vec3],
    particle_q_out: wp.array[wp.vec3],
    particle_q_in: wp.array[wp.vec3],
    restore_in: int,
):
    i = wp.tid()
    w = particle_world[i]
    if w < 0:
        return
    off = world_offsets[w]
    l_q = particle_q_out[i]
    local_q[i] = l_q
    particle_q_out[i] = l_q + off
    if restore_in != 0:
        particle_q_in[i] = particle_q_in[i] + off


@wp.kernel(enable_backward=False)
def _shift_body_transforms(
    body_world: wp.array[wp.int32],
    world_offsets: wp.array[wp.vec3],
    sign: float,
    body_q: wp.array[wp.transform],
):
    i = wp.tid()
    w = body_world[i]
    if w < 0:
        return
    tf = body_q[i]
    p = wp.transform_get_translation(tf) + world_offsets[w] * sign
    body_q[i] = wp.transform(p, wp.transform_get_rotation(tf))


def _local_world_offsets(model):
    """Return integer-meter XY offsets per world when all colliding static shapes are horizontal planes."""
    if model.particle_count == 0 or model.world_count <= 1:
        return None
    if model.shape_count > 0:
        static_mask = model.shape_body.numpy() < 0
        if getattr(model, 'shape_flags', None) is not None:
            static_mask &= (model.shape_flags.numpy() & int(ShapeFlags.COLLIDE_PARTICLES)) != 0
        if static_mask.any():
            if not np.all(model.shape_type.numpy()[static_mask] == int(GeoType.PLANE)):
                return None
            if getattr(model, 'shape_transform', None) is not None:
                tf = model.shape_transform.numpy()[static_mask]
                if np.any(tf[:, 3] ** 2 + tf[:, 4] ** 2 > 1e-6):
                    return None
    pq = model.particle_q.numpy()
    pw = model.particle_world.numpy()
    offsets = np.zeros((model.world_count, 3), dtype=np.float32)
    for w in range(model.world_count):
        mask = pw == w
        if mask.any():
            mean_xy = pq[mask, :2].mean(axis=0)
            offsets[w, 0] = np.round(mean_xy[0])
            offsets[w, 1] = np.round(mean_xy[1])
    if np.abs(offsets).max() == 0.0:
        return None
    return offsets


class OneWayVBD(SolverVBD):
    def __init__(self, model, **kwargs):
        super().__init__(model, **kwargs)
        self._use_local_frame = False
        if not self.particle_enable_self_contact and self.collision_pipeline is None:
            offsets = _local_world_offsets(model)
            if offsets is not None:
                self._world_offsets = wp.array(offsets, dtype=wp.vec3, device=self.device)
                self._local_particle_q = wp.full(
                    model.particle_count, wp.vec3(1e30, 1e30, 1e30), dtype=wp.vec3, device=self.device
                )
                self._use_local_frame = True

    def _body_arrays(self, state_in, state_out):
        arrays = []
        for arr in (state_in.body_q, state_out.body_q, self.body_q_prev):
            if arr is not None and all(arr is not seen for seen in arrays):
                arrays.append(arr)
        return arrays

    def step(self, state_in, state_out, control, contacts, dt):
        if not self._use_local_frame:
            return super().step(state_in, state_out, control, contacts, dt)
        m = self.model
        wp.launch(
            _enter_local_particles,
            dim=m.particle_count,
            inputs=[m.particle_world, self._world_offsets, self._local_particle_q, state_in.particle_q],
            device=self.device,
        )
        body_arrays = self._body_arrays(state_in, state_out) if m.body_count > 0 else ()
        for arr in body_arrays:
            wp.launch(
                _shift_body_transforms,
                dim=m.body_count,
                inputs=[m.body_world, self._world_offsets, -1.0, arr],
                device=self.device,
            )
        super().step(state_in, state_out, control, contacts, dt)
        restore_in = 0 if state_out.particle_q is state_in.particle_q else 1
        wp.launch(
            _exit_local_particles,
            dim=m.particle_count,
            inputs=[
                m.particle_world,
                self._world_offsets,
                self._local_particle_q,
                state_out.particle_q,
                state_in.particle_q,
                restore_in,
            ],
            device=self.device,
        )
        for arr in body_arrays:
            wp.launch(
                _shift_body_transforms,
                dim=m.body_count,
                inputs=[m.body_world, self._world_offsets, 1.0, arr],
                device=self.device,
            )

    def coupling_harvest_proxy_wrenches(self, body_local_to_proxy_global, out_body_f, **kwargs):
        out_body_f.zero_()


class NewtonPadVBDManager(NewtonVBDManager):
    @classmethod
    def _create_solver(cls, model, solver_cfg):
        kwargs = cls._filter_solver_kwargs(SolverVBD, solver_cfg)
        # A pad can receive a vertex contact plus additional edge and face records.
        kwargs['rigid_body_particle_contact_buffer_size'] = max(kwargs['rigid_body_particle_contact_buffer_size'],
                                                                model.particle_count + model.edge_count + model.tri_count)
        return OneWayVBD(model, **kwargs)
