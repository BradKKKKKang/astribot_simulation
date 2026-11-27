"""One-way VBD contact for the dry towel pickup and shake."""
import numpy as np
import warp as wp
from isaaclab_newton.physics.vbd_manager import NewtonVBDManager
from newton import CollisionPipeline, ShapeFlags
from newton.solvers import SolverVBD

from .prepare import FINGERS


def collision_pipeline(model):
    # The robot also collides with the prepared kinematic tabletop. Keep its
    # stationary proxy for point-box contact, and reserve edge/face SDFs for pads.
    flags = model.shape_flags.numpy()
    shapes = {i: model.body_label[body].rsplit("/", 1)[-1]
              for i, body in enumerate(model.shape_body.numpy())
              if body >= 0 and flags[i] & int(ShapeFlags.COLLIDE_PARTICLES)}
    pad_shapes = [i for i, label in shapes.items() if label in FINGERS]
    if sorted(shapes[i] for i in pad_shapes) != sorted(FINGERS) or "TabletopContact" not in shapes.values():
        raise ValueError(f"Expected a VBD tabletop and one shape for each finger pad, got {model.shape_label}")
    # Kit adds visual meshes to the model for camera runs. Only collidable
    # shapes can emit point contacts in this fixed scene.
    colliders = int(np.count_nonzero(flags & int(ShapeFlags.COLLIDE_PARTICLES)))
    capacity = model.particle_count * colliders + len(pad_shapes) * (model.edge_count + model.tri_count)
    pipeline = CollisionPipeline(model, broad_phase="explicit", soft_contact_gap=.01,
                                 enable_rigid_soft_full_surface_contact=True, soft_contact_max=capacity)

    def pad_pairs(pairs):
        candidates = pairs.numpy()
        return wp.array(candidates[np.isin(candidates[:, 1], pad_shapes)], dtype=wp.vec2i, device=model.device)

    pipeline.soft_edge_rigid_pairs = pad_pairs(pipeline.soft_edge_rigid_pairs)
    pipeline.soft_face_rigid_pairs = pad_pairs(pipeline.soft_face_rigid_pairs)
    return pipeline


@wp.kernel
def _track_peak_contacts(counts: wp.array(dtype=int), peak: wp.array(dtype=int)):
    wp.atomic_max(peak, 0, counts[wp.tid()])


class OneWayTowelVBD(SolverVBD):
    def coupling_harvest_proxy_wrenches(self, body_local_to_proxy_global, out_body_f, **kwargs):
        # This benchmark prescribes the robot motion with zero feedback.
        out_body_f.zero_()
        wp.launch(_track_peak_contacts, dim=self.model.body_count, device=self.device,
                  inputs=[self.body_particle_contact_counts, self.peak_body_contacts])


class NewtonTowelVBDManager(NewtonVBDManager):
    @classmethod
    def _create_solver(cls, model, solver_cfg):
        solver = OneWayTowelVBD(model, **cls._filter_solver_kwargs(SolverVBD, solver_cfg))
        solver.peak_body_contacts = wp.zeros(1, dtype=int, device=model.device)
        return solver
