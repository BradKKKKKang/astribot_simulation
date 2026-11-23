"""Nodal state and reset for Isaac Lab surface and volume deformables."""
import numpy as np

from .deformable_geometry import fit_deformable_pose
from .glb_geometry import rotation_matrix


def reset_deformable_objects(scene, entries, sampled):
    for name, entry in entries.items():
        if sampled is not None and name not in sampled:
            continue
        body = scene[entry['key']]
        state = body.data.default_nodal_state_w.torch.clone()
        if sampled is not None:
            initial, target = entry['initial_pose'], sampled[name]['pose_world']
            # Rotate about the asset origin, not the nodal centroid. This keeps
            # geometry_min grounding consistent for offset/asymmetric objects.
            delta = rotation_matrix(target[3:]) @ rotation_matrix(initial[3:]).T
            state[..., :3] = ((state[..., :3] - state.new_tensor(initial[:3]))
                              @ state.new_tensor(delta.T) + state.new_tensor(target[:3]))
        state[..., 3:] = 0
        body.write_nodal_state_to_sim(state)
        if body.data.nodal_kinematic_target is not None:
            targets = body.data.nodal_kinematic_target.torch.clone()
            targets[..., :3], targets[..., 3] = state[..., :3], 1.
            body.write_nodal_kinematic_target_to_sim(targets)
        body.reset()


def read_deformable_states(scene, entries):
    objects = {}
    for name, entry in entries.items():
        body = scene[entry['key']]
        current = body.data.nodal_pos_w.torch[0].detach().cpu().numpy()
        rest = body.data.default_nodal_state_w.torch[0, :, :3].detach().cpu().numpy()
        pose, residual = fit_deformable_pose(rest, current, entry['initial_pose'])
        objects[name] = {'pose_world': pose, 'source': 'isaaclab_deformable_object',
                         'pose_method': 'best_fit_material_frame', 'deformation_rms_m': residual,
                         'simulation_bounds_world': {'min': current.min(0).tolist(), 'max': current.max(0).tolist()}}
    return objects
