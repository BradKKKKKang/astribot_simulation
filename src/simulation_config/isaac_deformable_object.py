"""Nodal state and reset for Isaac Lab surface and volume deformables."""
import numpy as np

from .deformable_geometry import fit_deformable_pose
from .glb_geometry import rotation_matrix
from .scene_assets import load_initial_nodal_state


def _nodal_positions_local(entry, default_local, target, nodal_spec):
    """Compute env-local world nodal positions from either a saved nodal state or rigid delta."""
    if nodal_spec is not None:
        local = load_initial_nodal_state(nodal_spec)
        if len(local) != default_local.shape[0]:
            raise ValueError(
                f'initial_nodal_state vertex count {len(local)} does not match mesh {default_local.shape[0]}'
            )
        pose = entry['initial_pose'] if target is None else target
        rot = rotation_matrix(pose[3:])
        return default_local.new_tensor(local @ rot.T + np.asarray(pose[:3], dtype=np.float64))
    if target is None:
        return default_local
    initial = entry['initial_pose']
    # Rotate about the asset origin, not the nodal centroid. This keeps
    # geometry_min grounding consistent for offset/asymmetric objects.
    delta = rotation_matrix(target[3:]) @ rotation_matrix(initial[3:]).T
    return ((default_local - default_local.new_tensor(initial[:3]))
            @ default_local.new_tensor(delta.T) + default_local.new_tensor(target[:3]))


def reset_deformable_objects(scene, entries, sampled):
    for name, entry in entries.items():
        if sampled is not None and name not in sampled:
            continue
        body = scene[entry['key']]
        state = body.data.default_nodal_state_w.torch.clone()
        target = sampled[name]['pose_world'] if sampled is not None else None
        nodal_spec = (sampled[name].get('initial_nodal_state') if sampled is not None
                      else entry.get('initial_nodal_state'))
        if target is not None or nodal_spec is not None:
            state[0, :, :3] = _nodal_positions_local(entry, state[0, :, :3], target, nodal_spec)
        state[..., 3:] = 0
        body.write_nodal_state_to_sim(state)
        if body.data.nodal_kinematic_target is not None:
            targets = body.data.nodal_kinematic_target.torch.clone()
            targets[..., :3], targets[..., 3] = state[..., :3], 1.
            body.write_nodal_kinematic_target_to_sim(targets)
        body.reset()


def reset_deformable_wave(scene, entries, samples):
    origins = scene.env_origins
    for name, entry in entries.items():
        body = scene[entry['key']]
        state = body.data.default_nodal_state_w.torch.clone()
        num_envs = state.shape[0]
        for i in range(num_envs):
            sample = samples.get(i, {})
            if name in sample:
                target = sample[name]['pose_world']
                nodal_spec = sample[name].get('initial_nodal_state')
            else:
                target = None
                nodal_spec = entry.get('initial_nodal_state')
            if target is not None or nodal_spec is not None:
                default_local = state[i, :, :3] - origins[i]
                state[i, :, :3] = _nodal_positions_local(entry, default_local, target, nodal_spec) + origins[i]
        state[..., 3:] = 0
        body.write_nodal_state_to_sim(state)
        if body.data.nodal_kinematic_target is not None:
            targets = body.data.nodal_kinematic_target.torch.clone()
            targets[..., :3], targets[..., 3] = state[..., :3], 1.
            body.write_nodal_kinematic_target_to_sim(targets)
        body.reset()


def read_deformable_states(scene, entries, *, env_id=0):
    objects = {}
    origin = scene.env_origins[env_id].detach().cpu().numpy() if getattr(scene, 'num_envs', 1) > 1 else None
    for name, entry in entries.items():
        body = scene[entry['key']]
        current = body.data.nodal_pos_w.torch[env_id].detach().cpu().numpy()
        rest = body.data.default_nodal_state_w.torch[env_id, :, :3].detach().cpu().numpy()
        if origin is not None:
            current = current - origin
            rest = rest - origin
        pose, residual = fit_deformable_pose(rest, current, entry['initial_pose'])
        objects[name] = {'pose_world': pose, 'source': 'isaaclab_deformable_object',
                         'pose_method': 'best_fit_material_frame', 'deformation_rms_m': residual,
                         'simulation_bounds_world': {'min': current.min(0).tolist(), 'max': current.max(0).tolist()}}
    return objects
