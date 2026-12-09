"""Pinch two known folds with the S1, then lift and spread without kinematic cloth targets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from scripts.white_cloth_shake.trajectory import PAD_LOCAL, rot, smooth
from src.evaluation.managed import _fixed_reset_options
from src.placement_analysis.reference_pose import UsdKinematics
from src.placement_analysis.robot_export import open_robot_stage
from src.simulation_config.experiment_config import resolve_experiment
from src.simulation_config.robot_placement import resolve_robot_placement
from src.simulation_config.robot_profile import default_robot_profile
from src.simulation_config.scene_profile import build_experiment_simulation_config
from . import FOLDERS, LAYOUTS

SIDES = ('left', 'right')


def two_folds(local):
    # Integrate a unit tangent along each hem so both crests retain the cloth rest length.
    arc = np.linspace(-.2975, .2975, 10001)
    angle = np.zeros_like(arc)
    for center in (-.19, .19):
        u = arc - center
        angle -= np.sign(u) * np.deg2rad(87) * np.minimum(
            np.clip(abs(u) / .004, 0, 1), np.clip((.055 - abs(u)) / .013, 0, 1))
    def integrate(tangent):
        return np.r_[0., np.cumsum((tangent[1:] + tangent[:-1]) * .5 * np.diff(arc))]
    y, z = integrate(np.cos(angle)), integrate(np.sin(angle))
    return np.column_stack((.51 + local[:, 0], np.interp(local[:, 1], arc, y - y[len(y)//2]),
                            .7515 + np.interp(local[:, 1], arc, z - z.min())))


def plan(config, joints, local, points):
    from pxr import UsdPhysics
    profile = default_robot_profile()
    stage, root, bodies = open_robot_stage(profile.model_path)
    placement = resolve_robot_placement(profile, config['robot_placement'])
    model = UsdKinematics(stage, root.GetPath(), bodies, world_transform=placement['world_transform'])
    joints.update({f'astribot_torso_joint_{i}': q for i, q in enumerate((.88, -1.65, .77, 0.), 1)})
    steps = np.arange(121)
    grip = np.interp(steps, [0, 5, 20, 100, 120], [84, 98, 98, 98, 98])
    spread = smooth(np.clip((steps-20)/80, 0, 1))
    keys = steps[::5]
    arms, patches = {}, []
    for side, sign in zip(SIDES, (1, -1)):
        names = [f'astribot_arm_{side}_joint_{i}' for i in range(1, 8)]
        wrist = f'astribot_arm_{side}_link_7'
        pads = [f'astribot_gripper_{side}_Link_{k}' for k in ('L11', 'R11')]
        limits = {p.GetName(): np.deg2rad([p.GetAttribute('physics:lowerLimit').Get(),
                                           p.GetAttribute('physics:upperLimit').Get()])
                  for p in stage.Traverse() if p.GetName() in names and p.IsA(UsdPhysics.RevoluteJoint)}
        lower, upper = np.array([limits[n] for n in names]).T
        patch = np.flatnonzero((abs(local[:, 0]) < .014) & (abs(local[:, 1] - .19*sign) < .012))
        patches.append(patch)
        crest = points[patch].mean(0)
        seed = np.array([joints[n] for n in names])
        orientation = Rotation.from_matrix([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
        if side == 'right':
            orientation = Rotation.from_euler('z', 180, degrees=True) * orientation
        samples = []
        for t in keys:
            hand = profile.sdk_joint_positions({'joint_targets_rad': {}, 'gripper_percent': {side: grip[t]}})
            goal = crest + [0, sign * .032 * spread[t], -.008 + .048 * spread[t]]
            def residual(q):
                pose, *tips = model.snapshot({**joints, **hand, **dict(zip(names, q))},
                                             body_names=[wrist, *pads])['body_poses_world']
                center = np.mean([p[:3] + rot(p).apply(v) for p, v in zip(tips, PAD_LOCAL)], axis=0)
                return np.r_[center - goal, .065*(orientation.inv()*rot(pose)).as_rotvec(), .0006*(q-seed)]
            fit = least_squares(residual, seed, bounds=(lower+.001, upper-.001), max_nfev=90)
            if np.linalg.norm(fit.fun[:3]) > .003 or np.linalg.norm(fit.fun[3:6]) > .018:
                raise ValueError(f'{side} gripper cannot reach test fold at step {t}')
            seed = fit.x
            samples.append(seed.copy())
        arms[side] = np.column_stack([np.interp(steps, keys, q) for q in np.array(samples).T])
        joints.update(dict(zip(names, arms[side][0])))
        joints.update(profile.sdk_joint_positions({'joint_targets_rad': {}, 'gripper_percent': {side: grip[0]}}))
    return arms, grip, np.array(patches)


def test_grasp(preset, directory):
    from src.astribot_envs.astribot_isaaclab_env import AstribotIsaacLabEnv
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0' or os.environ.get('ROS_LOCALHOST_ONLY') != '1':
        raise ValueError('Run the grasp on GPU 0 with loopback ROS')
    member = resolve_experiment(LAYOUTS / FOLDERS[preset] / '00.yaml')
    config = build_experiment_simulation_config(member)
    config.update(camera_names=[], managed_evaluation=True, mode='rgb_array', physics_device='cuda:0')
    config.pop('third_person_camera', None)
    env = AstribotIsaacLabEnv(config)
    try:
        record_grasp(env, config, member, directory)
    finally:
        env.close()


def record_grasp(env, config, member, directory):
    from pxr import Usd
    asset = next(o['asset'] for o in config['scene_objects'] if o['name'] == 'towel')
    stage = Usd.Stage.Open(asset['geometry_path'])
    local = np.asarray(stage.GetPrimAtPath('/Asset/Simulation').GetAttribute('points').Get())
    points = two_folds(local)
    options = _fixed_reset_options(member)
    arms, grip, patch = plan(config, options['fixed_layout']['joints'], local, points)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / 'folds.npz'
        np.savez(path, positions_m=points)
        options['fixed_layout']['objects']['towel'] = {
            'pose_world': [0, 0, 0, 1, 0, 0, 0],
            'initial_nodal_state': {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}}
        env.reset(seed=0, options=options)
        # Follow the same material line between crests to distinguish unfolding from strain.
        x = local[np.argmin(np.abs(local[:, 0])), 0]
        centerline = np.flatnonzero(np.isclose(local[:, 0], x, atol=1e-6) & (np.abs(local[:, 1]) <= .194))
        centerline = centerline[np.argsort(local[centerline, 1])]
        if len(centerline) < 3 or np.ptp(local[centerline, 1]) < .37:
            raise ValueError('Expected a longitudinal centerline connecting the two test crests')
        result = measure(env, arms, grip, patch, centerline)
        directory.mkdir(exist_ok=True, parents=True)
        (directory / 'grasp.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def measure(env, arms, grip, patch, centerline):
    command = {n: {'position': env.get_joint_positions(names), 'velocity': [0.] * len(names)}
               for n, names in env.robot_joint_map.items()}
    body = env.scene[env.scene_object_keys['deformable']['towel']['key']]
    ids = [env.robot.find_bodies(f'astribot_gripper_{side}_Link_{pad}')[0][0]
           for side in SIDES for pad in ('L11', 'R11')]
    centers, patches, gaps, min_z, speeds = [], [], [], [], []
    arc_lengths, chord_lengths = [], []
    contact_shapes = set()
    preset = env.physics_preset
    from isaaclab_newton.physics import NewtonManager
    proxy = NewtonManager._solver
    for t, closure in enumerate(grip):
        for side in SIDES:
            command[f'astribot_gripper_{side}']['position'] = [float(closure)]
            command[f'astribot_arm_{side}']['position'] = arms[side][t].tolist()
        env.managed_step(command)
        points = body.data.nodal_pos_w.torch[0].cpu().numpy()
        poses = env.robot.data.body_link_pose_w.torch[0, ids].cpu().numpy()
        pads = poses[:, :3] + Rotation.from_quat(poses[:, 3:]).apply(np.tile(PAD_LOCAL, (2, 1)))
        centers.append(pads.reshape(2, 2, 3).mean(axis=1))
        patches.append(points[patch].mean(axis=1))
        line = points[centerline]
        arc_lengths.append(float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum()))
        chord_lengths.append(float(np.linalg.norm(line[-1] - line[0])))
        gaps.append(np.linalg.norm(pads[::2] - pads[1::2], axis=1).tolist())
        min_z.append(float(points[:, 2].min()))
        speeds.append(env.robot.data.joint_vel.torch[0].abs().max().item())
        if preset in ('newton', 'newton_vbd'):
            contacts = proxy.get_proxy_contacts('rigid', 'soft')
            count = int(contacts.soft_contact_count.numpy()[0])
            for i in np.unique(contacts.soft_contact_shape.numpy()[:count]):
                contact_shapes.add(proxy.view('soft').shape_label[i])
    centers, patches = np.array(centers), np.array(patches)
    def spread(a):
        return float(np.linalg.norm(a[-1, 0] - a[-1, 1]) - np.linalg.norm(a[20, 0] - a[20, 1]))
    result = dict(pad_span_increase_m=spread(centers), cloth_span_increase_m=spread(patches),
                  pad_motion_m=(centers[-1] - centers[20]).tolist(), patch_motion_m=(patches[-1] - patches[20]).tolist(),
                  final_pad_patch_distance_m=np.linalg.norm(centers[-1] - patches[-1], axis=1).tolist(),
                  minimum_table_clearance_m=min(min_z) - .75, peak_joint_speed_rad_s=max(speeds),
                  contact_shapes=sorted(contact_shapes), measured_pad_gap_m=gaps)
    span = np.linalg.norm(patches[:, 0] - patches[:, 1], axis=1)
    result.update(centerline_arc_at_close_m=arc_lengths[20], centerline_arc_at_hold_m=arc_lengths[-1],
                  centerline_chord_at_close_m=chord_lengths[20], centerline_chord_at_hold_m=chord_lengths[-1],
                  max_patch_span_backstep_m=float(max(0., -np.diff(span[20:101]).min())))
    if preset == 'newton_stiffgipc':
        solver = proxy.solver('soft')
        result.update(pads=len(solver.drives), stride=solver.stride, native_steps=len(solver.iterations),
                      newton_cap_hits=solver.cap_hits, max_jaw_tracking_error_m=float(solver.max_jaw_error),
                      timing_file_in_temporary_directory=(Path(solver.asset_cache.name)/'timeCost.txt').is_file(),
                      table_pose=solver.table_pose.tolist(), table_half=solver.table_half.tolist())
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('preset', choices=FOLDERS)
    parser.add_argument('samples', type=Path)
    args = parser.parse_args()
    test_grasp(args.preset, args.samples / args.preset)
