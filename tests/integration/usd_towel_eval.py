"""Run one real S1 tabletop evaluation with GLB reads disabled in loopback simulation."""
import argparse
import os
from pathlib import Path
import tempfile

import numpy as np

from src.simulation_config.experiment_config import read_config, resolve_experiment
from src.simulation_config.robot_profile import ROOT
from src.simulation_config.scene_profile import build_experiment_simulation_config


def check_fold(env, preset, command):
    """Let an unsupported overlapping half settle onto the lower towel layer."""
    body = env.scene[env.scene_object_keys['deformable']['towel']['key']]
    state = body.data.default_nodal_state_w.torch.clone()
    xyz = state[0,:,:3].cpu().numpy().copy()
    axis = np.argmax(np.ptp(xyz[:,:2],axis=0))
    offset = xyz[:,axis] - (xyz[:,axis].min()+xyz[:,axis].max())/2
    top = offset > 0
    xyz[:,axis] = xyz[:,axis].min()+np.abs(offset)
    xyz[:,2] = .753 + .012*top
    state[0,:,:3] = state.new_tensor(xyz)
    state[...,3:] = 0
    body.write_nodal_state_to_sim_index(state)
    for _ in range(50):
        env.managed_step(command)
    from scipy.spatial import cKDTree
    interior = (abs(offset)>.07) & (abs(offset)<.35)
    live = body.data.nodal_pos_w.torch[0,:,:3].cpu().numpy()
    upper = live[top & interior]
    lower = live[~top & interior]
    distance, match = cKDTree(lower[:,:2]).query(upper[:,:2])
    gap = np.median((upper[:,2] - lower[match,2])[distance < .015])
    print(preset, 'fold median layer separation (m)', gap, flush=True)
    assert np.isfinite(live).all() and .0005 < gap < .02


def check_jaw_contact(env, command):
    """Place the cloth against the moving S1 pad and identify its Newton contact shape."""
    from isaaclab_newton.physics import NewtonManager
    from scipy.spatial.transform import Rotation
    from isaaclab.sim import get_current_stage
    link = 'astribot_gripper_right_Link_L11'
    ids,_ = env.robot.find_bodies(link)
    pose = env.robot.data.body_link_pose_w.torch[0,ids[0]].cpu().numpy()
    local = get_current_stage().GetPrimAtPath('/World/envs/env_0/Robot/astribot_whole_body/'+link+'/NewtonCollision')
    pad = np.asarray(local.GetAttribute('points').Get())
    center = Rotation.from_quat(pose[3:]).apply(pad.mean(0))+pose[:3]
    body = env.scene[env.scene_object_keys['deformable']['towel']['key']]
    state = body.data.default_nodal_state_w.torch.clone()
    state[..., :3] += state.new_tensor(center) - state[0,:,:3].mean(0)
    state[..., 3:] = 0
    body.write_nodal_state_to_sim_index(state)
    coupled = NewtonManager._solver
    names = list(coupled.view('soft').shape_label)
    cmd = {**command, 'astribot_gripper_right': {'position':[35.], 'velocity':[0.]}}
    q = env.robot.data.joint_pos.torch.clone()
    observed = set()
    for _ in range(12):
        env.managed_step(cmd)
        contacts = coupled.get_proxy_contacts('rigid', 'soft')
        n = int(contacts.soft_contact_count.numpy()[0])
        observed.update(names[i] for i in contacts.soft_contact_shape.numpy()[:n])
    ids,_ = env.robot.find_joints('astribot_gripper_right_joint_.*')
    motion = (env.robot.data.joint_pos.torch[:,ids]-q[:,ids]).abs().max().item()
    print('Newton jaw excursion (rad)', motion, 'cloth contact shapes', sorted(observed), flush=True)
    assert motion > .001 and any('gripper_right' in name for name in observed)


def main():
    import json
    import yaml
    from unittest.mock import patch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('preset', choices=['newton', 'newton_vbd'])
    p.add_argument('--variant', choices=['dry', 'wet'], default='dry')
    p.add_argument('--cameras', action='store_true', help='capture all three eval cameras at reset')
    args = p.parse_args()
    preset = args.preset
    if args.cameras:
        os.environ.pop('DISPLAY', None)
    if os.getenv('ROS_LOCALHOST_ONLY') != '1' or os.getenv('ROS_DOMAIN_ID') not in ('187','188'):
        raise RuntimeError('Use an isolated localhost test domain 187 or 188')
    source = ROOT/'config/experiments/evaluation/navy_towel.yaml'
    data = read_config(source)
    for key in ('scene', 'robot'):
        data[key]['ref'] = str((source.parent/data[key]['ref']).resolve())
    data['runtime']['simulation']['physics_preset'] = preset
    data['scene']['overrides']['objects']['towel']['asset']['variant'] = args.variant
    with tempfile.TemporaryDirectory() as tmp, patch(
            'src.simulation_config.scene_assets.read_glb', side_effect=FileNotFoundError('offline source')):
        config = Path(tmp)/'scene.yaml'
        config.write_text(yaml.safe_dump(data))
        cfg = build_experiment_simulation_config(resolve_experiment(config))
        from src.astribot_envs.astribot_isaaclab_env import AstribotIsaacLabEnv
        cfg.update(mode='rgb_array', managed_evaluation=True)
        if not args.cameras:
            cfg['camera_names'] = []
        env = AstribotIsaacLabEnv(cfg)
        try:
            env.reset(seed=19)
            if args.cameras:
                import base64
                import cv2
                frames = env.managed_snapshot(capture_images=True)['images']
                assert set(frames) == {'head_rgbd', 'left_wrist_rgbd', 'right_wrist_rgbd'}
                for frame in frames.values():
                    rgb = cv2.imdecode(np.frombuffer(base64.b64decode(frame['data_base64']), np.uint8), cv2.IMREAD_COLOR)
                    assert rgb.shape == (frame['height'], frame['width'], 3) and rgb.std() > 2
                print('PASS three managed RGB cameras', preset, flush=True)
            start = env.evaluation_state()['objects']['towel']
            joints = env.get_joint_positions(env.robot_joint_map['astribot_head'])
            command = {'astribot_head': {'position': [joints[0]+.06, joints[1]], 'velocity': [0.,0.]}}
            for step in range(100):
                env.managed_step(command)
                if step in (0, 99):
                    state = env.evaluation_state()['objects']['towel']
                    z = state['simulation_bounds_world']['min'][2]
                    print(json.dumps(dict(preset=preset, step=step+1, lowest_m=z)), flush=True)
                    assert np.isfinite(z) and .72 < z < .77
            assert abs(env.get_joint_positions(env.robot_joint_map['astribot_head'])[0]-joints[0]) > .01
            env.reset(seed=19)
            restored = env.evaluation_state()['objects']['towel']
            np.testing.assert_allclose(start['pose_world'], restored['pose_world'], atol=1e-4)
            check_fold(env, preset, command)
            if preset in ('newton', 'newton_vbd'):
                env.reset(seed=19)
                check_jaw_contact(env, command)
            print('PASS towel drop, self-contact, S1 joint response and seeded reset', preset, args.variant, flush=True)
        except BaseException:
            import traceback
            traceback.print_exc()
            raise
        else:
            env.close()


if __name__ == '__main__':
    main()
