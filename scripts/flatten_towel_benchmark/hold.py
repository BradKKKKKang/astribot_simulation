"""Record a one-second hold of each layout in one managed S1 environment."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from src.evaluation.managed import _fixed_reset_options
from src.simulation_config.experiment_config import resolve_experiment
from src.simulation_config.glb_geometry import rotation_matrix
from src.simulation_config.scene_profile import build_experiment_simulation_config
from . import FOLDERS, LAYOUTS


def record(preset, directory):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0' or os.environ.get('ROS_LOCALHOST_ONLY') != '1':
        raise ValueError('Run the hold on GPU 0 with loopback ROS')
    from src.astribot_envs.astribot_isaaclab_env import AstribotIsaacLabEnv
    members = resolve_experiment(LAYOUTS / FOLDERS[preset] / 'batch.json')['members']
    config = build_experiment_simulation_config(members[0])
    config.update(camera_names=[], managed_evaluation=True, mode='rgb_array', physics_device='cuda:0')
    config.pop('third_person_camera', None)
    directory.mkdir(exist_ok=True, parents=True)
    env = AstribotIsaacLabEnv(config)
    try:
        from pxr import Usd
        import torch
        asset = next(o['asset'] for o in config['scene_objects'] if o['name'] == 'towel')
        stage = Usd.Stage.Open(asset['geometry_path'])
        mesh = stage.GetPrimAtPath('/Asset/Simulation')
        faces = np.asarray(mesh.GetAttribute('faceVertexIndices').Get()).reshape(-1, 3)
        body = env.scene[env.scene_object_keys['deformable']['towel']['key']]

        def positions():
            return body.data.nodal_pos_w.torch[0].cpu().numpy().copy()

        for i, member in enumerate(members):
            options = _fixed_reset_options(member)
            env.reset(seed=member['sections']['runtime']['evaluation']['seed'], options=options)
            layout = options['fixed_layout']['objects']['towel']
            with np.load(layout['initial_nodal_state']['path']) as state:
                local = state['positions_m']
            pose = layout['pose_world']
            expected = local @ rotation_matrix(pose[3:]).T + pose[:3]
            xyz = [positions()]
            reset_error = np.linalg.norm(expected - xyz[0], axis=1).max()
            reset_speed = body.data.nodal_vel_w.torch.abs().max().item()
            if reset_error > 1e-5 or reset_speed > 1e-5:
                raise ValueError(f'Layout {i} nodal reset error {reset_error} m, velocity {reset_speed} m/s')
            joints = env.robot.data.joint_pos.torch.clone()
            command = {part: {'position': env.get_joint_positions(names), 'velocity': [0.] * len(names)}
                       for part, names in env.robot_joint_map.items()}
            elapsed, joint_motion = [], []
            for _ in range(100):
                start = perf_counter()
                env.managed_step(command)
                torch.cuda.synchronize()
                elapsed.append(perf_counter() - start)
                xyz.append(positions())
                joint_motion.append((joints - env.robot.data.joint_pos.torch).abs().max().item())
            np.savez_compressed(directory / f'{i:02}.npz', xyz=xyz, faces=faces, elapsed=elapsed,
                                joint_motion=joint_motion, reset_error=reset_error, reset_speed=reset_speed)
            print(f'{preset} layout {i:02} completed', flush=True)
        (directory / 'config.json').write_text(json.dumps({
            'usd_sha256': asset['sha256'], 'geometry_sha256': asset['geometry_sha256'],
            'material': asset['material_config'], 'profile': asset.get('stiffgipc'),
            'dt': env.dt, 'physics_substeps': env.physics_substeps,
        }, indent=2) + '\n')
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('preset', choices=FOLDERS)
    parser.add_argument('samples', type=Path, help='Directory for benchmark trajectories')
    args = parser.parse_args()
    record(args.preset, args.samples / args.preset)
