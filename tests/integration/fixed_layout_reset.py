"""Check consecutive fixed resets and their first camera frames in one Isaac instance."""
import argparse
import base64
import os

import cv2
import numpy as np

from src.evaluation.managed import ManagedEvaluation, validate_managed_config
from src.simulation_config.experiment_config import resolve_experiment
from src.simulation_config.glb_geometry import rotation_matrix
from src.simulation_config.robot_profile import ROOT
from src.simulation_config.scene_assets import load_initial_nodal_state
from src.simulation_config.scene_profile import build_experiment_simulation_config


def main():
    experiments = ROOT / 'config/experiments/evaluation'
    batches = {path.relative_to(experiments).parts[0].removesuffix('_fixed'): path
               for path in experiments.glob('*_fixed/**/batch.json')}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=sorted(batches))
    group = parser.parse_args().group
    if os.environ.get('ROS_LOCALHOST_ONLY') != '1' or not os.environ.get('ROS_DOMAIN_ID'):
        parser.error('use an isolated localhost ROS domain')
    batch = resolve_experiment(batches[group])
    cfg = build_experiment_simulation_config(batch)
    validate_managed_config(batch, cfg)
    cfg['mode'] = 'rgb_array'
    controller = ManagedEvaluation(batch)

    from src.astribot_envs.astribot_isaaclab_env import AstribotIsaacLabEnv
    env = AstribotIsaacLabEnv(cfg)
    try:
        for member, options in zip(controller.members, controller.reset_options):
            sections = member['sections']
            env.reset(seed=sections['runtime']['evaluation']['seed'], options=options)
            snapshot = env.managed_snapshot(capture_images=True)
            initial = sections['task']['initial_pose']
            targets = dict(initial['joint_targets_rad'])
            for side, percent in initial['gripper_percent'].items():
                targets['astribot_gripper_' + side] = [percent]
            for part, target in targets.items():
                np.testing.assert_allclose(snapshot['joints'][part]['position'], target, atol=2e-5)
                np.testing.assert_allclose(snapshot['joints'][part]['velocity'], 0., atol=2e-5)
            objects = env.evaluation_state()['objects']
            for name, target in options['fixed_layout']['objects'].items():
                actual, expected = objects[name]['pose_world'], target['pose_world']
                if 'initial_nodal_state' in target:
                    local = load_initial_nodal_state(target['initial_nodal_state'])
                    world = local @ rotation_matrix(expected[3:]).T + expected[:3]
                    bounds = objects[name]['simulation_bounds_world']
                    np.testing.assert_allclose(bounds['min'], world.min(0), rtol=0, atol=1e-4)
                    np.testing.assert_allclose(bounds['max'], world.max(0), rtol=0, atol=1e-4)
                    assert np.isfinite(actual).all()
                else:
                    np.testing.assert_allclose(actual[:3], expected[:3], atol=1e-4)
                    np.testing.assert_allclose(abs(np.dot(actual[3:], expected[3:])), 1., atol=1e-5)
            assert set(snapshot['images']) == set(cfg['camera_names'])
            for frame in snapshot['images'].values():
                data = np.frombuffer(base64.b64decode(frame['data_base64']), dtype=np.uint8)
                image = cv2.imdecode(data, cv2.IMREAD_COLOR)
                assert image.shape == (frame['height'], frame['width'], 3) and image.std() > 2
            env.managed_step({})
            print('PASS', sections['name'], flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    else:
        env.close()


if __name__ == '__main__':
    main()
