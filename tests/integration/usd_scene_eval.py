"""Exercise published classification and folding assets through normal eval initialization and reset."""
import argparse
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import yaml

from src.simulation_config.asset_catalog import PRESETS
from src.simulation_config.experiment_config import read_config, resolve_experiment
from src.simulation_config.robot_profile import ROOT
from src.simulation_config.scene_profile import build_experiment_simulation_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=['classification', 'fold'])
    parser.add_argument('preset', choices=PRESETS)
    args = parser.parse_args()
    if os.getenv('ROS_LOCALHOST_ONLY') != '1' or os.getenv('ROS_DOMAIN_ID') not in ('185','186'):
        raise RuntimeError('Use an isolated localhost test domain 185 or 186')
    folder = ROOT / 'config/experiments/evaluation'
    source = folder / ('item_classification_fixed/pi05_sync-id/00.yaml' if args.experiment == 'classification' else 'fold_tshirt.json')
    config = read_config(source)
    for section in ('scene', 'robot', 'robot_placement', 'task', 'runtime'):
        if 'ref' in config[section]:
            config[section]['ref'] = str((source.parent / config[section]['ref']).resolve())
    config['runtime']['simulation']['physics_preset'] = args.preset
    with tempfile.TemporaryDirectory() as tmp, patch(
            'src.simulation_config.scene_assets.read_glb', side_effect=FileNotFoundError('offline source')):
        path = Path(tmp) / 'experiment.yaml'
        path.write_text(yaml.safe_dump(config))
        cfg = build_experiment_simulation_config(resolve_experiment(path))
        cfg.update(mode='rgb_array', camera_names=[], managed_evaluation=True)
        cfg.pop('third_person_camera', None)
        from src.astribot_envs.astribot_isaaclab_env import AstribotIsaacLabEnv
        env = AstribotIsaacLabEnv(cfg)
        env.reset(seed=42)
        for _ in range(40):
            env.managed_step({})
        states = env.evaluation_state()['objects']
        expected = {spec['name'] for spec in cfg['scene_objects']}
        assert set(states) == expected
        for name, state in states.items():
            pose = state['pose_world']
            assert np.isfinite(pose).all(), (name, pose)
            if args.experiment == 'classification' and name != 'table':
                assert .68 < pose[2] < .95, (name, pose)
        print('PASS', args.experiment, args.preset, sorted(states), flush=True)
        env.close()


if __name__ == '__main__':
    main()
