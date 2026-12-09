"""Fixed batches reuse one scene and retain each member's reset identity."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from src.evaluation.managed import ManagedEvaluation, validate_managed_config
from src.simulation_config.experiment_config import fingerprint, read_config, resolve_experiment
from src.simulation_config.scene_profile import build_experiment_simulation_config
from tests.unit.test_managed_evaluation import Environment, batch, complete, request


CONFIGS = Path(__file__).resolve().parents[2] / 'config/experiments/evaluation'


@pytest.mark.parametrize('directory,steps', [
    ('build_with_blocks_fixed/pi05_sync-id', 8000),
    ('flatten_towel_fixed/pi05_sync-id', 12000),
    ('wooden_seal_fixed/pi05_sync-id', 4500),
    ('penholder_fixed/pi05_sync-id', 6000), ('item_classification_fixed/pi05_sync-id', 6500),
    ('press_button_fixed/pi05_sync-id', 6500),
    ('cap_pen_fixed/pi05_sync-id', 3000), ('hammer_under_box_fixed/pi05_sync-id', 6000),
])
def test_shipped_batches_pin_ten_ordered_single_layouts(directory, steps):
    folder = CONFIGS / directory
    resolved = resolve_experiment(folder / 'batch.json')
    config = build_experiment_simulation_config(resolved)
    validate_managed_config(resolved, config)
    controller = ManagedEvaluation(resolved)
    desc = controller.submit({'schema_version': 1, 'op': 'describe', 'request_id': 'desc'})['result']
    layouts = desc['evaluation']['layouts']
    assert desc['evaluation']['episodes'] == len(layouts) == 10
    assert desc['evaluation']['max_steps'] == steps
    assert desc['config_fingerprint'] == fingerprint(resolved['sections'])
    paths = sorted(folder.glob('[0-9][0-9]*'))
    assert len(paths) == len(layouts)
    for layout, path in zip(layouts, paths):
        sections = resolve_experiment(path)['sections']
        assert layout == {'name': sections['name'], 'seed': 0, 'fingerprint': fingerprint(sections)}
    for options in controller.reset_options:
        assert 'table' not in options['fixed_layout']['objects']
    assert controller.reset_options[0] != controller.reset_options[1]


def test_wooden_seal_batch_restores_pads_and_recorded_starting_surface():
    batch = resolve_experiment(CONFIGS / 'wooden_seal_fixed/pi05_sync-id/batch.json')
    controller = ManagedEvaluation(batch)
    starts = ['left'] * 2 + ['middle'] * 2 + ['right'] * 4 + ['left', 'middle']
    assert len(batch['members']) == len(controller.reset_options) == len(starts)
    for member, options, side in zip(batch['members'], controller.reset_options, starts):
        objects = member['sections']['scene']['objects']
        poses = options['fixed_layout']['objects']
        assert set(poses) == {'green_left', 'green_middle', 'green_right', 'blue', 'wooden_seal'}
        assert objects['wooden_seal']['placement']['frame'] == f'green_{side}.top'
        for name in poses.keys() - {'wooden_seal'}:
            assert objects[name]['asset']['physics']['body_type'] == 'kinematic'


def pen_layout_batch(tmp_path, count=2, max_steps=1):
    source = CONFIGS / 'penholder_fixed/pi05_sync-id'
    manifest = json.loads((source / 'batch.json').read_text())
    source_files = manifest['members']
    manifest['members'] = [f'{i:02}.yaml' for i in range(count)]
    manifest['output']['root'] = str(tmp_path / 'summary')
    for i, filename in enumerate(manifest['members']):
        member = read_config(source / source_files[i % len(source_files)])
        member['name'] = f'pen_layout_{i:02}'
        for key in ('robot', 'robot_placement', 'task', 'scene'):
            member[key]['ref'] = str((source / member[key]['ref']).resolve())
        member['output']['root'] = str(tmp_path / member['name'])
        member['runtime']['evaluation']['max_steps'] = max_steps
        (tmp_path / filename).write_text(yaml.safe_dump(member))
    path = tmp_path / 'batch.json'
    path.write_text(json.dumps(manifest))
    return path


def test_two_layouts_use_member_evaluator_seed_trace_and_output(tmp_path):
    resolved = resolve_experiment(pen_layout_batch(tmp_path))
    controller = ManagedEvaluation(resolved)

    class FixedEnvironment(Environment):
        def reset(self, seed, options):
            super().reset(seed)
            self.x = options['fixed_layout']['objects']['pen']['pose_world'][0]

    env = FixedEnvironment()
    env.parts = controller.parts
    run_dirs = set()
    for episode, member in enumerate(resolved['members'], 1):
        snap = complete(controller, env, request(controller, 'reset', episode=episode, seed=0))['snapshot']
        layout = resolved['sections']['layouts'][episode - 1]
        assert snap['step_id'] == 0 and snap['layout'] == layout
        assert snap['images'] and snap['reset_layout']['pen']['pose_world'][0] == env.x
        assert len(env.resets) == episode
        assert complete(controller, env, batch(controller, 1, episode=episode))['snapshot']['terminal']['done']
        root = Path(member['sections']['output']['root'])
        record_path = next(root.glob('*/episode-*.json'))
        run_dirs.add(record_path.parent.name)
        record = json.loads(record_path.read_text())
        assert record['layout'] == layout and record['name'] == layout['name']
        assert record['reset_layout'] == snap['reset_layout']
        trace = Path(record['diagnostic_artifacts']['steps'])
        assert root in trace.parents
        metadata = json.loads(trace.read_text().splitlines()[0])
        assert metadata['resolved_config'] == member and metadata['layout'] == layout
    assert env.resets == [0, 0]
    summary_path = next((tmp_path / 'summary').glob('*/summary.json'))
    run_dirs.add(summary_path.parent.name)
    assert len(run_dirs) == 1
    summary = json.loads(summary_path.read_text())
    assert [item['layout'] for item in summary['episodes']] == resolved['sections']['layouts']
    assert controller.records[0]['reset_layout'] != controller.records[1]['reset_layout']


def test_batch_pins_member_changes_and_rejects_a_different_static_scene(tmp_path):
    path = pen_layout_batch(tmp_path)
    before = resolve_experiment(path)
    manifest = json.loads(path.read_text())
    manifest['members'].reverse()
    path.write_text(json.dumps(manifest))
    assert fingerprint(resolve_experiment(path)['sections']) != fingerprint(before['sections'])
    second = tmp_path / manifest['members'][1]
    member = read_config(second)
    member['runtime']['evaluation']['seed'] = 1
    second.write_text(yaml.safe_dump(member))
    changed = resolve_experiment(path)
    assert changed['sections']['layouts'][1] != before['sections']['layouts'][0]
    member['scene']['overrides']['objects']['table'] = {'placement': {'xy': [.61, 0.]}}
    second.write_text(yaml.safe_dump(member))
    with pytest.raises(ValueError, match='shared fixed batch scene'):
        resolve_experiment(path)


def test_button_head_feedback_and_hold_targets_switch_07_08_09(monkeypatch):
    torch = pytest.importorskip('torch')
    from tests.unit.test_isaaclab_gripper import load_env_class
    cls = load_env_class(monkeypatch)
    env = object.__new__(cls)
    controller = ManagedEvaluation(resolve_experiment(CONFIGS / 'press_button_fixed/pi05_sync-id/batch.json'))
    part = 'astribot_head'
    names = controller.parts[part]['joint_names']
    env.dt, env.physics_substeps, env.task_reset = .01, 2, None
    env.robot_profile_data = {'grippers': {}}
    env.robot_dict = {part: SimpleNamespace()}
    env.robot_joint_map = {part: names}
    env.resolved_robot_placement = {'articulation_root_pose_world': [0, 0, 0, 1, 0, 0, 0],
                                    'initial_joint_positions': dict.fromkeys(names, 0.)}
    env.scene_object_keys = {'dynamic': {}, 'deformable': {}}
    env.scene, env.sim, env.robot = Mock(), Mock(), Mock()
    env.robot.data.joint_names = list(reversed(names))
    for field, size in [('default_root_pose', 7), ('default_root_vel', 6),
                        ('default_joint_pos', 2), ('default_joint_vel', 2)]:
        setattr(env.robot.data, field, SimpleNamespace(torch=torch.zeros(1, size)))
    seen = []
    for index in (6, 7, 8):
        env._restore_initial_state(**controller.reset_options[index])
        env.sim.step.assert_called_once_with(render=False)
        env.sim.step.reset_mock()
        targets = controller.members[index]['sections']['task']['initial_pose']['joint_targets_rad'][part]
        written, velocity = env.robot.write_joint_state_to_sim.call_args.args
        assert written[0].tolist() == pytest.approx(targets[::-1])
        assert torch.count_nonzero(velocity) == 0
        assert torch.equal(env.robot.set_joint_position_target.call_args.args[0], written)
        assert env.robot_dict[part].joint_position_command == targets
        seen.append(targets)
    assert seen[0] == seen[2] and seen[0] != seen[1]
