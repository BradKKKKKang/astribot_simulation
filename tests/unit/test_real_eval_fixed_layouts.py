"""Check the correspondence between the real recordings and the fixed eval inputs."""
import json
from pathlib import Path
from shutil import copytree

import numpy as np
import pytest

from src.evaluation.managed import validate_managed_config
from src.simulation_config.experiment_config import read_config, resolve_experiment
from src.simulation_config.glb_geometry import rotation_matrix
from src.simulation_config.poses import relative_pose
from src.simulation_config.scene_assets import placement_vertices
from src.simulation_config.scene_profile import build_experiment_simulation_config


EVALUATION = Path(__file__).resolve().parents[2] / 'config/experiments/evaluation'


@pytest.mark.parametrize(('task', 'assets'), [
    ('cap_pen', {'pen': 'whiteboard_pen_nocap', 'cap': 'bigai'}),
    ('swap_food_v2', {'plate': 'pink_plate', 'burger': 'hamburger', 'donut': 'donut'}),
    ('put_block_back', {'green': 'green_bone_dish', 'block': 'blue_cylinder',
                        'blue_left': 'blue_bone_dish', 'blue_middle': 'blue_bone_dish',
                        'blue_right': 'blue_bone_dish'}),
    ('hammer_under_box', {'cover_left': 'white_box_cover', 'cover_right': 'white_box_cover',
                          'block': 'green_cube', 'hammer': 'hammer'}),
])
def test_fixed_real_eval_episodes(task, assets):
    folder = EVALUATION / (task + '_fixed')
    records = json.loads((folder / 'review/annotations.json').read_text())
    expected = {f'pi05_sync-id/{i:02}.yaml' for i in range(10)}
    assert {p.relative_to(folder).as_posix() for p in folder.glob('pi05*/*.yaml')} == expected
    assert sorted(r['config'] for r in records) == sorted(expected)

    for row in records:
        filename = Path(row['config'])
        run, episode = filename.parent.name, int(filename.stem)
        source_task = 'hammer_under_box_hit_cuboid' if task == 'hammer_under_box' else task
        assert row['source'] == f'real_eval-{source_task}-{run}_episode_abs_{episode}.hdf5'
        assert read_config(folder / filename)['task'] == {'ref': f'../../../../tasks/{task}_fixed.yaml'}
        resolved = resolve_experiment(folder / filename)
        config = build_experiment_simulation_config(resolved)
        sections = resolved['sections']
        if 'initial_pose' in sections['task']:
            validate_managed_config(resolved, config)
        else:
            with pytest.raises(ValueError, match=r'managed evaluation requires task\.initial_pose'):
                validate_managed_config(resolved, config)
        assert sections['task']['reset'] is None
        assert sections['output']['root'] == f'outputs/evaluation/{folder.name}/{run}/{episode:02}'
        assert config['use_fabric'] is False
        objects = {s['name']: s for s in config['scene_objects']}
        background = config['scene_simulation']['background']
        assert Path(background['usd_path']).name == 'eval_bench.usda'
        assert background['position'] + background['quaternion_wxyz'] == objects['table']['pose_world']
        assert background['scale'] == objects['table']['scale']
        assert {n: o['asset']['name'] for n, o in objects.items()} == {'table': 'white_table', **assets}
        assert objects['table']['bounds_world']['max'][2] == pytest.approx(.75)
        xy = {n: np.array(o['pose_world'][:2]) for n, o in objects.items()}

        if task == 'swap_food_v2':
            on = row['on_plate']
            off = 'burger' if on == 'donut' else 'donut'
            assert np.linalg.norm(xy[on] - xy['plate']) < .045
            assert np.linalg.norm(xy[off] - xy['plate']) > .15
            assert objects[on]['bounds_world']['min'][2] > objects[off]['bounds_world']['min'][2]
        if task == 'put_block_back':
            distances = {n: np.linalg.norm(xy[n] - xy['block']) for n in assets if 'dish' in assets[n]}
            assert min(distances, key=distances.get) == row['start_dish']
            assert min(distances.values()) < .045
        if task == 'cap_pen':
            assert np.linalg.norm(xy['pen'] - xy['cap']) > .12
            pen_bounds = objects['pen']['bounds_world']
            assert pen_bounds['max'][2] - pen_bounds['min'][2] < .02
        if task == 'hammer_under_box':
            covered = 'cover_left' if episode < 5 else 'cover_right'
            assert row['hammer_under'] == covered
            assert xy['cover_left'][1] - xy['cover_right'][1] > .2
            assert np.linalg.norm(xy['hammer'] - xy[covered]) < .025
            cover, hammer = objects[covered], objects['hammer']
            assert cover['asset']['physics']['collision'] == 'convex_decomposition'
            assert hammer['asset']['physics']['collision'] == 'convex_decomposition'
            pose = relative_pose(cover['pose_world'], hammer['pose_world'])
            vertices = placement_vertices(hammer['asset'], hammer['scale'])
            in_cover = vertices @ rotation_matrix(pose[3:]).T + pose[:3]
            # Bounds just inside the end walls, side walls and roof of the metric cover USD.
            assert np.all(np.abs(in_cover[:, :2]) < [.0945, .0336])
            assert in_cover[:, 2].max() < .0147
            tabletop = objects['table']['bounds_world']['max'][2]
            assert hammer['bounds_world']['min'][2] == pytest.approx(tabletop + .001)


@pytest.mark.parametrize('pose_name', ['real_eval_init_pose', 'real_eval_init_pose_2'])
def test_select_recorded_pose_for_fixed_layouts(tmp_path, pose_name):
    config_dir = EVALUATION.parents[1]
    tasks = tmp_path / 'tasks'
    copytree(config_dir / 'tasks', tasks)
    for directory in ('scenes', 'robots'):
        (tmp_path / directory).symlink_to(config_dir / directory, target_is_directory=True)
    preset = f'initial_poses/{pose_name}.yaml'
    (tasks / 'fixed_eval_initial_pose.yaml').write_text(f'ref: {preset}\n')
    expected_pose = read_config(tasks / preset)['initial_pose']
    assert Path(expected_pose['source']['hdf5']).stem == pose_name
    assert expected_pose['source']['frame_index'] == 0

    for group in ('cap_pen_fixed', 'hammer_under_box_fixed', 'put_block_back_fixed', 'swap_food_v2_fixed'):
        task_path = tasks / f'{group}.yaml'
        task = read_config(task_path)
        task['ref'] = 'fixed_eval_initial_pose.yaml'
        selected_pose = expected_pose
        if group == 'hammer_under_box_fixed':
            other = 'real_eval_init_pose_2' if pose_name == 'real_eval_init_pose' else 'real_eval_init_pose'
            task['ref'] = f'initial_poses/{other}.yaml'
            selected_pose = read_config(tasks / task['ref'])['initial_pose']
        task_path.write_text(json.dumps(task))
        source = EVALUATION / group / 'pi05_sync-id/00.yaml'
        episode = tmp_path / source.relative_to(config_dir)
        episode.parent.mkdir(parents=True)
        episode.write_bytes(source.read_bytes())
        resolved = resolve_experiment(episode)
        assert resolved['sections']['task']['initial_pose'] == selected_pose
        validate_managed_config(resolved, build_experiment_simulation_config(resolved))


@pytest.mark.parametrize(('task', 'preset'), [
    ('penholder', 'real_eval_init_pose'), ('press_button', 'real_eval_init_pose_2'),
    ('item_classification', 'real_eval_init_pose'),
])
def test_migrated_fixed_layouts_match_sync_episodes(task, preset):
    folder = EVALUATION / (task + '_fixed')
    run = folder / 'pi05_sync-id'
    members = read_config(run / 'batch.json')['members']
    assert members == [f'{i:02}.yaml' for i in range(10)]
    rows = read_config(folder / 'review/annotations.json')
    assert [row['config'] for row in rows] == [f'{run.name}/{f}' for f in members]
    assert not list(folder.glob('*.json'))

    tasks = EVALUATION.parents[1] / 'tasks'
    shared_pose = read_config(tasks / 'initial_poses' / (preset + '.yaml'))['initial_pose']
    bench = read_config(tasks.parent / 'scenes/fixed_eval_table.yaml')
    baseline = read_config(tasks / 'penholder.json') if task == 'penholder' else None
    for episode, row in enumerate(rows):
        assert row['source'] == f'real_eval-{task}-pi05_sync-id_episode_abs_{episode}.hdf5'
        assert (row['view'], row['frame'], len(bytes.fromhex(row['sha256_rgb24']))) == ('head', 0, 32)
        resolved = resolve_experiment(folder / row['config'])
        config = build_experiment_simulation_config(resolved)
        validate_managed_config(resolved, config)
        sections = resolved['sections']
        assert sections['task']['reset'] is None
        pose = sections['task']['initial_pose']
        if task == 'press_button' and episode == 7:
            expected = dict(shared_pose['joint_targets_rad'],
                            astribot_head=[-0.012526534121194168, 0.851917274206308])
            assert pose['joint_targets_rad'] == expected
        else:
            assert pose == shared_pose
        if baseline is not None:
            for key in ('stage_order', 'stages', 'success'):
                assert sections['task'][key] == baseline[key]
        assert sections['output']['root'] == f'outputs/evaluation/{folder.name}/{run.name}/{episode:02}'
        assert config['use_fabric'] is False
        objects = {obj['name']: obj for obj in config['scene_objects']}
        assert set(row['objects']) == objects.keys() - {'table'}
        table = objects['table']
        assert table['scale'] == bench['overrides']['objects']['table']['scale']
        for name in row['objects']:
            assert objects[name]['bounds_world']['min'][2] == pytest.approx(.751)
        background = config['scene_simulation']['background']
        assert Path(background['usd_path']).name == 'eval_bench.usda'
        assert background['position'] + background['quaternion_wxyz'] == table['pose_world']
        assert background['scale'] == table['scale']
