"""Check the correspondence between the real recordings and the fixed eval inputs."""
import json
from pathlib import Path

import numpy as np
import pytest

from src.evaluation.managed import validate_managed_config
from src.simulation_config.experiment_config import resolve_experiment
from src.simulation_config.scene_profile import build_experiment_simulation_config


EVALUATION = Path(__file__).resolve().parents[2] / 'config/experiments/evaluation'


@pytest.mark.parametrize(('task', 'assets'), [
    ('cap_pen', {'pen': 'whiteboard_pen_nocap', 'cap': 'bigai'}),
    ('swap_food_v2', {'plate': 'pink_plate', 'burger': 'hamburger', 'donut': 'donut'}),
    ('put_block_back', {'green': 'green_bone_dish', 'block': 'blue_cylinder',
                        'blue_left': 'blue_bone_dish', 'blue_middle': 'blue_bone_dish',
                        'blue_right': 'blue_bone_dish'}),
    ('hit_the_block', {'cover_left': 'white_box_cover', 'cover_right': 'white_box_cover',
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
        source_task = 'hammer_under_box_hit_cuboid' if task == 'hit_the_block' else task
        assert row['source'] == f'real_eval-{source_task}-{run}_episode_abs_{episode}.hdf5'
        resolved = resolve_experiment(folder / filename)
        config = build_experiment_simulation_config(resolved)
        validate_managed_config(resolved, config)
        sections = resolved['sections']
        assert sections['task']['reset'] is None
        assert sections['output']['root'] == f'outputs/evaluation/{folder.name}/{run}/{episode:02}'
        assert config['use_fabric'] is False
        assert Path(config['scene_simulation']['background']['usd_path']).name == 'black_enclosure.usda'
        objects = {s['name']: s for s in config['scene_objects']}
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
        if task == 'hit_the_block':
            covered = 'cover_left' if episode < 5 else 'cover_right'
            assert row['hammer_under'] == covered
            assert np.linalg.norm(xy['hammer'] - xy[covered]) < .025
            assert np.linalg.norm(xy['cover_left'] - xy['cover_right']) > .2
            assert objects[covered]['asset']['physics']['collision'] == 'sdf'
            assert objects['hammer']['bounds_world']['max'][2] < objects[covered]['bounds_world']['max'][2]


@pytest.mark.parametrize('task', ['penholder', 'press_button', 'item_classification'])
def test_photo_numbered_fixed_layouts_match_sync_episodes(task):
    folder = EVALUATION / (task + '_fixed')
    rows = json.loads((folder / 'review/annotations.json').read_text())['layouts']
    assert len(rows) == 10
    assert {row['config'] for row in rows} == {p.name for p in folder.glob('[0-9]*.json')}
    assert not (folder / 'pi05-id').exists()
    for episode, row in enumerate(rows):
        recording = row['real_eval']
        assert recording['episode'] == episode
        assert recording['source'] == f'real_eval-{task}-pi05_sync-id_episode_abs_{episode}.hdf5'
        assert len(bytes.fromhex(recording['sha256_rgb24'])) == 32
        resolved = resolve_experiment(folder / row['config'])
        validate_managed_config(resolved, build_experiment_simulation_config(resolved))
