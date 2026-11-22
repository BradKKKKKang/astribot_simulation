"""Check the correspondence between the real recordings and the fixed eval inputs."""
import json
from pathlib import Path

import numpy as np
import pytest

from src.evaluation.managed import validate_managed_config
from src.simulation_config.experiment_config import resolve_experiment
from src.simulation_config.scene_profile import build_experiment_simulation_config


EVALUATION = Path(__file__).resolve().parents[2] / 'config/experiments/evaluation'


@pytest.mark.parametrize(('task', 'id_count', 'assets'), [
    ('cap_pen', 11, {'pen': 'whiteboard_pen_nocap', 'cap': 'bigai'}),
    ('swap_food_v2', 14, {'plate': 'pink_plate', 'burger': 'hamburger', 'donut': 'donut'}),
    ('put_block_back', 11, {'green': 'green_bone_dish', 'block': 'blue_cylinder',
                            'blue_left': 'blue_bone_dish', 'blue_middle': 'blue_bone_dish',
                            'blue_right': 'blue_bone_dish'}),
])
def test_fixed_real_eval_episodes(task, id_count, assets):
    folder = EVALUATION / (task + '_fixed')
    records = json.loads((folder / 'review/annotations.json').read_text())
    expected = {f'{run}/{i:02}.yaml' for run, count in [('pi05-id', id_count), ('pi05_sync-id', 10)]
                for i in range(count)}
    assert {p.relative_to(folder).as_posix() for p in folder.glob('pi05*/*.yaml')} == expected
    assert sorted(r['config'] for r in records) == sorted(expected)

    for row in records:
        filename = Path(row['config'])
        run, episode = filename.parent.name, int(filename.stem)
        assert row['source'] == f'real_eval-{task}-{run}_episode_abs_{episode}.hdf5'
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
