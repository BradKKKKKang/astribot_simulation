"""Geometry support placement, asset provenance and independent USD scene bodies."""
import builtins
import copy
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from types import ModuleType
from types import SimpleNamespace

import numpy as np
import pytest

from src.simulation_config.experiment_config import _section, read_json
from src.simulation_config.glb_geometry import read_glb, rotation_matrix
from src.simulation_config.scene_assets import (
    expand_scene_assets, resolve_scene_objects, transformed_primitives, validate_asset,
)

ROOT = Path(__file__).resolve().parents[2]


def write_glb(path, vertices, node=None):
    vertices = np.asarray(vertices, dtype='<f4')
    binary = vertices.tobytes()
    doc = {'asset': {'version': '2.0'}, 'buffers': [{'byteLength': len(binary)}],
           'bufferViews': [{'buffer': 0, 'byteLength': len(binary)}],
           'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': len(vertices), 'type': 'VEC3'}],
           'meshes': [{'primitives': [{'attributes': {'POSITION': 0}}]}],
           'nodes': [{'mesh': 0, 'name': 'panel', **(node or {})}], 'scenes': [{'nodes': [0]}]}
    encoded = json.dumps(doc).encode()
    encoded += b' ' * (-len(encoded) % 4)
    data = (struct.pack('<4sII', b'glTF', 2, 28 + len(encoded) + len(binary))
            + struct.pack('<II', len(encoded), 0x4e4f534a) + encoded
            + struct.pack('<II', len(binary), 0x004e4942) + binary)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def profile(path, vertices=None, *, static=False, node=None):
    vertices = vertices if vertices is not None else [[-.03, -.01, -.1], [.03, -.01, -.1], [0, .02, .1]]
    digest = write_glb(path, vertices, node)
    return {'name': path.stem, 'source': {'path': str(path), 'sha256': digest},
            'source_transform': {'quaternion_wxyz': [1, 0, 0, 0], 'scale': [1, 1, 1]},
            'physics': {'body_type': 'static' if static else 'dynamic',
                        'collision': 'triangle_mesh' if static else 'convex_hull', 'mass': .02}}


@pytest.fixture
def scene(tmp_path):
    table = profile(tmp_path/'table.glb', [[-1,-.5,.4], [1,-.5,.4], [1,.5,.4],
                     [-1,-.5,.4], [1,.5,.4], [-1,.5,.4], [-1,-.5,-.4], [1,-.5,-.4], [1,.5,-.4]], static=True)
    table['surfaces'] = {'tabletop': {'position': [0,0,.4], 'quaternion_wxyz': [1,0,0,0],
        'normal':[0,0,1], 'long_direction':[1,0,0], 'short_direction':[0,1,0],
        'geometry_node':'panel', 'usable_bounds':{'min':[-.9,-.4], 'max':[.9,.4]}}}
    pen = profile(tmp_path/'pen.glb')
    return {'objects': {
        'pen': {'asset':pen,'scale':[2,1,1.5], 'placement':{'frame':'table.tabletop','xy':[.2,0],
                 'quaternion_wxyz':[math.sqrt(.5),0,math.sqrt(.5),0], 'grounding':'geometry_min','clearance':.001}},
        'table': {'asset':table,'placement':{'frame':'world','xy':[1,2],
                 'quaternion_wxyz':[math.sqrt(.5),0,0,math.sqrt(.5)],'grounding':'geometry_min'}}}}


def test_grounding_uses_actual_rotated_scaled_geometry_and_parent_frame(scene):
    expanded = expand_scene_assets(scene, ROOT)
    objects = {o['name']:o for o in resolve_scene_objects(expanded)[0]}
    assert objects['table']['bounds_world']['min'][2] == pytest.approx(0)
    assert objects['pen']['bounds_world']['min'][2] == pytest.approx(.801)
    assert objects['pen']['pose_world'][:2] == pytest.approx([1,2.2])
    assert expanded['frames']['table.tabletop']['parent'] == 'table'
    # Independently project all transformed vertices, rather than assuming a half-height.
    pen = objects['pen']
    vertices = np.concatenate([p['vertices'] for p in transformed_primitives(pen['asset'], pen['scale'])])
    world = vertices @ rotation_matrix(pen['pose_world'][3:]).T + pen['pose_world'][:3]
    assert world[:,2].min() == pytest.approx(.801)


def test_read_glb_applies_node_transforms_and_rejects_changed_source(tmp_path):
    asset = profile(tmp_path/'node.glb', node={'translation':[3,4,5], 'scale':[2,3,4]})
    vertices = read_glb(asset['source']['path'])['primitives'][0]['vertices']
    assert vertices.min(0) == pytest.approx([2.94,3.97,4.6])
    asset['source']['sha256'] = '0'*64
    with pytest.raises(ValueError, match='digest changed'):
        validate_asset(asset)


@pytest.mark.parametrize('material', [{'metallic': -0.1}, {'roughness': 1.1},
                                     {'roughness': True}, {'roughness': float('nan')}, {'gloss': .5}])
def test_material_override_rejects_invalid_fields_and_values(tmp_path, material):
    asset = profile(tmp_path/'material.glb')
    asset['material'] = material
    with pytest.raises(ValueError, match='asset.material'):
        validate_asset(asset)


@pytest.mark.parametrize('matrix', [None, [], [[1, 0, 0]] * 2,
                                  [[1, 0], [0, 1], [0, 0]],
                                  [[True, 0, 0], [0, 1, 0], [0, 0, 1]],
                                  [[float('nan'), 0, 0], [0, 1, 0], [0, 0, 1]]])
def test_vertex_color_matrix_rejects_malformed_values(tmp_path, matrix):
    asset = profile(tmp_path/'material.glb')
    asset['material'] = {'vertex_color_matrix': matrix}
    with pytest.raises(ValueError, match='asset.material.vertex_color_matrix'):
        validate_asset(asset)


def test_vertex_color_adjustment_preserves_alpha_geometry_and_cached_source(tmp_path, monkeypatch):
    from src.simulation_config import scene_assets
    asset = profile(tmp_path/'colored.glb')
    source = read_glb(asset['source']['path'])
    colors = np.array([[.9, .5, .02, .4], [.7, .7, .7, 1], [1, 0, 0, .5]], dtype=np.float32)
    source['primitives'][0]['attributes']['COLOR_0'] = colors.copy()
    monkeypatch.setattr(scene_assets, 'asset_geometry', lambda _: source)
    baseline = transformed_primitives(asset)[0]
    asset['material'] = {'vertex_color_matrix': [[1, 0, 0], [0, .8, .2], [.08, 0, .92]]}
    validate_asset(asset)
    adjusted = transformed_primitives(asset)[0]
    result = adjusted['attributes']['COLOR_0']
    assert result[0, 1] < colors[0, 1]  # Yellow moves toward orange.
    assert result[0, 2] > colors[0, 2]  # Reduce saturation.
    np.testing.assert_allclose(result[1], colors[1])  # Neutral colors stay neutral.
    np.testing.assert_array_equal(result[:, 3], colors[:, 3])
    np.testing.assert_array_equal(adjusted['vertices'], baseline['vertices'])
    np.testing.assert_array_equal(adjusted['faces'], baseline['faces'])
    np.testing.assert_array_equal(source['primitives'][0]['attributes']['COLOR_0'], colors)
    np.testing.assert_array_equal(transformed_primitives(asset)[0]['attributes']['COLOR_0'], result)
    asset.pop('material')
    np.testing.assert_array_equal(transformed_primitives(asset)[0]['attributes']['COLOR_0'], colors)


def test_material_override_is_written_to_usd_without_changing_geometry(tmp_path):
    Usd = pytest.importorskip('pxr.Usd')
    from pxr import UsdShade
    from src.sim_assets_tools.usd_geometry import write_geometry
    asset = profile(tmp_path/'material.glb', static=True)
    asset['material'] = {'metallic': 0., 'roughness': .55}
    path = tmp_path/'material_geom.usd'
    write_geometry(path, asset, 'none')
    stage = Usd.Stage.Open(str(path))
    shader = UsdShade.Shader(stage.GetPrimAtPath('/Asset/Materials/m_None_0/Surface'))
    assert shader.GetInput('metallic').Get() == 0.
    assert shader.GetInput('roughness').Get() == pytest.approx(.55)
    assert tuple(shader.GetInput('diffuseColor').Get()) == (1., 1., 1.)


def test_rotated_height_uses_vertices_instead_of_aabb_corners(tmp_path):
    asset = profile(tmp_path/'triangle.glb', [[1,0,1],[0,1,0],[0,0,0]])
    q = [math.cos(math.pi/8),0,math.sin(math.pi/8),0]
    scene = {'objects':{'shape':{'asset':asset,'placement':{'frame':'world','xy':[0,0],
                          'quaternion_wxyz':q,'grounding':'geometry_min'}}}}
    obj = expand_scene_assets(scene,tmp_path)['frames']['shape']
    # Every true vertex has z >= 0 after rotation; an AABB corner would give -sqrt(.5).
    assert obj['position'][2] == pytest.approx(0,abs=1e-7)
    assert resolve_scene_objects(scene)[0][0]['bounds_world']['min'][2] == pytest.approx(0)


def test_support_bounds_check_full_footprint_not_only_origin(scene):
    scene['objects']['pen']['placement']['xy'] = [.85,0]
    with pytest.raises(ValueError, match='beyond usable'):
        expand_scene_assets(scene, ROOT)
    scene['objects']['pen']['placement']['frame'] = 'pen.tabletop'
    with pytest.raises(ValueError, match='cyclic'):
        expand_scene_assets(scene, ROOT)


def test_usable_surface_corners_need_real_support(tmp_path, scene):
    asset = profile(tmp_path/'triangular_panel.glb', [[-1,-1,.4],[1,-1,.4],[0,1,.4]], static=True)
    asset['surfaces'] = copy.deepcopy(scene['objects']['table']['asset']['surfaces'])
    asset['surfaces']['tabletop']['usable_bounds'] = {'min':[-.5,-.5], 'max':[.5,.5]}
    with pytest.raises(ValueError, match='supporting top-face'):
        validate_asset(asset)


def test_nested_asset_and_scene_refs_use_each_declaration_directory(tmp_path, scene):
    base, child = tmp_path/'base', tmp_path/'child'
    base.mkdir(); child.mkdir()
    first = profile(base/'first.glb')
    first['source']['path'] = 'first.glb'
    (base/'asset.json').write_text(json.dumps(first))
    (child/'nested.json').write_text(json.dumps({'ref':'../base/asset.json'}))
    loaded = expand_scene_assets({'objects':{'pen':{'asset':{'ref':'nested.json'},
                       'placement':{'frame':'world','xy':[0,0],'grounding':'geometry_min'}}}},child)
    assert loaded['objects']['pen']['asset']['source']['path'] == str(base/'first.glb')
    second = profile(child/'second.glb', [[0,0,-.3],[.1,0,.1],[0,.1,.1]])
    second['source']['path'] = 'second.glb'
    (child/'asset.json').write_text(json.dumps(second))
    (base/'scene.json').write_text(json.dumps({'objects':{'pen':{'asset':{'ref':'asset.json'},
                         'placement':{'frame':'world','xy':[0,0],'grounding':'geometry_min'}}}}))
    (child/'scene.json').write_text(json.dumps({'ref':'../base/scene.json','overrides':{
                     'objects':{'pen':{'asset':{'ref':'asset.json'}}}}}))
    result = _section(read_json(child/'scene.json'), child, scene_assets=True)
    assert result['objects']['pen']['asset']['source']['path'] == str(child/'second.glb')
    assert result['frames']['pen']['position'][2] == pytest.approx(.3)
    override = {'ref':'nested.json','overrides':{'source':second['source']}}
    loaded['objects']['pen']['asset'] = override
    result = expand_scene_assets(loaded,child)
    assert result['objects']['pen']['asset']['source']['path'] == str(child/'second.glb')


def test_pure_asset_resolution_never_imports_runtime(monkeypatch, scene):
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.split('.')[0] in ('isaaclab','isaacsim','omni','pxr','rclpy','rospy'):
            raise AssertionError('runtime import: '+name)
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',guarded)
    expanded = expand_scene_assets(scene,ROOT)
    expanded['objects']['table']['placement']['xy'] = [3,4]
    updated = expand_scene_assets(expanded,ROOT)
    assert updated['frames']['pen']['position'][:2] == pytest.approx([3,4.2])


def real_scene():
    from src.simulation_config.asset_catalog import ASSETS_ROOT
    if not all((ASSETS_ROOT / name).is_file() for name in ('red_markpen.glb', 'yellow_penholder.glb')):
        pytest.skip('user-supplied GLB assets are not installed')
    path = ROOT/'config/scenes/penholder.json'
    return _section(read_json(path),path.parent,scene_assets=True)


def test_real_white_panel_geometry_and_scaled_objects():
    scene = real_scene()
    objects = {o['name']:o for o in resolve_scene_objects(scene)[0]}
    table, pen, holder = (objects[key] for key in ('table','pen','penholder'))
    assert table['bounds_world']['min'][2] == pytest.approx(0,abs=1e-7)
    top = table['bounds_world']['max'][2]
    assert top == pytest.approx(.75,abs=1e-7)
    assert np.subtract(table['bounds_world']['max'], table['bounds_world']['min']) == pytest.approx([.7, 1.4, .75])
    assert np.linalg.norm(scene['frames']['table']['position'][:2]) == pytest.approx(.6)
    assert pen['bounds_world']['min'][2] == pytest.approx(top+.001)
    # The cap is at local -Z; table yaw +90 maps its base heading to world +X.
    assert -rotation_matrix(pen['pose_world'][3:])[:, 2] == pytest.approx([1, 0, 0])
    assert holder['bounds_world']['min'][2] == pytest.approx(top+.001)
    assert holder['asset']['physics']['collision'] in ('sdf', 'convex_decomposition')


def test_penholder_reset_is_seeded_supported_and_separated():
    from src.simulation_config.experiment_config import resolve_experiment
    from src.simulation_config.task_reset import sample_task_objects
    real_scene()  # Skip when the external pen/holder assets are not installed.
    resolved = resolve_experiment(ROOT/'config/experiments/evaluation/penholder.json')
    scene, task = resolved['sections']['scene'], resolved['sections']['task']
    assert task['reset']['placement']['type'] == 'empirical'
    assert all(len(scene['objects'][name]['placement']['reset_xy_samples']) == 310
               for name in task['reset']['objects'])
    before = copy.deepcopy(scene)
    first = sample_task_objects(scene, task['reset'], np.random.default_rng(42))
    again = sample_task_objects(scene, task['reset'], np.random.default_rng(42))
    assert first == again
    assert scene == before
    positions, headings = [], []
    for seed in range(30):
        sampled = sample_task_objects(scene, task['reset'], np.random.default_rng(seed))
        assert set(sampled) == {'pen', 'penholder'}
        pen, holder = sampled['pen'], sampled['penholder']
        axis = -rotation_matrix(pen['pose_world'][3:])[:, 2]  # Cap-facing local -Z.
        assert axis[2] == pytest.approx(0, abs=1e-7)  # Pen stays flat on the table.
        headings.append(math.atan2(axis[1], axis[0]))
        assert abs(headings[-1]) <= math.radians(30) + 1e-7
        assert holder['pose_world'][3:] == pytest.approx(first['penholder']['pose_world'][3:])
        paired_rows = np.ones(310, dtype=bool)
        for name, item in sampled.items():
            low, high = np.array(item['bounds_world']['min']), np.array(item['bounds_world']['max'])
            assert low[2] == pytest.approx(.751)
            assert np.all(low[:2] >= [.27, -.68])
            assert np.all(high[:2] <= [.93, .68])
            # Independently undo the table's world XY [0.6, 0] and +90 degree yaw.
            x, y = item['pose_world'][:2]
            xy = np.array([y, .6 - x])
            limits = scene['objects'][name]['placement']['reset_xy_bounds']
            assert np.all(xy >= limits['min']) and np.all(xy <= limits['max'])
            observed = scene['objects'][name]['placement']['reset_xy_samples']
            paired_rows &= np.all(np.isclose(observed, xy, atol=1e-9, rtol=0), axis=1)
        assert paired_rows.any()  # Both objects must come from the same episode.
        a, b = pen['bounds_world'], holder['bounds_world']
        assert (np.any(np.array(a['max'])[:2] + .02 <= np.array(b['min'])[:2])
                or np.any(np.array(b['max'])[:2] + .02 <= np.array(a['min'])[:2]))
        positions.append(pen['pose_world'][:2])
    assert len({tuple(x) for x in positions}) > 20
    assert len(set(headings)) == 30
    assert min(headings) < 0 < max(headings)  # Swings left and right of forward.


@pytest.mark.parametrize('yaw_range', [None, [], [0], [0, 0], [90, -90],
                                       [True, 180], [0, float('inf')], [0, float('nan')]])
def test_reset_yaw_rejects_invalid_ranges(scene, yaw_range):
    from src.simulation_config.task_reset import validate_task_reset
    scene['objects']['pen']['placement']['reset_yaw_range_degrees'] = yaw_range
    reset = {'objects': ['pen'], 'placement': {'type': 'uniform_on_surface', 'surface': 'table.tabletop'}}
    with pytest.raises(ValueError, match='reset_yaw_range_degrees'):
        expand_scene_assets(scene, ROOT)
    with pytest.raises(ValueError, match='reset_yaw_range_degrees'):
        validate_task_reset(scene, reset)


@pytest.mark.parametrize('obstacle', [False, True])
def test_reset_yaw_rechecks_support_and_fixed_obstacle_before_accepting(scene, obstacle):
    from src.simulation_config.task_reset import sample_task_objects
    # At the edge, the initial long footprint is unsupported. Near a fixed
    # object, it overlaps. Turning 90 degrees makes either placement feasible.
    xy = [0, 0] if obstacle else [.8, 0]
    if obstacle:
        scene['objects']['holder'] = copy.deepcopy(scene['objects']['pen'])
        scene['objects']['holder']['placement']['xy'] = [.25, 0]
    scene['objects']['pen']['placement'].update(
        reset_yaw_range_degrees=[0, 180],
        reset_xy_bounds={'min': [-.1, -.1], 'max': [.85, .1]},
        reset_xy_samples=[xy])
    reset = {'objects': ['pen'], 'placement': {'type': 'empirical',
             'surface': 'table.tabletop', 'min_separation': .02, 'max_attempts': 2}}
    before = copy.deepcopy(scene)
    angles = iter([0, 90])
    sampled = sample_task_objects(scene, reset, SimpleNamespace(
        integers=lambda n: 0, uniform=lambda low, high: next(angles)))['pen']
    assert scene == before
    assert sampled['pose_world'][:2] == pytest.approx([1, 2 + xy[0]])
    # Table yaw +90 plus sampled yaw +90: local pen +Z points along world -X.
    assert rotation_matrix(sampled['pose_world'][3:])[:, 2] == pytest.approx([-1, 0, 0])
    assert sampled['bounds_world']['min'][2] == pytest.approx(.801)
    with pytest.raises(ValueError, match='max_attempts'):
        sample_task_objects(scene, reset, SimpleNamespace(
            integers=lambda n: 0, uniform=lambda low, high: 0))


@pytest.mark.parametrize('bounds', [
    {}, {'min': [0, 0], 'max': [1]}, {'min': [0, 0], 'max': [1, float('nan')]},
    {'min': [0, 0], 'max': [1, True]}, {'min': [0, 0], 'max': [1, 0]},
    {'min': [1, 0], 'max': [0, 1]}, {'min': [0, 0], 'max': [1, 1], 'z': .75},
])
def test_reset_xy_bounds_reject_invalid_limits(scene, bounds):
    scene['objects']['pen']['placement']['reset_xy_bounds'] = bounds
    with pytest.raises(ValueError, match='reset_xy_bounds'):
        expand_scene_assets(scene, ROOT)


def test_bounded_reset_requires_limits_and_never_falls_back_to_whole_table(scene):
    from src.simulation_config.task_reset import sample_task_objects, validate_task_reset
    reset = {'objects': ['pen'], 'placement': {'type': 'uniform_in_bounds', 'surface': 'table.tabletop'}}
    with pytest.raises(ValueError, match='requires placement.reset_xy_bounds'):
        validate_task_reset(scene, reset)
    scene['objects']['pen']['placement']['reset_xy_bounds'] = {'min': [2, 2], 'max': [3, 3]}
    with pytest.raises(ValueError, match='no supported placement'):
        sample_task_objects(scene, reset, np.random.default_rng(1))
    reset['placement']['type'] = 'uniform_on_surface'
    with pytest.raises(ValueError, match='requires uniform_in_bounds'):
        validate_task_reset(scene, reset)


def test_bounded_reset_clips_support_without_shrinking_origin_bounds_twice(scene):
    from src.simulation_config.task_reset import sample_task_objects
    reset = {'objects': ['pen'], 'placement': {'type': 'uniform_in_bounds', 'surface': 'table.tabletop'}}
    scene['objects']['pen']['placement']['reset_xy_bounds'] = {'min': [.70, .30], 'max': [.85, .39]}
    calls = []
    def uniform(low, high):
        calls.append((low.copy(), high.copy()))
        return high.copy()
    # The scaled/rotated pen footprint is [-.15, .15] x [-.01, .02].
    # Support permits origins up to [.75, .38], while the requested lower bound stays [.70, .30].
    result = sample_task_objects(scene, reset, SimpleNamespace(uniform=uniform))['pen']
    assert len(calls) == 1
    assert calls[0][0] == pytest.approx([.70, .30])
    assert calls[0][1] == pytest.approx([.75, .38])
    assert result['pose_world'][:2] == pytest.approx([1 - .38, 2 + .75])
    assert result['bounds_world']['min'][2] == pytest.approx(.801)
    assert result['pose_world'][3:] == pytest.approx([.5, -.5, .5, .5])
    # Changing the table height changes only the grounded Z, not the calibrated XY.
    scene['objects']['table']['scale'] = [1, 1, 2]
    taller = sample_task_objects(scene, reset, SimpleNamespace(uniform=uniform))['pen']
    assert taller['pose_world'][:2] == pytest.approx(result['pose_world'][:2])
    assert taller['bounds_world']['min'][2] == pytest.approx(1.601)


def test_bounded_reset_keeps_pair_separation_and_attempt_limit(scene):
    from src.simulation_config.task_reset import sample_task_objects
    scene['objects']['holder'] = copy.deepcopy(scene['objects']['pen'])
    for obj in ('pen', 'holder'):
        scene['objects'][obj]['placement']['reset_xy_bounds'] = {'min': [0, 0], 'max': [.001, .001]}
    reset = {'objects': ['pen', 'holder'], 'placement': {'type': 'uniform_in_bounds',
             'surface': 'table.tabletop', 'min_separation': .02, 'max_attempts': 2}}
    with pytest.raises(ValueError, match='max_attempts'):
        sample_task_objects(scene, reset, np.random.default_rng(1))


@pytest.fixture
def empirical_scene(scene):
    scene['objects']['holder'] = copy.deepcopy(scene['objects']['pen'])
    for name, frequent, rare in [('pen', [-.45, -.2], [.45, -.2]),
                                  ('holder', [.45, .2], [-.45, .2])]:
        scene['objects'][name]['placement'].update(
            reset_xy_bounds={'min': [-.6, -.3], 'max': [.6, .3]},
            reset_xy_samples=[frequent[:] for _ in range(9)] + [rare[:]])
    reset = {'objects': ['pen', 'holder'], 'placement': {'type': 'empirical',
             'surface': 'table.tabletop', 'min_separation': .02, 'max_attempts': 10}}
    return scene, reset


def test_empirical_reset_retains_density_pairing_and_support(empirical_scene):
    from src.simulation_config.task_reset import sample_task_objects
    scene, reset = empirical_scene
    before = copy.deepcopy(scene)
    rng = np.random.default_rng(123)
    frequent_count = 0
    for _ in range(1000):
        sampled = sample_task_objects(scene, reset, rng)
        p, h = sampled['pen'], sampled['holder']
        # Independently invert world XY [1, 2], yaw +90 degrees.
        pen_xy = np.array([p['pose_world'][1] - 2, 1 - p['pose_world'][0]])
        holder_xy = np.array([h['pose_world'][1] - 2, 1 - h['pose_world'][0]])
        assert abs(pen_xy[0]) == pytest.approx(.45)
        assert pen_xy[1] == pytest.approx(-.2)
        assert holder_xy == pytest.approx(-pen_xy)
        assert p['bounds_world']['min'][2] == pytest.approx(.801)
        frequent_count += pen_xy[0] < 0
    # 9 observations in one cluster and 1 in the other must retain their mass.
    assert .85 < frequent_count / 1000 < .95
    assert scene == before


@pytest.mark.parametrize('samples', [None, [], [[0]], [[0, 0, 0]],
                                    [[True, 0]], [[0, float('inf')]], [[.7, 0]], [[0, 0]]])
def test_empirical_reset_rejects_invalid_or_unpaired_samples(empirical_scene, samples):
    from src.simulation_config.task_reset import validate_task_reset
    scene, reset = empirical_scene
    scene['objects']['pen']['placement']['reset_xy_samples'] = samples
    with pytest.raises(ValueError, match='reset_xy_samples|equal sample counts'):
        validate_task_reset(scene, reset)


def test_empirical_reset_redraws_whole_pair_on_overlap(empirical_scene):
    from src.simulation_config.task_reset import sample_task_objects
    scene, reset = empirical_scene
    scene['objects']['pen']['placement']['reset_xy_samples'] = [[0, 0], [-.45, -.2]]
    scene['objects']['holder']['placement']['reset_xy_samples'] = [[0, 0], [.45, .2]]
    rows = iter([0, 1])
    sampled = sample_task_objects(scene, reset, SimpleNamespace(integers=lambda n: next(rows)))
    assert sampled['pen']['pose_world'][:2] == pytest.approx([1.2, 1.55])
    assert sampled['holder']['pose_world'][:2] == pytest.approx([.8, 2.45])
    with pytest.raises(ValueError, match='max_attempts'):
        sample_task_objects(scene, reset, SimpleNamespace(integers=lambda n: 0))


def test_empirical_reset_rejects_unsupported_row_without_clipping(scene):
    from src.simulation_config.task_reset import sample_task_objects
    scene['objects']['pen']['placement'].update(
        reset_xy_bounds={'min': [.7, 0], 'max': [.85, .2]},
        reset_xy_samples=[[.8, 0], [.7, .1]])
    reset = {'objects': ['pen'], 'placement': {'type': 'empirical', 'surface': 'table.tabletop'}}
    rows = iter([0, 1])
    sampled = sample_task_objects(scene, reset, SimpleNamespace(integers=lambda n: next(rows)))
    assert sampled['pen']['pose_world'][:2] == pytest.approx([.9, 2.7])


def test_empirical_samples_cannot_silently_use_uniform_sampling(empirical_scene):
    from src.simulation_config.task_reset import validate_task_reset
    scene, reset = empirical_scene
    reset['placement']['type'] = 'uniform_in_bounds'
    with pytest.raises(ValueError, match='requires empirical'):
        validate_task_reset(scene, reset)


def test_reset_rejects_static_selection_and_impossible_sampling(scene):
    from src.simulation_config.task_reset import sample_task_objects, validate_task_reset
    reset = {'objects': ['table'], 'placement': {'type': 'uniform_on_surface', 'surface': 'table.tabletop'}}
    with pytest.raises(ValueError, match='dynamic'):
        validate_task_reset(scene, reset)
    reset['objects'] = ['pen']
    scene['objects']['obstacle'] = copy.deepcopy(scene['objects']['pen'])
    reset['placement'].update(min_separation=100., max_attempts=2)
    with pytest.raises(ValueError, match='max_attempts'):
        sample_task_objects(scene, reset, np.random.default_rng(1))


def test_validate_asset_sdf_resolution(tmp_path):
    asset = profile(tmp_path / 'holder.glb')
    asset['physics'].update(collision='sdf', sdf_resolution=128)
    validate_asset(asset)
    for collision, resolution in [('sdf', 127), ('sdf', True), ('convex_hull', 128)]:
        asset['physics'].update(collision=collision, sdf_resolution=resolution)
        message = 'sdf_resolution' if collision == 'sdf' else 'asset.physics: unknown fields'
        with pytest.raises(ValueError, match=message):
            validate_asset(asset)


def test_validate_asset_source_translation_and_convex_decomposition(tmp_path):
    asset = profile(tmp_path / 'button.glb', [[-.04, -.04, 0.], [.04, -.04, 0.], [0., .04, .035]])
    asset['source_transform']['translation'] = [0., 0., -.0175]
    validate_asset(asset)
    pts = transformed_primitives(asset)[0]['vertices']
    assert pts[:, 2].min() == pytest.approx(-.0175)
    assert pts[:, 2].max() == pytest.approx(.0175)
    scaled_pts = transformed_primitives(asset, scale=(2., 2., 2.))[0]['vertices']
    assert scaled_pts[:, 2].min() == pytest.approx(-.035)
    assert scaled_pts[:, 2].max() == pytest.approx(.035)

    for bad in ([0., 0.], [0., 0., float('nan')], [True, 0., 0.]):
        broken = copy.deepcopy(asset)
        broken['source_transform']['translation'] = bad
        with pytest.raises(ValueError, match='asset.source_transform.translation'):
            validate_asset(broken)

    decomp = copy.deepcopy(asset)
    decomp['physics']['collision'] = 'convex_decomposition'
    validate_asset(decomp)
    decomp['physics']['convex_decomposition'] = {'threshold': 0.03, 'max_convex_hull': 24, 'preprocess_resolution': 80}
    validate_asset(decomp)

    for field, value, msg in [
        ('threshold', 0.0, 'convex_decomposition.threshold'),
        ('threshold', 1.5, 'convex_decomposition.threshold'),
        ('max_convex_hull', 0, 'convex_decomposition.max_convex_hull'),
        ('preprocess_resolution', True, 'convex_decomposition.preprocess_resolution'),
        ('unknown_key', 1, 'asset.physics.convex_decomposition'),
    ]:
        bad_decomp = copy.deepcopy(decomp)
        bad_decomp['physics']['convex_decomposition'] = {field: value}
        with pytest.raises(ValueError, match=msg):
            validate_asset(bad_decomp)

    wrong_mode = copy.deepcopy(asset)
    wrong_mode['physics']['convex_decomposition'] = {'threshold': 0.05}
    with pytest.raises(ValueError, match='asset.physics: unknown fields'):
        validate_asset(wrong_mode)


def test_support_box_authoring_only_for_rectangular_panels(tmp_path):
    Usd = pytest.importorskip('pxr.Usd')
    from pxr import UsdGeom, UsdPhysics
    from src.sim_assets_tools.usd_geometry import mesh as usd_mesh, stage_at
    from src.sim_assets_tools.usd_physics import (
        SUPPORT_BOX_MJC_PRIORITY, SUPPORT_BOX_MJC_SOLIMP, SUPPORT_BOX_MJC_SOLREF, rigid,
    )

    # 1. Closed rectangular slab -> converted to analytic UsdGeom.Cube at /Asset/Supports/panel_0.
    box_pts = np.array([
        [-.7, -.35, .34], [.7, -.35, .34], [.7, .35, .34], [-.7, .35, .34],
        [-.7, -.35, .375], [.7, -.35, .375], [.7, .35, .375], [-.7, .35, .375],
    ], dtype=np.float32)
    box_faces = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
    ], dtype=np.int32)
    geom_path = tmp_path / 'rect_geom.usd'
    g = stage_at(geom_path)
    usd_mesh(g, '/Asset/Visual', box_pts, box_faces)
    usd_mesh(g, '/Asset/Collision', box_pts, box_faces).CreatePurposeAttr('guide')
    usd_mesh(g, '/Asset/Supports/panel_0', box_pts, box_faces).CreatePurposeAttr('guide')
    g.GetRootLayer().Save()
    del g

    phys_path = tmp_path / 'rect_phys.usd'
    p = stage_at(phys_path)
    p.GetDefaultPrim().GetReferences().AddReference('./' + geom_path.name)
    rigid(p, {'body_type': 'static', 'collision': 'triangle_mesh', 'friction': 0.6, 'restitution': 0.0}, 'newton')
    p.GetRootLayer().Save()
    del p

    reopened = Usd.Stage.Open(str(phys_path))
    panel = reopened.GetPrimAtPath('/Asset/Supports/panel_0')
    assert panel.IsA(UsdGeom.Cube)
    assert panel.HasAPI(UsdPhysics.CollisionAPI)
    assert panel.GetAttribute('mjc:priority').Get() == SUPPORT_BOX_MJC_PRIORITY
    assert tuple(panel.GetAttribute('mjc:solref').Get()) == pytest.approx(SUPPORT_BOX_MJC_SOLREF)
    assert list(panel.GetAttribute('mjc:solimp').Get()) == pytest.approx(SUPPORT_BOX_MJC_SOLIMP)

    # 2. Circular disc (vol/bbox ~ pi/4 < 0.95) -> stays UsdGeom.Mesh.
    angles = np.linspace(0, 2 * math.pi, 32, endpoint=False)
    ring_bot = np.column_stack([0.5 * np.cos(angles), 0.5 * np.sin(angles), np.full(32, -0.002)])
    ring_top = np.column_stack([0.5 * np.cos(angles), 0.5 * np.sin(angles), np.full(32, 0.002)])
    disc_pts = np.vstack([ring_bot, ring_top, [[0, 0, -0.002], [0, 0, 0.002]]]).astype(np.float32)
    c_bot, c_top = 64, 65
    disc_faces = []
    for i in range(32):
        j = (i + 1) % 32
        disc_faces.extend([[c_bot, j, i], [c_top, 32 + i, 32 + j], [i, j, 32 + j], [i, 32 + j, 32 + i]])
    disc_faces = np.asarray(disc_faces, dtype=np.int32)
    dgeom = tmp_path / 'disc_geom.usd'
    dg = stage_at(dgeom)
    usd_mesh(dg, '/Asset/Visual', disc_pts, disc_faces)
    usd_mesh(dg, '/Asset/Collision', disc_pts, disc_faces).CreatePurposeAttr('guide')
    usd_mesh(dg, '/Asset/Supports/panel_0', disc_pts, disc_faces).CreatePurposeAttr('guide')
    dg.GetRootLayer().Save()
    del dg

    dphys = tmp_path / 'disc_phys.usd'
    dp = stage_at(dphys)
    dp.GetDefaultPrim().GetReferences().AddReference('./' + dgeom.name)
    rigid(dp, {'body_type': 'static', 'collision': 'triangle_mesh', 'friction': 0.6, 'restitution': 0.0}, 'newton')
    dp.GetRootLayer().Save()
    del dp

    reopened_disc = Usd.Stage.Open(str(dphys))
    dpanel = reopened_disc.GetPrimAtPath('/Asset/Supports/panel_0')
    assert dpanel.IsA(UsdGeom.Mesh)
    assert not dpanel.IsA(UsdGeom.Cube)


def test_convex_decomposition_authoring_and_inspect_physics(tmp_path):
    Usd = pytest.importorskip('pxr.Usd')
    pytest.importorskip('coacd')
    from pxr import UsdGeom, UsdPhysics
    from src.sim_assets_tools.build_usd import inspect_physics
    from src.sim_assets_tools.usd_geometry import mesh as usd_mesh, stage_at
    from src.sim_assets_tools.usd_physics import rigid

    # Build a watertight L-shaped solid (union of two boxes via simple prism).
    # 2D L-polygon in XY extruded along Z in [-0.05, 0.05].
    ring = np.array([
        [0.0, 0.0], [0.2, 0.0], [0.2, 0.05], [0.05, 0.05], [0.05, 0.2], [0.0, 0.2],
    ], dtype=np.float32)
    bot = np.column_stack([ring, np.full(6, -0.05, dtype=np.float32)])
    top = np.column_stack([ring, np.full(6, 0.05, dtype=np.float32)])
    pts = np.vstack([bot, top])
    # Triangulate L-polygon into 4 triangles (2 rectangles).
    top_tris = [[6, 7, 8], [6, 8, 9], [6, 9, 10], [6, 10, 11]]
    bot_tris = [[0, 2, 1], [0, 3, 2], [0, 4, 3], [0, 5, 4]]
    side_tris = []
    for i in range(6):
        j = (i + 1) % 6
        side_tris.extend([[i, j, 6 + j], [i, 6 + j, 6 + i]])
    faces = np.asarray(top_tris + bot_tris + side_tris, dtype=np.int32)

    geom_path = tmp_path / 'lshape_geom.usd'
    g = stage_at(geom_path)
    g.GetDefaultPrim().SetCustomDataByKey('source_sha256', 'a' * 64)
    usd_mesh(g, '/Asset/Visual', pts, faces)
    usd_mesh(g, '/Asset/Collision', pts, faces).CreatePurposeAttr('guide')
    g.GetRootLayer().Save()
    del g

    material = {
        'body_type': 'dynamic', 'collision': 'convex_decomposition',
        'convex_decomposition': {'threshold': 0.05, 'max_convex_hull': 8, 'preprocess_resolution': 30},
        'mass': 0.1, 'friction': 0.6, 'restitution': 0.0,
    }
    phys_path = tmp_path / 'lshape_default_newton_phys.usd'
    p = stage_at(phys_path)
    p.GetDefaultPrim().GetReferences().AddReference('./' + geom_path.name)
    rigid(p, material, 'newton')
    p.GetRootLayer().Save()
    del p

    record = {
        'kind': 'none', 'body_type': 'dynamic', 'default_variant': 'default',
        'source': {'sha256': 'a' * 64}, 'geometry': {'path': geom_path.name},
        'physics': {'default': {'newton': {'material': material}}},
    }
    inspect_physics(phys_path, record, 'newton', 'default')

    reopened = Usd.Stage.Open(str(phys_path))
    assert not reopened.GetPrimAtPath('/Asset/Collision').IsActive()
    parts = [c for c in reopened.GetPrimAtPath('/Asset/CollisionParts').GetChildren() if c.IsActive()]
    assert 2 <= len(parts) <= 8
    for part in parts:
        assert part.IsA(UsdGeom.Mesh) and part.HasAPI(UsdPhysics.CollisionAPI)
        assert UsdPhysics.MeshCollisionAPI(part).GetApproximationAttr().Get() == 'convexHull'


def test_mjwarp_solver_allocates_large_buffers_for_convex_decomposition():
    pytest.importorskip('isaaclab_newton')
    from src.simulation_config.physics_preset import _mjwarp_solver
    plain = _mjwarp_solver([{'asset': {'kind': 'none', 'physics': {'collision': 'convex_hull'}}}])
    decomp = _mjwarp_solver([{'asset': {'kind': 'none', 'physics': {'collision': 'convex_decomposition'}}}])
    sdf = _mjwarp_solver([{'asset': {'kind': 'none', 'physics': {'collision': 'sdf'}}}])
    assert (plain.njmax, plain.nconmax) == (2048, 512)
    assert (decomp.njmax, decomp.nconmax) == (4096, 1024)
    assert (sdf.njmax, sdf.nconmax) == (4096, 1024)
    assert plain.integrator == 'implicit'


def test_usd_authoring_independent_bodies_and_open_vessel_collision(tmp_path):
    Usd = pytest.importorskip('pxr.Usd')
    from pxr import Gf, UsdGeom, UsdPhysics
    stage = Usd.Stage.CreateInMemory()
    objects = resolve_scene_objects(real_scene())[0]
    for item in objects:
        prim = stage.DefinePrim('/World/SceneObjects/' + item['name'], 'Xform')
        prim.GetReferences().AddReference(item['asset']['usd_path'])
    table = stage.GetPrimAtPath('/World/SceneObjects/table')
    pen = stage.GetPrimAtPath('/World/SceneObjects/pen')
    holder = stage.GetPrimAtPath('/World/SceneObjects/penholder')
    assert table.HasAPI(UsdPhysics.RigidBodyAPI)
    assert UsdPhysics.RigidBodyAPI(table).GetKinematicEnabledAttr().Get() is True
    assert pen.HasAPI(UsdPhysics.RigidBodyAPI) and holder.HasAPI(UsdPhysics.RigidBodyAPI)
    assert pen.GetParent() == table.GetParent() == holder.GetParent()

    # Tabletop support panel is authored as an analytic Cube collider with priority=2.
    table_panel = stage.GetPrimAtPath('/World/SceneObjects/table/Supports/panel_0')
    assert table_panel.IsA(UsdGeom.Cube)
    assert table_panel.HasAPI(UsdPhysics.CollisionAPI)
    assert table_panel.GetAttribute('mjc:priority').Get() == 2

    # Penholder preserves its open vessel cavity either via Newton SDF or offline CoACD hulls.
    collision = stage.GetPrimAtPath('/World/SceneObjects/penholder/Collision')
    if collision.IsActive():
        assert 'NewtonSDFCollisionAPI' in collision.GetMetadata('apiSchemas').GetAppliedItems()
        assert UsdPhysics.MeshCollisionAPI(collision).GetApproximationAttr().Get() == 'none'
        parts = [collision]
    else:
        parts_root = stage.GetPrimAtPath('/World/SceneObjects/penholder/CollisionParts')
        parts = [child for child in parts_root.GetChildren() if child.IsActive()] if parts_root else []
        assert 4 <= len(parts) <= 64
    visual = UsdGeom.Mesh(holder.GetChild('Visual'))
    visual_points = np.asarray(visual.GetPointsAttr().Get())
    low, high = visual_points.min(0), visual_points.max(0)

    all_points = []
    center = (low + high) / 2
    origin = Gf.Vec3d(float(center[0]), float(center[1]), float(high[2]) + .001)
    ray = Gf.Ray(origin, Gf.Vec3d(0, 0, -1))
    distances = []
    for part in parts:
        assert part.HasAPI(UsdPhysics.CollisionAPI)
        expected_approx = 'none' if part == collision else 'convexHull'
        assert UsdPhysics.MeshCollisionAPI(part).GetApproximationAttr().Get() == expected_approx
        mesh = UsdGeom.Mesh(part)
        counts = mesh.GetFaceVertexCountsAttr().Get()
        assert counts and set(counts) == {3}
        pts = np.asarray(mesh.GetPointsAttr().Get())
        all_points.append(pts)
        vertices = [Gf.Vec3d(float(pt[0]), float(pt[1]), float(pt[2])) for pt in pts]
        for i, j, k in np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3):
            hit, distance, _, _ = ray.Intersect(vertices[i], vertices[j], vertices[k])
            if hit:
                distances.append(distance)
    combined_pts = np.concatenate(all_points, axis=0)
    np.testing.assert_allclose([combined_pts.min(0), combined_pts.max(0)], [low, high], atol=2e-3, rtol=0)
    # A ray down the center must enter the cavity and hit its floor below mid-height.
    assert distances and origin[2] - min(distances) < center[2]
    assert not list(tmp_path.iterdir())


def test_reset_restores_pose_and_velocity():
    from src.simulation_config.isaac_scene_objects import reset_scene_objects
    state = np.arange(13,dtype=float).reshape(1,13)
    calls = []
    body = SimpleNamespace(data=SimpleNamespace(default_root_pose=SimpleNamespace(torch=state[:, :7]),
        default_root_vel=SimpleNamespace(torch=state[:, 7:])),
        write_root_pose_to_sim=lambda value:calls.append(('pose',value.copy())),
        write_root_velocity_to_sim=lambda value:calls.append(('velocity',value.copy())),
        reset=lambda:calls.append(('reset',None)))
    reset_scene_objects({'pen':body},{'dynamic':{'pen':'pen'}})
    assert np.array_equal(calls[0][1],state[:,:7])
    assert np.array_equal(calls[1][1],state[:,7:])
    assert calls[2][0]=='reset'


def test_sampled_reset_writes_selected_pose_and_zero_velocity_only():
    torch = pytest.importorskip('torch')
    from src.simulation_config.isaac_scene_objects import reset_scene_objects
    state = torch.ones((1, 13))
    calls = []
    body = SimpleNamespace(data=SimpleNamespace(default_root_pose=SimpleNamespace(torch=state[:, :7]),
        default_root_vel=SimpleNamespace(torch=state[:, 7:])),
        write_root_pose_to_sim=lambda value:calls.append(('pose',value.clone())),
        write_root_velocity_to_sim=lambda value:calls.append(('velocity',value.clone())),
        reset=lambda:calls.append(('reset',None)))
    pose = [.4, .2, .8, 1, 0, 0, 0]
    reset_scene_objects({'pen':body}, {'dynamic':{'pen':'pen','unselected':'absent'}},
                        sampled={'pen':{'pose_world':pose}})
    assert calls[0][1][0].tolist() == pytest.approx([.4, .2, .8, 0, 0, 0, 1])
    assert torch.count_nonzero(calls[1][1]) == 0
    assert calls[2][0] == 'reset'
    assert torch.equal(state, torch.ones((1, 13)))


def test_static_evidence_reads_current_stage_transform(monkeypatch):
    Usd = pytest.importorskip('pxr.Usd')
    from pxr import UsdGeom, Gf
    from src.simulation_config.isaac_scene_objects import read_scene_object_states
    stage = Usd.Stage.CreateInMemory()
    table = UsdGeom.Xform.Define(stage,'/World/SceneObjects/table')
    translate = table.AddTranslateOp()
    translate.Set(Gf.Vec3d(1,2,3))
    table.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(0.7071067811865476, 0, 0, 0.7071067811865476))
    table.AddScaleOp().Set(Gf.Vec3f(0.8857142857142858, 0.8857142857142858, 1.0))
    omni = ModuleType('omni'); usd = ModuleType('omni.usd'); omni.usd = usd
    usd.get_context = lambda: SimpleNamespace(get_stage=lambda:stage)
    monkeypatch.setitem(sys.modules,'omni',omni)
    monkeypatch.setitem(sys.modules,'omni.usd',usd)
    runtime = {'static':{'table':'/World/SceneObjects/table'},'dynamic':{}}
    pose = read_scene_object_states({},runtime)['table']['pose_world']
    assert pose[:3] == [1,2,3]
    assert pose[3:] == pytest.approx([0.7071067811865476, 0.0, 0.0, 0.7071067811865476], abs=1e-6)
    translate.Set(Gf.Vec3d(4,5,6))
    assert read_scene_object_states({},runtime)['table']['pose_world'][:3] == [4,5,6]


def test_material_override_clearcoat_base_color_and_normal_repair(tmp_path):
    Usd = pytest.importorskip('pxr.Usd')
    from pxr import UsdGeom, UsdShade
    from src.sim_assets_tools.usd_geometry import write_geometry

    # Reject invalid clearcoat, base_color_scale, and base_color_matrix values.
    for bad in (
        {'clearcoat': -0.1}, {'clearcoat': 1.2}, {'clearcoat_roughness': True},
        {'base_color_scale': [-0.1, 1.0, 1.0]}, {'base_color_scale': [1.0, 1.0]},
        {'base_color_matrix': [[1, 0, 0]] * 2},
    ):
        asset = profile(tmp_path / 'bad.glb')
        asset['material'] = bad
        with pytest.raises(ValueError, match='asset.material'):
            validate_asset(asset)

    # Build a GLB with a material containing clearcoat, zero-length normal, and baseColorFactor.
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype='<f4')
    norms = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 2]], dtype='<f4')
    binary = verts.tobytes() + norms.tobytes()
    doc = {
        'asset': {'version': '2.0'},
        'buffers': [{'byteLength': len(binary)}],
        'bufferViews': [
            {'buffer': 0, 'byteOffset': 0, 'byteLength': len(verts.tobytes())},
            {'buffer': 0, 'byteOffset': len(verts.tobytes()), 'byteLength': len(norms.tobytes())},
        ],
        'accessors': [
            {'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'VEC3'},
            {'bufferView': 1, 'componentType': 5126, 'count': 3, 'type': 'VEC3'},
        ],
        'materials': [{
            'name': 'GlossyRed',
            'pbrMetallicRoughness': {'baseColorFactor': [0.5, 0.2, 0.1, 1.0], 'roughnessFactor': 0.2, 'metallicFactor': 0.0},
            'extensions': {'KHR_materials_clearcoat': {'clearcoatFactor': 0.3, 'clearcoatRoughnessFactor': 0.2}},
        }],
        'meshes': [{'primitives': [{'attributes': {'POSITION': 0, 'NORMAL': 1}, 'material': 0}]}],
        'nodes': [{'mesh': 0, 'name': 'tri'}],
        'scenes': [{'nodes': [0]}],
    }
    encoded = json.dumps(doc).encode()
    encoded += b' ' * (-len(encoded) % 4)
    glb_path = tmp_path / 'mat_test.glb'
    data = (struct.pack('<4sII', b'glTF', 2, 28 + len(encoded) + len(binary))
            + struct.pack('<II', len(encoded), 0x4e4f534a) + encoded
            + struct.pack('<II', len(binary), 0x004e4942) + binary)
    glb_path.write_bytes(data)
    asset = {
        'name': 'mat_test',
        'source': {'path': str(glb_path), 'sha256': hashlib.sha256(data).hexdigest()},
        'source_transform': {'quaternion_wxyz': [1, 0, 0, 0], 'scale': [1, 1, 1]},
        'material': {
            'roughness': 0.65,
            'clearcoat': 0.0,
            'base_color_scale': [0.5, 1.0, 2.0],
        },
        'physics': {'body_type': 'static', 'collision': 'triangle_mesh'},
    }
    validate_asset(asset)
    out = tmp_path / 'mat_test_geom.usd'
    write_geometry(out, asset, 'none')
    stage = Usd.Stage.Open(str(out))
    shader = UsdShade.Shader(stage.GetPrimAtPath('/Asset/Materials/m_0_0/Surface'))
    assert shader.GetInput('roughness').Get() == pytest.approx(0.65)
    assert not shader.GetInput('clearcoat')
    assert tuple(shader.GetInput('diffuseColor').Get()) == pytest.approx((0.25, 0.2, 0.2))
    out_normals = np.asarray(UsdGeom.Mesh.Get(stage, '/Asset/Visual').GetNormalsAttr().Get(), dtype=float)
    np.testing.assert_allclose(np.linalg.norm(out_normals, axis=1), 1.0, atol=1e-5)


def test_build_convex_hull_preserves_aabb_and_caps_vertices():
    from src.sim_assets_tools.usd_physics import _build_convex_hull

    rng = np.random.default_rng(7)
    # High-poly sphere point cloud (2,000 points) on radius 0.05 m.
    raw = rng.normal(size=(2000, 3))
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    raw *= 0.05
    # Add exact axis poles so AABB is [-0.05, 0.05]^3.
    poles = np.array([[.05,0,0],[-.05,0,0],[0,.05,0],[0,-.05,0],[0,0,.05],[0,0,-.05]])
    pts = np.vstack([raw, poles])
    verts, faces = _build_convex_hull(pts, max_verts=64)
    assert len(verts) <= 64
    assert len(faces) >= 4
    np.testing.assert_allclose(verts.min(0), [-0.05, -0.05, -0.05], atol=1e-9)
    np.testing.assert_allclose(verts.max(0), [0.05, 0.05, 0.05], atol=1e-9)
    # Outward winding check.
    centroid = verts.mean(0)
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    assert np.all(np.einsum('ij,ij->i', np.cross(v1 - v0, v2 - v0), v0 - centroid) >= -1e-12)


def test_rolling_friction_condim_and_contact_solref_validation_and_usd_authoring(tmp_path):
    Usd = pytest.importorskip('pxr.Usd')
    from pxr import UsdGeom, UsdShade
    from src.sim_assets_tools.build_usd import inspect_physics
    from src.sim_assets_tools.usd_physics import SUPPORT_BOX_MJC_PRIORITY, rigid
    from src.simulation_config.scene_assets import validate_asset

    base = profile(tmp_path / 'pen.glb')
    base['physics'].update({
        'friction': 0.8, 'restitution': 0.0, 'condim': 6,
        'rolling_friction': 0.002, 'torsional_friction': 0.005,
        'contact_solref': [0.01, 1.0],
    })
    validate_asset(base)
    for bad_patch in (
        {'condim': 5}, {'rolling_friction': -0.1}, {'torsional_friction': float('nan')},
        {'contact_solref': [0.0, 1.0]}, {'max_hull_vertices': 3},
    ):
        bad = {**base, 'physics': {**base['physics'], **bad_patch}}
        with pytest.raises(ValueError):
            validate_asset(bad)

    geom = tmp_path / 'pen_geom.usd'
    gstage = Usd.Stage.CreateNew(str(geom))
    groot = UsdGeom.Xform.Define(gstage, '/Asset').GetPrim()
    gstage.SetDefaultPrim(groot)
    groot.SetCustomDataByKey('source_sha256', base['source']['sha256'])
    mesh = UsdGeom.Mesh.Define(gstage, '/Asset/Collision')
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
    mesh.CreateFaceVertexCountsAttr([3, 3, 3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3])
    gstage.GetRootLayer().Save()

    stage = Usd.Stage.CreateNew(str(tmp_path / 'pen_phys.usd'))
    root = UsdGeom.Xform.Define(stage, '/Asset').GetPrim()
    stage.SetDefaultPrim(root)
    root.GetReferences().AddReference('./' + geom.name)
    rigid(stage, base['physics'], 'newton')
    stage.GetRootLayer().Save()

    reopened = Usd.Stage.Open(str(tmp_path / 'pen_phys.usd'))
    col = reopened.GetPrimAtPath('/Asset/Collision')
    assert col.GetAttribute('mjc:condim').Get() == 6
    assert col.GetAttribute('mjc:priority').Get() >= SUPPORT_BOX_MJC_PRIORITY
    assert tuple(col.GetAttribute('mjc:solref').Get()) == pytest.approx((0.01, 1.0))
    mat = UsdShade.MaterialBindingAPI(col).ComputeBoundMaterial('physics')[0].GetPrim()
    assert 'NewtonMaterialAPI' in mat.GetMetadata('apiSchemas').GetAppliedItems()
    assert mat.GetAttribute('newton:rollingFriction').Get() == pytest.approx(0.002)
    assert mat.GetAttribute('newton:torsionalFriction').Get() == pytest.approx(0.005)
    inspect_physics(tmp_path / 'pen_phys.usd', {
        'kind': 'none', 'body_type': 'dynamic', 'source': base['source'],
        'geometry': {'path': geom.name},
        'physics': {'default': {'newton': {'material': base['physics']}}},
    }, 'newton', 'default')


def test_author_s1_gripper_linkage_writes_mj_eq_joint_constraints():
    Usd = pytest.importorskip('pxr.Usd')
    from pxr import UsdGeom, UsdPhysics
    from src.sim_assets_tools.newton_robot import (
        GRIPPER_LINKAGE_EQ_SOLIMP, GRIPPER_LINKAGE_EQ_SOLREF, author_s1_gripper_linkage,
    )

    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, '/World/astribot_whole_body').GetPrim()
    UsdGeom.Xform.Define(stage, '/World/astribot_whole_body/joints')
    for side in ('left', 'right'):
        for suf in ('L1', 'R1', 'L11', 'R11', 'L2', 'R2'):
            UsdPhysics.RevoluteJoint.Define(stage, f'/World/astribot_whole_body/joints/astribot_gripper_{side}_joint_{suf}')

    authored = author_s1_gripper_linkage(root, overwrite=True)
    assert len(authored) == 10
    for side in ('left', 'right'):
        r1 = stage.GetPrimAtPath(f'/World/astribot_whole_body/joints/astribot_gripper_{side}_joint_R1')
        l11 = stage.GetPrimAtPath(f'/World/astribot_whole_body/joints/astribot_gripper_{side}_joint_L11')
        r11 = stage.GetPrimAtPath(f'/World/astribot_whole_body/joints/astribot_gripper_{side}_joint_R11')
        assert 'NewtonMimicAPI' in r1.GetMetadata('apiSchemas').GetAppliedItems()
        assert 'MjcEqualityJointAPI' in r1.GetMetadata('apiSchemas').GetAppliedItems()
        assert str(r1.GetRelationship('newton:mimicJoint').GetTargets()[0]).endswith(f'_{side}_joint_L1')
        assert r1.GetAttribute('newton:mimicCoef1').Get() == pytest.approx(-1.0)
        assert l11.GetAttribute('newton:mimicCoef1').Get() == pytest.approx(-1.0)
        assert str(r11.GetRelationship('newton:mimicJoint').GetTargets()[0]).endswith(f'_{side}_joint_R1')
        assert list(r1.GetAttribute('mjc:solref').Get()) == pytest.approx(list(GRIPPER_LINKAGE_EQ_SOLREF))
        assert list(r1.GetAttribute('mjc:solimp').Get()) == pytest.approx(list(GRIPPER_LINKAGE_EQ_SOLIMP))
    # Idempotent overwrite=False preserves existing authored constraints.
    assert author_s1_gripper_linkage(root, overwrite=False) == []


def test_portable_assets_root_resolution_and_subpart_dedup(tmp_path, monkeypatch):
    from src.sim_assets_tools.build_usd import profiles
    from src.simulation_config import asset_catalog
    from src.simulation_config.scene_assets import _asset_profile, resolve_asset_source

    ext_root = tmp_path / 'ext_assets'
    (ext_root / 'parts').mkdir(parents=True)
    (ext_root / 'usd').mkdir(parents=True)
    main_glb = ext_root / 'item.glb'
    sub_glb = ext_root / 'parts' / 'item_col.glb'
    usd_web = ext_root / 'usd' / 'item_web.glb'
    h_main = write_glb(main_glb, [[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    h_sub = write_glb(sub_glb, [[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    write_glb(usd_web, [[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    monkeypatch.setattr(asset_catalog, 'ASSETS_ROOT', ext_root)

    cfg_dir = tmp_path / 'config_assets'
    cfg_dir.mkdir()
    spec = {
        'name': 'item',
        'source': {'path': 'item.glb', 'sha256': h_main},
        'source_transform': {'quaternion_wxyz': [1, 0, 0, 0], 'scale': [1, 1, 1]},
        'physics': {
            'body_type': 'kinematic', 'collision': 'custom_parts',
            'collision_parts': [{'name': 'p0', 'path': 'parts/item_col.glb', 'sha256': h_sub, 'collision': 'convex_hull'}],
        },
    }
    (cfg_dir / 'item.json').write_text(json.dumps(spec))

    # Relative path falls back to ASSETS_ROOT when not beside JSON.
    assert resolve_asset_source('item.glb', cfg_dir) == str(main_glb.resolve())
    resolved = _asset_profile(spec, cfg_dir)
    assert resolved['source']['path'] == str(main_glb.resolve())
    assert resolved['physics']['collision_parts'][0]['path'] == str(sub_glb.resolve())
    # profiles() must not discover sub-part GLBs or usd/ artifacts as extra standalone assets.
    found = profiles(cfg_dir, ext_root)
    assert list(found.keys()) == ['item']
