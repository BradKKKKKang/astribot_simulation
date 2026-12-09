"""Material, catalog and fixed-layout contracts for the S1 towel solvers."""
import json
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest
import numpy as np

from src.evaluation.managed import validate_managed_config
from src.simulation_config.asset_catalog import catalog, select_asset
from src.simulation_config.deformable_geometry import validate_material, validate_stiffgipc_profile
from src.simulation_config.experiment_config import resolve_experiment
from src.simulation_config.physics_preset import physics_config
from src.simulation_config.scene_profile import build_experiment_simulation_config

ROOT = Path(__file__).resolve().parents[2]
TOWEL = json.loads((ROOT / 'config/assets/blue_microfiber_towel.json').read_text())['deformable']
TSHIRT = json.loads((ROOT / 'config/assets/fold_tshirt.json').read_text())['deformable']
LAYOUTS = ROOT / 'config/experiments/evaluation/flatten_towel_fixed'
PRESETS = {'pi05_sync-id': 'newton', 'pi05_sync-id_newton_vbd': 'newton_vbd',
           'pi05_sync-id_stiffgipc': 'newton_stiffgipc'}


@pytest.mark.parametrize('folder,engine', PRESETS.items())
def test_relocated_replay_uses_measured_layout(tmp_path, folder, engine):
    from argparse import Namespace
    from scripts.joint_align.real_eval_trial import configure

    case = tmp_path / 'towel00'
    case.mkdir()
    np.savez(case / 'real.npz', position=np.zeros((2, 25)), command=np.zeros((1, 25)))
    out = tmp_path / 'trial'
    configure(Namespace(input=case, out=out, profile='baseline', engine=engine, steps=1))
    selected = resolve_experiment(LAYOUTS / folder / '00.yaml')['sections']
    trial = resolve_experiment(out / 'experiment.yaml')['sections']
    assert trial['scene']['objects']['towel']['placement'] == selected['scene']['objects']['towel']['placement']
    assert trial['runtime']['simulation'] == selected['runtime']['simulation']
    assert Path(trial['output']['root']).is_absolute()


@pytest.mark.parametrize('field,value', [
    ('bend_damping', -1), ('elasticity_damping', True), ('max_linear_velocity', float('nan')),
    ('linear_damping', float('inf')), ('settling_threshold', '0'), ('vbd_particle_radius_m', 0),
    ('vbd_friction', -1), ('vbd_support_contact_ke', 0), ('tri_kd', False), ('edge_kd', -0.1), ('vbd_pad_contact', 1),
    ('collision_pair_update_frequency', 1.5), ('collision_iteration_multiplier', 17),
    ('self_collision_filter_distance', .001), ('physx_rest_offset_m', .01),
    ('unknown', 0),
])
def test_invalid_backend_material(field, value):
    with pytest.raises(ValueError):
        validate_material('surface', {**TOWEL['variants']['dry'], field: value})


@pytest.mark.parametrize('field,valid,accepts_zero', [
    ('vbd_pad_contact_ke', 70000, False),
    ('vbd_pad_contact_kd', .05, True),
    ('vbd_support_contact_kd', 1, True),
    ('vbd_soft_contact_gap_m', .006, False),
    ('vbd_soft_contact_ke', 80000, False),
    ('vbd_soft_contact_kd', .04, True),
    ('vbd_friction_epsilon', .03, False),
    ('vbd_self_contact_radius_m', .01, False),
    ('vbd_self_contact_margin_m', .01, False),
    ('vbd_rest_shape_contact_exclusion_radius_m', .01, True),
    ('vbd_topological_contact_filter_threshold', 3, True),
])
def test_vbd_contact_field_values(field, valid, accepts_zero):
    material = {**TOWEL['variants']['wet'], 'vbd_pad_contact': True}
    validate_material('surface', {**material, field: valid})
    invalid = [True, -1, '1', float('nan'), float('inf')]
    if accepts_zero:
        validate_material('surface', {**material, field: 0})
    else:
        invalid.append(0)
    if field == 'vbd_topological_contact_filter_threshold':
        invalid.append(2.0)
    for value in invalid:
        with pytest.raises(ValueError, match=field):
            validate_material('surface', {**material, field: value})


@pytest.mark.parametrize('field', [
    'vbd_pad_contact_ke', 'vbd_pad_contact_kd', 'vbd_support_contact_kd', 'vbd_soft_contact_gap_m',
])
@pytest.mark.parametrize('pad_flag', [{}, {'vbd_pad_contact': False}])
def test_vbd_pad_fields_require_enabled_pad_contacts(field, pad_flag):
    with pytest.raises(ValueError, match='pad contacts'):
        validate_material('surface', {**TOWEL['variants']['wet'], **pad_flag, field: 1})


def test_vbd_self_contact_margin_must_cover_effective_radius():
    material = {**TOWEL['variants']['wet'], 'thickness_m': .006, 'self_collision': False}
    for overrides in ({'vbd_self_contact_margin_m': .005},
                      {'vbd_self_contact_radius_m': .008, 'vbd_self_contact_margin_m': .007}):
        with pytest.raises(ValueError, match='vbd_self_contact_margin_m'):
            validate_material('surface', {**material, **overrides})
    validate_material('surface', {**material, 'vbd_self_contact_margin_m': .006})
    validate_material('surface', {**material, 'vbd_self_contact_radius_m': .008})


@pytest.mark.parametrize('field', ['vbd_support_friction', 'vbd_pad_friction'])
@pytest.mark.parametrize('value', [True, -0.1, '1', None, float('nan'), float('inf'), 1e100, 1e-50])
def test_invalid_pair_friction(field, value):
    with pytest.raises(ValueError, match='friction'):
        validate_material('surface', {**TOWEL['variants']['dry'], field: value})


@pytest.mark.parametrize('field', ['vbd_support_friction', 'vbd_pad_friction'])
def test_pair_friction_requires_pad_contacts_and_positive_soft_mu(field):
    material = {**TOWEL['variants']['wet'], field: 0.0}
    with pytest.raises(ValueError, match='pad contacts'):
        validate_material('surface', material)
    material['vbd_pad_contact'] = True
    validate_material('surface', material)
    with pytest.raises(ValueError, match='positive soft contact friction'):
        validate_material('surface', {**material, 'vbd_friction': 0.0})


@pytest.fixture
def pad_model(monkeypatch):
    import newton
    import warp as wp
    from newton._src.sim import collide
    from types import SimpleNamespace
    from src.simulation_config.towel_contacts import S1_PADS

    labels = ['/table/Supports/panel_0', '/table/Collision', '/Robot/arm/Collision',
              *(f'/Robot/{p}/NewtonCollision' for p in S1_PADS), '/table/Supports/panel_1']
    n = len(labels)
    model = SimpleNamespace(shape_label=labels, soft_contact_mu=TOWEL['variants']['dry']['vbd_friction'],
                            particle_count=1, device='cpu', shape_count=n,
                            shape_material_mu=wp.full(n, .6, dtype=float, device='cpu'))
    monkeypatch.setattr(collide, '_full_surface_capable_shape_mask', lambda m: np.ones(n, dtype=bool))
    for name in ('_build_soft_edge_rigid_contact_pairs', '_build_soft_face_rigid_contact_pairs'):
        monkeypatch.setattr(collide, name, lambda m, mask: [])
    monkeypatch.setattr(newton, 'CollisionPipeline', lambda model, **kwargs: SimpleNamespace(**kwargs))
    return model


@pytest.mark.parametrize('support,pad', [
    (TOWEL['variants']['dry']['vbd_support_friction'], TOWEL['variants']['dry']['vbd_pad_friction']),
    (None, 0.9), (0.0, None),
])
def test_vbd_material_on_soft_proxy_shapes(pad_model, support, pad):
    from src.simulation_config.towel_contacts import full_pad_contacts
    model = pad_model
    labels = model.shape_label
    n = len(labels)
    full_pad_contacts(model, support_friction=support, pad_friction=pad)
    mu = model.shape_material_mu.numpy()
    np.testing.assert_allclose(mu[1:3], .6)
    for shapes, target in (([0, n-1], support), (slice(3, 7), pad)):
        if target is None:
            np.testing.assert_allclose(mu[shapes], .6)
        else:
            np.testing.assert_allclose(np.sqrt(mu[shapes] * model.soft_contact_mu), target)
    if support is not None:
        model.shape_label = [label.replace('/Supports/', '/Visual/') for label in labels]
        with pytest.raises(ValueError, match='tabletop panel'):
            full_pad_contacts(model, support_friction=support)


@pytest.mark.parametrize('overrides', [
    {'support_contact_ke': 8000, 'pad_contact_ke': 9000, 'support_contact_kd': 0, 'pad_contact_kd': .05},
    {'pad_contact_ke': 7500, 'support_contact_kd': .03},
    {'support_contact_ke': 6500, 'pad_contact_kd': 0},
])
def test_vbd_proxy_contact_stiffness_damping_and_gap(pad_model, overrides):
    from unittest.mock import Mock
    from src.simulation_config.towel_contacts import full_pad_contacts

    original = np.arange(pad_model.shape_count, dtype=float)
    for field in ('shape_material_ke', 'shape_material_kd'):
        array = Mock()
        array.numpy.return_value = original.copy()
        setattr(pad_model, field, array)
    pipeline = full_pad_contacts(pad_model, **overrides, soft_contact_gap=.007)
    assert pipeline.soft_contact_gap == .007
    for suffix in ('ke', 'kd'):
        array = getattr(pad_model, 'shape_material_' + suffix)
        expected = original.copy()
        for shapes, group in (([0, -1], 'support'), (slice(3, 7), 'pad')):
            key = f'{group}_contact_{suffix}'
            if key in overrides:
                expected[shapes] = overrides[key]
        array.assign.assert_called_once()
        np.testing.assert_array_equal(array.assign.call_args.args[0], expected)


def test_vbd_support_damping_requires_a_panel(pad_model):
    from src.simulation_config.towel_contacts import full_pad_contacts
    pad_model.shape_label = [label.replace('/Supports/', '/Visual/') for label in pad_model.shape_label]
    with pytest.raises(ValueError, match='tabletop panel'):
        full_pad_contacts(pad_model, support_contact_kd=0)


@pytest.mark.parametrize('world_count', [4, 10])
def test_full_pad_contacts_multi_world_capacity(monkeypatch, world_count):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import newton
    import warp as wp
    from newton._src.sim import collide
    from src.simulation_config.towel_contacts import S1_PADS, full_pad_contacts

    labels = ['/Ground', '/table/Collision'] + [
        f'/Robot_{world}/{pad}/NewtonCollision' for world in range(world_count) for pad in S1_PADS]
    shape_world = [-1, 1] + [world for world in range(world_count) for pad in S1_PADS]
    particle_world = [-1, *range(world_count), 1]
    model = SimpleNamespace(world_count=world_count, device='cpu', shape_label=labels,
                            shape_count=len(labels), particle_count=len(particle_world),
                            shape_world=wp.array(shape_world, dtype=wp.int32, device='cpu'),
                            particle_world=wp.array(particle_world, dtype=wp.int32, device='cpu'))
    # Reproduce the NumPy scalar even on versions that return a Python int.
    count_nonzero = np.count_nonzero
    monkeypatch.setattr(np, 'count_nonzero', lambda mask: np.int64(count_nonzero(mask)))
    monkeypatch.setattr(collide, '_full_surface_capable_shape_mask', lambda m: np.ones(len(labels), dtype=bool))
    monkeypatch.setattr(collide, '_build_soft_edge_rigid_contact_pairs', lambda m, mask: [(0, 2), (1, 2)])
    monkeypatch.setattr(collide, '_build_soft_face_rigid_contact_pairs', lambda m, mask: [(0, 2)])
    pipeline = Mock()
    monkeypatch.setattr(newton, 'CollisionPipeline', pipeline)

    full_pad_contacts(model)
    captured_kwargs = pipeline.call_args.kwargs
    assert captured_kwargs['soft_contact_gap'] == .004
    assert type(captured_kwargs['soft_contact_max']) is int
    # The global particle sees every shape, world 1 sees six, and the other worlds see five.
    assert captured_kwargs['soft_contact_max'] == len(labels) + 2 * 6 + (world_count - 1) * 5 + 2 + 1


def test_materials_and_stiffgipc_layer():
    for material in TOWEL['variants'].values():
        validate_material('surface', material)
    catalogue = catalog()
    def select(variant, preset):
        return select_asset(catalogue, {'id': 'blue_microfiber_towel', 'variant': variant}, preset, [1]*3)
    native = select('dry', 'newton_stiffgipc')
    assert native['stiffgipc'] == TOWEL['stiffgipc']['dry']
    for preset in ('newton', 'newton_vbd'):
        assert select('dry', preset)['material_config'] == TOWEL['variants']['dry']
    assert select('dry', 'newton')['usd_path'] == select('dry', 'newton_vbd')['usd_path'] == native['usd_path']
    with pytest.raises(ValueError, match='unknown physics preset'):
        select('dry', 'physx_xpbd')
    with pytest.raises(ValueError, match='missing StiffGIPC profile for wet'):
        select('wet', 'newton_stiffgipc')


def test_native_jaw_drive_strength():
    profile = dict(TOWEL['stiffgipc']['dry'])
    profile.pop('jaw_weld_strength', None)
    validate_stiffgipc_profile(profile)
    with pytest.raises(ValueError, match='jaw_weld_strength'):
        validate_stiffgipc_profile({**profile, 'jaw_weld_strength': 0})


def test_dry_towel_contact_pairs_and_bending_rigidity():
    from src.stiffgipc.material import opposing_body_mu
    profile = TOWEL['stiffgipc']['dry']
    material = TOWEL['variants']['dry']
    for target in (profile['cloth_pad_mu'], profile['cloth_table_mu']):
        shape_mu = opposing_body_mu(target, profile['cloth_cloth_mu'])
        assert np.isfinite(shape_mu)
        assert np.sqrt(shape_mu * profile['cloth_cloth_mu']) == pytest.approx(target)
    assert profile['cloth_table_mu'] < profile['cloth_cloth_mu'] < profile['cloth_pad_mu']
    assert material['vbd_support_friction'] < material['vbd_friction'] < material['vbd_pad_friction']
    rigidity = profile['bend_young_modulus'] * material['thickness_m']**3 / (12 * (1 - profile['poisson_rate']**2))
    assert 5e-5 <= rigidity <= 1.8e-4


def test_oriented_scaled_support_mesh():
    from scipy.spatial.transform import Rotation
    from unittest.mock import Mock
    from src.stiffgipc.material import load_table
    engine = Mock(abd_body_count=8)
    center = np.array([.62, -.14, .74])
    half = np.array([.56, .29, .018])
    rotation = Rotation.from_euler('xyz', [20, -15, 90], degrees=True).as_matrix()
    load_table(engine, center, half, TOWEL['stiffgipc']['dry'], rotation)
    points, _ = engine.load_mesh_from_data.call_args.args
    local = (points - center) @ rotation
    np.testing.assert_allclose(local.max(axis=0), half)
    np.testing.assert_allclose(local.min(axis=0), -half)
    assert np.count_nonzero(np.isclose(local[:, 2], half[2])) > 4


@pytest.mark.parametrize('experiment,pad_contact', [
    ('navy_towel.yaml', False), ('fold_tshirt.json', TSHIRT['variants']['dry']['vbd_pad_contact']),
    ('flatten_towel_fixed/pi05_sync-id/00.yaml', TOWEL['variants']['dry']['vbd_pad_contact']),
])
def test_newton_cloth_contact_config(experiment, pad_contact):
    scene = build_experiment_simulation_config(resolve_experiment(LAYOUTS.parent / experiment))
    specs = scene['scene_objects']
    material, = (s['asset']['material_config'] for s in specs if s['asset']['kind'] == 'surface')
    assert material.get('vbd_pad_contact', False) is pad_contact
    solver = physics_config('newton', specs).solver_cfg
    cloth = next(entry.solver_cfg for entry in solver.entries if entry.name == 'soft')
    assert cloth.rigid_body_particle_contact_buffer_size >= 32768
    proxy, = solver.proxies
    assert (proxy.source, proxy.destination) == ('rigid', 'soft')
    assert proxy.proxy_relaxation == 0 and proxy.mass_scale == 64.


def test_dry_tshirt_vbd_contacts():
    material = TSHIRT['variants']['dry']
    assert material['vbd_pad_contact'] is True
    assert material['vbd_support_friction'] < material['vbd_friction'] < material['vbd_pad_friction']
    assert (material['vbd_self_contact_radius_m'] < material['vbd_self_contact_margin_m']
            < material['vbd_rest_shape_contact_exclusion_radius_m'])
    assert 'vbd_soft_contact_gap_m' not in material


@pytest.mark.parametrize('name,deformable', [('blue_microfiber_towel', TOWEL), ('fold_tshirt', TSHIRT)])
def test_newton_cloth_config_enables_cuda_graph_and_defers_runtime_imports(name, deformable):
    spec = {'name': name, 'asset': {
        'kind': deformable['kind'], 'preset': 'newton', 'material_config': deformable['variants']['dry']}}
    script = dedent("""
        import json
        import sys
        from src.simulation_config.physics_preset import physics_config

        physics = physics_config('newton', [json.loads(sys.argv[1])])
        assert physics.use_cuda_graph is True
        loaded = {'pxr', 'newton'}.intersection(sys.modules)
        assert not loaded, f'Cloth config imported {loaded} before Kit startup'
    """)
    subprocess.run([sys.executable, '-c', script, json.dumps(spec)], cwd=ROOT, check=True)


def _cloth_physics(preset, *overrides, robot=True):
    specs = []
    for index, fields in enumerate(overrides):
        material = {**TOWEL['variants']['wet'], **fields}
        validate_material('surface', material)
        specs.append({'name': f'cloth_{index}', 'asset': {
            'kind': 'surface', 'preset': preset, 'material_config': material}})
    return physics_config(preset, specs, robot=robot)


@pytest.mark.parametrize('preset', ['newton', 'newton_vbd'])
def test_vbd_cloth_solver_and_proxy_overrides(preset):
    from src.simulation_config.towel_vbd import PadVBDSolverCfg

    physics = _cloth_physics(preset, {
        'vbd_pad_contact': True, 'vbd_pad_contact_ke': 90000, 'vbd_pad_contact_kd': .03,
        'vbd_support_contact_ke': 75000, 'vbd_support_contact_kd': 0, 'vbd_soft_contact_gap_m': .006,
        'vbd_soft_contact_ke': 80000, 'vbd_soft_contact_kd': 0, 'vbd_friction_epsilon': .025,
        'vbd_self_contact_radius_m': .009, 'vbd_self_contact_margin_m': .01,
        'vbd_rest_shape_contact_exclusion_radius_m': .003, 'vbd_topological_contact_filter_threshold': 7,
    }, {
        'vbd_friction_epsilon': .025, 'vbd_self_contact_margin_m': .012,
        'vbd_rest_shape_contact_exclusion_radius_m': .005, 'vbd_topological_contact_filter_threshold': 3,
    }, {'self_collision': False, 'thickness_m': .08, 'contact_offset_m': .09})
    cloth = next(entry.solver_cfg for entry in physics.solver_cfg.entries if entry.name == 'soft')
    assert isinstance(cloth, PadVBDSolverCfg)
    assert cloth.class_type == 'src.simulation_config.towel_vbd:NewtonPadVBDManager'
    assert cloth.friction_epsilon == .025
    assert cloth.particle_self_contact_radius == .009
    assert cloth.particle_self_contact_margin == .012
    assert cloth.particle_rest_shape_contact_exclusion_radius == .005
    assert cloth.particle_topological_contact_filter_threshold == 7
    assert cloth.rigid_contact_k_start == 75000
    assert physics.soft_contact_cfg.soft_contact_ke == 80000
    assert physics.soft_contact_cfg.soft_contact_kd == 0
    assert physics.solver_cfg.proxies[0].collision_pipeline.keywords == {
        'support_contact_ke': 75000, 'support_contact_kd': 0, 'pad_contact_ke': 90000,
        'pad_contact_kd': .03, 'soft_contact_gap': .006}


@pytest.mark.parametrize('capacity,expected', [(9, 12), (16, 16)])
def test_one_way_vbd_constructor_receives_friction_and_buffer(monkeypatch, capacity, expected):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from src.simulation_config import towel_vbd

    cfg = towel_vbd.PadVBDSolverCfg(friction_epsilon=.017, rigid_body_particle_contact_buffer_size=capacity)
    model = SimpleNamespace(particle_count=5, edge_count=4, tri_count=3)
    constructor = Mock()
    monkeypatch.setattr(towel_vbd, 'OneWayVBD', constructor)
    towel_vbd.NewtonPadVBDManager._create_solver(model, cfg)
    assert constructor.call_args.args == (model,)
    assert constructor.call_args.kwargs['friction_epsilon'] == .017
    assert constructor.call_args.kwargs['rigid_body_particle_contact_buffer_size'] == expected


def test_standard_vbd_cloth_defaults_and_explicit_overrides():
    from isaaclab_newton.physics import VBDSolverCfg
    from isaaclab_newton.physics.vbd_manager import NewtonVBDManager
    from newton.solvers import SolverVBD

    solver = _cloth_physics('newton', {'self_collision': False}, robot=False).solver_cfg
    assert type(solver) is VBDSolverCfg
    assert solver.particle_self_contact_radius == solver.particle_self_contact_margin == .005

    physics = _cloth_physics('newton', {
        'vbd_friction_epsilon': .07, 'vbd_soft_contact_ke': 12345, 'vbd_soft_contact_kd': .08,
        'vbd_self_contact_radius_m': .02, 'vbd_topological_contact_filter_threshold': 0,
    }, robot=False)
    solver = physics.solver_cfg
    assert solver.class_type == VBDSolverCfg().class_type
    assert NewtonVBDManager._filter_solver_kwargs(SolverVBD, solver)['friction_epsilon'] == .07
    assert solver.particle_self_contact_radius == solver.particle_self_contact_margin == .02
    assert solver.particle_topological_contact_filter_threshold == 0
    assert physics.soft_contact_cfg.soft_contact_ke == 12345
    assert physics.soft_contact_cfg.soft_contact_kd == .08


@pytest.mark.parametrize('fields,ke,kd', [
    ({}, 6e4, .02), ({'vbd_soft_contact_ke': 70000}, 70000, .02), ({'vbd_soft_contact_kd': 0}, 6e4, 0),
])
def test_pad_vbd_contact_defaults(fields, ke, kd):
    from src.simulation_config.towel_contacts import full_pad_contacts

    physics = _cloth_physics('newton', {'vbd_pad_contact': True, **fields})
    cloth = next(entry.solver_cfg for entry in physics.solver_cfg.entries if entry.name == 'soft')
    assert cloth.friction_epsilon == .01
    assert physics.soft_contact_cfg.soft_contact_ke == ke
    assert physics.soft_contact_cfg.soft_contact_kd == kd
    assert physics.solver_cfg.proxies[0].collision_pipeline is full_pad_contacts


@pytest.mark.parametrize('field', [
    'vbd_friction_epsilon', 'vbd_soft_contact_ke', 'vbd_soft_contact_kd', 'vbd_soft_contact_gap_m',
    'vbd_pad_contact_ke', 'vbd_pad_contact_kd', 'vbd_support_contact_ke', 'vbd_support_contact_kd',
    'vbd_support_friction', 'vbd_pad_friction',
])
def test_vbd_shared_surface_overrides_reject_conflicts(field):
    with pytest.raises(ValueError, match=f'Conflicting {field}'):
        _cloth_physics('newton', {'vbd_pad_contact': True, field: 1}, {'vbd_pad_contact': True, field: 2})


@pytest.mark.parametrize('folder,preset', PRESETS.items())
def test_fixed_layouts(folder, preset):
    batch = resolve_experiment(LAYOUTS / folder / 'batch.json')
    baseline = resolve_experiment(LAYOUTS / 'pi05_sync-id/batch.json')
    assert len(batch['members']) == 10
    first = batch['members'][0]['sections']
    simulation = first['runtime']['simulation']
    clearance = first['scene']['objects']['towel']['placement']['clearance']
    for i, (member, original) in enumerate(zip(batch['members'], baseline['members'], strict=True)):
        sections = member['sections']
        assert sections['runtime']['simulation']['physics_preset'] == preset
        assert sections['runtime']['simulation'] == simulation
        assert sections['runtime']['evaluation']['max_steps'] == 12000
        for name in ('table', 'towel'):
            placement = sections['scene']['objects'][name]['placement']
            reference = original['sections']['scene']['objects'][name]['placement']
            for key in reference.keys() - {'clearance'}:
                assert placement[key] == reference[key]
        towel = sections['scene']['objects']['towel']['placement']
        assert towel['clearance'] == clearance
        assert Path(towel['initial_nodal_state']['path']).name == f'{i:02}.npz'
        assert Path(sections['output']['root']).parts[-2:] == (folder, f'{i:02}')
    data = build_experiment_simulation_config(batch)
    assert validate_managed_config(batch, data, num_envs=1)['num_envs'] == 1
    physics = physics_config(preset, data['scene_objects'])
    assert physics.bvh_constructor_geometry == 'lbvh'
    if preset in ('newton', 'newton_vbd'):
        assert validate_managed_config(batch, data, num_envs=4)['num_envs'] == 4
        material = TOWEL['variants']['dry']
        assert clearance == material['vbd_particle_radius_m']
        assert physics.use_cuda_graph
        assert physics.soft_contact_cfg.soft_contact_mu == material['vbd_friction']
        assert physics.soft_contact_cfg.soft_contact_ke == material['vbd_soft_contact_ke']
        assert physics.soft_contact_cfg.soft_contact_kd == material['vbd_soft_contact_kd']
        cloth = next(entry.solver_cfg for entry in physics.solver_cfg.entries if entry.name == 'soft')
        assert cloth.friction_epsilon == material['vbd_friction_epsilon']
        assert cloth.rigid_contact_k_start == material['vbd_support_contact_ke']
        assert cloth.particle_self_contact_radius == material['vbd_self_contact_radius_m']
        assert cloth.particle_self_contact_margin == material['vbd_self_contact_margin_m']
        assert cloth.particle_self_contact_margin >= 1.5 * cloth.particle_self_contact_radius
        assert cloth.particle_topological_contact_filter_threshold == material['vbd_topological_contact_filter_threshold']
        proxy_fields = ('support_contact_ke', 'support_contact_kd', 'support_friction',
                        'pad_contact_ke', 'pad_contact_kd', 'pad_friction', 'soft_contact_gap_m')
        assert physics.solver_cfg.proxies[0].collision_pipeline.keywords == {
            field.removesuffix('_m'): material['vbd_' + field]
            for field in proxy_fields if 'vbd_' + field in material
        }
    else:
        with pytest.raises(ValueError, match='parallel managed'):
            validate_managed_config(batch, data, num_envs=4)
        rigid, cloth = physics.solver_cfg.entries
        assert rigid.name == 'rigid' and cloth.all_particles and not physics.use_cuda_graph
        assert cloth.solver_cfg.profile == TOWEL['stiffgipc']['dry']
        assert cloth.solver_cfg.support_suffix == '/table/Supports/panel_0'
        assert len(cloth.solver_cfg.pad_names) == 4
        assert physics.solver_cfg.proxies[0].proxy_relaxation == 0
