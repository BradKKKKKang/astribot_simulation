"""Material validation, connected FEM geometry and origin-preserving resets."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.simulation_config.deformable_geometry import (
    fit_deformable_pose, tetrahedral_volume, validate_material,
)
from src.simulation_config.glb_geometry import rotation_matrix
from src.simulation_config.isaac_scene_objects import read_scene_object_states, reset_scene_objects


@pytest.mark.parametrize('key,value', [
    ('youngs_modulus_pa', 0), ('youngs_modulus_pa', float('nan')), ('poissons_ratio', .5),
    ('density_kg_m3', -1), ('self_collision', 1), ('iterations', True),
    ('iterations', 0), ('rest_offset_m', .01), ('unexpected', ['missing']),
    ('k_damp', -1), ('k_damp', True), ('k_damp', float('inf')),
    ('substeps', 0), ('substeps', 1.5), ('substeps', True),
    ('soft_contact_ke', 0), ('soft_contact_ke', -10), ('soft_contact_kd', -0.01),
    ('vbd_friction_epsilon', 0), ('vbd_friction_epsilon', -0.001),
])
def test_invalid_soft_material_fails_before_publish(key, value):
    path = Path(__file__).resolve().parents[2] / 'config/assets/wanjuxiong.json'
    material = json.loads(path.read_text())['deformable']['variants']['default']
    validate_material('volume', material)
    with pytest.raises(ValueError):
        validate_material('volume', {**material, key: value})


def test_newton_volume_physics_config_uses_one_way_substepped_vbd():
    from src.simulation_config.experiment_config import resolve_experiment
    from src.simulation_config.physics_preset import physics_config
    from src.simulation_config.scene_profile import build_experiment_simulation_config

    root = Path(__file__).resolve().parents[2]
    scene = build_experiment_simulation_config(
        resolve_experiment(root / 'config/experiments/evaluation/item_classification_fixed/pi05_sync-id/00.yaml')
    )
    specs = scene['scene_objects']
    bear, = (s['asset']['material_config'] for s in specs if s['asset']['kind'] == 'volume')
    assert 0.0 < bear['poissons_ratio'] < 0.25
    assert bear['k_damp'] > 0
    physics = physics_config('newton', specs)
    assert physics.use_cuda_graph is True
    assert physics.num_substeps == 1
    assert physics.soft_contact_cfg.soft_contact_ke == pytest.approx(bear['soft_contact_ke'])
    assert physics.soft_contact_cfg.soft_contact_kd == pytest.approx(bear['soft_contact_kd'])
    assert physics.soft_contact_cfg.soft_contact_mu == pytest.approx(bear['friction'])
    rigid_entry = next(entry for entry in physics.solver_cfg.entries if entry.name == 'rigid')
    assert rigid_entry.substeps == 4
    assert rigid_entry.include_body_shapes is False
    assert rigid_entry.include_static_shapes is False
    assert rigid_entry.solver_cfg.cone == 'elliptic'
    assert rigid_entry.solver_cfg.impratio == pytest.approx(10.0)
    soft_entry = next(entry for entry in physics.solver_cfg.entries if entry.name == 'soft')
    assert soft_entry.substeps == bear['substeps']
    assert soft_entry.solver_cfg.iterations == bear['iterations']
    assert soft_entry.solver_cfg.class_type == 'src.simulation_config.towel_vbd:NewtonPadVBDManager'
    assert soft_entry.solver_cfg.friction_epsilon == pytest.approx(bear.get('vbd_friction_epsilon', 0.002))
    proxy, = physics.solver_cfg.proxies
    assert proxy.proxy_relaxation == 0.0 and proxy.mass_scale == 64.0
    # Conflicting soft_contact_ke across two volume bodies must fail closed.
    bear_spec = next(s for s in specs if s['asset']['kind'] == 'volume')
    dup = copy.deepcopy(bear_spec)
    dup['name'] = 'bear_copy'
    dup['asset']['material_config']['soft_contact_ke'] = bear['soft_contact_ke'] * 2
    with pytest.raises(ValueError, match='Conflicting soft_contact_ke'):
        physics_config('newton', [*specs, dup])


def test_cooking_requires_connected_nondegenerate_volume():
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    assert tetrahedral_volume(points, [0, 1, 2, 3]) == pytest.approx(1 / 6)
    with pytest.raises(ValueError, match='disconnected'):
        tetrahedral_volume(np.r_[points, points + 3], np.arange(8))
    with pytest.raises(ValueError, match='degenerate'):
        tetrahedral_volume(points, [0, 1, 1, 3])


def test_material_pose_distinguishes_rigid_motion_from_squashing():
    rest = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    quaternion = [np.sqrt(.5), 0, 0, np.sqrt(.5)]
    delta = rotation_matrix(quaternion)
    current = rest @ delta.T + [4, 5, 6]
    pose, residual = fit_deformable_pose(rest, current, [.2, .3, .1, 1, 0, 0, 0])
    assert pose[:3] == pytest.approx([3.7, 5.2, 6.1])
    np.testing.assert_allclose(rotation_matrix(pose[3:]), delta, atol=1e-7)
    assert residual < 1e-12
    current[:, 2] *= .7
    assert fit_deformable_pose(rest, current, [0, 0, 0, 1, 0, 0, 0])[1] > .05


def test_soft_reset_restores_shape_velocity_free_targets_and_sampled_origin():
    torch = pytest.importorskip('torch')
    initial = [1, 2, 3, np.sqrt(.5), np.sqrt(.5), 0, 0]
    target = [4, 5, 6, np.sqrt(.5), 0, 0, np.sqrt(.5)]
    local = np.array([[0, 0, 0], [.1, 0, 0], [0, .2, 0], [0, 0, .3]])
    rest = local @ rotation_matrix(initial[3:]).T + initial[:3]
    default = torch.tensor(np.c_[rest, np.zeros_like(rest)][None], dtype=torch.float32)
    data = SimpleNamespace(default_nodal_state_w=SimpleNamespace(torch=default),
                           nodal_kinematic_target=SimpleNamespace(torch=torch.zeros(1, 4, 4)))
    writes = {}
    body = SimpleNamespace(data=data, write_nodal_state_to_sim=lambda x: writes.update(state=x.clone()),
        write_nodal_kinematic_target_to_sim=lambda x: writes.update(targets=x.clone()), reset=lambda: None)
    entry = {'key': 'soft', 'initial_pose': initial}
    runtime = {'static': {}, 'dynamic': {}, 'deformable': {'bear': entry, 'unselected': copy.copy(entry)}}
    runtime['deformable']['unselected']['key'] = 'absent'
    reset_scene_objects({'soft': body}, runtime, sampled={'bear': {'pose_world': target}})
    expected = local @ rotation_matrix(target[3:]).T + target[:3]
    np.testing.assert_allclose(writes['state'][0, :, :3], expected, atol=1e-6)
    assert torch.count_nonzero(writes['state'][..., 3:]) == 0
    assert torch.all(writes['targets'][..., 3] == 1)
    np.testing.assert_allclose(writes['targets'][..., :3], writes['state'][..., :3])
    assert torch.equal(data.default_nodal_state_w.torch, default)
    runtime['deformable'].pop('unselected')
    data.nodal_pos_w = SimpleNamespace(torch=writes['state'][..., :3])
    state = read_scene_object_states({'soft': body}, runtime)['bear']
    assert state['pose_world'][:3] == pytest.approx(target[:3], abs=1e-6)
    assert state['source'] == 'isaaclab_deformable_object'
    assert state['deformation_rms_m'] < 1e-6
    reset_scene_objects({'soft': body}, runtime)
    assert torch.equal(writes['state'], default)


def test_local_world_offsets_ignores_visual_only_static_shapes():
    newton = pytest.importorskip('newton')
    from src.simulation_config.towel_vbd import _local_world_offsets

    class _Arr:
        def __init__(self, data):
            self._data = np.asarray(data)

        def numpy(self):
            return self._data

    def _model(shape_types, shape_flags, shape_transforms=None):
        n_shapes = len(shape_types)
        if shape_transforms is None:
            shape_transforms = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (n_shapes, 1))
        return SimpleNamespace(
            particle_count=2,
            world_count=2,
            shape_count=n_shapes,
            shape_body=_Arr([-1] * n_shapes),
            shape_type=_Arr(shape_types),
            shape_flags=_Arr(shape_flags),
            shape_transform=_Arr(shape_transforms),
            particle_q=_Arr([[4.2, -3.9, 0.8], [-4.1, 4.1, 0.8]]),
            particle_world=_Arr([0, 1]),
        )

    vis = int(newton.ShapeFlags.VISIBLE)
    col = int(newton.ShapeFlags.COLLIDE_PARTICLES)
    plane = int(newton.GeoType.PLANE)
    mesh = int(newton.GeoType.MESH)

    # Visual-only background meshes alongside a horizontal ground plane must keep local-frame stepping enabled.
    offsets = _local_world_offsets(_model([mesh, plane, mesh], [vis, col, vis]))
    np.testing.assert_allclose(offsets, [[4.0, -4.0, 0.0], [-4.0, 4.0, 0.0]])

    # A static particle-colliding non-plane shape must disable local-frame stepping.
    assert _local_world_offsets(_model([plane, mesh], [col, col])) is None

    # A tilted static particle-colliding plane must also disable local-frame stepping.
    tilted = np.array([[0.0, 0.0, 0.0, np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]])
    assert _local_world_offsets(_model([plane], [col], shape_transforms=tilted)) is None
