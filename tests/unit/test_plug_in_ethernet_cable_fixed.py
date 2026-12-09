"""Unit tests for plug_in_ethernet_cable_fixed layout, multi-collider chassis, and articulated RJ45 cable."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.evaluation.managed import ManagedEvaluation, validate_managed_config
from src.evaluation.managed_wave import ManagedWave
from src.simulation_config.experiment_config import fingerprint, read_config, resolve_experiment
from src.simulation_config.isaac_scene_objects import read_scene_object_states, reset_scene_objects
from src.simulation_config.scene_profile import build_experiment_simulation_config

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / 'config/experiments/evaluation/plug_in_ethernet_cable_fixed'
RUN = FOLDER / 'pi05_sync-id'
EXPECTED_EPISODES = [0, 1, 2, 3, 4, 5, 6, 8, 9]


def test_plug_in_ethernet_cable_fixed_batch_and_episodes():
    batch_path = RUN / 'batch.json'
    manifest = read_config(batch_path)
    expected_members = [f'{ep:02d}.yaml' for ep in EXPECTED_EPISODES]
    assert manifest['members'] == expected_members

    resolved_batch = resolve_experiment(batch_path)
    sim_cfg = build_experiment_simulation_config(resolved_batch)
    validate_managed_config(resolved_batch, sim_cfg, num_envs=1)
    validate_managed_config(resolved_batch, build_experiment_simulation_config(resolved_batch), num_envs=4)
    validate_managed_config(resolved_batch, build_experiment_simulation_config(resolved_batch), num_envs=10)

    wave_controller = ManagedWave(resolved_batch, 10)
    wave_desc = wave_controller.submit({'schema_version': 2, 'op': 'describe', 'request_id': 'desc-10'})['result']
    assert wave_desc['num_envs'] == 10
    assert wave_desc['managed_rpc_versions'] == [2]
    assert wave_desc['evaluation']['episodes'] == len(EXPECTED_EPISODES)

    controller = ManagedEvaluation(resolved_batch)
    desc = controller.submit({'schema_version': 1, 'op': 'describe', 'request_id': 'desc'})['result']
    assert desc['evaluation']['episodes'] == len(EXPECTED_EPISODES)
    assert desc['evaluation']['max_steps'] == 8000
    assert desc['config_fingerprint'] == fingerprint(resolved_batch['sections'])

    review = json.loads((FOLDER / 'review/annotations.json').read_text())
    assert review['missing_source_episodes'] == [7]
    rows = review['layouts']
    assert [row['episode'] for row in rows] == EXPECTED_EPISODES
    assert [row['config'] for row in rows] == [f'pi05_sync-id/{m}' for m in expected_members]

    for idx, (row, member) in enumerate(zip(rows, resolved_batch['members'])):
        ep = row['episode']
        assert row['view'] == 'head' and row['frame'] == 0
        assert len(bytes.fromhex(row['sha256_rgb24'])) == 32
        cfg = build_experiment_simulation_config(member)
        validate_managed_config(member, cfg, num_envs=1)
        assert member['sections']['task']['reset'] is None
        assert member['sections']['output']['root'] == f'outputs/evaluation/plug_in_ethernet_cable_fixed/pi05_sync-id/{ep:02d}'
        assert cfg['use_fabric'] is False

        objs = {o['name']: o for o in cfg['scene_objects']}
        assert set(objs) == {'table', 'atx_chassis', 'ethernet_cable'}
        assert objs['table']['asset']['name'] == 'white_table'
        assert objs['atx_chassis']['asset']['name'] == 'atx_chassis_rj45'
        assert objs['atx_chassis']['asset']['physics']['body_type'] == 'kinematic'
        assert objs['atx_chassis']['asset']['physics']['collision'] == 'custom_parts'
        assert objs['ethernet_cable']['asset']['name'] == 'rj45_blue_cable'
        assert objs['ethernet_cable']['asset']['physics']['body_type'] == 'articulation'
        assert objs['ethernet_cable']['asset']['physics']['collision'] == 'articulation'

        # Exact grounding heights on the shared 0.75 m tabletop.
        assert objs['table']['bounds_world']['max'][2] == pytest.approx(0.75)
        assert objs['atx_chassis']['bounds_world']['min'][2] == pytest.approx(0.75, abs=1e-4)
        assert objs['ethernet_cable']['bounds_world']['min'][2] == pytest.approx(0.751, abs=1e-4)

        # Left-side episodes (0..4) vs right-side episodes (5, 6, 8, 9) in world +Y (robot left) / -Y (robot right).
        cable_y_world = objs['ethernet_cable']['pose_world'][1]
        if ep <= 4:
            assert row['cable_side'] == 'left'
            assert cable_y_world > 0.15
        else:
            assert row['cable_side'] == 'right'
            assert cable_y_world < -0.20

        # Background eval_bench matches table exactly.
        bg = cfg['scene_simulation']['background']
        assert Path(bg['usd_path']).name == 'eval_bench.usda'
        assert bg['position'] + bg['quaternion_wxyz'] == objs['table']['pose_world']

        reset_objs = controller.reset_options[idx]['fixed_layout']['objects']
        assert set(reset_objs) == {'atx_chassis', 'ethernet_cable'}
        assert 'table' not in reset_objs


def test_articulation_scene_object_reset_and_state_read():
    torch = pytest.importorskip('torch')
    art = Mock()
    art.data = SimpleNamespace(
        default_root_pose=SimpleNamespace(torch=torch.tensor([[0.1, 0.2, 0.76, 0.0, 0.0, 0.0, 1.0]])),
        default_root_vel=SimpleNamespace(torch=torch.zeros(1, 6)),
        default_joint_pos=SimpleNamespace(torch=torch.zeros(1, 28)),
        default_joint_vel=SimpleNamespace(torch=torch.ones(1, 28)),
        root_link_pose_w=SimpleNamespace(torch=torch.tensor([[0.5, 0.3, 0.757, 0.0, 0.0, 1.0, 0.0]])),
    )
    scene = {'scene_object_ethernet_cable': art}
    runtime = {'static': {}, 'kinematic': {}, 'dynamic': {}, 'articulation': {'ethernet_cable': 'scene_object_ethernet_cable'}}

    reset_scene_objects(scene, runtime, sampled={'ethernet_cable': {'pose_world': [0.5, 0.3, 0.757, 0.0, 0.0, 0.0, 1.0]}})
    art.write_root_pose_to_sim.assert_called_once()
    art.write_root_velocity_to_sim.assert_called_once()
    art.write_joint_state_to_sim.assert_called_once()
    jpos, jvel = art.write_joint_state_to_sim.call_args.args
    assert torch.count_nonzero(jvel) == 0
    assert jpos.shape == (1, 28)
    art.reset.assert_called_once()

    states = read_scene_object_states(scene, runtime, env_id=0)
    assert states['ethernet_cable']['source'] == 'isaaclab_articulation'
    assert np.allclose(states['ethernet_cable']['pose_world'], [0.5, 0.3, 0.757, 0.0, 0.0, 0.0, 1.0])


def test_box_decomposition_exact_for_atx_chassis_body_and_rejects_slanted():
    pytest.importorskip('pxr.Usd')
    from src.sim_assets_tools.simulation_mesh import combined
    from src.sim_assets_tools.usd_physics import _decompose_axis_aligned_boxes, _source_transform_matrix
    from src.simulation_config.experiment_config import read_json
    from src.simulation_config.glb_geometry import read_glb
    from src.simulation_config.scene_assets import _asset_profile, validate_asset

    spec = _asset_profile(read_json(ROOT / 'config/assets/atx_chassis_rj45.json'), ROOT / 'config/assets')
    validate_asset(spec)
    body_part = next(p for p in spec['physics']['collision_parts'] if p['name'] == 'body')
    assert body_part['collision'] == 'box_decomposition'

    tf = _source_transform_matrix(spec['source_transform'])
    verts, faces = combined(read_glb(body_part['path'], root_transform=tf)['primitives'])
    boxes = _decompose_axis_aligned_boxes(verts, faces)
    assert 4 <= len(boxes) <= 20

    # Exact volume conservation and pairwise non-overlap.
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    mesh_vol = float(np.sum(np.einsum('ij,ij->i', v0, np.cross(v1, v2))) / 6.0)
    box_vol = sum(float(np.prod(ext)) for _, ext in boxes)
    assert box_vol == pytest.approx(mesh_vol, rel=1e-6)
    bounds = [(c - 0.5 * e, c + 0.5 * e) for c, e in boxes]
    for i in range(len(bounds)):
        for j in range(i + 1, len(bounds)):
            ov = np.minimum(bounds[i][1], bounds[j][1]) - np.maximum(bounds[i][0], bounds[j][0])
            assert np.prod(np.maximum(ov, 0.0)) < 1e-12

    # Socket outer box and front approach corridor stay strictly clear of body boxes,
    # and the main rear panel sits flush at mouth.y (no 9 mm phantom air wall in front of PCI/fan).
    meta = read_json(ROOT / 'config/assets/metadata/rj45_insertion/atx_chassis_metadata.json')
    mouth_y = meta['socket_mouth_center_m'][1]
    smin = np.array(meta['socket_collider_bbox_min_m'], dtype=np.float64)
    smax = np.array(meta['socket_collider_bbox_max_m'], dtype=np.float64)
    corridor_min = np.array([smin[0] - 5e-4, -0.30, smin[2] - 5e-4])
    corridor_max = np.array([smax[0] + 5e-4, smax[1], smax[2] + 5e-4])
    for bmin, bmax in bounds:
        ov = np.minimum(bmax, corridor_max) - np.maximum(bmin, corridor_min)
        assert np.prod(np.maximum(ov, 0.0)) == 0.0
        if bmin[1] < mouth_y - 1e-4:
            # Only the vertical PCI retaining bar (x in [40.1, 47.6] mm) protrudes past mouth_y.
            assert bmin[0] >= 0.039 and bmax[0] <= 0.049

    # Non-orthogonal closed mesh (rotated cube) must be rejected explicitly.
    c, s = np.cos(0.3), np.sin(0.3)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
    cube_v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=np.float64) @ rot.T
    cube_f = np.array([
        [0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6],
        [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],
        [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5],
    ], dtype=np.int32)
    with pytest.raises(ValueError, match='axis-aligned'):
        _decompose_axis_aligned_boxes(cube_v, cube_f)


def test_published_atx_chassis_usd_uses_solid_boxes_and_stiff_rigid_target_contacts():
    Usd = pytest.importorskip('pxr.Usd')
    from pxr import UsdGeom, UsdPhysics
    from src.sim_assets_tools.build_usd import inspect_physics
    from src.sim_assets_tools.usd_physics import (
        RIGID_TARGET_MJC_PRIORITY, RIGID_TARGET_MJC_SOLIMP, RIGID_TARGET_MJC_SOLREF,
    )
    from src.simulation_config.asset_catalog import USD_ROOT, catalog

    if not (USD_ROOT / 'manifest.json').exists():
        pytest.skip('published USD catalog is not installed')
    directory, assets = catalog()
    if 'atx_chassis_rj45' not in assets:
        pytest.skip('atx_chassis_rj45 not present in published USD catalog')
    record = assets['atx_chassis_rj45']
    phys_path = directory / record['physics']['default']['newton']['path']
    inspect_physics(phys_path, record, 'newton', 'default')

    stage = Usd.Stage.Open(str(phys_path))
    root = stage.GetDefaultPrim()
    assert not root.GetChild('Collision').IsActive()
    parts = [c for c in root.GetChild('CollisionParts').GetChildren() if c.IsActive()]
    cubes = [p for p in parts if p.IsA(UsdGeom.Cube)]
    meshes = [p for p in parts if p.IsA(UsdGeom.Mesh)]
    assert len(cubes) >= 4
    assert [m.GetName() for m in meshes] == ['rj45_socket']
    assert 'NewtonSDFCollisionAPI' in meshes[0].GetMetadata('apiSchemas').GetAppliedItems()

    for part in parts:
        assert part.HasAPI(UsdPhysics.CollisionAPI)
        assert part.GetAttribute('mjc:priority').Get() == RIGID_TARGET_MJC_PRIORITY
        assert tuple(part.GetAttribute('mjc:solref').Get()) == pytest.approx(RIGID_TARGET_MJC_SOLREF)
        assert list(part.GetAttribute('mjc:solimp').Get()) == pytest.approx(RIGID_TARGET_MJC_SOLIMP)


def test_articulation_light_links_author_stiff_mjc_attrs_and_skip_heavy_links():
    Usd = pytest.importorskip('pxr.Usd')
    from pxr import UsdGeom
    from src.sim_assets_tools.usd_physics import (
        LIGHT_ARTICULATION_LINK_MJC_PRIORITY,
        LIGHT_ARTICULATION_LINK_MJC_SOLMIX,
        LIGHT_BODY_MJC_SOLIMP,
        LIGHT_BODY_MJC_SOLREF,
        _author_articulation,
    )

    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, '/Asset').GetPrim()
    stage.SetDefaultPrim(root)
    UsdGeom.Xform.Define(stage, '/Asset/LightSeg')
    UsdGeom.Xform.Define(stage, '/Asset/HeavySeg')
    physics = {
        'body_type': 'articulation',
        'collision': 'articulation',
        'friction': 0.55,
        'restitution': 0.0,
        'articulation': {
            'self_collision': False,
            'links': [
                {
                    'name': 'LightSeg',
                    'mass': 0.00061,
                    'collider': {'type': 'capsule', 'axis': 'Y', 'radius': 0.00275, 'height': 0.01325},
                },
                {
                    'name': 'HeavySeg',
                    'mass': 0.15,
                    'collider': {'type': 'capsule', 'axis': 'Y', 'radius': 0.01, 'height': 0.05},
                },
            ],
            'joints': [],
        },
    }
    _author_articulation(stage, root, physics, source_transform=None)

    light_col = stage.GetPrimAtPath('/Asset/LightSeg/Collider')
    assert light_col.GetAttribute('mjc:priority').Get() == LIGHT_ARTICULATION_LINK_MJC_PRIORITY
    assert light_col.GetAttribute('mjc:solmix').Get() == pytest.approx(LIGHT_ARTICULATION_LINK_MJC_SOLMIX)
    assert tuple(light_col.GetAttribute('mjc:solref').Get()) == pytest.approx(LIGHT_BODY_MJC_SOLREF)
    assert list(light_col.GetAttribute('mjc:solimp').Get()) == pytest.approx(LIGHT_BODY_MJC_SOLIMP)

    heavy_col = stage.GetPrimAtPath('/Asset/HeavySeg/Collider')
    for attr_name in ('mjc:priority', 'mjc:solmix', 'mjc:solref', 'mjc:solimp'):
        attr = heavy_col.GetAttribute(attr_name)
        assert not (attr and attr.HasAuthoredValue())


def test_published_rj45_cable_usd_uses_stiff_light_articulation_contacts():
    Usd = pytest.importorskip('pxr.Usd')
    from pxr import UsdPhysics
    from src.sim_assets_tools.build_usd import inspect_physics
    from src.sim_assets_tools.usd_physics import (
        LIGHT_ARTICULATION_LINK_MJC_PRIORITY,
        LIGHT_ARTICULATION_LINK_MJC_SOLMIX,
        LIGHT_BODY_MJC_SOLIMP,
        LIGHT_BODY_MJC_SOLREF,
    )
    from src.simulation_config.asset_catalog import USD_ROOT, catalog

    if not (USD_ROOT / 'manifest.json').exists():
        pytest.skip('published USD catalog is not installed')
    directory, assets = catalog()
    if 'rj45_blue_cable' not in assets:
        pytest.skip('rj45_blue_cable not present in published USD catalog')
    record = assets['rj45_blue_cable']
    phys_path = directory / record['physics']['default']['newton']['path']
    inspect_physics(phys_path, record, 'newton', 'default')

    stage = Usd.Stage.Open(str(phys_path))
    root = stage.GetDefaultPrim()
    links = record['physics']['default']['newton']['material']['articulation']['links']
    assert len(links) == 11
    for link in links:
        col = root.GetChild(link['name']).GetChild('Collider')
        assert col.HasAPI(UsdPhysics.CollisionAPI)
        assert col.GetAttribute('mjc:priority').Get() == LIGHT_ARTICULATION_LINK_MJC_PRIORITY
        assert col.GetAttribute('mjc:solmix').Get() == pytest.approx(LIGHT_ARTICULATION_LINK_MJC_SOLMIX)
        assert tuple(col.GetAttribute('mjc:solref').Get()) == pytest.approx(LIGHT_BODY_MJC_SOLREF)
        assert list(col.GetAttribute('mjc:solimp').Get()) == pytest.approx(LIGHT_BODY_MJC_SOLIMP)


def test_published_rj45_transparency_and_chassis_metal_materials():
    Usd = pytest.importorskip('pxr.Usd')
    from pxr import UsdShade
    from src.simulation_config.asset_catalog import USD_ROOT, catalog

    if not (USD_ROOT / 'manifest.json').exists():
        pytest.skip('published USD catalog is not installed')
    directory, assets = catalog()
    if 'rj45_blue_cable' not in assets or 'atx_chassis_rj45' not in assets:
        pytest.skip('rj45_blue_cable or atx_chassis_rj45 not present in published USD catalog')

    # Verify RJ45 clear polycarbonate and vinyl cap are translucent while opaque parts stay opaque.
    cable_geom = directory / assets['rj45_blue_cable']['geometry']['path']
    cable_stage = Usd.Stage.Open(str(cable_geom))
    transmissive_checked = 0
    opaque_checked = 0
    for prim in cable_stage.Traverse():
        if not prim.IsA(UsdShade.Material) or not prim.GetChild('Surface'):
            continue
        sname = prim.GetCustomDataByKey('source_material_name')
        surf = UsdShade.Shader(prim.GetChild('Surface'))
        op = float(surf.GetInput('opacity').Get())
        if sname in ('Tool-polished clear polycarbonate', 'Clear flexible vinyl dust cover'):
            assert 0.10 <= op <= 0.30
            assert float(surf.GetInput('clearcoat').Get()) >= 0.80
            assert float(surf.GetInput('ior').Get()) >= 1.45
            transmissive_checked += 1
        else:
            assert op == pytest.approx(1.0)
            opaque_checked += 1
    assert transmissive_checked == 4
    assert opaque_checked >= 10

    # Verify ATX chassis calibrated bare metal finishes without altering dark outer paint.
    chassis_geom = directory / assets['atx_chassis_rj45']['geometry']['path']
    chassis_stage = Usd.Stage.Open(str(chassis_geom))
    by_name = {}
    for prim in chassis_stage.Traverse():
        if prim.IsA(UsdShade.Material) and prim.GetChild('Surface'):
            by_name[prim.GetCustomDataByKey('source_material_name')] = UsdShade.Shader(prim.GetChild('Surface'))
    for metal_name in ('aged galvanized chassis steel', 'motherboard IO shield silver', 'worn bright rolled steel edges'):
        sh = by_name[metal_name]
        assert float(sh.GetInput('metallic').Get()) <= 0.20
        assert float(sh.GetInput('clearcoat').Get()) >= 0.25
    assert float(by_name['charcoal textured powder coat'].GetInput('metallic').Get()) == pytest.approx(0.52, abs=1e-3)
    assert float(by_name['dark charcoal folded edges'].GetInput('metallic').Get()) == pytest.approx(0.55, abs=1e-3)
