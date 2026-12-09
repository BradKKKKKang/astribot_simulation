"""CPU contracts for metric web visuals and schema-v1 catalog publication."""
import copy
import hashlib
import io
import json
import struct
import sys

import numpy as np
from PIL import Image
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
import pytest

from src.sim_assets_tools import build_usd, web_glb
from src.sim_assets_tools.usd_geometry import _adjust_base_color, _source_transform_matrix
from src.simulation_config import asset_catalog
from src.simulation_config.glb_geometry import read_glb
from src.simulation_config.scene_assets import _asset_profile, baked_geometry


def profile(name):
    return _asset_profile({'ref': name + '.json'}, build_usd.CONFIG)


def checked_glb(path, entry):
    data = path.read_bytes()
    assert entry == {'path': path.name, 'sha256': hashlib.sha256(data).hexdigest()}
    magic, version, size, json_size, json_type = struct.unpack_from('<4sIIII', data)
    assert (magic, version, size, json_type) == (b'glTF', 2, len(data), 0x4e4f534a)
    binary_size, binary_type = struct.unpack_from('<II', data, 20 + json_size)
    assert binary_type == 0x004e4942 and json_size % 4 == binary_size % 4 == 0
    assert size == 28 + json_size + binary_size
    chunk = data[20:20 + json_size]
    assert chunk.rstrip(b' ').endswith(b'}')
    result = read_glb(path, root_transform=np.eye(4))
    doc = result['document']
    assert doc['asset']['version'] == '2.0'
    length = doc['buffers'][0]['byteLength']
    assert 0 <= binary_size - length <= 3 and result['binary'][length:] == bytes(binary_size - length)
    for view in doc['bufferViews']:
        assert view['byteOffset'] % 4 == 0
        assert view['byteOffset'] + view['byteLength'] <= length
    return result


def image_bytes(source, index):
    img = source['document']['images'][index]
    view = source['document']['bufferViews'][img['bufferView']]
    start = view.get('byteOffset', 0)
    return source['binary'][start:start + view['byteLength']]


@pytest.mark.parametrize('name', ['red_markpen', 'blue_button'])
def test_asset_metric_frame_bounds_and_materials(tmp_path, name):
    asset = profile(name)
    source = baked_geometry(asset)
    path = tmp_path / (name + '.glb')
    result = checked_glb(path, web_glb.write_asset_web_glb(path, asset))
    nodes = result['document']['nodes']
    assert nodes == [{'name': name, 'mesh': 0}]
    primitives = result['document']['meshes'][0]['primitives']
    assert len(primitives) == len(source['primitives'])
    for before, after, primitive in zip(source['primitives'], result['primitives'], primitives):
        np.testing.assert_allclose(after['vertices'], before['vertices'], atol=1e-5, rtol=0)
        np.testing.assert_array_equal(after['faces'], before['faces'])
        pos = result['document']['accessors'][primitive['attributes']['POSITION']]
        np.testing.assert_allclose([pos['min'], pos['max']],
                                   [before['vertices'].min(0), before['vertices'].max(0)], atol=1e-5)
        idx = result['document']['accessors'][primitive['indices']]
        assert (pos['type'], pos['componentType'], idx['type'], idx['componentType']) == ('VEC3', 5126, 'SCALAR', 5125)
        np.testing.assert_allclose(np.linalg.norm(after['attributes']['NORMAL'], axis=1), 1., atol=1e-6)
        material = source['document']['materials'][before['material']]
        base = material.get('pbrMetallicRoughness', {}).get('baseColorFactor', [1]*4)
        actual = result['document']['materials'][after['material']]
        assert actual['pbrMetallicRoughness']['baseColorFactor'] == _adjust_base_color(base, asset.get('material', {}))


def test_textured_asset_keeps_gltf_uvs_and_embedded_images(tmp_path):
    asset = profile('white_box_cover')
    source = baked_geometry(asset)
    path = tmp_path / 'cover.glb'
    result = checked_glb(path, web_glb.write_asset_web_glb(path, asset))
    used_images = set()
    for before, after in zip(source['primitives'], result['primitives']):
        if 'TEXCOORD_0' in before['attributes']:
            np.testing.assert_array_equal(after['attributes']['TEXCOORD_0'], before['attributes']['TEXCOORD_0'])
        else:
            assert 'TEXCOORD_0' not in after['attributes']
        old = source['document']['materials'][before['material']]
        new = result['document']['materials'][after['material']]
        for src, dst in [(old, new), (old['pbrMetallicRoughness'], new['pbrMetallicRoughness'])]:
            for key in (k for k in src if k.endswith('Texture')):
                t1 = source['document']['textures'][src[key]['index']]
                t2 = result['document']['textures'][dst[key]['index']]
                data = image_bytes(result, t2['source'])
                assert data == image_bytes(source, t1['source'])
                with Image.open(io.BytesIO(data)) as img:
                    assert Image.MIME[img.format] == result['document']['images'][t2['source']]['mimeType']
                    img.verify()
                if 'sampler' in t1:
                    assert result['document']['samplers'][t2['sampler']] == source['document']['samplers'][t1['sampler']]
                used_images.add(t2['source'])
    assert used_images and used_images == set(range(len(result['document']['images'])))


def test_asset_scale_winding_color_and_normals(tmp_path):
    asset = profile('jitui')
    asset['geometry']['baked_scale'] = [.5, 1., 2.]
    asset['geometry']['meters_per_unit'] = .1
    asset['material'].update(clearcoat=.9, clearcoat_roughness=.3)
    scale = (-1., 2., 3.)
    before = baked_geometry(asset, scale)['primitives'][0]
    path = tmp_path / 'color.glb'
    result = checked_glb(path, web_glb.write_asset_web_glb(path, asset, scale))
    after = result['primitives'][0]
    np.testing.assert_allclose(after['vertices'], before['vertices'], atol=1e-6)
    np.testing.assert_array_equal(after['faces'], before['faces'])
    np.testing.assert_allclose(after['attributes']['NORMAL'], before['attributes']['NORMAL'], atol=1e-6)
    colors = before['attributes']['COLOR_0'].copy()
    colors[:, :3] = np.clip(colors[:, :3] @ np.array(asset['material']['vertex_color_matrix']).T, 0, 1)
    np.testing.assert_allclose(after['attributes']['COLOR_0'], colors, atol=1e-6)
    coat = result['document']['materials'][0]['extensions']['KHR_materials_clearcoat']
    assert (coat['clearcoatFactor'], coat['clearcoatRoughnessFactor']) == (.9, .3)
    assert 'KHR_materials_clearcoat' in result['document']['extensionsUsed']


@pytest.mark.parametrize('authored', [None, [[0, 0, 0], [np.nan, 0, 0], [0, -2, 0], [0, 0, 0]]])
def test_missing_and_invalid_normals_fall_back_to_geometry(authored):
    points = np.array([[0., 0, 0], [1., 0, 0], [0., 0, 1], [0., 0, 0]])
    normals = web_glb._asset_normals(points, np.array([[0, 1, 2]]), authored)
    np.testing.assert_array_equal(normals, [[0, -1, 0]] * 3 + [[0, 0, 1]])


def test_articulation_preserves_link_frames_and_offsets(tmp_path):
    asset = profile('rj45_blue_cable')
    links = asset['physics']['articulation']['links']
    path = tmp_path / 'cable.glb'
    result = checked_glb(path, web_glb.write_asset_web_glb(path, asset))
    nodes = result['document']['nodes']
    assert len(nodes) == len(links) == 11
    assert result['document']['scenes'][0]['nodes'] == list(range(11))
    assert [x['name'] for x in nodes] == [x['name'] for x in links]
    assert {'KHR_materials_transmission', 'KHR_materials_ior'} <= set(result['document']['extensionsUsed'])
    for node, link in zip(nodes, links):
        assert node['translation'] == link['position']
        source = read_glb(link['visual_path'], root_transform=_source_transform_matrix(asset))
        parts = [p for p in result['primitives'] if p['node'] == link['name']]
        assert len(parts) == len(source['primitives'])
        for part, original in zip(parts, source['primitives']):
            expected = original['vertices'] + link.get('visual_offset', [0]*3) + np.array(link['position'])
            np.testing.assert_allclose(part['vertices'], expected, atol=1e-6)


@pytest.mark.skipif(not web_glb.DEFAULT_USD.is_file(), reason='textured S1 USD is absent')
def test_textured_s1_has_every_body_and_wheel(tmp_path):
    path = tmp_path / 's1.glb'
    result = checked_glb(path, web_glb.write_robot_web_glb(path, stage_path=web_glb.DEFAULT_USD))
    stage = Usd.Stage.Open(str(web_glb.DEFAULT_USD))
    root = stage.GetPrimAtPath('/World/astribot_whole_body')
    prims = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
    bodies = {p.GetName(): p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    nodes = result['document']['nodes']
    assert len(nodes) == len(bodies) == 33
    assert set(bodies) == {node['name'] for node in nodes}
    cache = UsdGeom.XformCache()
    for node in nodes:
        np.testing.assert_array_equal(node['matrix'], np.asarray(cache.GetLocalToWorldTransform(bodies[node['name']])).ravel())
    wheels = [UsdGeom.Mesh(p) for p in prims if p.IsA(UsdGeom.Mesh) and 'appearance_wheels' in str(p.GetPath()).split('/')]
    assert len(wheels) == 4
    torso_bounds = [(p['vertices'].min(0), p['vertices'].max(0))
                    for p in result['primitives'] if p['node'] == 'astribot_torso_base']
    for wheel in wheels:
        transform = np.asarray(cache.GetLocalToWorldTransform(wheel.GetPrim()))
        pts = np.asarray(wheel.GetPointsAttr().Get()) @ transform[:3, :3] + transform[3, :3]
        assert any(np.allclose(bounds, [pts.min(0), pts.max(0)], atol=1e-6) for bounds in torso_bounds)
    textures = {p.read_bytes() for p in (web_glb.DEFAULT_USD.parent/'textures').glob('*.png')}
    doc = result['document']
    assert len(doc['images']) == len(doc['textures']) == len(textures) == 4
    assert {image_bytes(result, i) for i in range(4)} == textures
    assert {m['pbrMetallicRoughness']['baseColorTexture']['index'] for m in doc['materials']
            if 'baseColorTexture' in m['pbrMetallicRoughness']} == set(range(4))


def test_robot_corner_attributes_body_frame_and_cache_key(tmp_path):
    path = tmp_path / 'robot.usda'
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, 'Z')
    body = UsdGeom.Xform.Define(stage, '/World/astribot_whole_body/group/body')
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    body.AddTranslateOp().Set((1, 2, 3))
    base = str(body.GetPath())
    mesh = UsdGeom.Mesh.Define(stage, base + '/visuals/test')
    mesh.AddScaleOp().Set((2, 1, 3))
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 1), (1, 1, 1)])
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 2, 1, 3])
    mesh.CreateOrientationAttr('leftHanded')
    mesh.CreateNormalsAttr([(0, 1, -1)] * 3 + [(0, 0, 0)] * 3)
    mesh.SetNormalsInterpolation('faceVarying')
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, 'faceVarying')
    st.Set([(0, .1), (.5, .2), (.6, .4), (.8, .3)])
    st.SetIndices([0, 1, 2, 3, 1, 2])
    for subpath in ('collisions/no', 'visuals/hidden'):
        unused = UsdGeom.Mesh.Define(stage, base + '/' + subpath)
        if subpath.endswith('hidden'):
            unused.MakeInvisible()
        unused.CreatePointsAttr([(0, 0, 0), (10, 0, 0), (0, 10, 0)])
        unused.CreateFaceVertexCountsAttr([3])
        unused.CreateFaceVertexIndicesAttr([0, 1, 2])
    stage.GetRootLayer().Save()
    key = web_glb.robot_web_glb_input_key(path)
    out = tmp_path/'robot.glb'
    result = checked_glb(out, web_glb.write_robot_web_glb(out, stage_path=path))
    assert len(result['primitives']) == 1
    prim = result['primitives'][0]
    corners = prim['faces'].ravel()
    original = np.asarray(mesh.GetPointsAttr().Get())
    np.testing.assert_allclose(prim['vertices'][corners], original[[0, 2, 1, 2, 3, 1]] * [2, 1, 3] + [1, 2, 3])
    normals = np.array([0., 1., -1./3.])
    np.testing.assert_allclose(prim['attributes']['NORMAL'][corners], [normals/np.linalg.norm(normals)] * 6, atol=1e-6)
    np.testing.assert_allclose(prim['attributes']['TEXCOORD_0'][corners],
                               [(0, .9), (.6, .6), (.5, .8), (.8, .7), (.6, .6), (.5, .8)], atol=1e-6)

    mat = UsdShade.Material.Define(stage, '/Looks/Mat')
    shader = UsdShade.Shader.Define(stage, '/Looks/Mat/Preview')
    shader.CreateIdAttr('UsdPreviewSurface')
    texture = UsdShade.Shader.Define(stage, '/Looks/Mat/Map')
    texture.CreateIdAttr('UsdUVTexture')
    texture.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('map.png'))
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), 'rgb')
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    stage.GetRootLayer().Save()
    Image.new('RGB', (1, 1), 'red').save(tmp_path/'map.png')
    key_with_material = web_glb.robot_web_glb_input_key(path)
    assert key_with_material != key
    Image.new('RGB', (1, 1), 'blue').save(tmp_path/'map.png')
    assert web_glb.robot_web_glb_input_key(path) != key_with_material


def artifact(directory, name, data):
    (directory / name).write_bytes(data)
    return {'path': name, 'sha256': hashlib.sha256(data).hexdigest()}


def staging_catalog(directory):
    (directory / 'textures').mkdir(parents=True)
    geometry = artifact(directory, 'blue_button_geom.usd', b'original geometry')
    physics = artifact(directory, 'blue_button_default_newton_phys.usd', b'original physics')
    physics['material'] = {'mass': .1}
    source = profile('blue_button')['source']
    record = {'id': 'blue_button', 'default_variant': 'default', 'body_type': 'dynamic', 'kind': 'none',
              'source': source, 'geometry': geometry, 'physics': {'default': {'newton': physics}},
              'bounds_m': [[0, 0, 0], [1, 1, 1]], 'support_vertices_m': [[0, 0, 0]], 'surfaces': {}}
    doc = {'schema_version': 1, 'assets': {'blue_button': record},
           'robot_layers': {'astribot_s1_newton': artifact(directory, 'newton.usd', b'original robot')}}
    (directory / 'manifest.json').write_text(json.dumps(doc))
    return doc


def test_publish_optional_artifacts_and_catalog_compatibility(tmp_path):
    staging, out = tmp_path / 'stage', tmp_path / 'published'
    doc = staging_catalog(staging)
    build_usd.publish(staging, out)
    assert asset_catalog.robot_web_glb_path(out) is None
    assert asset_catalog.web_glb_path('blue_button', out) is None
    assert asset_catalog.catalog_summary(out)['assets']['blue_button']['web_glb'] is None
    rigid = doc['assets']['blue_button']
    cloth = copy.deepcopy(rigid)
    cloth.update(id='cloth', kind='surface', body_type='cloth')
    cloth['physics']['default']['newton']['material'] = {'vbd_friction': .25, 'thickness_m': .01}
    doc['assets']['cloth'] = cloth
    rigid['web_glb'] = artifact(staging, 'blue_button_web.glb', b'asset GLB')
    rigid['web_glb']['input_sha256'] = 'writer key'
    robot = artifact(staging, 'astribot_s1_web.glb', b'robot GLB')
    doc['robot_layers']['astribot_s1_web'] = robot
    (staging/'manifest.json').write_text(json.dumps(doc))
    build_usd.publish(staging, out)
    directory, manifest = asset_catalog.manifest_document(out)
    assert directory == (out/'.current').resolve() and manifest == doc
    assert asset_catalog.web_glb_path('blue_button', out) == directory/rigid['web_glb']['path']
    assert asset_catalog.robot_web_glb_path(out) == directory/robot['path']
    profiles = tmp_path/'profiles'
    profiles.mkdir()
    (profiles/'blue_button.json').write_text(json.dumps({'label': 'Blue push button'}))
    summary = asset_catalog.catalog_summary(out, config_assets_dir=profiles)
    assert summary['usd_root'] == str(directory) and summary['robot_web_glb'] == robot
    assert summary['assets']['blue_button'] == {
        'id': 'blue_button', 'label': 'Blue push button', 'body_type': 'dynamic', 'kind': 'none',
        'default_variant': 'default', 'bounds_m': rigid['bounds_m'],
        'support_vertices_m': rigid['support_vertices_m'], 'surfaces': {}, 'vbd_params': {},
        'web_glb': {k: rigid['web_glb'][k] for k in ('path', 'sha256')}}
    assert summary['assets']['cloth']['vbd_params'] == {'vbd_friction': .25}
    assert summary['assets']['cloth']['label'] == 'cloth'
    assert json.loads(json.dumps(summary)) == summary
    selection = asset_catalog.select_asset(asset_catalog.catalog(out), {'id': 'blue_button'}, 'newton', [1]*3)
    assert selection == {
        'name': 'blue_button', 'variant': 'default', 'preset': 'newton',
        'geometry_path': str(directory/'blue_button_geom.usd'), 'geometry_sha256': rigid['geometry']['sha256'],
        'usd_path': str(directory/'blue_button_default_newton_phys.usd'),
        'sha256': rigid['physics']['default']['newton']['sha256'], 'source': rigid['source'],
        'physics': {'body_type': 'dynamic', 'mass': .1}, 'surfaces': {}, 'kind': 'none', 'material_config': {'mass': .1}}

    for entry in (rigid['web_glb'], robot):
        path = staging / entry['path']
        original = path.read_bytes()
        path.write_bytes(b'tampered')
        with pytest.raises(ValueError, match=entry['path']):
            build_usd.publish(staging, out)
        assert (out/'.current').resolve() == directory
        path.write_bytes(original)
    # Legacy publications also retire the now-dangling web artifact aliases.
    del rigid['web_glb'], doc['robot_layers']['astribot_s1_web']
    for path in staging.glob('*_web.glb'):
        path.unlink()
    (staging/'manifest.json').write_text(json.dumps(doc))
    build_usd.publish(staging, out)
    assert not list(out.glob('*_web.glb'))


@pytest.mark.parametrize('managed', [True, False])
def test_web_only_cli_preserves_catalog_caches_and_isolates_failures(tmp_path, monkeypatch, managed):
    staging = tmp_path / 'staging'
    doc = staging_catalog(staging)
    # The extra record is intentionally absent from config/assets.
    doc['assets']['legacy'] = {**doc['assets']['blue_button'], 'id': 'legacy'}
    doc['existing_metadata'] = {'keep': True}
    (staging/'manifest.json').write_text(json.dumps(doc))
    out = tmp_path/'published' if managed else staging
    if managed:
        build_usd.publish(staging, out)
    old_dir, _ = asset_catalog.manifest_document(out)
    def selection_fingerprint():
        selected = asset_catalog.select_asset(asset_catalog.catalog(out), {'id': 'blue_button'}, 'newton', [1]*3)
        return build_usd.fingerprint(selected)
    original_fingerprint = selection_fingerprint()
    calls = []
    def robot_writer(path):
        calls.append(path.name)
        return artifact(path.parent, path.name, b'robot fixture')
    monkeypatch.setattr(web_glb, 'write_robot_web_glb', robot_writer)
    monkeypatch.setattr(web_glb, 'robot_web_glb_input_key', lambda: 'robot input')
    monkeypatch.setitem(sys.modules, 'isaaclab.app', None)
    monkeypatch.setattr(sys, 'argv', ['build_usd', '--web-glb-only', '--output', str(out), '--keep-versions', '2'])
    build_usd.main()
    after_dir, after = asset_catalog.manifest_document(out)
    assert after_dir == old_dir and selection_fingerprint() == original_fingerprint
    stripped = copy.deepcopy(after)
    entry = stripped['assets']['blue_button'].pop('web_glb')
    assert entry['input_sha256'] == web_glb.web_glb_input_key(profile('blue_button'))
    stripped['robot_layers'].pop('astribot_s1_web')
    assert stripped == doc
    for artifact_name in ('blue_button_geom.usd', 'blue_button_default_newton_phys.usd', 'newton.usd'):
        assert (out/artifact_name).read_bytes() == (staging/artifact_name).read_bytes()
    assert calls == ['astribot_s1_web.glb']
    original_asset_writer = web_glb.write_asset_web_glb
    def fail(*args):
        raise RuntimeError('export attempted')
    monkeypatch.setattr(web_glb, 'write_asset_web_glb', fail)
    monkeypatch.setattr(web_glb, 'write_robot_web_glb', fail)
    monkeypatch.setattr(sys, 'argv', [*sys.argv, '--asset', 'blue_button'])
    original_inode = (after_dir/entry['path']).stat().st_ino
    build_usd.main()
    directory, rerun = asset_catalog.manifest_document(out)
    assert rerun == after
    assert (directory/entry['path']).stat().st_ino == original_inode
    # A valid input key alone must never authorize reusing damaged bytes.
    (directory/entry['path']).write_bytes(b'bad')
    with pytest.raises(ValueError, match='digest changed'):
        asset_catalog.web_glb_path('blue_button', out)
    with pytest.raises(RuntimeError, match='export attempted'):
        build_usd.main()
    assert asset_catalog.manifest_document(out) == (directory, after)
    monkeypatch.setattr(web_glb, 'write_asset_web_glb', original_asset_writer)
    build_usd.main()
    assert build_usd.digest(asset_catalog.web_glb_path('blue_button', out)) == entry['sha256']
    if not managed:
        published = tmp_path/'from-flat'
        build_usd.publish(out, published)
        assert asset_catalog.manifest_document(published)[1] == after


@pytest.mark.parametrize('both', [False, True])
def test_only_referenced_materials_and_textures_survive_overrides(tmp_path, both):
    asset = profile('white_box_cover')
    source = baked_geometry(asset)
    doc = copy.deepcopy(source['document'])
    # The only referenced material is last. Texture zero is deliberately unused.
    mat = {'doubleSided': True, 'alphaMode': 'MASK', 'alphaCutoff': .25,
           'pbrMetallicRoughness': {'metallicRoughnessTexture': {'index': 2}},
           'emissiveFactor': [.1, .2, .3], 'emissiveTexture': {'index': 1},
           'normalTexture': {'index': 1, 'scale': .6}, 'occlusionTexture': {'index': 1}}
    doc['textures'] = [{'source': 0}, {'source': 1}, {'source': 0}]
    doc['materials'].append(mat)
    prim = next(p for m in doc['meshes'] for p in m['primitives'] if 'TEXCOORD_0' in p['attributes'])
    prim['material'] = len(doc['materials']) - 1
    doc.update(meshes=[{'primitives': [prim]}], nodes=[{'mesh': 0}], scenes=[{'nodes': [0]}], scene=0)
    # The cover's two source image entries have identical bytes. Give the
    # metal/roughness texture distinct bytes to exercise reference pruning.
    image = io.BytesIO()
    Image.new('RGB', (1, 1), (0, 128, 32)).save(image, format='PNG')
    metal_rough = image.getvalue()
    doc['images'][0] = {'mimeType': 'image/png', 'bufferView': len(doc['bufferViews'])}
    doc['bufferViews'].append({'buffer': 0, 'byteOffset': len(source['binary']), 'byteLength': len(metal_rough)})
    binary = source['binary'] + metal_rough
    doc['buffers'] = [{'byteLength': len(binary)}]
    binary += bytes(-len(binary) % 4)
    encoded = json.dumps(doc).encode()
    encoded += b' ' * (-len(encoded) % 4)
    raw = (struct.pack('<4sIIII', b'glTF', 2, 28 + len(encoded) + len(binary), len(encoded), 0x4e4f534a)
           + encoded + struct.pack('<II', len(binary), 0x004e4942) + binary)
    asset['source'] = artifact(tmp_path, 'source.glb', raw)
    asset['source']['path'] = str(tmp_path/'source.glb')
    asset['material'] = {'roughness': .8, 'base_color_scale': [.8, .7, .6]}
    if both:
        asset['material']['metallic'] = .2
    path = tmp_path/'result.glb'
    result = checked_glb(path, web_glb.write_asset_web_glb(path, asset))
    out = result['document']
    assert len(out['materials']) == 1
    assert len(out['textures']) == len(out['images']) == (1 if both else 2)
    new = out['materials'][0]
    for field in ('alphaMode', 'alphaCutoff', 'emissiveFactor', 'doubleSided'):
        assert new[field] == mat[field]
    for field in ('emissiveTexture', 'occlusionTexture', 'normalTexture'):
        assert image_bytes(result, out['textures'][new[field]['index']]['source']) == image_bytes(source, 1)
    pbr = new['pbrMetallicRoughness']
    assert pbr['baseColorFactor'] == [.8, .7, .6, 1.] and pbr['roughnessFactor'] == .8
    if both:
        assert pbr['metallicFactor'] == .2 and 'metallicRoughnessTexture' not in pbr
    else:
        texture = out['textures'][pbr['metallicRoughnessTexture']['index']]
        assert image_bytes(result, texture['source']) == metal_rough


def test_compile_one_sized_geometry_and_physics_only_carryover(tmp_path, monkeypatch):
    asset = profile('blue_button')
    del asset['physics']
    asset['name'] = 'blue_button_large'
    scale = [2, 3, 4]
    asset['geometry']['baked_scale'] = scale
    record = build_usd.compile_one(tmp_path, asset, None, 'none', None, None, 'blue_button', scale)
    path = tmp_path / record['web_glb']['path']
    parts = read_glb(path)['primitives']
    points = np.concatenate([part['vertices'] for part in parts])
    np.testing.assert_allclose([points.min(0), points.max(0)], record['bounds_m'], atol=1e-6)

    def fail(*args):
        pytest.fail('cached or physics-only compile regenerated web geometry')
    monkeypatch.setattr(web_glb, 'write_asset_web_glb', fail)
    reused = build_usd.compile_one(tmp_path, asset, record, 'none', None, None, 'blue_button', scale)
    assert reused['web_glb'] == record['web_glb']
    sibling = tmp_path/'other'
    sibling.mkdir()
    carried = build_usd.compile_one(sibling, asset, record, 'none', tmp_path/record['geometry']['path'], None)
    assert carried['web_glb'] == record['web_glb']
    assert (sibling/path.name).read_bytes() == path.read_bytes()
