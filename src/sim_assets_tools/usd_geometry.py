"""Bake GLB geometry and glTF appearance into a portable OpenUSD layer."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt

from src.simulation_config.scene_assets import baked_geometry, transformed_primitives
from .simulation_mesh import combined, centerline, ordered_line, surface, volume


def stage_at(path):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/Asset').GetPrim())
    return stage


def points(value):
    return Vt.Vec3fArray.FromNumpy(np.asarray(value, np.float32))


def mesh(stage, path, p, f):
    item = UsdGeom.Mesh.Define(stage, path)
    item.CreatePointsAttr(points(p))
    item.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.astype('i').ravel()))
    item.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, 'i')))
    item.CreateSubdivisionSchemeAttr('none')
    item.CreateExtentAttr(points([p.min(0), p.max(0)]))
    return item


def material(stage, index, colored, source, overrides, directory):
    document = source['document']
    spec = document['materials'][index] if index is not None else {}
    pbr = spec.get('pbrMetallicRoughness', {})
    path = f'/Asset/Materials/m_{index}_{int(colored)}'
    mat = UsdShade.Material.Get(stage, path)
    if mat:
        return mat
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + '/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    types = Sdf.ValueTypeNames
    color = pbr.get('baseColorFactor', [1., 1., 1., 1.])
    rough = overrides.get('roughness', pbr.get('roughnessFactor', 1.))
    metal = overrides.get('metallic', pbr.get('metallicFactor', 1.))
    diffuse = shader.CreateInput('diffuseColor', types.Color3f)
    diffuse.Set(tuple(color[:3]))
    opacity = shader.CreateInput('opacity', types.Float)
    opacity.Set(color[3])
    shader.CreateInput('metallic', types.Float).Set(metal)
    shader.CreateInput('roughness', types.Float).Set(rough)
    extensions = spec.get('extensions', {})
    coat = extensions.get('KHR_materials_clearcoat', {})
    if extensions:
        # UsdPreviewSurface has no sheen or clearcoat-normal port. Keep the
        # original factors and texture network available to a richer renderer.
        mat.GetPrim().SetCustomDataByKey('gltf_material_extensions', json.dumps(extensions, sort_keys=True))
    mat.GetPrim().SetCustomDataByKey('source_material_name', spec.get('name', 'Material'))
    for port_name, factor in [('clearcoat', coat.get('clearcoatFactor')),
                              ('clearcoatRoughness', coat.get('clearcoatRoughnessFactor')),
                              ('ior', extensions.get('KHR_materials_ior', {}).get('ior'))]:
        if factor is not None:
            shader.CreateInput(port_name, types.Float).Set(factor)
    if colored:
        reader = UsdShade.Shader.Define(stage, path + '/VertexColor')
        reader.CreateIdAttr('UsdPrimvarReader_float3')
        reader.CreateInput('varname', types.Token).Set('displayColor')
        diffuse.ConnectToSource(reader.ConnectableAPI(), 'result')
    for name, texture in [('BaseColor', pbr.get('baseColorTexture')),
                          ('Normal', spec.get('normalTexture')),
                          ('ClearcoatNormal', coat.get('clearcoatNormalTexture')),
                          ('MetalRough', pbr.get('metallicRoughnessTexture'))]:
        if texture is None:
            continue
        tex = document['textures'][texture['index']]
        img = document['images'][tex['source']]
        view = document['bufferViews'][img['bufferView']]
        offset = view.get('byteOffset', 0)
        data = source['binary'][offset:offset + view['byteLength']]
        ext = {'image/jpeg': 'jpg', 'image/png': 'png'}[img['mimeType']]
        filename = f'{sha256(data).hexdigest()}.{ext}'
        image_path = directory / 'textures' / filename
        if not image_path.exists():
            image_path.write_bytes(data)
        sampler = document.get('samplers', [])[tex['sampler']] if 'sampler' in tex else {}
        network = UsdShade.Shader.Define(stage, path + '/' + name)
        network.CreateIdAttr('UsdUVTexture')
        network.CreateInput('file', types.Asset).Set('./textures/' + filename)
        network.CreateInput('sourceColorSpace', types.Token).Set('sRGB' if name == 'BaseColor' else 'raw')
        for axis in ('S', 'T'):
            network.CreateInput('wrap' + axis, types.Token).Set(
                {10497: 'repeat', 33071: 'clamp', 33648: 'mirror'}[sampler.get('wrap' + axis, 10497)])
        channel = texture.get('texCoord', 0)
        uv = UsdShade.Shader.Define(stage, f'{path}/UV{channel}')
        uv.CreateIdAttr('UsdPrimvarReader_float2')
        uv.CreateInput('varname', types.Token).Set('st' if channel == 0 else f'st{channel}')
        network.CreateInput('st', types.Float2).ConnectToSource(uv.ConnectableAPI(), 'result')
        port = network.ConnectableAPI()
        if name == 'BaseColor':
            network.CreateInput('scale', types.Float4).Set(tuple(color))
            diffuse.ConnectToSource(port, 'rgb')
            if spec.get('alphaMode', 'OPAQUE') != 'OPAQUE':
                opacity.ConnectToSource(port, 'a')
        elif name in ('Normal', 'ClearcoatNormal'):
            strength = texture.get('scale', 1.)
            network.CreateInput('scale', types.Float4).Set((2*strength, 2*strength, 2., 1.))
            network.CreateInput('bias', types.Float4).Set((-strength, -strength, -1., 0.))
            target = shader if name == 'Normal' else mat
            target.CreateInput('normal' if name == 'Normal' else 'clearcoatNormal',
                               types.Normal3f).ConnectToSource(port, 'rgb')
        else:
            network.CreateInput('scale', types.Float4).Set((1., rough, metal, 1.))
            shader.GetInput('roughness').ConnectToSource(port, 'g')
            shader.GetInput('metallic').ConnectToSource(port, 'b')
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return mat


def surface_appearance(stage, visual, sim_points, sim_faces, source_points, source_faces):
    """Build a renderable midsurface with per-corner UVs for Newton's node-aligned renderer."""
    from scipy.spatial import cKDTree
    rendered = mesh(stage, '/Asset/SurfaceAppearance', sim_points, sim_faces)
    rendered.CreateDoubleSidedAttr(True)
    source_tri = source_points[source_faces]
    target = sim_points[sim_faces]
    face_ids = cKDTree(source_tri.mean(1)).query(target.mean(1))[1]
    original = source_tri[face_ids]
    basis = original[:, 1:] - original[:, :1]
    delta = target - original[:, :1]
    bary = np.matmul(delta, np.linalg.pinv(basis))
    weights = np.concatenate([1 - bary.sum(axis=2, keepdims=True), bary], axis=2)
    for source in UsdGeom.PrimvarsAPI(visual).GetPrimvars():
        if source.GetInterpolation() != 'vertex' or not source.HasValue():
            continue
        values = np.asarray(source.Get())[source_faces[face_ids]]
        values = (weights @ values).reshape(-1, values.shape[-1]).astype('f')
        var = UsdGeom.PrimvarsAPI(rendered).CreatePrimvar(source.GetPrimvarName(), source.GetTypeName(), 'faceVarying')
        array_type = {2: Vt.Vec2fArray, 3: Vt.Vec3fArray, 4: Vt.Vec4fArray}[values.shape[-1]]
        var.Set(array_type.FromNumpy(values))
    binding = UsdShade.MaterialBindingAPI.Apply(rendered.GetPrim())
    original_binding = UsdShade.MaterialBindingAPI(visual)
    mat, _ = original_binding.ComputeBoundMaterial()
    if mat:
        binding.Bind(mat)
    for subset in original_binding.GetMaterialBindSubsets():
        keep = np.flatnonzero(np.isin(face_ids, np.asarray(subset.GetIndicesAttr().Get())))
        if len(keep):
            dst = binding.CreateMaterialBindSubset(subset.GetPrim().GetName(), Vt.IntArray.FromNumpy(keep.astype('i')))
            mat, _ = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()
            UsdShade.MaterialBindingAPI.Apply(dst.GetPrim()).Bind(mat)
    rendered.GetPrim().SetActive(False)


def write_geometry(path, asset, kind):
    src = baked_geometry(asset)
    marker = asset.get('geometry', {}).get('cable', {}).get('centerline_node')
    if any(line['node'] != marker for line in src.get('polylines', [])):
        raise ValueError('identify the auxiliary GLB line geometry with geometry.cable.centerline_node')
    parts = transformed_primitives(asset)
    p, f = combined(parts)
    stage = stage_at(path)
    root = stage.GetDefaultPrim()
    root.SetCustomDataByKey('asset_id', asset['name'])
    root.SetCustomDataByKey('source_sha256', src['sha256'])
    root.SetCustomDataByKey('topology', kind)
    visual = mesh(stage, '/Asset/Visual', p, f)
    binding = UsdShade.MaterialBindingAPI.Apply(visual.GetPrim())
    colors, normals, first = [], [], 0
    channels = sorted({k for part in parts for k in part['attributes'] if k.startswith('TEXCOORD_')})
    coords = {k: [] for k in channels}
    double_sided = False
    for i, part in enumerate(parts):
        a, v, faces = part['attributes'], part['vertices'], part['faces']
        mid = part['material']
        spec = src['document']['materials'][mid] if mid is not None else {}
        double_sided |= spec.get('doubleSided', False)
        base = spec.get('pbrMetallicRoughness', {}).get('baseColorFactor', [1]*4)
        colors.append(a.get('COLOR_0', np.ones_like(v))[:, :3] * base[:3])
        n = a.get('NORMAL')
        if n is None:
            tri = v[faces]
            fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            n = np.zeros_like(v)
            for col in faces.T:
                np.add.at(n, col, fn)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-16)
        normals.append(n)
        for key in channels:
            uv = a.get(key, np.zeros((len(v), 2))).copy()
            uv[:, 1] = 1 - uv[:, 1]
            coords[key].append(uv)
        mat = material(stage, mid, 'COLOR_0' in a, src, asset.get('material', {}), path.parent)
        if len(parts) == 1:
            binding.Bind(mat)
        else:
            subset = binding.CreateMaterialBindSubset(f'part_{i}', Vt.IntArray.FromNumpy(
                np.arange(first, first + len(faces), dtype='i')))
            subset.GetPrim().SetCustomDataByKey('source_node', part['node'])
            UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(mat)
        first += len(faces)
    visual.CreateDoubleSidedAttr(double_sided)
    visual.CreateNormalsAttr(points(np.concatenate(normals)))
    visual.SetNormalsInterpolation('vertex')
    visual.CreateDisplayColorPrimvar('vertex').Set(points(np.concatenate(colors)))
    for key, values in coords.items():
        number = int(key.split('_')[-1])
        UsdGeom.PrimvarsAPI(visual).CreatePrimvar('st' if not number else f'st{number}',
            Sdf.ValueTypeNames.TexCoord2fArray, 'vertex').Set(Vt.Vec2fArray.FromNumpy(np.concatenate(values).astype('f')))
    geo = asset.get('geometry', {})
    options = geo.get(kind, {})
    scale = np.asarray(geo.get('baked_scale', [1, 1, 1]))
    def scaled_panel(panel):
        result = dict(panel)
        if 'points_m' in panel:
            result['points_m'] = np.asarray(panel['points_m']) * scale
            if np.prod(scale) < 0:
                result['triangles'] = np.asarray(panel['triangles'])[:, ::-1]
        if 'walls' in panel:
            result['walls'] = [scaled_panel(w) for w in panel['walls']]
        return result
    if kind == 'surface':
        sp, sf = surface(parts, scaled_panel(options))
        sim = mesh(stage, '/Asset/Simulation', sp, sf)
        if not np.array_equal(p, sp) or not np.array_equal(f, sf):
            surface_appearance(stage, visual, sp, sf, p, f)
    elif kind == 'volume':
        sp, cells = volume(parts, options)
        sim = UsdGeom.TetMesh.Define(stage, '/Asset/Simulation')
        sim.CreatePointsAttr(points(sp))
        sim.CreateTetVertexIndicesAttr(Vt.Vec4iArray.FromNumpy(cells.astype('i')))
        sim.CreateSurfaceFaceVertexIndicesAttr(UsdGeom.TetMesh.ComputeSurfaceFaces(sim, Usd.TimeCode.Default()))
        # Embed each render vertex in a nearby cell. Exterior decoration retains its rest offset.
        from scipy.spatial import cKDTree
        cell = cKDTree(sp[cells].mean(1)).query(p)[1]
        tet = sp[cells[cell]]
        bary = np.linalg.solve((tet[:,1:] - tet[:,:1]).transpose(0,2,1), (p - tet[:,0])[:,:,None])[:,:,0]
        weights = np.column_stack((1-bary.sum(1), bary))
        if not np.allclose((weights[:,:,None] * tet).sum(1), p, atol=1e-7):
            raise ValueError('invalid visual to tetrahedral mapping')
        visual.GetPrim().CreateAttribute('astribot:cell', Sdf.ValueTypeNames.IntArray).Set(Vt.IntArray.FromNumpy(cell.astype('i')))
        visual.GetPrim().CreateAttribute('astribot:weights', Sdf.ValueTypeNames.Float4Array).Set(Vt.Vec4fArray.FromNumpy(weights.astype('f')))
    elif kind == 'cable':
        if not np.allclose(abs(scale), abs(scale[0])):
            raise ValueError('a circular cable size requires uniform scaling or a separate centerline profile')
        if marker:
            lines = [v['segments'] for v in src['polylines'] if v['node'] == marker]
            if not lines or 'centerline_m' in options:
                raise ValueError('select one marked centerline or provide explicit points')
            coords_m = ordered_line(np.concatenate(lines))
        else:
            coords_m = np.asarray(options['centerline_m']) * scale
        line, width = centerline(parts, {**options, 'centerline_m': coords_m,
                                        'diameter_m': options['diameter_m'] * abs(scale[0])})
        sim = UsdGeom.BasisCurves.Define(stage, '/Asset/Simulation')
        sim.CreatePointsAttr(points(line))
        sim.CreateTypeAttr('linear')
        sim.CreateWrapAttr('nonperiodic')
        sim.CreateCurveVertexCountsAttr([len(line)])
        sim.CreateWidthsAttr([width])
        sim.SetWidthsInterpolation('constant')
    else:
        support_nodes = {s['geometry_node'] for s in asset.get('surfaces', {}).values()}
        if support_nodes:
            # PhysX surface bodies require a convex support for broad planar panels.
            # Keep legs and trim on the ordinary static triangle collider.
            shell = [part for part in parts if part['node'] not in support_nodes]
            for i, node in enumerate(sorted(support_nodes)):
                v, faces = combined([part for part in parts if part['node'] == node])
                panel = mesh(stage, f'/Asset/Supports/panel_{i}', v, faces)
                panel.CreatePurposeAttr('guide')
            if shell:
                p, f = combined(shell)
        sim = mesh(stage, '/Asset/Collision', p, f)
    sim.CreatePurposeAttr('guide')
    stage.GetRootLayer().Save()
    # Check the persisted visual orientation, dimensions, origin and winding against
    # the transformed input. Bounds alone cannot detect reflections or a shifted origin.
    del stage
    reopened = Usd.Stage.Open(str(path))
    rendered = UsdGeom.Mesh.Get(reopened, '/Asset/Visual')
    pv, fv = combined(parts)
    if (not np.array_equal(rendered.GetPointsAttr().Get(), pv.astype('f'))
            or not np.array_equal(rendered.GetFaceVertexIndicesAttr().Get(), fv.ravel())
            or not np.array_equal(rendered.GetNormalsAttr().Get(), np.concatenate(normals).astype('f'))):
        raise ValueError(f'{path.name}: baked vertices, normals or winding changed during export')
    for key, values in coords.items():
        i = int(key.split('_')[-1])
        uv = UsdGeom.PrimvarsAPI(rendered).GetPrimvar('st' if i == 0 else f'st{i}')
        if not np.array_equal(uv.Get(), np.concatenate(values).astype('f')):
            raise ValueError(f'{path.name}: UV set {i} changed during export')


def inspect_geometry(path):
    from scipy.spatial import ConvexHull
    stage = Usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    if str(root.GetPath()) != '/Asset' or UsdGeom.GetStageUpAxis(stage) != 'Z' or UsdGeom.GetStageMetersPerUnit(stage) != 1:
        raise ValueError('invalid asset root or coordinate system')
    textures = {}
    for prim in stage.Traverse():
        if UsdGeom.Xformable(prim) and UsdGeom.Xformable(prim).GetOrderedXformOps():
            raise ValueError(f'non-identity asset transform at {prim.GetPath()}')
        if any('Physics' in s or 'Physx' in s for s in prim.GetAppliedSchemas()):
            raise ValueError('physics schema in geometry layer')
        texture = prim.GetAttribute('inputs:file')
        if texture:
            reference = texture.Get()
            name = Path(reference.path)
            if name.parent != Path('textures') or not reference.resolvedPath:
                raise ValueError(f'unresolved texture on {prim.GetPath()}')
            if str(name) not in textures:
                checksum = sha256(Path(reference.resolvedPath).read_bytes()).hexdigest()
                if checksum != name.stem:
                    raise ValueError(f'changed texture on {prim.GetPath()}')
                textures[str(name)] = checksum
    p = np.asarray(stage.GetPrimAtPath('/Asset/Visual').GetAttribute('points').Get(), dtype=float)
    centered = p - p[0]
    _, s, axes = np.linalg.svd(centered, full_matrices=False)
    rank = int(sum(s > max(s) * 1e-10))
    projected = centered @ axes[:rank].T
    if rank >= 2:
        ids = ConvexHull(projected).vertices
    else:
        ids = [projected.argmin(), projected.argmax()] if rank else [0]
    return {'source_sha256': root.GetCustomDataByKey('source_sha256'), 'kind': root.GetCustomDataByKey('topology'),
            'textures': textures, 'bounds_m': [p.min(0).tolist(), p.max(0).tolist()], 'support_vertices_m': p[ids].tolist()}
