"""Canonical Z-up, meter GLBs for the web scene and independent robot body poses."""
import copy
from hashlib import sha256
import json
from pathlib import Path
import struct
import tempfile

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from src.placement_analysis.robot_export import DEFAULT_USD, validate_usd_composition
from src.simulation_config.experiment_config import fingerprint
from src.simulation_config.glb_geometry import read_glb
from src.simulation_config.scene_assets import baked_geometry, transformed_primitives
from .usd_geometry import _adjust_base_color, _source_transform_matrix


def _digest(path):
    checksum = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            checksum.update(block)
    return checksum.hexdigest()


class _Glb:
    def __init__(self):
        self.doc = {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': []}]}
        self.binary = bytearray()
        self.images = {}
        self.textures = {}
        self.extensions = set()

    def append(self, table, item):
        entries = self.doc.setdefault(table, [])
        entries.append(item)
        return len(entries) - 1

    def view(self, data, target=None):
        self.binary.extend(b'\0' * (-len(self.binary) % 4))
        view = {'buffer': 0, 'byteOffset': len(self.binary), 'byteLength': len(data)}
        if target:
            view['target'] = target
        self.binary.extend(data)
        return self.append('bufferViews', view)

    def accessor(self, values, *, indices=False, bounds=False):
        values = np.asarray(values, dtype='<u4' if indices else '<f4')
        if not len(values) or not np.isfinite(values).all():
            raise ValueError('GLB attributes must contain finite values')
        item = {'bufferView': self.view(values.tobytes(), 34963 if indices else 34962),
                'componentType': 5125 if indices else 5126, 'count': len(values),
                'type': 'SCALAR' if indices else f'VEC{values.shape[1]}'}
        if bounds:
            item.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
        return self.append('accessors', item)

    def primitive(self, vertices, faces, attributes, material):
        attrs = {'POSITION': self.accessor(vertices, bounds=True)}
        attrs.update((key, self.accessor(value)) for key, value in attributes.items())
        primitive = {'attributes': attrs, 'indices': self.accessor(faces.ravel(), indices=True)}
        if material is not None:
            primitive['material'] = material
        return primitive

    def texture(self, data, mime, sampler=None):
        checksum = sha256(data).digest()
        if checksum not in self.images:
            if mime not in ('image/jpeg', 'image/png'):
                raise ValueError(f'unsupported embedded texture: {mime}')
            self.images[checksum] = self.append('images', {'bufferView': self.view(data), 'mimeType': mime})
        key = (self.images[checksum], sampler)
        if key not in self.textures:
            item = {'source': self.images[checksum]}
            if sampler is not None:
                item['sampler'] = sampler
            self.textures[key] = self.append('textures', item)
        return self.textures[key]

    def node(self, name, mesh=None, **transform):
        node = {'name': name, **transform}
        if mesh is not None:
            node['mesh'] = mesh
        self.doc['scenes'][0]['nodes'].append(self.append('nodes', node))

    def write(self, path):
        if not self.doc.get('meshes'):
            raise ValueError('no visual mesh geometry to export')
        path = Path(path)
        self.doc['buffers'] = [{'byteLength': len(self.binary)}]
        self.binary.extend(b'\0' * (-len(self.binary) % 4))
        if self.extensions:
            self.doc['extensionsUsed'] = sorted(self.extensions)
        encoded = json.dumps(self.doc, separators=(',', ':'), allow_nan=False).encode()
        encoded += b' ' * (-len(encoded) % 4)
        header = struct.pack('<4sIIII', b'glTF', 2, 28 + len(encoded) + len(self.binary),
                             len(encoded), 0x4e4f534a)
        checksum = sha256()
        stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        tmp = Path(stream.name)
        try:
            with stream:
                for block in (header, encoded, struct.pack('<II', len(self.binary), 0x004e4942), self.binary):
                    stream.write(block)
                    checksum.update(block)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        return {'path': path.name, 'sha256': checksum.hexdigest()}


def _asset_normals(vertices, faces, authored):
    # Match _write_visual_mesh, including isolated vertices and tiny or degenerate faces.
    normals = np.zeros_like(vertices) if authored is None else np.array(authored, dtype=float, copy=True)
    lengths = np.linalg.norm(normals, axis=1)
    bad = ~np.isfinite(lengths) | (lengths < 1e-6)
    if bad.any():
        tri = vertices[faces]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        fallback = np.zeros_like(vertices)
        for column in faces.T:
            np.add.at(fallback, column, cross)
        normals[bad] = fallback[bad]
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.where(np.isfinite(lengths) & (lengths > 1e-6),
                    normals / np.maximum(lengths, 1e-16), [0., 0., 1.])


class _AssetMaterials:
    """Import material-local texture indices from a single source GLB on demand."""

    def __init__(self, glb, source, overrides):
        self.glb = glb
        self.doc = source['document']
        self.binary = source['binary']
        self.overrides = overrides
        self.materials = {}
        self.samplers = {}
        self.textures = {}

    def texture(self, index):
        if index not in self.textures:
            texture = self.doc['textures'][index]
            sampler = texture.get('sampler')
            if sampler is not None and sampler not in self.samplers:
                self.samplers[sampler] = self.glb.append('samplers', self.doc['samplers'][sampler])
            image = self.doc['images'][texture['source']]
            view = self.doc['bufferViews'][image['bufferView']]
            start = view.get('byteOffset', 0)
            data = self.binary[start:start + view['byteLength']]
            self.textures[index] = self.glb.texture(data, image['mimeType'], self.samplers.get(sampler))
        return self.textures[index]

    def remap(self, fields):
        for key, item in fields.items():
            if not isinstance(item, dict) or key == 'extras':
                continue
            if key.endswith('Texture') and 'index' in item:
                item['index'] = self.texture(item['index'])
            if key == 'extensions':
                self.glb.extensions.update(item)
            self.remap(item)

    def material(self, index):
        if index is None and not self.overrides:
            return None
        if index not in self.materials:
            mat = copy.deepcopy(self.doc['materials'][index]) if index is not None else {}
            pbr = mat.setdefault('pbrMetallicRoughness', {})
            pbr['baseColorFactor'] = _adjust_base_color(pbr.get('baseColorFactor', [1]*4), self.overrides)
            for key in ('metallic', 'roughness'):
                if key in self.overrides:
                    pbr[key + 'Factor'] = self.overrides[key]
            if {'metallic', 'roughness'} <= self.overrides.keys():
                pbr.pop('metallicRoughnessTexture', None)
            for key, factor in [('clearcoat', 'clearcoatFactor'), ('clearcoat_roughness', 'clearcoatRoughnessFactor')]:
                if key in self.overrides:
                    coat = mat.setdefault('extensions', {}).setdefault('KHR_materials_clearcoat', {})
                    coat[factor] = self.overrides[key]
            self.remap(mat)
            self.materials[index] = self.glb.append('materials', mat)
        return self.materials[index]


def _asset_mesh(glb, name, parts, materials, offset=None, color_matrix=None):
    primitives = []
    for part in parts:
        points, faces, attrs = part['vertices'], part['faces'], part['attributes']
        attributes = {k: v for k, v in attrs.items() if k.startswith('TEXCOORD_') or k == 'COLOR_0'}
        if color_matrix is not None and 'COLOR_0' in attributes:
            colors = attributes['COLOR_0'].copy()
            colors[:, :3] = np.clip(colors[:, :3] @ np.asarray(color_matrix).T, 0., 1.)
            attributes['COLOR_0'] = colors
        attributes['NORMAL'] = _asset_normals(points, faces, attrs.get('NORMAL'))
        primitives.append(glb.primitive(points if offset is None else points + offset, faces, attributes,
                                        materials.material(part['material'])))
    return glb.append('meshes', {'name': name, 'primitives': primitives})


def write_asset_web_glb(path, asset, scale=(1., 1., 1.)) -> dict:
    """Bake the asset's visual geometry in the same local meter frame as its USD."""
    glb = _Glb()
    overrides = asset.get('material', {})
    if asset.get('physics', {}).get('body_type') == 'articulation':
        correction = _source_transform_matrix(asset, scale)
        sources, meshes = {}, {}
        for link in asset['physics']['articulation']['links']:
            source_path = link['visual_path']
            if source_path not in sources:
                source = read_glb(source_path, root_transform=correction)
                sources[source_path] = source, _AssetMaterials(glb, source, overrides)
            source, materials = sources[source_path]
            if source['sha256'] != link['visual_sha256']:
                raise ValueError(f"{link['name']}: link visual digest changed")
            key = (source_path, tuple(link.get('visual_offset', [0., 0., 0.])))
            if key not in meshes:
                meshes[key] = _asset_mesh(glb, link['name'], source['primitives'], materials,
                                          key[1], overrides.get('vertex_color_matrix'))
            glb.node(link['name'], meshes[key], translation=link.get('position', [0., 0., 0.]))
    else:
        source = baked_geometry(asset, scale)
        mesh = _asset_mesh(glb, asset['name'], transformed_primitives(asset, scale),
                           _AssetMaterials(glb, source, overrides))
        glb.node(asset['name'], mesh)
    return glb.write(path)


def web_glb_input_key(asset, scale=(1., 1., 1.)):
    """Hash the consumed visual inputs, including actual bytes before allowing a cache hit."""
    source = asset['source']
    source_sha = _digest(source['path'])
    if source_sha != source['sha256']:
        raise ValueError(f"{asset['name']}: source digest changed: {source['path']}")
    links = []
    if asset.get('physics', {}).get('body_type') == 'articulation':
        visuals = {}
        for link in asset['physics']['articulation']['links']:
            path = link['visual_path']
            if path not in visuals:
                visuals[path] = _digest(path)
            if visuals[path] != link['visual_sha256']:
                raise ValueError(f"{link['name']}: link visual digest changed")
            links.append([link['name'], visuals[path], link.get('position'), link.get('visual_offset')])
    geom = asset.get('geometry', {})
    config = Path(__file__).parents[1] / 'simulation_config'
    return fingerprint([asset['name'], source_sha, links,
                        asset['source_transform'], geom.get('baked_scale'), geom.get('meters_per_unit'),
                        np.asarray(scale, dtype=float).tolist(), asset.get('material'), _digest(__file__),
                        _digest(Path(__file__).with_name('usd_geometry.py')), _digest(config / 'glb_geometry.py'),
                        _digest(config / 'scene_assets.py'), _digest(config / 'poses.py')])


def _robot_scene(stage_path):
    stage = Usd.Stage.Open(str(Path(stage_path or DEFAULT_USD).expanduser().resolve(strict=True)))
    validate_usd_composition(stage)
    if UsdGeom.GetStageUpAxis(stage) != 'Z' or not np.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1):
        raise ValueError('robot web GLB requires a Z-up, meter stage')
    root = stage.GetPrimAtPath('/World/astribot_whole_body')
    if not root:
        raise ValueError('missing /World/astribot_whole_body')
    prims = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
    bodies = {p.GetPath(): p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    names = {p.GetName() for p in bodies.values()}
    if not bodies or len(names) != len(bodies):
        raise ValueError('robot must have uniquely named rigid bodies')
    visuals = []
    for prim in prims:
        if not prim.IsA(UsdGeom.Mesh):
            continue
        components = str(prim.GetPath()).split('/')
        if 'collisions' in components or not ('visuals' in components or 'appearance_wheels' in components):
            continue
        if UsdGeom.Imageable(prim).ComputeVisibility() == 'invisible':
            continue
        parent = prim.GetParent()
        while parent and parent.GetPath() not in bodies:
            parent = parent.GetParent()
        if not parent:
            raise ValueError(f'robot visual mesh has no rigid body: {prim.GetPath()}')
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        shader = mat.ComputeSurfaceSource()[0] if mat else None
        if shader and shader.GetIdAttr().Get() != 'UsdPreviewSurface':
            shader = None
        visuals.append((parent, UsdGeom.Mesh(prim), shader))
    return stage, bodies, visuals


def _texture_input(shader, port):
    attr = shader.GetInput(port)
    connection = attr.GetConnectedSource() if attr else None
    if connection:
        texture = UsdShade.Shader(connection[0].GetPrim())
        if texture and texture.GetIdAttr().Get() == 'UsdUVTexture':
            asset = texture.GetInput('file').Get()
            if not asset or not asset.resolvedPath:
                raise ValueError(f'unresolved USD texture on {texture.GetPath()}')
            return Path(asset.resolvedPath), connection[1]
    return None


def _robot_material(shader, double_sided, texture_index):
    def value(name, default):
        attr = shader.GetInput(name) if shader else None
        result = attr.Get() if attr else None
        return default if result is None else result

    opacity = value('opacity', 1.)
    pbr = {'baseColorFactor': [*value('diffuseColor', (.8, .8, .8)), opacity],
           'metallicFactor': value('metallic', 0.), 'roughnessFactor': value('roughness', .5)}
    mat = {'pbrMetallicRoughness': pbr, 'doubleSided': double_sided}
    if shader:
        diffuse = _texture_input(shader, 'diffuseColor')
        alpha = _texture_input(shader, 'opacity')
        if diffuse:
            pbr['baseColorTexture'] = {'index': texture_index(diffuse[0])}
        if alpha and (not diffuse or alpha != (diffuse[0], 'a')):
            raise ValueError(f'opacity must use the base-color texture alpha: {shader.GetPath()}')
        if alpha or opacity < 1.:
            mat['alphaMode'] = 'BLEND'
        rough = _texture_input(shader, 'roughness')
        metal = _texture_input(shader, 'metallic')
        if rough or metal:
            path = (rough or metal)[0]
            if (rough and rough != (path, 'g')) or (metal and metal != (path, 'b')):
                raise ValueError(f'expected packed metallic-roughness texture: {shader.GetPath()}')
            pbr['metallicRoughnessTexture'] = {'index': texture_index(path)}
    return mat


def _triangle_corners(mesh, counts):
    """Return original USD corner and face indices for each triangle in a polygon fan."""
    if (counts < 3).any():
        raise ValueError(f'invalid polygon on {mesh.GetPath()}')
    sizes = counts - 2
    holes = mesh.GetHoleIndicesAttr().Get()
    if holes:
        sizes[np.asarray(holes)] = 0
    face = np.repeat(np.arange(len(counts)), sizes)
    start = (counts.cumsum() - counts)[face]
    fan = np.arange(len(face)) - (sizes.cumsum() - sizes)[face]
    return np.column_stack((start, start + fan + 1, start + fan + 2)), face


def _corner_attribute(values, interpolation, corners, vertex, face):
    values = np.asarray(values)
    if interpolation == 'faceVarying':
        return values[corners]
    if interpolation in ('vertex', 'varying'):
        return values[vertex]
    if interpolation == 'uniform':
        return np.repeat(values[face], 3, axis=0)
    if interpolation == 'constant':
        return np.broadcast_to(values[0], (len(vertex), values.shape[1]))
    raise ValueError(f'unsupported USD mesh interpolation: {interpolation}')


def _robot_primitive(glb, mesh, transform, material):
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    if not len(points) or not len(counts):
        return None
    if counts.sum() != len(indices) or indices.min() < 0 or indices.max() >= len(points):
        raise ValueError(f'invalid USD topology: {mesh.GetPath()}')
    triangles, face = _triangle_corners(mesh, counts)
    if not len(triangles):
        return None
    linear = transform[:3, :3]
    if (mesh.GetOrientationAttr().Get() == 'leftHanded') != (np.linalg.det(linear) < 0):
        triangles = triangles[:, [0, 2, 1]]
    corners = triangles.ravel()
    vertex = indices[corners]
    positions = (points @ linear + transform[3, :3])[vertex]
    primvars = UsdGeom.PrimvarsAPI(mesh)
    normal_var = primvars.GetPrimvar('normals')
    if normal_var and normal_var.HasValue():
        authored, interp = normal_var.ComputeFlattened(), normal_var.GetInterpolation()
    else:
        authored, interp = mesh.GetNormalsAttr().Get(), mesh.GetNormalsInterpolation()
    normals = np.zeros_like(positions)
    if authored:
        values = np.asarray(authored) @ np.linalg.inv(linear).T
        normals = _corner_attribute(values, interp, corners, vertex, face).copy()
    lengths = np.linalg.norm(normals, axis=1)
    bad = ~np.isfinite(lengths) | (lengths < 1e-12)
    if bad.any():
        tri = positions.reshape(-1, 3, 3)
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normals[bad] = cross[np.flatnonzero(bad) // 3]
        lengths = np.linalg.norm(normals, axis=1)
        normals[lengths < 1e-20] = [0, 0, 1]
        lengths[lengths < 1e-20] = 1
    columns = [positions, normals / lengths[:, None]]
    st = primvars.FindPrimvarWithInheritance('st')
    if st and st.HasValue():
        uv = _corner_attribute(st.ComputeFlattened(), st.GetInterpolation(), corners, vertex, face).copy()
        uv[:, 1] = 1. - uv[:, 1]
        columns.append(uv)
    # Weld only identical complete corners, retaining hard edges and UV seams.
    rows = np.ascontiguousarray(np.column_stack(columns), dtype='<f4')
    packed = rows.view(np.dtype((np.void, rows.strides[0]))).ravel()
    _, first, inverse = np.unique(packed, return_index=True, return_inverse=True)
    rows = rows[first]
    attrs = {'NORMAL': rows[:, 3:6]}
    if len(columns) == 3:
        attrs['TEXCOORD_0'] = rows[:, 6:8]
    return glb.primitive(rows[:, :3], inverse, attrs, material)


def write_robot_web_glb(output, *, stage_path=None) -> dict:
    """Export visible S1 meshes relative to each independently poseable rigid body."""
    stage, bodies, visuals = _robot_scene(stage_path)
    glb = _Glb()
    textures, materials = {}, {}

    def texture_index(path):
        if path not in textures:
            data = path.read_bytes()
            if data.startswith(b'\x89PNG\r\n\x1a\n'):
                mime = 'image/png'
            elif data.startswith(b'\xff\xd8\xff'):
                mime = 'image/jpeg'
            else:
                raise ValueError(f'expected a PNG or JPEG texture: {path}')
            textures[path] = glb.texture(data, mime)
        return textures[path]

    cache = UsdGeom.XformCache()
    body_meshes = {path: [] for path in bodies}
    for body, mesh, shader in visuals:
        sided = bool(mesh.GetDoubleSidedAttr().Get())
        key = (shader.GetPath() if shader else None, sided)
        if key not in materials:
            materials[key] = glb.append('materials', _robot_material(shader, sided, texture_index))
        transform = cache.GetLocalToWorldTransform(mesh.GetPrim()) * cache.GetLocalToWorldTransform(body).GetInverse()
        primitive = _robot_primitive(glb, mesh, np.asarray(transform), materials[key])
        if primitive:
            body_meshes[body.GetPath()].append(primitive)
    for path, body in bodies.items():
        primitives = body_meshes[path]
        name = body.GetName()
        mesh = glb.append('meshes', {'name': name, 'primitives': primitives}) if primitives else None
        # Row-vector USD matrices flatten in glTF's column-major order.
        glb.node(name, mesh, matrix=np.asarray(cache.GetLocalToWorldTransform(body)).ravel().tolist())
    return glb.write(output)


def robot_web_glb_input_key(stage_path=None):
    stage, _, visuals = _robot_scene(stage_path)
    paths = {Path(layer.realPath) for layer in stage.GetUsedLayers() if not layer.anonymous}
    shaders = {shader.GetPath(): shader for _, _, shader in visuals if shader}
    for shader in shaders.values():
        for port in ('diffuseColor', 'roughness', 'metallic', 'opacity'):
            texture = _texture_input(shader, port)
            if texture:
                paths.add(texture[0])
    return fingerprint([_digest(__file__), [(str(path), _digest(path)) for path in sorted(paths)]])
