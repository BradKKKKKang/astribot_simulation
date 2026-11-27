"""Resolve a published USD asset generation before starting the physics engine."""
import json
import hashlib
from functools import lru_cache
from pathlib import Path
import re

USD_ROOT = Path('/home/zihengkang/assets/usd')
ASSET_PRESETS = ('newton_vbd', 'physx_xpbd')
PRESETS = (*ASSET_PRESETS, 'newton_agipc')


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_-]*', value):
        raise ValueError(f'invalid asset or variant identifier: {value!r}')
    return value


@lru_cache(maxsize=8)
def _manifest(path, modified):
    value = json.loads(path.read_text())
    if value['schema_version'] != 1:
        raise ValueError('unsupported USD asset manifest')
    return value['assets']


def catalog(root=None):
    path = ((root or USD_ROOT) / 'manifest.json').resolve(strict=True)
    return path.parent, _manifest(path, path.stat().st_mtime_ns)


def newton_s1_layer(specs):
    directory = Path(specs[0]['asset']['geometry_path']).parent if specs else catalog()[0]
    manifest = json.loads((directory/'manifest.json').read_text())
    return str(checked_path(directory, manifest['robot_layers']['astribot_s1_newton']))


@lru_cache(maxsize=256)
def file_sha(path, modified_ns, size):
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def checked_path(directory, artifact):
    path = (directory / artifact['path']).resolve(strict=True)
    stat = path.stat()
    if file_sha(path, stat.st_mtime_ns, stat.st_size) != artifact['sha256']:
        raise ValueError(f'published USD digest changed: {path.name}')
    return path


def select_asset(catalogue, request, preset, scale):
    directory, assets = catalogue
    name = identifier(request['id'])
    if name not in assets:
        raise ValueError(f'{name}: no built USD asset in {directory}')
    a = assets[name]
    if a['kind'] != 'none' and list(scale) != [1, 1, 1]:
        sized = next((x for x in assets.values() if x.get('base_asset') == name and x['size_scale'] == list(scale)), None)
        if sized is None:
            raise ValueError(f'{name}: bake geometry.sizes for scale {scale} before launch')
        a = sized
    variant = identifier(request.get('variant', a['default_variant']))
    if a['kind'] == 'cable' and preset == 'physx_xpbd':
        raise ValueError(f'{name}: Isaac Lab CableObject requires newton_vbd')
    if preset == 'newton_agipc' and a['kind'] not in ('none', 'surface'):
        raise ValueError(f'{name}: AGIPC requires triangular cloth surfaces')
    try:
        phys = a['physics'][variant]['newton_vbd' if preset == 'newton_agipc' else preset]
    except KeyError:
        raise ValueError(f'{name}: missing built physics variant {variant} for {preset}') from None
    path = checked_path(directory, phys)
    geom = checked_path(directory, a['geometry'])
    return {'name': a['id'], 'variant': variant, 'preset': preset, 'usd_path': str(path),
            'sha256': phys['sha256'], 'geometry_sha256': a['geometry']['sha256'],
            'source': a['source'], 'physics': {**(phys['material'] if a['kind'] == 'none' else {}), 'body_type': a['body_type']},
            'surfaces': a.get('surfaces', {}), 'kind': a['kind'],
            'geometry_path': str(geom), 'material_config': phys.get('material', {})}

def support_vertices(asset):
    import numpy as np
    geom = Path(asset['geometry_path'])
    return np.asarray(catalog(geom.parent)[1][asset['name']]['support_vertices_m'])
