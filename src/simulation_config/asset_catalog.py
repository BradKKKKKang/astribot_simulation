"""Resolve a published USD asset generation before starting the physics engine."""
from __future__ import annotations

import json
import hashlib
from functools import lru_cache
import os
from pathlib import Path
import re
from typing import Optional

ASSETS_ROOT = Path(os.environ.get('ASTRIBOT_ASSETS_ROOT', '/home/zihengkang/assets')).expanduser()
USD_ROOT = Path(
    os.environ.get('ASTRIBOT_USD_ROOT') or os.environ.get('USD_ROOT') or (ASSETS_ROOT / 'usd')
).expanduser()
DEFAULT_PHYSICS_PRESET = 'newton'
ASSET_PRESETS = ('newton',)
IPC_PRESETS = ('newton_agipc', 'newton_stiffgipc')
PRESETS = (*ASSET_PRESETS, 'newton_vbd', *IPC_PRESETS)


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_-]*', value):
        raise ValueError(f'invalid asset or variant identifier: {value!r}')
    return value


@lru_cache(maxsize=8)
def _manifest(path, modified):
    value = json.loads(path.read_text())
    if value['schema_version'] != 1:
        raise ValueError('unsupported USD asset manifest')
    return value


def manifest_document(root=None) -> tuple[Path, dict]:
    """Pin all artifact lookups to the generation containing the opened manifest."""
    path = (Path(root or USD_ROOT) / 'manifest.json').resolve(strict=True)
    return path.parent, _manifest(path, path.stat().st_mtime_ns)


def catalog(root=None):
    directory, document = manifest_document(root)
    return directory, document['assets']


def web_glb_path(asset_id, root=None) -> Optional[Path]:
    directory, assets = catalog(root)
    entry = assets.get(identifier(asset_id), {}).get('web_glb')
    return checked_path(directory, entry) if entry else None


def robot_web_glb_path(root=None) -> Optional[Path]:
    directory, document = manifest_document(root)
    entry = document.get('robot_layers', {}).get('astribot_s1_web')
    return checked_path(directory, entry) if entry else None


def catalog_summary(root=None, *, config_assets_dir=None) -> dict:
    """Describe the published visuals and the default variant's VBD settings."""
    directory, document = manifest_document(root)
    profiles = Path(config_assets_dir or Path(__file__).resolve().parents[2] / 'config/assets')

    def artifact(entry):
        return {key: entry[key] for key in ('path', 'sha256')} if entry else None

    assets = {}
    for name, asset in document['assets'].items():
        profile = profiles / (identifier(asset.get('base_asset', name)) + '.json')
        config = json.loads(profile.read_text()) if profile.is_file() else {}
        variant = asset['default_variant']
        presets = asset['physics'].get(variant, {})
        material = presets.get('newton', presets.get('newton_vbd', {})).get('material', {})
        vbd_params = {k: v for k, v in material.items() if k.startswith('vbd_')} if asset['kind'] != 'none' else {}
        assets[name] = {
            'id': name, 'label': config.get('label') or config.get('name') or name,
            'body_type': asset['body_type'], 'kind': asset['kind'], 'default_variant': variant,
            'bounds_m': asset.get('bounds_m'), 'support_vertices_m': asset.get('support_vertices_m', []),
            'surfaces': asset.get('surfaces', {}), 'web_glb': artifact(asset.get('web_glb')),
            'vbd_params': vbd_params,
        }
    return {'usd_root': str(directory), 'assets': assets,
            'robot_web_glb': artifact(document.get('robot_layers', {}).get('astribot_s1_web'))}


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
    if preset not in PRESETS:
        raise ValueError(f'unknown physics preset {preset}')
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
    if preset in IPC_PRESETS and a['kind'] not in ('none', 'surface'):
        raise ValueError(f'{name}: {preset} requires triangular cloth surfaces')
    profile = a.get('stiffgipc', {}).get(variant)
    if preset == 'newton_stiffgipc' and a['kind'] == 'surface':
        from .deformable_geometry import validate_stiffgipc_profile
        if profile is None:
            raise ValueError(f'{name}: missing StiffGIPC profile for {variant}')
        validate_stiffgipc_profile(profile)
    try:
        phys = a['physics'][variant]['newton']
    except KeyError:
        raise ValueError(f'{name}: missing built newton physics layer for variant {variant}') from None
    path = checked_path(directory, phys)
    geom = checked_path(directory, a['geometry'])
    return {'name': a['id'], 'variant': variant, 'preset': preset, 'usd_path': str(path),
            'sha256': phys['sha256'], 'geometry_sha256': a['geometry']['sha256'],
            'source': a['source'], 'physics': {**(phys['material'] if a['kind'] == 'none' else {}), 'body_type': a['body_type']},
            'surfaces': a.get('surfaces', {}), 'kind': a['kind'],
            'geometry_path': str(geom), 'material_config': phys.get('material', {}),
            **({'stiffgipc': profile} if preset == 'newton_stiffgipc' and profile is not None else {})}

def support_vertices(asset):
    import numpy as np
    geom = Path(asset['geometry_path'])
    return np.asarray(catalog(geom.parent)[1][asset['name']]['support_vertices_m'])
