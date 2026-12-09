"""Offline USD asset compiler. Run python -m src.sim_assets_tools.build_usd --help."""
import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from uuid import uuid4

from src.simulation_config.asset_catalog import ASSET_PRESETS, ASSETS_ROOT, USD_ROOT, identifier
from src.simulation_config.experiment_config import fingerprint, read_json
from src.simulation_config.robot_profile import ROOT
from src.simulation_config.scene_assets import _asset_profile

CONFIG = ROOT / 'config/assets'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configured_profiles(directory):
    configured, sources = {}, set()
    for path in sorted(directory.glob('*.json')):
        spec = _asset_profile(read_json(path), path.parent)
        name = identifier(spec['name'])
        source = Path(spec['source']['path'])
        if name in configured or source in sources:
            raise ValueError(f'duplicate asset ID or source in {path}')
        sources.add(source)
        configured[name] = spec
    return configured


def _profile_source_paths(spec):
    paths = [Path(spec['source']['path'])]
    phys = spec.get('physics', {})
    if isinstance(phys, dict):
        for part in phys.get('collision_parts', []) or []:
            if isinstance(part, dict) and isinstance(part.get('path'), str):
                paths.append(Path(part['path']))
        art = phys.get('articulation')
        if isinstance(art, dict):
            for link in art.get('links', []) or []:
                if not isinstance(link, dict):
                    continue
                if isinstance(link.get('visual_path'), str):
                    paths.append(Path(link['visual_path']))
                col = link.get('collider')
                if isinstance(col, dict) and isinstance(col.get('path'), str):
                    paths.append(Path(col['path']))
    return paths


def profiles(directory, library):
    configured = configured_profiles(directory)
    sources = {p.resolve() for spec in configured.values() for p in _profile_source_paths(spec)}
    library_resolved = Path(library).resolve()
    for path in sorted(library_resolved.rglob('*.glb')):
        rel_parts = path.relative_to(library_resolved).parts
        # Skip compiled USD catalog trees and web preview GLBs under the library.
        if 'usd' in rel_parts or (path.name.endswith('_web.glb') and ('.versions' in path.parts or (path.parent / 'manifest.json').exists())):
            continue
        if path.resolve() in sources:
            continue
        name = identifier(path.stem)
        if name in configured:
            raise ValueError(f'ambiguous asset ID: {name}')
        configured[name] = {'name': name, 'source': {'path': str(path), 'sha256': digest(path)},
            'source_transform': {'scale': [1,1,1], 'quaternion_wxyz': [math.sqrt(.5), math.sqrt(.5), 0, 0]},
            'geometry': {'meters_per_unit': 1}}
    return configured


def clone_tree(source, target):
    for p in source.iterdir():
        if p.is_dir():
            shutil.copytree(p, target/p.name, copy_function=os.link)
        else:
            os.link(p, target/p.name)


def _cached_web_glb(path, previous, key, writer, *args):
    if (previous and previous.get('path') == path.name and previous.get('input_sha256') == key
            and path.is_file() and digest(path) == previous['sha256']):
        return previous
    return {**writer(path, *args), 'input_sha256': key}


def _asset_web_glb(out, asset, previous):
    from . import web_glb
    path = out / (identifier(asset['name']) + '_web.glb')
    # Like write_geometry, consume baked_scale on sized profiles exactly once.
    return _cached_web_glb(path, previous, web_glb.web_glb_input_key(asset),
                           web_glb.write_asset_web_glb, asset)


def _robot_web_glb(out, robots):
    from . import web_glb
    robots['astribot_s1_web'] = _cached_web_glb(
        out / 'astribot_s1_web.glb', robots.get('astribot_s1_web'),
        web_glb.robot_web_glb_input_key(), web_glb.write_robot_web_glb)


def inspect_physics(path, record, preset, variant=None):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    s = Usd.Stage.Open(str(path))
    root = s.GetDefaultPrim()
    refs = root.GetMetadata('references').GetAppliedItems()
    if len(refs) != 1 or refs[0].assetPath != './' + record['geometry']['path']:
        raise ValueError(f'{path.name}: unexpected reference')
    if root.GetCustomDataByKey('source_sha256') != record['source']['sha256']:
        raise ValueError(f'{path.name}: reference does not compose')
    kind = record['kind']
    if kind == 'none':
        material = record['physics'][variant or record['default_variant']][preset]['material']
        if record['body_type'] == 'articulation':
            if not root.HasAPI(UsdPhysics.ArticulationRootAPI):
                raise ValueError(f'{path.name}: missing ArticulationRootAPI')
            import numpy as np
            from .usd_physics import LIGHT_BODY_MASS_THRESHOLD_KG
            art = material['articulation']
            for link in art['links']:
                lprim = root.GetChild(link['name'])
                if not lprim or not lprim.HasAPI(UsdPhysics.RigidBodyAPI) or not lprim.HasAPI(UsdPhysics.MassAPI):
                    raise ValueError(f'{path.name}: invalid articulation link {link["name"]}')
                col = lprim.GetChild('Collider')
                if (not col or not col.HasAPI(UsdPhysics.CollisionAPI)
                        or not UsdShade.MaterialBindingAPI(col).ComputeBoundMaterial('physics')[0]):
                    raise ValueError(f'{path.name}: missing collider or physics material on {link["name"]}')
                if float(link['mass']) <= LIGHT_BODY_MASS_THRESHOLD_KG:
                    for attr_name in ('mjc:priority', 'mjc:solmix', 'mjc:solref', 'mjc:solimp'):
                        attr = col.GetAttribute(attr_name)
                        if not attr or not attr.HasAuthoredValue():
                            raise ValueError(f'{path.name}: missing {attr_name} on light articulation link {link["name"]}')
                if link['collider']['type'] == 'mesh':
                    mesh = UsdGeom.Mesh(col)
                    points = mesh.GetPointsAttr().Get()
                    indices = mesh.GetFaceVertexIndicesAttr().Get()
                    counts = mesh.GetFaceVertexCountsAttr().Get()
                    if (not points or not np.isfinite(points).all() or not indices or not counts
                            or min(counts) < 3 or not mesh.ValidateTopology(indices, counts, len(points))[0]):
                        raise ValueError(f'{path.name}: invalid collider mesh on {link["name"]}')
                    if link['collider'].get('collision') == 'sdf':
                        schemas = col.GetMetadata('apiSchemas').GetAppliedItems()
                        if 'NewtonSDFCollisionAPI' not in schemas or col.GetAttribute('physics:approximation').Get() != 'none':
                            raise ValueError(f'{path.name}: invalid SDF collider on {link["name"]}')
            joints_root = root.GetChild('Joints')
            for joint in art.get('joints', []):
                if not joints_root or not joints_root.GetChild(joint['name']):
                    raise ValueError(f'{path.name}: missing articulation joint {joint["name"]}')
            return
        body = UsdPhysics.RigidBodyAPI(root)
        if record['body_type'] in ('static', 'kinematic') and (not body or not body.GetKinematicEnabledAttr().Get()):
            raise ValueError(f'{path.name}: missing kinematic rigid body')
        collider = root.GetChild('Collision')
        if material['collision'] in ('convex_decomposition', 'custom_parts'):
            if collider and collider.IsActive():
                raise ValueError(f'{path.name}: expected /Asset/Collision to be deactivated for {material["collision"]}')
            parts_root = root.GetChild('CollisionParts')
            parts = [child for child in parts_root.GetChildren() if child.IsActive()] if parts_root else []
            if not parts:
                raise ValueError(f'{path.name}: missing active CollisionParts for {material["collision"]}')
            import numpy as np
            part_specs = {p['name']: p for p in material.get('collision_parts', [])}
            box_prefixes = {
                p['name'] + '_box_'
                for p in material.get('collision_parts', [])
                if p.get('collision') == 'box_decomposition'
            }
            for part in parts:
                if (not part.HasAPI(UsdPhysics.CollisionAPI)
                        or not UsdShade.MaterialBindingAPI(part).ComputeBoundMaterial('physics')[0]):
                    raise ValueError(f'{path.name}: invalid collision part {part.GetPath()}')
                if material['collision'] == 'convex_decomposition':
                    if not part.IsA(UsdGeom.Mesh) or part.GetAttribute('physics:approximation').Get() != 'convexHull':
                        raise ValueError(f'{path.name}: invalid convex_decomposition part {part.GetPath()}')
                elif part.IsA(UsdGeom.Cube):
                    if not any(part.GetName().startswith(prefix) for prefix in box_prefixes):
                        raise ValueError(f'{path.name}: unexpected Cube collision part {part.GetPath()}')
                    scale_attr = part.GetAttribute('xformOp:scale')
                    scale_val = scale_attr.Get() if scale_attr and scale_attr.HasAuthoredValue() else None
                    if scale_val is None or min(scale_val) <= 0:
                        raise ValueError(f'{path.name}: invalid Cube scale in {part.GetPath()}')
                    if record['body_type'] in ('static', 'kinematic'):
                        for attr_name in ('mjc:priority', 'mjc:solref', 'mjc:solimp'):
                            attr = part.GetAttribute(attr_name)
                            if not attr or not attr.HasAuthoredValue():
                                raise ValueError(f'{path.name}: missing {attr_name} on rigid target box {part.GetPath()}')
                    continue
                else:
                    if not part.IsA(UsdGeom.Mesh):
                        raise ValueError(f'{path.name}: invalid collision part {part.GetPath()}')
                    pspec = part_specs.get(part.GetName())
                    if pspec and pspec['collision'] == 'sdf':
                        schemas = part.GetMetadata('apiSchemas').GetAppliedItems()
                        if 'NewtonSDFCollisionAPI' not in schemas or part.GetAttribute('physics:approximation').Get() != 'none':
                            raise ValueError(f'{path.name}: invalid SDF part {part.GetPath()}')
                    if record['body_type'] in ('static', 'kinematic'):
                        for attr_name in ('mjc:priority', 'mjc:solref', 'mjc:solimp'):
                            attr = part.GetAttribute(attr_name)
                            if not attr or not attr.HasAuthoredValue():
                                raise ValueError(f'{path.name}: missing {attr_name} on rigid target part {part.GetPath()}')
                mesh = UsdGeom.Mesh(part)
                points = mesh.GetPointsAttr().Get()
                indices = mesh.GetFaceVertexIndicesAttr().Get()
                counts = mesh.GetFaceVertexCountsAttr().Get()
                if (not points or not np.isfinite(points).all() or not indices or not counts
                        or min(counts) < 3 or not mesh.ValidateTopology(indices, counts, len(points))[0]):
                    raise ValueError(f'{path.name}: invalid mesh topology in {part.GetPath()}')
        else:
            if (not collider or not collider.HasAPI(UsdPhysics.CollisionAPI)
                    or not UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial('physics')[0]):
                raise ValueError(f'{path.name}: missing collider or physics material')
            schemas = collider.GetMetadata('apiSchemas').GetAppliedItems()
            if material['collision'] in ('sdf', 'triangle_mesh'):
                import numpy as np
                mesh = UsdGeom.Mesh(collider)
                points = mesh.GetPointsAttr().Get()
                indices = mesh.GetFaceVertexIndicesAttr().Get()
                counts = mesh.GetFaceVertexCountsAttr().Get()
                if (not mesh or not points or not np.isfinite(points).all() or not indices or not counts
                        or min(counts) < 3 or not mesh.ValidateTopology(indices, counts, len(points))[0]):
                    raise ValueError(f'{path.name}: invalid collision mesh points or faces')
            if material['collision'] == 'sdf':
                attr = collider.GetAttribute('newton:sdfMaxResolution')
                resolution = attr.Get() if attr and attr.HasAuthoredValue() else None
                if type(resolution) is not int or resolution <= 0 or resolution % 8:
                    raise ValueError(f'{path.name}: invalid newton:sdfMaxResolution {resolution!r}')
                if ('NewtonSDFCollisionAPI' not in schemas
                        or collider.GetAttribute('physics:approximation').Get() != 'none'):
                    raise ValueError(f'{path.name}: expected a Newton SDF collider with approximation none')
            if 'condim' in material:
                cattr = collider.GetAttribute('mjc:condim')
                if not cattr or not cattr.HasAuthoredValue() or int(cattr.Get()) != int(material['condim']):
                    raise ValueError(f'{path.name}: expected mjc:condim={material["condim"]} on {collider.GetPath()}')
        supports = root.GetChild('Supports')
        for panel in supports.GetChildren() if supports else []:
            if (not panel.HasAPI(UsdPhysics.CollisionAPI)
                    or not UsdShade.MaterialBindingAPI(panel).ComputeBoundMaterial('physics')[0]):
                raise ValueError(f'{path.name}: missing collider or physics material on {panel.GetPath()}')
            if panel.IsA(UsdGeom.Cube):
                for attr_name in ('mjc:priority', 'mjc:solref', 'mjc:solimp'):
                    attr = panel.GetAttribute(attr_name)
                    if not attr or not attr.HasAuthoredValue():
                        raise ValueError(f'{path.name}: missing {attr_name} on analytic support box {panel.GetPath()}')
    else:
        collider = root.GetChild('Simulation')
        if (not collider or not collider.HasAPI(UsdPhysics.CollisionAPI)
                or not UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial('physics')[0]):
            raise ValueError(f'{path.name}: missing collider or physics material')
        schemas = collider.GetMetadata('apiSchemas').GetAppliedItems()
        token = 'PhysicsCurvesDeformableSimAPI' if kind == 'cable' else f'Physics{kind.title()}DeformableSimAPI'
        if token not in schemas:
            raise ValueError(f'{path.name}: missing {token}')


def compile_one(out, asset, previous, kind, geometry_input, variant, base=None, scale=(1,1,1)):
    from .usd_geometry import inspect_geometry, write_geometry
    from .usd_physics import write_physics
    from src.simulation_config.deformable_geometry import validate_material, validate_stiffgipc_variants
    from pxr import Usd
    name = identifier(asset['name'])
    physics = asset.get('physics', {})
    geom = out / f'{name}_geom.usd'
    if geometry_input:
        original = geometry_input.resolve(strict=True)
        source_stage = Usd.Stage.Open(str(original))
        for prim in source_stage.Traverse():
            attr = prim.GetAttribute('inputs:file')
            if attr:
                texture = attr.Get()
                relative = Path(texture.path)
                if relative.parent != Path('textures') or not texture.resolvedPath:
                    raise ValueError(f'unresolved or nonportable geometry texture: {relative}')
                if not (out/relative).exists():
                    shutil.copyfile(texture.resolvedPath, out/relative)

        if not geom.exists() or digest(geom) != digest(original):
            geom.unlink(missing_ok=True)
            shutil.copyfile(original, geom)
        info = inspect_geometry(geom)
        stage = Usd.Stage.Open(str(geom))
        if stage.GetDefaultPrim().GetCustomDataByKey('asset_id') != name or info['kind'] != kind:
            raise ValueError('physics-only geometry ID or topology mismatch')
        if asset.get('source', {}).get('sha256', info['source_sha256']) != info['source_sha256']:
            raise ValueError('physics profile and baked geometry have different source digests')
        if previous and previous['geometry']['sha256'] != digest(geom):
            raise ValueError('geometry changed; run a full asset build')
        geometry_key = previous['geometry']['input_sha256'] if previous else digest(geom)
    else:
        from src.simulation_config.scene_assets import validate_asset
        validate_asset(asset)
        source = Path(asset['source']['path'])
        if digest(source) != asset['source']['sha256']:
            raise ValueError(f'{name}: source digest changed')
        art_links_key = (
            [(l['name'], l.get('position'), l['visual_sha256'], l.get('visual_offset'))
             for l in physics.get('articulation', {}).get('links', [])]
            if physics.get('body_type') == 'articulation' else None
        )
        geometry_key = fingerprint([asset['source']['sha256'], asset['source_transform'], asset.get('geometry'),
                                    asset.get('material'), asset.get('surfaces'), kind, scale, art_links_key,
                                    digest(Path(__file__).parents[1]/'simulation_config/glb_geometry.py'),
                                    digest(Path(__file__).parents[1]/'simulation_config/scene_assets.py'), digest(Path(__file__).with_name('usd_geometry.py')),
                                    digest(Path(__file__).with_name('simulation_mesh.py'))])
        if (not previous or previous['geometry']['input_sha256'] != geometry_key
                or not geom.exists() or digest(geom) != previous['geometry']['sha256']):
            geom.unlink(missing_ok=True)
            write_geometry(geom, asset, kind)
        info = inspect_geometry(geom)
    spec = asset.get('deformable', {}) if kind != 'none' else {}
    variants = spec.get('variants', {}) if kind != 'none' else ({'default': physics} if physics else {})
    if 'stiffgipc' in spec:
        validate_stiffgipc_variants(kind, variants, spec['stiffgipc'])
    if kind != 'none' and not variants:
        raise ValueError(f'{name}: {kind} needs material variants')
    body = {'surface':'cloth','volume':'deformable','cable':'cable'}.get(kind, physics.get('body_type'))
    retained = previous['physics'] if previous and geometry_input and variant else {}
    default = spec.get('default_variant', previous['default_variant'] if retained else next(iter(variants), 'default'))
    record = {'id': name, 'source': {**asset.get('source', previous['source'] if previous else {}),
                                    'sha256': info.pop('source_sha256')},
              'geometry': {'path': geom.name, 'sha256': digest(geom), 'input_sha256': geometry_key},
              'body_type': body, 'default_variant': default, 'surfaces': asset.get('surfaces', (previous or {}).get('surfaces', {})),
              'physics': copy.deepcopy(retained),
              'status': 'validated' if variants else 'geometry_only', **info}
    previous_web = (previous or {}).get('web_glb')
    if not geometry_input:
        record['web_glb'] = _asset_web_glb(out, asset, previous_web)
    elif previous_web:
        web_path = out / f'{name}_web.glb'
        sibling = original.with_name(web_path.name)
        if not web_path.exists() and sibling.is_file():
            shutil.copyfile(sibling, web_path)
        if web_path.is_file():
            if previous_web['path'] != web_path.name or digest(web_path) != previous_web['sha256']:
                raise ValueError(f'{name}: published web GLB changed')
            record['web_glb'] = previous_web
    source_path = record['source'].get('path')
    if source_path and Path(source_path).is_relative_to(ROOT):
        record['source']['path'] = str(Path(source_path).relative_to(ROOT))
        record['source']['path_root'] = 'repository'
    if base:
        record.update(base_asset=base, size_scale=list(scale))
    if retained and previous.get('stiffgipc'):
        record['stiffgipc'] = {k: v for k, v in previous['stiffgipc'].items() if k != variant}
    if variants and default not in variants and default not in retained:
        raise ValueError(f'{name}: unknown default material {default}')
    if variant and variant not in variants:
        raise ValueError(f'{name}: unknown variant {variant}')
    for v, material in variants.items():
        identifier(v)
        if variant and v != variant:
            continue
        if kind != 'none':
            validate_material(kind, material)
        if v in spec.get('stiffgipc', {}):
            record.setdefault('stiffgipc', {})[v] = copy.deepcopy(spec['stiffgipc'][v])
        record['physics'][v] = {}
        for preset in ASSET_PRESETS:
            path = out / f'{name}_{v}_{preset}_phys.usd'
            from importlib.metadata import version
            writer_key = fingerprint([record['geometry']['sha256'], material, asset.get('source_transform'),
                                      preset, version('isaaclab'),
                                      digest(Path(__file__).with_name('usd_physics.py'))])
            old = (previous or {}).get('physics', {}).get(v, {}).get(preset, {})
            if geometry_input or writer_key != old.get('input_sha256') or not path.exists() or digest(path) != old['sha256']:
                path.unlink(missing_ok=True)
                write_physics(path, geom, kind, preset, material, source_transform=asset.get('source_transform'))
            record['physics'][v][preset] = {'path': path.name, 'sha256': digest(path),
                'input_sha256': writer_key,
                'material': material}
            inspect_physics(path, record, preset, v)
    if not record.get('stiffgipc'):
        record.pop('stiffgipc', None)
    return record


def activate(out, generation):
    # Eval pins the generation containing the opened manifest. All public
    # references follow one pointer while active readers retain their version.
    for path in generation.iterdir():
        link = out/path.name
        if link.is_symlink() and os.readlink(link) == '.current/' + path.name:
            continue
        link.symlink_to('.current/' + path.name)
    pointer = out / ('.next-' + uuid4().hex)
    pointer.symlink_to(generation.relative_to(out))
    pointer.replace(out/'.current')


def remove_obsolete_physics_links(out):
    for pattern in ('*_phys.usd', '*_geom.usd', '*_web.glb'):
        for link in out.glob(pattern):
            if link.is_symlink() and os.readlink(link) == '.current/' + link.name and not link.exists():
                link.unlink()


def _in_use_generations(releases, *, extra_releases=(), proc_root=Path('/proc')):
    """Return generation directory names currently opened or mapped by live processes."""
    if not proc_root.is_dir():
        return set()
    candidates = [releases, *extra_releases]
    markers = set()
    for path in candidates:
        for variant in (path, path.resolve()):
            if variant.parent.name:
                markers.add(f'/{variant.parent.name}/{variant.name}/')
    if not markers:
        return set()
    in_use = set()

    def scan(text):
        for marker in markers:
            start = 0
            while True:
                idx = text.find(marker, start)
                if idx == -1:
                    break
                rest = text[idx + len(marker):]
                name = rest.split('/', 1)[0].split('\n', 1)[0].strip()
                if name.endswith(' (deleted)'):
                    name = name[:-len(' (deleted)')]
                if name:
                    in_use.add(name)
                start = idx + len(marker)

    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return in_use
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            maps = (entry / 'maps').read_text(errors='ignore')
        except OSError:
            maps = ''
        if any(m in maps for m in markers):
            for line in maps.splitlines():
                if any(m in line for m in markers):
                    scan(line)
        try:
            for fd in (entry / 'fd').iterdir():
                try:
                    target = os.readlink(fd)
                except OSError:
                    continue
                if any(m in target for m in markers):
                    scan(target)
        except OSError:
            pass
        try:
            cwd = os.readlink(entry / 'cwd')
            if any(m in cwd for m in markers):
                scan(cwd)
        except OSError:
            pass
    return in_use


def _prune_versions(out, keep=1, *, raw_out=None, proc_root=Path('/proc')):
    """Remove unused historical generations under .versions, keeping the active one."""
    if keep < 1:
        raise ValueError(f'keep_versions must be >= 1, got {keep}')
    releases = out / '.versions'
    current = out / '.current'
    if not releases.is_dir() or not current.exists():
        return []
    releases_resolved = releases.resolve()
    active = current.resolve(strict=True)
    if active.parent != releases_resolved:
        return []
    others = sorted(
        (p for p in releases.iterdir()
         if p.is_dir() and not p.is_symlink() and p.resolve() != active),
        key=lambda p: (p.stat().st_mtime_ns, p.name),
        reverse=True,
    )
    stale = others[keep - 1:]
    if not stale:
        return []
    extra = (Path(raw_out) / '.versions',) if raw_out is not None else ()
    in_use = _in_use_generations(releases, extra_releases=extra, proc_root=proc_root)
    removed = []
    for path in stale:
        if path.name in in_use:
            continue
        shutil.rmtree(path)
        removed.append(path.name)
    return removed


def prune_versions(out, keep=1, *, proc_root=Path('/proc')):
    """Acquire the catalog build lock and prune old unused generations."""
    if keep < 1:
        raise ValueError(f'keep_versions must be >= 1, got {keep}')
    raw_out = Path(out)
    resolved = raw_out.resolve()
    if not (resolved / '.versions').is_dir():
        return []
    with (resolved / '.build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _prune_versions(resolved, keep=keep, raw_out=raw_out, proc_root=proc_root)


def publish(source, out, keep_versions=1):
    """Copy a validated release from a builder with a read-only library mount."""
    if keep_versions < 1:
        raise ValueError(f'keep_versions must be >= 1, got {keep_versions}')
    raw_out = Path(out)
    out = raw_out.resolve()
    src = (source/'manifest.json').resolve(strict=True).parent
    from src.simulation_config.deformable_geometry import validate_stiffgipc_variants
    releases = out/'.versions'
    releases.mkdir(parents=True, exist_ok=True)
    with (out/'.build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        work = Path(tempfile.mkdtemp(dir=releases))
        try:
            shutil.copytree(src, work, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns('.build.lock', '.web-*', '.versions', '.current', '.next-*'))
            manifest = read_json(work/'manifest.json')
            for asset in manifest['assets'].values():
                if 'stiffgipc' in asset:
                    validate_stiffgipc_variants(asset['kind'], asset['physics'], asset['stiffgipc'])
            files = [asset['geometry'] for asset in manifest['assets'].values()]
            files += [asset['web_glb'] for asset in manifest['assets'].values() if asset.get('web_glb')]
            files += [entry for a in manifest['assets'].values() for v in a['physics'].values() for entry in v.values()]
            files += list(manifest.get('robot_layers', {}).values())
            files += [{'path': path, 'sha256': checksum} for asset in manifest['assets'].values()
                      for path, checksum in asset.get('textures', {}).items()]
            for entry in files:
                if digest(work/entry['path']) != entry['sha256']:
                    raise ValueError(f"USD digest mismatch: {entry['path']}")
            for tex in (work/'textures').iterdir():
                if tex.stem != digest(tex):
                    raise ValueError(f'texture digest mismatch: {tex.name}')
            activate(out, work)
        except BaseException:
            shutil.rmtree(work)
            raise
        remove_obsolete_physics_links(out)
        _prune_versions(out, keep=keep_versions, raw_out=raw_out)


def build(args):
    keep_versions = getattr(args, 'keep_versions', 1)
    if keep_versions < 1:
        raise ValueError(f'keep_versions must be >= 1, got {keep_versions}')
    full_build = not args.config and not args.asset
    specs = ([_asset_profile(read_json(args.config), args.config.parent)] if args.config
             else list(profiles(CONFIG, args.library).values()))
    if args.asset:
        specs = [s for s in specs if s['name'] == args.asset]
        if not specs:
            raise ValueError(f'unknown asset: {args.asset}')
    if args.deformable is not None and len(specs) != 1:
        raise ValueError('--deformable requires a single asset')
    raw_out = Path(args.output)
    out = raw_out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    releases = out / '.versions'
    releases.mkdir(exist_ok=True)
    with (out/'.build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        active = out/'.current'
        work = Path(tempfile.mkdtemp(dir=releases))
        try:
            if active.exists():
                clone_tree(active, work)
            (work/'textures').mkdir(exist_ok=True)
            index = work/'manifest.json'
            existing = read_json(index) if index.exists() else {}
            previous = existing.get('assets', {})
            records = {} if full_build else previous.copy()
            robots = existing.get('robot_layers', {})
            index.unlink(missing_ok=True)
            if not args.config and (not args.asset or getattr(args, 'rebuild_robot', False) or 'astribot_s1_newton' not in robots):
                from .newton_robot import write_overlay
                overlay = work/'astribot_s1_newton_collisions.usd'
                overlay.unlink(missing_ok=True)
                write_overlay(overlay)
                robots['astribot_s1_newton'] = {'path': overlay.name, 'sha256': digest(overlay)}
            if not args.config:
                _robot_web_glb(work, robots)
            selected_names = {s['name'] for s in specs}
            generated_names = set()
            for spec in specs:
                kind = args.deformable or spec.get('deformable', {}).get('kind', 'none')
                variants = [('', [1,1,1])] if args.geometry else [
                    ('', [1,1,1]), *spec.get('geometry', {}).get('sizes', {}).items()]
                for suffix, scale in variants:
                    asset = copy.deepcopy(spec)
                    base = asset['name']
                    if kind == 'none':
                        asset.pop('deformable', None)
                    if suffix:
                        from src.simulation_config.isaac_scene_config import vector
                        if any(s <= 0 for s in vector(scale, 3, 'geometry.sizes')):
                            raise ValueError('geometry.sizes requires positive axis scales')
                        asset['name'] += '_' + identifier(suffix)
                        if asset['name'] in selected_names or (asset['name'] in records and records[asset['name']].get('base_asset') != base):
                            raise ValueError(f"size ID conflicts with another asset: {asset['name']}")
                        asset['geometry']['baked_scale'] = scale
                    name = asset['name']
                    if name in generated_names:
                        raise ValueError(f'duplicate generated asset ID: {name}')
                    generated_names.add(name)
                    print(f'Building {name} ({kind})', flush=True)
                    records[name] = compile_one(work, asset, previous.get(name), kind, args.geometry,
                                                args.variant, base if suffix else None, scale)
            if full_build:
                referenced = {entry['path'] for record in records.values()
                              for variant in record['physics'].values() for entry in variant.values()}
                referenced.update(record['geometry']['path'] for record in records.values())
                referenced.update(record['web_glb']['path'] for record in records.values() if record.get('web_glb'))
                referenced.update(entry['path'] for entry in robots.values())
                for pattern in ('*_phys.usd', '*_geom.usd', '*_web.glb'):
                    for path in work.glob(pattern):
                        if path.name not in referenced:
                            path.unlink()
            index.write_text(json.dumps({'schema_version': 1, 'assets': records, 'robot_layers': robots}, separators=(',', ':'), allow_nan=False) + '\n')
            activate(out, work)
        except BaseException:
            shutil.rmtree(work)
            raise
        if full_build:
            remove_obsolete_physics_links(out)
        _prune_versions(out, keep=keep_versions, raw_out=raw_out)


def _refresh_web_glbs(work, manifest, asset_id):
    if manifest['schema_version'] != 1:
        raise ValueError('unsupported USD asset manifest')
    profiles = configured_profiles(CONFIG)
    selected = []
    for name, record in manifest['assets'].items():
        base = record.get('base_asset', name)
        if base not in profiles or asset_id and asset_id not in (name, base):
            continue
        asset = profiles[base]
        if base != name:
            asset = copy.deepcopy(asset)
            asset['name'] = name
            asset.setdefault('geometry', {})['baked_scale'] = record['size_scale']
        record['web_glb'] = _asset_web_glb(work, asset, record.get('web_glb'))
        selected.append(record['web_glb']['path'])
    if asset_id and not selected:
        raise ValueError(f'no configured and published asset: {asset_id}')
    robots = manifest.setdefault('robot_layers', {})
    _robot_web_glb(work, robots)
    selected.append(robots['astribot_s1_web']['path'])
    return selected


def _update_web_catalog(directory, manifest, asset_id, public_root=None):
    # Resolved USD generation paths are part of config_fingerprint. Keep those
    # paths stable, staging only the web files and committing the manifest last.
    with tempfile.TemporaryDirectory(prefix='.web-', dir=directory) as tmp:
        work = Path(tmp)
        backup = work / 'previous'
        backup.mkdir()
        for path in directory.glob('*_web.glb'):
            if path.is_file():
                os.link(path, work / path.name)
        files = _refresh_web_glbs(work, manifest, asset_id)
        (work / 'manifest.json').write_text(json.dumps(manifest, separators=(',', ':'), allow_nan=False) + '\n')
        replaced, changed_links = [], []
        try:
            if public_root:
                for name in files:
                    link = public_root / name
                    target = '.current/' + name
                    previous = None
                    if link.is_symlink():
                        previous = os.readlink(link)
                        if previous == target:
                            continue
                        staged = work / 'replacement-link'
                        staged.symlink_to(target)
                        staged.replace(link)
                    else:
                        link.symlink_to(target)
                    changed_links.append((link, previous))
            for name in [*files, 'manifest.json']:
                target = directory / name
                if target.exists():
                    if target.samefile(work / name):
                        continue
                    if name == 'manifest.json' and target.read_bytes() == (work / name).read_bytes():
                        continue
                    os.link(target, backup / name)
                (work / name).replace(target)
                replaced.append(name)
        except BaseException:
            for name in reversed(replaced):
                if (backup / name).exists():
                    (backup / name).replace(directory / name)
                else:
                    (directory / name).unlink()
            for link, previous in reversed(changed_links):
                if previous is None:
                    link.unlink()
                else:
                    staged = work / 'rollback-link'
                    staged.symlink_to(previous)
                    staged.replace(link)
            raise


def build_web_only(args):
    raw_out = Path(args.output)
    out = raw_out.resolve(strict=True)
    with (out / '.build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        index = (out / 'manifest.json').resolve(strict=True)
        manifest = read_json(index)
        managed = index.parent != out
        _update_web_catalog(index.parent, manifest, args.asset, public_root=out if managed else None)
        if managed:
            remove_obsolete_physics_links(out)
            _prune_versions(out, keep=args.keep_versions, raw_out=raw_out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    single = p.add_mutually_exclusive_group()
    single.add_argument('--config', type=Path, help='one asset or physics-only JSON profile')
    single.add_argument('--asset', help='one asset ID from the library')
    p.add_argument('--library', type=Path, default=ASSETS_ROOT)
    p.add_argument('--output', type=Path, default=USD_ROOT)
    p.add_argument('--rebuild-robot', action='store_true', help='rebuild the S1 Newton overlay alongside --asset')
    p.add_argument('--web-glb-only', action='store_true', help='update web visuals in an existing catalog on CPU')
    p.add_argument('--deformable', choices=['none','surface','volume','cable'])
    p.add_argument('--geometry', type=Path, help='physics only, using an existing geometry USD')
    p.add_argument('--variant', help='rebuild just this material with --geometry')
    single.add_argument('--publish-from', type=Path, help='publish a validated catalog built on a read-only mount')
    single.add_argument('--prune', action='store_true', help='remove old unused generations under .versions without rebuilding')
    p.add_argument('--keep-versions', type=int, default=1, help='number of generations to keep under .versions (default: 1)')
    args = p.parse_args()
    if args.keep_versions < 1:
        p.error('--keep-versions must be >= 1')
    if args.geometry and not args.config or args.variant and not args.geometry:
        p.error('--geometry requires --config, and --variant requires --geometry')
    if args.web_glb_only:
        if args.config or args.geometry or args.deformable or args.prune or args.publish_from:
            p.error('--web-glb-only operates on published assets selected with --asset or the entire catalog')
        build_web_only(args)
        return
    if args.prune:
        removed = prune_versions(args.output, keep=args.keep_versions)
        print(f'Pruned {len(removed)} old USD generation(s) in {args.output}', flush=True)
        return
    if args.publish_from:
        publish(args.publish_from, args.output, keep_versions=args.keep_versions)
        return
    from isaaclab.app import launch_simulation
    from isaaclab_newton.physics import NewtonCfg
    with launch_simulation(NewtonCfg(), {'headless': True, 'visualizer': [], 'require_kit': True}):
        build(args)


if __name__ == '__main__':
    main()
