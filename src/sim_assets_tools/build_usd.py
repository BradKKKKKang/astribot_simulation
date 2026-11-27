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

from src.simulation_config.asset_catalog import ASSET_PRESETS, USD_ROOT, identifier
from src.simulation_config.experiment_config import fingerprint, read_json
from src.simulation_config.robot_profile import ROOT
from src.simulation_config.scene_assets import _asset_profile

CONFIG = ROOT / 'config/assets'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def profiles(directory, library):
    configured, sources = {}, set()
    for path in sorted(directory.glob('*.json')):
        spec = _asset_profile(read_json(path), path.parent)
        name = identifier(spec['name'])
        source = Path(spec['source']['path'])
        if name in configured or source in sources:
            raise ValueError(f'duplicate asset ID or source in {path}')
        sources.add(source)
        configured[name] = spec
    for path in sorted(library.rglob('*.glb')):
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


def inspect_physics(path, record, preset):
    from pxr import Usd, UsdPhysics, UsdShade
    s = Usd.Stage.Open(str(path))
    root = s.GetDefaultPrim()
    refs = root.GetMetadata('references').GetAppliedItems()
    if len(refs) != 1 or refs[0].assetPath != './' + record['geometry']['path']:
        raise ValueError(f'{path.name}: unexpected reference')
    if root.GetCustomDataByKey('source_sha256') != record['source']['sha256']:
        raise ValueError(f'{path.name}: reference does not compose')
    kind = record['kind']
    collider = root.GetChild('Collision' if kind == 'none' else 'Simulation')
    if not collider.HasAPI(UsdPhysics.CollisionAPI) or not UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial('physics')[0]:
        raise ValueError(f'{path.name}: missing collider or physics material')
    if kind != 'none':
        token = ('PhysicsCurvesDeformableSimAPI' if kind == 'cable' else
                 ('OmniPhysics' if preset == 'physx_xpbd' else 'Physics') + kind.title() + 'DeformableSimAPI')
        if token not in collider.GetPrimTypeInfo().GetAppliedAPISchemas():
            raise ValueError(f'{path.name}: missing {token}')


def compile_one(out, asset, previous, kind, geometry_input, variant, base=None, scale=(1,1,1)):
    from .usd_geometry import inspect_geometry, write_geometry
    from .usd_physics import write_physics
    from src.simulation_config.deformable_geometry import validate_material
    from pxr import Usd
    name = identifier(asset['name'])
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
        geometry_key = fingerprint([asset['source']['sha256'], asset['source_transform'], asset.get('geometry'),
                                    asset.get('material'), asset.get('surfaces'), kind, scale,
                                    digest(Path(__file__).parents[1]/'simulation_config/glb_geometry.py'),
                                    digest(Path(__file__).parents[1]/'simulation_config/scene_assets.py'), digest(Path(__file__).with_name('usd_geometry.py')),
                                    digest(Path(__file__).with_name('simulation_mesh.py'))])
        if (not previous or previous['geometry']['input_sha256'] != geometry_key
                or not geom.exists() or digest(geom) != previous['geometry']['sha256']):
            geom.unlink(missing_ok=True)
            write_geometry(geom, asset, kind)
        info = inspect_geometry(geom)
    spec = asset.get('deformable', {}) if kind != 'none' else {}
    physics = asset.get('physics', {})
    variants = spec.get('variants', {}) if kind != 'none' else ({'default': physics} if physics else {})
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
    source_path = record['source'].get('path')
    if source_path and Path(source_path).is_relative_to(ROOT):
        record['source']['path'] = str(Path(source_path).relative_to(ROOT))
        record['source']['path_root'] = 'repository'
    if base:
        record.update(base_asset=base, size_scale=list(scale))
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
        record['physics'][v] = {}
        for preset in ASSET_PRESETS[:1] if kind == 'cable' else ASSET_PRESETS:
            path = out / f'{name}_{v}_{preset}_phys.usd'
            from importlib.metadata import version
            writer_key = fingerprint([record['geometry']['sha256'], material, preset, version('isaaclab'),
                                      digest(Path(__file__).with_name('usd_physics.py'))])
            old = (previous or {}).get('physics', {}).get(v, {}).get(preset, {})
            if geometry_input or writer_key != old.get('input_sha256') or not path.exists() or digest(path) != old['sha256']:
                path.unlink(missing_ok=True)
                write_physics(path, geom, kind, preset, material)
            inspect_physics(path, record, preset)
            record['physics'][v][preset] = {'path': path.name, 'sha256': digest(path),
                'input_sha256': writer_key,
                'material': material}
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


def publish(source, out):
    """Copy a validated release from a builder with a read-only library mount."""
    src = (source/'manifest.json').resolve(strict=True).parent
    manifest = read_json(src/'manifest.json')
    releases = out/'.versions'
    releases.mkdir(parents=True, exist_ok=True)
    with (out/'.build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        work = Path(tempfile.mkdtemp(dir=releases))
        try:
            shutil.copytree(src, work, dirs_exist_ok=True)
            files = [asset['geometry'] for asset in manifest['assets'].values()]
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


def build(args):
    specs = ([_asset_profile(read_json(args.config), args.config.parent)] if args.config
             else list(profiles(CONFIG, args.library).values()))
    if args.asset:
        specs = [s for s in specs if s['name'] == args.asset]
        if not specs:
            raise ValueError(f'unknown asset: {args.asset}')
    if args.deformable is not None and len(specs) != 1:
        raise ValueError('--deformable requires a single asset')
    out = args.output.resolve()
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
            records = existing.get('assets', {})
            robots = existing.get('robot_layers', {})
            index.unlink(missing_ok=True)
            if not args.config and (not args.asset or 'astribot_s1_newton' not in robots):
                from .newton_robot import write_overlay
                overlay = work/'astribot_s1_newton_collisions.usd'
                overlay.unlink(missing_ok=True)
                write_overlay(overlay)
                robots['astribot_s1_newton'] = {'path': overlay.name, 'sha256': digest(overlay)}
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
                    records[name] = compile_one(work, asset, records.get(name), kind, args.geometry,
                                                args.variant, base if suffix else None, scale)
            index.write_text(json.dumps({'schema_version': 1, 'assets': records, 'robot_layers': robots}, separators=(',', ':'), allow_nan=False) + '\n')
            activate(out, work)
        except BaseException:
            shutil.rmtree(work)
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    single = p.add_mutually_exclusive_group()
    single.add_argument('--config', type=Path, help='one asset or physics-only JSON profile')
    single.add_argument('--asset', help='one asset ID from the library')
    p.add_argument('--library', type=Path, default=USD_ROOT.parent)
    p.add_argument('--output', type=Path, default=USD_ROOT)
    p.add_argument('--deformable', choices=['none','surface','volume','cable'])
    p.add_argument('--geometry', type=Path, help='physics only, using an existing geometry USD')
    p.add_argument('--variant', help='rebuild just this material with --geometry')
    single.add_argument('--publish-from', type=Path, help='publish a validated catalog built on a read-only mount')
    args = p.parse_args()
    if args.geometry and not args.config or args.variant and not args.geometry:
        p.error('--geometry requires --config, and --variant requires --geometry')
    if args.publish_from:
        publish(args.publish_from, args.output)
        return
    from isaaclab.app import launch_simulation
    from isaaclab_physx.physics import PhysxCfg
    with launch_simulation(PhysxCfg(), {'headless': True, 'visualizer': ['none'], 'require_kit': True}):
        build(args)


if __name__ == '__main__':
    main()
