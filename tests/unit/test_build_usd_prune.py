"""Unit tests for USD asset generation pruning in build_usd."""
import hashlib
import json
import os
from pathlib import Path
import sys

import pytest

from src.sim_assets_tools import build_usd


def _make_generation(out: Path, name: str, mtime=None, *, active: bool = False) -> Path:
    gen = out / '.versions' / name
    (gen / 'textures').mkdir(parents=True, exist_ok=True)
    (gen / 'manifest.json').write_text('{"schema_version":1,"assets":{},"robot_layers":{}}\n')
    (gen / 'sample_geom.usd').write_bytes(b'usd-data-' + name.encode())
    if mtime is not None:
        os.utime(gen, (mtime, mtime))
    if active:
        build_usd.activate(out, gen)
    return gen


def _make_staging(staging: Path, payload: bytes) -> Path:
    (staging / 'textures').mkdir(parents=True, exist_ok=True)
    geom = staging / 'box_geom.usd'
    geom.write_bytes(payload)
    phys = staging / 'box_default_newton_phys.usd'
    phys.write_bytes(b'phys-' + payload)
    manifest = {
        'schema_version': 1,
        'assets': {
            'box': {
                'id': 'box',
                'kind': 'none',
                'body_type': 'dynamic',
                'default_variant': 'default',
                'geometry': {'path': geom.name, 'sha256': hashlib.sha256(geom.read_bytes()).hexdigest()},
                'physics': {
                    'default': {
                        'newton': {'path': phys.name, 'sha256': hashlib.sha256(phys.read_bytes()).hexdigest()},
                    },
                },
                'textures': {},
            },
        },
        'robot_layers': {},
    }
    (staging / 'manifest.json').write_text(json.dumps(manifest) + '\n')
    return staging


def test_prune_versions_keeps_only_active_by_default(tmp_path):
    out = tmp_path / 'usd'
    _make_generation(out, 'tmp_old1', mtime=1000)
    _make_generation(out, 'tmp_old2', mtime=2000)
    active = _make_generation(out, 'tmp_active', mtime=3000, active=True)

    removed = build_usd.prune_versions(out, proc_root=tmp_path / 'empty_proc')

    assert set(removed) == {'tmp_old1', 'tmp_old2'}
    assert [p.name for p in (out / '.versions').iterdir()] == ['tmp_active']
    assert (out / '.current').resolve() == active.resolve()
    assert (out / 'sample_geom.usd').read_bytes() == b'usd-data-tmp_active'


def test_prune_versions_respects_keep_count(tmp_path):
    out = tmp_path / 'usd'
    _make_generation(out, 'tmp_oldest', mtime=1000)
    _make_generation(out, 'tmp_recent', mtime=2000)
    _make_generation(out, 'tmp_active', mtime=3000, active=True)

    removed = build_usd.prune_versions(out, keep=2, proc_root=tmp_path / 'empty_proc')

    assert removed == ['tmp_oldest']
    assert {p.name for p in (out / '.versions').iterdir()} == {'tmp_recent', 'tmp_active'}


def test_prune_versions_preserves_generations_in_use_by_maps_and_fds(tmp_path):
    out = tmp_path / 'usd'
    _make_generation(out, 'tmp_stale', mtime=1000)
    _make_generation(out, 'tmp_mapped', mtime=2000)
    fd_gen = _make_generation(out, 'tmp_fd_open', mtime=2500)
    _make_generation(out, 'tmp_active', mtime=3000, active=True)

    fake_proc = tmp_path / 'proc'
    pid1 = fake_proc / '12345'
    pid1.mkdir(parents=True)
    # Simulate container/symlink mount path referencing tmp_mapped in /proc/<pid>/maps.
    (pid1 / 'maps').write_text(
        '7f0000-7f1000 r--p 00000000 00:01 42 /mounted/assets/usd/.versions/tmp_mapped/sample_geom.usd\n'
    )
    pid2 = fake_proc / '23456'
    (pid2 / 'fd').mkdir(parents=True)
    (pid2 / 'fd' / '3').symlink_to(fd_gen / 'sample_geom.usd')

    removed = build_usd.prune_versions(out, keep=1, proc_root=fake_proc)

    assert removed == ['tmp_stale']
    assert {p.name for p in (out / '.versions').iterdir()} == {'tmp_mapped', 'tmp_fd_open', 'tmp_active'}


def test_prune_versions_detects_live_process_open_fd(tmp_path):
    out = tmp_path / 'usd'
    _make_generation(out, 'tmp_stale', mtime=1000)
    held = _make_generation(out, 'tmp_held_live', mtime=2000)
    _make_generation(out, 'tmp_active', mtime=3000, active=True)

    with (held / 'sample_geom.usd').open('rb'):
        removed = build_usd.prune_versions(out, keep=1)

    assert removed == ['tmp_stale']
    assert {p.name for p in (out / '.versions').iterdir()} == {'tmp_held_live', 'tmp_active'}

    removed_after = build_usd.prune_versions(out, keep=1)
    assert removed_after == ['tmp_held_live']
    assert [p.name for p in (out / '.versions').iterdir()] == ['tmp_active']


def test_prune_versions_safety_guards(tmp_path):
    out = tmp_path / 'usd'
    _make_generation(out, 'tmp_orphan', mtime=1000)
    # Without .current, nothing should be deleted.
    assert build_usd.prune_versions(out, proc_root=tmp_path / 'empty_proc') == []
    assert [p.name for p in (out / '.versions').iterdir()] == ['tmp_orphan']

    with pytest.raises(ValueError, match='keep_versions'):
        build_usd.prune_versions(out, keep=0)


def test_publish_automatically_prunes_old_generations(tmp_path):
    out = tmp_path / 'usd'
    s1 = _make_staging(tmp_path / 's1', b'v1')
    s2 = _make_staging(tmp_path / 's2', b'v2')
    s3 = _make_staging(tmp_path / 's3', b'v3')

    build_usd.publish(s1, out)
    assert len(list((out / '.versions').iterdir())) == 1
    assert (out / 'box_geom.usd').read_bytes() == b'v1'

    build_usd.publish(s2, out)
    assert len(list((out / '.versions').iterdir())) == 1
    assert (out / 'box_geom.usd').read_bytes() == b'v2'

    build_usd.publish(s3, out, keep_versions=2)
    assert len(list((out / '.versions').iterdir())) == 2
    assert (out / 'box_geom.usd').read_bytes() == b'v3'


def test_cli_prune_runs_without_isaaclab(tmp_path, monkeypatch, capsys):
    out = tmp_path / 'usd'
    _make_generation(out, 'tmp_old', mtime=1000)
    _make_generation(out, 'tmp_active', mtime=2000, active=True)

    monkeypatch.setattr(sys, 'argv', ['build_usd', '--prune', '--output', str(out)])
    build_usd.main()

    captured = capsys.readouterr().out
    assert 'Pruned 1 old USD generation(s)' in captured
    assert [p.name for p in (out / '.versions').iterdir()] == ['tmp_active']


def test_build_prunes_on_success_and_preserves_on_failure(tmp_path, monkeypatch):
    import argparse

    real_out = tmp_path / 'real_assets' / 'usd'
    alias_out = tmp_path / 'usd_link'
    real_out.mkdir(parents=True)
    alias_out.symlink_to(real_out)

    glb = tmp_path / 'item.glb'
    glb.write_bytes(b'dummy-glb')
    cfg = tmp_path / 'item.json'
    cfg.write_text(json.dumps({
        'name': 'item',
        'source': {'path': str(glb), 'sha256': hashlib.sha256(glb.read_bytes()).hexdigest()},
        'source_transform': {'scale': [1, 1, 1], 'quaternion_wxyz': [1, 0, 0, 0]},
        'physics': {'body_type': 'dynamic', 'collision': 'convex_hull', 'mass': 0.1},
    }))

    calls = {'count': 0, 'fail': False}

    def fake_compile_one(work, asset, previous, kind, geometry_input, variant, base=None, scale=(1, 1, 1)):
        calls['count'] += 1
        if calls['fail']:
            raise RuntimeError('simulated build failure')
        geom = work / 'item_geom.usd'
        geom.write_bytes(f'geom-{calls["count"]}'.encode())
        return {
            'id': 'item',
            'kind': 'none',
            'body_type': 'dynamic',
            'default_variant': 'default',
            'source': asset['source'],
            'geometry': {'path': geom.name, 'sha256': hashlib.sha256(geom.read_bytes()).hexdigest()},
            'physics': {},
        }

    monkeypatch.setattr(build_usd, 'compile_one', fake_compile_one)
    # Namespace intentionally omits keep_versions to verify backward compatibility with existing callers.
    args = argparse.Namespace(config=cfg, asset=None, output=alias_out, deformable=None, geometry=None, variant=None)

    build_usd.build(args)
    first_gen = (alias_out / '.current').resolve()
    assert len(list((real_out / '.versions').iterdir())) == 1

    build_usd.build(args)
    second_gen = (alias_out / '.current').resolve()
    assert second_gen != first_gen
    assert [p.resolve() for p in (real_out / '.versions').iterdir()] == [second_gen]

    calls['fail'] = True
    with pytest.raises(RuntimeError, match='simulated build failure'):
        build_usd.build(args)
    assert (alias_out / '.current').resolve() == second_gen
    assert [p.resolve() for p in (real_out / '.versions').iterdir()] == [second_gen]

