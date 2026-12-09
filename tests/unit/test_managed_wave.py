"""Exercise managed evaluators sharing one fake physical clock."""
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from src.evaluation.managed import validate_managed_config
from src.evaluation.managed_wave import ManagedWave
from src.simulation_config.experiment_config import resolve_experiment
from tests.unit.test_fixed_layout_batch import pen_layout_batch
from tests.unit.test_managed_evaluation import Environment, batch, complete
from tests.unit.test_online_evaluation import experiment

CAMERA_SHAPES = {
    'head_rgbd': (36, 64, 3),
    'left_wrist_rgbd': (24, 32, 3),
    'right_wrist_rgbd': (20, 40, 3),
}
CAMERA_OFFSETS = {'head_rgbd': 0, 'left_wrist_rgbd': 10, 'right_wrist_rgbd': 20}


class Scene:
    def __init__(self, parts, num_envs):
        self.steps = 0
        self.layouts = []
        self.captures = []
        self.slots = [Environment() for _ in range(num_envs)]
        for env in self.slots:
            env.parts = parts

    def set_managed_lease(self, enabled):
        self.lease = enabled

    def managed_reset_wave(self, layouts):
        self.layouts.append(layouts)
        self.steps = 0
        for i in layouts:
            self.slots[i].steps = 0
            self.slots[i].x = .5 if i == 0 else 2.

    def managed_step_wave(self, commands):
        assert self.lease
        self.steps += 1
        for i in commands:
            self.slots[i].steps += 1
            if i == 1 and self.steps == 2:
                self.slots[i].x = .5

    def managed_snapshot(self, *, env_id, capture_images, identity):
        self.captures.append((env_id, self.steps, capture_images))
        return self.slots[env_id].managed_snapshot(capture_images)

    def managed_rgb(self, camera, *, env_id):
        value = self.steps + env_id * 24 + CAMERA_OFFSETS[camera]
        return np.full(CAMERA_SHAPES[camera], value, dtype=np.uint8)

    def evaluation_state(self, env_id):
        return self.slots[env_id].evaluation_state()


@pytest.fixture
def stub_diagnostics(monkeypatch):
    monkeypatch.setattr('src.evaluation.grasp_diagnostics.GraspDiagnostics', lambda *a, **kw:
                        SimpleNamespace(metadata={}, sample=lambda **kw: {}))


@pytest.fixture
def wave(tmp_path, stub_diagnostics, request):
    num_envs = getattr(request, 'param', 4)
    resolved = experiment(tmp_path)
    resolved['sections']['runtime']['evaluation'] = dict(episodes=num_envs + 2, max_steps=3, seed=42)
    resolved['sections']['robot'] = {'parts': [{'name': 'arm', 'feedback_joints': ['joint']}]}
    owner = ManagedWave(resolved, num_envs)
    return owner, Scene(owner.parts, owner.num_envs)


def request(owner, op, step, entries=None, wave_id=1, **fields):
    payload = dict(fields)
    if entries is not None:
        payload['envs'] = entries
    return dict(schema_version=2, op=op, request_id=f'{op}-{wave_id}-{step}', run_id='wave-test',
                wave_id=wave_id, wave_step_id=step, config_fingerprint=owner.config_fingerprint,
                payload=payload)


def reset(owner, env, wave_id=1):
    first = (wave_id - 1) * owner.num_envs
    entries = [dict(env_id=i, episode_id=first + i + 1, seed=owner.evaluation['seed'] + first + i)
               for i in range(min(owner.num_envs, owner.evaluation['episodes'] - first))]
    return complete(owner, env, request(owner, 'reset', 0, entries, wave_id))['envs']


@pytest.mark.parametrize('wave_sizes', [(10,), (10, 2), (3,)])
def test_ten_env_fixed_batch_lifecycle(tmp_path, wave_sizes, stub_diagnostics):
    episodes = sum(wave_sizes)
    resolved = resolve_experiment(pen_layout_batch(tmp_path, episodes, max_steps=2))
    owner = ManagedWave(resolved, 10)
    env = Scene(owner.parts, owner.num_envs)
    layouts = resolved['sections']['layouts']
    for version in (1, 2):
        reply = owner.submit(dict(schema_version=version, op='describe', request_id=f'probe-{version}'))
        assert reply['schema_version'] == version
        assert reply['result']['num_envs'] == 10
        assert reply['result']['managed_rpc_versions'] == [2]

    completed = 0
    for wave_id, size in enumerate(wave_sizes, 1):
        entries = [dict(env_id=i, episode_id=completed + i + 1, seed=layouts[completed + i]['seed'])
                   for i in range(size)]
        rows = complete(owner, env, request(owner, 'reset', 0, entries, wave_id))['envs']
        assert [(r['env_id'], r['episode_id']) for r in rows] == [
            (i, completed + i + 1) for i in range(size)]
        assert [r['layout'] for r in rows] == layouts[completed:completed + size]
        assert env.layouts[-1] == {i: (entry['seed'], owner.reset_options[completed + i]['fixed_layout'])
                                   for i, entry in enumerate(entries)}
        assert all(len(r['images']) == 3 and not r['terminal']['done'] for r in rows)

        for step in (1, 2):
            commands = batch(owner, step)['payload']['commands']
            actions = [dict(env_id=i, commands=commands) for i in range(size)]
            rows = complete(owner, env, request(owner, 'step', step, actions, wave_id, dt=.01))['envs']
            done = step == 2
            assert owner.phase == ('terminal' if done else 'ready')
            assert all(r['terminal'] == {'done': done, 'reason': 'timeout' if done else None} for r in rows)
            refs = [{k: r[k] for k in ('env_id', 'episode_id', 'step_id', 'snapshot_id')} for r in rows]
            captures = len(env.captures)
            snapshots = complete(owner, env, request(owner, 'snapshot', step, refs, wave_id))['envs']
            assert [r['episode_id'] for r in snapshots] == [e['episode_id'] for e in entries]
            assert [r['snapshot_id'] for r in snapshots] == [r['snapshot_id'] for r in refs]
            assert len({r['snapshot_id'] for r in snapshots}) == size
            assert all(r['step_id'] == step and len(r['images']) == 3 for r in snapshots)
            # The terminal images were already captured at the last step.
            assert env.captures[captures:] == ([] if done else [(i, step, True) for i in range(size)])
            assert env.steps == step
        completed += size

    extra = [dict(env_id=0, episode_id=episodes + 1, seed=0)]
    assert owner.submit(request(owner, 'reset', 0, extra, len(wave_sizes) + 1))['error']['code'] == 'invalid_batch'
    complete(owner, env, request(owner, 'stop', 2, wave_id=len(wave_sizes)))
    assert not env.lease
    summary = json.loads((tmp_path / 'summary' / owner.run_dir_name / 'summary.json').read_text())
    assert summary['completed_episodes'] == episodes
    assert summary['counts'] == dict(success=0, timeout=episodes, aborted=0, error=0)
    assert [r['episode_id'] for r in summary['episodes']] == list(range(1, episodes + 1))
    assert [r['layout'] for r in summary['episodes']] == layouts
    assert all(r['demo']['error'] is None for r in owner.records)


@pytest.mark.parametrize('wave', [4, 10], indirect=True)
def test_early_terminal_duplicate_receipt_tail_and_video(wave, tmp_path):
    owner, env = wave
    size = owner.num_envs
    rows = reset(owner, env)
    assert rows[0]['terminal']['reason'] == 'success'
    assert all(len(r['images']) == 3 for r in rows)
    for step, first_active in [(1, 1), (2, 1), (3, 2)]:
        ids = list(range(first_active, size))
        commands = batch(owner, step)['payload']['commands']
        req = request(owner, 'step', step, [dict(env_id=i, commands=commands) for i in ids], dt=.01)
        result = complete(owner, env, req)
        assert [r['env_id'] for r in result['envs']] == ids and all(not r['images'] for r in result['envs'])
        captures = list(env.captures)
        assert owner.submit(req)['result'] == result and env.captures == captures
        assert env.steps == step
    assert [s['steps'] for s in owner.records] == [0, 2] + [3] * (size - 2)
    assert [s['demo']['frame_count'] for s in owner.records] == [1] + [2] * (size - 1)
    assert all(s['demo']['error'] is None for s in owner.records)
    rows = reset(owner, env, 2)
    assert [r['episode_id'] for r in rows] == [size + 1, size + 2]
    complete(owner, env, request(owner, 'stop', 0, wave_id=2, reason='aborted'))
    assert len(list(tmp_path.rglob('demo.mp4'))) == 0 and not env.lease
    for stream_name in ('head.mp4', 'left_wrist.mp4', 'right_wrist.mp4'):
        assert len(list(tmp_path.rglob(stream_name))) == size + 2
    summary_files = list(tmp_path.rglob('summary.json'))
    assert len(summary_files) == 1
    run_dir = summary_files[0].parent
    assert re.fullmatch(r'measured_\d{8}_\d{6}_001', run_dir.name)
    assert len(list(run_dir.glob('episode-*.json'))) == size + 2
    reports = json.loads(summary_files[0].read_text())
    assert reports['counts'] == dict(success=3, aborted=1, timeout=size - 2, error=0)


def test_stale_invalid_and_cancelled_step_do_not_touch_scene(wave):
    owner, env = wave
    assert owner.submit(dict(schema_version=1, op='describe', request_id='probe'))['result']['num_envs'] == 4
    rows = reset(owner, env)
    commands = batch(owner, 1)['payload']['commands']
    entries = [dict(env_id=i, commands=commands) for i in (1, 2, 3)]
    for bad in (entries[:2], entries+[entries[0]], entries+[dict(env_id=0, commands=commands)]):
        assert owner.submit(request(owner, 'step', 1, bad, dt=.01))['status'] == 'error'
    refs = [{k:r[k] for k in ('env_id','episode_id','step_id','snapshot_id')} for r in rows]
    refs[0]['snapshot_id'] = 'stale'
    assert owner.submit(request(owner, 'snapshot', 0, refs))['status'] == 'error'
    step = request(owner, 'step', 1, entries, dt=.01)
    assert owner.submit(step)['status'] == 'accepted'
    complete(owner, env, request(owner, 'stop', 0, reason='aborted'))
    assert owner.submit(step)['error']['code'] == 'cancelled' and env.steps == 0
    assert owner.records[0]['terminal']['reason'] == 'success'


@pytest.mark.parametrize('num_envs', [4, 10])
@pytest.mark.parametrize('preset', ['newton', 'newton_vbd'])
def test_parallel_admission_allows_rigid_surface_and_volume(preset, num_envs):
    from src.simulation_config.scene_profile import build_experiment_simulation_config
    from pathlib import Path
    folder = 'pi05_sync-id' if preset == 'newton' else 'pi05_sync-id_newton_vbd'
    layouts = Path(__file__).resolve().parents[2] / 'config/experiments/evaluation/flatten_towel_fixed'
    resolved = resolve_experiment(layouts / folder / 'batch.json')
    data = build_experiment_simulation_config(resolved)
    for kind in ('kinematic', 'dynamic', 'deformable'):
        data['scene_objects'].append({'asset': {'physics': {'body_type': kind}, 'preset': preset}})
    assert validate_managed_config(resolved, data, num_envs=num_envs)['num_envs'] == num_envs


@pytest.mark.parametrize('num_envs', [4, 10])
@pytest.mark.parametrize('preset,body_type,asset_preset', [
    ('newton', 'cable', 'newton'),
    ('newton_vbd', 'cable', 'newton_vbd'),
    ('newton_stiffgipc', 'cloth', 'newton_stiffgipc'),
    ('newton_agipc', 'dynamic', 'newton_agipc'),
    ('newton', 'cloth', 'newton_vbd'),
    ('newton_vbd', 'deformable', 'newton'),
    ('newton', 'dynamic', 'newton_vbd'),
])
def test_parallel_admission_rejects_incompatible_solver_or_asset(preset, body_type, asset_preset, num_envs):
    asset = {'physics': {'body_type': body_type}, 'preset': asset_preset}
    data = {'physics_preset': preset, 'scene_objects': [{'asset': asset}]}
    with pytest.raises(ValueError, match='parallel managed'):
        validate_managed_config({}, data, num_envs=num_envs)


def test_deformable_wave_reset_and_read_apply_env_origins():
    torch = pytest.importorskip('torch')
    from src.simulation_config.isaac_deformable_object import read_deformable_states, reset_deformable_wave
    from src.simulation_config.isaac_scene_objects import read_scene_object_states

    rest_local = np.array([[0.0, 0.0, 0.75], [0.1, 0.0, 0.75], [0.0, 0.1, 0.75]], dtype=np.float32)
    origins = torch.tensor([[50.0, -50.0, 0.0], [-50.0, 50.0, 0.0]], dtype=torch.float32)
    default_state = torch.zeros((2, 3, 6), dtype=torch.float32)
    for i in range(2):
        default_state[i, :, :3] = torch.tensor(rest_local) + origins[i]

    class FakeDeformable:
        def __init__(self):
            self.data = SimpleNamespace(
                default_nodal_state_w=SimpleNamespace(torch=default_state.clone()),
                nodal_pos_w=SimpleNamespace(torch=default_state[:, :, :3].clone()),
                nodal_kinematic_target=None,
            )
            self.reset_called = False

        def write_nodal_state_to_sim(self, state):
            self.written = state.clone()
            self.data.nodal_pos_w.torch = state[:, :, :3].clone()

        def reset(self):
            self.reset_called = True

    body = FakeDeformable()
    scene = SimpleNamespace(num_envs=2, env_origins=origins, __getitem__=lambda self, k: body)
    # Use a simple dict-like scene wrapper
    class FakeScene(dict):
        num_envs = 2
        env_origins = origins

    fscene = FakeScene(towel_key=body)
    entries = {'towel': {'key': 'towel_key', 'initial_pose': [0.0, 0.0, 0.75, 1.0, 0.0, 0.0, 0.0]}}
    samples = {
        0: {'towel': {'pose_world': [0.2, 0.1, 0.75, 1.0, 0.0, 0.0, 0.0]}},
        1: {'towel': {'pose_world': [-0.3, -0.2, 0.75, 1.0, 0.0, 0.0, 0.0]}},
    }
    reset_deformable_wave(fscene, entries, samples)
    assert body.reset_called
    runtime = {'cable': {}, 'deformable': entries, 'static': {}, 'dynamic': {}, 'kinematic': {}}
    s0 = read_scene_object_states(fscene, runtime, env_id=0)['towel']
    s1 = read_scene_object_states(fscene, runtime, env_id=1)['towel']
    assert s0['pose_world'][:3] == pytest.approx([0.2, 0.1, 0.75], abs=1e-5)
    assert s1['pose_world'][:3] == pytest.approx([-0.3, -0.2, 0.75], abs=1e-5)
    assert s0['simulation_bounds_world']['min'] == pytest.approx([0.2, 0.1, 0.75], abs=1e-5)
    assert s1['simulation_bounds_world']['min'] == pytest.approx([-0.3, -0.2, 0.75], abs=1e-5)


def test_shared_step_failure_keeps_latched_success_and_closes_all_other_reports(wave, tmp_path):
    owner, env = wave
    reset(owner, env)
    def fail_step(_commands):
        raise RuntimeError('physics result unavailable')
    env.managed_step_wave = fail_step
    commands = batch(owner, 1)['payload']['commands']
    req = request(owner, 'step', 1, [dict(env_id=i, commands=commands) for i in (1, 2, 3)], dt=.01)
    assert owner.submit(req)['status'] == 'accepted'
    owner.process_one(env)
    failed = owner.submit(req)
    assert failed['status'] == 'error' and failed['error']['execution_uncertain']
    assert [r['terminal']['reason'] for r in owner.records] == ['success', 'error', 'error', 'error']
    complete(owner, env, request(owner, 'stop', 0, reason='error'))
    assert not env.lease
    assert all(r['demo']['frame_count'] == 1 and r['demo']['error'] is None for r in owner.records)


def test_terminal_frame_contains_that_slots_last_completed_step(wave):
    import cv2
    owner, env = wave
    reset(owner, env)
    for step, ids in [(1, [1, 2, 3]), (2, [1, 2, 3]), (3, [2, 3])]:
        commands = batch(owner, step)['payload']['commands']
        complete(owner, env, request(owner, 'step', step, [dict(env_id=i, commands=commands) for i in ids], dt=.01))
    stream_to_camera = {
        'head': 'head_rgbd',
        'left_wrist': 'left_wrist_rgbd',
        'right_wrist': 'right_wrist_rgbd',
    }
    for i, member in enumerate(owner.records):
        assert set(member['demo']['paths']) == set(stream_to_camera)
        assert 'path' not in member['demo']
        for stream_name, camera in stream_to_camera.items():
            cap = cv2.VideoCapture(member['demo']['paths'][stream_name])
            try:
                assert cap.get(cv2.CAP_PROP_FPS) == 30
                cap.set(cv2.CAP_PROP_POS_FRAMES, member['demo']['frame_count'] - 1)
                ok, frame = cap.read()
                expected_shape = CAMERA_SHAPES[camera]
                expected_value = i * 24 + member['steps'] + CAMERA_OFFSETS[camera]
                assert ok and frame.shape == expected_shape
                assert abs(frame.mean() - expected_value) <= 5
            finally:
                cap.release()
