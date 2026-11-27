"""Exercise four real evaluators sharing one fake physical clock."""
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from src.evaluation.managed import validate_managed_config
from src.evaluation.managed_wave import ManagedWave
from tests.unit.test_managed_evaluation import Environment, batch, complete
from tests.unit.test_online_evaluation import experiment

CAMERA_SHAPES = {
    'head_rgbd': (36, 64, 3),
    'left_wrist_rgbd': (24, 32, 3),
    'right_wrist_rgbd': (20, 40, 3),
}
CAMERA_OFFSETS = {'head_rgbd': 0, 'left_wrist_rgbd': 10, 'right_wrist_rgbd': 20}


class Scene:
    def __init__(self, parts):
        self.steps = 0
        self.layouts = []
        self.captures = []
        self.slots = [Environment() for _ in range(4)]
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
        value = self.steps + env_id * 40 + CAMERA_OFFSETS[camera]
        return np.full(CAMERA_SHAPES[camera], value, dtype=np.uint8)

    def evaluation_state(self, env_id):
        return self.slots[env_id].evaluation_state()


@pytest.fixture
def wave(tmp_path, monkeypatch):
    resolved = experiment(tmp_path)
    resolved['sections']['runtime']['evaluation'] = dict(episodes=6, max_steps=3, seed=42)
    resolved['sections']['robot'] = {'parts': [{'name': 'arm', 'feedback_joints': ['joint']}]}
    monkeypatch.setattr('src.evaluation.grasp_diagnostics.GraspDiagnostics', lambda *a, **kw:
                        SimpleNamespace(metadata={}, sample=lambda **kw: {}))
    owner = ManagedWave(resolved, 4)
    return owner, Scene(owner.parts)


def request(owner, op, step, entries=None, wave_id=1, **fields):
    payload = dict(fields)
    if entries is not None:
        payload['envs'] = entries
    return dict(schema_version=2, op=op, request_id=f'{op}-{wave_id}-{step}', run_id='wave-test',
                wave_id=wave_id, wave_step_id=step, config_fingerprint=owner.config_fingerprint,
                payload=payload)


def reset(owner, env, wave_id=1):
    first = (wave_id-1)*4
    entries = [dict(env_id=i, episode_id=first+i+1, seed=42+first+i)
               for i in range(min(4, 6-first))]
    return complete(owner, env, request(owner, 'reset', 0, entries, wave_id))['envs']


def test_early_terminal_duplicate_receipt_tail_and_video(wave, tmp_path):
    owner, env = wave
    rows = reset(owner, env)
    assert rows[0]['terminal']['reason'] == 'success'
    assert all(len(r['images']) == 3 for r in rows)
    for step, ids in [(1, [1, 2, 3]), (2, [1, 2, 3]), (3, [2, 3])]:
        commands = batch(owner, step)['payload']['commands']
        req = request(owner, 'step', step, [dict(env_id=i, commands=commands) for i in ids], dt=.01)
        result = complete(owner, env, req)
        assert [r['env_id'] for r in result['envs']] == ids and all(not r['images'] for r in result['envs'])
        captures = list(env.captures)
        assert owner.submit(req)['result'] == result and env.captures == captures
        assert env.steps == step
    assert [s['steps'] for s in owner.records] == [0, 2, 3, 3]
    assert [s['demo']['frame_count'] for s in owner.records] == [1, 2, 2, 2]
    assert all(s['demo']['error'] is None for s in owner.records)
    rows = reset(owner, env, 2)
    assert [r['episode_id'] for r in rows] == [5, 6]
    complete(owner, env, request(owner, 'stop', 0, wave_id=2, reason='aborted'))
    assert len(list(tmp_path.rglob('demo.mp4'))) == 0 and not env.lease
    for stream_name in ('head.mp4', 'left_wrist.mp4', 'right_wrist.mp4'):
        assert len(list(tmp_path.rglob(stream_name))) == 6
    summary_files = list(tmp_path.rglob('summary.json'))
    assert len(summary_files) == 1
    run_dir = summary_files[0].parent
    assert re.fullmatch(r'measured_\d{8}_\d{6}_001', run_dir.name)
    assert len(list(run_dir.glob('episode-*.json'))) == 6
    reports = json.loads(summary_files[0].read_text())
    assert reports['counts'] == dict(success=3, aborted=1, timeout=2, error=0)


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


@pytest.mark.parametrize('body_type', ['deformable', 'cloth', 'cable'])
def test_rigid_admission_uses_resolved_body_type(body_type):
    with pytest.raises(ValueError, match='rigid bodies'):
        validate_managed_config({}, {'scene_objects': [{'asset': {'physics': {'body_type': body_type}}}]}, num_envs=4)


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
                expected_value = i * 40 + member['steps'] + CAMERA_OFFSETS[camera]
                assert ok and frame.shape == expected_shape
                assert abs(frame.mean() - expected_value) <= 5
            finally:
                cap.release()
