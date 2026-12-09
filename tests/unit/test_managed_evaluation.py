"""Deterministic protocol/physics boundary tests; no ROS or Isaac imports."""
import copy
import json
import re
import threading
from types import SimpleNamespace

import pytest

from src.evaluation.managed import ManagedEvaluation, CAMERAS, validate_managed_config
from tests.unit.test_online_evaluation import experiment


class Environment:
    def __init__(self):
        self.steps = 0
        self.resets = []
        self.captures = []
        self.x = 2.
        self.lease = False
        self.pass_at = None

    def set_managed_lease(self, value):
        self.lease = value

    def reset(self, seed):
        self.resets.append(seed)
        self.x = 2.

    def managed_step(self, commands):
        assert self.lease
        self.steps += 1
        if self.steps == self.pass_at:
            self.x = .5

    def managed_publish_feedback(self):
        pass

    def evaluation_state(self):
        return {'objects': {'pen': {'pose_world': [self.x, .5, .5, 1., 0., 0., 0.], 'source': 'test'}}}

    def managed_snapshot(self, capture_images):
        self.captures.append((self.steps, capture_images))
        return {'joints': {name: {'joint_names': value['joint_names'],
                                 'position': [0.] * value['dof'], 'velocity': [0.] * value['dof']}
                           for name, value in self.parts.items()},
                'images': {name: {'encoding': 'jpeg', 'data_base64': 'test'} for name in CAMERAS} if capture_images else {}}


@pytest.fixture
def setup(tmp_path):
    resolved = experiment(tmp_path)
    resolved['sections']['runtime']['evaluation'].update(episodes=2, seed=42)
    resolved['sections']['robot'] = {'parts': [{'name': 'arm', 'feedback_joints': ['a', 'b']},
                                            {'name': 'gripper', 'feedback_joints': ['g']}]}
    controller = ManagedEvaluation(resolved)
    env = Environment()
    env.parts = controller.parts
    return controller, env


def request(controller, op, step=0, episode=1, **payload):
    return {'schema_version': 1, 'op': op, 'request_id': f'{op}-{episode}-{step}',
            'run_id': 'batch/test', 'episode_id': episode, 'step_id': step,
            'config_fingerprint': controller.config_fingerprint, 'payload': payload}


def batch(controller, step, **kw):
    commands = {name: {'joint_names': list(value['joint_names']), 'position': [0.] * value['dof'],
                       'velocity': [0.] * value['dof']} for name, value in controller.command_parts.items()}
    return request(controller, 'step', step, dt=.01, commands=commands, capture_images=False, **kw)


def complete(controller, env, value):
    assert controller.submit(value)['status'] == 'accepted'
    assert controller.process_one(env)
    result = controller.submit(value)
    assert result['status'] == 'completed', result
    return result['result']


def reset(controller, env, episode=1):
    return complete(controller, env, request(controller, 'reset', episode=episode, seed=41 + episode))['snapshot']


def test_paused_heartbeats_and_idempotent_steps(setup):
    controller, env = setup
    first = reset(controller, env)
    assert first['step_id'] == 0 and first['evaluation']['status'] == 'failed'
    for _ in range(20):
        assert not controller.process_one(env)
        assert controller.submit({'schema_version': 1, 'op': 'heartbeat', 'request_id': 'heart'})['status'] == 'completed'
    assert env.steps == 0
    value = batch(controller, 1)
    assert controller.submit(value)['status'] == 'accepted'
    assert controller.submit(value)['status'] == 'accepted'
    assert env.steps == 0
    controller.process_one(env)
    receipt = controller.submit(value)
    assert receipt == controller.submit(value)
    assert env.steps == 1
    snap = receipt['result']['snapshot']
    assert snap['step_id'] == 1 and snap['sim_time_s'] == .01 and snap['images'] == {}
    assert not snap['terminal']['done']  # failed is not terminal
    conflicting = copy.deepcopy(value)
    conflicting['payload']['commands']['arm']['position'][0] = 1.
    assert controller.submit(conflicting)['error']['code'] == 'request_conflict'
    assert env.steps == 1


def test_trace_retains_commands_feedback_and_snapshot_alignment_once(setup):
    controller, env = setup
    first = reset(controller, env)
    value = batch(controller, 1)
    value['payload']['commands']['gripper']['position'] = [37.]
    snap = complete(controller, env, value)['snapshot']
    assert controller.submit(value)['status'] == 'completed'
    complete(controller, env, request(controller, 'snapshot', 1))
    from pathlib import Path
    rows = [json.loads(line) for line in Path(snap['diagnostic_artifacts']['steps']).read_text().splitlines()]
    assert [r['event'] for r in rows] == ['metadata', 'state', 'command', 'state']
    assert rows[0]['run_id'] == 'batch/test'
    assert rows[1]['snapshot_id'] == first['snapshot_id']
    assert rows[2]['commands'] == value['payload']['commands']
    assert rows[3]['snapshot_id'] == snap['snapshot_id']
    assert rows[3]['joints'] == snap['joints']
    assert rows[3]['objects']['pen']['pose_world'][0] == 2.
    assert rows[3]['diagnostics']['status'] == 'unavailable'


def test_trace_keeps_unconfirmed_command_when_physics_fails(setup):
    controller, env = setup
    reset(controller, env)
    def fail(_):
        raise RuntimeError('injected physics failure')
    env.managed_step = fail
    value = batch(controller, 1)
    controller.submit(value)
    controller.process_one(env)
    rows = [json.loads(line) for line in controller.trace.path.read_text().splitlines()]
    assert [r['step_id'] for r in rows if r['event'] == 'state'] == [0]
    assert next(r for r in rows if r['event'] == 'command')['step_id'] == 1
    error = next(r for r in rows if r['event'] == 'execution_error')
    assert error['execution_uncertain'] and error['requested_step_id'] == 1
    assert rows[-1]['terminal']['reason'] == 'error'


def test_trace_write_failure_prevents_unlogged_physics(setup, monkeypatch):
    controller, env = setup
    reset(controller, env)
    original = controller.trace.append
    def fail(event, **data):
        if event == 'command':
            raise OSError('disk full')
        original(event, **data)
    monkeypatch.setattr(controller.trace, 'append', fail)
    value = batch(controller, 1)
    controller.submit(value)
    controller.process_one(env)
    assert controller.submit(value)['status'] == 'error'
    assert env.steps == 0


def test_success_truncates_chunk_and_new_episode_resets_history(setup, tmp_path):
    controller, env = setup
    reset(controller, env)
    env.pass_at = 1
    snap = complete(controller, env, batch(controller, 1))['snapshot']
    assert snap['terminal'] == {'done': True, 'reason': 'success'}
    assert controller.submit(batch(controller, 2))['status'] == 'error'
    controller.evaluator.completed_stages['obsolete'] = {'status': 'passed'}
    new = reset(controller, env, 2)
    assert controller.evaluator.steps == 0 and controller.evaluator.completed_stages == {}
    assert new['snapshot_id'] != snap['snapshot_id']
    assert env.resets == [42, 43]
    stale = batch(controller, 1)
    stale['request_id'] = 'late-step'
    assert controller.submit(stale)['error']['code'] == 'stale_identity'
    complete(controller, env, batch(controller, 1, episode=2))
    terminal = complete(controller, env, batch(controller, 2, episode=2))['snapshot']
    assert terminal['terminal']['reason'] == 'timeout'
    assert env.steps == 3
    summaries = list(tmp_path.glob('*/summary.json'))
    assert len(summaries) == 1
    assert re.fullmatch(r'measured_\d{8}_\d{6}_001', summaries[0].parent.name)
    summary = json.loads(summaries[0].read_text())
    assert summary['counts'] == {'success': 1, 'timeout': 1, 'aborted': 0, 'error': 0}
    assert len(list(summaries[0].parent.glob('episode-*.json'))) == 2
    report = json.loads(next(summaries[0].parent.glob('episode-000001.json')).read_text())
    assert report['seed'] == 42 and report['reset_layout']['pen']['pose_world'][0] == 2.


def test_empty_success_runs_to_budget_and_next_episode_without_passing(setup, tmp_path):
    original, env = setup
    resolved = copy.deepcopy(original.resolved)
    resolved['sections']['task']['success']['predicates'] = []
    controller = ManagedEvaluation(resolved)
    env.pass_at = 1  # Reaching the former goal must not manufacture success.
    for episode in (1, 2):
        first = reset(controller, env, episode)
        assert first['evaluation']['status'] == 'unknown'
        assert not first['terminal']['done']
        step = complete(controller, env, batch(controller, 1, episode=episode))['snapshot']
        assert not step['terminal']['done']
        terminal = complete(controller, env, batch(controller, 2, episode=episode))['snapshot']
        assert terminal['evaluation']['status'] == 'unknown'
        assert terminal['evaluation']['predicates'] == []
        assert terminal['terminal'] == {'done': True, 'reason': 'timeout'}
    summaries = list(tmp_path.glob('*/summary.json'))
    assert len(summaries) == 1
    assert re.fullmatch(r'measured_\d{8}_\d{6}_001', summaries[0].parent.name)
    summary = json.loads(summaries[0].read_text())
    assert summary['counts'] == {'success': 0, 'timeout': 2, 'aborted': 0, 'error': 0}
    assert all(item['evidence_status'] == 'unknown' for item in summary['episodes'])


@pytest.mark.parametrize('success', [{}, {'predicates': None}, {'predicates': False}])
def test_managed_success_must_be_an_explicit_list(setup, success):
    original, _ = setup
    resolved = copy.deepcopy(original.resolved)
    resolved['sections']['runtime']['simulation'] = {'dt': .01, 'frame_skip': 1}
    resolved['sections']['task'].update(initial_pose={'configured': True}, success=success)
    resolved['sections']['robot_placement'] = {}
    with pytest.raises(ValueError, match='explicit task success predicates list'):
        validate_managed_config(resolved, {})


@pytest.mark.parametrize('num_envs', [0, 2, 3, 5, 11, True, 10.0])
def test_managed_admission_rejects_unsupported_counts(num_envs):
    with pytest.raises(ValueError, match='managed num_envs'):
        validate_managed_config({}, {}, num_envs=num_envs)


@pytest.mark.parametrize('mutate', [
    lambda r: r['payload']['commands'].pop('arm'),
    lambda r: r['payload']['commands']['arm']['position'].append(0),
    lambda r: r['payload']['commands']['arm']['position'].__setitem__(0, float('nan')),
    lambda r: r['payload']['commands']['arm']['joint_names'].reverse(),
    lambda r: r['payload'].__setitem__('dt', .03),
    lambda r: r.__setitem__('config_fingerprint', 'wrong'),
    lambda r: r.__setitem__('step_id', 2),
])
def test_invalid_batches_never_touch_physics(setup, mutate):
    controller, env = setup
    reset(controller, env)
    value = batch(controller, 1)
    mutate(value)
    assert controller.submit(value)['status'] == 'error'
    assert not controller.process_one(env)
    assert env.steps == 0


def test_snapshot_is_cached_at_completed_identity(setup):
    controller, env = setup
    first = reset(controller, env)
    value = request(controller, 'snapshot')
    snap = complete(controller, env, value)['snapshot']
    assert snap == first and len(env.captures) == 1
    step = complete(controller, env, batch(controller, 1))['snapshot']
    capture = complete(controller, env, request(controller, 'snapshot', 1))['snapshot']
    assert capture['snapshot_id'] == step['snapshot_id']
    assert set(capture['images']) == {'cam_high', 'cam_left_wrist', 'cam_right_wrist'}
    assert env.steps == 1


def test_stop_cancels_queued_step_and_reports_aborted(setup):
    controller, env = setup
    reset(controller, env)
    value = batch(controller, 1)
    assert controller.submit(value)['status'] == 'accepted'
    complete(controller, env, request(controller, 'stop'))
    assert controller.submit(value)['error']['code'] == 'cancelled'
    assert env.steps == 0 and not env.lease and controller.phase == 'stopped'
    assert controller.records[0]['terminal']['reason'] == 'aborted'


def test_stop_during_physics_cannot_schedule_another_step(setup):
    controller, env = setup
    reset(controller, env)
    entered, release = threading.Event(), threading.Event()
    original = env.managed_step
    def blocking(commands):
        entered.set()
        assert release.wait(2)
        original(commands)
    env.managed_step = blocking
    value = batch(controller, 1)
    assert controller.submit(value)['status'] == 'accepted'
    worker = threading.Thread(target=controller.process_one, args=(env,))
    worker.start()
    assert entered.wait(2)
    stop = request(controller, 'stop')
    assert controller.submit(stop)['status'] == 'accepted'
    release.set()
    worker.join(2)
    assert not worker.is_alive()
    assert controller.submit(value)['result']['snapshot']['terminal']['reason'] == 'aborted'
    controller.process_one(env)
    assert controller.phase == 'stopped' and env.steps == 1


def test_execution_failure_latches_error_and_blocks_continuation(setup):
    controller, env = setup
    reset(controller, env)
    def fail(commands):
        raise RuntimeError('physics failure')
    env.managed_step = fail
    value = batch(controller, 1)
    controller.submit(value)
    controller.process_one(env)
    result = controller.submit(value)
    assert result['error']['execution_uncertain'] is True
    assert controller.phase == 'error'
    assert controller.records[0]['terminal']['reason'] == 'error'
    assert controller.submit(batch(controller, 2))['status'] == 'error'


def test_replay_and_eval_leases_are_exclusive(setup):
    controller, env = setup
    acquire = request(controller, 'replay', enabled=True)
    acquire['run_id'] = 'replay-owner'
    complete(controller, env, acquire)
    assert controller.phase == 'replay' and not env.lease
    assert controller.submit(request(controller, 'reset', seed=42))['error']['code'] == 'lease_conflict'
    release = request(controller, 'replay', enabled=False)
    release['request_id'] = 'replay-release'
    release['run_id'] = 'replay-owner'
    complete(controller, env, release)
    reset(controller, env)
    acquire['request_id'] = 'replay-again'
    acquire['run_id'] = 'replay-second'
    assert controller.submit(acquire)['error']['code'] == 'lease_conflict'


def test_strict_json_and_nonfinite_rejected(setup):
    controller, _ = setup
    for value in ('{"schema_version":1,"schema_version":1}', '{"n":NaN}', '[]'):
        assert json.loads(controller.submit_json(value))['status'] == 'error'


def test_stop_cancels_reset_before_it_reaches_main_thread(setup):
    controller, env = setup
    value = request(controller, 'reset', seed=42)
    assert controller.submit(value)['status'] == 'accepted'
    complete(controller, env, request(controller, 'stop'))
    assert controller.submit(value)['error']['code'] == 'cancelled'
    assert env.resets == [] and env.steps == 0


def test_reset_failure_does_not_reuse_previous_episode_evidence(setup):
    controller, env = setup
    reset(controller, env)
    env.pass_at = 1
    complete(controller, env, batch(controller, 1))
    def fail(seed):
        raise RuntimeError('reset failed')
    env.reset = fail
    value = request(controller, 'reset', episode=2, seed=43)
    controller.submit(value)
    controller.process_one(env)
    assert controller.submit(value)['error']['execution_uncertain']
    last = controller.records[-1]
    assert last['episode_id'] == 2 and last['reset_layout'] == {}
    assert last['evidence_status'] == 'unknown' and last['terminal']['reason'] == 'error'


def test_isaac_managed_step_calls_exactly_one_physics_step_then_feedback():
    import ast
    from pathlib import Path
    path = Path(__file__).parents[2] / 'src/astribot_envs/astribot_isaaclab_env.py'
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == 'AstribotIsaacLabEnv')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'managed_step')
    namespace = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
    calls = []
    env = SimpleNamespace(managed_evaluation=True, robot_joint_map={'arm': ['a', 'b']}, dt=.01,
        _apply_control=lambda: calls.append('apply'),
        sim=SimpleNamespace(is_playing=lambda: True, step=lambda **kw: calls.append(('physics', kw))),
        scene=SimpleNamespace(write_data_to_sim=lambda: calls.append('write'),
                              update=lambda **kw: calls.append(('update', kw))),
        managed_publish_feedback=lambda: calls.append('feedback'),
        _managed_video_tick=lambda: calls.append('video'))
    namespace['managed_step'](env, {'arm': {'position': [1., 2.], 'velocity': [.1, .2]}})
    assert calls == ['apply', 'write', ('physics', {'render': False}), ('update', {'dt': .01}), 'feedback', 'video']
    assert env.joint_position_command_all == [1., 2.]
    calls.clear()
    env.sim.is_playing = lambda: False
    with pytest.raises(RuntimeError, match='paused'):
        namespace['managed_step'](env, {'arm': {'position': [1., 2.], 'velocity': [.1, .2]}})
    assert calls == []


def test_managed_compensation_never_depends_on_fps():
    import ast
    from pathlib import Path
    path = Path(__file__).parents[2] / 'src/astribot_envs/astribot_base_env.py'
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef))
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'vel_compensation_ctrl')
    namespace = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
    for fps in (.1, 20., 100., 1000.):
        env = SimpleNamespace(managed_evaluation=True, real_time_fps=fps)
        assert namespace['vel_compensation_ctrl'](env, [1.], [10.], idx=0) == [1.]


@pytest.mark.parametrize('name', ['penholder', 'item_classification', 'press_button', 'fold_tshirt'])
def test_managed_launcher_preflight_is_cpu_only_and_keeps_budget(monkeypatch, name):
    import builtins
    from tests.unit.test_simulation_integrate import launcher
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.split('.')[0] in ('isaaclab', 'isaacsim', 'rclpy', 'gymnasium', 'omni'):
            raise AssertionError('unexpected runtime import')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    flags = ['--config', f'config/experiments/evaluation/{name}.json',
             '--managed-evaluation', '--check-config']
    data = launcher.main(flags)
    assert data['managed_evaluation'] and data['dt'] == .01 and data['frame_skip'] == 1
    with pytest.raises(ValueError, match='cameras'):
        launcher.main([*flags, '--no-cameras'])


@pytest.mark.parametrize('evaluation', [{'episodes': True}, {'episodes': 0}, {'seed': -1}, {'seed': True}, {'max_steps': 0}])
def test_new_evaluation_config_rejects_invalid_numbers(evaluation):
    from src.simulation_config.experiment_config import _validate_evaluation_runtime
    with pytest.raises(ValueError):
        _validate_evaluation_runtime({'evaluation': evaluation})


def test_factory_idle_loop_does_not_run_free_physics(setup):
    import ast
    from pathlib import Path
    import time
    controller, env = setup
    path = Path(__file__).parents[2] / 'src/astribot_envs/astribot_envs_factory.py'
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef))
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'managed_env_loop')
    namespace = {'time': time, 'ros_version': '2', 'rclpy': SimpleNamespace(ok=lambda: True)}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
    factory = SimpleNamespace(astribot_simu_env=SimpleNamespace(unwrapped=env),
                              managed_controller=controller, running=lambda: True,
                              stop_event=threading.Event())
    original = env.reset
    env.reset = lambda seed=None: original(seed)
    env.simulation_app = SimpleNamespace(is_running=lambda: True)
    env.multi_robot_ros_interface = SimpleNamespace(setup_evaluation_control=lambda owner: None)
    idle_steps = []
    def idle():
        idle_steps.append(env.steps)
        if len(idle_steps) == 1:
            assert controller.submit(batch(controller, 1))['status'] == 'accepted'
        elif len(idle_steps) == 3:
            assert controller.submit(request(controller, 'stop', 1))['status'] == 'accepted'
        elif len(idle_steps) == 4:
            factory.stop_event.set()
    env.managed_idle = idle
    assert controller.submit(request(controller, 'reset', seed=42))['status'] == 'accepted'
    namespace['managed_env_loop'](factory)
    assert idle_steps == [0, 1, 1, 1]
    assert env.resets == [None, 42]
    assert controller.records[0]['terminal']['reason'] == 'aborted'
    assert not env.lease


def test_ros_commands_are_blocked_only_during_eval_lease():
    import ast
    from pathlib import Path
    path = Path(__file__).parents[2] / 'src/simu_utils/robot_ros_interface.py'
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == 'RobotRosInterface')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'joint_command_callback')
    namespace = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
    interface = SimpleNamespace(managed_evaluation=True, dof=1, joint_position_command=[1.],
                                joint_torque_command=[0.], is_two_wheel_chassis=lambda: False)
    message = SimpleNamespace(mode=1, command=[2.])
    namespace['joint_command_callback'](interface, message)
    assert interface.joint_position_command == [1.]
    interface.managed_evaluation = False
    namespace['joint_command_callback'](interface, message)
    assert interface.joint_position_command == [2.]


def test_factory_clears_evaluator_history_after_legacy_ros_reset():
    import ast
    from pathlib import Path
    path = Path(__file__).parents[2] / 'src/astribot_envs/astribot_envs_factory.py'
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef))
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_evaluate_state')
    namespace = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
    calls = []
    env = SimpleNamespace(reset_generation=1)
    factory = SimpleNamespace(astribot_simu_env=SimpleNamespace(unwrapped=env),
        evaluator=SimpleNamespace(observe=lambda env, reset: calls.append(reset)), stop_event=threading.Event())
    namespace['_evaluate_state'](factory)
    namespace['_evaluate_state'](factory)
    env.reset_generation += 1
    namespace['_evaluate_state'](factory)
    assert calls == [True, False, True]


@pytest.mark.parametrize('operation', ['reset', 'step'])
def test_invalid_snapshot_cannot_be_reported_as_success(setup, operation):
    controller, env = setup
    if operation == 'step':
        reset(controller, env)
        env.pass_at = 1
        value = batch(controller, 1)
    else:
        env.evaluation_state = lambda: {'objects': {'pen': {
            'pose_world': [.5, .5, .5, 1., 0., 0., 0.], 'source': 'test'}}}
        value = request(controller, 'reset', seed=42)
    env.managed_snapshot = lambda capture_images: {'joints': {}, 'images': {}}
    assert controller.submit(value)['status'] == 'accepted'
    controller.process_one(env)
    assert controller.submit(value)['error']['execution_uncertain']
    assert controller.records[-1]['terminal']['reason'] == 'error'
    assert controller.phase == 'error'


def test_replay_lease_starts_with_measured_hold_and_clears_stale_reset():
    import ast
    from pathlib import Path
    path = Path(__file__).parents[2] / 'src/astribot_envs/astribot_isaaclab_env.py'
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == 'AstribotIsaacLabEnv')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'set_managed_lease')
    namespace = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
    interface = SimpleNamespace(joint_position_command=[99.], joint_velocity_command=[5.],
                                joint_torque_command=[2.], controller_mode=3)
    multi = SimpleNamespace(reset_flag=True, pose_tuple_list=['stale object reset'])
    env = SimpleNamespace(robot_dict={'arm': interface}, robot_joint_map={'arm': ['a']},
                          multi_robot_ros_interface=multi, get_joint_positions=lambda names: [.25])
    namespace['set_managed_lease'](env, False)
    assert interface.joint_position_command == [.25]
    assert interface.joint_velocity_command == interface.joint_torque_command == [0.]
    assert interface.controller_mode == 1 and not interface.managed_evaluation
    assert not multi.reset_flag and not multi.pose_tuple_list
    namespace['set_managed_lease'](env, True)
    assert env.managed_evaluation and multi.managed_evaluation and interface.managed_evaluation


def test_heartbeat_pins_config_and_cancelled_reset_retires_its_owner(setup):
    controller, env = setup
    heartbeat = {'schema_version': 1, 'op': 'heartbeat', 'request_id': 'heartbeat',
                 'config_fingerprint': controller.config_fingerprint}
    result = controller.submit(heartbeat)['result']
    assert result['alive'] and result['config_fingerprint'] == controller.config_fingerprint
    heartbeat['config_fingerprint'] = 'another-config'
    assert controller.submit(heartbeat)['error']['code'] == 'config_mismatch'
    first = request(controller, 'reset', seed=42)
    assert controller.submit(first)['status'] == 'accepted'
    complete(controller, env, request(controller, 'stop'))
    first['request_id'] = 'late-retry-under-new-id'
    assert controller.submit(first)['error']['code'] == 'stale_identity'
    assert env.resets == []


def test_report_failure_replaces_success_with_execution_error(setup, monkeypatch, tmp_path):
    from src.evaluation import managed
    controller, env = setup
    reset(controller, env)
    env.pass_at = 1
    original = managed._write_json
    failed = []
    def fail_summary_once(path, document):
        if path.name == 'summary.json' and not failed:
            failed.append(True)
            raise OSError('injected summary write failure')
        return original(path, document)
    monkeypatch.setattr(managed, '_write_json', fail_summary_once)
    value = batch(controller, 1)
    controller.submit(value)
    controller.process_one(env)
    assert controller.submit(value)['error']['execution_uncertain']
    assert controller.terminal == {'done': True, 'reason': 'error'}
    assert len(controller.records) == 1 and controller.records[0]['terminal']['reason'] == 'error'
    report = json.loads(next(tmp_path.glob('*/episode-000001.json')).read_text())
    summary = json.loads(next(tmp_path.glob('*/summary.json')).read_text())
    assert report['terminal']['reason'] == 'error' and 'report write failed' in report['error']
    assert summary['counts']['success'] == 0 and summary['counts']['error'] == 1


def test_released_replay_identity_is_retired_but_cached_receipt_is_safe(setup):
    controller, env = setup
    acquire = request(controller, 'replay', enabled=True)
    original = complete(controller, env, acquire)
    release = request(controller, 'replay', enabled=False)
    release['request_id'] = 'release-owner'
    complete(controller, env, release)
    assert controller.phase == 'idle'
    assert controller.submit(acquire)['result'] == original
    assert not controller.process_one(env) and controller.phase == 'idle'
    stale = copy.deepcopy(acquire)
    stale['request_id'] = 'late-acquire'
    assert controller.submit(stale)['error']['code'] == 'stale_identity'
    assert controller.phase == 'idle'


@pytest.mark.parametrize('old_owner', ['replay', 'evaluation'])
def test_retired_cleanup_cannot_change_new_eval_owner(setup, old_owner):
    controller, env = setup
    if old_owner == 'replay':
        acquire = request(controller, 'replay', enabled=True)
        complete(controller, env, acquire)
        cleanup = request(controller, 'replay', enabled=False)
        cleanup['request_id'] = 'first-release'
    else:
        reset(controller, env)
        cleanup = request(controller, 'stop')
    complete(controller, env, cleanup)
    current = request(controller, 'reset', seed=42)
    current['run_id'] = 'new-eval-owner'
    current['request_id'] = 'new-eval-reset'
    complete(controller, env, current)
    before, steps = controller.state(), env.steps
    late = copy.deepcopy(cleanup)
    late['request_id'] = 'late-cleanup-new-request-id'
    result = controller.submit(late)
    assert result['status'] == 'completed'
    assert result['result']['retired_run_id'] == cleanup['run_id']
    assert controller.state() == before and env.steps == steps and env.lease
    assert not controller.process_one(env)
    late['request_id'] = 'wrong-fingerprint-cleanup'
    late['config_fingerprint'] = 'another-config'
    assert controller.submit(late)['error']['code'] == 'config_mismatch'
    assert controller.state() == before


def _isaac_method(name):
    import ast
    from pathlib import Path
    import time
    path = Path(__file__).parents[2] / 'src/astribot_envs/astribot_isaaclab_env.py'
    cls = next(n for n in ast.parse(path.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == 'AstribotIsaacLabEnv')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = {'time': time}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def test_idle_never_renders_headless_and_gui_only_pumps_without_camera_updates():
    calls = []
    idle = _isaac_method('managed_idle')
    env = SimpleNamespace(render_mode='rgb_array', _managed_idle_deadline=0,
                          _managed_video_tick=lambda: None,
                          sim=SimpleNamespace(update_visualizers=lambda dt: calls.append(dt)))
    for _ in range(20):
        idle(env)
    assert calls == []
    env.render_mode = 'human'
    idle(env)
    idle(env)
    assert calls == [0.0]


def test_snapshot_reuses_model_jpegs_for_console_and_stops_on_error(monkeypatch):
    import base64
    import sys
    import cv2
    import numpy as np
    monkeypatch.setitem(sys.modules, 'std_msgs', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'std_msgs.msg', SimpleNamespace(Header=lambda **kw: kw))
    calls, published = [], {}
    names = ['head_rgbd', 'left_wrist_rgbd', 'right_wrist_rgbd']
    rgb = np.zeros((12, 16, 3), dtype=np.uint8)
    rgb[:, :, 0] = 230
    env = SimpleNamespace(robot_profile_data={'parts': []}, render_mode='rgb_array',
        camera_names=names, scene={name: SimpleNamespace(
            update=lambda *a, name=name, **kw: calls.append(('refresh', name, kw))) for name in names},
        sim=SimpleNamespace(render=lambda: calls.append('render'), get_physics_step_count=lambda: 0),
        reset_generation=0, _render_key=None, _rgb_cache={}, _jpeg_cache={}, _refreshed_cameras=set(),
        render_single_camera=lambda name, env_id: {'rgb_img': rgb},
        multi_robot_ros_interface=SimpleNamespace(get_timestamp=lambda: 1,
            publish_sdk_camera_jpeg=lambda name, payload, header: published.update({name: payload})))
    from types import MethodType
    for method in ('_render_managed_boundary', 'managed_rgb', '_managed_jpeg'):
        setattr(env, method, MethodType(_isaac_method(method), env))
    capture = _isaac_method('managed_snapshot')
    assert capture(env, capture_images=False)['images'] == {}
    assert not calls and not published
    result = capture(env, capture_images=True)
    assert calls[0] == 'render'
    assert [call[1] for call in calls[1:]] == names
    for name in names:
        payload = base64.b64decode(result['images'][name]['data_base64'])
        assert payload == published[name]
        decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded[0, 0, 2] > 220 and decoded[0, 0, 0] < 10
    assert capture(env, capture_images=True) == result
    assert calls.count('render') == 1
    published.clear()
    env.reset_generation += 1
    env.render_single_camera = lambda name, env_id: (_ for _ in ()).throw(RuntimeError('sensor failed'))
    with pytest.raises(RuntimeError, match='sensor failed'):
        capture(env, capture_images=True)
    assert calls[-1][:2] == ('refresh', names[0])
    assert not published

    # An unavailable image must report the camera and shape, never publish a
    # partial snapshot or try to repair the frame by advancing physics.
    for missing in names:
        env.reset_generation += 1
        env.render_single_camera = lambda name, env_id: {'rgb_img': (
            np.empty((0,), dtype=np.uint8) if name == missing else rgb)}
        with pytest.raises(RuntimeError, match=f'snapshot RGB unavailable: {missing}'):
            capture(env, capture_images=True)
        assert calls[-1][:2] == ('refresh', missing)
        assert not published


def _ros_camera_interface():
    import ast
    from pathlib import Path
    path = Path(__file__).parents[2] / 'src/simu_utils/robot_ros_interface.py'
    cls = next(n for n in ast.parse(path.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == 'MultiRobotRosInterface')
    namespace = {'Any': object, 'CompressedImage': SimpleNamespace, 'ros_version': None}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['MultiRobotRosInterface']()


def test_snapshot_jpeg_publication_respects_stream_switch_and_subscribers():
    interface = _ros_camera_interface()
    published = []
    publisher = SimpleNamespace(get_subscription_count=lambda: 1, publish=published.append)
    interface.camera_compressed_ros_pub = {'head': publisher}
    interface.sdk_camera_streaming = False
    interface.publish_sdk_camera_jpeg('head', b'jpeg', 'header')
    assert not published
    interface.sdk_camera_streaming = True
    publisher.get_subscription_count = lambda: 0
    interface.publish_sdk_camera_jpeg('head', b'jpeg', 'header')
    assert not published
    publisher.get_subscription_count = lambda: 1
    interface.publish_sdk_camera_jpeg('head', b'jpeg', 'header')
    assert published == [SimpleNamespace(header='header', format='jpeg', data=b'jpeg')]


def test_ten_env_snapshots_publish_each_slots_rgb_and_joints(monkeypatch):
    import base64
    import sys
    from unittest.mock import Mock
    import cv2
    import numpy as np
    import torch
    from tests.unit.test_isaaclab_gripper import load_env_class

    env = object.__new__(load_env_class(monkeypatch))
    monkeypatch.setattr(sys.modules['std_msgs.msg'], 'Header', SimpleNamespace)
    env.num_envs, env.camera_names = 10, list(CAMERAS)
    indices = torch.arange(env.num_envs)
    env.robot_profile_data = {'parts': [{'name': 'arm', 'feedback_joints': ['joint']}]}
    env.robot_joint_map, env.joint_name_to_index = {'arm': ['joint']}, {'joint': 0}
    env.robot = SimpleNamespace(data=SimpleNamespace(joint_pos=indices[:, None], joint_vel=-indices[:, None]))
    env._render_key, env._refreshed_cameras = None, set()
    env._rgb_cache, env._jpeg_cache, env._camera_distortions = {}, {}, {}
    env.sim = Mock()
    env.sim.get_physics_step_count.return_value = 1
    env.scene = {}
    for index, camera in enumerate(env.camera_names):
        pixels = (indices * 20 + index * 4).to(torch.uint8)
        rgb = pixels[:, None, None, None].expand(-1, 8, 8, 3)
        env.scene[camera] = SimpleNamespace(data=SimpleNamespace(output={'rgb': rgb}), update=Mock())

    interface = env.multi_robot_ros_interface = _ros_camera_interface()
    topics = {}
    def create_publisher(msg_type, topic, qos):
        publisher = Mock()
        publisher.get_subscription_count.return_value = 1
        topics[topic] = publisher
        return publisher
    interface.node = SimpleNamespace(create_publisher=create_publisher)
    interface.camera_qos, interface.env_camera_publishers = object(), {}
    interface.get_timestamp = lambda: 1
    interface.publish_sdk_camera_jpeg = Mock()
    interface.setup_env_camera_publishers(env.num_envs, env.camera_names)
    assert len(topics) == 30

    for i in range(10):
        identity = dict(run_id='test', wave_id=1, episode_id=i+1, env_id=i, step_id=1)
        snap = env.managed_snapshot(env_id=i, capture_images=True, identity=identity)
        assert snap['joints']['arm'] == dict(joint_names=['joint'], position=[i], velocity=[-i])
        for index, camera in enumerate(env.camera_names):
            payload = base64.b64decode(snap['images'][camera]['data_base64'])
            decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            assert decoded.shape == (8, 8) and np.all(decoded == i * 20 + index * 4)
            publisher = topics[f'/astribot_camera/env_{i}/{camera}/color_compress/compressed']
            publisher.publish.assert_called_once()
            message, = publisher.publish.call_args.args
            assert message.data == payload and json.loads(message.header.frame_id) == identity
            if i == 0:
                interface.publish_sdk_camera_jpeg.assert_any_call(camera, payload, message.header)
    assert interface.publish_sdk_camera_jpeg.call_count == 3
    env.sim.render.assert_called_once()


def test_run_dir_naming_uses_model_timestamp_sequence_and_preserves_atlas_id(setup, tmp_path):
    from src.evaluation.run_naming import extract_model_name

    assert extract_model_name('config/experiments/evaluation/cap_pen_fixed/pi05_sync-id/batch.json') == 'pi05_sync-id'
    assert extract_model_name('config/experiments/evaluation/fold_tshirt_fix.yaml') == 'fold_tshirt_fix'

    original, env = setup
    controller = ManagedEvaluation(
        original.resolved,
        experiment_path='config/experiments/evaluation/cap_pen_fixed/pi05_sync-id/batch.json',
    )
    # First run with an unsafe/arbitrary run_id gets a readable sequential directory name.
    first_reset = request(controller, 'reset', episode=1, seed=42)
    first_reset['run_id'] = '../../unsafe/run'
    complete(controller, env, first_reset)
    stop1 = request(controller, 'stop')
    stop1['run_id'] = '../../unsafe/run'
    complete(controller, env, stop1)
    first_dir = controller.run_dir_name
    assert re.fullmatch(r'pi05_sync-id_\d{8}_\d{6}_001', first_dir)
    assert (tmp_path / first_dir / 'summary.json').is_file()

    # Second run for the same task+model increments to 002.
    second_reset = request(controller, 'reset', episode=1, seed=42)
    second_reset['request_id'] = 'reset-run-2'
    second_reset['run_id'] = 'another-opaque-id'
    complete(controller, env, second_reset)
    stop2 = request(controller, 'stop')
    stop2['request_id'] = 'stop-run-2'
    stop2['run_id'] = 'another-opaque-id'
    complete(controller, env, stop2)
    second_dir = controller.run_dir_name
    assert re.fullmatch(r'pi05_sync-id_\d{8}_\d{6}_002', second_dir)
    assert (tmp_path / second_dir / 'summary.json').is_file()

    # A valid Atlas-formatted run_id is preserved verbatim without hashing.
    atlas_id = 'pi05_sync-id_20261126_173500_003'
    third_reset = request(controller, 'reset', episode=1, seed=42)
    third_reset['request_id'] = 'reset-run-3'
    third_reset['run_id'] = atlas_id
    complete(controller, env, third_reset)
    stop3 = request(controller, 'stop')
    stop3['request_id'] = 'stop-run-3'
    stop3['run_id'] = atlas_id
    complete(controller, env, stop3)
    assert controller.run_dir_name == atlas_id
    assert (tmp_path / atlas_id / 'summary.json').is_file()
    assert (tmp_path / atlas_id / 'episode-000001' / 'steps.jsonl').is_file()


def test_lumo3_run_id_routes_member_videos_and_traces_under_lumo3_policy_dir(tmp_path):
    from pathlib import Path
    from src.evaluation.managed_wave import ManagedWave
    from src.evaluation.run_naming import model_from_run_dir_name, resolve_member_output_root
    from src.simulation_config.experiment_config import resolve_experiment

    assert model_from_run_dir_name('lumo3_20261207_203000_001') == 'lumo3'
    assert model_from_run_dir_name('opaque-id') is None
    assert resolve_member_output_root(
        tmp_path / 'outputs/evaluation/wooden_seal_fixed/pi05_sync-id/00',
        run_dir_name='lumo3_20261207_203000_001',
        experiment_model='pi05_sync-id',
    ) == tmp_path / 'outputs/evaluation/wooden_seal_fixed/lumo3/00'
    assert resolve_member_output_root(
        tmp_path / 'outputs/evaluation/wooden_seal_fixed/pi05_sync-id/00',
        run_dir_name='pi05_sync-id_20261207_203000_001',
        experiment_model='pi05_sync-id',
    ) == tmp_path / 'outputs/evaluation/wooden_seal_fixed/pi05_sync-id/00'
    assert resolve_member_output_root(
        tmp_path / 'outputs/evaluation/wooden_seal_fixed/batch',
        run_dir_name='lumo3_20261207_203000_001',
        experiment_model='pi05_sync-id',
    ) == tmp_path / 'outputs/evaluation/wooden_seal_fixed/batch'

    repo_root = Path(__file__).resolve().parents[2]
    resolved = resolve_experiment(repo_root / 'config/experiments/evaluation/cap_pen_fixed/pi05_sync-id/batch.json')
    batch_root = tmp_path / 'outputs/evaluation/cap_pen_fixed/batch'
    resolved['sections']['output'] = {'root': str(batch_root)}
    for idx, member in enumerate(resolved['members']):
        member['sections']['output'] = {
            'root': str(tmp_path / f'outputs/evaluation/cap_pen_fixed/pi05_sync-id/{idx:02d}')
        }
    member0_root = tmp_path / 'outputs/evaluation/cap_pen_fixed/pi05_sync-id/00'

    controller = ManagedEvaluation(
        resolved,
        experiment_path='config/experiments/evaluation/cap_pen_fixed/pi05_sync-id/batch.json',
    )

    class FixedBatchEnv(Environment):
        def reset(self, seed, options=None):
            super().reset(seed)

    env = FixedBatchEnv()
    env.parts = controller.parts

    lumo3_id = 'lumo3_20261207_203000_001'
    reset_req = request(controller, 'reset', episode=1, seed=0)
    reset_req['request_id'] = 'lumo3-reset-1'
    reset_req['run_id'] = lumo3_id
    complete(controller, env, reset_req)
    stop_req = request(controller, 'stop')
    stop_req['request_id'] = 'lumo3-stop-1'
    stop_req['run_id'] = lumo3_id
    complete(controller, env, stop_req)

    assert controller.run_dir_name == lumo3_id
    assert (batch_root / lumo3_id / 'summary.json').is_file()
    lumo3_member = tmp_path / 'outputs/evaluation/cap_pen_fixed/lumo3/00' / lumo3_id
    assert (lumo3_member / 'episode-000001.json').is_file()
    assert (lumo3_member / 'episode-000001' / 'steps.jsonl').is_file()
    assert not (member0_root / lumo3_id).exists()

    # Verify pi05_sync-id runs still write under pi05_sync-id/00.
    pi05_id = 'pi05_sync-id_20261207_203100_001'
    reset_pi = request(controller, 'reset', episode=1, seed=0)
    reset_pi['request_id'] = 'pi05-reset-1'
    reset_pi['run_id'] = pi05_id
    complete(controller, env, reset_pi)
    stop_pi = request(controller, 'stop')
    stop_pi['request_id'] = 'pi05-stop-1'
    stop_pi['run_id'] = pi05_id
    complete(controller, env, stop_pi)
    assert (batch_root / pi05_id / 'summary.json').is_file()
    assert (member0_root / pi05_id / 'episode-000001' / 'steps.jsonl').is_file()

    # Verify ManagedWave template also routes member outputs under lumo3/00.
    wave = ManagedWave(
        resolved,
        num_envs=10,
        experiment_path='config/experiments/evaluation/cap_pen_fixed/pi05_sync-id/batch.json',
    )
    wave_run_id = 'lumo3_20261207_203200_002'
    allocated = wave._allocate_run_dir(wave_run_id)
    assert allocated == wave_run_id
    member = copy.copy(wave.template)
    member._begin_episode(wave_run_id, 1, 0, run_dir_name=allocated)
    assert member._output_root(member.evaluator.sections) == tmp_path / 'outputs/evaluation/cap_pen_fixed/lumo3/00'
    assert member._output_root(member.sections) == batch_root
