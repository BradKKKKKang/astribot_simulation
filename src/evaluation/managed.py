"""CPU-only queued, idempotent control of one externally scheduled episode.

ROS callbacks call submit(); only the simulation main thread calls process_one().
The evaluator remains three-valued. Terminal success is latched by this owner.
"""
from collections import OrderedDict
import copy
import json
import math
from pathlib import Path
import threading
import time

from . import SUPPORTED_MANAGED_NUM_ENVS
from .online import OnlineEvaluator
from .run_naming import allocate_run_dir_name, extract_model_name, resolve_member_output_root
from .trace import EpisodeTrace
from src.simulation_config import asset_catalog
from src.simulation_config.asset_catalog import DEFAULT_PHYSICS_PRESET, IPC_PRESETS
from src.simulation_config.experiment_config import fingerprint
from src.simulation_config.interactive_scene import (
    SceneRequestError, validate_poses, validate_randomization, validate_settle_steps,
)

CAMERAS = {'head_rgbd': 'cam_high', 'left_wrist_rgbd': 'cam_left_wrist',
           'right_wrist_rgbd': 'cam_right_wrist'}
IDENTITY = ('run_id', 'episode_id', 'step_id', 'config_fingerprint')
INTERACTIVE_SCENE_OPS = (
    'get_catalog', 'get_scene', 'set_object_poses', 'randomize_scene',
    'reset_robot', 'reset_scene', 'capture_state', 'restore_state',
)
SCENE_PAYLOAD_FIELDS = {
    'get_catalog': set(),
    'get_scene': {'capture_images'},
    'set_object_poses': {'poses', 'settle_steps', 'capture_images'},
    'randomize_scene': {'seed', 'objects', 'surface', 'min_separation', 'yaw_range_degrees', 'capture_images'},
    'reset_robot': {'interactive_eval', 'capture_images', 'settle_steps'},
    'reset_scene': {'interactive_eval', 'layout', 'capture_images'},
    'capture_state': {'state_path', 'capture_images'},
    'restore_state': {'state_path', 'zero_velocities', 'evaluator_state', 'target_step_id',
                      'interactive_eval', 'capture_images'},
}


class ProtocolError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _supports_parallel_object(obj, preset):
    body_type = obj['asset']['physics']['body_type']
    if obj['asset'].get('preset') != preset:
        return False
    if body_type in ('static', 'kinematic', 'dynamic', 'articulation'):
        return True
    return body_type in ('cloth', 'deformable') and preset in ('newton', 'newton_vbd')


def validate_managed_config(resolved, data, *, num_envs=1):
    if type(num_envs) is not int or num_envs not in SUPPORTED_MANAGED_NUM_ENVS:
        raise ValueError(f'managed num_envs must be one of {SUPPORTED_MANAGED_NUM_ENVS}')
    preset = data.get('physics_preset', DEFAULT_PHYSICS_PRESET)
    if num_envs > 1 and preset in IPC_PRESETS:
        raise ValueError(f'parallel managed evaluation is unavailable for {preset}')
    if num_envs > 1 and any(not _supports_parallel_object(obj, preset) for obj in data['scene_objects']):
        raise ValueError('parallel managed evaluation requires rigid bodies or Newton VBD cloth/deformable bodies with matching presets')
    data['num_envs'] = num_envs
    runtime = resolved['sections'].get('runtime', {})
    evaluation = runtime.get('evaluation', {})
    if set(evaluation) != {'episodes', 'max_steps', 'seed'}:
        raise ValueError('managed evaluation requires explicit episodes, max_steps and seed')
    if runtime.get('simulation', {}).get('dt') != .01 or runtime.get('simulation', {}).get('frame_skip') != 1:
        raise ValueError('managed evaluation requires explicit runtime.simulation dt=0.01, frame_skip=1')
    if runtime['simulation'].get('decimation', 1) != 1:
        raise ValueError('managed evaluation requires decimation=1 when specified')
    task = resolved['sections']['task']
    if not task.get('initial_pose') or 'robot_placement' not in resolved['sections']:
        raise ValueError('managed evaluation requires task.initial_pose and robot_placement')
    # An explicit empty list runs to the budget with unknown task evidence.
    if not task.get('motion_test', False) and not isinstance(task.get('success', {}).get('predicates'), list):
        raise ValueError('managed evaluation requires an explicit task success predicates list')
    if set(data.get('camera_names', [])) != set(CAMERAS):
        raise ValueError('managed evaluation requires head and both wrist cameras')
    if data['simulator_type'] != 'IsaacLab':
        raise ValueError('managed evaluation supports IsaacLab only')
    data['managed_evaluation'] = True
    data['decimation'] = 1
    return data


def _fixed_reset_options(member):
    from src.simulation_config.scene_profile import build_experiment_simulation_config
    config = build_experiment_simulation_config(member)
    objects = {
        obj['name']: {
            'pose_world': obj['pose_world'],
            **({'initial_nodal_state': obj['initial_nodal_state']} if 'initial_nodal_state' in obj else {}),
        }
        for obj in config['scene_objects']
        if obj['asset']['physics']['body_type'] != 'static'
    }
    return {'fixed_layout': {'joints': config['robot_profile']['initial_joint_positions'], 'objects': objects}}


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate request field: ' + key)
        result[key] = value
    return result


def _write_json(path, value):
    import os
    import tempfile
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


class ManagedEvaluation:
    """Single simulation owner; Atlas alone chooses the next episode."""

    num_envs = 1
    version = 1
    identity_fields = IDENTITY

    def __init__(self, resolved, *, experiment_path=None):
        self.resolved = copy.deepcopy(resolved)
        self.experiment_path = experiment_path
        self.model_name = extract_model_name(experiment_path, resolved=self.resolved)
        self.run_dir_name = None
        self.sections = self.resolved['sections']
        self.config_fingerprint = fingerprint(self.sections)
        self.evaluation = copy.deepcopy(self.sections['runtime']['evaluation'])
        self.members = self.resolved.get('members', [])
        self.launch_directory = Path.cwd()
        self.reset_options = [_fixed_reset_options(member) for member in self.members]
        if self.members:
            self.evaluation['layouts'] = self.sections['layouts']
        self.layout = None
        self.parts = {part['name']: {'joint_names': part['feedback_joints'],
                                   'dof': len(part['feedback_joints']),
                                   'position_unit': 'percent' if 'gripper' in part['name'] else 'rad'}
                      for part in self.sections['robot']['parts'] if 'chassis' not in part['name']}
        self.parts['astribot_chassis'] = {
            'joint_names': ['astribot_chassis_x', 'astribot_chassis_y', 'astribot_chassis_z_rot'],
            'dof': 3, 'position_unit': 'm,m,rad'}
        self.command_parts = {name: value for name, value in self.parts.items() if name != 'astribot_chassis'}
        self.evaluator = OnlineEvaluator(resolved)
        self.lock = threading.RLock()
        self.pending = None
        self.executing = None
        self.signatures = {}
        self.responses = OrderedDict()
        self.run_id = None
        self.retired_runs = set()
        self.episode_id = 0
        self.step_id = 0
        self.phase = 'idle'
        self.snapshot = None
        self._scene_revision = 0
        self.terminal = {'done': False, 'reason': None}
        self.records = []
        self.started = None
        self.seed = None
        self.reset_layout = {}
        self.stop_requested = False
        self.stop_reason = 'aborted'
        self.wake = threading.Event()
        self.trace = None
        self.demo = None

    def state(self):
        return {'run_id': self.run_id, 'episode_id': self.episode_id,
                'step_id': self.step_id, 'phase': self.phase}

    def response(self, request_id, status, **fields):
        return {'schema_version': self.version, 'request_id': request_id, 'status': status, **fields}

    def _error(self, request_id, code, message, uncertain=False):
        return self.response(request_id, 'error', error={'code': code, 'message': message,
                                                       'execution_uncertain': uncertain})

    def _cache(self, request_id, response):
        self.responses[request_id] = response
        self.responses.move_to_end(request_id)
        while len(self.responses) > 128:
            self.responses.popitem(last=False)
        return copy.deepcopy(response)

    def submit_json(self, raw):
        try:
            request = json.loads(raw, object_pairs_hook=_pairs,
                                 parse_constant=lambda value: (_ for _ in ()).throw(ValueError('nonfinite JSON')))
        except (ValueError, TypeError):
            return json.dumps(self._error(None, 'invalid_request', 'request must be strict finite JSON'))
        return json.dumps(self.submit(request), ensure_ascii=False, allow_nan=False)

    def submit(self, request):
        request_id = request.get('request_id') if isinstance(request, dict) else None
        try:
            if not isinstance(request, dict) or set(request) - {'schema_version', 'op', 'request_id', 'payload', *self.identity_fields}:
                raise ProtocolError('invalid_request', 'unknown request fields')
            version = request.get('schema_version')
            probe = request.get('op') == 'describe' and version == 1
            if type(version) is not int or (version != self.version and not probe):
                raise ProtocolError('invalid_request', f'operation requires schema_version {self.version}')
            if not isinstance(request_id, str) or not 1 <= len(request_id) <= 256:
                raise ProtocolError('invalid_request', 'request_id must be a nonempty string up to 256 characters')
            signature = fingerprint(request)
            with self.lock:
                if request_id in self.signatures:
                    if self.signatures[request_id] != signature:
                        raise ProtocolError('request_conflict', 'request_id was used with different content')
                    if request_id not in self.responses:
                        raise ProtocolError('expired_request', 'completed request is outside the receipt cache; it will not execute again')
                    return copy.deepcopy(self.responses[request_id])
                op = request.get('op')
                if op not in ('describe', 'heartbeat', 'reset', 'step', 'snapshot', 'stop', 'replay', *INTERACTIVE_SCENE_OPS):
                    raise ProtocolError('invalid_request', 'unsupported operation')
                if op in ('describe', 'heartbeat'):
                    if (op == 'heartbeat' and 'config_fingerprint' in request
                            and request['config_fingerprint'] != self.config_fingerprint):
                        raise ProtocolError('config_mismatch', 'configuration fingerprint differs')
                    result = {'state': self.state(), 'alive': True, 'monotonic_s': time.monotonic(),
                              'config_fingerprint': self.config_fingerprint}
                    if op == 'describe':
                        result.update(config_fingerprint=self.config_fingerprint, managed=True, dt=.01, frame_skip=1,
                                      num_envs=self.num_envs, managed_rpc_versions=[self.version],
                                      interactive_scene_ops=list(INTERACTIVE_SCENE_OPS) if self.num_envs == 1 else [],
                                      reset_layout_supported=self.num_envs == 1,
                                      evaluation=self.evaluation, parts=self.parts,
                                      task={**{k: self.sections['task'].get(k, '') for k in ('name', 'instruction')},
                                            'success_configured': bool(self.sections['task'].get('success', {}).get('predicates')),
                                            'motion_test': self.sections['task'].get('motion_test', False)})
                    return {**self.response(request_id, 'completed', result=copy.deepcopy(result)),
                            'schema_version': version}
                if op in INTERACTIVE_SCENE_OPS:
                    self._validate_operation(request)
                    self._validate_identity(request)
                    if op == 'get_catalog':
                        try:
                            catalog = asset_catalog.catalog_summary()
                        except FileNotFoundError:
                            catalog = {'assets': {}, 'robot_web_glb': None, 'usd_root': None}
                        return self.response(request_id, 'completed', result=catalog)
                else:
                    self._validate_identity(request)
                    if self._retired_cleanup(request):
                        self.signatures[request_id] = signature
                        return self._cache(request_id, self.response(request_id, 'completed',
                                           result={'state': self.state(), 'retired_run_id': request['run_id']}))
                    self._validate_operation(request)
                if op == 'stop':
                    self.stop_requested = True
                    self.stop_reason = request.get('payload', {}).get('reason', 'aborted')
                    if self.pending is not None:
                        cancelled = self.pending
                        self._cache(cancelled['request_id'], self._error(cancelled['request_id'], 'cancelled', 'cancelled by stop'))
                        self.pending = None
                elif self.pending is not None or self.executing is not None:
                    raise ProtocolError('busy', 'another operation is pending')
                self.signatures[request_id] = signature
                self.pending = copy.deepcopy(request)
                self.wake.set()
                return self._cache(request_id, self.response(request_id, 'accepted'))
        except (TypeError, ValueError, OverflowError) as error:
            return self._error(request_id, getattr(error, 'code', 'invalid_request'), str(error))

    def _validate_identity(self, request):
        if request['op'] in INTERACTIVE_SCENE_OPS:
            if request['op'] != 'get_catalog' or 'config_fingerprint' in request:
                if request.get('config_fingerprint') != self.config_fingerprint:
                    raise ProtocolError('stale_identity', 'configuration fingerprint differs')
            if request['op'] == 'get_catalog':
                return
            for field in ('run_id', 'episode_id', 'step_id'):
                supplied, current = request.get(field), getattr(self, field)
                if supplied is not None and (type(supplied) is not type(current) or supplied != current):
                    raise ProtocolError('stale_identity', f'{field} differs from the current boundary')
            if request.get('payload', {}).get('interactive_eval') and request.get('run_id') != self.run_id:
                raise ProtocolError('stale_identity', 'interactive reset requires the active run_id')
            return
        if any(field not in request for field in IDENTITY):
            raise ProtocolError('invalid_identity', 'complete run/episode/step/config identity is required')
        if request['config_fingerprint'] != self.config_fingerprint:
            raise ProtocolError('config_mismatch', 'configuration fingerprint differs')
        if not isinstance(request['run_id'], str) or not 1 <= len(request['run_id']) <= 256:
            raise ProtocolError('invalid_identity', 'run_id must be a nonempty string up to 256 characters')
        if type(request['episode_id']) is not int or request['episode_id'] < 1:
            raise ProtocolError('invalid_identity', 'episode_id must start at 1')
        if type(request['step_id']) is not int or request['step_id'] < 0:
            raise ProtocolError('invalid_identity', 'step_id must be nonnegative')

    def _retired_cleanup(self, request):
        """A lost cleanup receipt is recoverable without touching a newer owner."""
        if request['run_id'] not in self.retired_runs:
            return False
        op, payload = request['op'], request.get('payload', {})
        if not isinstance(payload, dict):
            raise ProtocolError('invalid_request', 'payload must be an object')
        if op == 'stop':
            if set(payload) - {'reason'} or payload.get('reason', 'aborted') not in ('aborted', 'error'):
                raise ProtocolError('invalid_request', 'stop reason must be aborted or error')
            return True
        if op == 'replay' and payload.get('enabled') is False:
            if set(payload) != {'enabled'} or request['episode_id'] != 1 or request['step_id'] != 0:
                raise ProtocolError('invalid_identity', 'replay release requires episode_id=1 and step_id=0')
            return True
        return False

    def _validate_operation(self, request):
        op = request['op']
        payload = request.get('payload', {})
        if not isinstance(payload, dict):
            raise ProtocolError('invalid_request', 'payload must be an object')
        if op in INTERACTIVE_SCENE_OPS:
            if set(payload) - SCENE_PAYLOAD_FIELDS[op]:
                raise ProtocolError('invalid_request', f'unknown {op} payload field')
            for key in ('interactive_eval', 'capture_images'):
                if key in payload and type(payload[key]) is not bool:
                    raise ProtocolError('invalid_request', f'{key} must be boolean')
            if op == 'get_catalog':
                return
            if self.phase == 'replay':
                raise ProtocolError('lease_conflict', 'replay owns simulation control')
            phases = ('ready', 'terminal') if payload.get('interactive_eval') else ('idle', 'stopped', 'ready', 'terminal')
            if self.phase not in phases:
                raise ProtocolError('invalid_state', f'{op} unavailable in phase {self.phase}')
            if op == 'set_object_poses':
                validate_poses(payload.get('poses'))
                validate_settle_steps(payload.get('settle_steps', 0))
            elif op == 'reset_robot' and 'settle_steps' in payload:
                validate_settle_steps(payload['settle_steps'])
            elif op == 'reset_scene' and payload.get('layout') is not None:
                validate_poses(payload['layout'], placements=False)
            elif op == 'randomize_scene':
                validate_randomization(**{k: v for k, v in payload.items() if k != 'capture_images'})
            elif op in ('capture_state', 'restore_state'):
                state_path = payload.get('state_path')
                if (not isinstance(state_path, str) or not state_path
                        or not state_path.endswith('.npz') or not Path(state_path).is_absolute()
                        or '..' in Path(state_path).parts):
                    raise ProtocolError('invalid_request', 'state_path must be an absolute normalized .npz path')
                if op == 'restore_state':
                    if 'zero_velocities' in payload and type(payload['zero_velocities']) is not bool:
                        raise ProtocolError('invalid_request', 'zero_velocities must be boolean')
                    if 'target_step_id' in payload and payload['target_step_id'] is not None:
                        if type(payload['target_step_id']) is not int or payload['target_step_id'] < 0:
                            raise ProtocolError('invalid_request', 'target_step_id must be a nonnegative integer')
                    if 'evaluator_state' in payload and payload['evaluator_state'] is not None:
                        ev = payload['evaluator_state']
                        if not isinstance(ev, dict) or set(ev) - {'steps', 'events', 'completed_stages'}:
                            raise ProtocolError('invalid_request', 'evaluator_state has invalid fields')
            return
        if op == 'replay':
            if request['episode_id'] != 1 or request['step_id'] != 0:
                raise ProtocolError('invalid_identity', 'replay lease requires episode_id=1 and step_id=0')
            if set(payload) != {'enabled'} or type(payload['enabled']) is not bool:
                raise ProtocolError('invalid_request', 'replay payload requires boolean enabled')
            if payload['enabled'] and request['run_id'] in self.retired_runs:
                raise ProtocolError('stale_identity', 'released run_id cannot acquire a new lease')
            if payload['enabled'] and self.phase not in ('idle', 'stopped'):
                raise ProtocolError('lease_conflict', 'evaluation must stop before replay acquires control')
            if not payload['enabled'] and (self.phase != 'replay' or request['run_id'] != self.run_id):
                raise ProtocolError('lease_conflict', 'only the replay owner can release control')
            return
        if self.phase == 'replay':
            raise ProtocolError('lease_conflict', 'replay owns simulation control')
        if op == 'reset':
            if self.phase == 'error':
                raise ProtocolError('execution_error', 'stop the faulted run before resetting')
            new_run = request['run_id'] != self.run_id or self.phase in ('idle', 'stopped')
            if new_run:
                if self.phase not in ('idle', 'stopped') or request['episode_id'] != 1 or request['run_id'] in self.retired_runs:
                    raise ProtocolError('stale_identity', 'new run requires idle/stopped phase and episode 1 with a fresh run_id')
            elif self.phase != 'terminal' or request['episode_id'] != self.episode_id + 1:
                raise ProtocolError('stale_identity', 'reset must follow the terminal episode')
            if request['episode_id'] > self.evaluation['episodes'] or request['step_id'] != 0:
                raise ProtocolError('invalid_identity', 'reset exceeds episode budget or has nonzero step_id')
            index = request['episode_id'] - 1
            expected = self.evaluation['layouts'][index]['seed'] if self.members else self.evaluation['seed'] + index
            allowed_reset_fields = {'seed', 'layout'} if self.num_envs == 1 else {'seed'}
            if ('seed' not in payload or set(payload) - allowed_reset_fields
                    or type(payload['seed']) is not int or payload['seed'] != expected):
                raise ProtocolError('invalid_seed', 'reset seed differs from the configured episode seed')
            if payload.get('layout') is not None:
                validate_poses(payload['layout'], placements=False)
            return
        cancelling_reset = (op == 'stop' and self.pending is not None and self.pending['op'] == 'reset'
                            and all(request[key] == self.pending[key] for key in IDENTITY))
        if not cancelling_reset and (request['run_id'] != self.run_id or request['episode_id'] != self.episode_id):
            raise ProtocolError('stale_identity', 'request belongs to another run or episode')
        if op == 'step':
            if self.phase != 'ready' or self.stop_requested or request['step_id'] != self.step_id + 1:
                raise ProtocolError('stale_step', 'step must follow the last completed step in a ready episode')
            if set(payload) != {'dt', 'commands', 'capture_images'} or type(payload['dt']) not in (int, float) or payload['dt'] != .01:
                raise ProtocolError('invalid_batch', 'step requires dt=0.01, commands and capture_images')
            if type(payload['capture_images']) is not bool:
                raise ProtocolError('invalid_batch', 'capture_images must be boolean')
            self._validate_commands(payload['commands'])
        elif op == 'snapshot':
            if (payload or request['step_id'] != self.step_id or self.phase not in ('ready', 'terminal')
                    or (self.snapshot is None and not self._scene_revision)):
                raise ProtocolError('stale_identity', 'snapshot must refer to the current completed step')
        elif op == 'stop':
            if set(payload) - {'reason'} or payload.get('reason', 'aborted') not in ('aborted', 'error'):
                raise ProtocolError('invalid_request', 'stop reason must be aborted or error')
            if not cancelling_reset and request['step_id'] not in (self.step_id, self.step_id + 1):
                raise ProtocolError('stale_identity', 'stop step must be current or in flight')

    def _validate_commands(self, commands):
        if not isinstance(commands, dict) or set(commands) != set(self.command_parts):
            raise ProtocolError('invalid_batch', 'commands must contain every non-chassis part exactly once')
        for part, expected in self.command_parts.items():
            value = commands[part]
            if not isinstance(value, dict) or set(value) != {'joint_names', 'position', 'velocity'} or value['joint_names'] != expected['joint_names']:
                raise ProtocolError('invalid_batch', 'joint names/order differ for ' + part)
            for key in ('position', 'velocity'):
                vector = value[key]
                if not isinstance(vector, list) or len(vector) != expected['dof'] or not all(type(x) in (int, float) and math.isfinite(x) for x in vector):
                    raise ProtocolError('invalid_batch', 'nonfinite or incomplete ' + key + ' for ' + part)
            if expected['position_unit'] == 'percent' and not all(0 <= x <= 100 for x in value['position']):
                raise ProtocolError('invalid_batch', 'gripper position must be 0..100 percent')

    def process_one(self, env):
        """Run at most one operation; called only from the simulation main thread."""
        with self.lock:
            if self.pending is None:
                self.wake.clear()
                return False
            request, self.pending = self.pending, None
            self.executing = request
        request_id, op = request['request_id'], request['op']
        try:
            result = self._execute(request, env)
            response = self.response(request_id, 'completed', result=result)
        except SceneRequestError as error:
            response = self._error(request_id, 'invalid_request', str(error))
        except Exception as error:
            try:
                self._execution_failed(request, error)
            except Exception as report_error:
                error = RuntimeError(f'{error}; report failed: {report_error}')
            self.phase = 'error'
            response = self._error(request_id, 'execution_error', str(error), True)
        with self.lock:
            self.executing = None
            self._cache(request_id, response)
        return True

    def _execution_failed(self, request, error):
        try:
            if self.trace:
                self.trace.append('execution_error', request_id=request['request_id'], op=request['op'],
                                  requested_step_id=request.get('step_id'), completed_step_id=self.step_id,
                                  message=str(error), execution_uncertain=True)
        finally:
            with self.lock:
                self.phase = 'error'
                if self.started is not None and not self.terminal['done']:
                    self._finish('error', str(error))

    def _execute(self, request, env):
        op, request_id = request['op'], request['request_id']
        if op in INTERACTIVE_SCENE_OPS:
            return self._execute_scene(request, env)
        if op == 'reset':
            self._begin_episode(request['run_id'], request['episode_id'], request['payload']['seed'])
            env.set_managed_lease(True)
            layout = request['payload'].get('layout')
            if layout is not None:
                options = copy.deepcopy(self.reset_options[self.episode_id - 1]) if self.members else {}
                options['layout'] = layout
                env.reset(seed=self.seed, options=options)
            elif self.members:
                env.reset(seed=self.seed, options=self.reset_options[self.episode_id - 1])
            else:
                env.reset(seed=self.seed)
            self._start_trace(env)
            if self.sections['task'].get('motion_test') and hasattr(env, 'managed_video_start'):
                env.managed_video_start()
            env.managed_publish_feedback()
            self.evaluator.observe(env, reset=True)
            self.reset_layout = copy.deepcopy(self.evaluator.observations.get('objects', {}))
            with self.lock:
                self.phase = 'ready'
            result = {'snapshot': self._complete_boundary(env, True)}
        elif op == 'step':
            if self.trace:
                self.trace.append('command', request_id=request_id, step_id=request['step_id'],
                                  sim_time_s=request['step_id'] * .01,
                                  commands=request['payload']['commands'])
            env.managed_step(request['payload']['commands'])
            with self.lock:
                self.step_id = request['step_id']
            self.evaluator.observe(env)
            result = {'snapshot': self._complete_boundary(env, request['payload']['capture_images'])}
        elif op == 'snapshot':
            result = {'snapshot': self._snapshot(env, True, edited=self.snapshot is None)}
        elif op == 'stop':
            if hasattr(env, 'managed_video_stop'):
                env.managed_video_stop()
            with self.lock:
                if not self.terminal['done'] and self.started is not None:
                    self._finish(request.get('payload', {}).get('reason', 'aborted'))
                self.phase = 'stopped'
                self.retired_runs.add(request['run_id'])
                self.stop_requested = False
            env.set_managed_lease(False)
            result = {'state': self.state(), 'terminal': copy.deepcopy(self.terminal)}
        else:  # Explicit Replay lease; the factory controls continuous steps.
            enabled = request['payload']['enabled']
            env.set_managed_lease(False)
            with self.lock:
                if not enabled:
                    self.retired_runs.add(request['run_id'])
                self.phase = 'replay' if enabled else 'idle'
                self.run_id = request['run_id'] if enabled else None
                self.episode_id, self.step_id = request['episode_id'], 0
            result = {'state': self.state()}
        return result

    def _scene_summary(self):
        scene = self.evaluator.sections['scene']
        objects = {}
        for name, obj in scene.get('objects', {}).items():
            asset = obj.get('asset', {})
            objects[name] = {k: copy.deepcopy(obj[k]) for k in ('label', 'roles', 'placement') if k in obj}
            objects[name].update(asset_id=asset.get('name'), body_type=asset.get('physics', {}).get('body_type'),
                                 kind=asset.get('kind'), scale=list(obj.get('scale', (1., 1., 1.))),
                                 surfaces=copy.deepcopy(asset.get('surfaces', {})))
        return {'objects': objects, 'frames': copy.deepcopy(scene.get('frames', {}))}

    def _execute_scene(self, request, env):
        op, payload = request['op'], request.get('payload', {})
        capture_images = payload.get('capture_images', True)
        result = {'config_fingerprint': self.config_fingerprint, 'phase': self.phase}
        if op == 'get_scene':
            result['scene_state'] = (env.scene_state() if hasattr(env, 'scene_state') else
                                     {'objects': env.evaluation_state().get('objects', {}), 'robot_bodies': {}})
            result['scene_spec'] = self._scene_summary()
        elif op == 'capture_state':
            if not hasattr(env, 'capture_full_state'):
                raise SceneRequestError('environment does not support capture_state')
            result['scene_state'] = env.capture_full_state(payload['state_path'])
            result['state_path'] = payload['state_path']
            result['episode_id'] = self.episode_id
            result['step_id'] = self.step_id
            result['sim_time_s'] = self.step_id * .01
            result['evaluator_state'] = (
                self.evaluator.export_state() if hasattr(self.evaluator, 'export_state') else None
            )
            result['reset_layout'] = copy.deepcopy(self.reset_layout)
        elif op == 'restore_state':
            if not hasattr(env, 'restore_full_state'):
                raise SceneRequestError('environment does not support restore_state')
            result['scene_state'] = env.restore_full_state(
                payload['state_path'], zero_velocities=payload.get('zero_velocities', True)
            )
            self._scene_revision += 1
            self.snapshot = None
            if payload.get('interactive_eval'):
                return self._restore_interactive_episode(
                    env,
                    target_step_id=payload.get('target_step_id'),
                    evaluator_state=payload.get('evaluator_state'),
                )
            if self.phase == 'ready':
                ev_state = payload.get('evaluator_state')
                if ev_state is not None and hasattr(self.evaluator, 'restore_state'):
                    self.evaluator.restore_state(ev_state, env)
                else:
                    self.evaluator.observe(env)
        else:
            hook = {'set_object_poses': 'set_scene_object_poses', 'randomize_scene': 'randomize_scene_objects',
                    'reset_robot': 'reset_robot_only', 'reset_scene': 'reset_scene_and_robot'}[op]
            if not hasattr(env, hook):
                raise SceneRequestError(f'environment does not support {op}')
            if op == 'set_object_poses':
                result['scene_state'] = env.set_scene_object_poses(payload['poses'], settle_steps=payload.get('settle_steps', 0))
            elif op == 'randomize_scene':
                result.update(env.randomize_scene_objects(**{k: v for k, v in payload.items() if k != 'capture_images'}))
            elif op == 'reset_scene':
                result['scene_state'] = env.reset_scene_and_robot(layout=payload.get('layout'))
            else:
                settle = payload.get('settle_steps', 0)
                result['scene_state'] = env.reset_robot_only(settle_steps=settle) if settle else env.reset_robot_only()
            self._scene_revision += 1
            self.snapshot = None
            if payload.get('interactive_eval'):
                return self._restart_interactive_episode(op, env)
            if self.phase == 'ready':
                self.evaluator.observe(env)
        reset_op = op in ('reset_robot', 'reset_scene', 'capture_state', 'restore_state')
        capture = env.managed_snapshot(capture_images=capture_images) if capture_images or reset_op else {}
        if op == 'get_scene' or reset_op:
            result['joints'] = capture.get('joints')
        result['images'] = {CAMERAS[k]: v for k, v in capture.get('images', {}).items()}
        return result

    def _restore_interactive_episode(self, env, *, target_step_id=None, evaluator_state=None):
        restored_step = self.step_id if target_step_id is None else int(target_step_id)
        if self.trace:
            self.trace.append('interactive_restore', previous_step_id=self.step_id,
                              restored_step_id=restored_step, scene_revision=self._scene_revision)
        if evaluator_state is not None and hasattr(self.evaluator, 'restore_state'):
            self.evaluator.restore_state(evaluator_state, env)
        else:
            self.evaluator.observe(env, reset=True)
        with self.lock:
            self.step_id, self.phase = restored_step, 'ready'
            self.terminal = {'done': False, 'reason': None}
            self.stop_requested, self.stop_reason = False, None
            self.records[:] = [r for r in self.records if r['episode_id'] != self.episode_id]
        return {'snapshot': self._complete_boundary(env, images=True, interactive_reset=True)}

    def _restart_interactive_episode(self, op, env):
        if self.trace:
            self.trace.append('interactive_reset', op=op, previous_step_id=self.step_id,
                              scene_revision=self._scene_revision)
        if self.demo is not None:
            from .demo import EpisodeDemo
            self.demo.finish()
            directory = self.trace.directory / f'interactive-reset-{self._scene_revision}'
            directory.mkdir()
            self.demo = EpisodeDemo(directory)
        self.evaluator.observe(env, reset=True)
        self.reset_layout = copy.deepcopy(self.evaluator.observations.get('objects', {}))
        with self.lock:
            self.step_id, self.phase = 0, 'ready'
            self.terminal = {'done': False, 'reason': None}
            self.stop_requested, self.stop_reason = False, None
            self.started = time.monotonic()
            self.records[:] = [r for r in self.records if r['episode_id'] != self.episode_id]
        return {'snapshot': self._complete_boundary(env, images=True, interactive_reset=True)}

    _UNSET = object()

    def _output_root(self, sections, *, run_dir_name=_UNSET):
        root = sections.get('output', {}).get('root')
        if root:
            resolved_root = self.launch_directory / Path(root).expanduser()
            effective_run_dir = self.run_dir_name if run_dir_name is self._UNSET else run_dir_name
            return resolve_member_output_root(
                resolved_root,
                run_dir_name=effective_run_dir,
                experiment_model=self.model_name,
            )

    def _output_roots(self, *, run_id=_UNSET):
        roots = []
        root = self._output_root(self.sections, run_dir_name=run_id)
        if root:
            roots.append(root)
        if self.members:
            member_root = self._output_root(self.members[0]['sections'], run_dir_name=run_id)
            if member_root and member_root not in roots:
                roots.append(member_root)
        return roots

    def _allocate_run_dir(self, run_id):
        return allocate_run_dir_name(
            run_id,
            model=self.model_name,
            roots=self._output_roots(run_id=run_id),
        )

    def _begin_episode(self, run_id, episode_id, seed, *, run_dir_name=None):
        self.demo = None
        self.trace = None
        with self.lock:
            if run_id != self.run_id:
                self.records = []
            if run_dir_name is not None:
                self.run_dir_name = run_dir_name
            elif run_id != self.run_id or not self.run_dir_name:
                self.run_dir_name = self._allocate_run_dir(run_id)
            self.run_id, self.episode_id, self.step_id = run_id, episode_id, 0
            self.phase = 'resetting'
            self.seed = seed
            self.started = time.monotonic()
            self.terminal = {'done': False, 'reason': None}
            self.snapshot = None
            self._scene_revision = 0
            self.reset_layout = {}
            index = self.episode_id - 1
            member = self.members[index] if self.members else self.resolved
            self.layout = self.sections['layouts'][index] if self.members else None
            self.evaluator = OnlineEvaluator(member)

    def _start_trace(self, env):
        if not self.evaluator.sections.get('output', {}).get('root'):
            return
        if not self.run_dir_name:
            self.run_dir_name = self._allocate_run_dir(self.run_id)
        root = self._output_root(self.evaluator.sections)
        if root:
            self.trace = EpisodeTrace(root, self.run_id, self.episode_id, {
                'config_fingerprint': self.config_fingerprint, 'seed': self.seed,
                'dt': .01, 'parts': self.parts, 'resolved_config': self.members[self.episode_id - 1] if self.members else self.resolved,
                **({'layout': self.layout} if self.members else {}),
                'command_semantics': 'Atlas SDK joint commands received by simulation; not raw model actions',
            }, run_dir=self.run_dir_name)
            if hasattr(env, 'managed_diagnostics_start'):
                diagnostics = env.managed_diagnostics_start(self.trace.directory)
                self.trace.append('diagnostics', **diagnostics)
            if hasattr(env, 'managed_rgb'):
                from .demo import EpisodeDemo
                self.demo = EpisodeDemo(self.trace.directory)
                self.demo_read_rgb = env.managed_rgb

    def _complete_boundary(self, env, images, *, interactive_reset=False):
        # Feedback/camera failures are execution errors even when the task
        # predicate passed. Validate the completion before recording success.
        snapshot = self._snapshot(env, images, edited=interactive_reset)
        if self.trace:
            diagnostics = {'status': 'unavailable', 'reason': 'environment has no diagnostic sampler'}
            if hasattr(env, 'managed_diagnostics_sample'):
                diagnostics = env.managed_diagnostics_sample(reset=self.step_id == 0)
            self.trace.append('state', step_id=self.step_id, sim_time_s=self.step_id * .01,
                              snapshot_id=snapshot['snapshot_id'], joints=snapshot['joints'],
                              objects=self.evaluator.observations.get('objects', {}),
                              diagnostics=diagnostics)
        from .demo import sample_due
        if self.demo is not None and sample_due(self.step_id):
            self.demo.append(self.step_id, self.demo_read_rgb)
        with self.lock:
            if not interactive_reset:
                self._check_terminal()
            snapshot['terminal'] = copy.deepcopy(self.terminal)
            self.snapshot = copy.deepcopy(snapshot)
        if self.terminal['done'] and hasattr(env, 'managed_video_stop'):
            env.managed_video_stop()
        return snapshot

    def _check_terminal(self):
        if self.stop_requested:
            self._finish(self.stop_reason)
        elif self.evaluator.result['status'] == 'passed':
            self._finish('success')
        elif self.step_id >= self.evaluation['max_steps']:
            self._finish('timeout')

    def _snapshot(self, env, images, *, edited=False):
        if (self.snapshot is not None and self.snapshot['run_id'] == self.run_id
                and self.snapshot['episode_id'] == self.episode_id
                and self.snapshot['step_id'] == self.step_id
                and (not images or self.snapshot['images'])):
            return copy.deepcopy(self.snapshot)
        capture = env.managed_snapshot(capture_images=images)
        joints = capture['joints']
        if not isinstance(joints, dict) or set(joints) != set(self.parts):
            raise RuntimeError('snapshot requires all seven feedback parts')
        for name, expected in self.parts.items():
            value = joints[name]
            if value.get('joint_names') != expected['joint_names']:
                raise RuntimeError('snapshot joint names/order differ: ' + name)
            for key in ('position', 'velocity'):
                vector = value.get(key)
                if (not isinstance(vector, list) or len(vector) != expected['dof']
                        or not all(type(x) in (int, float) and math.isfinite(x) for x in vector)):
                    raise RuntimeError('snapshot has invalid feedback: ' + name + '.' + key)
        encoded = {CAMERAS[name]: value for name, value in capture['images'].items()}
        if images and set(encoded) != set(CAMERAS.values()):
            raise RuntimeError('snapshot requires all three RGB cameras')
        boundary = [self.config_fingerprint, self.run_id, self.episode_id, self.step_id]
        if self._scene_revision:
            boundary.append(self._scene_revision)
        snapshot = {'snapshot_id': fingerprint(boundary),
                    'config_fingerprint': self.config_fingerprint,
                    'run_id': self.run_id, 'episode_id': self.episode_id, 'step_id': self.step_id,
                    'sim_time_s': self.step_id * .01, 'joints': capture['joints'], 'images': encoded,
                    'reset_layout': copy.deepcopy(self.reset_layout),
                    'evaluation': copy.deepcopy(self.evaluator.result), 'terminal': copy.deepcopy(self.terminal)}
        if edited and self.phase == 'ready' and snapshot['evaluation']['status'] == 'passed':
            # Interactive edits leave the episode open until a scheduled step evaluates success.
            snapshot['evaluation'].update(status='unknown', reason='awaiting a managed step after the scene edit')
        if hasattr(env, 'scene_state'):
            snapshot['scene_state'] = env.scene_state()
        if self.layout is not None:
            snapshot['layout'] = self.layout.copy()
        if self.trace:
            snapshot['diagnostic_artifacts'] = self.trace.artifacts
        with self.lock:
            self.snapshot = snapshot
        return copy.deepcopy(snapshot)

    def _finish(self, reason, error=None):
        if self.terminal['done']:
            return
        self.terminal = {'done': True, 'reason': reason}
        self.phase = 'terminal'
        report = self.evaluator.report()
        report.update(run_id=self.run_id, episode_id=self.episode_id, seed=self.seed,
                      steps=self.step_id, sim_time_s=self.step_id * .01,
                      wall_time_s=time.monotonic() - self.started,
                      reset_layout=copy.deepcopy(self.reset_layout), config_fingerprint=self.config_fingerprint,
                      terminal=copy.deepcopy(self.terminal),
                      evidence_status=self.evaluator.result['status'] if self.evaluator.result else 'unknown')
        if self.layout is not None:
            report['layout'] = self.layout.copy()
        if error:
            report['error'] = error
        if self.trace:
            report['diagnostic_artifacts'] = self.trace.artifacts
        if self.demo is not None:
            self.demo.append(self.step_id, self.demo_read_rgb)
            report['demo'] = self.demo.finish()
        self.records.append(report)
        self.records.sort(key=lambda entry: entry["episode_id"])
        try:
            if self.trace:
                self.trace.append('terminal', step_id=self.step_id, terminal=self.terminal, error=error)
            self._persist_reports(report)
        except Exception as report_error:
            # A persisted task pass is not a completed evaluation if its result
            # cannot be committed. Replace this record rather than appending a
            # second outcome; retry both files in case the write fault cleared.
            self.terminal = {'done': True, 'reason': 'error'}
            self.phase = 'error'
            report['terminal'] = copy.deepcopy(self.terminal)
            report['error'] = 'report write failed: ' + str(report_error)
            try:
                self._persist_reports(report)
            except Exception as recovery_error:
                report['error'] += '; error report write failed: ' + str(recovery_error)
            raise RuntimeError(report['error']) from report_error

    def _persist_reports(self, report):
        if not self.sections.get('output', {}).get('root'):
            return
        if not self.run_dir_name:
            self.run_dir_name = self._allocate_run_dir(self.run_id)
        root = self._output_root(self.sections)
        run_dir = Path(self.run_dir_name)
        episode_root = self._output_root(self.evaluator.sections)
        _write_json(episode_root / run_dir / f'episode-{self.episode_id:06d}.json', report)
        counts = {reason: sum(r['terminal']['reason'] == reason for r in self.records)
                  for reason in ('success', 'timeout', 'aborted', 'error')}
        fields = ('episode_id', 'seed', 'steps', 'sim_time_s', 'wall_time_s', 'terminal', 'evidence_status')
        if self.members:
            fields += ('layout',)
        _write_json(Path(root).expanduser() / run_dir / 'summary.json', {'schema_version': 1, 'run_id': self.run_id,
                    'config_fingerprint': self.config_fingerprint, 'evaluation': self.evaluation,
                    'completed_episodes': len(self.records), 'counts': counts,
                    'episodes': [{key: r[key] for key in fields} for r in self.records]})

    def shutdown(self, env):
        """Finalize an interrupted episode before entrypoint closes Isaac."""
        with self.lock:
            if self.started is not None and not self.terminal['done']:
                self._finish('aborted')
            self.phase = 'stopped'
        env.set_managed_lease(False)
