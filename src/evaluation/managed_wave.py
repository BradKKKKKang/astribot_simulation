"""One queued control lease and one physical clock for a wave of rigid scenes."""
import copy
from functools import partial

from .managed import INTERACTIVE_SCENE_OPS, ManagedEvaluation, ProtocolError


class MemberView:
    """Bind all evidence reads to the member that produced them."""

    def __init__(self, env, env_id, run_id, wave_id, episode_id):
        self.env = env
        self.env_id = env_id
        self.identity = dict(run_id=run_id, wave_id=wave_id, episode_id=episode_id, env_id=env_id)
        self.step_id = 0
        self.managed_rgb = partial(env.managed_rgb, env_id=env_id)

    def evaluation_state(self):
        return self.env.evaluation_state(self.env_id)

    def managed_snapshot(self, *, capture_images):
        return self.env.managed_snapshot(capture_images=capture_images, env_id=self.env_id,
                                         identity=dict(self.identity, step_id=self.step_id))

    def managed_diagnostics_start(self, directory):
        from .grasp_diagnostics import GraspDiagnostics
        self.diagnostics = None
        try:
            self.diagnostics = GraspDiagnostics(self.env, directory, env_id=self.env_id)
            return self.diagnostics.metadata
        except Exception as error:
            self.diagnostic_error = str(error)
            return {'status': 'unavailable', 'error': self.diagnostic_error}

    def managed_diagnostics_sample(self, reset=False):
        if self.diagnostics is None:
            return {'status': 'unavailable', 'error': self.diagnostic_error}
        try:
            return self.diagnostics.sample(reset=reset)
        except Exception as error:
            return {'status': 'unavailable', 'error': str(error)}


class ManagedWave(ManagedEvaluation):
    version = 2
    identity_fields = ('run_id', 'wave_id', 'wave_step_id', 'config_fingerprint')

    def __init__(self, resolved, num_envs, *, experiment_path=None):
        super().__init__(resolved, experiment_path=experiment_path)
        self.template = ManagedEvaluation(resolved, experiment_path=experiment_path)
        self.num_envs = num_envs
        self.slots = {}
        self.views = {}
        self.wave_id = 0

    def state(self):
        return {'run_id': self.run_id, 'wave_id': self.wave_id,
                'wave_step_id': self.step_id, 'phase': self.phase}

    def _validate_identity(self, request):
        if (not isinstance(request.get('run_id'), str) or not 1 <= len(request['run_id']) <= 256
                or type(request.get('wave_id')) is not int or request['wave_id'] < 1
                or type(request.get('wave_step_id')) is not int or request['wave_step_id'] < 0):
            raise ProtocolError('invalid_identity', 'invalid run, wave or wave step')
        if request.get('config_fingerprint') != self.config_fingerprint:
            raise ProtocolError('config_mismatch', 'configuration fingerprint differs')

    def _validate_operation(self, request):
        op, payload = request['op'], request.get('payload', {})
        if op in INTERACTIVE_SCENE_OPS:
            raise ProtocolError('invalid_request', 'interactive scene ops require single environment')
        wave, step = request['wave_id'], request['wave_step_id']
        if not isinstance(payload, dict):
            raise ProtocolError('invalid_request', 'payload must be an object')
        if op == 'replay':
            raise ProtocolError('lease_conflict', 'Replay requires a single environment')
        if op == 'stop':
            inflight = self.pending or self.executing
            cancel = inflight and inflight['op'] == 'reset' and all(
                request[k] == inflight[k] for k in self.identity_fields)
            if not cancel and (request['run_id'] != self.run_id or wave != self.wave_id
                               or step not in (self.step_id, self.step_id + 1, max(0, self.step_id - 1))):
                raise ProtocolError('stale_identity', 'stop belongs to another wave or boundary')
            if set(payload) - {'reason'} or payload.get('reason', 'aborted') not in ('error', 'aborted'):
                raise ProtocolError('invalid_request', 'invalid stop reason')
            return
        entries = payload.get('envs')
        if not isinstance(entries, list) or not entries or any(
                not isinstance(e, dict) or type(e.get('env_id')) is not int for e in entries):
            raise ProtocolError('invalid_batch', 'envs must contain explicit integer IDs')
        ids = {e['env_id'] for e in entries}
        if len(ids) != len(entries):
            raise ProtocolError('invalid_batch', 'duplicate env_id')
        if op == 'reset':
            new = self.phase in ('idle', 'stopped')
            if (request['run_id'] in self.retired_runs or step != 0 or
                    (new and wave != 1) or (not new and (self.phase != 'terminal' or
                     wave != self.wave_id + 1 or request['run_id'] != self.run_id))):
                raise ProtocolError('stale_identity', 'reset must begin the next wave')
            first = (wave - 1) * self.num_envs + 1
            count = min(self.num_envs, self.evaluation['episodes'] - first + 1)
            if set(payload) != {'envs'} or ids != set(range(count)):
                raise ProtocolError('invalid_batch', 'reset must allocate the next complete wave')
            for entry in entries:
                episode = first + entry['env_id']
                seed = self.sections['layouts'][episode-1]['seed'] if self.members else self.evaluation['seed'] + episode-1
                if (set(entry) != {'env_id', 'episode_id', 'seed'} or type(entry['episode_id']) is not int
                        or entry['episode_id'] != episode or type(entry['seed']) is not int or entry['seed'] != seed):
                    raise ProtocolError('invalid_identity', 'unexpected episode or seed for slot')
            return
        if request['run_id'] != self.run_id or wave != self.wave_id or self.stop_requested:
            raise ProtocolError('stale_identity', 'wave identity mismatch')
        if op == 'step':
            active = {i for i, member in self.slots.items() if not member.terminal['done']}
            if self.phase != 'ready' or ids != active or step != self.step_id + 1:
                raise ProtocolError('stale_step', 'step must cover all active slots at the next boundary')
            if set(payload) != {'envs', 'dt'} or payload['dt'] != .01:
                raise ProtocolError('invalid_batch', 'step requires dt=0.01')
            for entry in entries:
                if set(entry) != {'env_id', 'commands'}:
                    raise ProtocolError('invalid_batch', 'expected commands for every active slot')
                self._validate_commands(entry['commands'])
        elif op == 'snapshot':
            if (set(payload) != {'envs'} or self.phase not in ('ready', 'terminal')
                    or step != self.step_id or ids != set(self.slots)):
                raise ProtocolError('stale_identity', 'snapshot requires the current wave boundary')
            for entry in entries:
                snap = self.slots[entry['env_id']].snapshot
                if set(entry) != {'env_id', 'episode_id', 'step_id', 'snapshot_id'} or any(
                        type(entry[k]) is not type(snap[k]) or entry[k] != snap[k]
                        for k in ('episode_id', 'step_id', 'snapshot_id')):
                    raise ProtocolError('stale_identity', 'member snapshot identity mismatch')

    def _execute(self, request, env):
        op = request['op']
        entries = request.get('payload', {}).get('envs', [])
        if op == 'stop':
            self._finish_wave(env, request.get('payload', {}).get('reason', 'aborted'))
            self.retired_runs.add(request['run_id'])
            self.stop_requested = False
            return {'state': self.state()}
        if op == 'reset':
            if request['run_id'] != self.run_id or not self.run_dir_name:
                self.records = []
                self.run_dir_name = self._allocate_run_dir(request['run_id'])
            self.run_id, self.wave_id, self.step_id = request['run_id'], request['wave_id'], 0
            self.slots, self.views = {}, {}
            self.phase = 'resetting'
            layouts = {}
            for entry in entries:
                i, episode = entry['env_id'], entry['episode_id']
                member = copy.copy(self.template)
                member._begin_episode(self.run_id, episode, entry['seed'], run_dir_name=self.run_dir_name)
                member.records = self.records
                self.slots[i] = member
                self.views[i] = MemberView(env, i, self.run_id, self.wave_id, episode)
                layouts[i] = (entry['seed'], self.reset_options[episode-1]['fixed_layout'] if self.members else None)
            env.set_managed_lease(True)
            env.managed_reset_wave(layouts)
            for i, member in self.slots.items():
                member._start_trace(self.views[i])
        elif op == 'step':
            commands = {e['env_id']: e['commands'] for e in entries}
            for i, command in commands.items():
                trace = self.slots[i].trace
                if trace:
                    trace.append('command', request_id=request['request_id'],
                                 step_id=request['wave_step_id'], commands=command)
            env.managed_step_wave(commands)
            self.step_id = request['wave_step_id']
        result = []
        for entry in entries:
            i = entry['env_id']
            member, view = self.slots[i], self.views[i]
            if op == 'snapshot':
                snap = member._snapshot(view, True)
            else:
                view.step_id = member.step_id = self.step_id
                member.evaluator.observe(view, reset=op == 'reset')
                if op == 'reset':
                    member.reset_layout = copy.deepcopy(member.evaluator.observations.get('objects', {}))
                terminal = member.evaluator.result['status'] == 'passed' or self.step_id == self.evaluation['max_steps']
                snap = member._complete_boundary(view, op == 'reset' or terminal)
                if op == 'step' and not terminal and self.step_id % 10 == 0:
                    env.managed_preview(i, dict(view.identity, step_id=self.step_id))
            result.append(dict(snap, env_id=i, wave_id=self.wave_id,
                               images={} if op == 'step' else snap['images']))
        self.phase = 'terminal' if all(m.terminal['done'] for m in self.slots.values()) else 'ready'
        return dict(run_id=self.run_id, wave_id=self.wave_id, wave_step_id=self.step_id,
                    config_fingerprint=self.config_fingerprint, envs=result)

    def _execution_failed(self, request, error):
        failures = []
        for member in self.slots.values():
            if member.terminal['done']:
                continue
            try:
                member._execution_failed(dict(request, step_id=request['wave_step_id']), error)
            except Exception as report_error:
                failures.append(str(report_error))
        if failures:
            raise RuntimeError(', '.join(failures))

    def _finish_wave(self, env, reason):
        errors = []
        for member in self.slots.values():
            if not member.terminal['done']:
                try:
                    member._finish(reason)
                except Exception as exc:
                    errors.append(str(exc))
        env.set_managed_lease(False)
        self.phase = 'stopped'
        if errors:
            raise RuntimeError(', '.join(errors))

    def shutdown(self, env):
        self._finish_wave(env, 'aborted')
