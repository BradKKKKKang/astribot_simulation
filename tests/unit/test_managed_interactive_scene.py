"""CPU-only tests for Studio scene edits, measured snapshots and the ROS boundary."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import numpy as np
import pytest

from src.evaluation.managed import CAMERAS, INTERACTIVE_SCENE_OPS
from src.evaluation.managed_wave import ManagedWave
from src.simulation_config import asset_catalog
from src.simulation_config.experiment_config import fingerprint
from src.simulation_config.interactive_scene import SceneRequestError
from tests.unit.test_managed_evaluation import Environment, batch, complete, request, reset, setup


POSE = [1.5, 0., .2, 1., 0., 0., 0.]
PAYLOAD = {'get_scene': {}, 'set_object_poses': {'poses': {'pen': POSE}},
           'randomize_scene': {'seed': 5}, 'reset_robot': {}, 'reset_scene': {'layout': {'pen': POSE}}}


class SceneEnvironment(Environment):
    def __init__(self, parts):
        super().__init__()
        self.parts = parts
        self.generation = 0

    def scene_state(self):
        return {'objects': self.evaluation_state()['objects'], 'robot_bodies': {'base': POSE},
                'reset_generation': self.generation}

    def managed_snapshot(self, capture_images):
        capture = super().managed_snapshot(capture_images)
        for image in capture['images'].values():
            image['data_base64'] = str(self.generation)
        return capture

    def set_scene_object_poses(self, poses, *, settle_steps):
        if 'table' in poses:
            raise SceneRequestError('static object cannot be moved at runtime: table')
        self.x = poses['pen'][0]
        self.generation += 1
        return self.scene_state()

    def randomize_scene_objects(self, *, seed):
        poses = {'pen': [float(seed), *POSE[1:]]}
        return {'sampled': poses, 'seed': seed, 'scene_state': self.set_scene_object_poses(poses, settle_steps=0)}

    def reset_robot_only(self):
        self.generation += 1
        return self.scene_state()

    def reset_scene_and_robot(self, *, layout):
        return self.set_scene_object_poses(layout or {'pen': POSE}, settle_steps=0)


def studio(controller, op, **payload):
    return dict(schema_version=controller.version, op=op, request_id=uuid4().hex,
                config_fingerprint=controller.config_fingerprint, payload=payload)


def test_discovery_and_catalog(setup, monkeypatch):
    controller, _ = setup
    wave = ManagedWave(controller.resolved, 4)
    for owner, expected in ((controller, list(INTERACTIVE_SCENE_OPS)), (wave, [])):
        assert owner.submit(studio(owner, 'describe'))['result']['interactive_scene_ops'] == expected
    catalog = {'assets': {'pen': {}}, 'robot_web_glb': None}
    reader = Mock(return_value=catalog)
    monkeypatch.setattr(asset_catalog, 'catalog_summary', reader)
    query = studio(controller, 'get_catalog')
    del query['config_fingerprint']
    assert controller.submit(query)['result'] == catalog
    assert controller.pending is None
    assert controller.submit(dict(query, config_fingerprint='stale'))['error']['code'] == 'stale_identity'
    reader.assert_called_once_with()
    reader.side_effect = FileNotFoundError()
    assert controller.submit(query)['result']['assets'] == {}


@pytest.mark.parametrize('op', INTERACTIVE_SCENE_OPS)
def test_wave_rejects_before_identity_or_queue(setup, op):
    wave = ManagedWave(setup[0].resolved, 4)
    value = studio(wave, op, **PAYLOAD.get(op, {}))
    assert wave.submit(value)['error'] == dict(code='invalid_request', execution_uncertain=False,
                                               message='interactive scene ops require single environment')
    assert wave.pending is None


@pytest.mark.parametrize('phase', ['idle', 'stopped', 'ready', 'terminal'])
@pytest.mark.parametrize('op', PAYLOAD)
def test_scene_operations_at_paused_boundaries(setup, phase, op):
    owner, _ = setup
    env = SceneEnvironment(owner.parts)
    if phase != 'idle':
        reset(owner, env)
    if phase == 'stopped':
        complete(owner, env, request(owner, 'stop'))
    if phase == 'terminal':
        env.pass_at = 1
        complete(owner, env, batch(owner, 1))
    value = studio(owner, op, **PAYLOAD[op])
    value.update(run_id=None, episode_id=None, step_id=None)
    before = owner.state()
    count = len(env.captures)
    result = complete(owner, env, value)
    assert result['phase'] == phase and result['config_fingerprint'] == owner.config_fingerprint
    assert result['scene_state'] == env.scene_state()
    assert set(result['images']) == set(CAMERAS.values())
    if op == 'get_scene':
        assert result['joints'] and 'pen' in result['scene_spec']['objects']
    if op == 'randomize_scene':
        assert result['seed'] == 5 and result['sampled']['pen'][0] == env.x == 5
    assert len(env.captures) == count + 1 and before == owner.state()
    assert owner.submit(value)['result'] == result
    assert not owner.process_one(env)


@pytest.mark.parametrize('op', PAYLOAD)
def test_phase_fingerprint_and_payload_fences(setup, op):
    owner, _ = setup
    value = studio(owner, op, **PAYLOAD[op])
    del value['config_fingerprint']
    for changes in ({}, {'config_fingerprint': 'old'}):
        assert owner.submit(dict(value, **changes))['error']['code'] == 'stale_identity'
    value['config_fingerprint'] = owner.config_fingerprint
    for field, bad in [('run_id', 'unowned'), ('episode_id', False), ('step_id', 1.0)]:
        assert owner.submit(dict(value, **{field: bad}))['error']['code'] == 'stale_identity'
    for extra in ({'bogus': 0}, {'capture_images': 1}):
        assert owner.submit(dict(value, payload={**value['payload'], **extra}))['error']['code'] == 'invalid_request'
    for phase, code in (('replay', 'lease_conflict'), ('error', 'invalid_state'), ('resetting', 'invalid_state')):
        owner.phase = phase
        assert owner.submit(value)['error']['code'] == code
        assert owner.pending is None


@pytest.mark.parametrize(('op', 'payload'), [
    ('get_catalog', {'capture_images': True}), ('reset_robot', {'layout': {}}),
    ('set_object_poses', {}), ('set_object_poses', {'poses': {}}),
    ('set_object_poses', {'poses': {'pen': [0] * 7}}), ('set_object_poses', {'poses': {'pen': POSE[:3]}}),
    ('set_object_poses', {'poses': {'pen': POSE}, 'settle_steps': True}),
    ('set_object_poses', {'poses': {'pen': POSE}, 'settle_steps': 101}),
    ('set_object_poses', {'poses': {'pen': dict(frame='world', xy=[0, 0], grounding='geometry_min')}}),
    ('randomize_scene', {'seed': -1}), ('randomize_scene', {'seed': True}),
    ('randomize_scene', {'objects': ['pen', 'pen']}), ('randomize_scene', {'min_separation': -1}),
    ('randomize_scene', {'surface': 'table'}), ('randomize_scene', {'yaw_range_degrees': [2, 1]}),
    ('reset_scene', {'interactive_eval': 1}), ('reset_scene', {'layout': {'pen': [0] * 3}}),
])
def test_bad_payload_rejected_before_queue(setup, op, payload):
    owner, _ = setup
    assert owner.submit(studio(owner, op, **payload))['error']['code'] == 'invalid_request'
    assert owner.pending is None


def test_editor_fallback_and_static_rejection_leave_boundary_usable(setup):
    owner, legacy = setup
    query = studio(owner, 'get_scene', capture_images=False)
    assert complete(owner, legacy, query)['scene_state'] == {'objects': legacy.evaluation_state()['objects'], 'robot_bodies': {}}
    assert not legacy.captures
    env = SceneEnvironment(owner.parts)
    for target, payload in ((legacy, {'pen': POSE}), (env, {'table': POSE})):
        value = studio(owner, 'set_object_poses', poses=payload)
        assert owner.submit(value)['status'] == 'accepted'
        owner.process_one(target)
        err = owner.submit(value)['error']
        assert err['code'] == 'invalid_request' and not err['execution_uncertain']
        assert owner.phase == 'idle' and not env.generation


@pytest.mark.parametrize('op', ['set_object_poses', 'randomize_scene'])
@pytest.mark.parametrize('images', [True, False])
def test_edit_invalidates_current_snapshot(setup, op, images):
    owner, _ = setup
    env = SceneEnvironment(owner.parts)
    first = reset(owner, env)
    complete(owner, env, studio(owner, op, capture_images=images, **PAYLOAD[op]))
    assert owner.snapshot is None and len(env.captures) == 1 + images
    assert owner.evaluator.observations['objects']['pen']['pose_world'][0] == env.x
    fresh = complete(owner, env, request(owner, 'snapshot'))['snapshot']
    assert fresh['snapshot_id'] != first['snapshot_id'] and fresh['step_id'] == 0
    assert fresh['images'] != first['images'] and fresh['scene_state'] == env.scene_state()
    assert len(env.captures) == 2 + images


@pytest.mark.parametrize('op', ['reset_robot', 'reset_scene'])
@pytest.mark.parametrize('terminal', [False, True])
def test_interactive_reset_rewinds_active_episode(setup, op, terminal):
    owner, _ = setup
    env = SceneEnvironment(owner.parts)
    value = studio(owner, op, interactive_eval=True, capture_images=False)
    assert owner.submit(value)['error']['code'] == 'invalid_state'
    reset(owner, env)
    env.pass_at = 1 if terminal else None
    complete(owner, env, batch(owner, 1))
    assert owner.terminal['done'] == terminal
    for run_id in (None, 'another-owner'):
        assert owner.submit(dict(value, run_id=run_id))['error']['code'] == 'stale_identity'
    owner.evaluator.completed_stages['old'] = {}
    owner.stop_requested, owner.stop_reason = True, 'aborted'
    value.update(run_id=owner.run_id, episode_id=1, step_id=1)
    snap = complete(owner, env, value)['snapshot']
    assert owner.phase == 'ready' and snap['step_id'] == owner.step_id == owner.evaluator.steps == 0
    assert snap['terminal'] == {'done': False, 'reason': None}
    assert snap['evaluation']['status'] in ('failed', 'unknown')
    assert not owner.stop_requested and owner.stop_reason is None
    assert not owner.evaluator.completed_stages and not owner.evaluator.events
    assert snap['reset_layout'] == env.evaluation_state()['objects']
    assert snap['scene_state'] == env.scene_state()
    assert set(snap['images']) == set(CAMERAS.values()) and set(snap['joints']) == set(owner.parts)
    next_step = dict(batch(owner, 1), request_id=uuid4().hex)
    assert complete(owner, env, next_step)['snapshot']['step_id'] == 1
    complete(owner, env, request(owner, 'stop', step=1))
    assert len(owner.records) == 1


def test_scene_retained_without_reset_and_fingerprint_is_stable():
    from src.simulation_config.robot_profile import default_robot_profile
    from src.simulation_config.scene_profile import build_experiment_simulation_config
    scene = {'frames': {'workbench': {'parent': 'world', 'position': [1, 0, 0]}}}
    sections = {'robot': default_robot_profile().as_dict(), 'scene': scene, 'task': {'reset': None}}
    original = fingerprint(sections)
    config = build_experiment_simulation_config({'sections': sections})
    assert config['task_scene'] == scene
    config['task_scene']['frames'].clear()
    assert fingerprint(sections) == original


@pytest.fixture
def isaac(monkeypatch):
    from tests.unit.test_isaaclab_gripper import load_env_class
    env = object.__new__(load_env_class(monkeypatch))
    env.num_envs = 1
    env.dt, env.physics_substeps = .01, 4
    env.reset_generation = 0
    env._scene_state_publisher = None
    env._last_scene_publish = env._last_camera_preview = float('-inf')
    env._active_fixed_layout = None
    env.sim = Mock()
    env.sim.get_physics_step_count.return_value = 2
    env.sim.current_time = .005
    env.scene, env.robot = Mock(), Mock()
    env.task_reset = None
    return env


def test_batched_link_poses_are_local_and_wxyz(isaac):
    import torch

    class Scene(dict):
        num_envs = 2
        env_origins = torch.tensor([[0., 0., 0.], [8., 0., 0.]])

    def body(names):
        values = torch.zeros((2, len(names), 7))
        values[1, :, 0] = 8 + torch.arange(len(names))
        values[..., 3] = 1.  # 180 degrees about X in Isaac XYZW order
        return SimpleNamespace(body_names=names, data=SimpleNamespace(
            body_link_pose_w=SimpleNamespace(torch=values), root_link_pose_w=SimpleNamespace(torch=values[:, 0])))

    isaac.num_envs = 2
    isaac.robot = body(['base', 'wrist'])
    isaac.scene = Scene(cable=body(['plug', 'tail']))
    isaac.scene_object_keys = {'static': {}, 'articulation': {'wire': 'cable'}}
    isaac.scene_object_specs = [dict(name='wire', asset=dict(name='rj45_blue_cable', kind='none',
                                    physics={'body_type': 'articulation'}), scale=[1]*3)]
    state = isaac.scene_state(1)
    assert json.loads(json.dumps(state, allow_nan=False)) == state
    assert state['robot_bodies']['wrist'] == [1., 0., 0., 0., 1., 0., 0.]
    wire = state['objects']['wire']
    assert wire['pose_world'] == wire['link_poses_world']['plug'] == state['robot_bodies']['base']
    assert wire['link_poses_world']['tail'] == state['robot_bodies']['wrist']
    assert (wire['asset_id'], wire['body_type'], wire['kind'], wire['scale']) == (
        'rj45_blue_cable', 'articulation', 'none', [1]*3)
    assert (state['physics_step'], state['sim_time_s'], state['reset_generation']) == (2, .005, 0)


def test_state_publish_is_lazy_and_uses_wall_time(isaac, monkeypatch):
    import sys
    import time
    monkeypatch.setattr(sys.modules['std_msgs.msg'], 'String', SimpleNamespace, raising=False)
    clock = [1.]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    isaac.scene_state = Mock(return_value={'objects': {}})
    isaac.publish_scene_state(force=True)
    pub = isaac._scene_state_publisher = Mock()
    pub.get_subscription_count.return_value = 0
    isaac.publish_scene_state(force=True)
    isaac.scene_state.assert_not_called()
    pub.get_subscription_count.return_value = 1
    isaac.publish_scene_state(meta={'paused': True})
    assert json.loads(pub.publish.call_args.args[0].data)['paused']
    clock[0] += .03
    isaac.publish_scene_state()
    assert isaac.scene_state.call_count == 1
    clock[0] += .004
    isaac.publish_scene_state()
    isaac.publish_scene_state(force=True)
    assert pub.publish.call_count == isaac.scene_state.call_count == 3


def test_preview_only_encodes_subscribed_cameras(isaac, monkeypatch):
    import sys
    import time
    monkeypatch.setattr(sys.modules['std_msgs.msg'], 'Header', SimpleNamespace)
    clock = [10.]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    interface = isaac.multi_robot_ros_interface = Mock()
    isaac.camera_names = list(CAMERAS)
    isaac._managed_jpeg = Mock(return_value=(b'frame', 16, 12))
    interface.sdk_camera_subscribed.return_value = False
    isaac._publish_camera_preview()
    isaac._managed_jpeg.assert_not_called()
    interface.sdk_camera_subscribed.side_effect = lambda c: c == 'head_rgbd'
    isaac._publish_camera_preview()
    isaac._publish_camera_preview()
    isaac._managed_jpeg.assert_called_once_with('head_rgbd', 0)
    clock[0] += .11
    isaac._publish_camera_preview()
    assert interface.publish_sdk_camera_jpeg.call_count == 2
    isaac.sim.step.assert_not_called()


@pytest.fixture
def physical_scene(isaac, monkeypatch):
    from src.simulation_config import scene_assets, task_reset
    corners = np.array([[-.1, -.1, -.1], [.1, .1, .1]])
    for mod in (scene_assets, task_reset):
        monkeypatch.setattr(mod, 'placement_vertices', lambda asset, scale: corners * np.array(scale))
    surface = dict(position=[0., 0., .5], quaternion_wxyz=[1., 0., 0., 0.],
                   usable_bounds={'min': [-1., -1.], 'max': [1., 1.]})
    def obj(name, body, placement):
        return dict(asset=dict(name=name, physics={'body_type': body}, kind='none',
                               surfaces={'top': surface} if body == 'static' else {}), placement=placement)
    target = dict(frame='table.top', xy=[0., 0.], grounding='geometry_min')
    objects = {'table': obj('white_table', 'static', dict(frame='world', position=[1., 2., .1])),
               'pen': obj('pen', 'dynamic', target)}
    isaac.task_scene = {'objects': objects}
    isaac.scene_object_specs, _ = scene_assets.resolve_scene_objects(isaac.task_scene)
    isaac.scene_object_keys = {'dynamic': {'pen': 'scene_pen'}, 'static': {'table': 'path'}}
    isaac.scene_state = Mock(return_value={'objects': {}})
    return isaac


def test_grounded_edit_validates_batch_before_writes_and_settles(physical_scene, monkeypatch):
    import torch
    from src.simulation_config import isaac_scene_objects
    env = physical_scene
    write = Mock()
    monkeypatch.setattr(isaac_scene_objects, 'reset_scene_objects', write)
    placement = dict(frame='table.top', xy=[.2, .3], yaw=np.pi, grounding='geometry_min', clearance=.001)
    for poses, message in (({'pen': POSE, 'table': POSE}, 'static object cannot be moved at runtime: table'),
                           ({'pen': dict(placement, xy=[1., 1.])}, 'support bounds'),
                           ({'bad': POSE}, 'unknown scene object')):
        with pytest.raises(ValueError, match=message):
            env.set_scene_object_poses(poses)
    write.assert_not_called()
    assert env.reset_generation == 0
    env.set_scene_object_poses({'pen': placement})
    actual = write.call_args.kwargs['sampled']['pen']['pose_world']
    assert actual == pytest.approx([1.2, 2.3, .701, 0., 0., 0., 1.])
    assert env.reset_generation == 1
    env.sim.step.assert_not_called()
    targets = torch.tensor([[.3]])
    env.robot.data.joint_pos_target.torch = targets
    env.set_scene_object_poses({'pen': [0., 0., 0., 1.0005, 0., 0., 0.]}, settle_steps=2)
    assert write.call_args.kwargs['sampled']['pen']['pose_world'][3:] == [1., 0., 0., 0.]
    assert env.sim.step.call_count == env.robot.set_joint_position_target.call_count == 2
    assert torch.equal(env.robot.set_joint_position_target.call_args.args[0], targets)
    assert env.reset_generation == 2


def test_ad_hoc_and_configured_randomization_reproduce_returned_seed(physical_scene):
    env = physical_scene
    env.set_scene_object_poses = Mock(return_value={})
    previous = copy.deepcopy(env.task_scene)
    first = env.randomize_scene_objects(objects=['pen'], yaw_range_degrees=[10, 20])
    assert isinstance(first['seed'], int)
    replay = env.randomize_scene_objects(objects=['pen'], yaw_range_degrees=[10, 20], seed=first['seed'])
    assert first == replay
    assert env.task_scene == previous
    env.set_scene_object_poses.assert_called_with(first['sampled'])
    assert first['sampled']['pen'][2] == pytest.approx(.7)
    env.task_reset = {'objects': ['pen'], 'placement': {'type': 'uniform_on_surface', 'surface': 'table.top'}}
    configured = env.randomize_scene_objects(seed=7)['sampled']['pen']
    assert configured[3:] == [1., 0., 0., 0.]
    assert configured == env.randomize_scene_objects(seed=7)['sampled']['pen']
    with pytest.raises(ValueError, match='support surface'):
        env.randomize_scene_objects(surface='bad.frame')


@pytest.mark.parametrize('fail', [False, True])
def test_web_catalog_replaces_and_rolls_back_outdated_symlink(tmp_path, monkeypatch, fail):
    from src.sim_assets_tools import build_usd
    directory = tmp_path / '.current'
    directory.mkdir()
    link = tmp_path / 'pen_web.glb'
    link.symlink_to('obsolete-target')
    def stage(work, manifest, asset_id):
        (work / link.name).write_bytes(b'new')
        return [link.name, 'missing.glb'] if fail else [link.name]
    monkeypatch.setattr(build_usd, '_refresh_web_glbs', stage)
    if fail:
        with pytest.raises(FileNotFoundError):
            build_usd._update_web_catalog(directory, {}, None, tmp_path)
        assert link.readlink() == Path('obsolete-target') and not (directory / link.name).exists()
        assert not (tmp_path / 'missing.glb').is_symlink()
    else:
        build_usd._update_web_catalog(directory, {}, None, tmp_path)
        assert link.readlink() == Path('.current/pen_web.glb') and link.read_bytes() == b'new'


def test_robot_only_restores_native_shapes_and_articulation_after_mount_tick(isaac, monkeypatch):
    import torch
    from src.simulation_config import isaac_scene_objects

    class Scene(dict):
        def write_data_to_sim(self):
            pass

        def update(self, dt):
            pass

    def field(tensor):
        return SimpleNamespace(torch=tensor)

    cloth_state = torch.arange(12, dtype=torch.float32).reshape(1, 2, 6)
    segment_poses = torch.arange(14, dtype=torch.float32).reshape(1, 2, 7)
    wire_joints = torch.tensor([[.25, -.4]])
    positions = [x.clone() for x in (cloth_state[..., :3], segment_poses, wire_joints)]
    cloth, cable, wire = Mock(), Mock(), Mock()
    cloth.data.nodal_state_w = field(cloth_state)
    cable.data.segment_pose_w = field(segment_poses)
    cable.data.segment_velocity_w = field(torch.ones(1, 2, 6))
    wire.data.joint_pos = field(wire_joints)
    pen, pad = Mock(), Mock()
    for rigid in (pen, wire, pad):
        rigid.data.default_root_pose = field(torch.zeros(1, 7))
        rigid.data.default_root_vel = field(torch.ones(1, 6))
    isaac.scene = Scene(cloth=cloth, cable=cable, articulated=wire, pen=pen, pad=pad)
    isaac.scene_object_keys = {'dynamic': {'pen': 'pen'}, 'kinematic': {'pad': 'pad'},
                               'deformable': {'towel': {'key': 'cloth'}},
                               'cable': {'cord': {'key': 'cable'}}, 'articulation': {'wire': 'articulated'}}
    objects = {name: {'pose_world': POSE} for name in ('pen', 'towel', 'cord', 'wire', 'pad')}
    objects['cord']['segment_poses_xyzw'] = segment_poses[0].tolist()
    monkeypatch.setattr(isaac_scene_objects, 'read_scene_object_states', Mock(return_value=objects))
    restore = Mock()
    monkeypatch.setattr(isaac_scene_objects, 'reset_scene_objects', restore)
    isaac.joint_target_filter = Mock()
    isaac._apply_gripper_position_limits = Mock()
    robot_joints = torch.tensor([[.6]])
    isaac._restore_robot_state = Mock(return_value=(robot_joints, robot_joints * 0))
    isaac.managed_publish_feedback = Mock()
    isaac.scene_state = Mock(return_value={'reset_generation': 1})
    def simulate_motion(*, render):
        assert render is False
        for target in (cloth_state, segment_poses, wire_joints):
            target.fill_(23)
    isaac.sim.step.side_effect = simulate_motion
    assert isaac.reset_robot_only() == {'reset_generation': 1}
    assert isaac.reset_generation == isaac.sim.step.call_count == 1
    restore.assert_not_called()
    pad.write_root_pose_to_sim.assert_called_once()
    pad.write_root_velocity_to_sim.assert_not_called()
    for rigid in (pen, wire):
        assert rigid.write_root_pose_to_sim.call_args.args[0][0].tolist() == pytest.approx([*POSE[:3], 0, 0, 0, 1])
        assert not rigid.write_root_velocity_to_sim.call_args.args[0].any()
        rigid.reset.assert_not_called()
    restored = cloth.write_nodal_state_to_sim.call_args.args[0]
    assert torch.equal(restored[..., :3], positions[0]) and not restored[..., 3:].any()
    assert torch.equal(cable.write_segment_pose_to_sim_index.call_args.kwargs['segment_pose'], positions[1])
    assert not cable.write_segment_velocity_to_sim_index.call_args.kwargs['segment_velocity'].any()
    q, qd = wire.write_joint_state_to_sim.call_args.args
    assert torch.equal(q, positions[2]) and not qd.any()
    isaac.robot.write_joint_state_to_sim.assert_called_once_with(robot_joints, robot_joints * 0)
    isaac.joint_target_filter.reset.assert_called_once_with()
    isaac.managed_publish_feedback.assert_called_once_with()


def test_scene_reset_uses_full_configured_layout_and_exact_mount_tick(physical_scene, monkeypatch):
    import torch
    from src.simulation_config import isaac_scene_objects
    env = physical_scene
    env.task_reset = {'settle_steps': 12}
    env.resolved_robot_placement = {}
    env._restore_robot_state = Mock(return_value=(torch.tensor([[.2]]), torch.zeros(1, 1)))
    env.managed_publish_feedback = Mock()
    write = Mock()
    monkeypatch.setattr(isaac_scene_objects, 'reset_scene_objects', write)
    env.scene_object_specs.append(dict(env.scene_object_specs[-1], name='cup', pose_world=[3, *POSE[1:]]))
    home = {s['name']: s['pose_world'] for s in env.scene_object_specs if s['name'] != 'table'}
    for layout in (None, {'pen': POSE}):
        env.sim.reset_mock()
        write.reset_mock()
        env.reset_scene_and_robot(layout=layout)
        env.sim.step.assert_called_once_with(render=False)
        assert write.call_count == 2
        for call in write.call_args_list:
            sampled = call.kwargs['sampled']
            assert {n: s['pose_world'] for n, s in sampled.items()} == {**home, **(layout or {})}
        env.scene.update.assert_called_with(dt=0.)
    assert env.reset_generation == 2


def test_moved_kinematic_surface_grounds_edits_and_randomization(physical_scene, monkeypatch):
    import torch
    from src.simulation_config import isaac_scene_objects
    env = physical_scene
    table = env.task_scene['objects']['table']
    table['asset']['physics']['body_type'] = 'kinematic'
    env.scene_object_keys['kinematic'] = {'table': 'support'}
    env.scene_object_keys['static'] = {}
    body = SimpleNamespace(data=SimpleNamespace(root_link_pose_w=SimpleNamespace(
        torch=torch.tensor([[3., 4., 2., 0., 0., 0., 1.]]))))
    class Scene(dict):
        write_data_to_sim = Mock()
        update = Mock()
    env.scene = Scene(support=body)
    write = Mock()
    monkeypatch.setattr(isaac_scene_objects, 'reset_scene_objects', write)
    env.set_scene_object_poses({'pen': {'frame': 'table.top', 'xy': [0, 0], 'yaw': 0, 'grounding': 'geometry_min'}})
    assert write.call_args.kwargs['sampled']['pen']['pose_world'][:3] == pytest.approx([3., 4., 2.6])
    x, y, z = env.randomize_scene_objects(seed=23)['sampled']['pen'][:3]
    assert 2 < x < 4 and 3 < y < 5 and z == pytest.approx(2.6)
    assert table['placement']['position'] == [1., 2., .1]


def test_reset_accepts_optional_layout_and_reset_robot_settles(setup):
    owner, _ = setup
    env = SceneEnvironment(owner.parts)
    reset_calls = []
    settle_calls = []
    original_reset = env.reset

    def tracked_reset(seed, options=None):
        reset_calls.append((seed, options))
        if options and 'layout' in options:
            env.x = options['layout']['pen'][0]
        else:
            original_reset(seed)

    def tracked_robot_reset(*, settle_steps=0):
        settle_calls.append(settle_steps)
        env.generation += 1
        return env.scene_state()

    env.reset = tracked_reset
    env.reset_robot_only = tracked_robot_reset

    desc = owner.submit(studio(owner, 'describe'))['result']
    assert desc['reset_layout_supported'] is True
    wave = ManagedWave(owner.resolved, 4)
    assert wave.submit(studio(wave, 'describe'))['result'].get('reset_layout_supported') is not True

    bad_reset = request(owner, 'reset', seed=42)
    bad_reset['payload']['layout'] = {'pen': [0, 0, 0]}
    assert owner.submit(bad_reset)['error']['code'] == 'invalid_request'

    req = request(owner, 'reset', seed=42)
    req['payload']['layout'] = {'pen': POSE}
    snap = complete(owner, env, req)['snapshot']
    assert reset_calls == [(42, {'layout': {'pen': POSE}})]
    assert snap['reset_layout']['pen']['pose_world'][0] == POSE[0]

    bad_settle = studio(owner, 'reset_robot', interactive_eval=True, settle_steps=101)
    bad_settle.update(run_id=owner.run_id, episode_id=1, step_id=0)
    assert owner.submit(bad_settle)['error']['code'] == 'invalid_request'

    ok_settle = studio(owner, 'reset_robot', interactive_eval=True, settle_steps=15)
    ok_settle.update(run_id=owner.run_id, episode_id=1, step_id=0)
    complete(owner, env, ok_settle)
    assert settle_calls == [15]


def test_isaac_reset_with_layout_publishes_once_without_flash_and_robot_reset_settles(physical_scene, monkeypatch):
    import torch
    from src.simulation_config import isaac_scene_objects

    env = physical_scene
    env.physics_substeps = 2
    env.resolved_robot_placement = {}
    env._restore_robot_state = Mock(return_value=(torch.tensor([[.2]]), torch.zeros(1, 1)))
    env._publish_robot_placement = Mock()
    env.publish_scene_state = Mock()
    env._get_obs = Mock(return_value=np.zeros(7))
    env._get_info = Mock(return_value={})
    env.managed_publish_feedback = Mock()
    env.joint_target_filter = Mock()
    env._apply_gripper_position_limits = Mock()
    env._clamp_dynamic_body_velocities = Mock()
    write = Mock()
    monkeypatch.setattr(isaac_scene_objects, 'reset_scene_objects', write)

    env.reset(seed=0, options={'layout': {'pen': POSE}})
    env.publish_scene_state.assert_called_once_with(force=True)
    assert write.call_args.kwargs['sampled']['pen']['pose_world'] == pytest.approx(POSE)

    # reset_robot_only with settle_steps=2 runs 1 mount tick + 2*physics_substeps settle ticks.
    pen = Mock()
    pen.data.default_root_pose = SimpleNamespace(torch=torch.zeros(1, 7))
    pen.data.default_root_vel = SimpleNamespace(torch=torch.ones(1, 6))
    class Scene(dict):
        write_data_to_sim = Mock()
        update = Mock()
    env.scene = Scene(scene_pen=pen)
    monkeypatch.setattr(isaac_scene_objects, 'read_scene_object_states', Mock(return_value={'pen': {'pose_world': POSE}}))
    env.sim.reset_mock()
    env.reset_robot_only(settle_steps=2)
    assert env.sim.step.call_count == 1 + 2 * env.physics_substeps
    assert env._clamp_dynamic_body_velocities.call_count == 2 * env.physics_substeps


def test_managed_capture_and_restore_state_rpc(setup, tmp_path):
    owner, _ = setup
    env = SceneEnvironment(owner.parts)
    saved = {}

    def capture_full_state(state_path):
        Path(state_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(state_path, x=np.array([env.x]))
        saved[state_path] = env.x
        return env.scene_state()

    def restore_full_state(state_path, *, zero_velocities=True):
        if state_path not in saved:
            raise SceneRequestError('missing snapshot file')
        env.x = saved[state_path]
        env.generation += 1
        return env.scene_state()

    env.capture_full_state = capture_full_state
    env.restore_full_state = restore_full_state

    # Reject bad paths before queueing
    for bad in ('relative.npz', '/tmp/../bad.npz', '/tmp/no_ext.json', ''):
        assert owner.submit(studio(owner, 'capture_state', state_path=bad))['error']['code'] == 'invalid_request'
        assert owner.submit(studio(owner, 'restore_state', state_path=bad))['error']['code'] == 'invalid_request'
    assert owner.submit(studio(owner, 'restore_state', state_path='/tmp/a.npz', zero_velocities='yes'))['error']['code'] == 'invalid_request'
    assert owner.submit(studio(owner, 'restore_state', state_path='/tmp/a.npz', target_step_id=-1))['error']['code'] == 'invalid_request'

    reset(owner, env)
    complete(owner, env, batch(owner, 1))
    env.x = 3.25
    owner.evaluator.completed_stages['stage_a'] = True

    state_file = str(tmp_path / 'snap1.npz')
    cap_req = studio(owner, 'capture_state', state_path=state_file, capture_images=True)
    cap_req.update(run_id=owner.run_id, episode_id=1, step_id=1)
    cap = complete(owner, env, cap_req)
    assert cap['step_id'] == 1
    assert cap['sim_time_s'] == pytest.approx(0.01)
    assert cap['evaluator_state']['completed_stages'] == {'stage_a': True}
    assert cap['joints'] and set(cap['images']) == set(CAMERAS.values())

    # Advance and mutate state + reach terminal
    env.x = 9.9
    env.pass_at = 2
    complete(owner, env, batch(owner, 2))
    assert owner.phase == 'terminal'

    # Restore interactively back to step 1 -> returns to ready phase, clears terminal, restores evaluator
    rest_req = studio(
        owner, 'restore_state',
        state_path=state_file,
        zero_velocities=True,
        target_step_id=1,
        evaluator_state=cap['evaluator_state'],
        interactive_eval=True,
        capture_images=True,
    )
    rest_req.update(run_id=owner.run_id, episode_id=1, step_id=2)
    restored = complete(owner, env, rest_req)['snapshot']
    assert owner.phase == 'ready'
    assert owner.step_id == 1
    assert restored['step_id'] == 1
    assert restored['terminal'] == {'done': False, 'reason': None}
    assert env.x == pytest.approx(3.25)
    assert owner.evaluator.completed_stages == {'stage_a': True}
    # Next step 2 (with fresh request_id) must succeed cleanly
    env.pass_at = None
    next_batch = batch(owner, 2)
    next_batch['request_id'] = uuid4().hex
    next_snap = complete(owner, env, next_batch)['snapshot']
    assert next_snap['step_id'] == 2


def test_isaac_capture_and_restore_full_state_roundtrip(physical_scene, tmp_path):
    import torch
    from src.simulation_config.joint_filter import JointTargetFilter

    env = physical_scene
    env.physics_substeps = 2
    env.device = 'cpu'
    env.robot_profile_data = None
    env.robot_dict = {}
    env.robot_joint_map = {}
    env.joint_name_to_index = {'j1': 0, 'j2': 1}
    env._apply_gripper_position_limits = Mock()
    env._apply_gravity_targets = Mock()
    env.publish_scene_state = Mock()
    env.managed_publish_feedback = Mock()
    env.scene_state = Mock(return_value={'objects': {}, 'robot_bodies': {}, 'reset_generation': 1})
    env.joint_target_filter = JointTargetFilter({'j1': {'time_constant_s': 0.05}}, ['j1', 'j2'])
    env.joint_target_filter.previous['j1'] = 0.77

    # Robot mock with distinct joint_pos vs joint_pos_target (e.g. squeezed gripper!)
    robot = Mock()
    robot.data.joint_names = ['j1', 'j2']
    robot.data.default_joint_pos = SimpleNamespace(torch=torch.zeros(1, 2))
    robot.data.root_link_pose_w = SimpleNamespace(torch=torch.tensor([[0.1, 0.2, 0.3, 0., 0., 0., 1.]]))
    robot.data.root_link_vel_w = SimpleNamespace(torch=torch.tensor([[0.5, 0., 0., 0., 0., 0.]]))
    robot.data.joint_pos = SimpleNamespace(torch=torch.tensor([[0.4, -0.5]]))
    robot.data.joint_vel = SimpleNamespace(torch=torch.tensor([[0.2, -0.1]]))
    robot.data.joint_pos_target = SimpleNamespace(torch=torch.tensor([[0.85, -0.5]]))
    env.robot = robot

    # Dynamic rigid + deformable cloth in scene
    pen = Mock()
    pen.data.default_root_pose = SimpleNamespace(torch=torch.zeros(1, 7))
    pen.data.root_link_pose_w = SimpleNamespace(torch=torch.tensor([[0.6, -0.2, 0.8, 0., 0., 0., 1.]]))
    pen.data.root_link_vel_w = SimpleNamespace(torch=torch.tensor([[1.0, 2.0, 3.0, 0.1, 0.2, 0.3]]))

    towel = Mock()
    towel.data.default_nodal_state_w = SimpleNamespace(torch=torch.zeros(1, 3, 6))
    towel.data.nodal_state_w = SimpleNamespace(torch=torch.tensor([[[1., 2., 3., 4., 5., 6.]] * 3]))
    towel.data.nodal_kinematic_target = None

    class Scene(dict):
        write_data_to_sim = Mock()
        update = Mock()

    env.scene_object_keys = {
        'static': {}, 'kinematic': {}, 'dynamic': {'pen': 'scene_pen'},
        'articulation': {}, 'deformable': {'towel': {'key': 'scene_towel'}}, 'cable': {},
    }
    env.scene = Scene(scene_pen=pen, scene_towel=towel)

    state_file = str(tmp_path / 'full_state.npz')
    env.capture_full_state(state_file)
    assert Path(state_file).is_file()

    # Corrupt filter & restore with zero_velocities=True
    env.joint_target_filter.previous['j1'] = 0.0
    env.sim.reset_mock()
    env.restore_full_state(state_file, zero_velocities=True)

    assert env.joint_target_filter.previous['j1'] == pytest.approx(0.77)
    # Robot target preserved (0.85, not overwritten by measured 0.4!), velocities zeroed
    assert torch.allclose(robot.write_joint_state_to_sim.call_args[0][0], torch.tensor([[0.4, -0.5]]))
    assert torch.allclose(robot.write_joint_state_to_sim.call_args[0][1], torch.zeros(1, 2))
    assert torch.allclose(robot.set_joint_position_target.call_args[0][0], torch.tensor([[0.85, -0.5]]))
    env._apply_gravity_targets.assert_called()
    # Deformable nodal positions preserved, velocities zeroed
    written_nodal = towel.write_nodal_state_to_sim.call_args[0][0]
    assert torch.allclose(written_nodal[..., :3], torch.tensor([[[1., 2., 3.]] * 3]))
    assert torch.allclose(written_nodal[..., 3:], torch.zeros(1, 3, 3))
    # Rigid velocity zeroed
    assert torch.allclose(pen.write_root_velocity_to_sim.call_args[0][0], torch.zeros(1, 6))
    assert env.sim.step.call_count == 1
    env.sim.forward.assert_called_once()

    # Mismatched scene objects rejected cleanly before touching physics
    env.scene_object_keys['dynamic']['extra'] = 'scene_extra'
    with pytest.raises(SceneRequestError, match='dynamic objects do not match'):
        env.restore_full_state(state_file)
