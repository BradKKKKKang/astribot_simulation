"""Exercise real control methods with CPU tensors and no ROS or Isaac app."""

import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
SIGNS = {'L1': -1, 'L2': -1, 'L11': 1, 'R1': 1, 'R2': 1, 'R11': -1}


def load_env_class(monkeypatch):
    """Stub only runtime dependencies; retain the real base compensation method."""
    import sys

    def stub(name, **attrs):
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    def load(name, relative_path):
        spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    monkeypatch.delenv('ROS_VERSION', raising=False)
    stub('cv_bridge', CvBridge=object)
    stub('geometry_msgs.msg', WrenchStamped=object, Quaternion=object)
    stub('sensor_msgs.msg', Imu=object, PointCloud2=object, PointField=object)
    stub('std_msgs.msg', Header=object)
    stub('src.simu_utils.simu_common_tools', SimuCommonTools=object,
         astribot_simu_log=lambda *args: None)
    stub('src.simu_utils.robot_ros_interface', MultiRobotRosInterface=object)
    base = load('_gripper_test_base', 'src/astribot_envs/astribot_base_env.py')
    monkeypatch.setitem(sys.modules, 'src.astribot_envs.astribot_base_env', base)
    stub('isaaclab.app', launch_simulation=object)
    module = load('_gripper_test_isaac', 'src/astribot_envs/astribot_isaaclab_env.py')
    return module.AstribotIsaacLabEnv


@pytest.fixture
def env(monkeypatch):
    cls = load_env_class(monkeypatch)
    instance = object.__new__(cls)
    instance.managed_evaluation = False
    names = ['astribot_arm_left_joint_1'] + [
        f'astribot_gripper_{side}_joint_{suffix}'
        for side in ('left', 'right') for suffix in SIGNS
    ]
    instance.joint_name_to_index = {name: i for i, name in enumerate(names)}
    instance.joint_names_all = [names[0]] + [
        f'astribot_gripper_{side}_joint_L1' for side in ('left', 'right')
    ]
    instance.device = 'cpu'
    instance.real_time_fps = 100
    instance.controller_mode = [1, 1, 1]
    instance.joint_velocity_command_all = [0.0, 0.0, 0.0]
    instance.robot = SimpleNamespace(
        num_joints=len(names),
        data=SimpleNamespace(**{
            key: torch.zeros(1, len(names))
            for key in ('joint_pos', 'joint_vel', 'joint_acc', 'applied_torque')
        }),
    )
    instance.robot.set_joint_position_target = lambda value: setattr(
        instance.robot, 'targets', value.clone()
    )
    return instance


@pytest.mark.parametrize('left,right', [(0, 100), (25, 75), (50, 50), (100, 0), (-5, 120)])
def test_position_commands_and_feedback(env, left, right):
    env.joint_position_command_all = [0.37, left, right]
    env._apply_control()
    assert env.robot.targets[0, 0].item() == pytest.approx(0.37)
    env.robot.data.joint_pos = env.robot.targets.clone()
    for side, command in [('left', left), ('right', right)]:
        expected = max(0, min(100, command))
        for suffix, sign in SIGNS.items():
            name = f'astribot_gripper_{side}_joint_{suffix}'
            idx = env.joint_name_to_index[name]
            assert env.robot.targets[0, idx].item() == pytest.approx(sign * expected * 0.0093)
            assert env.get_joint_position(name) == pytest.approx(expected)


def test_compensation_uses_dataset_units_before_clamping(env):
    env.joint_position_command_all = [0.37, 50, 99]
    env.joint_velocity_command_all = [0, 20, 20]
    env._apply_control()
    env.robot.data.joint_pos = env.robot.targets.clone()
    assert env.get_joint_position(env.joint_names_all[1]) == pytest.approx(52)
    assert env.get_joint_position(env.joint_names_all[2]) == pytest.approx(100)


@pytest.mark.parametrize('managed', [False, True])
def test_v4_targets_use_simulation_time_and_filter_before_gripper_conversion(env, managed):
    import math
    from src.simulation_config.joint_filter import JointTargetFilter
    from src.simulation_config.robot_profile import build_simulation_config, default_robot_profile

    config = build_simulation_config(default_robot_profile())
    env.dt, env.frame_skip = config['dt'], config['frame_skip']
    env.managed_evaluation = managed
    env.joint_target_filter = JointTargetFilter(
        config['joint_command_filters'],
        {joint for joints in config['joint_names_list'] for joint in joints})
    vel0 = [1.5, 20., 10.]
    env.joint_position_command_all = [0., 0., 0.]
    env.joint_velocity_command_all = list(vel0)
    env._apply_control()
    env.robot.data.joint_pos = env.robot.targets.clone()
    def init_target(joint, vel):
        return vel * config['joint_command_filters'][joint]['velocity_lookahead_s']

    arm_prev = init_target(env.joint_names_all[0], vel0[0])
    assert env.get_joint_position(env.joint_names_all[0]) == pytest.approx(arm_prev)
    for side, v0 in [('left', vel0[1]), ('right', vel0[2])]:
        g0 = init_target(f'astribot_gripper_{side}_joint_L1', v0)
        for suffix in SIGNS:
            assert env.get_joint_position(f'astribot_gripper_{side}_joint_{suffix}') == pytest.approx(g0)

    env.real_time_fps = 2.  # Rendering speed must not affect the filter.
    env.joint_position_command_all = [.4, 80., 50.]
    env.joint_velocity_command_all = [0., 0., 0.]
    env._apply_control()
    env.robot.data.joint_pos = env.robot.targets.clone()
    def filtered(joint, prev, target):
        tau = config['joint_command_filters'][joint]['time_constant_s']
        if tau == 0.:
            return target
        alpha = 1. - math.exp(-.01 / tau)
        return prev + alpha * (target - prev)

    assert env.get_joint_position(env.joint_names_all[0]) == pytest.approx(
        filtered(env.joint_names_all[0], arm_prev, .4))
    for side, v0, target in [('left', vel0[1], 80.), ('right', vel0[2], 50.)]:
        prev = init_target(f'astribot_gripper_{side}_joint_L1', v0)
        percent = filtered(f'astribot_gripper_{side}_joint_L1', prev, target)
        for suffix in SIGNS:
            assert env.get_joint_position(f'astribot_gripper_{side}_joint_{suffix}') == pytest.approx(percent)


def test_velocity_mode_uses_each_grippers_feedback_in_dataset_units(env):
    env.joint_position_command_all = [0.37, 50, 75]
    env._apply_control()
    env.robot.data.joint_pos = env.robot.targets.clone()
    env.controller_mode = [1, 2, 2]
    env.joint_velocity_command_all = [0, 20, -30]
    env._apply_control()
    env.robot.data.joint_pos = env.robot.targets.clone()
    assert env.get_joint_position(env.joint_names_all[1]) == pytest.approx(52)
    assert env.get_joint_position(env.joint_names_all[2]) == pytest.approx(72)


def test_sdk_derived_velocity_does_not_shift_gripper_targets_when_compensation_disabled(env):
    env.robot_list = ['astribot_arm_left', 'astribot_gripper_left', 'astribot_gripper_right']
    env.robot_joint_map = {part: [joint] for part, joint in zip(env.robot_list, env.joint_names_all)}
    env.vel_compensation_map = dict(zip(env.robot_list, (True, False, False)))
    env.get_ft_sensor_data = lambda part: None
    env.robot_dict = {}
    for part, position, velocity in zip(env.robot_list, (0.37, 50, 75), (0.2, 750, -320)):
        env.robot_dict[part] = SimpleNamespace(
            publish_joint_states=lambda *args: None,
            get_joint_position_command=lambda position=position: [position],
            get_joint_velocity_command=lambda velocity=velocity: [velocity],
            get_joint_torque_command=lambda: [0.0],
            get_controller_mode=lambda: 1,
        )
    (env.joint_names_all, env.controller_mode, env.joint_position_command_all,
     env.joint_velocity_command_all, env.joint_torque_command_all) = env.update_joint_states()
    assert env.joint_velocity_command_all == [0.2, 0, 0]
    env._apply_control()
    env.robot.data.joint_pos = env.robot.targets.clone()
    assert env.get_joint_position(env.joint_names_all[0]) == pytest.approx(0.39)
    assert env.get_joint_position(env.joint_names_all[1]) == pytest.approx(50)
    assert env.get_joint_position(env.joint_names_all[2]) == pytest.approx(75)


@pytest.mark.parametrize('value', [-0.2, 0, 30, 100.2])
def test_feedback_preserves_direction_and_excursions(env, value):
    for name, idx in env.joint_name_to_index.items():
        expected = value
        if 'gripper' in name:
            expected *= SIGNS[name.rsplit('_', 1)[-1]] * 0.0093
        for field in ('joint_pos', 'joint_vel', 'joint_acc'):
            getattr(env.robot.data, field)[0, idx] = expected
        assert env.get_joint_position(name) == pytest.approx(value)
        assert env.get_joint_velocity(name) == pytest.approx(value)
        assert env.get_joint_acceleration(name) == pytest.approx(value)


def test_managed_eval_preserves_gripper_targets_despite_sdk_velocity(env):
    env.managed_evaluation = True
    env.joint_position_command_all = [.37, 50., 75.]
    env.joint_velocity_command_all = [.2, 750., -320.]
    env.real_time_fps = 2.
    env._apply_control()
    for side, percent in (('left', 50.), ('right', 75.)):
        for suffix, direction in SIGNS.items():
            name = f'astribot_gripper_{side}_joint_{suffix}'
            idx = env.joint_name_to_index[name]
            assert env.robot.targets[0, idx].item() == pytest.approx(percent * direction * .0093)


@pytest.mark.parametrize('left_scale,right_scale', [(.01, .01), (.01, .0085)])
@pytest.mark.parametrize('left,right', [(0, 100), (50, 50), (95, 93)])
def test_profile_calibration_agrees_with_initial_pose_and_feedback(env, left_scale, right_scale, left, right):
    from src.simulation_config.robot_profile import default_robot_profile, RobotProfile
    profile = default_robot_profile().as_dict()
    profile['grippers']['left']['radians_per_percent'] = left_scale
    profile['grippers']['right']['radians_per_percent'] = right_scale
    env.robot_profile_data = profile
    env.managed_evaluation = True
    env.joint_position_command_all = [.37, left, right]
    env._apply_control()
    initial = RobotProfile(profile).sdk_joint_positions({
        'joint_targets_rad': {}, 'gripper_percent': {'left': left, 'right': right}})
    env.robot.data.joint_pos = env.robot.targets.clone()
    for side, percent, scale in [('left', left, left_scale), ('right', right, right_scale)]:
        for suffix, direction in SIGNS.items():
            name = f'astribot_gripper_{side}_joint_{suffix}'
            idx = env.joint_name_to_index[name]
            assert env.robot.targets[0, idx].item() == pytest.approx(initial[name])
            assert env.robot.targets[0, idx].item() == pytest.approx(direction * percent * scale)
            assert env.get_joint_position(name) == pytest.approx(percent)
            env.robot.data.joint_vel[0, idx] = direction * 12 * scale
            env.robot.data.joint_acc[0, idx] = direction * -7 * scale
            assert env.get_joint_velocity(name) == pytest.approx(12)
            assert env.get_joint_acceleration(name) == pytest.approx(-7)


@pytest.mark.parametrize('headless', [False, True])
@pytest.mark.parametrize('cameras', [False, True])
def test_kit_launch_settings_and_lifetime(monkeypatch, headless, cameras):
    import sys
    from contextlib import contextmanager, nullcontext

    globals_ = load_env_class(monkeypatch).__init__.__globals__
    manager = globals_['IsaacLabAppManager']
    events = []

    @contextmanager
    def launch(cfg, args):
        assert cfg is None
        assert args == dict(require_kit=True, visualizer=[] if headless else ['kit'],
                            enable_cameras=cameras, width=640, height=480, device='cuda:1')
        events.append('launch')
        yield
        events.append('close')

    app = object()
    omni = ModuleType('omni')
    omni.kit = ModuleType('omni.kit')
    omni.kit.app = SimpleNamespace(get_app=lambda: app)
    for name, module in [('omni', omni), ('omni.kit', omni.kit), ('omni.kit.app', omni.kit.app)]:
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(globals_, 'launch_simulation', launch)
    monkeypatch.setattr(manager, '_suppress_output', staticmethod(nullcontext))
    monkeypatch.setattr(manager, '_load_isaaclab_modules', lambda: events.append('modules'))
    _, running = manager.get_or_create_app(headless, 640, 480, cameras, 'cuda:1')
    assert running is app and events == ['launch', 'modules']
    manager.release_app()
    assert events == ['launch', 'modules', 'close']


def test_isaac_pose_boundaries_preserve_distinct_quaternion_components(env):
    import numpy as np
    from src.simulation_config.poses import pose_to_isaac

    quaternion = np.array([1., 2., 3., 4.]) / np.sqrt(30)
    external = np.r_[[-.3, .4, .5], quaternion]
    native = torch.tensor([-.3, .4, .5, *quaternion[1:], quaternion[0]])
    np.testing.assert_allclose(pose_to_isaac(external), native.numpy())
    env.robot.data.body_link_pose_w = SimpleNamespace(torch=native.reshape(1, 1, 7))
    env.robot.data.root_link_pose_w = SimpleNamespace(torch=native.reshape(1, 7))
    env.robot.find_bodies = lambda name: ([0], [name])
    np.testing.assert_allclose(env.get_body_pose('wrist'), external)
    np.testing.assert_allclose(env.get_chassis_pose(), external)


def test_parallel_linkage_predictive_tracking_keeps_fingertips_parallel_and_multi_env_safe(env):
    from src.simulation_config.robot_profile import build_simulation_config, default_robot_profile

    config = build_simulation_config(default_robot_profile())
    for side in ('left', 'right'):
        ctrl = config[f'gripper_{side}_control']
        assert ctrl['parallel_linkage']['enabled'] is True
        setattr(env, f'gripper_{side}_control', env._validate_joint_control(f'gripper_{side}_control', ctrl))
    env.dt = 0.01
    env.frame_skip = 1

    # 2-env state: env 0 blocked on object at 80% (qd=0); env 1 fast-closing at 30% with qd=-10 rad/s
    n = env.robot.num_joints
    env.robot.data.joint_pos = torch.zeros(2, n)
    env.robot.data.joint_vel = torch.zeros(2, n)
    idx = env.joint_name_to_index
    scale = env._GRIPPER_RAD_PER_PERCENT  # 0.0093 fallback when robot_profile_data is absent

    # Env 0: left L1 blocked at 80% (-80*scale), R1 blocked at 75% (+75*scale), stationary
    env.robot.data.joint_pos[0, idx['astribot_gripper_left_joint_L1']] = -80.0 * scale
    env.robot.data.joint_pos[0, idx['astribot_gripper_left_joint_R1']] = +75.0 * scale
    env.joint_position_command_all = [0.0, 100.0, 0.0]
    env._apply_control()
    # Proximal jaws still chase 100%, while distal tips track -q_actual so q_prox + q_dist == 0!
    assert env.robot.targets[0, idx['astribot_gripper_left_joint_L1']].item() == pytest.approx(-100.0 * scale)
    assert env.robot.targets[0, idx['astribot_gripper_left_joint_R1']].item() == pytest.approx(+100.0 * scale)
    assert env.robot.targets[0, idx['astribot_gripper_left_joint_L11']].item() == pytest.approx(+80.0 * scale)
    assert env.robot.targets[0, idx['astribot_gripper_left_joint_R11']].item() == pytest.approx(-75.0 * scale)
    assert env.robot.targets[0, idx['astribot_gripper_left_joint_L2']].item() == pytest.approx(-80.0 * scale)
    assert env.robot.targets[0, idx['astribot_gripper_left_joint_R2']].item() == pytest.approx(+75.0 * scale)

    # Env 1: right gripper fast closing at 30% with vel -> 1-step prediction clamped by target
    env.robot.data.joint_pos[1, idx['astribot_gripper_right_joint_L1']] = -30.0 * scale
    env.robot.data.joint_vel[1, idx['astribot_gripper_right_joint_L1']] = -10.0  # -0.10 rad in 10 ms
    env.robot.data.joint_pos[1, idx['astribot_gripper_right_joint_R1']] = +30.0 * scale
    env.robot.data.joint_vel[1, idx['astribot_gripper_right_joint_R1']] = +200.0  # would overshoot 100% -> must clamp!
    row = torch.zeros(n)
    row[idx['astribot_gripper_right_joint_L1']] = 100.0
    env._sync_gripper_joints(row, env_idx=1, step_dt=0.01)
    expected_l1_pred = -30.0 * scale - 0.10
    assert row[idx['astribot_gripper_right_joint_L11']].item() == pytest.approx(-expected_l1_pred)
    assert row[idx['astribot_gripper_right_joint_L2']].item() == pytest.approx(expected_l1_pred)
    # Overshoot on R1 is clamped exactly to +100% target
    assert row[idx['astribot_gripper_right_joint_R11']].item() == pytest.approx(-100.0 * scale)
    assert row[idx['astribot_gripper_right_joint_R2']].item() == pytest.approx(+100.0 * scale)


def test_clamp_dynamic_body_velocities_caps_lin_ang_and_nonfinite(env):
    written = []
    vel = torch.tensor([
        [1.0, 0.0, 0.0, 5.0, 0.0, 0.0],
        [0.0, 2.0, 0.0, 0.0, 10.0, 0.0],
    ], dtype=torch.float32)
    body = SimpleNamespace(
        data=SimpleNamespace(root_link_vel_w=SimpleNamespace(torch=vel)),
        write_root_velocity_to_sim=lambda v: written.append(v.clone()),
    )
    env.scene = {'scene_object_pen': body}
    env.scene_object_keys = {'dynamic': {'pen': 'scene_object_pen'}}

    # Normal velocities remain untouched (no sim write).
    env._clamp_dynamic_body_velocities()
    assert written == []

    # Excessive linear & angular speeds + NaN get clamped/zeroed in one write.
    body.data.root_link_vel_w.torch = torch.tensor([
        [6.0, 8.0, 0.0, 60.0, 80.0, 0.0],
        [float('nan'), 1.0, 0.0, 0.0, 0.0, 1.0],
    ], dtype=torch.float32)
    env._clamp_dynamic_body_velocities()
    assert len(written) == 1
    out = written[0]
    assert torch.isfinite(out).all()
    assert torch.linalg.norm(out[0, :3]).item() == pytest.approx(env._MAX_DYNAMIC_LINEAR_VEL, rel=1e-5)
    assert torch.linalg.norm(out[0, 3:6]).item() == pytest.approx(env._MAX_DYNAMIC_ANGULAR_VEL, rel=1e-5)
    # Direction preserved for row 0 (3:4 ratio).
    assert out[0, 0].item() / out[0, 1].item() == pytest.approx(6.0 / 8.0, rel=1e-5)
    assert out[1, 0].item() == pytest.approx(0.0)
