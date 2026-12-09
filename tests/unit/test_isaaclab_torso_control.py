"""Check isolated feedforward and validation without starting ROS or Isaac."""
from types import SimpleNamespace
import re

import pytest
import torch

from tests.unit.test_isaaclab_gripper import load_env_class


@pytest.mark.parametrize('fixed_base,expected_index', [(True, 1), (False, 7)])
def test_gravity_force_uses_dof_index_and_floating_base_offset(monkeypatch, fixed_base, expected_index):
    cls = load_env_class(monkeypatch)
    env = object.__new__(cls)
    env.joint_name_to_index = {'astribot_torso_joint_1': 1}
    forces = torch.arange(10, dtype=torch.float32).reshape(1, -1)
    env.robot = SimpleNamespace(
        is_fixed_base=fixed_base,
        data=SimpleNamespace(gravity_compensation_forces=SimpleNamespace(torch=forces)),
    )
    assert env._torso_joint_1_gravity_effort().item() == expected_index


@pytest.mark.parametrize('enabled,scale,expected', [(True, 0.5, 15.0), (True, 0, 0), (False, 1, 0)])
def test_feedforward_is_scaled_and_written_only_to_torso(monkeypatch, enabled, scale, expected):
    cls = load_env_class(monkeypatch)
    env = object.__new__(cls)
    env.device = 'cpu'
    env.gravity_compensation = enabled
    env.torso_joint_1_control = {'gravity_compensation_scale': scale}
    env.joint_name_to_index = {'astribot_torso_joint_1': 1}
    env.controller_mode = []
    env.robot = SimpleNamespace(num_joints=3, is_fixed_base=True,
                               data=SimpleNamespace(gravity_compensation_forces=SimpleNamespace(
                                   torch=torch.tensor([[0., 30., 0.]]))))
    env.robot.set_joint_position_target = lambda target: None
    writes = []
    env.robot.set_joint_effort_target = lambda target, joint_ids: writes.append((target.clone(), joint_ids))
    env._apply_control()
    assert len(writes) == 1
    assert writes[0][1] == [1]
    assert writes[0][0].shape == (1, 1)
    assert writes[0][0].item() == expected


@pytest.mark.parametrize('settings', [
    {'stiffness': -1}, {'damping': float('nan')},
    {'gravity_compensation_scale': float('inf')}, {'effort_limit': 0}, {'unknown': 1},
])
def test_invalid_control_settings_fail(monkeypatch, settings):
    cls = load_env_class(monkeypatch)
    with pytest.raises(ValueError):
        cls._validate_torso_joint_1_control(settings)


def test_switching_trials_updates_physics_and_effort_diagnostics_only_for_torso(monkeypatch):
    cls = load_env_class(monkeypatch)
    env = object.__new__(cls)
    env.device = 'cpu'
    env.joint_name_to_index = {'astribot_torso_joint_1': 2}
    writes = []
    env.robot = SimpleNamespace()
    for name in ('write_joint_stiffness_to_sim', 'write_joint_damping_to_sim',
                 'write_joint_effort_limit_to_sim', 'set_joint_effort_target'):
        setattr(env.robot, name, lambda value, joint_ids, name=name: writes.append((name, value.clone(), joint_ids)))
    env.configure_torso_joint_1({'stiffness': 3200, 'damping': 160, 'gravity_compensation_scale': 0.5})
    assert writes[0][1].item() == 3200
    assert writes[1][1].item() == 160
    assert writes[2][1].item() == 400
    assert all(ids == [2] for _, _, ids in writes)
    assert writes[-1][1].item() == 0  # Clear the previous trial's feedforward.


@pytest.mark.parametrize('fixed_base', [True, False])
def test_three_torso_scales_use_one_force_snapshot_and_clear_disabled_joint(monkeypatch, fixed_base):
    cls = load_env_class(monkeypatch)
    env = object.__new__(cls)
    env.device = 'cpu'
    env.gravity_compensation = True
    env.controller_mode = []
    env.joint_name_to_index = {f'astribot_torso_joint_{i}': i for i in (1, 2, 3)}
    for i, scale in enumerate((1.1, 0.9, 0), start=1):
        setattr(env, f'torso_joint_{i}_control', {'gravity_compensation_scale': scale})
    forces = torch.zeros((1, 10))
    offset = 0 if fixed_base else 6
    forces[0, 1 + offset] = -50
    forces[0, 2 + offset] = 80
    snapshots, writes = [], []
    class GravityForces:
        @property
        def torch(self):
            snapshots.append(True)
            return forces
    env.robot = SimpleNamespace(
        num_joints=4, is_fixed_base=fixed_base,
        data=SimpleNamespace(gravity_compensation_forces=GravityForces()),
        set_joint_position_target=lambda value: None,
        set_joint_effort_target=lambda value, joint_ids: writes.append((value.item(), joint_ids)),
    )
    env._apply_control()
    assert len(snapshots) == 1
    assert [ids for _, ids in writes] == [[1], [2], [3]]
    assert [value for value, _ in writes] == pytest.approx([-55, 72, 0])


@pytest.mark.parametrize('name,settings', [
    ('torso_joint_2_control', {'stiffness': -1}),
    ('torso_joint_3_control', {'damping': float('nan')}),
    ('gripper_left_control', {'velocity_limit_sim': 0}),
    ('gripper_right_control', {'velocity_limit_sim': float('inf')}),
    ('gripper_left_control', {'velocity_limit': 16}),
    ('head_control', {}),
])
def test_invalid_torso_and_gripper_overrides_fail(monkeypatch, name, settings):
    cls = load_env_class(monkeypatch)
    with pytest.raises(ValueError):
        cls._validate_joint_control(name, settings)


def test_gripper_trial_updates_all_six_signed_dofs_and_preserves_other_side(monkeypatch):
    cls = load_env_class(monkeypatch)
    env = object.__new__(cls)
    env.device = 'cpu'
    names = [f'astribot_gripper_{side}_joint_{suffix}'
             for side in ('left', 'right') for suffix in cls._GRIPPER_JOINT_DIRECTIONS]
    env.joint_name_to_index = {name: i for i, name in enumerate(names)}
    writes = []
    env.robot = SimpleNamespace()
    for method in ('write_joint_stiffness_to_sim', 'write_joint_damping_to_sim',
                   'write_joint_effort_limit_to_sim', 'write_joint_velocity_limit_to_sim',
                   'set_joint_effort_target'):
        setattr(env.robot, method, lambda value, joint_ids, method=method:
                writes.append((method, value.clone(), joint_ids)))
    env.configure_joint_control('gripper_left_control', {'velocity_limit_sim': 16})
    assert all(ids == list(range(6)) and value.shape == (1, 6) for _, value, ids in writes)
    assert writes[-2][0] == "write_joint_velocity_limit_to_sim"
    assert writes[-2][1].tolist() == [[16] * 6]
    assert writes[-1][1].count_nonzero() == 0
    env.configure_joint_control('gripper_left_control', {})
    assert writes[-2][0] == "write_joint_velocity_limit_to_sim"
    assert writes[-2][1].tolist() == [[1] * 6]  # No trial leakage.


def test_actuator_patterns_partition_torso_and_both_grippers(monkeypatch):
    cls = load_env_class(monkeypatch)
    excluded = '|'.join(cls._CONTROL_PATTERNS.values())
    all_other = f'^(?!(?:{excluded})$).*$'
    names = [f'astribot_torso_joint_{i}' for i in (1, 2, 3, 4)]
    names += [f'astribot_gripper_{side}_joint_{suffix}'
              for side in ('left', 'right') for suffix in cls._GRIPPER_JOINT_DIRECTIONS]
    names += ['astribot_head_joint_1', 'astribot_arm_left_joint_1']
    names += [f'astribot_arm_{side}_joint_{i}' for side in ('left', 'right') for i in range(1, 8)]
    for joint in names:
        groups = [name for name, pattern in cls._CONTROL_PATTERNS.items()
                  if re.fullmatch(pattern, joint)]
        assert len(groups) + bool(re.fullmatch(all_other, joint)) == 1


def test_arm_override_preserves_defaults_and_updates_only_selected_joint(monkeypatch):
    cls = load_env_class(monkeypatch)
    assert cls._validate_joint_control('arm_left_joint_7_control', {}) == {
        'stiffness': 800., 'damping': 40., 'effort_limit': 400.}
    env = object.__new__(cls)
    env.device = 'cpu'
    env.joint_name_to_index = {'astribot_arm_left_joint_7': 13, 'astribot_arm_right_joint_7': 20}
    env.robot = SimpleNamespace()
    writes = []
    for method in ('write_joint_stiffness_to_sim', 'write_joint_damping_to_sim',
                   'write_joint_effort_limit_to_sim', 'set_joint_effort_target'):
        setattr(env.robot, method, lambda value, joint_ids: writes.append((value.clone(), joint_ids)))
    env.configure_joint_control('arm_left_joint_7_control', {'stiffness': 1200, 'damping': 60})
    assert all(ids == [13] for _, ids in writes)
    assert writes[0][0].item() == 1200
    assert writes[1][0].item() == 60


@pytest.mark.parametrize('name', ['head_joint_1', 'head_joint_2', 'torso_joint_4'])
def test_remaining_angular_drives_are_independent_and_keep_original_defaults(monkeypatch, name):
    cls = load_env_class(monkeypatch)
    values = cls._validate_joint_control(name + '_control', {})
    assert (values['stiffness'], values['damping'], values['effort_limit']) == (800., 40., 400.)
    matches = [key for key, pattern in cls._CONTROL_PATTERNS.items()
               if re.fullmatch(pattern, 'astribot_' + name)]
    assert matches == [name + '_control']


def test_optional_head_and_arm_gravity_compensation_applies_only_when_configured(monkeypatch):
    cls = load_env_class(monkeypatch)
    assert cls._validate_joint_control('head_joint_2_control', {'gravity_compensation_scale': 4.25}) == {
        'stiffness': 800., 'damping': 40., 'effort_limit': 400., 'gravity_compensation_scale': 4.25}
    assert cls._validate_joint_control('arm_left_joint_1_control', {'gravity_compensation_scale': 3.2}) == {
        'stiffness': 800., 'damping': 40., 'effort_limit': 400., 'gravity_compensation_scale': 3.2}
    with pytest.raises(ValueError):
        cls._validate_joint_control('head_joint_2_control', {'gravity_compensation_scale': -0.5})
    env = object.__new__(cls)
    env.device = 'cpu'
    env.gravity_compensation = True
    env.controller_mode = []
    env.joint_name_to_index = {
        'astribot_torso_joint_1': 0,
        'astribot_head_joint_2': 1,
        'astribot_arm_left_joint_1': 2,
    }
    env.torso_joint_1_control = {'gravity_compensation_scale': 1.5}
    env.head_joint_2_control = {'gravity_compensation_scale': 4.0}
    env.arm_left_joint_1_control = {'gravity_compensation_scale': 2.5}
    forces = torch.tensor([[-10., -1.5, -4.0]])
    writes = []
    env.robot = SimpleNamespace(
        num_joints=3, is_fixed_base=True,
        data=SimpleNamespace(gravity_compensation_forces=SimpleNamespace(torch=forces)),
        set_joint_position_target=lambda value: None,
        set_joint_effort_target=lambda value, joint_ids: writes.append((value.item(), joint_ids)),
    )
    env._apply_control()
    assert [ids for _, ids in writes] == [[0], [1], [2]]
    assert [v for v, _ in writes] == pytest.approx([-15.0, -6.0, -10.0])


def test_gripper_parallel_linkage_validation_split_drives_and_signed_limits(monkeypatch):
    import math
    cls = load_env_class(monkeypatch)
    for bad in (
        {'armature': -0.01},
        {'parallel_linkage': {'enabled': 'yes'}},
        {'parallel_linkage': {'enabled': True, 'unknown_key': 1.0}},
        {'parallel_linkage': {'enabled': True, 'distal_effort_limit': 0.0}},
        {'parallel_linkage': {'enabled': True, 'distal_armature': -0.1}},
        {'parallel_linkage': {'enabled': True, 'secondary_armature': -0.1}},
        {'parallel_linkage': {'enabled': True, 'min_angle_deg': 60.0, 'max_angle_deg': 10.0}},
    ):
        with pytest.raises(ValueError):
            cls._validate_joint_control('gripper_left_control', bad)

    valid = cls._validate_joint_control('gripper_left_control', {
        'armature': 0.02,
        'parallel_linkage': {'enabled': True, 'distal_armature': 0.20, 'secondary_armature': 0.12},
    })
    assert valid['armature'] == pytest.approx(0.02)
    assert valid['parallel_linkage']['distal_armature'] == pytest.approx(0.20)
    assert valid['parallel_linkage']['secondary_armature'] == pytest.approx(0.12)

    env = object.__new__(cls)
    env.device = 'cpu'
    env.num_envs = 2
    names = [f'astribot_gripper_{side}_joint_{suffix}'
             for side in ('left', 'right') for suffix in cls._GRIPPER_JOINT_DIRECTIONS]
    env.joint_name_to_index = {name: i for i, name in enumerate(names)}
    writes = []
    env.robot = SimpleNamespace()
    for method in ('write_joint_stiffness_to_sim', 'write_joint_damping_to_sim',
                   'write_joint_effort_limit_to_sim', 'write_joint_velocity_limit_to_sim',
                   'write_joint_position_limit_to_sim', 'set_joint_effort_target'):
        setattr(env.robot, method, lambda value, joint_ids, method=method:
                writes.append((method, value.clone(), list(joint_ids))))

    env.configure_joint_control('gripper_left_control', {
        'stiffness': 150.0, 'damping': 5.0, 'effort_limit': 6.0, 'velocity_limit_sim': 14.0,
        'parallel_linkage': {
            'enabled': True,
            'distal_stiffness': 2500.0, 'distal_damping': 35.0, 'distal_effort_limit': 100.0, 'distal_velocity_limit_sim': 20.0,
            'secondary_stiffness': 1500.0, 'secondary_damping': 20.0, 'secondary_effort_limit': 60.0, 'secondary_velocity_limit_sim': 20.0,
            'min_angle_deg': -0.5, 'max_angle_deg': 60.5,
        },
    })
    # Only left gripper indices (0..5) should be touched, across num_envs=2
    assert all(all(0 <= j < 6 for j in ids) for _, _, ids in writes)
    kp_writes = [(val, ids) for m, val, ids in writes if m == 'write_joint_stiffness_to_sim']
    assert len(kp_writes) == 3
    assert kp_writes[0][0].shape == (2, 2) and kp_writes[0][0][0, 0].item() == pytest.approx(150.0)
    assert kp_writes[1][0].shape == (2, 2) and kp_writes[1][0][0, 0].item() == pytest.approx(2500.0)
    assert kp_writes[2][0].shape == (2, 2) and kp_writes[2][0][0, 0].item() == pytest.approx(1500.0)
    lim_writes = [(val, ids) for m, val, ids in writes if m == 'write_joint_position_limit_to_sim']
    assert len(lim_writes) == 1
    lim_val, lim_ids = lim_writes[0]
    assert lim_val.shape == (2, 6, 2)
    l1_pos = lim_ids.index(env.joint_name_to_index['astribot_gripper_left_joint_L1'])
    l11_pos = lim_ids.index(env.joint_name_to_index['astribot_gripper_left_joint_L11'])
    assert lim_val[0, l1_pos].tolist() == pytest.approx([math.radians(-60.5), math.radians(0.5)])
    assert lim_val[0, l11_pos].tolist() == pytest.approx([math.radians(-0.5), math.radians(60.5)])


def test_optional_joint_friction_validation_and_runtime_write(monkeypatch):
    cls = load_env_class(monkeypatch)
    for bad in ({'friction': -0.1}, {'friction': float('nan')}, {'friction': float('inf')}):
        with pytest.raises(ValueError):
            cls._validate_joint_control('torso_joint_4_control', bad)

    valid = cls._validate_joint_control('torso_joint_4_control', {'friction': 24.0, 'armature': 1.6})
    assert valid['friction'] == pytest.approx(24.0)
    assert valid['armature'] == pytest.approx(1.6)
    assert cls._validate_joint_control('head_joint_1_control', {'friction': 0.0})['friction'] == 0.0

    env = object.__new__(cls)
    env.device = 'cpu'
    env.joint_name_to_index = {'astribot_torso_joint_4': 3, 'astribot_head_joint_1': 20}
    writes = []
    env.robot = SimpleNamespace()
    for method in ('write_joint_stiffness_to_sim', 'write_joint_damping_to_sim',
                   'write_joint_effort_limit_to_sim', 'write_joint_armature_to_sim',
                   'write_joint_friction_coefficient_to_sim', 'set_joint_effort_target'):
        setattr(env.robot, method, lambda value, joint_ids, method=method:
                writes.append((method, value.clone(), list(joint_ids))))
    env.configure_joint_control('torso_joint_4_control', {'stiffness': 1200.0, 'damping': 80.0, 'armature': 1.6, 'friction': 24.0})
    fric_writes = [(val, ids) for m, val, ids in writes if m == 'write_joint_friction_coefficient_to_sim']
    arm_writes = [(val, ids) for m, val, ids in writes if m == 'write_joint_armature_to_sim']
    assert len(fric_writes) == 1 and fric_writes[0][1] == [3] and fric_writes[0][0].item() == pytest.approx(24.0)
    assert len(arm_writes) == 1 and arm_writes[0][1] == [3] and arm_writes[0][0].item() == pytest.approx(1.6)

    from src.simulation_config.robot_profile import RobotProfile, build_simulation_config
    import json
    from pathlib import Path
    raw = json.loads(Path('config/robots/astribot_s1.json').read_text())
    raw['simulation_overrides'] = {'head_joint_1_control': {'armature': 0.8, 'friction': 4.8}}
    merged = build_simulation_config(RobotProfile(raw))
    assert merged['head_joint_1_control']['armature'] == pytest.approx(0.8)
    assert merged['head_joint_1_control']['friction'] == pytest.approx(4.8)
