import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.evaluation.grasp_diagnostics import GraspDiagnostics, read_newton_contacts
from src.evaluation.cloth_grasp_diagnostics import compile_finger_hulls, sample_cloth_grasp


@pytest.fixture
def contact_buffer():
    # Two active contacts with opposite slot order, followed by an unused slot.
    return dict(count=2, capacity=3, shape_body=[8, 1, 3],
                shape0=[1, 0, -1], shape1=[0, 1, -1],
                normals=[[0, 1, 0], [0, -1, 0], [0, 0, 0]],
                forces=[[1, -4, 3, 5, 6, 7], [-2, 6, -3, 8, 9, 10], [0] * 6],
                points=[[1, 2, 3], [4, 5, 6], [0, 0, 0]], separations=[-.01, .02, 0],
                finger_bodies={'left': 1, 'right': 3}, filter_bodies=[8, 42])


def test_newton_contacts_project_wrench_onto_finger_and_filter_bodies(contact_buffer):
    result = read_newton_contacts(**contact_buffer)
    left, empty = result['left']['pairs']
    assert left['contacts'] == [
        dict(normal_force_n=4, point_world_m=[1, 2, 3], normal_world=[0, -1, 0], separation_m=-.01),
        dict(normal_force_n=6, point_world_m=[4, 5, 6], normal_world=[0, -1, 0], separation_m=.02)]
    assert left['friction_anchors'] == [
        dict(force_world_n=[1, 0, 3], point_world_m=[1, 2, 3]),
        dict(force_world_n=[2, 0, 3], point_world_m=[4, 5, 6])]
    assert left['normal_force_sum_n'] == 10
    assert empty['filter_index'] == 1 and empty['normal_force_sum_n'] == 0
    assert all(pair['contacts'] == [] for pair in result['right']['pairs'])
    assert result['left']['capacity'] == 3 and not result['left']['possibly_truncated']


@pytest.mark.parametrize('count,capacity,upstream,truncated', [
    (0, 3, False, False), (1, 3, True, True), (2, 2, False, True), (5, 2, False, True)])
def test_newton_contact_truncation(contact_buffer, count, capacity, upstream, truncated):
    contact_buffer.update(count=count, capacity=capacity, possibly_truncated=upstream)
    contact_buffer['forces'] = np.asarray(contact_buffer['forces'])[:, :3]
    result = read_newton_contacts(**contact_buffer)['left']
    assert result['possibly_truncated'] is truncated
    assert len(result['pairs'][0]['contacts']) == min(count, capacity)


@pytest.mark.parametrize('overrides,error', [
    ({'count': -1}, 'negative'), ({'capacity': -1}, 'negative'),
    ({'points': [[1, 2, 3]]}, 'capacity'), ({'shape0': [-1, 0]}, 'out of range'),
    ({'shape1': [0, 3]}, 'out of range'), ({'shape0': [1., 0.]}, 'integer'),
    ({'forces': [[0, 0], [0, 0]]}, 'dimensions')])
def test_newton_contacts_reject_invalid_buffers(contact_buffer, overrides, error):
    with pytest.raises(ValueError, match=error):
        read_newton_contacts(**{**contact_buffer, **overrides})


def test_read_contacts_with_zero_active_contacts(monkeypatch):
    manager = SimpleNamespace(get_contacts=lambda: None)
    monkeypatch.setitem(sys.modules, 'isaaclab_newton.physics', SimpleNamespace(NewtonManager=manager))
    slots = MagicMock()
    slots.__getitem__.return_value.numpy.side_effect = TypeError(
        "int() argument must be a string, a bytes-like object or a real number, not 'array'")
    zero = SimpleNamespace(numpy=lambda: np.array([0], dtype=np.int32))
    sampler = GraspDiagnostics.__new__(GraspDiagnostics)
    sampler.contacts = SimpleNamespace(rigid_contact_count=zero, rigid_contact_max=4,
                                       rigid_contact_shape0=slots, rigid_contact_shape1=slots,
                                       rigid_contact_normal=slots, force=slots)
    data = SimpleNamespace(contact=SimpleNamespace(pos=slots, dist=slots), nefc=zero, njmax=4)
    sampler.solver = SimpleNamespace(mjw_data=data, update_contacts=lambda buf, state: None)
    sampler.state = lambda: None
    sampler.env_id = 0
    sampler.shape_body = [1, 3, 8]
    sampler.finger_bodies = {'left': 1, 'right': 3}
    sampler.filter_bodies = [8]

    result = sampler._read_contacts()
    for finger in sampler.finger_bodies:
        assert result[finger]['status'] == 'ok'
        assert [pair['contacts'] for pair in result[finger]['pairs']] == [[]]
    slots.__getitem__.assert_not_called()


def box_finger():
    vertices = [[x, y, z] for x in (-.01, .01) for y in (-.01, .01) for z in (-.01, .01)]
    faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1],
             [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    return {'colliders': [{'collider_to_body': np.eye(4).tolist(), 'hulls': [{
        'vertices': vertices, 'indices': sum(faces, []),
        'polygons': [{'index_base': i * 4, 'num_vertices': 4} for i in range(6)]}]}]}


def proximity_fixture():
    # Inner faces are at +/-2 mm. All distances are in meters.
    poses = {'L11': [.012, 0, 0, 1, 0, 0, 0], 'R11': [-.012, 0, 0, 1, 0, 0, 0]}
    hulls = {key: compile_finger_hulls(box_finger()) for key in poses}
    return poses, hulls


def test_cloth_proximity_distinguishes_empty_single_and_bilateral_candidates():
    poses, hulls = proximity_fixture()
    points = np.array([[0, 0, 0], [.024, 0, 0], [.1, 0, 0], [.012, 0, 0]])
    result = sample_cloth_grasp(points, poses, hulls, .003, .006)
    assert result['closing_axis_gap_m'] == pytest.approx(.004)
    assert result['rest_candidates'] == {'L11': 3, 'R11': 1, 'both': 1}
    assert result['between_fingers_candidates'] == 1
    assert result['inside_hull_particles'] == {'L11': 1, 'R11': 0}
    empty = sample_cloth_grasp(points[2:3], poses, hulls, .003, .006)
    assert empty['rest_candidates'] == {'L11': 0, 'R11': 0, 'both': 0}
    assert empty['between_fingers_candidates'] == 0


def test_cloth_proximity_is_invariant_under_world_rotation_and_translation():
    from src.simulation_config.glb_geometry import rotation_matrix
    poses, hulls = proximity_fixture()
    points = np.array([[0, 0, 0], [.024, 0, 0], [.1, 0, 0]])
    expected = sample_cloth_grasp(points, poses, hulls, .003, .006)
    q = [np.sqrt(.5), 0, 0, np.sqrt(.5)]
    rotation = rotation_matrix(q)
    offset = np.array([2., -1., 3.])
    moved = {key: [*(np.array(pose[:3]) @ rotation.T + offset), *q]
             for key, pose in poses.items()}
    actual = sample_cloth_grasp(points @ rotation.T + offset, moved, hulls, .003, .006)
    assert actual.pop('closing_axis_gap_m') == pytest.approx(expected.pop('closing_axis_gap_m'))
    assert actual == expected


def test_cooked_collider_transform_and_disconnected_hulls_are_preserved():
    body = box_finger()
    body['colliders'][0]['collider_to_body'][3][0] = .1
    body['colliders'] += box_finger()['colliders']
    hulls = compile_finger_hulls(body)
    assert len(hulls) == 2
    np.testing.assert_allclose(hulls[0]['vertices'].mean(0), [.1, 0, 0], atol=1e-12)
    from src.evaluation.cloth_grasp_diagnostics import _plane_clearance
    # Do not fill the empty space between disconnected hulls with a new hull.
    values = _plane_clearance(np.array([[.05, 0, 0], [.1, 0, 0]]), hulls, .006)
    assert np.isinf(values[0]) and values[1] == pytest.approx(-.01)


def test_corner_proximity_is_explicitly_conservative_and_invalid_data_is_rejected():
    poses, hulls = proximity_fixture()
    # This corner is sqrt(3)*2 mm from the box: the 3 mm plane-band test
    # intentionally reports a candidate, not an exact Euclidean contact.
    result = sample_cloth_grasp(np.array([[.024, .012, .012]]), poses, hulls, .003, .006)
    assert result['rest_candidates']['L11'] == 1
    assert result['rest_candidates']['both'] == 0
    with pytest.raises(ValueError, match='finite'):
        sample_cloth_grasp(np.array([[np.nan, 0, 0]]), poses, hulls, .003, .006)
    with pytest.raises(ValueError, match='no cooked'):
        compile_finger_hulls({'colliders': []})


def test_live_cloth_sampler_uses_current_particles_and_reports_missing_view():
    poses, hulls = proximity_fixture()
    sampler = GraspDiagnostics.__new__(GraspDiagnostics)
    sampler.env_id = 0
    sampler.cloth_geometry_error = None
    points = np.array([[0., 0, 0]])
    sampler.cloth_entries = {'tshirt': {'view': SimpleNamespace(get_positions=lambda: points)}}
    sampler.cloth_settings = {'tshirt': {'rest_offset': .003, 'contact_offset': .006}}
    sampler.cloth_hulls = {f'astribot_gripper_{side}_Link_{key}': hulls[key]
                           for side in ('left', 'right') for key in poses}
    world_poses = {f'astribot_gripper_{side}_Link_{key}': poses[key]
                   for side in ('left', 'right') for key in poses}
    assert sampler._sample_cloth(world_poses)['tshirt']['left']['rest_candidates']['both'] == 1
    points[:] = [1, 1, 1]
    assert sampler._sample_cloth(world_poses)['tshirt']['left']['rest_candidates']['both'] == 0
    # Both reset and completed-step trace records must carry the new evidence.
    body_names = list(world_poses)
    data = SimpleNamespace(body_link_pose_w=np.array([[world_poses[name] for name in body_names]])[..., [0, 1, 2, 4, 5, 6, 3]],
                           **{key: np.empty((1, 0)) for key in (
                               'joint_pos', 'joint_vel', 'joint_pos_target',
                               'joint_vel_target', 'applied_torque')})
    sampler.env = SimpleNamespace(robot=SimpleNamespace(
        data=data, joint_names=[], body_names=body_names), scene_object_keys={'dynamic': {}})
    sampler.fingers, sampler.failures, sampler.finger_bodies = body_names, {}, {}
    for reset in (True, False):
        assert sampler.sample(reset=reset)['cloth_proximity']['tshirt']['left']['rest_candidates']['both'] == 0
    del sampler.cloth_entries['tshirt']['view']
    assert sampler._sample_cloth(world_poses)['tshirt']['status'] == 'unavailable'


def test_deformable_cloth_sampler_reads_selected_world_live_nodes():
    poses, hulls = proximity_fixture()
    sampler = GraspDiagnostics.__new__(GraspDiagnostics)
    sampler.env_id = 1
    sampler.cloth_geometry_error = None
    points = np.array([[[1., 1, 1]], [[0., 0, 0]]])
    body = SimpleNamespace(data=SimpleNamespace(nodal_pos_w=SimpleNamespace(torch=points)))
    sampler.env = SimpleNamespace(scene={'cloth_asset': body})
    sampler.cloth_entries = {'towel': {'key': 'cloth_asset'}}
    sampler.cloth_settings = {'towel': {'rest_offset_m': .003, 'contact_offset_m': .006}}
    world_poses = {}
    sampler.cloth_hulls = {}
    for side in ('left', 'right'):
        for key in poses:
            name = f'astribot_gripper_{side}_Link_{key}'
            world_poses[name] = poses[key]
            sampler.cloth_hulls[name] = hulls[key]
    def both():
        result = sampler._sample_cloth(world_poses)['towel']
        return [result[side]['rest_candidates']['both'] for side in ('left', 'right')]
    assert both() == [1, 1]
    points[1] = [1, 1, 1]
    assert both() == [0, 0]
