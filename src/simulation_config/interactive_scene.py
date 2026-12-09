"""Validate Studio placements and resolve them with the launch-time geometry rules."""
from collections import defaultdict
import copy
import math

from .isaac_scene_config import vector
from .scene_assets import resolve_scene_objects, validate_reset_yaw_range_degrees
from .task_reset import sample_task_objects


class SceneRequestError(ValueError):
    """A scene edit was rejected before any simulator state was written."""


def _quaternion(values):
    quat = vector(values, 4, 'quaternion_wxyz')
    norm = math.hypot(*quat)
    if abs(norm - 1) > 1e-3:
        raise ValueError('quaternion_wxyz must have unit norm')
    return [v / norm for v in quat]


def _surface_name(value):
    parts = value.split('.') if isinstance(value, str) else []
    if len(parts) != 2 or not all(parts):
        raise ValueError('expected a named support surface such as table.tabletop')
    return value


def validate_poses(poses, *, placements=True):
    if not isinstance(poses, dict):
        raise ValueError('expected an object mapping names to poses')
    if placements and not poses:
        raise ValueError('poses must be non-empty')
    result = {}
    for name, pose in poses.items():
        if not isinstance(name, str) or not name:
            raise ValueError('expected a scene object name')
        if not placements or not isinstance(pose, dict):
            values = vector(pose, 7, 'pose_world')
            result[name] = values[:3] + _quaternion(values[3:])
            continue
        if (set(pose) - {'frame', 'xy', 'quaternion_wxyz', 'yaw', 'grounding', 'clearance'}
                or pose.get('grounding') != 'geometry_min'
                or ('yaw' in pose and 'quaternion_wxyz' in pose)):
            raise ValueError('invalid surface placement')
        clearance = pose.get('clearance', 0.)
        if type(clearance) not in (int, float) or not math.isfinite(clearance) or clearance < 0:
            raise ValueError('clearance must be finite and nonnegative')
        if 'yaw' in pose:
            half = vector([pose['yaw']], 1, 'yaw')[0] / 2
            quat = [math.cos(half), 0., 0., math.sin(half)]
        else:
            quat = _quaternion(pose.get('quaternion_wxyz', [1., 0., 0., 0.]))
        result[name] = dict(frame=_surface_name(pose.get('frame')), xy=vector(pose.get('xy'), 2, 'xy'),
                            quaternion_wxyz=quat, grounding='geometry_min', clearance=clearance)
    return result


def validate_settle_steps(value):
    if type(value) is not int or not 0 <= value <= 100:
        raise ValueError('settle_steps must be an integer in [0, 100]')


def validate_randomization(*, seed=None, objects=None, surface=None, min_separation=0.05, yaw_range_degrees=None):
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError('seed must be a nonnegative integer')
    if objects is not None and (not isinstance(objects, list) or not objects
            or not all(isinstance(n, str) and n for n in objects) or len(set(objects)) != len(objects)):
        raise ValueError('objects must be a non-empty list of unique names')
    if surface is not None:
        _surface_name(surface)
    if type(min_separation) not in (int, float) or not math.isfinite(min_separation) or min_separation < 0:
        raise ValueError('min_separation must be finite and nonnegative')
    if yaw_range_degrees is not None:
        validate_reset_yaw_range_degrees(yaw_range_degrees)


def _has_surface(scene, frame):
    owner, _, key = frame.partition('.')
    asset = scene.get('objects', {}).get(owner, {}).get('asset', {})
    return asset.get('physics', {}).get('body_type') in ('static', 'kinematic') and key in asset.get('surfaces', {})


def _with_current_support(scene, frame, read_kinematic_pose):
    owner = frame.partition('.')[0]
    obj = scene.get('objects', {}).get(owner, {})
    if read_kinematic_pose is None or obj.get('asset', {}).get('physics', {}).get('body_type') != 'kinematic':
        return scene
    # Geometry and usable bounds come from the task. A movable pad's transform
    # comes from physics, including edits made at earlier paused boundaries.
    pose = read_kinematic_pose(owner)
    placement = dict(frame='world', position=pose[:3], quaternion_wxyz=_quaternion(pose[3:]))
    return {**scene, 'objects': {**scene['objects'], owner: {**obj, 'placement': placement}}}


def resolve_interactive_poses(scene, specs, runtime, poses, *, placements=True, read_kinematic_pose=None):
    poses = validate_poses(poses, placements=placements)
    sampled = {}
    needs_resolution = any(isinstance(p, dict) for p in poses.values())
    if needs_resolution:
        if not scene:
            raise ValueError('surface placement requires a configured scene')
        scene = copy.deepcopy(scene)
    assets = {spec['name']: spec for spec in specs}
    for name, pose in poses.items():
        if name not in assets:
            raise ValueError(f'unknown scene object: {name}')
        body = assets[name]['asset']['physics']['body_type']
        if body == 'static':
            raise ValueError(f'static object cannot be moved at runtime: {name}')
        if name not in runtime.get('deformable' if body == 'cloth' else body, {}):
            raise ValueError(f'object is unavailable in the scene: {name}')
        nodal = assets[name].get('initial_nodal_state')
        sampled[name] = {'initial_nodal_state': nodal} if nodal else {}
        if isinstance(pose, dict):
            if not _has_surface(scene, pose['frame']):
                raise ValueError(f'unknown support surface: {pose["frame"]}')
            if pose['frame'].partition('.')[0] not in poses:
                scene = _with_current_support(scene, pose['frame'], read_kinematic_pose)
            scene['objects'][name]['placement'] = {**pose, **sampled[name]}
        else:
            sampled[name]['pose_world'] = pose
            if needs_resolution:
                scene['objects'][name]['placement'] = dict(frame='world', position=pose[:3], quaternion_wxyz=pose[3:])
    if needs_resolution:
        resolved, _ = resolve_scene_objects(scene)
        for item in resolved:
            if item['name'] in sampled:
                sampled[item['name']]['pose_world'] = item['pose_world']
    return sampled


def sample_interactive_objects(scene, reset, rng, *, objects, surface, min_separation, yaw_range_degrees,
                               read_kinematic_pose=None):
    if reset is not None and objects is None and surface is None:
        scene = _with_current_support(scene, reset['placement']['surface'], read_kinematic_pose)
        return sample_task_objects(scene, reset, rng)
    scene = copy.deepcopy(scene)
    movable = {name: obj for name, obj in (scene or {}).get('objects', {}).items()
               if obj.get('asset', {}).get('physics', {}).get('body_type')
               in ('dynamic', 'articulation', 'deformable', 'cloth', 'cable')}
    groups = defaultdict(list)
    names = movable.keys() if objects is None else objects
    for name in names:
        if name not in movable:
            raise ValueError(f'cannot randomize scene object: {name}')
        placement = movable[name]['placement']
        frame = surface or placement.get('frame', 'table.tabletop')
        if surface is None and not _has_surface(scene, frame):
            if objects is None:
                continue
            frame = 'table.tabletop'
        groups[frame].append(name)
        placement.update(frame=frame, grounding='geometry_min',
                         reset_yaw_range_degrees=yaw_range_degrees or [-180., 180.])
        placement.pop('reset_xy_samples', None)
        placement.pop('reset_xy_bounds', None)
    if not groups:
        raise ValueError('no movable objects on a support surface')
    sampled = {}
    for frame, names in groups.items():
        spec = {'objects': names, 'placement': {'type': 'uniform_on_surface', 'surface': frame,
                                               'min_separation': min_separation}}
        sample_scene = _with_current_support(scene, frame, read_kinematic_pose)
        sampled.update(sample_task_objects(sample_scene, spec, rng))
    return sampled
