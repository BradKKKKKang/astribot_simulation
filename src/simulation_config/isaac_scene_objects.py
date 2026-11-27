"""Instantiate prebuilt physics layers and access their native Isaac Lab state."""
import numpy as np

from .poses import pose_from_isaac, pose_to_isaac, quat_wxyz_to_xyzw


def attach_scene_objects(scene_cfg, specifications):
    """The Isaac USD file spawner authors a reference at each placed instance."""
    runtime = {key: {} for key in ('static', 'kinematic', 'dynamic', 'deformable', 'cable')}
    if not specifications:
        return runtime
    from isaaclab.assets import AssetBaseCfg, CableObjectCfg, DeformableObjectCfg, RigidObjectCfg
    from isaaclab.sim import UsdFileCfg
    classes = {'static': AssetBaseCfg, 'kinematic': RigidObjectCfg, 'dynamic': RigidObjectCfg, 'cloth': DeformableObjectCfg,
               'deformable': DeformableObjectCfg, 'cable': CableObjectCfg}
    for spec in specifications:
        name, asset, pose = spec['name'], spec['asset'], spec['pose_world']
        body = asset['physics']['body_type']
        cls = classes[body]
        path = '{ENV_REGEX_NS}/' + name
        cfg = cls(prim_path=path, spawn=UsdFileCfg(usd_path=asset['usd_path'], scale=tuple(spec['scale'])),
                  init_state=cls.InitialStateCfg(pos=tuple(pose[:3]), rot=tuple(quat_wxyz_to_xyzw(pose[3:]))))
        key = 'scene_object_' + name
        if body == 'static':
            runtime['static'][name] = '/World/envs/env_{env_id}/' + name
        elif body in ('dynamic', 'kinematic'):
            runtime[body][name] = key
        else:
            if asset['preset'] == 'physx_xpbd':
                cfg.cloning_contexts = ('isaaclab.cloner:UsdReplicateContext',)
            group = 'cable' if body == 'cable' else 'deformable'
            runtime[group][name] = {'key': key, 'initial_pose': pose}
        setattr(scene_cfg, key, cfg)
    return runtime


def reset_cable(body, initial, target):
    from scipy.spatial.transform import Rotation
    poses = body.data.default_segment_pose_w.torch.clone()
    if target is not None:
        delta = Rotation.from_quat(quat_wxyz_to_xyzw(target[3:])) * Rotation.from_quat(
            quat_wxyz_to_xyzw(initial[3:])).inv()
        poses[..., :3] = ((poses[..., :3] - poses.new_tensor(initial[:3])) @
                          poses.new_tensor(delta.as_matrix().T) + poses.new_tensor(target[:3]))
        orientations = delta * Rotation.from_quat(poses[..., 3:].cpu().numpy().reshape(-1, 4))
        poses[..., 3:] = poses.new_tensor(orientations.as_quat()).reshape_as(poses[..., 3:])
    body.write_segment_pose_to_sim_index(segment_pose=poses)
    body.write_segment_velocity_to_sim_index(segment_velocity=body.data.default_segment_velocity_w.torch * 0)
    body.reset()


def _rigid_body_keys(runtime):
    for kind in ('dynamic', 'kinematic'):
        for name, key in runtime.get(kind, {}).items():
            yield name, key, kind


def reset_scene_objects(scene, runtime, *, sampled=None):
    for name, entry in runtime.get('cable', {}).items():
        if sampled is None or name in sampled:
            reset_cable(scene[entry['key']], entry['initial_pose'], sampled[name]['pose_world'] if sampled else None)
    if runtime.get('deformable'):
        from .isaac_deformable_object import reset_deformable_objects
        reset_deformable_objects(scene, runtime['deformable'], sampled)
    for name, key, kind in _rigid_body_keys(runtime):
        if sampled is not None and name not in sampled:
            continue
        body = scene[key]
        pose = body.data.default_root_pose.torch
        velocity = body.data.default_root_vel.torch
        if sampled is not None:
            pose = pose.new_tensor(pose_to_isaac(sampled[name]['pose_world'])).reshape(1, 7)
            velocity = velocity.new_zeros(velocity.shape)
        body.write_root_pose_to_sim(pose)
        if kind == 'dynamic':
            body.write_root_velocity_to_sim(velocity)
        body.reset()


def reset_rigid_wave(scene, runtime, samples):
    for name, key, kind in _rigid_body_keys(runtime):
        body = scene[key]
        pose = body.data.default_root_pose.torch.clone()
        for i, sample in samples.items():
            if name in sample:
                pose[i] = pose.new_tensor(pose_to_isaac(sample[name]['pose_world']))
        pose[:, :3] += scene.env_origins
        body.write_root_pose_to_sim(pose)
        if kind == 'dynamic':
            body.write_root_velocity_to_sim(body.data.default_root_vel.torch * 0)
        body.reset()


def read_scene_object_states(scene, runtime, *, env_id=0):
    objects = {}
    for name, entry in runtime.get('cable', {}).items():
        body = scene[entry['key']]
        poses = body.data.segment_pose_w.torch[0].cpu().numpy()
        objects[name] = {'source': 'isaaclab_cable_object', 'pose_world': pose_from_isaac(poses[0]).tolist(),
                         'segment_poses_xyzw': poses.tolist(),
                         'segment_velocities': body.data.segment_velocity_w.torch[0].cpu().tolist()}
    if runtime.get('deformable'):
        from .isaac_deformable_object import read_deformable_states
        objects.update(read_deformable_states(scene, runtime['deformable']))
    if runtime['static']:
        import omni.usd
        from pxr import UsdGeom
        stage = omni.usd.get_context().get_stage()
        cache = UsdGeom.XformCache()
        for name, path in runtime['static'].items():
            prim = stage.GetPrimAtPath(path.format(env_id=env_id))
            if not prim:
                continue
            transform = cache.GetLocalToWorldTransform(prim)
            quaternion = transform.ExtractRotationQuat()
            objects[name] = {'pose_world': [*transform.ExtractTranslation(), quaternion.GetReal(),
                                           *quaternion.GetImaginary()], 'source': 'isaac_usd_stage'}
    for name, key, _ in _rigid_body_keys(runtime):
        objects[name] = {'pose_world': pose_from_isaac(scene[key].data.root_link_pose_w.torch[env_id].cpu().numpy()).tolist(),
                         'source': 'isaaclab_rigid_object'}
    if getattr(scene, 'num_envs', 1) > 1:
        origin = scene.env_origins[env_id].cpu().numpy()
        for obj in objects.values():
            obj['pose_world'][:3] = (np.asarray(obj['pose_world'][:3]) - origin).tolist()
    return objects
