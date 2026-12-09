"""Instantiate prebuilt physics layers and access their native Isaac Lab state."""
import numpy as np

from .poses import pose_from_isaac, pose_to_isaac, quat_wxyz_to_xyzw


def _spawn_newton_support_usd(prim_path, cfg, translation=None, orientation=None, **kwargs):
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file
    from isaaclab.sim.utils import clone
    from pxr import UsdGeom, UsdPhysics

    @clone
    def spawn(prim_path, cfg, translation, orientation, **kwargs):
        prim = spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation, **kwargs)
        supports = prim.GetChild('Supports')
        if supports:
            collision = prim.GetChild('Collision')
            col_points = (UsdGeom.Mesh(collision).GetPointsAttr().Get()
                          if collision and collision.IsA(UsdGeom.Mesh) else None)
            panels = [child for child in supports.GetChildren() if child.IsA(UsdGeom.Mesh)]
            for panel in panels:
                # Non-rectangular mesh panels (such as circular mouse pads) stay exact triangle
                # meshes to avoid SDF-vs-ConvexHull phantom penetrations on broad flat panels;
                # rectangular tabletops are authored as analytic UsdGeom.Cube boxes in _phys.usd.
                UsdPhysics.MeshCollisionAPI.Apply(panel).CreateApproximationAttr('none')
            if len(panels) == 1 and col_points is not None:
                panel_points = UsdGeom.Mesh(panels[0]).GetPointsAttr().Get()
                if panel_points is not None and len(panel_points) == len(col_points) and panel_points == col_points:
                    # Single-mesh pads bake identical geometry into Supports/panel_0 and Collision.
                    # Keep Supports/panel_0 active (used by cloth/towel hooks) and disable the duplicate.
                    collision.SetActive(False)
        return prim

    return spawn(prim_path, cfg, translation, orientation, **kwargs)


def attach_scene_objects(scene_cfg, specifications):
    """The Isaac USD file spawner authors a reference at each placed instance."""
    runtime = {key: {} for key in ('static', 'kinematic', 'dynamic', 'articulation', 'deformable', 'cable')}
    if not specifications:
        return runtime
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg, CableObjectCfg, DeformableObjectCfg, RigidObjectCfg
    from isaaclab.sim import UsdFileCfg
    classes = {'static': AssetBaseCfg, 'kinematic': RigidObjectCfg, 'dynamic': RigidObjectCfg,
               'articulation': ArticulationCfg, 'cloth': DeformableObjectCfg,
               'deformable': DeformableObjectCfg, 'cable': CableObjectCfg}
    for spec in specifications:
        name, asset, pose = spec['name'], spec['asset'], spec['pose_world']
        body = asset['physics']['body_type']
        cls = classes[body]
        path = '{ENV_REGEX_NS}/' + name
        spawn_kwargs = {'usd_path': asset['usd_path'], 'scale': tuple(spec['scale'])}
        if asset.get('kind', 'none') == 'none' and body in ('static', 'kinematic'):
            spawn_kwargs['func'] = _spawn_newton_support_usd
        cfg_kwargs = {'prim_path': path, 'spawn': UsdFileCfg(**spawn_kwargs),
                      'init_state': cls.InitialStateCfg(pos=tuple(pose[:3]), rot=tuple(quat_wxyz_to_xyzw(pose[3:])))}
        if body == 'articulation':
            cfg_kwargs['actuators'] = {}
        cfg = cls(**cfg_kwargs)
        key = 'scene_object_' + name
        if body == 'static':
            runtime['static'][name] = '/World/envs/env_{env_id}/' + name
        elif body in ('dynamic', 'kinematic', 'articulation'):
            runtime[body][name] = key
        else:
            group = 'cable' if body == 'cable' else 'deformable'
            runtime[group][name] = {
                'key': key,
                'initial_pose': pose,
                **({'initial_nodal_state': spec['initial_nodal_state']} if 'initial_nodal_state' in spec else {}),
            }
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
    for kind in ('dynamic', 'kinematic', 'articulation'):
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
        if kind in ('dynamic', 'articulation'):
            body.write_root_velocity_to_sim(velocity)
        if kind == 'articulation':
            jpos = body.data.default_joint_pos.torch
            jvel = body.data.default_joint_vel.torch * 0
            body.write_joint_state_to_sim(jpos, jvel)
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
        if kind in ('dynamic', 'articulation'):
            body.write_root_velocity_to_sim(body.data.default_root_vel.torch * 0)
        if kind == 'articulation':
            body.write_joint_state_to_sim(body.data.default_joint_pos.torch,
                                          body.data.default_joint_vel.torch * 0)
        body.reset()
    if runtime.get('deformable'):
        from .isaac_deformable_object import reset_deformable_wave
        reset_deformable_wave(scene, runtime['deformable'], samples)


def read_scene_object_states(scene, runtime, *, env_id=0):
    objects = {}
    for name, entry in runtime.get('cable', {}).items():
        body = scene[entry['key']]
        poses = body.data.segment_pose_w.torch[env_id].cpu().numpy()
        objects[name] = {'source': 'isaaclab_cable_object', 'pose_world': pose_from_isaac(poses[0]).tolist(),
                         'segment_poses_xyzw': poses.tolist(),
                         'segment_velocities': body.data.segment_velocity_w.torch[env_id].cpu().tolist()}
    if runtime.get('deformable'):
        from .isaac_deformable_object import read_deformable_states
        objects.update(read_deformable_states(scene, runtime['deformable'], env_id=env_id))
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
            quaternion = transform.RemoveScaleShear().ExtractRotationQuat()
            objects[name] = {'pose_world': [*transform.ExtractTranslation(), quaternion.GetReal(),
                                           *quaternion.GetImaginary()], 'source': 'isaac_usd_stage'}
    for name, key, kind in _rigid_body_keys(runtime):
        src_name = 'isaaclab_articulation' if kind == 'articulation' else 'isaaclab_rigid_object'
        objects[name] = {'pose_world': pose_from_isaac(scene[key].data.root_link_pose_w.torch[env_id].cpu().numpy()).tolist(),
                         'source': src_name}
    if getattr(scene, 'num_envs', 1) > 1:
        origin = scene.env_origins[env_id].cpu().numpy()
        for obj in objects.values():
            if obj.get('source') == 'isaaclab_deformable_object':
                continue
            obj['pose_world'][:3] = (np.asarray(obj['pose_world'][:3]) - origin).tolist()
    return objects
