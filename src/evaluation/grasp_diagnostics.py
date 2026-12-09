"""Read-only grasp evidence from the completed Newton physics step."""
import json

import numpy as np

from src.simulation_config.poses import pose_from_isaac


def _array(value, index=None):
    value = getattr(value, 'torch', value)
    if index is not None:
        value = value[index]
    if hasattr(value, 'detach'):
        value = value.detach().cpu()
    return np.asarray(value)


def read_newton_contacts(*, count, capacity, shape0, shape1, shape_body, normals, forces,
                         points, separations, finger_bodies, filter_bodies, possibly_truncated=False):
    """Decode active MJWarp slots into per-finger, per-object evidence using only NumPy.

    Shape indices and body IDs belong to the rigid solver's model (or coupled view).
    Input normals point from shape0 to shape1. Newton's world-frame wrench acts on
    shape0, with force in the first three components. Report normals and friction
    acting on the finger, and retain MJWarp's world midpoint and signed distance.
    """
    if count < 0 or capacity < 0:
        raise ValueError('negative contact count or capacity')
    size = min(count, capacity)
    shape_body = np.asarray(shape_body)
    arrays = [np.asarray(a)[:size] for a in (shape0, shape1, normals, forces, points, separations)]
    shape0, shape1, normals, forces, points, separations = arrays
    if any(len(a) != size for a in arrays):
        raise ValueError('contact count exceeds available buffer capacity')
    for shapes in (shape0, shape1):
        if shapes.ndim != 1 or (size and shapes.dtype.kind not in 'iu'):
            raise ValueError('Newton contact shapes must be integer indices')
        if np.any(shapes < 0) or np.any(shapes >= len(shape_body)):
            raise ValueError('Newton contact shape index out of range')
    if size and (normals.shape != (size, 3) or points.shape != (size, 3) or separations.shape != (size,)
                 or forces.shape not in ((size, 3), (size, 6))):
        raise ValueError('invalid Newton contact vector dimensions')
    body0, body1 = shape_body[shape0.astype(np.intp)], shape_body[shape1.astype(np.intp)]
    result = {}
    for name, finger in finger_bodies.items():
        pairs = []
        for index, target in enumerate(filter_bodies):
            on_first = (body0 == finger) & (body1 == target)
            on_second = (body1 == finger) & (body0 == target)
            contacts, anchors = [], []
            for i in np.flatnonzero(on_first | on_second):
                normal = -normals[i] if on_first[i] else normals[i]
                force = forces[i, :3] if on_first[i] else -forces[i, :3]
                component = float(np.dot(force, normal))
                point = points[i].tolist()
                contacts.append({'normal_force_n': abs(component), 'point_world_m': point,
                                 'normal_world': normal.tolist(), 'separation_m': float(separations[i])})
                anchors.append({'force_world_n': (force - component * normal).tolist(), 'point_world_m': point})
            pairs.append({'sensor_index': 0, 'filter_index': index, 'contacts': contacts,
                          'normal_force_sum_n': sum(c['normal_force_n'] for c in contacts),
                          'friction_anchors': anchors})
        result[name] = {'status': 'ok', 'pairs': pairs, 'capacity': capacity,
                        'possibly_truncated': bool(possibly_truncated or count >= capacity)}
    return result


def _convex_hull(points):
    """Triangulate the collider in its local frame, winding each face outward."""
    from scipy.spatial import ConvexHull
    points = np.asarray(points, dtype=float)
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    a, b, c = points[faces].transpose(1, 0, 2)
    flip = np.sum(np.cross(b - a, c - a) * hull.equations[:, :3], axis=1) < 0
    faces[flip] = faces[flip, ::-1]
    vertices, indices = np.unique(faces, return_inverse=True)
    return {'vertices': points[vertices].tolist(), 'indices': indices.ravel().tolist(),
            'polygons': [{'index_base': 3 * i, 'num_vertices': 3} for i in range(len(faces))]}


class GraspDiagnostics:
    def __init__(self, env, directory, env_id=0):
        import omni.usd
        from pxr import Usd

        self.env = env
        self.env_id = env_id
        self.root = f'/World/envs/env_{env_id}/'
        self.stage = omni.usd.get_context().get_stage()
        self.fingers = [name for name in env.robot.body_names
                        if 'gripper' in name and name.endswith(('_Link_L11', '_Link_R11'))]
        robot = self.stage.GetPrimAtPath(self.root + 'Robot')
        self.body_paths = {prim.GetName(): str(prim.GetPath())
                           for prim in Usd.PrimRange(robot, Usd.TraverseInstanceProxies())
                           if prim.GetName() in self.fingers}
        self.filters = [self.root + spec['name'] for spec in env.scene_object_specs
                        if spec['asset']['physics']['body_type'] == 'dynamic']
        self.failures = {}
        self.finger_bodies = {}
        try:
            self._bind_contacts()
        except Exception as error:
            self.failures = dict.fromkeys(self.fingers, str(error))
        self.metadata = {
            'status': 'ok' if self.finger_bodies and not self.failures else 'unavailable_or_partial',
            'errors': self.failures, 'finger_paths': self.body_paths, 'filter_paths': self.filters,
            'filter_scope': 'dynamic scene bodies only',
            'contact_source': ('Newton MJWarp solved rigid contacts from the last physics substep. World normals point '
                               'from object to finger. Normal magnitude and tangential force on the finger '
                               'are in N. Both use the contact midpoint in world meters. Negative distance '
                               'indicates penetration. Capacity is shared across worlds.'),
            'torque_note': 'implicit_pd_estimate is Isaac Lab pre-step PD estimate, NOT measured grip force',
            'state_units': 'SI; joint positions rad for revolute, m for prismatic; quaternions wxyz',
            'controls': {name: getattr(env, name) for name in env._CONTROL_PATTERNS},
            'geometry': str(directory / 'collision_geometry.json'),
        }
        geometry = self._geometry()
        with (directory / 'collision_geometry.json').open('x', encoding='utf-8') as stream:
            json.dump(geometry, stream, allow_nan=False)
        self.metadata['geometry_status'] = geometry['status']
        self.cloth_settings = {spec['name']: spec['asset']['material_config']
                               for spec in env.scene_object_specs if spec['asset']['physics']['body_type'] == 'cloth'}
        self.cloth_entries = {name: entry for name, entry in env.scene_object_keys.get('deformable', {}).items()
                              if name in self.cloth_settings}
        self.cloth_hulls, self.cloth_geometry_error = {}, None
        if self.cloth_entries:
            from .cloth_grasp_diagnostics import compile_finger_hulls
            self.metadata['cloth_proximity_note'] = (
                'Geometric candidates from current nodes and convex hulls of finger colliders; '
                'cloth-only offset bands, excluding rigid collider offsets. Offset '
                'half-spaces overestimate proximity at corners. Counts are NOT '
                'contact forces or proof of grasp. Gap is a closing-axis projection.')
            try:
                self.cloth_hulls = {name: compile_finger_hulls(geometry['bodies'][name])
                                    for name in self.fingers}
            except Exception as error:
                self.cloth_geometry_error = str(error)

    def _bind_contacts(self):
        from newton import Contacts
        from isaaclab_newton.physics import NewtonManager
        if not self.filters:
            raise ValueError('scene has no dynamic objects to monitor')
        coupled = NewtonManager._solver
        if hasattr(coupled, 'entry_state'):
            self.solver = coupled.solver('rigid')
            model = coupled.view('rigid')
            self.state = lambda: coupled.entry_state('rigid')
        else:
            self.solver = coupled
            model = NewtonManager.get_model()
            self.state = NewtonManager.get_state_0
        ids = {label: i for i, label in enumerate(model.body_label)}
        self.filter_bodies = [ids[path] for path in self.filters]
        self.shape_body = model.shape_body.numpy()
        # The pipeline may reuse its contacts on the next substep. Decode into a dedicated output buffer.
        self.contacts = Contacts(self.solver.get_max_contact_count(), 0, device=model.device,
                                 requested_attributes={'force'})
        for name in self.fingers:
            path = self.body_paths.get(name)
            if path in ids:
                self.finger_bodies[name] = ids[path]
            else:
                self.failures[name] = f'No Newton rigid body for fingertip {name} at {path}'

    def _read_contacts(self):
        from isaaclab_newton.physics import NewtonManager
        data = self.solver.mjw_data
        buf = self.contacts
        self.solver.update_contacts(buf, self.state())
        count = int(buf.rigid_contact_count.numpy()[0])
        size = min(count, buf.rigid_contact_max)
        if size > 0:
            shape0 = buf.rigid_contact_shape0[0:size].numpy()
            shape1 = buf.rigid_contact_shape1[0:size].numpy()
            normals = buf.rigid_contact_normal[0:size].numpy()
            forces = buf.force[0:size].numpy()
            points = data.contact.pos[0:size].numpy()
            separations = data.contact.dist[0:size].numpy()
        else:
            # Warp 1.17.0 raises TypeError when converting an empty slice to NumPy.
            shape0 = shape1 = np.empty(0, dtype=np.int32)
            normals = points = np.empty((0, 3), dtype=np.float32)
            forces = np.empty((0, 6), dtype=np.float32)
            separations = np.empty(0, dtype=np.float32)
        # MJWarp caps incoming candidates before filtering immovable pairs, so
        # its compacted contact count alone can miss a capacity limit.
        outer = NewtonManager.get_contacts()
        limited = (outer is not None and int(outer.rigid_contact_count.numpy()[0])
                   >= min(outer.rigid_contact_max, buf.rigid_contact_max))
        return read_newton_contacts(
            count=count, capacity=buf.rigid_contact_max, shape_body=self.shape_body,
            shape0=shape0, shape1=shape1, normals=normals, forces=forces,
            points=points, separations=separations,
            finger_bodies=self.finger_bodies, filter_bodies=self.filter_bodies,
            possibly_truncated=limited or data.nefc.numpy()[self.env_id] >= data.njmax)

    def _sample_cloth(self, finger_poses):
        from .cloth_grasp_diagnostics import sample_cloth_grasp
        result = {}
        for name, entry in self.cloth_entries.items():
            try:
                if self.cloth_geometry_error:
                    raise RuntimeError(self.cloth_geometry_error)
                if 'view' in entry:
                    points = _array(entry['view'].get_positions()).reshape(-1, 3)
                else:
                    points = _array(self.env.scene[entry['key']].data.nodal_pos_w.torch[self.env_id])
                settings = self.cloth_settings[name]
                result[name] = {}
                for side in ('left', 'right'):
                    names = {key: f'astribot_gripper_{side}_Link_{key}' for key in ('L11', 'R11')}
                    result[name][side] = sample_cloth_grasp(
                        points, {key: finger_poses[value] for key, value in names.items()},
                        {key: self.cloth_hulls[value] for key, value in names.items()},
                        settings.get('rest_offset_m', settings.get('rest_offset')),
                        settings.get('contact_offset_m', settings.get('contact_offset')))
            except Exception as error:
                result[name] = {'status': 'unavailable', 'error': str(error)}
        return result

    def _geometry(self):
        """Export convex hulls of active USD collision meshes in collider coordinates."""
        from pxr import Usd, UsdGeom, UsdPhysics
        bodies = {**self.body_paths, **{path.rsplit('/', 1)[-1]: path for path in self.filters}}
        result = {'status': 'ok', 'source': 'Convex hull of each active USD physics collision mesh',
                  'coordinates': 'vertices in collider local frame; row-vector USD collider_to_body matrix',
                  'bodies': {}}
        cache = UsdGeom.XformCache()
        for name, path in bodies.items():
            body = self.stage.GetPrimAtPath(path)
            entry = {'path': path, 'colliders': []}
            result['bodies'][name] = entry
            try:
                inverse = cache.GetLocalToWorldTransform(body).GetInverse()
                for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
                    if not (prim.IsActive() and prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI)):
                        continue
                    if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
                        continue
                    mesh = UsdGeom.Mesh(prim)
                    points = np.asarray(mesh.GetPointsAttr().Get())
                    used = np.unique(mesh.GetFaceVertexIndicesAttr().Get())
                    entry['colliders'].append({
                        'path': str(prim.GetPath()),
                        'approximation': str(prim.GetAttribute('physics:approximation').Get()),
                        'collider_to_body': np.asarray(cache.GetLocalToWorldTransform(prim) * inverse).tolist(),
                        'hulls': [_convex_hull(points[used])],
                    })
                if not entry['colliders']:
                    entry['error'] = 'No active collision mesh on monitored body'
                    result['status'] = 'partial'
            except Exception as error:
                entry['error'] = str(error)
                result['status'] = 'partial'
        return result

    def sample(self, reset=False):
        robot = self.env.robot
        data = robot.data
        finger_poses = {
            name: pose_from_isaac(_array(data.body_link_pose_w, (self.env_id, robot.body_names.index(name)))).tolist()
            for name in self.fingers
        }
        objects = {}
        for name, key in self.env.scene_object_keys['dynamic'].items():
            body = self.env.scene[key].data
            pose = pose_from_isaac(_array(body.root_link_pose_w, self.env_id))
            objects[name] = pose.tolist() + _array(body.root_com_vel_w, self.env_id).tolist()
        result = {'status': 'ok', 'joint_names': list(robot.joint_names),
                  'joints': {key: _array(getattr(data, attr), self.env_id).tolist() for key, attr in (
                      ('position', 'joint_pos'), ('velocity', 'joint_vel'),
                      ('position_target', 'joint_pos_target'), ('velocity_target', 'joint_vel_target'))},
                  'finger_pose_world': finger_poses, 'objects': objects,
                  'contacts': {name: {'status': 'unavailable', 'error': error}
                               for name, error in self.failures.items()}}
        if self.cloth_entries:
            result['cloth_proximity'] = self._sample_cloth(result['finger_pose_world'])
        if reset:
            result['contacts'] = {'status': 'not_sampled', 'reason': 'reset has no completed physics step'}
            return result
        result['joints']['implicit_pd_estimate'] = _array(data.applied_torque, self.env_id).tolist()
        if objects and self.finger_bodies:
            try:
                result['contacts'].update(self._read_contacts())
            except Exception as error:
                for name in self.finger_bodies:
                    result['contacts'][name] = {'status': 'unavailable', 'error': str(error)}
        if not result['contacts'] or any(v['status'] != 'ok' for v in result['contacts'].values()):
            result['status'] = 'partial'
        return result
