"""Author explicit S1 collision shapes and gripper linkage constraints for Newton in a USD overlay."""
import numpy as np

GRIPPER_LINKAGE_EQ_SOLREF = (0.005, 1.0)
GRIPPER_LINKAGE_EQ_SOLIMP = [0.95, 0.99, 0.001, 0.5, 2.0]
# (follower, leader, coef1): enforces R1 = -L1 (symmetric jaws), L11 = -L1 and
# R11 = -R1 (parallel four-bar fingertips), and L2 = +L1 / R2 = +R1 (secondary bars).
GRIPPER_LINKAGE_RELATIONS = (
    ('R1', 'L1', -1.0),
    ('L11', 'L1', -1.0),
    ('R11', 'R1', -1.0),
    ('L2', 'L1', 1.0),
    ('R2', 'R1', 1.0),
)


def author_s1_gripper_linkage(root, *, overwrite=True):
    """Author MuJoCo joint equality constraints for symmetric parallel S1 grippers."""
    from pxr import Sdf, Usd, UsdPhysics

    by_name = {
        prim.GetName(): prim
        for prim in Usd.PrimRange(root)
        if prim.IsA(UsdPhysics.RevoluteJoint)
    }
    authored = []
    for side in ('left', 'right'):
        prefix = f'astribot_gripper_{side}_joint_'
        for follower_suf, leader_suf, coef1 in GRIPPER_LINKAGE_RELATIONS:
            follower_name = prefix + follower_suf
            leader_name = prefix + leader_suf
            follower = by_name.get(follower_name)
            leader = by_name.get(leader_name)
            if follower is None or leader is None:
                raise ValueError(f'Missing S1 gripper joint for linkage: {follower_name} -> {leader_name}')
            schemas_meta = follower.GetMetadata('apiSchemas')
            applied = schemas_meta.GetAppliedItems() if schemas_meta else ()
            if not overwrite and 'MjcEqualityJointAPI' in applied:
                continue
            follower.AddAppliedSchema('NewtonMimicAPI')
            follower.AddAppliedSchema('MjcEqualityJointAPI')
            follower.CreateRelationship('newton:mimicJoint').SetTargets([leader.GetPath()])
            follower.CreateAttribute('newton:mimicEnabled', Sdf.ValueTypeNames.Bool).Set(True)
            follower.CreateAttribute('newton:mimicCoef0', Sdf.ValueTypeNames.Float).Set(0.0)
            follower.CreateAttribute('newton:mimicCoef1', Sdf.ValueTypeNames.Float).Set(float(coef1))
            follower.CreateAttribute('mjc:solref', Sdf.ValueTypeNames.DoubleArray,
                                     variability=Sdf.VariabilityUniform).Set(list(GRIPPER_LINKAGE_EQ_SOLREF))
            follower.CreateAttribute('mjc:solimp', Sdf.ValueTypeNames.DoubleArray,
                                     variability=Sdf.VariabilityUniform).Set(list(GRIPPER_LINKAGE_EQ_SOLIMP))
            authored.append(follower_name)
    return authored


def bind_pad_material(stage, path, prims):
    from pxr import UsdPhysics, UsdShade
    material = UsdShade.Material.Define(stage, path)
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(1.6)
    physics.CreateDynamicFrictionAttr(1.4)
    for prim in prims:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")


def author_fingers(stage, root, fingers, full_contact):
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, Vt
    from scipy.spatial import ConvexHull
    cache = UsdGeom.XformCache()
    converted = []
    for body in root.GetChildren():
        if body.GetName() not in fingers:
            continue
        scope = body.GetChild("collisions")
        if not scope or not scope.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if scope.GetAttribute("physics:approximation").Get() != "convexHull":
            raise ValueError(f"Unsupported S1 merge collider: {scope.GetPath()}")
        vertices = []
        inverse = cache.GetLocalToWorldTransform(body).GetInverse()
        for prim in Usd.PrimRange(scope, Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Mesh):
                matrix = np.asarray(cache.GetLocalToWorldTransform(prim) * inverse)
                vertices.append(np.asarray(prim.GetAttribute("points").Get()) @ matrix[:3,:3] + matrix[3,:3])
            elif prim.IsA(UsdGeom.Gprim):
                raise ValueError(f"Unexpected fingertip collider {prim.GetTypeName()} at {prim.GetPath()}")
        if not vertices:
            raise ValueError(f"No fingertip mesh under {scope.GetPath()}")
        all_points = np.unique(np.concatenate(vertices), axis=0)
        hull = ConvexHull(all_points)
        faces = hull.simplices.copy()
        tri = all_points[faces]
        flip = (np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])*hull.equations[:,:3]).sum(1) < 0
        faces[flip] = faces[flip, ::-1]
        ids, remap = np.unique(faces, return_inverse=True)
        m = UsdGeom.Mesh.Define(stage, body.GetPath().AppendChild("NewtonCollision"))
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(all_points[ids].astype(np.float32)))
        m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(remap.ravel().astype(np.int32)))
        m.CreateSubdivisionSchemeAttr("none")
        m.CreatePurposeAttr("guide")
        m.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("none" if full_contact else "convexHull")
        if full_contact:
            # Newton uses this SDF for cloth edge and face contacts on the original finger hull.
            m.GetPrim().AddAppliedSchema("NewtonSDFCollisionAPI")
            m.GetPrim().CreateAttribute("newton:sdfMaxResolution", Sdf.ValueTypeNames.Int).Set(96)
            m.GetPrim().CreateAttribute("mjc:priority", Sdf.ValueTypeNames.Int,
                                        variability=Sdf.VariabilityUniform).Set(1)
            m.GetPrim().CreateAttribute("mjc:solref", Sdf.ValueTypeNames.Float2,
                                        variability=Sdf.VariabilityUniform).Set((0.015, 1.0))
            m.GetPrim().CreateAttribute("mjc:solimp", Sdf.ValueTypeNames.DoubleArray,
                                        variability=Sdf.VariabilityUniform).Set([0.90, 0.96, 0.001, 0.5, 2.0])
            bind_pad_material(stage, "/World/FingertipRubber", [m.GetPrim()])
        scope.SetActive(False)
        converted.append(body.GetName())
    if set(converted) != set(fingers):
        raise ValueError(f'Missing S1 fingertip colliders: {set(fingers) - set(converted)}')
    return converted


def _collision_scopes(root):
    from pxr import Usd, UsdPhysics
    return [prim for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
            if prim.GetName() == 'collisions' and prim.HasAPI(UsdPhysics.CollisionAPI)]


def _author_analytic_colliders(stage, scope, cache):
    from pxr import Usd, UsdGeom, UsdPhysics
    dimensions = {
        'Cylinder': ('radius', 'height', 'axis'),
        'Sphere': ('radius',),
        'Capsule': ('radius', 'height', 'axis'),
        'Cube': ('size',),
    }
    body = scope.GetParent()
    inverse = cache.GetLocalToWorldTransform(body).GetInverse()
    shapes = [prim for prim in Usd.PrimRange(scope, Usd.TraverseInstanceProxies()) if prim.IsA(UsdGeom.Gprim)]
    if not shapes:
        raise ValueError(f'No collision shape under {scope.GetPath()}')
    for index, prim in enumerate(shapes):
        shape_type = prim.GetTypeName()
        if shape_type not in dimensions:
            raise ValueError(f'Unsupported collider {shape_type} at {prim.GetPath()}')
        rel = cache.GetLocalToWorldTransform(prim) * inverse
        matrix = np.asarray(rel)
        axes = matrix[:3, :3]
        scale = np.linalg.norm(axes, axis=1)
        if (not np.isfinite(matrix).all() or not np.allclose(matrix[:, 3], [0, 0, 0, 1], rtol=0, atol=1e-12)
                or not np.allclose(scale, 1, rtol=0, atol=1e-5)):
            raise ValueError(f'Expected a rigid transform with unit scale at {prim.GetPath()}')
        rotation = axes / scale[:, None]
        if np.linalg.det(rotation) < 0 or not np.allclose(rotation @ rotation.T, np.eye(3), rtol=0, atol=1e-5):
            raise ValueError(f'Sheared or reflected collision shape at {prim.GetPath()}')

        name = 'NewtonCollision' if len(shapes) == 1 else f'NewtonCollision_{index}'
        out = stage.DefinePrim(body.GetPath().AppendChild(name), shape_type)
        for attr in dimensions[shape_type]:
            out.GetAttribute(attr).Set(prim.GetAttribute(attr).Get())
        shape = UsdGeom.Gprim(out)
        shape.AddTranslateOp().Set(rel.ExtractTranslation())
        shape.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(rel.GetOrthonormalized().ExtractRotationQuat())
        shape.CreatePurposeAttr('guide')
        shape.CreateVisibilityAttr('invisible')
        UsdPhysics.CollisionAPI.Apply(out)
    scope.SetActive(False)


def author_s1_colliders(stage, root, *, full_contact):
    """Replace all S1 collision scopes in the current edit target."""
    from pxr import UsdGeom, UsdPhysics
    scopes = _collision_scopes(root)
    if len(scopes) != 17:
        raise ValueError(f'Expected 17 S1 collision scopes under {root.GetPath()}, found {len(scopes)}')
    fingers = [f'astribot_gripper_{side}_Link_{link}' for side in ('left', 'right') for link in ('L11','R11')]
    author_fingers(stage, root, fingers, full_contact)
    cache = UsdGeom.XformCache()
    for scope in scopes:
        body = scope.GetParent()
        if body.GetName() not in fingers:
            _author_analytic_colliders(stage, scope, cache)
        if not any(child.GetName().startswith('NewtonCollision') and child.IsA(UsdGeom.Gprim)
                   and child.HasAPI(UsdPhysics.CollisionAPI) for child in body.GetChildren()):
            raise ValueError(f'Missing Newton collider on {body.GetPath()}')
    remaining = _collision_scopes(root)
    if remaining:
        raise ValueError(f'Unconverted S1 collision scopes: {[str(prim.GetPath()) for prim in remaining]}')
    author_s1_gripper_linkage(root, overwrite=True)
    return [scope.GetParent().GetName() for scope in scopes]


def write_overlay(path):
    from pxr import Usd
    from src.simulation_config.robot_profile import default_robot_profile
    profile = default_robot_profile()
    source = Usd.Stage.Open(str(profile.model_path))
    source.SetEditTarget(source.GetSessionLayer())
    root = source.GetPrimAtPath(profile.root_path)
    author_s1_colliders(source, root, full_contact=True)
    source.GetSessionLayer().defaultPrim = source.GetDefaultPrim().GetName()
    source.GetSessionLayer().Export(str(path))
    reopened = Usd.Stage.Open(str(path))
    if not reopened.GetDefaultPrim():
        raise ValueError('missing default prim on S1 collision layer')
