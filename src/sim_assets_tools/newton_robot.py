"""Author the S1 fingertip merge colliders as explicit convex mesh shapes for Newton."""
import numpy as np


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
            m.GetPrim().CreateAttribute("newton:sdfMaxResolution", Sdf.ValueTypeNames.Int).Set(96)
            bind_pad_material(stage, "/World/FingertipRubber", [m.GetPrim()])
        scope.SetActive(False)
        converted.append(body.GetName())
    if set(converted) != set(fingers):
        raise ValueError(f'Missing S1 fingertip colliders: {set(fingers) - set(converted)}')
    return converted


def write_overlay(path):
    from pxr import Usd
    from src.simulation_config.robot_profile import default_robot_profile
    profile = default_robot_profile()
    source = Usd.Stage.Open(str(profile.model_path))
    source.SetEditTarget(source.GetSessionLayer())
    fingers = [f'astribot_gripper_{side}_Link_{link}' for side in ('left', 'right') for link in ('L11','R11')]
    author_fingers(source, source.GetPrimAtPath(profile.root_path), fingers, True)
    source.GetSessionLayer().defaultPrim = source.GetDefaultPrim().GetName()
    source.GetSessionLayer().Export(str(path))
    reopened = Usd.Stage.Open(str(path))
    if not reopened.GetDefaultPrim():
        raise ValueError('missing default prim on S1 collision layer')
