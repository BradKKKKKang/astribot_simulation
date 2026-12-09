"""Prepare metric USD geometry for this single-table experiment."""
import hashlib
import json
from pathlib import Path

import numpy as np

from src.simulation_config.scene_assets import transformed_primitives

ROOT = Path(__file__).resolve().parents[2]
TABLE_PROFILE = ROOT / "config/assets/white_table.json"
SCENE = ROOT / "config/scenes/penholder.json"
SOURCE_SHA = "c07b7d7068cdc890798fff8763fe507a4fed5a4640fab6243da06511fe569aa3"
DT = 0.01
SUBSTEPS = 4
SETTLE_STEPS = 200
DEMO_BACKENDS = ("vbd", "agipc")
AREAL_DENSITY = 0.18  # kg/m2, assumed for this experiment
THICKNESS = 0.001     # m
FINGERS = ("astribot_gripper_right_Link_L11", "astribot_gripper_right_Link_R11")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def stage_with_root(path, name):
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/" + name).GetPrim())
    return stage


def surface_topology(points, faces):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError("The shell requires triangular faces")
    if faces.min() < 0 or faces.max() >= len(points) or not np.isfinite(points).all():
        raise ValueError("Invalid shell vertices or face indices")
    triangles = points[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                    triangles[:, 2] - triangles[:, 0]), axis=1) / 2
    if np.min(areas) <= 0 or len(np.unique(np.sort(faces, axis=1), axis=0)) != len(faces):
        raise ValueError("Degenerate or duplicate shell face")
    directed = np.column_stack((faces.ravel(), np.roll(faces, -1, axis=1).ravel()))
    edges, inverse, incidence = np.unique(np.sort(directed, axis=1), axis=0,
                                          return_inverse=True, return_counts=True)
    winding = np.bincount(inverse.ravel(), weights=np.sign(directed[:, 1] - directed[:, 0]))
    if np.any(incidence > 2) or np.any(winding[incidence == 2]) or not np.any(incidence == 1):
        raise ValueError("Expected a consistently wound manifold shell with a boundary")
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(points), len(points)))
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("Disconnected shell or unreferenced vertex")
    return areas, edges, incidence


def prepare(source, out):
    from pxr import Sdf, Usd, UsdGeom, Vt

    if source.resolve() == (out / "white_cloth.usdc").resolve():
        raise ValueError("Choose a different directory for the prepared white cloth")
    if sha(source) != SOURCE_SHA:
        raise ValueError("Unexpected white cloth input digest")
    out.mkdir(parents=True, exist_ok=True)
    src = Usd.Stage.Open(str(source.resolve()))
    mesh = UsdGeom.Mesh.Get(src, "/root/Mesh")
    if not mesh or UsdGeom.GetStageUpAxis(src) != "Z":
        raise ValueError("Expected Z-up /root/Mesh")
    points = np.asarray(mesh.GetPointsAttr().Get()) * UsdGeom.GetStageMetersPerUnit(src)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    if not np.all(counts == 3):
        raise ValueError("The white cloth simulation surface must be triangulated")
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    areas, edges, incidence = surface_topology(points, faces)
    stage = stage_with_root(out / "white_cloth.usdc", "Cloth")
    Sdf.CopySpec(src.GetRootLayer(), mesh.GetPath(), stage.GetRootLayer(), Sdf.Path("/Cloth/Visual"))
    visual = UsdGeom.Mesh.Get(stage, "/Cloth/Visual")
    visual.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    visual.GetExtentAttr().Set([tuple(points.min(0).tolist()), tuple(points.max(0).tolist())])
    visual.CreateSubdivisionSchemeAttr("none")
    visual.CreateDoubleSidedAttr(True)
    visual.CreateDisplayColorPrimvar().Set([(0.94, 0.94, 0.94)])
    stage.GetRootLayer().Save()

    bounds, background = prepare_table(out)
    # -90 deg yaw maps the long source X axis onto world -Y. The right-hand
    # hem then faces the robot. Keep the authored rest shape and all UV seams.
    cloth_rotation = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
    world = points @ cloth_rotation.T
    spawn = [bounds[0, 0] - 0.045 - world[:, 0].min(), -0.045,
             bounds[1, 2] + 0.004 - world[:, 2].min()]
    return write_inputs(out, "white_cloth", SOURCE_SHA, points, faces, areas, edges, incidence,
                        bounds, background, spawn, [0., 0., -2**-0.5, 2**-0.5], AREAL_DENSITY, THICKNESS)


def prepare_table(out, *, solid_top=False):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
    from src.simulation_config.glb_geometry import rotation_matrix
    table = json.loads(TABLE_PROFILE.read_text())
    table["source"]["path"] = str(TABLE_PROFILE.parent / table["source"]["path"])
    # Bake the calibrated table placement into its static meshes.
    scene = json.loads(SCENE.read_text())["overrides"]
    placement = scene["objects"]["table"]["placement"]
    rotation = rotation_matrix(placement["quaternion_wxyz"])
    primitives = transformed_primitives(table)
    center_z = -min(p["vertices"][:, 2].min() for p in primitives)
    table_center = np.array([*placement["xy"], center_z])
    stage = stage_with_root(out / "table.usdc", "Table")
    material = UsdShade.Material.Define(stage, "/Table/Material")
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(table["physics"]["friction"])
    physics.CreateDynamicFrictionAttr(table["physics"]["friction"])
    for i, primitive in enumerate(primitives):
        v = primitive["vertices"] @ rotation.T + table_center
        m = UsdGeom.Mesh.Define(stage, f"/Table/Part_{i}")
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v.astype(np.float32)))
        f = primitive["faces"].astype(np.int32)
        m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, np.int32)))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.ravel()))
        m.CreateSubdivisionSchemeAttr("none")
        m.CreateDisplayColorPrimvar().Set([(0.78, 0.78, 0.78)])
        is_top = primitive["node"] == table["surfaces"]["tabletop"]["geometry_node"]
        if is_top:
            bounds = np.stack((v.min(0), v.max(0)))
        if is_top and solid_top:
            # Use the measured panel bounds for the solid tabletop contact shape.
            collider = UsdGeom.Cube.Define(stage, "/Table/TabletopContact")
            collider.CreateSizeAttr(1.)
            collider.AddTranslateOp().Set(Gf.Vec3d(*bounds.mean(axis=0)))
            collider.AddScaleOp().Set(Gf.Vec3f(*(bounds[1] - bounds[0]).tolist()))
            collider.CreatePurposeAttr("guide")
            collider.CreateVisibilityAttr("invisible")
            # A stationary body can be owned by MJWarp and supplied to VBD as a rigid proxy.
            UsdPhysics.RigidBodyAPI.Apply(collider.GetPrim()).CreateKinematicEnabledAttr(True)
        else:
            collider = m
            if solid_top:
                # Newton's full-surface contact pipeline checks every participating rigid mesh.
                collider.GetPrim().CreateAttribute("newton:sdfMaxResolution", Sdf.ValueTypeNames.Int).Set(32)
        UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(collider.GetPrim()).Bind(material, materialPurpose="physics")
    stage.GetRootLayer().Save()
    return bounds, scene["simulation"]["background"]["usd_path"]


def write_inputs(out, name, digest, points, faces, areas, edges, incidence,
                 bounds, background, spawn, rotation, density, thickness):
    np.savez_compressed(out / "mesh.npz", points=points, faces=faces, edges=edges,
                        boundary=np.unique(edges[incidence == 1]), areas=areas)
    meta = dict(asset_name=name, source_sha256=digest, vertices=len(points), triangles=len(faces),
                boundary_edges=int(np.count_nonzero(incidence == 1)),
                area_m2=float(areas.sum()), assumed_mass_kg=float(areas.sum()) * density,
                thickness_m=thickness, areal_density_kg_m2=density,
                table_bounds=bounds.tolist(), cloth_position=spawn,
                cloth_rotation_xyzw=rotation,
                background=background,
                files={name: sha(out / name) for name in ("mesh.npz", "table.usdc", f"{name}.usdc")})
    meta["newton_convex_bodies"] = prepare_newton_robot(out, towel=name == "navy_towel")
    meta["files"]["robot_newton.usda"] = sha(out / "robot_newton.usda")
    write_json(out / "asset.json", meta)
    return meta


def prepare_newton_robot(out, *, towel=False):
    """Compose the robot with explicit Newton colliders on all 17 S1 links."""
    import os
    from src.simulation_config.robot_profile import default_robot_profile
    profile = default_robot_profile()
    stage = stage_with_root(out / "robot_newton.usda", "World")
    stage.GetDefaultPrim().GetReferences().AddReference(os.path.relpath(profile.model_path, out))
    root = stage.GetPrimAtPath(profile.root_path)
    from src.sim_assets_tools.newton_robot import author_s1_colliders
    converted = author_s1_colliders(stage, root, full_contact=towel)
    stage.GetRootLayer().Save()
    return converted
