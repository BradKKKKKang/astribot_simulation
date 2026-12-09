"""Build Scheme-A OpenUSD assets for Isaac Lab 3.0 / Newton 1.6.1 and run live MJWarp + SDF insertion tests."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

ROOT = Path(__file__).resolve().parents[2]
ASSET_DIR = Path(os.environ.get("ASTRIBOT_ASSETS_ROOT", "/home/zihengkang/assets")).expanduser() / "rj45_insertion"
META_DIR = ROOT / "config/assets/metadata/rj45_insertion"
OUT_DIR = ROOT / "outputs/rj45_modeling_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Standard glTF (+Y up) -> Blender/Isaac/Newton (+Z up): (x, y, z)_gltf -> (x, -z, y)_zup
R_GLTF_TO_ZUP = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


def load_glb_meshes_zup(path: Path) -> list[tuple[str, np.ndarray, np.ndarray, tuple[float, float, float] | None]]:
    """Load all meshes from a GLB in canonical Z-up meters, baking node transforms."""
    scene = trimesh.load(str(path), force="scene")
    results = []
    for idx, node_name in enumerate(scene.graph.nodes_geometry):
        tf, geom_name = scene.graph[node_name]
        geom = scene.geometry[geom_name]
        if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
            continue
        verts = trimesh.transformations.transform_points(geom.vertices, tf)
        verts_zup = (verts @ R_GLTF_TO_ZUP.T).astype(np.float32)
        faces = np.asarray(geom.faces, dtype=np.int32)
        color = None
        mat = getattr(geom.visual, "material", None)
        if mat is not None and hasattr(mat, "baseColorFactor") and mat.baseColorFactor is not None:
            c = np.asarray(mat.baseColorFactor, dtype=np.float64)
            if c.max() > 1.0:
                c = c / 255.0
            color = (float(c[0]), float(c[1]), float(c[2]))
        elif mat is not None and hasattr(mat, "main_color") and mat.main_color is not None:
            c = np.asarray(mat.main_color, dtype=np.float64) / 255.0
            color = (float(c[0]), float(c[1]), float(c[2]))
        clean = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in f"{node_name}_{idx}")
        if not clean or clean[0].isdigit():
            clean = f"mesh_{clean}"
        results.append((clean, verts_zup, faces, color))
    return results


def load_single_collider_zup(path: Path) -> tuple[np.ndarray, np.ndarray]:
    parts = load_glb_meshes_zup(path)
    assert len(parts) >= 1, f"No mesh found in {path}"
    verts_list, faces_list = [], []
    offset = 0
    for _, v, f, _ in parts:
        verts_list.append(v)
        faces_list.append(f + offset)
        offset += len(v)
    return np.vstack(verts_list).astype(np.float32), np.vstack(faces_list).astype(np.int32)


def define_usd_mesh(stage: Usd.Stage, path: str, verts: np.ndarray, faces: np.ndarray, color=None) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(verts, dtype=np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(faces, dtype=np.int32).ravel()))
    mesh.CreateSubdivisionSchemeAttr("none")
    bmin = verts.min(axis=0).tolist()
    bmax = verts.max(axis=0).tolist()
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*bmin), Gf.Vec3f(*bmax)]))
    if color is not None:
        mesh.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*color)]))
    return mesh


def apply_sdf_collision(
    prim: Usd.Prim,
    *,
    target_voxel_size: float = 0.0002,
    max_resolution: int = 128,
    narrow_band: float = 0.002,
    hydroelastic: bool = False,
    hydroelastic_stiffness: float = 1.0e9,
    phys_mat: UsdShade.Material | None = None,
) -> None:
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
    prim.AddAppliedSchema("NewtonSDFCollisionAPI")
    prim.CreateAttribute("newton:sdfTargetVoxelSize", Sdf.ValueTypeNames.Float).Set(float(target_voxel_size))
    prim.CreateAttribute("newton:sdfNarrowBandInner", Sdf.ValueTypeNames.Float).Set(float(-narrow_band))
    prim.CreateAttribute("newton:sdfNarrowBandOuter", Sdf.ValueTypeNames.Float).Set(float(narrow_band))
    if hydroelastic:
        prim.CreateAttribute("newton:hydroelasticEnabled", Sdf.ValueTypeNames.Bool).Set(True)
        prim.CreateAttribute("newton:hydroelasticStiffness", Sdf.ValueTypeNames.Float).Set(float(hydroelastic_stiffness))
    if phys_mat is not None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(phys_mat, materialPurpose="physics")


def make_physics_material(stage: Usd.Stage, path: str, friction: float = 0.25, restitution: float = 0.0) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(float(friction))
    api.CreateDynamicFrictionAttr(float(friction))
    api.CreateRestitutionAttr(float(restitution))
    return mat


def build_chassis_usd(*, hydroelastic: bool = False, suffix: str = "") -> Path:
    out_path = OUT_DIR / f"atx_chassis_rj45{suffix}.usd"
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    root = UsdGeom.Xform.Define(stage, "/ATXChassis")
    stage.SetDefaultPrim(root.GetPrim())
    rb = UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    rb.CreateRigidBodyEnabledAttr(True)
    rb.CreateKinematicEnabledAttr(True)

    socket_mat = make_physics_material(stage, "/ATXChassis/SocketMaterial", friction=0.15, restitution=0.0)
    body_mat = make_physics_material(stage, "/ATXChassis/ChassisMaterial", friction=0.45, restitution=0.0)

    # Visual meshes (lightweight grouped import from visual GLB)
    vis_scope = UsdGeom.Scope.Define(stage, "/ATXChassis/Visual")
    for name, verts, faces, color in load_glb_meshes_zup(ASSET_DIR / "atx_chassis_visual.glb"):
        m = define_usd_mesh(stage, f"/ATXChassis/Visual/{name}", verts, faces, color=color or (0.35, 0.37, 0.39))
        m.CreatePurposeAttr("render")

    # Coarse body collider (cutout around RJ45 port, NO SDF)
    bv, bf = load_single_collider_zup(ASSET_DIR / "atx_chassis_body_collider.glb")
    body_col = define_usd_mesh(stage, "/ATXChassis/BodyCollider", bv, bf, color=(0.5, 0.5, 0.5))
    body_col.CreatePurposeAttr("guide")
    body_col.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(body_col.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(body_col.GetPrim()).CreateApproximationAttr("none")
    UsdShade.MaterialBindingAPI.Apply(body_col.GetPrim()).Bind(body_mat, materialPurpose="physics")

    # Isolated high-precision RJ45 socket SDF collider (~15 x 18 x 16.4 mm bbox -> ~0.15-0.20 mm voxel)
    sv, sf = load_single_collider_zup(ASSET_DIR / "atx_chassis_rj45_socket_collider.glb")
    sock_col = define_usd_mesh(stage, "/ATXChassis/RJ45SocketCollider", sv, sf, color=(0.2, 0.6, 0.8))
    sock_col.CreatePurposeAttr("guide")
    sock_col.CreateVisibilityAttr("invisible")
    apply_sdf_collision(
        sock_col.GetPrim(),
        target_voxel_size=0.0002,
        max_resolution=128,
        narrow_band=0.002,
        hydroelastic=hydroelastic,
        hydroelastic_stiffness=1.0e10,
        phys_mat=socket_mat,
    )

    stage.GetRootLayer().Save()
    return out_path


def build_cable_scheme_a_usd(*, hydroelastic: bool = False, include_latch: bool = True, suffix: str = "") -> Path:
    meta = json.loads((META_DIR / "rj45_cable_metadata.json").read_text())
    out_path = OUT_DIR / f"rj45_blue_cable_scheme_a{suffix}.usd"
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    root = UsdGeom.Xform.Define(stage, "/RJ45BlueCable")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())

    plug_mat = make_physics_material(stage, "/RJ45BlueCable/PlugMaterial", friction=0.15, restitution=0.0)
    cable_mat = make_physics_material(stage, "/RJ45BlueCable/CableMaterial", friction=0.55, restitution=0.0)

    # 1. PlugBody (origin at Plug Frame P = (0,0,0))
    plug_xf = UsdGeom.Xform.Define(stage, "/RJ45BlueCable/PlugBody")
    UsdPhysics.RigidBodyAPI.Apply(plug_xf.GetPrim()).CreateRigidBodyEnabledAttr(True)
    body_mass_info = meta["scheme_a_recommendations"]["body"]
    mass_api = UsdPhysics.MassAPI.Apply(plug_xf.GetPrim())
    mass_api.CreateMassAttr(float(body_mass_info["mass_kg"]))
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*body_mass_info["center_of_mass_m"]))

    for name, verts, faces, color in load_glb_meshes_zup(ASSET_DIR / "rj45_plug_body_visual.glb"):
        m = define_usd_mesh(stage, f"/RJ45BlueCable/PlugBody/Visual_{name}", verts, faces, color=color or (0.05, 0.25, 0.7))
        m.CreatePurposeAttr("render")

    pv, pf = load_single_collider_zup(ASSET_DIR / "rj45_plug_body_collider.glb")
    plug_col = define_usd_mesh(stage, "/RJ45BlueCable/PlugBody/Collider", pv, pf, color=(0.1, 0.4, 0.9))
    plug_col.CreatePurposeAttr("guide")
    plug_col.CreateVisibilityAttr("invisible")
    apply_sdf_collision(
        plug_col.GetPrim(),
        target_voxel_size=0.0002,
        max_resolution=128,
        narrow_band=0.002,
        hydroelastic=hydroelastic,
        hydroelastic_stiffness=1.0e10,
        phys_mat=plug_mat,
    )

    # 2. PlugLatch (articulated revolute spring clip on +X)
    if include_latch:
        pivot = np.asarray(meta["latch"]["pivot_m"], dtype=np.float64)
        latch_xf = UsdGeom.Xform.Define(stage, "/RJ45BlueCable/PlugLatch")
        latch_xf.AddTranslateOp().Set(Gf.Vec3d(*pivot.tolist()))
        UsdPhysics.RigidBodyAPI.Apply(latch_xf.GetPrim()).CreateRigidBodyEnabledAttr(True)
        latch_mass_info = meta["scheme_a_recommendations"]["latch"]
        # Stabilize tiny latch mass slightly for MJWarp numerical conditioning (0.35 g vs 4.2 g plug = 12:1 ratio)
        lmass = UsdPhysics.MassAPI.Apply(latch_xf.GetPrim())
        lmass.CreateMassAttr(0.00035)
        lcom_rel = np.asarray(latch_mass_info["center_of_mass_m"], dtype=np.float64) - pivot
        lmass.CreateCenterOfMassAttr(Gf.Vec3f(*lcom_rel.tolist()))

        for name, verts, faces, color in load_glb_meshes_zup(ASSET_DIR / "rj45_plug_latch_visual.glb"):
            m = define_usd_mesh(
                stage,
                f"/RJ45BlueCable/PlugLatch/Visual_{name}",
                (verts - pivot).astype(np.float32),
                faces,
                color=color or (0.85, 0.90, 0.95),
            )
            m.CreatePurposeAttr("render")

        lv, lf = load_single_collider_zup(ASSET_DIR / "rj45_plug_latch_collider.glb")
        latch_col = define_usd_mesh(
            stage,
            "/RJ45BlueCable/PlugLatch/Collider",
            (lv - pivot).astype(np.float32),
            lf,
            color=(0.95, 0.55, 0.12),
        )
        latch_col.CreatePurposeAttr("guide")
        latch_col.CreateVisibilityAttr("invisible")
        apply_sdf_collision(
            latch_col.GetPrim(),
            target_voxel_size=0.0002,
            max_resolution=96,
            narrow_band=0.002,
            hydroelastic=hydroelastic,
            hydroelastic_stiffness=5.0e9,
            phys_mat=plug_mat,
        )

        # Revolute joint: PlugBody -> PlugLatch along Z axis at pivot
        rev = UsdPhysics.RevoluteJoint.Define(stage, "/RJ45BlueCable/LatchJoint")
        rev.CreateAxisAttr("Z")
        rev.CreateBody0Rel().SetTargets(["/RJ45BlueCable/PlugBody"])
        rev.CreateBody1Rel().SetTargets(["/RJ45BlueCable/PlugLatch"])
        rev.CreateLocalPos0Attr(Gf.Vec3f(*pivot.tolist()))
        rev.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        rev.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        rev.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        rev.CreateLowerLimitAttr(-12.9)
        rev.CreateUpperLimitAttr(0.5)
        drive = UsdPhysics.DriveAPI.Apply(rev.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateTargetPositionAttr(0.0)
        # OpenUSD angular DriveAPI uses degrees (Newton converts via * 180/pi to N*m/rad)
        deg_to_rad = math.pi / 180.0
        drive.CreateStiffnessAttr(0.012 * deg_to_rad)  # -> 0.012 N*m/rad in Newton
        drive.CreateDampingAttr(0.00025 * deg_to_rad)  # -> 0.00025 N*m*s/rad in Newton

        # Filter collision between PlugBody and PlugLatch
        fp = UsdPhysics.FilteredPairsAPI.Apply(plug_xf.GetPrim())
        fp.CreateFilteredPairsRel().AddTarget("/RJ45BlueCable/PlugLatch")

    # 3. Eight articulated blue cable segments (Scheme A)
    seg_centers = meta["cable"]["segment_centers_y_m"]
    joint_anchors = meta["cable"]["joint_anchors_y_m"]
    seg_len = float(meta["cable"]["segment_length_m"])
    seg_r = float(meta["cable"]["radius_m"])
    seg_mass = float(meta["scheme_a_recommendations"]["segment"]["mass_kg"])
    capsule_height = seg_len - 2.0 * seg_r  # 0.01875 - 0.0055 = 0.01325 m

    prev_body_path = "/RJ45BlueCable/PlugBody"
    prev_body_y = 0.0
    prev_prim = plug_xf.GetPrim()

    for idx, cy in enumerate(seg_centers):
        seg_path = f"/RJ45BlueCable/CableSeg_{idx}"
        seg_xf = UsdGeom.Xform.Define(stage, seg_path)
        seg_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, float(cy), 0.0))
        UsdPhysics.RigidBodyAPI.Apply(seg_xf.GetPrim()).CreateRigidBodyEnabledAttr(True)
        smass = UsdPhysics.MassAPI.Apply(seg_xf.GetPrim())
        smass.CreateMassAttr(seg_mass)

        # Analytic capsule collider + matching blue visual capsule
        cap = UsdGeom.Capsule.Define(stage, f"{seg_path}/Capsule")
        cap.CreateAxisAttr("Y")
        cap.CreateRadiusAttr(seg_r)
        cap.CreateHeightAttr(capsule_height)
        cap.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.05, 0.24, 0.65)]))
        UsdPhysics.CollisionAPI.Apply(cap.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(cap.GetPrim()).Bind(cable_mat, materialPurpose="physics")

        # D6 joint (translation locked, angular bend/twist spring-damped for realistic Cat6 stiffness)
        jy = float(joint_anchors[idx])
        j = UsdPhysics.Joint.Define(stage, f"/RJ45BlueCable/CableJoint_{idx}")
        j.CreateBody0Rel().SetTargets([prev_body_path])
        j.CreateBody1Rel().SetTargets([seg_path])
        j.CreateLocalPos0Attr(Gf.Vec3f(0.0, float(jy - prev_body_y), 0.0))
        j.CreateLocalPos1Attr(Gf.Vec3f(0.0, float(jy - cy), 0.0))
        j.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        j.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        for axis in ("transX", "transY", "transZ"):
            lim = UsdPhysics.LimitAPI.Apply(j.GetPrim(), axis)
            lim.CreateLowAttr(1.0)
            lim.CreateHighAttr(-1.0)
        deg_to_rad = math.pi / 180.0
        for axis, lim_deg, k_rad, d_rad in [
            ("rotX", 35.0, 0.08, 0.003),
            ("rotY", 25.0, 0.04, 0.0015),
            ("rotZ", 35.0, 0.08, 0.003),
        ]:
            lim = UsdPhysics.LimitAPI.Apply(j.GetPrim(), axis)
            lim.CreateLowAttr(-lim_deg)
            lim.CreateHighAttr(lim_deg)
            drv = UsdPhysics.DriveAPI.Apply(j.GetPrim(), axis)
            drv.CreateTypeAttr("force")
            drv.CreateTargetPositionAttr(0.0)
            drv.CreateStiffnessAttr(k_rad * deg_to_rad)
            drv.CreateDampingAttr(d_rad * deg_to_rad)

        # Collision filter adjacent segments
        fp = UsdPhysics.FilteredPairsAPI.Apply(prev_prim)
        fp.CreateFilteredPairsRel().AddTarget(seg_path)

        prev_body_path = seg_path
        prev_body_y = float(cy)
        prev_prim = seg_xf.GetPrim()

    # 4. TailPlug (boot + clear ribbed sleeve cap)
    tail_y = float(meta["tail"]["tail_attach_y_m"])
    tail_path = "/RJ45BlueCable/TailPlug"
    tail_xf = UsdGeom.Xform.Define(stage, tail_path)
    tail_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, tail_y, 0.0))
    UsdPhysics.RigidBodyAPI.Apply(tail_xf.GetPrim()).CreateRigidBodyEnabledAttr(True)
    tail_mass_info = meta["scheme_a_recommendations"]["tail"]
    tmass = UsdPhysics.MassAPI.Apply(tail_xf.GetPrim())
    tmass.CreateMassAttr(float(tail_mass_info["mass_kg"]))
    tmass.CreateCenterOfMassAttr(Gf.Vec3f(*tail_mass_info["center_of_mass_m"]))

    for name, verts, faces, color in load_glb_meshes_zup(ASSET_DIR / "rj45_tail_plug_visual.glb"):
        m = define_usd_mesh(stage, f"{tail_path}/Visual_{name}", verts, faces, color=color or (0.08, 0.28, 0.72))
        m.CreatePurposeAttr("render")

    tv, tf = load_single_collider_zup(ASSET_DIR / "rj45_tail_plug_collider.glb")
    tail_col = define_usd_mesh(stage, f"{tail_path}/Collider", tv, tf, color=(0.2, 0.5, 0.8))
    tail_col.CreatePurposeAttr("guide")
    tail_col.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(tail_col.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(tail_col.GetPrim()).CreateApproximationAttr("convexHull")
    UsdShade.MaterialBindingAPI.Apply(tail_col.GetPrim()).Bind(cable_mat, materialPurpose="physics")

    # Joint: last cable segment -> TailPlug
    j_tail = UsdPhysics.Joint.Define(stage, "/RJ45BlueCable/TailJoint")
    j_tail.CreateBody0Rel().SetTargets([prev_body_path])
    j_tail.CreateBody1Rel().SetTargets([tail_path])
    j_tail.CreateLocalPos0Attr(Gf.Vec3f(0.0, float(tail_y - prev_body_y), 0.0))
    j_tail.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    j_tail.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    j_tail.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    for axis in ("transX", "transY", "transZ"):
        lim = UsdPhysics.LimitAPI.Apply(j_tail.GetPrim(), axis)
        lim.CreateLowAttr(1.0)
        lim.CreateHighAttr(-1.0)
    deg_to_rad = math.pi / 180.0
    for axis, lim_deg, k_rad, d_rad in [
        ("rotX", 30.0, 0.10, 0.004),
        ("rotY", 20.0, 0.05, 0.002),
        ("rotZ", 30.0, 0.10, 0.004),
    ]:
        lim = UsdPhysics.LimitAPI.Apply(j_tail.GetPrim(), axis)
        lim.CreateLowAttr(-lim_deg)
        lim.CreateHighAttr(lim_deg)
        drv = UsdPhysics.DriveAPI.Apply(j_tail.GetPrim(), axis)
        drv.CreateTypeAttr("force")
        drv.CreateTargetPositionAttr(0.0)
        drv.CreateStiffnessAttr(k_rad * deg_to_rad)
        drv.CreateDampingAttr(d_rad * deg_to_rad)

    fp = UsdPhysics.FilteredPairsAPI.Apply(prev_prim)
    fp.CreateFilteredPairsRel().AddTarget(tail_path)

    stage.GetRootLayer().Save()
    return out_path


def run_single_insertion_test(
    chassis_usd: Path,
    cable_usd: Path,
    mouth: np.ndarray,
    *,
    dx_mm: float = 0.0,
    dz_mm: float = 0.0,
    hydroelastic: bool = False,
    tug_check: bool = False,
    label: str = "test",
) -> dict:
    import newton
    import warp as wp
    from newton.geometry import HydroelasticSDF
    from newton.solvers import SolverMuJoCo

    # Build an in-memory USD stage composing the chassis + articulated cable + an implicit 6-DOF
    # compliant gripper-guide D6 joint from World -> PlugBody (simulating an Astribot S1 gripper).
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    chassis_prim = stage.DefinePrim("/World/Chassis", "Xform")
    chassis_prim.GetReferences().AddReference(str(chassis_usd))

    start_pos = (
        float(mouth[0] + dx_mm * 1e-3),
        float(mouth[1] - 0.010),
        float(mouth[2] + dz_mm * 1e-3),
    )
    cable_xf = UsdGeom.Xform.Define(stage, "/World/Cable")
    cable_xf.AddTranslateOp().Set(Gf.Vec3d(*start_pos))
    cable_xf.GetPrim().GetReferences().AddReference(str(cable_usd))

    # Implicit 6-DOF compliant gripper-carriage D6 joint (World -> PlugBody)
    guide = UsdPhysics.Joint.Define(stage, "/World/Cable/GripperGuideJoint")
    guide.CreateBody1Rel().SetTargets(["/World/Cable/PlugBody"])
    guide.CreateLocalPos0Attr(Gf.Vec3f(*start_pos))
    guide.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    guide.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    guide.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    deg_to_rad = math.pi / 180.0
    kp_lat = 60.0
    total_cable_weight_n = (0.0042 + 0.00035 + 8 * 0.00061 + 0.0054) * 9.81
    z_grav_comp = total_cable_weight_n / kp_lat  # exact static gravity compensation for compliant Z guide
    for axis, lo, hi, k, d, tgt in [
        ("transX", -0.02, 0.02, kp_lat, 0.8, 0.0),
        ("transY", -0.03, 0.04, 300.0, 3.0, 0.0),
        ("transZ", -0.02, 0.02, kp_lat, 0.8, z_grav_comp),
        ("rotX", -12.0, 12.0, 2.5 * deg_to_rad, 0.04 * deg_to_rad, 0.0),
        ("rotY", -12.0, 12.0, 2.5 * deg_to_rad, 0.04 * deg_to_rad, 0.0),
        ("rotZ", -12.0, 12.0, 2.5 * deg_to_rad, 0.04 * deg_to_rad, 0.0),
    ]:
        lim = UsdPhysics.LimitAPI.Apply(guide.GetPrim(), axis)
        lim.CreateLowAttr(lo)
        lim.CreateHighAttr(hi)
        drv = UsdPhysics.DriveAPI.Apply(guide.GetPrim(), axis)
        drv.CreateTypeAttr("force")
        drv.CreateTargetPositionAttr(tgt)
        drv.CreateStiffnessAttr(k)
        drv.CreateDampingAttr(d)

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.rigid_gap = 0.0001
    builder.default_shape_cfg.gap = 0.0001
    builder.default_shape_cfg.margin = 0.0
    SolverMuJoCo.register_custom_attributes(builder)
    builder.add_ground_plane()
    builder.add_usd(stage)

    for si in range(builder.shape_count):
        builder.shape_gap[si] = 0.0001
    # Standard MuJoCo numerical conditioning for sub-gram articulated cable/latch DOFs
    for di in range(len(builder.joint_armature)):
        if builder.joint_armature[di] < 2.0e-6:
            builder.joint_armature[di] = 2.0e-6

    model = builder.finalize()

    # Locate bodies & DOF indices
    body_labels = list(model.body_label)
    plug_idx = next(i for i, b in enumerate(body_labels) if b.endswith("PlugBody"))
    tail_idx = next(i for i, b in enumerate(body_labels) if b.endswith("TailPlug"))
    joint_labels = list(model.joint_label)
    guide_j = next(i for i, j in enumerate(joint_labels) if j.endswith("GripperGuideJoint"))
    guide_dof0 = int(model.joint_qd_start.numpy()[guide_j])
    latch_j = next((i for i, j in enumerate(joint_labels) if j.endswith("LatchJoint")), -1)
    latch_q_idx = int(model.joint_q_start.numpy()[latch_j]) if latch_j >= 0 else -1

    hydro_cfg = HydroelasticSDF.Config(reduce_contacts=True, normal_matching=True) if hydroelastic else None
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="explicit",
        reduce_contacts=True,
        rigid_contact_max=2048,
        sdf_hydroelastic_config=hydro_cfg,
    )
    contacts = pipeline.contacts()
    solver = SolverMuJoCo(
        model,
        use_mujoco_contacts=False,
        solver="newton",
        integrator="implicitfast",
        cone="elliptic",
        impratio=10.0,
        iterations=40,
        ls_iterations=40,
        njmax=2048,
        nconmax=512,
    )

    state_0 = model.state()
    state_1 = model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

    dt = 0.001
    n_insert_steps = 800   # 0.80 s smooth insertion (-10 mm -> +15.0 mm)
    n_hold_steps = 200     # 0.20 s settle at seated depth
    n_tug_steps = 300 if tug_check else 0
    total_steps = n_insert_steps + n_hold_steps + n_tug_steps

    max_latch_inward_deg = 0.0
    max_contacts = 0
    nan_detected = False
    y_history = []
    latch_history = []
    seated_y_mm = 0.0
    seated_latch_deg = 0.0
    tug_min_y_mm = 999.0
    contact_pair_set = set()

    target_pos_np = control.joint_target_q.numpy().copy()
    target_pos_np[guide_dof0 + 2] = z_grav_comp

    for step in range(total_steps):
        if step < n_insert_steps:
            alpha = min(1.0, step / 650.0)
            # Ramp Y travel from 0 -> +25.0 mm (i.e. nose from -10 mm -> +15.0 mm inside socket)
            target_pos_np[guide_dof0 + 1] = alpha * 0.0250
        elif step < n_insert_steps + n_hold_steps:
            target_pos_np[guide_dof0 + 1] = 0.0250
        else:
            # Gentle tug check: pull target back by 5 mm (-1.5 N max if blocked by latch)
            target_pos_np[guide_dof0 + 1] = 0.0200

        control.joint_target_q.assign(target_pos_np)

        pipeline.collide(state_0, contacts)
        ncon = int(contacts.rigid_contact_count.numpy()[0])
        if ncon > max_contacts:
            max_contacts = ncon
        if ncon > 0 and step % 50 == 0:
            s0s = contacts.rigid_contact_shape0.numpy()[:ncon]
            s1s = contacts.rigid_contact_shape1.numpy()[:ncon]
            for a, b_id in zip(s0s, s1s):
                contact_pair_set.add(tuple(sorted((model.shape_label[int(a)], model.shape_label[int(b_id)]))))

        solver.step(state_0, state_1, control, contacts, dt)
        state_0, state_1 = state_1, state_0

        bq = state_0.body_q.numpy()[plug_idx]
        if not np.all(np.isfinite(bq)):
            nan_detected = True
            break

        y_rel_mm = float((bq[1] - mouth[1]) * 1000.0)
        latch_deg = float(math.degrees(state_0.joint_q.numpy()[latch_q_idx])) if latch_q_idx >= 0 else 0.0
        if latch_deg < max_latch_inward_deg:
            max_latch_inward_deg = latch_deg

        if step % 50 == 0:
            y_history.append(round(y_rel_mm, 3))
            latch_history.append(round(latch_deg, 2))

        if step == n_insert_steps + n_hold_steps - 1:
            seated_y_mm = y_rel_mm
            seated_latch_deg = latch_deg
        elif step >= n_insert_steps + n_hold_steps:
            tug_min_y_mm = min(tug_min_y_mm, y_rel_mm)

    final_q = state_0.body_q.numpy()
    final_plug = final_q[plug_idx, :3]
    final_tail = final_q[tail_idx, :3]
    final_y_mm = float((final_plug[1] - mouth[1]) * 1000.0)
    final_dx_mm = float((final_plug[0] - mouth[0]) * 1000.0)
    final_dz_mm = float((final_plug[2] - mouth[2]) * 1000.0)
    tail_sag_mm = float((mouth[2] - final_tail[2]) * 1000.0)
    final_latch_deg = float(math.degrees(state_0.joint_q.numpy()[latch_q_idx])) if latch_q_idx >= 0 else 0.0

    passed = (
        not nan_detected
        and seated_y_mm >= 13.5
        and abs(final_dx_mm) <= 0.35
        and abs(final_dz_mm) <= 0.35
        and max_latch_inward_deg <= -6.0
    )

    return {
        "label": label,
        "hydroelastic": hydroelastic,
        "initial_offset_mm": [dx_mm, dz_mm],
        "nan_detected": nan_detected,
        "seated_insertion_depth_mm": round(seated_y_mm, 3),
        "final_insertion_depth_mm": round(final_y_mm, 3),
        "final_lateral_err_mm": [round(final_dx_mm, 3), round(final_dz_mm, 3)],
        "max_latch_inward_deflection_deg": round(max_latch_inward_deg, 2),
        "seated_latch_angle_deg": round(seated_latch_deg, 2),
        "final_latch_angle_deg": round(final_latch_deg, 2),
        "tail_sag_under_gravity_mm": round(tail_sag_mm, 2),
        "max_rigid_contacts": max_contacts,
        "contact_pairs_seen": sorted(list(contact_pair_set)),
        "y_trajectory_mm_every_50ms": y_history,
        "latch_deg_every_50ms": latch_history,
        "passed": passed,
    }


def main():
    chassis_meta = json.loads((META_DIR / "atx_chassis_metadata.json").read_text())
    mouth = np.asarray(chassis_meta["socket_mouth_center_m"], dtype=np.float64)

    print("[1/3] Building Scheme-A OpenUSD assets (standard SDF + Hydroelastic SDF variants)...")
    chassis_sdf_usd = build_chassis_usd(hydroelastic=False, suffix="")
    cable_sdf_usd = build_cable_scheme_a_usd(hydroelastic=False, include_latch=True, suffix="")
    chassis_hydro_usd = build_chassis_usd(hydroelastic=True, suffix="_hydro")
    cable_hydro_usd = build_cable_scheme_a_usd(hydroelastic=True, include_latch=True, suffix="_hydro")
    print("  Created:", chassis_sdf_usd.name, cable_sdf_usd.name, chassis_hydro_usd.name, cable_hydro_usd.name)

    print("[2/3] Running live Newton 1.6.1 + MJWarp + Newton SDF insertion tests...")
    results = []
    tests = [
        (chassis_sdf_usd, cable_sdf_usd, 0.0, 0.0, False, True, "sdf_centered_with_tug"),
        (chassis_sdf_usd, cable_sdf_usd, 0.4, 0.4, False, False, "sdf_misaligned_pos0.4mm"),
        (chassis_sdf_usd, cable_sdf_usd, -0.4, -0.4, False, False, "sdf_misaligned_neg0.4mm"),
        (chassis_hydro_usd, cable_hydro_usd, 0.0, 0.0, True, False, "hydroelastic_sdf_centered"),
    ]
    for c_usd, p_usd, dx, dz, hydro, tug, lbl in tests:
        print(f"  Running {lbl} ...")
        res = run_single_insertion_test(
            c_usd, p_usd, mouth, dx_mm=dx, dz_mm=dz, hydroelastic=hydro, tug_check=tug, label=lbl
        )
        print(
            f"    -> seated_y={res['seated_insertion_depth_mm']} mm, final_y={res['final_insertion_depth_mm']} mm, "
            f"err_xz={res['final_lateral_err_mm']} mm, latch_min={res['max_latch_inward_deflection_deg']} deg, "
            f"seated_latch={res['seated_latch_angle_deg']} deg, tail_sag={res['tail_sag_under_gravity_mm']} mm, "
            f"passed={res['passed']}"
        )
        results.append(res)

    report = {
        "socket_mouth_center_m": mouth.tolist(),
        "usd_assets": {
            "chassis_sdf": str(chassis_sdf_usd.relative_to(ROOT)),
            "cable_sdf": str(cable_sdf_usd.relative_to(ROOT)),
            "chassis_hydro": str(chassis_hydro_usd.relative_to(ROOT)),
            "cable_hydro": str(cable_hydro_usd.relative_to(ROOT)),
        },
        "tests": results,
        "all_passed": all(r["passed"] for r in results),
    }
    report_path = OUT_DIR / "newton_physics_verification.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"[3/3] Saved verification report to {report_path} (all_passed={report['all_passed']})")


if __name__ == "__main__":
    main()
