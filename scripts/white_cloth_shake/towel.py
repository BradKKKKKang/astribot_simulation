"""Generate the metric navy towel GLB and import its connected midsurface into USD."""
import numpy as np

from src.simulation_config.asset_catalog import ASSETS_ROOT
from .prepare import ROOT, prepare_table, sha, stage_with_root, surface_topology, write_inputs, write_json

SOURCE = ASSETS_ROOT / "navy_towel.glb"
WIDTH, LENGTH = .50, 1.00
DENSITY, THICKNESS = .32, .002  # experimental cotton towel, kg/m² and metres


def generate_glb(path):
    import trimesh

    # Refine the centre patch to resolve the physical fingertip contacts.
    def axis(extent):
        coarse = np.arange(-round(extent * 100 / 2), round(extent * 100 / 2) + 1) * .01
        return np.sort(np.r_[coarse, np.arange(-5, 5) * .01 + .005])

    u, v = np.meshgrid(axis(WIDTH), axis(LENGTH))
    uv = np.column_stack((u.ravel() / WIDTH + .5, v.ravel() / LENGTH + .5))
    # glTF is Y-up. Local +Z in the Isaac stage corresponds to glTF +Y.
    points = np.column_stack((u.ravel(), np.zeros(u.size), -v.ravel()))
    ids = np.arange(u.size).reshape(u.shape)
    a, b, c, d = (ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1])
    even = np.indices(a.shape).sum(axis=0) % 2 == 0
    faces = np.concatenate([np.stack([x[mask] for x in tri], axis=1)
                            for mask, tri in [(even, (a, b, c)), (even, (a, c, d)),
                                              (~even, (a, b, d)), (~even, (b, c, d))]])
    material = trimesh.visual.material.PBRMaterial(name="Navy cotton", baseColorFactor=[3, 7, 22, 255],
                                                   roughnessFactor=.96, metallicFactor=0., doubleSided=True)
    mesh = trimesh.Trimesh(vertices=points, faces=faces, process=False,
                           visual=trimesh.visual.TextureVisuals(uv=uv, material=material))
    mesh.export(str(path), file_type="glb")


def prepare_towel(out, source=SOURCE):
    from pxr import Sdf, UsdGeom, UsdShade, Vt
    from src.simulation_config.glb_geometry import read_glb

    out.mkdir(parents=True, exist_ok=True)
    glb = read_glb(source)
    primitive, = glb["primitives"]
    vertices = primitive["vertices"]
    points = np.column_stack((vertices[:, 0], -vertices[:, 2], vertices[:, 1])).astype(np.float32)
    faces = primitive["faces"].astype(np.int32)
    areas, edges, incidence = surface_topology(points, faces)
    if not np.allclose(np.ptp(points, axis=0), [WIDTH, LENGTH, 0.], atol=1e-6):
        raise ValueError("Expected a flat 50 by 100 cm towel")
    stage = stage_with_root(out / "navy_towel.usdc", "Cloth")
    mesh = UsdGeom.Mesh.Define(stage, "/Cloth/Visual")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
    mesh.CreateExtentAttr([tuple(points.min(0).tolist()), tuple(points.max(0).tolist())])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    uv = primitive["attributes"]["TEXCOORD_0"].astype(np.float32).copy()
    uv[:, 1] = 1 - uv[:, 1]
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(
        Vt.Vec2fArray.FromNumpy(uv))
    pbr = glb["document"]["materials"][primitive["material"]]["pbrMetallicRoughness"]
    color = tuple(pbr["baseColorFactor"][:3])
    mesh.CreateDisplayColorPrimvar().Set([color])
    material = UsdShade.Material.Define(stage, "/Cloth/NavyCotton")
    shader = UsdShade.Shader.Define(stage, "/Cloth/NavyCotton/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(pbr["roughnessFactor"])
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    stage.GetRootLayer().Save()
    bounds, background = prepare_table(out, solid_top=True)
    center = bounds.mean(axis=0)
    spawn = [center[0], center[1], bounds[1, 2] + .006]
    meta = write_inputs(out, "navy_towel", glb["sha256"], points, faces, areas, edges, incidence,
                        bounds, background, spawn, [0., 0., 0., 1.], DENSITY, THICKNESS)
    # Preserve the flat metric asset. This scene layer gives the centre fold its
    # rest curvature so it survives free settling before the physical pinch.
    fold_path = out / "navy_towel_center_fold.usdc"
    folded = stage_with_root(fold_path, "Cloth")
    folded.GetDefaultPrim().GetReferences().AddReference("./navy_towel.usdc")
    posed = centered_table_pose(points, np.zeros(3)).astype(np.float32)
    visual = UsdGeom.Mesh.Get(folded, "/Cloth/Visual")
    visual.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(posed))
    visual.GetExtentAttr().Set([tuple(posed.min(0).tolist()), tuple(posed.max(0).tolist())])
    folded.GetRootLayer().Save()
    meta["physics_geometry"] = fold_path.name
    meta["files"][fold_path.name] = sha(fold_path)
    write_json(out / "asset.json", meta)
    return meta


def centered_table_pose(local_points, translation):
    """Lay the 1 m material axis over one symmetric fold without stretching the fabric."""
    # Arc length is measured from the centre crest. Integrating a unit tangent
    # retains the length of the material on both sides of the fold.
    arc = np.linspace(0., LENGTH / 2, 5001)
    rise = np.clip(arc / .007, 0., 1.)
    fall = np.clip((.060 - arc) / .013, 0., 1.)
    angle = np.deg2rad(82.) * np.minimum(rise, fall)
    dc = np.diff(arc)
    horiz = np.r_[0., np.cumsum(.5 * dc * (np.cos(angle[1:]) + np.cos(angle[:-1])))]
    drop = np.r_[0., np.cumsum(.5 * dc * (np.sin(angle[1:]) + np.sin(angle[:-1])))]
    s = local_points[:, 1]
    world = np.column_stack((local_points[:, 0], np.sign(s) * np.interp(abs(s), arc, horiz),
                             drop[-1] - np.interp(abs(s), arc, drop)))
    return world + translation
