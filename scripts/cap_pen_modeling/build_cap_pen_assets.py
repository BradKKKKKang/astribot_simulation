"""Build precision metric cap_pen assets (bigai.glb & whiteboard_pen_nocap.glb) in Blender 4.2.

Run from any directory:
    /tmp/blender-4.2.10-linux-x64/blender -b --python scripts/cap_pen_modeling/build_cap_pen_assets.py

Canonical Coordinate Convention (+Z up, meters; Blender glTF export converts to +Y up,
and asset JSON source_transform rotates +90 deg about X to restore +Z up):
- Both objects have their long axis along X, centered at (0, 0, 0):
  * bigai.glb (Deli No. 6817 red whiteboard marker cap):
      X in [-20.00, +20.00] mm (L = 40.00 mm), OD = 17.40 mm (R = 8.70 mm)
      -X (-20.00 mm): OPEN MOUTH with 0.25 mm x 45 deg lead-in chamfer (rim ID 13.70 -> bore ID 13.20 mm)
                      and wide flat 90-deg front stop face (R = 6.85..8.35 mm) blocking 15.113 mm barrel!
      +X (+20.00 mm): CLOSED END with 4.50 mm solid back wall + 1.00 mm shallow recessed exterior dish
      Internal stepped conformal bore:
        d = 0.25..5.80 mm:  ID = 13.20 mm (collar seating bore, wall = 2.10 mm!)
        d = 5.80..11.80 mm: conical centering funnel ID 13.20 -> 8.80 mm
        d = 11.80..34.50 mm: ferrule & nib chamber ID = 8.80 mm (wall = 4.30 mm!)
        d = 34.50..39.00 mm: solid closed backstop wall (thickness = 4.50 mm!)
  * whiteboard_pen_nocap.glb (Deli No. 6817 uncapped whiteboard marker):
      X in [-63.50, +63.50] mm (L = 127.00 mm), barrel OD = 15.113 mm (R = 7.5565 mm)
      -X (-63.50 mm): exposed red felt bullet nib (OD = 5.00 mm, X in [-63.50, -55.60] mm)
      X in [-55.60, -49.50] mm: white nib ferrule (OD = 7.36 mm) with subtle red ink lip stain
      X in [-49.50, -43.40] mm: tapered nose cone (OD 7.36 -> 12.20 mm)
      X in [-43.40, -38.61] mm: stepped seating collar (OD = 12.20 mm; 0.50 mm radial clearance in 13.20 mm cap)
      X in [-38.61, +59.30] mm: white cylindrical barrel (OD = 15.113 mm; flat 90-deg shoulder gives 0.71 mm radial hard-stop!)
      +X (+59.30..+63.50 mm): glossy red molded rear plug (OD = 13.46 mm, rounded dome)
  * Fully seated capped assembly:
      Barrel shoulder (X_pen = -38.61 mm) stops flush at cap mouth (X_cap = -20.00 mm)
      => Total capped length = 102.11 + 40.00 = 142.11 mm (matches real Deli No. 6817 143-144 mm!)
      => Pen nib enters 24.89 mm into 34.50 mm deep bore (9.61 mm safe tip clearance).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import sys
import traceback
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

MM = 0.001
ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = Path(os.environ.get("ASTRIBOT_ASSETS_ROOT", "/home/zihengkang/assets")).expanduser()
BACKUP_DIR = Path("/home/zihengkang/astribot-il3/assets_cap_pen_backup_20261208")
AUDIT_DIR = ROOT / "outputs/cap_pen_asset_audit"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)
TEX_CACHE = AUDIT_DIR / "textures"
TEX_CACHE.mkdir(parents=True, exist_ok=True)

N_RADIAL = 64

# ---------------------------------------------------------------------------
# Extract original PNG textures directly from backup GLBs for visual fidelity
# ---------------------------------------------------------------------------
def extract_glb_images(glb_path: Path, prefix: str) -> list[Path]:
    data = glb_path.read_bytes()
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF", f"Invalid GLB: {glb_path}"
    json_len, json_type = struct.unpack_from("<II", data, 12)
    doc = json.loads(data[20:20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<II", data, bin_off)
    binary = data[bin_off + 8:bin_off + 8 + bin_len]
    out_paths = []
    for idx, img in enumerate(doc.get("images", [])):
        bv = doc["bufferViews"][img["bufferView"]]
        off = bv.get("byteOffset", 0)
        raw = binary[off:off + bv["byteLength"]]
        safe = img.get("name", f"img_{idx}").replace(" ", "_")
        p = TEX_CACHE / f"{prefix}_{idx}_{safe}.png"
        p.write_bytes(raw)
        out_paths.append(p)
    return out_paths


def ensure_textures() -> dict[str, Path]:
    tex = {}
    pen_backup = BACKUP_DIR / "whiteboard_pen_nocap.glb"
    cap_backup = BACKUP_DIR / "bigai.glb"
    if pen_backup.is_file():
        imgs = extract_glb_images(pen_backup, "pen")
        tex["pen_color"] = imgs[0]
        tex["pen_rough"] = imgs[1]
    else:
        tex["pen_color"] = AUDIT_DIR / "tex_whiteboard_pen_nocap_0_Procedurally_reconstructed_marker_artwork.png"
        tex["pen_rough"] = AUDIT_DIR / "tex_whiteboard_pen_nocap_1_Procedural_plastic_and_print_roughness.png"
    if cap_backup.is_file():
        imgs = extract_glb_images(cap_backup, "cap")
        tex["cap_rough"] = imgs[0]
    else:
        tex["cap_rough"] = AUDIT_DIR / "tex_bigai_0_RedPolymer_SubtleAxialScuffs.png"
    for k, p in tex.items():
        assert p.is_file(), f"Missing reference texture {k}: {p}"
    return tex


# ---------------------------------------------------------------------------
# Revolution Mesh Builder in BMesh (guaranteed watertight, genus-0, manifold)
# ---------------------------------------------------------------------------
def build_revolved_bmesh(
    profile: list[tuple[float, float, int]],
    n_seg: int = N_RADIAL,
    uv_x_range: tuple[float, float] | None = None,
) -> bmesh.types.BMesh:
    """Create a closed watertight solid of revolution about the X axis.

    `profile` is an ordered loop of (x_m, r_m, mat_index) points in the XZ plane
    with r_m >= 0. Each segment from profile[i] -> profile[i+1] gets material `profile[i][2]`.
    Points with r_m == 0 lie on the X axis (creating closed pole caps).
    """
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # Deduplicate consecutive identical (x, r) points
    pts = [profile[0]]
    for item in profile[1:]:
        if math.hypot(item[0] - pts[-1][0], item[1] - pts[-1][1]) > 1e-9:
            pts.append(item)
    if math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-9:
        pts.pop()

    angles = [2.0 * math.pi * k / n_seg for k in range(n_seg)]
    ring_verts: list[bmesh.types.BMVert | list[bmesh.types.BMVert]] = []
    for x, r, _ in pts:
        if r <= 1e-8:
            ring_verts.append(bm.verts.new((x, 0.0, 0.0)))
        else:
            ring = [bm.verts.new((x, r * math.cos(a), r * math.sin(a))) for a in angles]
            ring_verts.append(ring)

    bm.verts.ensure_lookup_table()
    x0, x1 = uv_x_range if uv_x_range is not None else (
        min(p[0] for p in pts),
        max(p[0] for p in pts),
    )
    dx = max(1e-9, x1 - x0)

    def u_of(x: float) -> float:
        return max(0.0, min(1.0, (x - x0) / dx))

    m = len(pts)
    for i in range(m):
        j = (i + 1) % m
        a = ring_verts[i]
        b = ring_verts[j]
        mat_idx = pts[i][2]
        xa, xb = pts[i][0], pts[j][0]
        ua, ub = u_of(xa), u_of(xb)

        if isinstance(a, bmesh.types.BMVert) and isinstance(b, bmesh.types.BMVert):
            continue
        elif isinstance(a, bmesh.types.BMVert):
            for k in range(n_seg):
                k1 = (k + 1) % n_seg
                f = bm.faces.new((a, b[k1], b[k]))
                f.material_index = mat_idx
                f.smooth = True
                vk = 1.0 - (k / n_seg)
                vk1 = 1.0 - ((k + 1) / n_seg)
                uvs = [(ua, 0.5 * (vk + vk1)), (ub, vk1), (ub, vk)]
                for loop, uv in zip(f.loops, uvs):
                    loop[uv_layer].uv = uv
        elif isinstance(b, bmesh.types.BMVert):
            for k in range(n_seg):
                k1 = (k + 1) % n_seg
                f = bm.faces.new((a[k], a[k1], b))
                f.material_index = mat_idx
                f.smooth = True
                vk = 1.0 - (k / n_seg)
                vk1 = 1.0 - ((k + 1) / n_seg)
                uvs = [(ua, vk), (ua, vk1), (ub, 0.5 * (vk + vk1))]
                for loop, uv in zip(f.loops, uvs):
                    loop[uv_layer].uv = uv
        else:
            for k in range(n_seg):
                k1 = (k + 1) % n_seg
                vk = 1.0 - (k / n_seg)
                vk1 = 1.0 - ((k + 1) / n_seg)
                # Build two triangles directly so glTF/USD face winding and UV seam stay crisp
                f1 = bm.faces.new((a[k], a[k1], b[k1]))
                f1.material_index = mat_idx
                f1.smooth = True
                for loop, uv in zip(f1.loops, [(ua, vk), (ua, vk1), (ub, vk1)]):
                    loop[uv_layer].uv = uv

                f2 = bm.faces.new((a[k], b[k1], b[k]))
                f2.material_index = mat_idx
                f2.smooth = True
                for loop, uv in zip(f2.loops, [(ua, vk), (ub, vk1), (ub, vk)]):
                    loop[uv_layer].uv = uv

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.normal_update()
    if bm.calc_volume(signed=True) < 0.0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
        bm.normal_update()
    return bm


def verify_topology_gates(name: str, obj: bpy.types.Object) -> dict:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    boundary = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    non_manifold = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    wire = sum(1 for e in bm.edges if len(e.link_faces) == 0)
    min_area = min((f.calc_area() for f in bm.faces), default=0.0)
    degen = sum(1 for f in bm.faces if f.calc_area() <= 1e-12)
    vol = bm.calc_volume(signed=True)
    euler = len(bm.verts) - len(bm.edges) + len(bm.faces)

    # Check BVH self-intersections (ignoring pairs sharing a vertex)
    bvh = BVHTree.FromBMesh(bm, epsilon=0.0)
    overlaps = bvh.overlap(bvh)
    self_inter = 0
    for f0_i, f1_i in overlaps:
        if f0_i >= f1_i:
            continue
        v0 = {v.index for v in bm.faces[f0_i].verts}
        v1 = {v.index for v in bm.faces[f1_i].verts}
        if not (v0 & v1):
            self_inter += 1

    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]
    zs = [v.co.z for v in bm.verts]
    stats = {
        "name": name,
        "verts": len(bm.verts),
        "edges": len(bm.edges),
        "faces": len(bm.faces),
        "boundary_edges": boundary,
        "non_manifold_edges": non_manifold,
        "wire_edges": wire,
        "degenerate_faces": degen,
        "min_face_area_m2": min_area,
        "signed_volume_mm3": vol * 1e9,
        "euler": euler,
        "self_intersections": self_inter,
        "bbox_min_mm": [round(min(xs) * 1000, 3), round(min(ys) * 1000, 3), round(min(zs) * 1000, 3)],
        "bbox_max_mm": [round(max(xs) * 1000, 3), round(max(ys) * 1000, 3), round(max(zs) * 1000, 3)],
        "extent_mm": [round((max(xs) - min(xs)) * 1000, 3), round((max(ys) - min(ys)) * 1000, 3), round((max(zs) - min(zs)) * 1000, 3)],
    }
    bm.free()

    print(f"[TOPOLOGY GATE] {name}: {json.dumps(stats)}")
    assert boundary == 0, f"{name}: boundary_edges={boundary}"
    assert non_manifold == 0, f"{name}: non_manifold_edges={non_manifold}"
    assert wire == 0, f"{name}: wire_edges={wire}"
    assert degen == 0, f"{name}: degenerate_faces={degen}"
    assert vol > 0.0, f"{name}: signed_volume={vol}"
    assert euler == 2, f"{name}: expected genus-0 closed solid (euler=2), got {euler}"
    assert self_inter == 0, f"{name}: self_intersections={self_inter}"
    print(f"  -> ALL TOPOLOGY GATES PASSED for {name}!")
    return stats


# ---------------------------------------------------------------------------
# Materials matching original GLB camera-calibrated appearance
# ---------------------------------------------------------------------------
def load_packed_image(path: Path, colorspace: str = "sRGB") -> bpy.types.Image:
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    img.pack()
    return img


def make_cap_materials(tex: dict[str, Path]) -> list[bpy.types.Material]:
    base_rgb = (0.46, 0.0065, 0.012, 1.0)
    rough_img = load_packed_image(tex["cap_rough"], "Non-Color")

    # 0: RedPolymer_Exterior (with axial scuff roughness texture)
    m_ext = bpy.data.materials.new("RedPolymer_Exterior")
    m_ext.use_nodes = True
    nt = m_ext.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = base_rgb
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = 0.12
    bsdf.inputs["Coat Roughness"].default_value = 0.24
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = rough_img
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(tex_node.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])

    # 1: RedPolymer_Bore (smooth molded interior)
    m_bore = bpy.data.materials.new("RedPolymer_Bore")
    m_bore.use_nodes = True
    bsdf_b = m_bore.node_tree.nodes["Principled BSDF"]
    bsdf_b.inputs["Base Color"].default_value = base_rgb
    bsdf_b.inputs["Metallic"].default_value = 0.0
    bsdf_b.inputs["Roughness"].default_value = 0.30
    bsdf_b.inputs["Coat Weight"].default_value = 0.12
    bsdf_b.inputs["Coat Roughness"].default_value = 0.24

    # 2: RedPolymer_RimAndClosedTop
    m_rim = bpy.data.materials.new("RedPolymer_RimAndClosedTop")
    m_rim.use_nodes = True
    bsdf_r = m_rim.node_tree.nodes["Principled BSDF"]
    bsdf_r.inputs["Base Color"].default_value = base_rgb
    bsdf_r.inputs["Metallic"].default_value = 0.0
    bsdf_r.inputs["Roughness"].default_value = 0.27
    bsdf_r.inputs["Coat Weight"].default_value = 0.12
    bsdf_r.inputs["Coat Roughness"].default_value = 0.24

    return [m_ext, m_bore, m_rim]


def make_pen_materials(tex: dict[str, Path]) -> list[bpy.types.Material]:
    col_img = load_packed_image(tex["pen_color"], "sRGB")
    rough_img = load_packed_image(tex["pen_rough"], "Non-Color")

    # 0: White barrel with Deli No. 6817 artwork + print roughness
    m_barrel = bpy.data.materials.new("White_polypropylene_printed_barrel")
    m_barrel.use_nodes = True
    nt = m_barrel.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.50
    bsdf.inputs["Coat Weight"].default_value = 0.0
    bsdf.inputs["Coat Roughness"].default_value = 0.26

    tc = nt.nodes.new("ShaderNodeTexImage")
    tc.image = col_img
    nt.links.new(tc.outputs["Color"], bsdf.inputs["Base Color"])

    tr = nt.nodes.new("ShaderNodeTexImage")
    tr.image = rough_img
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(tr.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])

    # 1: White nose & stepped collar with subtle red ink staining near nib lip (driven by Color attribute)
    m_nose = bpy.data.materials.new("White_nose_stained_lip")
    m_nose.use_nodes = True
    nt_n = m_nose.node_tree
    bsdf_n = nt_n.nodes["Principled BSDF"]
    bsdf_n.inputs["Metallic"].default_value = 0.0
    bsdf_n.inputs["Roughness"].default_value = 0.30
    bsdf_n.inputs["Coat Weight"].default_value = 0.12
    bsdf_n.inputs["Coat Roughness"].default_value = 0.26
    vc_n = nt_n.nodes.new("ShaderNodeVertexColor")
    vc_n.layer_name = "Col"
    nt_n.links.new(vc_n.outputs["Color"], bsdf_n.inputs["Base Color"])

    # 2: Red ink-saturated porous felt nib
    m_nib = bpy.data.materials.new("Red_ink_saturated_felt_nib")
    m_nib.use_nodes = True
    nt_f = m_nib.node_tree
    bsdf_f = nt_f.nodes["Principled BSDF"]
    bsdf_f.inputs["Metallic"].default_value = 0.0
    bsdf_f.inputs["Roughness"].default_value = 0.89
    bsdf_f.inputs["Coat Weight"].default_value = 0.0
    vc_f = nt_f.nodes.new("ShaderNodeVertexColor")
    vc_f.layer_name = "Col"
    nt_f.links.new(vc_f.outputs["Color"], bsdf_f.inputs["Base Color"])

    # 3: Glossy red molded rear plug
    m_rear = bpy.data.materials.new("Red_molded_rear_closure")
    m_rear.use_nodes = True
    nt_r = m_rear.node_tree
    bsdf_r = nt_r.nodes["Principled BSDF"]
    bsdf_r.inputs["Base Color"].default_value = (0.635, 0.012, 0.021, 1.0)
    bsdf_r.inputs["Metallic"].default_value = 0.0
    bsdf_r.inputs["Roughness"].default_value = 0.29
    bsdf_r.inputs["Coat Weight"].default_value = 0.18
    bsdf_r.inputs["Coat Roughness"].default_value = 0.26

    return [m_barrel, m_nose, m_nib, m_rear]


# ---------------------------------------------------------------------------
# Asset Builders
# ---------------------------------------------------------------------------
def build_bigai(tex: dict[str, Path]) -> bpy.types.Object:
    """Build closed-end, thick-walled, conformal-bore red pen cap (bigai.glb).

    -X (-20.00 mm) = OPEN MOUTH (matches real-eval ep00/ep09 poses!)
    +X (+20.00 mm) = CLOSED END with shallow recessed circular dish (matches real Deli 6817 cap!)
    """
    # Material indices: 0=Exterior, 1=Bore, 2=RimAndClosedTop
    # Profile ordered continuously from closed exterior center -> exterior cylinder -> mouth lip -> bore -> inner backstop center
    profile = [
        # Closed end shallow recessed circular dish (+19.00 .. +20.00 mm)
        (19.00 * MM, 0.00 * MM, 2),
        (19.00 * MM, 5.20 * MM, 2),
        (19.25 * MM, 5.65 * MM, 2),
        (19.85 * MM, 6.10 * MM, 2),
        (20.00 * MM, 6.40 * MM, 2),
        (20.00 * MM, 7.15 * MM, 2),
        # Smooth molded outer closed-top shoulder fillet (R 7.15 -> 8.70 mm)
        (19.85 * MM, 7.65 * MM, 2),
        (19.50 * MM, 8.15 * MM, 2),
        (18.95 * MM, 8.50 * MM, 2),
        (18.20 * MM, 8.66 * MM, 2),
        (17.50 * MM, 8.70 * MM, 0),
        # Main cylindrical exterior (OD = 17.40 mm, R = 8.70 mm)
        (-19.40 * MM, 8.70 * MM, 2),
        # Smoothly rounded outer mouth rim (outer OD 17.40 -> flat face R 8.35..6.85 mm!)
        (-19.65 * MM, 8.65 * MM, 2),
        (-19.90 * MM, 8.50 * MM, 2),
        (-20.00 * MM, 8.30 * MM, 2),
        # Wide flat 90-deg stop face (R 8.30 -> 6.85 mm) + 0.25 mm x 45 deg lead-in chamfer (rim ID 13.70 -> bore ID 13.20 mm)
        (-20.00 * MM, 6.85 * MM, 2),
        (-19.75 * MM, 6.60 * MM, 1),
        # Collar seating bore (ID = 13.20 mm, R = 6.60 mm; thick 2.10 mm mouth wall -> -1.05 mm SDF depth!)
        (-14.20 * MM, 6.60 * MM, 1),
        # Conical self-centering funnel (ID 13.20 -> 8.80 mm over 6.0 mm, parallel to pen nose cone!)
        (-8.20 * MM, 4.40 * MM, 1),
        # Inner ferrule & nib chamber (ID = 8.80 mm, R = 4.40 mm; wall thickness = 4.30 mm!)
        (14.00 * MM, 4.40 * MM, 1),
        (14.40 * MM, 4.00 * MM, 1),
        (14.50 * MM, 3.50 * MM, 1),
        # Solid closed internal backstop (4.50 mm thick solid plastic behind dish floor at +19.00 mm!)
        (14.50 * MM, 0.00 * MM, 1),
    ]

    bm = build_revolved_bmesh(profile, n_seg=N_RADIAL, uv_x_range=(-20.0 * MM, 20.0 * MM))
    mesh = bpy.data.meshes.new("RedPenCap_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("RedPenCap_Body", mesh)
    bpy.context.collection.objects.link(obj)
    for m in make_cap_materials(tex):
        obj.data.materials.append(m)

    verify_topology_gates("bigai", obj)
    return obj


def build_whiteboard_pen_nocap(tex: dict[str, Path]) -> bpy.types.Object:
    """Build single-manifold watertight uncapped Deli No. 6817 whiteboard marker.

    -X (-63.50 mm) = red felt bullet nib
    +X (+63.50 mm) = glossy red rear plug
    Exact outer envelope: 127.00 x 15.113 x 15.113 mm (matches original & ep00-09 layouts!).
    """
    # Material indices: 0=WhiteBarrel, 1=WhiteNoseStained, 2=RedFeltNib, 3=RedRearPlug
    profile = [
        # Red felt bullet nib (-63.50 .. -55.60 mm, OD = 5.00 mm)
        (-63.50 * MM, 0.000 * MM, 2),
        (-63.42 * MM, 0.650 * MM, 2),
        (-63.15 * MM, 1.280 * MM, 2),
        (-62.65 * MM, 1.820 * MM, 2),
        (-61.95 * MM, 2.220 * MM, 2),
        (-61.00 * MM, 2.440 * MM, 2),
        (-59.80 * MM, 2.500 * MM, 2),
        (-55.65 * MM, 2.460 * MM, 2),
        # Crisp step from felt nib to white ferrule lip (-55.65 .. -55.45 mm)
        (-55.60 * MM, 2.520 * MM, 1),
        (-55.60 * MM, 3.450 * MM, 1),
        (-55.40 * MM, 3.680 * MM, 1),
        # Cylindrical white ferrule (-55.40 .. -49.50 mm, OD = 7.36 mm)
        (-54.60 * MM, 3.680 * MM, 1),
        (-52.50 * MM, 3.680 * MM, 1),
        (-49.50 * MM, 3.680 * MM, 1),
        # Tapered white nose cone (-49.50 .. -43.40 mm, OD 7.36 -> 12.20 mm)
        (-46.50 * MM, 4.890 * MM, 1),
        (-43.55 * MM, 6.040 * MM, 1),
        (-43.35 * MM, 6.100 * MM, 1),
        # Stepped seating collar (-43.35 .. -38.61 mm, OD = 12.20 mm; 0.50 mm radial clearance in 13.20 mm cap!)
        (-38.61 * MM, 6.100 * MM, 1),
        # Crisp flat 90-deg barrel shoulder at X = -38.61 mm (R 6.10 -> 7.45 mm flat, tiny 0.10 mm outer corner bevel to 7.5565 mm)
        # Gives 0.71 mm flat-on-flat axial stop against cap mouth R=6.85..8.30 mm — ZERO wedging!
        (-38.61 * MM, 7.450 * MM, 0),
        (-38.51 * MM, 7.5565 * MM, 0),
        # Main white cylindrical barrel with Deli No. 6817 label (-38.25 .. +59.25 mm, OD = 15.113 mm)
        (-15.00 * MM, 7.5565 * MM, 0),
        (10.00 * MM, 7.5565 * MM, 0),
        (35.00 * MM, 7.5565 * MM, 0),
        (59.15 * MM, 7.5565 * MM, 0),
        (59.40 * MM, 7.450 * MM, 0),
        (59.56 * MM, 7.150 * MM, 0),
        # Rear collar seam -> glossy red rear closure plug (+59.56 .. +63.50 mm, OD = 13.46 mm)
        (59.56 * MM, 6.730 * MM, 3),
        (61.60 * MM, 6.730 * MM, 3),
        (62.25 * MM, 6.550 * MM, 3),
        (62.80 * MM, 6.100 * MM, 3),
        (63.20 * MM, 5.200 * MM, 3),
        (63.42 * MM, 3.600 * MM, 3),
        (63.50 * MM, 0.000 * MM, 3),
    ]

    bm = build_revolved_bmesh(profile, n_seg=N_RADIAL, uv_x_range=(-38.61 * MM, 59.56 * MM))
    mesh = bpy.data.meshes.new("WhiteboardPenNoCap_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    # Paint per-corner vertex color attribute "Col" for stained white nose lip & saturated felt nib
    col_attr = mesh.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="CORNER")
    for poly in mesh.polygons:
        mi = poly.material_index
        for li in poly.loop_indices:
            v = mesh.vertices[mesh.loops[li].vertex_index].co
            x_mm = v.x * 1000.0
            theta = math.atan2(v.z, v.y)
            if mi == 1:
                # White polypropylene nose with subtle irregular red ink staining right around nib exit (-55.6..-54.5 mm)
                stain_reach = -54.75 + 0.32 * math.sin(3.0 * theta + 0.7) + 0.18 * math.cos(5.0 * theta - 0.4)
                t = max(0.0, min(1.0, (stain_reach - x_mm) / 0.85))
                t = t * t * (3.0 - 2.0 * t)
                r = 0.870 * (1.0 - t) + 0.720 * t
                g = 0.870 * (1.0 - t) + 0.180 * t
                b = 0.890 * (1.0 - t) + 0.200 * t
                col_attr.data[li].color = (r, g, b, 1.0)
            elif mi == 2:
                # Deep ink-saturated porous red felt nib (slightly darker near tip)
                t = max(0.0, min(1.0, (-x_mm - 55.6) / 7.9))
                r = 0.245 * (1.0 - 0.30 * t)
                g = 0.011 * (1.0 - 0.35 * t)
                b = 0.018 * (1.0 - 0.35 * t)
                col_attr.data[li].color = (r, g, b, 1.0)
            else:
                col_attr.data[li].color = (1.0, 1.0, 1.0, 1.0)

    obj = bpy.data.objects.new("WhiteboardPenNoCap_Body", mesh)
    bpy.context.collection.objects.link(obj)
    for m in make_pen_materials(tex):
        obj.data.materials.append(m)

    verify_topology_gates("whiteboard_pen_nocap", obj)
    return obj


# ---------------------------------------------------------------------------
# Export Single Object to GLB
# ---------------------------------------------------------------------------
def export_glb(obj: bpy.types.Object, out_path: Path) -> str:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_attributes=True,
    )
    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"[EXPORT] {out_path} ({out_path.stat().st_size} bytes, sha256={digest})")
    return digest


# ---------------------------------------------------------------------------
# Studio Audit Renders (Cycles CPU, crisp denoised 5-view engineering audit)
# ---------------------------------------------------------------------------
def setup_render_scene():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 840
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"

    world = bpy.data.worlds.new("AuditStudio")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.38, 0.40, 0.43, 1.0)
    bg.inputs[1].default_value = 0.55

    # Calibrated studio lighting (realistic exposure under AgX — true deep crimson red!)
    def add_area(name, loc, target, energy, size):
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.energy = energy
        ldata.size = size
        lobj = bpy.data.objects.new(name, ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = Vector(loc)
        lobj.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        return lobj

    add_area("KeyLight", (0.18, -0.24, 0.26), (0, 0, 0), 2.2, 0.24)
    add_area("FillLight", (-0.22, -0.18, 0.14), (0, 0, 0), 0.9, 0.30)
    add_area("RimLight", (0.0, 0.24, 0.20), (0, 0, 0), 1.4, 0.22)

    cam_data = bpy.data.cameras.new("AuditCam")
    cam_data.lens = 70.0
    cam_data.clip_start = 0.001
    cam_obj = bpy.data.objects.new("AuditCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


def render_view(cam_obj, loc, target, out_png: Path, lens=70.0, ortho_scale=None):
    cam_obj.data.type = "ORTHO" if ortho_scale is not None else "PERSP"
    if ortho_scale is not None:
        cam_obj.data.ortho_scale = ortho_scale
    else:
        cam_obj.data.lens = lens
    cam_obj.location = Vector(loc)
    cam_obj.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)
    print(f"[RENDER] {out_png}")


def make_copy(obj: bpy.types.Object, name: str, loc=(0, 0, 0), rot_deg=(0, 0, 0)) -> bpy.types.Object:
    dup = obj.copy()
    dup.data = obj.data.copy()
    dup.name = name
    dup.location = Vector(loc)
    dup.rotation_euler = Euler([math.radians(a) for a in rot_deg], "XYZ")
    bpy.context.collection.objects.link(dup)
    return dup


def make_flat_cut_mat(name: str, rgb: tuple[float, float, float]) -> bpy.types.Material:
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.55
    bsdf.inputs["Metallic"].default_value = 0.0
    return m


def slice_half_y(obj: bpy.types.Object, cut_mat: bpy.types.Material):
    """Slice away Y < 0 half cleanly in world space and cap the cut plane with crisp flat shading."""
    bpy.context.view_layer.update()
    cut_mat_idx = len(obj.data.materials)
    obj.data.materials.append(cut_mat)

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    world_mat = obj.matrix_world.copy()
    inv_mat = world_mat.inverted()
    bmesh.ops.transform(bm, matrix=world_mat, verts=bm.verts)
    old_faces = set(bm.faces)
    geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
    bmesh.ops.bisect_plane(
        bm,
        geom=geom,
        plane_co=Vector((0.0, 0.0, 0.0)),
        plane_no=Vector((0.0, 1.0, 0.0)),
        clear_inner=True,
        clear_outer=False,
        use_snap_center=False,
    )
    b_edges = [e for e in bm.edges if len(e.link_faces) == 1]
    if b_edges:
        res = bmesh.ops.holes_fill(bm, edges=b_edges, sides=0)
        for f in res.get("faces", []):
            f.material_index = cut_mat_idx
            f.smooth = False
        # Mark boundary edges sharp so cylinder shading never bleeds across cut plane
        for e in b_edges:
            e.smooth = False
    bmesh.ops.transform(bm, matrix=inv_mat, verts=bm.verts)
    bm.normal_update()
    bm.to_mesh(obj.data)
    bm.free()


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    tex = ensure_textures()

    cap_obj = build_bigai(tex)
    pen_obj = build_whiteboard_pen_nocap(tex)

    # Export canonical metric GLBs directly to ASSETS_DIR
    cap_glb = ASSETS_DIR / "bigai.glb"
    pen_glb = ASSETS_DIR / "whiteboard_pen_nocap.glb"
    cap_sha = export_glb(cap_obj, cap_glb)
    pen_sha = export_glb(pen_obj, pen_glb)

    manifest = {
        "bigai": {"path": str(cap_glb), "sha256": cap_sha},
        "whiteboard_pen_nocap": {"path": str(pen_glb), "sha256": pen_sha},
    }
    (AUDIT_DIR / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # Save clean Blender scene with both canonical objects + seated dry-fit copy for user inspection
    seated_cap = make_copy(cap_obj, "DryFit_Cap_Seated", loc=(-0.05861, 0.040, 0.0), rot_deg=(0, 0, 180))
    seated_pen = make_copy(pen_obj, "DryFit_Pen_Seated", loc=(0.0, 0.040, 0.0), rot_deg=(0, 0, 0))
    bpy.ops.wm.save_as_mainfile(filepath=str(AUDIT_DIR / "cap_pen_assets.blend"))
    print(f"[BLEND] Saved {AUDIT_DIR / 'cap_pen_assets.blend'}")

    cam = setup_render_scene()

    def set_visible(objs):
        s = set(objs)
        for o in bpy.data.objects:
            if o.type == "MESH":
                o.hide_render = o not in s

    # VIEW 1: Cap dual view (left copy shows OPEN MOUTH facing camera, right copy shows CLOSED RECESSED TOP facing camera!)
    # Open mouth is at -X -> rotate +135 deg around Z so (-1, 0, 0) points to (+0.71, -0.71, 0) right toward camera at -Y!
    # Closed top is at +X -> rotate -135 deg around Z so (+1, 0, 0) points to (-0.71, -0.71, 0) right toward camera at -Y!
    cap_open_v = make_copy(cap_obj, "Render_Cap_Open", loc=(-0.024, 0.0, 0.0), rot_deg=(0, 0, 135))
    cap_closed_v = make_copy(cap_obj, "Render_Cap_Closed", loc=(0.024, 0.0, 0.0), rot_deg=(0, 0, -135))
    set_visible([cap_open_v, cap_closed_v])
    render_view(cam, (0.0, -0.115, 0.036), (0.0, 0.0, 0.0), AUDIT_DIR / "01_cap_open_and_closed_ends.png", lens=65.0)

    # VIEW 2: Full pen overview (entire 127mm pen from red felt nib to red rear plug!)
    pen_v = make_copy(pen_obj, "Render_Pen", loc=(0.0, 0.0, 0.0), rot_deg=(0, 0, 0))
    set_visible([pen_v])
    render_view(cam, (0.0, -0.220, 0.075), (0.0, 0.0, 0.0), AUDIT_DIR / "02_pen_overview.png", lens=55.0)

    # VIEW 3: Coaxial alignment before insertion (entire cap + entire pen nose/barrel!)
    cap_pre = make_copy(cap_obj, "Render_Cap_Pre", loc=(-0.0935, 0.0, 0.0), rot_deg=(0, 0, 180))
    set_visible([pen_v, cap_pre])
    render_view(cam, (-0.028, -0.280, 0.080), (-0.028, 0.0, 0.0), AUDIT_DIR / "03_coaxial_alignment_before_insert.png", lens=55.0)

    # VIEW 4: Fully seated dry-fit (entire 142.1mm capped marker!)
    cap_seat = make_copy(cap_obj, "Render_Cap_Seat", loc=(-0.05861, 0.0, 0.0), rot_deg=(0, 0, 180))
    set_visible([pen_v, cap_seat])
    render_view(cam, (-0.008, -0.255, 0.075), (-0.008, 0.0, 0.0), AUDIT_DIR / "04_dryfit_seated_assembly.png", lens=55.0)

    # VIEW 5: Precision Longitudinal Cutaway (Y=0 orthographic section of seated cap + pen!)
    cap_cut = make_copy(cap_obj, "Render_Cap_Cut", loc=(-0.05861, 0.0, 0.0), rot_deg=(0, 0, 180))
    pen_cut = make_copy(pen_obj, "Render_Pen_Cut", loc=(0.0, 0.0, 0.0), rot_deg=(0, 0, 0))
    slice_half_y(cap_cut, make_flat_cut_mat("Cap_CutSection", (0.28, 0.015, 0.020)))
    slice_half_y(pen_cut, make_flat_cut_mat("Pen_CutSection", (0.76, 0.78, 0.80)))
    set_visible([cap_cut, pen_cut])
    render_view(cam, (-0.052, -0.140, 0.000), (-0.052, 0.0, 0.0), AUDIT_DIR / "05_seated_cutaway_section.png", ortho_scale=0.078)

    print("[DONE] All GLBs built, gated, exported, and rendered cleanly.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
