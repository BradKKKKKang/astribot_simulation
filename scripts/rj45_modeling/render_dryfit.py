"""Independent manager audit: dry-fit alignment & collider cross-section of ATX chassis + blue RJ45 cable."""
import json
import math
import os
from pathlib import Path

import bpy
import bmesh
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
ASSET_DIR = Path(os.environ.get("ASTRIBOT_ASSETS_ROOT", "/home/zihengkang/assets")).expanduser() / "rj45_insertion"
META_DIR = ROOT / "config/assets/metadata/rj45_insertion"
OUT_DIR = ROOT / "outputs/rj45_modeling_audit/dryfit"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_glb(path: Path, collection_name: str):
    col = bpy.data.collections.new(collection_name)
    bpy.context.scene.collection.children.link(col)
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    created = [o for o in bpy.data.objects if o not in before]
    roots = [o for o in created if o.parent is None]
    for o in created:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)
    parent = bpy.data.objects.new(collection_name + "_Root", None)
    col.objects.link(parent)
    for r in roots:
        r.parent = parent
    return parent, created


def setup_studio(samples=48, res=(1280, 960)):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x = res[0]
    scene.render.resolution_y = res[1]
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.35, 0.37, 0.40, 1.0)
    bg.inputs["Strength"].default_value = 0.85

    def area_light(name, loc, target, energy, size):
        data = bpy.data.lights.new(name, type="AREA")
        data.energy = energy
        data.size = size
        ob = bpy.data.objects.new(name, data)
        scene.collection.objects.link(ob)
        ob.location = Vector(loc)
        direction = Vector(target) - ob.location
        ob.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return ob

    return area_light


def aim_camera(name, loc, target, lens=65.0, ortho_scale=None):
    cam_data = bpy.data.cameras.new(name)
    if ortho_scale is not None:
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = ortho_scale
    else:
        cam_data.type = "PERSP"
        cam_data.lens = lens
    cam_data.clip_start = 0.0005
    cam_data.clip_end = 10.0
    cam = bpy.data.objects.new(name, cam_data)
    bpy.context.scene.collection.objects.link(cam)
    cam.location = Vector(loc)
    direction = Vector(target) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam
    return cam


def render_visual_dryfit():
    chassis_meta = json.loads((META_DIR / "atx_chassis_metadata.json").read_text())
    mouth = Vector(chassis_meta["socket_mouth_center_m"])

    clear_scene()
    area_light = setup_studio(samples=48, res=(1280, 960))
    area_light("Key", (mouth.x - 0.14, mouth.y - 0.22, mouth.z + 0.18), mouth, 12.0, 0.25)
    area_light("Fill", (mouth.x + 0.18, mouth.y - 0.18, mouth.z + 0.06), mouth, 6.0, 0.30)
    area_light("Rim", (mouth.x + 0.05, mouth.y - 0.12, mouth.z - 0.14), mouth, 4.0, 0.20)

    import_glb(ASSET_DIR / "atx_chassis_visual.glb", "ChassisVisual")
    cable_root, _ = import_glb(ASSET_DIR / "rj45_short_cable_full_visual.glb", "CableFullVisual")

    # 1) Approach view: plug nose 15 mm in front of socket mouth (Y = mouth.y - 0.015)
    cable_root.location = Vector((mouth.x, mouth.y - 0.015, mouth.z))
    aim_camera(
        "CamApproach",
        (mouth.x + 0.055, mouth.y - 0.095, mouth.z + 0.038),
        (mouth.x + 0.002, mouth.y - 0.012, mouth.z - 0.002),
        lens=75.0,
    )
    bpy.context.scene.render.filepath = str(OUT_DIR / "01_dryfit_approach.png")
    bpy.ops.render.render(write_still=True)

    # 2) Seated exterior view: plug nose at mouth.y + 0.0145 m (fully inserted!)
    cable_root.location = Vector((mouth.x, mouth.y + 0.0145, mouth.z))
    aim_camera(
        "CamSeated",
        (mouth.x + 0.055, mouth.y - 0.080, mouth.z + 0.035),
        (mouth.x + 0.002, mouth.y - 0.008, mouth.z - 0.002),
        lens=80.0,
    )
    bpy.context.scene.render.filepath = str(OUT_DIR / "02_dryfit_seated_exterior.png")
    bpy.ops.render.render(write_still=True)


def make_flat_mat(name, rgba):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = 0.45
    return mat


def bisect_keep_lower(objs, cut_z):
    for ob in objs:
        if ob.type != "MESH":
            continue
        bpy.context.view_layer.update()
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        bm.transform(ob.matrix_world)
        geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
        bmesh.ops.bisect_plane(
            bm,
            geom=geom,
            plane_co=Vector((0.0, 0.0, cut_z)),
            plane_no=Vector((0.0, 0.0, 1.0)),
            clear_outer=True,
            clear_inner=False,
        )
        # Fill the cut cap cleanly for visual clarity
        boundary_edges = [e for e in bm.edges if e.is_boundary]
        if boundary_edges:
            try:
                bmesh.ops.contextual_create(bm, geom=boundary_edges)
            except Exception:
                pass
        bm.transform(ob.matrix_world.inverted())
        bm.to_mesh(ob.data)
        bm.free()
        ob.data.update()


def render_collider_section():
    chassis_meta = json.loads((META_DIR / "atx_chassis_metadata.json").read_text())
    mouth = Vector(chassis_meta["socket_mouth_center_m"])

    clear_scene()
    area_light = setup_studio(samples=48, res=(1280, 960))
    area_light("TopKey", (mouth.x, mouth.y, mouth.z + 0.12), mouth, 0.12, 0.12)
    area_light("SideKey", (mouth.x + 0.08, mouth.y - 0.08, mouth.z + 0.08), mouth, 0.06, 0.10)

    sock_root, sock_objs = import_glb(ASSET_DIR / "atx_chassis_rj45_socket_collider.glb", "SocketCol")
    plug_root, plug_objs = import_glb(ASSET_DIR / "rj45_plug_body_collider.glb", "PlugCol")
    latch_root, latch_objs = import_glb(ASSET_DIR / "rj45_plug_latch_collider.glb", "LatchCol")

    # Place Plug + Latch seated at mouth + (0, +14.5 mm, 0)
    seated = Vector((mouth.x, mouth.y + 0.0145, mouth.z))
    plug_root.location = seated
    latch_root.location = seated

    m_sock = make_flat_mat("SockMat", (0.28, 0.42, 0.52, 1.0))
    m_plug = make_flat_mat("PlugMat", (0.12, 0.45, 0.85, 1.0))
    m_latch = make_flat_mat("LatchMat", (0.95, 0.55, 0.12, 1.0))
    for objs, m in [(sock_objs, m_sock), (plug_objs, m_plug), (latch_objs, m_latch)]:
        for o in objs:
            if o.type == "MESH":
                o.data.materials.clear()
                o.data.materials.append(m)

    bpy.context.view_layer.update()
    # Cut horizontally through Z = mouth.z + 0.0001 (just above Z=0 center plane)
    bisect_keep_lower(sock_objs + plug_objs + latch_objs, mouth.z + 0.00005)

    # Top-down orthographic view looking along -Z onto the XY cross-section
    cam = aim_camera(
        "CamSectionTop",
        (mouth.x + 0.002, mouth.y - 0.004, mouth.z + 0.08),
        (mouth.x + 0.002, mouth.y - 0.004, mouth.z),
        ortho_scale=0.056,
    )
    # Orient camera so +Y is UP on screen and +X is RIGHT
    cam.rotation_euler = (0.0, 0.0, 0.0)
    bpy.context.scene.render.filepath = str(OUT_DIR / "03_dryfit_collider_section_xy.png")
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    render_visual_dryfit()
    render_collider_section()
    print("Dry-fit renders completed successfully.")
