"""Blender background renderer for measured S1 and towel motion caches."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.simulation_config.glb_geometry import read_glb


def material(name, color, roughness, metal=0):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Metallic"].default_value = metal
    return mat


def mesh_object(name, vertices, faces, mat, smooth=True):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", np.full(len(mesh.polygons), smooth, dtype=bool))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def aim(obj, at):
    obj.rotation_euler = (Vector(at) - obj.location).to_track_quat("-Z", "Y").to_euler()


def setup(out, motion):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    world = bpy.data.worlds.new("Studio")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.48, 0.52, 0.60, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.40
    cloth_mat = material("Navy cotton", (0.014, 0.045, 0.115), 0.91)
    cloth_mat.node_tree.nodes["Principled BSDF"].inputs["Sheen Weight"].default_value = 0.28
    towel = mesh_object("Navy towel", motion["points"][0], motion["faces"], cloth_mat)
    shell = towel.modifiers.new("Physical thickness", "SOLIDIFY")
    shell.thickness = json.loads((out / "asset.json").read_text())["thickness_m"]
    shell.offset = 0
    glb = read_glb(out / "render_robot.glb")
    names = list(motion["body_names"])
    inverse = {
        n["name"]: np.linalg.inv(np.array(n["matrix"]).reshape(4, 4).T)
        for n in glb["document"]["nodes"]
    }
    metals = [
        material("Robot " + str(i), m["pbrMetallicRoughness"]["baseColorFactor"][:3], 0.43, 0.18)
        for i, m in enumerate(glb["document"]["materials"])
    ]
    bodies = []
    for node in glb["primitives"]:
        name = node["node"]
        inv = inverse[name]
        pts = node["vertices"] @ inv[:3, :3].T + inv[:3, 3]
        obj = mesh_object(name, pts, node["faces"], metals[node["material"]])
        obj.rotation_mode = "QUATERNION"
        bodies.append((names.index(name), obj))
    table = material("Table", (0.67, 0.69, 0.69), 0.48)
    bpy.ops.wm.usd_import(
        filepath=str(out / "table.usdc"), import_cameras=False, import_lights=False
    )
    for obj in bpy.context.selected_objects:
        if obj.type == "MESH":
            obj.hide_render = "TabletopContact" in obj.name
            obj.data.materials.clear()
            obj.data.materials.append(table)
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -0.012))
    bpy.context.object.data.materials.append(material("Studio floor", (0.22, 0.25, 0.29), 0.85))
    bpy.ops.object.camera_add(location=(1.65, -2.17, 1.65))
    camera = bpy.context.object
    aim(camera, (0.40, 0.0, 1.0))
    camera.data.lens = 48
    scene.camera = camera
    for loc, watts, size, color in [
        ((1, -2, 3.6), 240, 2.5, (1, 0.91, 0.79)),
        ((-1, 0.6, 2.8), 260, 2, (0.80, 0.87, 1)),
        ((2, 1.2, 2.4), 155, 1.6, (0.88, 0.95, 1)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=loc)
        light = bpy.context.object
        light.data.energy, light.data.shape, light.data.size, light.data.color = (
            watts,
            "DISK",
            size,
            color,
        )
        aim(light, (0.5, 0, 0.9))
    return scene, towel, bodies


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("backend", choices=("physx", "vbd", "agipc", "stiffgipc"))
    parser.add_argument("--preview", type=int, help="render one measured frame to PNG")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    out = args.out.resolve()
    case = out / args.backend / "shake"
    status = json.loads((case / "status.json").read_text())
    if status["status"] != "completed":
        raise ValueError("A completed simulation is required for rendering")
    with np.load(case / "motion.npz", allow_pickle=False) as cache:
        motion = dict(cache)
    steps, dt = motion["steps"], float(motion["dt"])
    if (
        not np.array_equal(steps, np.arange(1, status["step"] + 1, 5))
        or str(motion["trajectory_sha256"]) != status["trajectory_sha256"]
        or str(motion["backend"]) != args.backend
    ):
        raise ValueError("Motion cache does not match the simulation")
    scene, towel, bodies = setup(out, motion)
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 8
    scene.cycles.use_denoising = True
    if not args.cpu:
        preferences = bpy.context.preferences.addons["cycles"].preferences
        preferences.compute_device_type = "OPTIX"
        preferences.get_devices()
        devices = [d for d in preferences.devices if d.type == "OPTIX"]
        if not devices:
            raise RuntimeError("OptiX unavailable; --cpu selects CPU Cycles")
        for device in preferences.devices:
            device.use = device == devices[0]
        scene.cycles.device = "GPU"
    scene.render.resolution_x, scene.render.resolution_y = 800, 600
    scene.render.resolution_percentage = 100
    scene.render.fps = round(1 / (5 * dt))
    scene.render.use_persistent_data = True
    scene.frame_start, scene.frame_end = 1, len(steps)

    def sample(scene, *unused):
        frame = scene.frame_current - 1
        towel.data.vertices.foreach_set("co", np.ascontiguousarray(motion["points"][frame]).ravel())
        towel.data.update()
        for index, obj in bodies:
            x, y, z, qx, qy, qz, qw = motion["poses"][frame, index]
            obj.location = (x, y, z)
            obj.rotation_quaternion = (qw, qx, qy, qz)

    bpy.app.handlers.frame_change_pre.append(sample)
    if args.preview:
        scene.frame_set(args.preview)
        scene.render.filepath = str(case / "blender-preview.png")
        bpy.ops.render.render(write_still=True)
    else:
        scene.render.image_settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.ffmpeg.constant_rate_factor = "HIGH"
        scene.render.filepath = str(case / "blender.mp4")
        bpy.ops.render.render(animation=True)

        def digest(file):
            with file.open("rb") as stream:
                return hashlib.file_digest(stream, "sha256").hexdigest()

        provenance = dict(
            backend=args.backend,
            blender=bpy.app.version_string,
            engine=scene.render.engine,
            samples=scene.cycles.samples,
            frames=len(steps),
            fps=scene.render.fps,
            trajectory_sha256=status["trajectory_sha256"],
            motion_sha256=digest(case / "motion.npz"),
            video_sha256=digest(case / "blender.mp4"),
            robot_sha256=digest(out / "render_robot.glb"),
        )
        (case / "blender.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
