"""Build the short patch cable in Blender 4.2.10. Geometry tables are in mm.

Run from any directory with blender -b --python /path/to/build_cable.py.
All asset origins are physical attachment frames. Only the showcase is posed.
"""
import json
import math
import os
import struct
import sys
import traceback
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(os.environ.get("ASTRIBOT_ASSETS_ROOT", "/home/zihengkang/assets")).expanduser() / "rj45_insertion"
META_DIR = ROOT / "config/assets/metadata/rj45_insertion"
RENDERS = ROOT / "outputs/rj45_modeling_audit/cable"
MM = 0.001
PITCH = 18.75
RADIUS = 2.75
HINGE = Vector((3.30, -2.20, 0))
ANGLE = -12.9
PINS = tuple((i - 3.5) * 1.02 for i in range(8))
M = {}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def material(name, rgb, roughness, metal=0, transmission=0, ior=1.46, coat=0):
    def linear(s):
        return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4

    m = bpy.data.materials.new(name)
    m.use_nodes = True
    color = (*map(linear, rgb), 1)
    bs = m.node_tree.nodes.get("Principled BSDF")
    for key, value in {
        "Base Color": color, "Metallic": metal, "Roughness": roughness,
        "IOR": ior, "Transmission Weight": transmission, "Coat Weight": coat,
        "Coat Roughness": 0.24,
    }.items():
        bs.inputs[key].default_value = value
    m.diffuse_color = color
    return m


def make_materials():
    M.update(
        pc=material("Tool-polished clear polycarbonate", (.986, .993, 1), .085, transmission=1, ior=1.58),
        cap=material("Clear flexible vinyl dust cover", (.981, .985, .994), .16, transmission=.97, ior=1.49),
        gold=material("Gold plated phosphor bronze", (.99, .755, .303), .22, metal=.89),
        copper=material("Copper conductor", (.86, .48, .26), .28, metal=.82),
        pvc=material("Royal blue molded PVC", (.029, .161, .428), .36, coat=.065),
        jacket=material("Blue extruded cable jacket", (.026, .164, .415), .30, coat=.085),
        white=material("Natural PE insulation", (.936, .931, .878), .39),
    )
    for key in ("pvc", "jacket"):
        M[key].node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = .15
    for key, rgb in {"orange": (.91, .42, .12), "green": (.14, .49, .31),
                     "blue": (.13, .39, .74), "brown": (.47, .27, .17)}.items():
        M[key] = material(key.capitalize() + " PE insulation", rgb, .37)


def mesh_object(name, vertices, faces, mat=None, smooth=False, triangulate=False):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(v * MM for v in p) for p in vertices], [], faces)
    mesh.update()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    if triangulate:
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    if mat:
        mesh.materials.append(mat)
    if smooth:
        for p in mesh.polygons:
            p.use_smooth = True
        mesh.set_sharp_from_angle(angle=math.radians(36))
    return obj


def ring_mesh(rings, closed_ends=True):
    n = len(rings[0])
    verts = [p for ring in rings for p in ring]
    faces = []
    for a in range(0, len(verts) - n, n):
        for i in range(n):
            j = (i + 1) % n
            faces.append((a + i, a + j, a + n + j, a + n + i))
    if closed_ends:
        faces.extend([tuple(reversed(range(n))), tuple(range(len(verts) - n, len(verts)))])
    return verts, faces


def loft(name, rings, mat, smooth=True, collider=False):
    return mesh_object(name, *ring_mesh(rings), mat, smooth, collider)


def section(y, lo, hi, half_z, fillet, *, sides=4, circle=0, relief=0, flutes=None):
    """Rounded XZ outline. The +X lands root the guard and form the latch bed."""
    xmid, hx = (hi + lo) / 2, (hi - lo) / 2
    corner = min(fillet, hx * .76, half_z * .76)
    pts = []
    right = []
    for quadrant, (sx, sz) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        for i in range(sides + 1):
            a = math.pi / 2 * (quadrant + i / sides)
            pts.append((sx * (hx - corner) + corner * math.cos(a), sz * (half_z - corner) + corner * math.sin(a)))
        if quadrant == 0:
            pts.append((0, half_z))
        if quadrant == 2:
            pts.append((0, -half_z))
        if quadrant == 1:
            # The four points form two lands and the floor of each stamped contact bed.
            side = [(-hx, 0)]
            if flutes is not None:
                for center in PINS:
                    for dz, depth in ((.375, 0), (.302, 1), (-.302, 1), (-.375, 0)):
                        side.append((-hx + flutes * depth, center + dz))
            pts.extend(sorted(side, key=lambda p: -p[1]))
        if quadrant == 3:
            for fraction in (-.54, -.44, -.36, 0, .36, .44, .54):
                right.append(len(pts))
                pts.append((hx - (relief if abs(fraction) <= .44 else 0), fraction * (half_z - corner)))
    result = []
    for x, z in pts:
        length = math.hypot(x / hx, z / half_z)
        factor = 1 + circle * (1 / length - 1)
        result.append((xmid + x * factor, y, z * factor))
    return result, right


# y, x-min, x-max, half-width Z, edge radius, circular blend.
def boot_sections(collider=False):
    def flex(y, depth):
        t = (y + 39.5) / 13
        hx = 2.90 + .50 * t + depth * (.59 + .23 * t)
        hz = 2.90 + 2.14 * t + depth * (.80 + .35 * t)
        return (y, -hx, hx, hz, .70 + 1.30 * (1 - t), max(0, 1 - 1.32 * t))

    rows = [flex(-39.5, 0), flex(-39.22, .03)]
    for start in (-38.7, -35.6, -32.5, -29.4):
        for dy, depth in ((0, 0), (.23, .06), (.42, .76), (.64, .94),
                          (1.91, .94), (2.10, .82), (2.33, .03), (2.57, 0)):
            if collider and dy in (.23, 2.10):
                continue
            rows.append(flex(start + dy, depth))
    rows.extend([(-26.50, -3.87, 3.87, 5.55, .85, 0),
                 (-26.17, -4.07, 4.07, 6.02, .75, 0),
                 (-25.60, -4.10, 4.10, 6.10, .64, 0),
                 (-22.20, -4.10, 4.10, 6.10, .64, 0),
                 (-20.82, -4.10, 4.10, 6.10, .64, 0),
                 (-20.50, -3.92, 3.92, 5.94, .55, 0)])
    return rows


# y, x-min, x-max, half-z, corner, central latch recess, depth of pin grooves.
CRYSTAL = [
    (-21.5, -3.30, 4.00, 5.84, .32, 0, 0),
    (-20.40, -3.30, 4.00, 5.84, .32, 0, 0),
    (-19.65, -3.30, 4.00, 5.84, .32, .70, 0),
    (-15.20, -3.30, 4.00, 5.84, .32, .70, 0),
    (-14.55, -3.30, 3.30, 5.84, .24, 0, 0),
    (-14.00, -3.30, 3.30, 5.84, .24, 0, 0),
    (-7.45, -3.30, 3.30, 5.84, .24, 0, 0),
    (-6.75, -3.30, 3.30, 5.84, .24, 0, .50),
    (-.45, -3.30, 3.30, 5.84, .24, 0, .50),
    (0, -2.85, 2.85, 5.39, .20, 0, .50),
]


def guarded_boot(collider=False):
    boot = boot_sections(collider)
    rows = [section(*row[:5], circle=row[5], sides=3 if collider else 7) for row in boot]
    ys = [r[0] for r in boot]
    if collider:
        for y, lo, hi, z, r, recess, _ in CRYSTAL[1:]:
            rows.append(section(y, lo, hi, z, r, relief=recess, sides=3))
    rings = [row[0] for row in rows]
    verts, faces = ring_mesh(rings)
    # Replace a patch of collar quads by the root of the cantilever. The window
    # below the guard remains open in both the render mesh and the SDF mesh.
    k = ys.index(-25.60)
    n = len(rings[0])
    land = rows[k][1]
    del faces[k*n + land[0]: k*n + land[-1]]
    prev = [k*n+i for i in land] + [(k+1)*n+i for i in reversed(land)]
    # Outer X/Y and underside X/Y of successive sections, then half-width.
    stations = [
        (5.18, -25.35, 4.80, -22.00, 2.53), (6.23, -24.76, 5.75, -21.62, 2.55),
        (7.01, -23.74, 6.66, -20.98, 2.49), (7.42, -22.26, 7.17, -20.17, 2.42),
        (7.55, -20.40, 7.31, -19.76, 2.33), (7.53, -18.65, 7.29, -18.50, 2.22),
        (7.47, -17.70, 7.13, -17.58, 2.11), (7.36, -17.07, 6.99, -16.96, 1.96),
        (7.20, -16.69, 6.98, -16.64, 1.78), (7.10, -16.50, 7.02, -16.50, 1.57),
    ]
    # Two thick edge rails protect the release tab. The thin recessed ceiling
    # between them clears the centre of the tab in its fully relaxed pose.
    depths = [.10, .27, .50, .78, 1.06, 1.04, .86, .61, .28, .045]
    for (top, yt, under, yu, w), depth in zip(stations, depths):
        w = max(2.02, 1.12*w)
        mid = (w+1.86)/2
        zs = [-w, -mid, -1.86, 0, 1.86, mid, w]
        # The top and underside have different y positions as the strap curls.
        crest = [(top-offset, yt, z) for offset, z in zip((.055,.018,0,0,0,.018,.055), zs)]
        base = [(under-depth*f, yu, z) for f, z in zip((.90,1,0,0,0,1,.90), zs)]
        cur = list(range(len(verts), len(verts) + len(prev)))
        verts.extend(crest + base[::-1])
        faces.extend((prev[a], prev[a-1], cur[a-1], cur[a]) for a in range(len(prev)))
        prev = cur
    for j in range(len(land)-1):
        faces.append((prev[j], prev[j+1], prev[-j-2], prev[-j-1]))
    return mesh_object("Plug body SDF" if collider else "Snagless boot and cantilever guard",
                       verts, faces, None if collider else M["pvc"], not collider, collider)


def tube(name, centers, radius, mat, sides=16):
    rings = []
    for i, point in enumerate(centers):
        tangent = (Vector(centers[min(i + 1, len(centers)-1)]) - Vector(centers[max(0, i-1)])).normalized()
        e1 = tangent.cross(Vector((0, 0, 1))).normalized()
        e2 = tangent.cross(e1).normalized()
        rings.append([Vector(point) + radius * (math.cos(math.tau*j/sides)*e1 + math.sin(math.tau*j/sides)*e2)
                      for j in range(sides)])
    return loft(name, rings, mat)


def make_crystal():
    housing = [section(y, lo, hi, z, r, relief=recess, flutes=flutes, sides=5)[0]
               for y, lo, hi, z, r, recess, flutes in reversed(CRYSTAL)]
    # Return along the inside of the moulding. This creates the air cavity
    # around the insulated pairs, the internal crimp land and the solid nose.
    for y, lo, hi, z, r in [
        (-21.50, -2.79, 2.83, 5.06, .62), (-20.92, -2.67, 2.72, 5.00, .56),
        (-17.05, -2.59, 2.66, 4.91, .51), (-16.20, -2.58, 2.02, 4.90, .48),
        (-15.15, -2.56, 2.02, 4.88, .46), (-14.55, -2.55, 2.67, 4.85, .43),
        (-8.75, -2.50, 2.50, 4.79, .40), (-7.05, -2.45, 1.35, 4.64, .38),
        (-5.92, -2.41, -.15, 4.55, .32), (-1.21, -2.40, -.29, 4.52, .28),
        (-.99, -2.27, -.42, 4.45, .24),
    ]:
        housing.append(section(y, lo, hi, z, r, sides=5, flutes=0)[0])
    parts = [loft("Hollow moulded crystal housing and contact channels", housing, M["pc"])]
    parts.append(tube("Captured cable jacket under the crimp",
                      [(0, -21.50, 0), (0, -18.60, 0), (0, -17.24, 0)], 2.35, M["jacket"], sides=40))
    # One clear slotted organiser comb holds the fanned-out conductors at pitch.
    comb = [(-.89, -4.25), (-.46, -4.25), (-.46, 4.25), (-.89, 4.25)]
    for z in reversed([(a+b)/2 for a, b in zip(PINS, PINS[1:])]):
        comb.extend([(-.89, z+.13), (-1.76, z+.08), (-1.76, z-.08), (-.89, z-.13)])
    parts.append(loft("Transparent eight-way wire organiser",
                      [[(x,y,z) for x,z in comb] for y in (-8.90,-5.60)], M["pc"], False))
    # Eight stamped blades. Their contact lands sit 0.105 mm inside the -X datum.
    # The folded nose follows the chamfer and remains visible in an end-on view.
    blade = [(-2.79,-6.76), (-3.07,-6.48), (-3.18,-6.20), (-3.195,-5.89),
             (-3.195,-.61), (-3.16,-.45), (-2.84,-.12), (-2.70,-.032),
             (-2.38,-.032), (-2.44,-.32), (-2.64,-.64), (-2.64,-1.55)]
    for y in (-2.30, -3.63, -4.96):
        blade.extend([(-2.64,y+.36), (-1.61,y+.22), (-1.18,y-.02), (-2.64,y-.18)])
    blade.extend([(-2.64,-6.50), (-2.70,-6.76)])
    colors = ["orange", "orange", "green", "blue", "blue", "green", "brown", "brown"]
    pairs = [(0, 1), (2, 5), (3, 4), (6, 7)]
    for i, z in enumerate(PINS):
        rings = [[(x,y,z+dz) for x,y in blade] for dz in (-.225,.225)]
        parts.append(loft(f"Gold three-tine contact {i+1:02d}", rings, M["gold"], False))
        pair = next(p for p in pairs if i in p)
        phase = math.pi * pair.index(i)
        pair_idx = pairs.index(pair)
        centers = []
        for step in range(65):
            t = step / 64
            y = -21.32 + 18.7 * t
            spread = min(1, max(0, (t - .25) / .58))
            spread = spread**2 * (3 - 2*spread)
            a = phase + pair_idx * .63 + math.tau * 1.28 * t
            x0 = (-.72 if pair_idx in (0, 3) else .72) + .46 * math.cos(a)
            z0 = (-1.05 if pair_idx < 2 else 1.05) + .46 * math.sin(a)
            centers.append(((1-spread)*x0 + spread*(-1.41), y, (1-spread)*z0 + spread*z))
        wire = tube(f"Insulated conductor {i+1:02d}", centers, .386, M[colors[i]], sides=16)
        if i in (0, 2, 4, 6):
            wire.data.materials.append(M["white"])
            for p in wire.data.polygons:
                # Narrow, spiralling colour tracer on the four white conductors.
                if p.index >= 64*16 or (p.index % 16 + p.index // 64) % 16 > 3:
                    p.material_index = 1
        parts.append(wire)
        parts.append(tube(f"Conductor termination {i+1:02d}",
                          [centers[-1], (-1.41, -1.56, z), (-1.59, -.81, z)], .21, M["copper"]))
    return parts


def make_latch(collider=False):
    # Outer reach and width are independent of the bearing face. The vertical
    # trailing step clears the socket ledge at P.y=-8.30 in the seated pose.
    profile = [
        (-2.20, 3.47, 2.25), (-2.52, 3.62, 2.25), (-3.12, 3.90, 2.25),
        (-5.35, 4.94, 2.25), (-6.55, 5.37, 2.25), (-7.70, 5.75, 2.25),
        (-7.80, 6.22, 2.92), (-7.91, 6.25, 2.95), (-8.04, 6.30, 2.95),
        (-8.16, 6.37, 2.95), (-8.24, 6.40, 2.95),
        (-8.277, 6.40, 2.95), (-8.292, 5.13, 2.95), (-8.58, 5.13, 2.95),
        (-8.66, 5.14, 1.94), (-10.60, 5.66, 1.94), (-13.60, 6.30, 1.88),
        (-15.90, 6.71, 1.84), (-17.40, 6.96, 1.80), (-18.34, 7.19, 1.80),
        (-18.50, 7.205, 1.80),
    ]
    rings = []
    for y, outer, z in profile:
        d = HINGE.y - y
        inner = HINGE.x + d * math.tan(math.radians(-ANGLE)) + .025 * min(1, max(d, 0))
        ring, lands = section(y, inner, outer, z, min(.075, (outer-inner)*.27), sides=2)
        if z > 2.25:
            # The ledge corner is at (5.20, -8.30) in P. Keep the broad
            # shoulders inside its swing radius when the spring releases.
            # The narrower centre rib can use the socket's upper slot.
            radius_sq = (6.10-.045)**2 + (5.20-3.30)**2
            wing = min(outer, max(5.13, HINGE.x + math.sqrt(max(0, radius_sq-d*d))))
            for i, fraction in zip(lands, (-.74, -.686, -.36, 0, .36, .686, .74)):
                ring[i] = (outer, y, z*fraction)
            for i, (x, _, pz) in enumerate(ring):
                if abs(pz) >= .739*z:
                    ring[i] = (inner+(x-inner)*(wing-inner)/(outer-inner), y, pz)
        rings.append(ring)
    return loft("Latch SDF" if collider else "Polycarbonate spring and stepped locking shoulders",
                rings, None if collider else M["pc"], not collider, collider)


def tail_part(obj, name, compress_clip=False):
    dup = obj.copy()
    dup.data = obj.data.copy()
    dup.name = name
    bpy.context.collection.objects.link(dup)
    rotation = Matrix.Rotation(math.radians(ANGLE), 3, 'Z')
    for v in dup.data.vertices:
        x, y, z = v.co / MM
        if compress_clip:
            x, y, z = HINGE + rotation @ (Vector((x, y, z)) - HINGE)
        v.co = Vector((-x + .52, -40.40 - y, z)) * MM
    return dup


def tail_shell(collider=False):
    # A rounded-rect cup with a real interior, smooth inside and corrugated
    # outside. The SDF uses the outer dust-cover envelope and a solid boot.
    outer = [(-42.50, 4.74, 6.46, 1.55), (-42.38, 5.01, 6.75, 1.49)]
    for n in range(17):
        base = -42.18 + n*1.33
        for delta, h in ((0, .03), (.19, .09), (.36, .32), (.52, .44),
                         (.71, .42), (.91, .20), (1.12, .045)):
            outer.append((base+delta, 4.81+h, 6.56+h, 1.46))
    outer.extend([(-19.65, 5.06, 6.81, 1.39), (-19.46, 5.22, 6.97, 1.42),
                  (-19.15, 5.24, 6.99, 1.42), (-19.00, 5.10, 6.85, 1.40)])
    if collider:
        outer = [outer[0], outer[1], (-41.80, 5.25, 7, 1.46),
                 (-19.46, 5.25, 7, 1.42), outer[-1]]
    rings = [section(y, -x, x, z, r, sides=4)[0] for y, x, z, r in outer]
    if collider:
        for row in reversed(boot_sections(collider=True)):
            y, lo, hi, z, r, c = row
            # Coincident interface planes would form an internal face. Loft the
            # narrower boot directly from the cap lip through a short shoulder.
            rings.append(section(-39.5-y, lo, hi, z, r, circle=c, sides=4)[0])
    else:
        for y, x, z, r in [(-19.0, 4.61, 6.37, 1.16), (-19.24, 4.51, 6.26, 1.16),
                            (-41.66, 4.51, 6.26, 1.16), (-41.91, 4.37, 6.12, 1.12)]:
            rings.append(section(y, -x, x, z, r, sides=4)[0])
    return loft("Tail SDF" if collider else "Translucent fluted dust cover", rings,
                None if collider else M["cap"], not collider, collider)


def make_segment():
    # The rest mesh fits exactly between two joint planes. The morph gives each
    # ball joint a full hemisphere, covering the outside of a bend at any angle.
    rings, articulated = [], []
    count = 48
    rise = .22
    dome_radius = (RADIUS**2 + rise**2)/(2*rise)
    for sign in (-1, 1):
        angles = [0, 12, 24, 36, 48, 60, 70, 80, 86]
        if sign == -1:
            angles.reverse()
        for a in angles:
            theta = math.radians(a)
            r = RADIUS*math.cos(theta)
            y = sign*(PITCH/2 - dome_radius + math.sqrt(dome_radius**2-r**2))
            y_ball = sign*(PITCH/2 + RADIUS*math.sin(theta))
            ring = [(r*math.cos(math.tau*i/count), y, r*math.sin(math.tau*i/count)) for i in range(count)]
            rings.append(ring)
            articulated.extend((x, y_ball, z) for x, _, z in ring)
    vertices, faces = ring_mesh(rings, closed_ends=False)
    for sign, start in ((-1, 0), (1, (len(rings)-1)*count)):
        pole = len(vertices)
        vertices.append((0, sign*PITCH/2, 0))
        articulated.append((0, sign*(PITCH/2+RADIUS), 0))
        faces.extend((start+i, start+(i+1)%count, pole) for i in range(count))
    obj = mesh_object("Cat6 link", vertices, faces, M["jacket"], smooth=True)
    obj.shape_key_add(name="Rest")
    key = obj.shape_key_add(name="Articulated joint overlap")
    for pt, co in zip(key.data, articulated):
        pt.co = Vector(co)*MM
        joint = Vector((0, math.copysign(PITCH/2, co[1]), 0))
        require(abs((pt.co/MM-joint).length-RADIUS) < 2e-5, "Articulated cap radius changed")
    require(abs(max(v.co.y for v in obj.data.vertices)/MM - PITCH/2) < 2e-5 and
            abs(min(v.co.y for v in obj.data.vertices)/MM + PITCH/2) < 2e-5, "Link length changed")
    obj["joint_spacing_m"] = PITCH*MM
    return obj


def showcase_cable():
    # Unit-speed midpoint integration gives exactly 150 mm of centerline, with
    # horizontal tangents at both boots. The centre sags onto the tabletop.
    path = [Vector((0, -39.5, 0))]
    count = 180
    for i in range(count):
        t = (i + .5)/count
        yaw = math.radians(-16.5)*math.sin(math.tau*t)*math.sin(math.pi*t)
        dz = (-3.24*math.pi*math.sin(math.tau*t) + .90*(1-math.cos(math.tau*t))) / 150
        h = math.sqrt(1-dz*dz)
        path.append(path[-1]+Vector((h*math.sin(yaw), -h*math.cos(yaw), dz))*(150/count))
    return tube("Continuous 150 mm Cat6 jacket", path, RADIUS, M["jacket"], sides=48), path


def export_glb(stem, objects, collider=False):
    path = ASSETS / (stem + ".glb")
    bpy.ops.object.select_all(action='DESELECT')
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    result = bpy.ops.export_scene.gltf(
        filepath=str(path), export_format='GLB', use_selection=True, export_yup=True,
        export_normals=not collider, export_texcoords=False, export_animations=False,
        export_extras=True, export_morph_normal=False, export_materials='NONE' if collider else 'EXPORT',
    )
    require(result == {'FINISHED'} and path.stat().st_size > 100, f"Export failed: {path}")
    return path


def geometry_mm(obj):
    obj.data.calc_loop_triangles()
    return ([v.co/MM for v in obj.data.vertices],
            [tuple(t.vertices) for t in obj.data.loop_triangles])


def tree(verts, faces):
    return BVHTree.FromPolygons(verts, faces, all_triangles=True)


def self_intersections(verts, faces):
    surface = tree(verts, faces)
    direct = {(a, b) for a, b in surface.overlap(surface) if a < b and set(faces[a]).isdisjoint(faces[b])}
    # Also catch adjacent triangles folding through each other away from their
    # common vertex. Shrink their boundaries by a few floating point ULPs.
    inset = []
    for face in faces:
        points = [verts[i] for i in face]
        center = sum(points, Vector())/3
        inset.extend(p.lerp(center, .000025) for p in points)
    isolated = tree(inset, [tuple(range(i, i+3)) for i in range(0, len(inset), 3)])
    return len(direct | {(a, b) for a, b in isolated.overlap(isolated) if a < b})


def audit(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    seen = {bm.faces[0]}
    stack = list(seen)
    while stack:
        for edge in stack.pop().edges:
            for face in edge.link_faces:
                if face not in seen:
                    seen.add(face)
                    stack.append(face)
    areas = [f.calc_area() for f in bm.faces]
    verts, tris = geometry_mm(obj)
    stats = {
        "vertices": len(bm.verts), "triangles": len(tris),
        "boundary_edges": sum(e.is_boundary for e in bm.edges),
        "non_manifold_edges": sum(not e.is_manifold for e in bm.edges),
        "wire_edges": sum(e.is_wire for e in bm.edges),
        "inconsistent_winding_edges": sum(not e.is_contiguous for e in bm.edges),
        "non_manifold_vertices": sum(not v.is_manifold for v in bm.verts),
        "degenerate_triangles": sum(a <= 1e-12 for a in areas),
        "min_triangle_area_m2": min(areas), "signed_volume_m3": bm.calc_volume(signed=True),
        "finite_coordinates": all(math.isfinite(a) for v in verts for a in v),
        "one_connected_shell": len(seen) == len(bm.faces),
        "self_intersections": self_intersections(verts, tris),
    }
    bm.free()
    require(all(stats[k] == 0 for k in ("boundary_edges", "non_manifold_edges", "wire_edges",
                "inconsistent_winding_edges", "non_manifold_vertices", "degenerate_triangles", "self_intersections"))
            and stats["one_connected_shell"] and stats["finite_coordinates"] and stats["signed_volume_m3"] > 0,
            f"{obj.name}: {stats}")
    stats["passed"] = True
    return stats


def import_collider(path, source):
    # A collision GLB has no normals, UV seams, skin or object transforms. Read
    # its actual indexed payload, preserving topology and the common origin.
    data = path.read_bytes()
    magic, version, size, size_json, tag = struct.unpack_from("<4sIII4s", data)
    require((magic, version, size, tag) == (b"glTF", 2, len(data), b"JSON"), path.name)
    doc = json.loads(data[20:20+size_json])
    start = 20 + size_json + 8
    require(len(doc["meshes"]) == len(doc["nodes"]) == 1, "Expected one collider mesh in GLB")
    require(not {"matrix", "translation", "rotation", "scale"}.intersection(doc["nodes"][0]), "Collider frame changed")
    prim, = doc["meshes"][0]["primitives"]

    def unpack(index, fmt):
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        offset = start + view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = view.get("byteStride", struct.calcsize(fmt))
        return [struct.unpack_from(fmt, data, offset+i*stride) for i in range(acc["count"])]

    xyz = unpack(prim["attributes"]["POSITION"], "<3f")
    acc = doc["accessors"][prim["indices"]]
    indices = [x[0] for x in unpack(prim["indices"], {5121:"<B", 5123:"<H", 5125:"<I"}[acc["componentType"]])]
    verts = [(x, -z, y) for x, y, z in xyz]
    require(set(verts) == {tuple(v.co) for v in source.data.vertices}, "glTF Y-up frame/units changed")
    # Do not recalculate normals, weld vertices or otherwise repair this audit copy.
    mesh = bpy.data.meshes.new("GLB audit")
    mesh.from_pydata(verts, [], [indices[i:i+3] for i in range(0, len(indices), 3)])
    mesh.update()
    obj = bpy.data.objects.new("Decoded " + path.stem, mesh)
    stats = audit(obj)
    bpy.data.objects.remove(obj)
    bpy.data.meshes.remove(mesh)
    return stats


def usd_roundtrip(paths):
    """Import each deliverable, write a metric Z-up USD, and compare its points."""
    import tempfile
    from pxr import Usd, UsdGeom

    with tempfile.TemporaryDirectory() as tmp:
        for source, path in paths:
            before = set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=str(path))
            imported, = set(bpy.data.objects) - before
            bpy.ops.object.select_all(action='DESELECT')
            imported.select_set(True)
            usd_path = str(Path(tmp) / (path.stem + ".usdc"))
            bpy.ops.wm.usd_export(filepath=usd_path, selected_objects_only=True)
            stage = Usd.Stage.Open(usd_path)
            require(UsdGeom.GetStageUpAxis(stage) == 'Z' and abs(UsdGeom.GetStageMetersPerUnit(stage)-1) < 1e-7,
                    "USD import frame or scale changed")
            prim, = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
            xf = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
            pts = [xf.Transform(p) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()]
            require({tuple(round(a, 8) for a in p) for p in pts}
                    == {tuple(round(a, 8) for a in v.co) for v in source.data.vertices}, "USD point mismatch")
            del stage
            bpy.data.objects.remove(imported, do_unlink=True)


def in_socket(vertices, triangles):
    # Test triangles against solid socket walls, including the discontinuities
    # at the retaining ledge. Ignoring the outward lead-in is conservative.
    tol = 2e-5  # mm
    transformed = [v + Vector((0, 14.5, 0)) for v in vertices]
    solid = tree(transformed, triangles)
    walls = [((-30, 0, -30), (-3.5, 30, 30)), ((-30, 15.5, -30), (30, 30, 30))]
    for sign in (-1, 1):
        for x, y0, y1, z in ((-30, 0, 30, 6.05), (3.5, 0, 30, 3.25), (5.2, 0, 6.2, 2.2)):
            z0, z1 = (z, 30) if sign > 0 else (-30, -z)
            walls.append(((x, y0, z0), (30, y1, z1)))
    for y0, y1, x in ((0, 6.2, 6.8), (6.2, 11.5, 7.6), (11.5, 30, 5.2)):
        walls.append(((x, y0, -30), (30, y1, 30)))
    for lower, upper in walls:
        lo, hi = Vector(lower) + Vector((tol,)*3), Vector(upper) - Vector((tol,)*3)
        corners = [Vector((x, y, z)) for z in (lo.z, hi.z) for y in (lo.y, hi.y) for x in (lo.x, hi.x)]
        quads = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
        wall = BVHTree.FromPolygons(corners, quads)
        require(not solid.overlap(wall) and not any(all(lo[j] < p[j] < hi[j] for j in range(3))
                                                    for p in transformed), f"Socket collision at {lower} to {upper}")


def check_mating(body, latch):
    bv, bf = geometry_mm(body)
    lv, lf = geometry_mm(latch)
    in_socket(bv, bf)
    fixed = tree(bv, bf)
    for angle in np.linspace(0, ANGLE, 130):
        rot = Matrix.Rotation(math.radians(angle), 3, 'Z')
        pose = [HINGE + rot @ (v-HINGE) for v in lv]
        # The root is designed to touch. Separate that single contact by 20 nm.
        moved = [p + Vector((.00002, 0, 0)) for p in pose]
        require(not fixed.overlap(tree(moved, lf)), f"Latch hits the body or guard at {angle:.3f} degrees")
        in_socket(pose, lf)
    lo, hi = min(v.x for v in pose), max(v.x for v in pose)
    require(lo >= 3.30-1e-5 and hi <= 5.00 and max(abs(v.z) for v in pose) <= 3.25, "Deflected envelope")
    for y, xspan, zspan in [(0, 5.7, 10.78), (-.45, 6.6, 11.68), (-14, 6.6, 11.68)]:
        section_pts = [p for p in bv if abs(p.y-y) < .00002]
        require(all(abs(max(p[k] for p in section_pts)-min(p[k] for p in section_pts)-span) < .00002
                    for k, span in ((0, xspan), (2, zspan))), "Tongue section changed")
    return {"pivot_m": [.0033, -.0022, 0], "axis": [0, 0, 1], "inward_angle_deg": ANGLE,
            "shoulder_relaxed_outer_x_mm": 6.40, "free_tip_relaxed_outer_x_mm": 7.205,
            "deflected_min_x_mm": round(lo, 6), "deflected_max_x_mm": round(hi, 6),
            "lower_throat_clearance_x_mm": round(5.20-hi, 6), "hood_and_body_sweep_samples": 130,
            "hinge_contact_tolerance_mm": .00002, "body_and_hood_sweep_passed": True,
            "seated_socket_release_sweep_passed": True, "seated_socket_release_samples": 130,
            "relaxed_and_deflected_seated_fit_passed": True, "backstop_clearance_mm": 1.0}


def mass_properties(obj, mass):
    # Integrate the signed tetrahedra (0,a,b,c) of the closed oriented mesh.
    # Inertia is about the centre of mass, expressed in the authored frame.
    verts, tris = geometry_mm(obj)
    points = np.array(verts, dtype=float)[tris] * MM
    volumes = np.linalg.det(points)/6
    sums = points.sum(axis=1)
    volume = volumes.sum()
    center = volumes @ sums / (4*volume)
    second = np.einsum("f,fi,fj->ij", volumes, sums, sums)
    second += np.einsum("f,fki,fkj->ij", volumes, points, points)
    covariance = second/(20*volume) - np.outer(center, center)
    inertia = mass*(np.eye(3)*np.trace(covariance)-covariance)
    return {"mass_kg": mass, "center_of_mass_m": center.tolist(), "inertia_at_com_kg_m2": inertia.tolist()}


def metadata(colliders, audits, latch_fit, path):
    m, r, length = .00061, RADIUS*MM, PITCH*MM
    axial = m*r*r/2
    cross = m*(3*r*r+length*length)/12
    return {
        "units": "meters, kilograms, seconds, radians unless qualified",
        "frames": {"P": "Nose centre; +Y insertion, +X latch, +Z contact-array width",
                   "T": "Tail cable attachment; tail extends along -Y",
                   "seated_P_in_S_m": [0, .0145, 0], "seated_rotation_xyzw": [0, 0, 0, 1],
                   "glb": "Right-handed Y-up meters. (x,y,z) Blender -> (x,z,-y) glTF. Inverse: (x,-z,y).",
                   "validation": "Collider GLB indices audited directly; all collider vertices verified after GLB import and metric Z-up USD export."},
        "plug_tongue": {"width_z_mm": 11.68, "thickness_x_mm": 6.60, "tongue_length_y_mm": 14.0,
                        "nose_chamfer_mm": .45, "contact_pitch_mm": 1.02, "num_contacts": 8},
        "latch": latch_fit,
        "cable": {"num_segments": 8, "segment_length_m": length, "radius_m": r, "free_length_m": .15,
                  "cable_start_y_m": -.0395, "tail_attach_y_m": -.1895,
                  "segment_centers_y_m": [-.0395-(i+.5)*length for i in range(8)],
                  "joint_anchors_y_m": [-.0395-i*length for i in range(9)],
                  "mesh_rest_span_m": length, "articulated_morph": "Articulated joint overlap",
                  "articulated_morph_weight": 1, "articulation": "Enable the link morph for spherical ends centred on the joint planes. For collision use native Y capsules of total length 18.75 mm; hemisphere centres at +/-6.625 mm. Disable adjacent-link collisions.",
                  "showcase_arc_length_m": sum((b-a).length for a, b in zip(path, path[1:]))*MM,
                  "showcase_tail_frame_translation_m": [p*MM for p in path[-1]]},
        "tail": {"tail_attach_y_m": -.1895, "boot_length_mm": 19, "sleeve_length_mm": 23.5,
                 "sleeve_outer_xz_mm": [10.5, 14.0], "straight_assembly_end_y_m": -.232},
        "scheme_a_recommendations": {
            "basis": "Starting estimates. Rigid parts use uniform density over each collider. The link uses a solid cylinder. Joint gains are per rotational axis.",
            "body": mass_properties(colliders[0], .0042), "latch": mass_properties(colliders[1], .000082),
            "tail": mass_properties(colliders[2], .0054),
            "segment": {"mass_kg": m, "center_of_mass_m": [0,0,0], "inertia_diagonal_xyz_kg_m2": [cross, axial, cross]},
            "cable_joint": {"type": "ball or translation-locked D6", "rest_angle_rad": 0,
                            "bend_stiffness_Nm_per_rad": .004, "bend_damping_Nms_per_rad": .000055,
                            "twist_stiffness_Nm_per_rad": .002, "twist_damping_Nms_per_rad": .000035},
            "latch_joint": {"type": "revolute", "limits_deg": [ANGLE, 0], "rest_angle_rad": 0,
                            "stiffness_Nm_per_rad": .018, "damping_Nms_per_rad": .000035}},
        "collider_glb_audits": audits,
    }


def setup_studio(visible, floor_z):
    scene = bpy.context.scene
    for o in scene.objects:
        o.hide_render = o not in visible
    bpy.ops.mesh.primitive_plane_add(size=4, location=(0, 0, floor_z*MM))
    table = bpy.context.object
    table.name = "Studio | neutral warm-grey tabletop"
    table.data.materials.append(material("Matte warm grey laminate", (.735,.718,.687), .60))
    camera = bpy.data.cameras.new("Product photography")
    cam = bpy.data.objects.new("Studio camera", camera)
    scene.collection.objects.link(cam)
    camera.type = 'ORTHO'
    camera.clip_start, camera.clip_end = .001, 5.0
    scene.camera = cam
    scene.world = bpy.data.worlds.new("Diffuse studio fill")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (.82, .87, .96, 1)
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = .13
    lamps = []
    for name, offset, width, height, power, color in [
        ("Broad window", (-110, 75, 185), 140, 90, 1.08, (1,.961,.898)),
        ("Overhead strip", (48, -75, 148), 48, 220, .49, (.88,.94,1)),
        ("Rear rim", (48, 160, 98), 80, 125, .40, (1,.965,.91)),
    ]:
        light = bpy.data.lights.new(name, 'AREA')
        light.shape, light.size, light.size_y = 'RECTANGLE', width*MM, height*MM
        light.energy, light.color = power, color
        ob = bpy.data.objects.new(name, light)
        scene.collection.objects.link(ob)
        lamps.append((ob, Vector(offset)*MM))
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 40
    scene.cycles.adaptive_threshold = .045
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 18
    scene.cycles.transmission_bounces = 14
    scene.cycles.glossy_bounces = 6
    scene.render.resolution_x, scene.render.resolution_y = 1280, 800
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.film_transparent = False
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.exposure = -.85
    return cam, lamps


def render_views(visible, path):
    floor_z = min((obj.matrix_world @ v.co).z / MM for obj in visible for v in obj.data.vertices)
    cam, lamps = setup_studio(visible, floor_z)
    tail = path[-1]
    views = [
        ("01_cable_full_reference_angle", Vector((0, -116, -1)), (.94, -.49, .98), 244, None),
        ("02_plug_macro_iso", Vector((0, -17.8, 0)), (-.58, .61, 1.04), 53, (-.33, -1, 0)),
        ("03_plug_macro_side_latch", Vector((1.1, -19.2, 0)), (.045, .025, 1), 51, (0, -1, 0)),
        ("04_plug_macro_front_pins", Vector((.9, -3.6, 0)), (-.17, 1, .16), 30, None),
        ("05_tail_cap_macro", tail + Vector((0,-22,0)), (.74, -.66, .98), 55, None),
    ]
    for name, center, direction, span, preferred_right in views:
        target = center*MM
        back = Vector(direction).normalized()
        cam.location = target + back*.36
        if preferred_right:
            right = Vector(preferred_right)
            right = (right-back*right.dot(back)).normalized()
            cam.rotation_euler = Matrix((right, back.cross(right), back)).transposed().to_euler()
        else:
            cam.rotation_euler = (-back).to_track_quat('-Z', 'Y').to_euler()
        cam.data.ortho_scale = span*MM
        for lamp, offset in lamps:
            lamp.location = target + offset
            lamp.rotation_euler = (-offset).to_track_quat('-Z', 'Y').to_euler()
        dest = RENDERS/(name + ".png")
        bpy.context.scene.render.filepath = str(dest)
        require(bpy.ops.render.render(write_still=True) == {'FINISHED'}, str(dest))
        with dest.open('rb') as stream:
            header = stream.read(24)
        require(header[:8] == b'\x89PNG\r\n\x1a\n' and struct.unpack(">II", header[16:24]) == (1280,800), name)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = 'METRIC'
    ASSETS.mkdir(parents=True, exist_ok=True)
    RENDERS.mkdir(parents=True, exist_ok=True)
    make_materials()
    colliders = [guarded_boot(True), make_latch(True), tail_shell(True)]
    stems = ["rj45_plug_body", "rj45_plug_latch", "rj45_tail_plug"]
    audits, roundtrips = {}, []
    for stem, obj in zip(stems, colliders):
        path = export_glb(stem + "_collider", [obj], collider=True)
        audits[path.name] = import_collider(path, obj)
        print("PASS", path.name, audits[path.name], flush=True)
        roundtrips.append((obj, path))
    usd_roundtrip(roundtrips)
    fit = check_mating(*colliders[:2])
    print("PASS seated fit and latch travel", fit, flush=True)
    crystal = make_crystal()
    body = [guarded_boot(), *crystal]
    latch = make_latch()
    latch["pivot_m"] = [.0033,-.0022,0]
    latch["axis"] = [0,0,1]
    tail_boot = loft("Tail blue flex boot", [section(-39.5-row[0], *row[1:5], circle=row[5], sides=7)[0]
                                             for row in boot_sections()], M["pvc"])
    tail = [tail_boot, tail_shell(), *[tail_part(obj, "Tail " + obj.name) for obj in crystal],
            tail_part(latch, "Tail spring under cover", compress_clip=True)]
    seg = make_segment()
    for stem, parts in zip(stems, [body, [latch], tail]):
        export_glb(stem + "_visual", parts)
    export_glb("rj45_cable_segment_visual", [seg])
    jacket, path = showcase_cable()
    for obj in tail:
        obj.location = path[-1]*MM
    bpy.context.view_layer.update()
    visible = [*body, latch, jacket, *tail]
    export_glb("rj45_short_cable_full_visual", visible)
    report = metadata(colliders, audits, fit, path)
    require(abs(report["cable"]["showcase_arc_length_m"]-.15) < 1e-6, "Showcase cable length changed")
    META_DIR.mkdir(parents=True, exist_ok=True)
    (META_DIR/"rj45_cable_metadata.json").write_text(json.dumps(report, indent=2) + "\n")
    render_views(visible, path)
    print("PASS 8 GLBs, metadata and 5 audit renders", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Blender otherwise reports exit 0 for exceptions in --python scripts.
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
