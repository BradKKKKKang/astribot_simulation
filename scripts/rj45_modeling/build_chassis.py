"""Build the metric ATX chassis, collision assets and five audit views in Blender 4.2."""
import json
import math
import os
import random
import struct
import sys
import traceback
from itertools import product
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector, noise as surface_noise
from mathutils.bvhtree import BVHTree


ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(os.environ.get('ASTRIBOT_ASSETS_ROOT', '/home/zihengkang/assets')).expanduser() / 'rj45_insertion'
META_DIR = ROOT / 'config/assets/metadata/rj45_insertion'
AUDIT = ROOT / 'outputs/rj45_modeling_audit/chassis'
MM = 0.001
BODY_SOCKET_GAP = .60 * MM
# Reference envelope includes the thin wear patches, trim and projecting screw.
SX = 0.190 / 0.5624
SY = 0.440 / (0.5882 + 0.6237)
SZ = 0.380 / 1.00053
Y_MID = (0.5882 - 0.6237) / 2
GROUND = -0.513
BODY_BASE = (-0.500 - GROUND) * SZ
MOUTH = Vector(((405 - 627) * 0.56 / 604 * SX,
                (-1.17 / 2 - 0.014 - Y_MID) * SY,
                (0.5 - (841.5 - 111) / 1069 - GROUND) * SZ))


def build_reference_panels():
    rng = random.Random(28114)
    # Natural upright tower. The connector face is -Y; +Z is up.
    W, D = 0.56, 1.17
    Y = -D / 2

    def material(name, color, metallic=0.0, roughness=0.5, grain=False, coat=0.0, coat_roughness=0.22):
        mat = bpy.data.materials.new(name)
        mat.diffuse_color = (*color, 1.0)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get('Principled BSDF')
        bsdf.inputs['Base Color'].default_value = (*color, 1.0)
        bsdf.inputs['Metallic'].default_value = metallic
        bsdf.inputs['Roughness'].default_value = roughness
        if coat > 0.0:
            bsdf.inputs['Coat Weight'].default_value = coat
            bsdf.inputs['Coat Roughness'].default_value = coat_roughness
        if grain:
            noise = mat.node_tree.nodes.new('ShaderNodeTexNoise')
            noise.inputs['Scale'].default_value = 370.0
            noise.inputs['Detail'].default_value = 2.0
            bump = mat.node_tree.nodes.new('ShaderNodeBump')
            bump.inputs['Strength'].default_value = 0.16
            bump.inputs['Distance'].default_value = 0.00032 * SZ
            mat.node_tree.links.new(noise.outputs['Fac'], bump.inputs['Height'])
            mat.node_tree.links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
        return mat

    paint = material('charcoal textured powder coat', (0.071, 0.077, 0.080), 0.52, 0.64, True)
    rim_paint = material('dark charcoal folded edges', (0.045, 0.050, 0.052), 0.55, 0.56, True)
    black = material('black recessed cavities', (0.0045, 0.0055, 0.0060), 0.05, 0.83)
    plastic = material('aged black connector plastic', (0.014, 0.016, 0.016), 0.08, 0.61, True)
    # Bare/perforated rear metal finishes are calibrated for Isaac Sim's no-IBL overhead
    # evaluation lighting so vertical steel panels match real-camera luminance without
    # modifying shared scene lights or other assets.
    grille = material('black power supply perforated steel', (0.16, 0.18, 0.185), 0.16, 0.44, True, 0.15, 0.30)
    steel = material('aged galvanized chassis steel', (0.76, 0.80, 0.78), 0.12, 0.38, True, 0.30, 0.24)
    bright = material('worn bright rolled steel edges', (0.90, 0.92, 0.89), 0.12, 0.28, False, 0.40, 0.18)
    socket_metal = material('dull connector plated metal', (0.66, 0.65, 0.56), 0.14, 0.38, False, 0.25, 0.25)
    shield = material('motherboard IO shield silver', (0.91, 0.92, 0.89), 0.06, 0.30, True, 0.45, 0.18)
    rubber = material('black rubber case feet', (0.009, 0.011, 0.012), 0.0, 0.8)
    chip_mat = material('exposed beige grey undercoat', (0.48, 0.435, 0.35), 0.34, 0.78)
    yellow = material('faded yellow triangular warning', (0.78, 0.54, 0.035), 0.0, 0.72)
    purple = material('violet PS2 socket', (0.14, 0.12, 0.245), 0.05, 0.55)
    green = material('teal PS2 socket', (0.018, 0.18, 0.13), 0.05, 0.53)
    blue = material('VGA blue plastic', (0.025, 0.19, 0.32), 0.08, 0.52)
    pink = material('pink audio jack', (0.58, 0.22, 0.27), 0.05, 0.54)
    lime = material('green audio jack', (0.35, 0.47, 0.21), 0.05, 0.54)
    sky = material('blue audio jack', (0.19, 0.40, 0.53), 0.05, 0.54)
    stains = [material('steel patina %02d' % i, c, 0.10, 0.58) for i, c in enumerate([
        (0.48, 0.50, 0.46), (0.58, 0.58, 0.50), (0.69, 0.71, 0.64),
        (0.53, 0.46, 0.36), (0.82, 0.84, 0.78)])]
    scratches = [material('paint scuff %02d' % i, c, 0.45, 0.70) for i, c in enumerate([
        (0.11, 0.116, 0.113), (0.17, 0.17, 0.15), (0.26, 0.25, 0.21)])]

    def mesh(name, verts, faces, mat, mids=None):
        me = bpy.data.meshes.new(name + ' Mesh')
        me.from_pydata(verts, [], faces)
        me.update()
        ob = bpy.data.objects.new(name, me)
        bpy.context.collection.objects.link(ob)
        mats = mat if isinstance(mat, list) else [mat]
        for m in mats:
            me.materials.append(m)
        if mids:
            for p, i in zip(me.polygons, mids):
                p.material_index = i
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(me)
        bm.free()
        return ob

    def bevel(ob, width, segments=2):
        if width <= 0:
            return ob
        # Preserve a positive band between opposite edge bevels on thin sheets.
        # Widths at half the thickness collapse that band even when Blender's
        # overlap clamp is enabled, leaving zero-area triangles after evaluation.
        spans = [max(v.co[axis] for v in ob.data.vertices) -
                 min(v.co[axis] for v in ob.data.vertices) for axis in range(3)]
        width = min(width, 0.35 * min(spans))
        mod = ob.modifiers.new('small manufactured edge radii', 'BEVEL')
        mod.width = width
        mod.segments = segments
        mod.affect = 'EDGES'
        mod.use_clamp_overlap = True
        return ob

    def box(name, loc, size, mat, rounding=0):
        x, y, z = loc
        a, b, c = [v / 2 for v in size]
        vs = [(x+sx*a, y+sy*b, z+sz*c) for sx, sy, sz in [
            (-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),
            (-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
        ob = mesh(name, vs, [(0,3,2,1),(4,5,6,7),(0,1,5,4),
                             (1,2,6,5),(2,3,7,6),(3,0,4,7)], mat)
        return bevel(ob, rounding, 3)

    def X(px):
        return (px - 627.0) * W / 604.0

    def Z(py):
        return 0.5 - (py - 111.0) / 1069.0

    def rect(name, x0, x1, p0, p1, front, depth, mat, rounding=0):
        return box(name, ((X(x0)+X(x1))/2, front+depth/2, (Z(p0)+Z(p1))/2),
                   (X(x1)-X(x0), depth, Z(p0)-Z(p1)), mat, rounding)

    def prism(name, points, front, depth, mat, rounding=0):
        # A closed extruded polygon, facing the connector side.
        from mathutils.geometry import tessellate_polygon
        pts = [Vector((X(x), Z(z), 0)) for x, z in points]
        n = len(pts)
        verts = [(p.x, front, p.y) for p in pts] + [(p.x, front+depth, p.y) for p in pts]
        tris = tessellate_polygon([pts])
        faces = []
        for tri in tris:
            # Tessellation indices refer to the original polygon.
            ids = tuple(tri)
            faces.extend([ids, tuple(i+n for i in reversed(ids))])
        faces.extend((i, (i+1)%n, (i+1)%n+n, i+n) for i in range(n))
        return bevel(mesh(name, verts, faces, mat), rounding, 2)

    def ring(name, outer, inner, front, depth, mat):
        n = len(outer)
        assert len(inner) == n
        vs = [(X(x), y, Z(z)) for y in (front, front+depth) for loop in (outer,inner) for x,z in loop]
        fs = []
        for i in range(n):
            j = (i+1)%n
            fs.extend([(i,j,n+j,n+i),(2*n+i,3*n+i,3*n+j,2*n+j),
                       (i,2*n+i,2*n+j,j),(n+i,n+j,3*n+j,3*n+i)])
        return mesh(name, vs, fs, mat)

    def rounded(x0, x1, z0, z1, r, n=4):
        pts = []
        for cx, cz, start in [(x1-r,z1-r,0),(x0+r,z1-r,90),
                              (x0+r,z0+r,180),(x1-r,z0+r,270)]:
            for i in range(n):
                a = math.radians(start + i*90/n)
                pts.append((cx+r*math.cos(a), cz+r*math.sin(a)))
        return pts

    def cylinder(name, px, py, r, front, depth, mat, sides=32):
        points = [(px + r*math.cos(i*2*math.pi/sides),
                   py + r*math.sin(i*2*math.pi/sides)) for i in range(sides)]
        return prism(name, points, front, depth, mat)

    def annulus(name, px, py, ro, ri, front, depth, mat, n=32):
        out = [(px+ro*math.cos(2*math.pi*i/n),py+ro*math.sin(2*math.pi*i/n)) for i in range(n)]
        inn = [(px+ri*math.cos(2*math.pi*i/n),py+ri*math.sin(2*math.pi*i/n)) for i in range(n)]
        return ring(name, out, inn, front, depth, mat)

    def screw(name, px, pz, front, radius=10, dark=False):
        smat = grille if dark else bright
        cylinder(name+' washer', px,pz,radius+2,front+0.0006,0.001,grille if dark else socket_metal)
        bevel(cylinder(name+' head', px,pz,radius,front-0.0015,0.003,smat,24),0.0008,2)
        # Recessed cross-shaped driver marks, visibly dark within the head.
        rect(name+' cross A',px-radius*.57,px+radius*.57,pz-1.3,pz+1.3,front-0.0016,0.00015,black)
        rect(name+' cross B',px-1.3,px+1.3,pz-radius*.57,pz+radius*.57,front-0.0017,0.00015,black)

    def tube(name, coords, radius, mat, closed=False):
        # Mesh tubing used for rolled sheet-metal beads, never a render curve.
        vs, fs = [], []
        n = len(coords)
        sides = 8
        for i, p in enumerate(coords):
            q = Vector(coords[(i+1)%n]) - Vector(coords[(i-1)%n]) if closed else (
                Vector(coords[min(i+1,n-1)])-Vector(coords[max(i-1,0)]))
            q.normalize()
            ref = Vector((0,1,0))
            if abs(q.dot(ref)) > .95:
                ref = Vector((1,0,0))
            u = q.cross(ref).normalized()
            v = q.cross(u).normalized()
            for j in range(sides):
                pt = Vector(p)+radius*(u*math.cos(j*2*math.pi/sides)+v*math.sin(j*2*math.pi/sides))
                vs.append(tuple(pt))
        for i in range(n if closed else n-1):
            for j in range(sides):
                fs.append((i*sides+j,i*sides+(j+1)%sides,((i+1)%n)*sides+(j+1)%sides,((i+1)%n)*sides+j))
        if not closed:
            fs += [tuple(reversed(range(sides))), tuple((n-1)*sides+j for j in range(sides))]
        ob = mesh(name,vs,fs,mat)
        for p in ob.data.polygons:
            p.use_smooth = True
        return ob

    def bead(name, points, front, radius=0.0016, mat=steel, closed=False):
        return tube(name,[(X(x),front,Z(z)) for x,z in points],radius,mat,closed)

    # Outer shell is built from actual thin closed panels around a hollow interior.
    box('top steel cover', (0,0,.495), (W,D,.010), paint,.005)
    box('bottom chassis pan', (0,0,-.493), (W-.004,D-.006,.014), rim_paint,.003)
    for sign, label in [(-1,'left'),(1,'right')]:
        box(label+' side panel underlying folded rim',(sign*.275,0,0),(.010,D-.006,.984),rim_paint,.003)
        box(label+' broad removable side cover',(sign*.279,0,-.001),(.004,D-.024,.971),paint,.002)
    box('plain opposite end border',(0,D/2-.005,0),(W-.004,.010,.994),rim_paint,.004)
    box('plain opposite end inset panel',(0,D/2+.001,-.001),(W-.018,.004,.976),paint,.003)
    # Four low circular rubber feet, in the natural standing posture.
    for i,x in enumerate((-.225,.225)):
        for j,y in enumerate((-.48,.48)):
            bpy.ops.mesh.primitive_cylinder_add(vertices=32,radius=.027,depth=.014,location=(x,y,-.506))
            ob=bpy.context.object
            ob.name='rubber foot %d %d'%(i,j)
            ob.data.materials.append(rubber)
            bevel(ob,.003,3)

    F = Y - .004
    rect('rear left charcoal border',325,356,112,1178,F,.013,rim_paint,.003)
    rect('rear right charcoal border',882,929,112,1178,F,.013,rim_paint,.003)
    rect('rear top charcoal fold',338,915,111,141,F-.001,.013,rim_paint,.003)
    rect('rear bottom charcoal fold',341,915,1146,1178,F,.013,rim_paint,.002)

    # Perforation builder: tiled surfaces share vertices; perimeter and bore walls
    # close the sheet. No boolean cuts or degenerate ngon triangulation is used.
    def perforated(name, x0,x1,p0,p1,front,depth,pitchx,pitchz,hole_pred,radius,mat):
        verts,faces,cache = [],[],{}
        def vi(x,z,y):
            key=(round(x,8),round(y,8),round(z,8))
            if key not in cache:
                cache[key]=len(verts)
                verts.append((X(x),y,Z(z)))
            return cache[key]
        rows=max(1,round((p1-p0)/pitchz))
        dz=(p1-p0)/rows
        cols=max(1,round((x1-x0)/pitchx))
        dx=(x1-x0)/cols
        # Horizontal edge vertices on a common quarter-pitch lattice also
        # match between staggered rows and the clipped half-width edge cells.
        for row in range(rows):
            a=p0+row*dz
            b=a+dz
            cuts=[x0]
            k=0
            while True:
                x=x0+(k+(0.5 if row%2 else 1.0))*dx
                if x >= x1-1.e-7:
                    break
                if x>x0+1.e-7:
                    cuts.append(x)
                k+=1
            cuts.append(x1)
            for l,r in zip(cuts[:-1],cuts[1:]):
                nh=max(1,round((r-l)/(dx/4)))
                out=[]
                out.extend((l+(r-l)*i/nh,a) for i in range(nh))
                out.extend((r,a+dz*i/4) for i in range(4))
                out.extend((r-(r-l)*i/nh,b) for i in range(nh))
                out.extend((l,b-dz*i/4) for i in range(4))
                cx,cz=(l+r)/2,(a+b)/2
                use_hole=(r-l)>2.15*radius and hole_pred(cx,cz)
                n=len(out)
                if use_hole:
                    inn=[]
                    for x,z in out:
                        d=math.hypot(x-cx,z-cz)
                        inn.append((cx+radius*(x-cx)/d,cz+radius*(z-cz)/d))
                    for i in range(n):
                        j=(i+1)%n
                        for yy in (front,front+depth):
                            faces.append((vi(*out[i],yy),vi(*out[j],yy),vi(*inn[j],yy),vi(*inn[i],yy)))
                        faces.append((vi(*inn[i],front),vi(*inn[j],front),vi(*inn[j],front+depth),vi(*inn[i],front+depth)))
                else:
                    for i in range(n):
                        j=(i+1)%n
                        for yy in (front,front+depth):
                            faces.append((vi(cx,cz,yy),vi(*out[i],yy),vi(*out[j],yy)))
                for i in range(n):
                    j=(i+1)%n
                    a1,b1=out[i],out[j]
                    boundary=(abs(a1[0]-x0)<1e-6 and abs(b1[0]-x0)<1e-6 or
                              abs(a1[0]-x1)<1e-6 and abs(b1[0]-x1)<1e-6 or
                              abs(a1[1]-p0)<1e-6 and abs(b1[1]-p0)<1e-6 or
                              abs(a1[1]-p1)<1e-6 and abs(b1[1]-p1)<1e-6)
                    if boundary:
                        faces.append((vi(*a1,front),vi(*b1,front),vi(*b1,front+depth),vi(*a1,front+depth)))
        return mesh(name,verts,faces,mat)

    def honeycomb(name,x0,x1,p0,p1,front,depth):
        verts,faces,cache=[],[],{}
        edgecount={}
        def vi(x,z,y):
            key=(round(x,6),round(z,6),round(y,7))
            if key not in cache:
                cache[key]=len(verts)
                verts.append((X(x),y,Z(z)))
            return cache[key]
        R=11.4
        dx=math.sqrt(3)*R
        row=0
        z=p0
        while z<=p1:
            x=x0+(row%2)*dx/2
            while x<=x1:
                out=[(x+R*math.cos(math.radians(30+i*60)),z+R*math.sin(math.radians(30+i*60))) for i in range(6)]
                inn=[(x+(R-2.0)*math.cos(math.radians(30+i*60)),z+(R-2.0)*math.sin(math.radians(30+i*60))) for i in range(6)]
                for i in range(6):
                    j=(i+1)%6
                    of,oj=vi(*out[i],front),vi(*out[j],front)
                    key=tuple(sorted((of,oj)))
                    if key in edgecount:
                        edgecount[key][0]+=1
                    else:
                        edgecount[key]=[1,out[i],out[j]]
                    for yy in (front,front+depth):
                        faces.append((vi(*out[i],yy),vi(*out[j],yy),vi(*inn[j],yy),vi(*inn[i],yy)))
                    faces.append((vi(*inn[i],front),vi(*inn[j],front),vi(*inn[j],front+depth),vi(*inn[i],front+depth)))
                x+=dx
            row+=1
            z=p0+row*1.5*R
        for count,a,b in edgecount.values():
            if count==1:
                faces.append((vi(*a,front),vi(*b,front),vi(*b,front+depth),vi(*a,front+depth)))
        return mesh(name,verts,faces,grille)

    # Top power-supply area, deeply black inside the real perforations.
    rect('power supply inner shadow box',352,860,136,427,Y+.042,.045,black,.004)
    honeycomb('PSU open hexagonal honeycomb',530,858,142,422,F+.004,.0035)
    perforated('PSU left round vent sheet',351,534,177,420,F+.003,.003,20,19,
               lambda x,z: True,7.8,grille)
    opening=[(521,141),(777,141),(854,215),(854,365),(789,421),
             (438,421),(354,369),(354,191),(371,179),(493,177)]
    surround=[(506,132),(794,132),(906,191),(906,403),(816,440),
              (419,440),(349,399),(349,173),(350,138),(490,137)]
    ring('PSU shaped galvanized mounting surround',surround,opening,F-.003,.006,steel)
    bead('PSU opening rolled lower edge',[(355,370),(387,396),(438,427),(790,427),(854,371)],F-.005,.0022,bright)
    bead('PSU right pressed reinforcing bead',rounded(872,886,233,374,6,5),F-.005,.0018,steel,True)
    annulus('upper right mounting hole rolled rim',877,192,20,10,F-.006,.005,steel)
    cylinder('upper right hole dark interior',877,192,9.8,F+.003,.010,black)

    # IEC mains inlet, its hexagonal flange, open socket and three metal blades.
    flange=[(359,277),(394,247),(494,247),(530,278),(530,298),(500,325),(391,325),(359,300)]
    prism('IEC power inlet eight sided flange',flange,F-.009,.012,plastic,.0025)
    outer=[(397,260),(414,252),(481,252),(497,265),(497,312),(484,321),(408,321),(397,309)]
    inner=[(406,269),(420,261),(476,261),(487,271),(487,305),(479,311),(414,311),(406,303)]
    ring('IEC recessed bevelled socket shell',outer,inner,F-.016,.012,plastic)
    prism('IEC socket inner darkness',inner,F+.001,.005,black)
    for px,pz in [(425,291),(446,279),(469,291)]:
        rect('IEC brass contact %d'%px,px-1.6,px+1.6,pz-6,pz+6,F-.010,.009,socket_metal,.0006)
    screw('IEC left screw',376,287,F-.014,7,True)
    screw('IEC right screw',516,287,F-.014,7,True)

    # Lower rear steel chassis around its large IO, fan and expansion openings.
    for name,x0,x1,z0,z1 in [
        ('IO left rail',355,369,436,936),('IO right rail',529,549,436,936),
        ('IO upper rail',369,529,435,455),('IO lower rail',369,549,914,937),
        ('fan header',549,885,435,451),('fan bottom stamped field',549,885,768,900),
        ('lower central chassis field',549,776,900,936),
        ('slot left stile',355,386,936,1148),('slot right latch field',776,884,900,1148),
        ('slot bottom edge',386,776,1137,1148)]:
        rect(name,x0,x1,z0,z1,F-.002,.006,steel,.0012)
    # Circular group of real round perforations in a rectangular sheet.
    perforated('large circular rear fan perforations',549,885,451,768,F-.002,.004,
               20,17.8,lambda x,z: ((x-720)/164)**2+((z-611)/143)**2<1.0,7.1,steel)
    rect('fan deep internal shadow',549,885,451,768,Y+.061,.018,black)
    annulus('rear fan housing circular rim',720,611,155,143,Y+.036,.020,plastic,64)
    cylinder('rear fan central rotor hub',720,611,41,Y+.038,.025,plastic,48)
    for k in range(7):
        a=k*math.tau/7
        pts=[]
        for rr,da in [(37,-.20),(111,-.42),(140,-.07),(131,.22),(63,.28)]:
            pts.append((720+rr*math.cos(a+da),611+rr*math.sin(a+da)))
        prism('rear fan stationary blade %02d'%k,pts,Y+.043,.004,grille,.001)
    # Main screw locations, anchor apertures, small cutouts and warning decal.
    for i,(x,z,r) in enumerate([(367,128,10),(502,128,10),(653,127,10),(900,128,10),
                               (451,160,11),(366,407,10),(877,408,10),
                               (340,438,8),(900,478,8),(340,622,8),(340,768,8),(899,874,9)]):
        screw('chassis screw %02d'%i,x,z,F-.007,r)
    for i,(x,z) in enumerate([(616,469),(824,750)]):
        cylinder('fan mounting dark bore %d'%i,x,z,9,F-.0022,.006,black)
        annulus('fan mounting bore lip %d'%i,x,z,10,8.9,F-.003,.001,steel)
    for i,(x,z) in enumerate([(567,478),(878,478),(567,738),(874,740),(872,1131)]):
        rect('small chassis rectangular cutout %d'%i,x-7,x+7,z-5,z+5,F-.0022,.002,black,.001)
    rect('warning label base',809,860,455,500,F-.0024,.0005,stains[2],.003)
    prism('yellow triangle on fan corner',[(834,457),(858,498),(810,498)],F-.003,.0005,yellow,.0008)
    for i,(x,z) in enumerate([(903,447),(345,866)]):
        annulus('dark case captive screw ring %d'%i,x,z,10,6,F-.009,.005,grille)
        cylinder('dark case captive screw well %d'%i,x,z,5,F-.003,.004,black)

    # Motherboard IO shield, all connectors have individual 3D rims and recesses.
    # Four tiles per layer. The die-cut window clears the complete jack and
    # meets the EMI bezel. Both layers stop at their shared depth interface.
    x0 = 405 - 5.75 * MM / (SX * W / 604)
    x1 = 405 + 9.55 * MM / (SX * W / 604)
    z0 = 841.5 - 8.35 * MM / (SZ / 1069)
    z1 = 841.5 + 8.35 * MM / (SZ / 1069)
    for name, left, right, top, bottom, front, depth, mat in [
        ('IO shield silver face',371,527,459,910,F-.010,.004,shield),
        ('IO shield recessed gasket',365,533,452,917,F-.006,.006,black),
    ]:
        for side, a, b, c, d in [
            ('upper',left,right,top,z0), ('lower',left,right,z1,bottom),
            ('left',left,x0,z0,z1), ('right',x1,right,z0,z1),
        ]:
            rect(name+' '+side,a,b,c,d,front,depth,mat)
    bead('IO shield rolled perimeter',rounded(368,530,455,914,3,4),F-.012,.0016,bright,True)
    for k,(px,mat) in enumerate([(402,purple),(453,green)]):
        cylinder('PS2 black recess %d'%k,px,485,20,F-.0103,.003,black)
        annulus('PS2 bright circular rim %d'%k,px,485,19,15.7,F-.014,.004,socket_metal)
        cylinder('PS2 colored socket %d'%k,px,485,14.7,F-.0118,.003,mat)
        # Small pin bores kept subtle in the colored socket.
        for j in range(6):
            a=j*math.tau/6
            cylinder('PS2 %d pin bore %d'%(k,j),px+8*math.cos(a),485+8*math.sin(a),1.05,F-.012,.0003,black,8)

    def dport(label,cx,cz,width,height,mat,pins):
        outer=rounded(cx-width/2-4,cx+width/2+4,cz-height/2-4,cz+height/2+4,7,4)
        inner=rounded(cx-width/2,cx+width/2,cz-height/2,cz+height/2,5,4)
        ring(label+' folded metal bezel',outer,inner,F-.018,.009,socket_metal)
        prism(label+' socket insert',inner,F-.012,.004,mat)
        for z in (cz-height/2-14,cz+height/2+14):
            annulus(label+' screw boss '+str(z),cx,z,8,4,F-.019,.008,socket_metal,12)
            cylinder(label+' screw hole '+str(z),cx,z,3.5,F-.012,.003,black,16)
        for i in range(pins):
            row=i%3
            j=i//3
            zz=cz+(j-(math.ceil(pins/3)-1)/2)*8
            cylinder(label+' pin %02d'%i,cx+(row-1)*5,zz,1.2,F-.0122,.0004,black,8)
    dport('vertical serial port',401,563,22,62,plastic,9)
    dport('vertical VGA port',403,668,25,47,blue,15)
    for row in range(2):
        for col in range(2):
            xx=394+col*29
            zz=740+row*51
            outer=rounded(xx-13,xx+13,zz-21,zz+21,2,3)
            inner=rounded(xx-10.5,xx+10.5,zz-18,zz+18,1.5,3)
            ring('USB %d %d metal rim'%(row,col),outer,inner,F-.018,.009,socket_metal)
            prism('USB %d %d dark socket'%(row,col),inner,F-.011,.003,black)
            rect('USB %d %d inner tongue'%(row,col),xx-8,xx-4,zz-15,zz+15,F-.014,.003,plastic,.0004)
    for i,(px,mat) in enumerate([(402,pink),(446,lime),(488,sky)]):
        annulus('audio jack %d metal rim'%i,px,886,17,13.5,F-.017,.005,socket_metal)
        annulus('audio jack %d colored insert'%i,px,886,13.4,6.2,F-.018,.006,mat)
        cylinder('audio jack %d deep hole'%i,px,886,6,F-.011,.006,black)
    for z in (538,826):
        rect('IO spring clip '+str(z),352,365,z-16,z+16,F-.013,.012,steel,.003)

    # Pressed relief shapes between the fan and the four horizontal slot covers.
    for i,(x0,x1,z0,z1) in enumerate([(554,679,779,893),(690,844,781,886)]):
        bead('stamped rounded rectangular recess %d'%i,rounded(x0,x1,z0,z1,16,6),F-.004,.0022,steel,True)
    bead('stamped U shaped small relief',[(774,775),(774,811),(783,828),(850,828),(863,816),(866,780)],F-.004,.0018,steel)
    bead('lower chassis long pressed bead',[(393,927),(545,927),(557,915),(704,915),(714,910)],F-.005,.003,steel)
    bead('fan lower horizontal pressed bead',[(559,766),(847,766)],F-.004,.0018,bright)
    rect('small service opening',608,618,829,845,F-.003,.002,black,.001)
    for x in (599,627):
        cylinder('small auxiliary bore '+str(x),x,837,3.5,F-.003,.002,black,16)
    prism('keyhole cutout below fan',[(794,786),(803,786),(802,800),(804,807),(795,810),(792,805),(795,800)],F-.003,.002,black)
    screw('small pressed panel fixing',569,811,F-.006,4.5)
    bead('small folded tab',[(560,794),(581,794),(584,789)],F-.009,.0018,socket_metal)

    for i,(p0,p1) in enumerate([(936,941),(981,995),(1035,1049),(1089,1103),(1143,1148)]):
        rect('expansion slot separator %d'%i,386,776,p0,p1,F-.002,.006,steel,.001)
    for i in range(4):
        zz=941+i*54
        rect('expansion slot %d open dark aperture'%i,384,775,zz,zz+40,F+.002,.012,black,.002)
        rect('expansion slot %d recessed metal blank'%i,397,758,zz+5,zz+32,F-.001,.005,steel,.005)
        bead('expansion slot %d upper rolled ridge'%i,[(394,zz+1),(739,zz+1),(757,zz+5)],F-.006,.0024,bright)
        bead('expansion slot %d lower rolled ridge'%i,[(395,zz+38),(741,zz+38),(756,zz+34)],F-.005,.0025,steel)
        cylinder('expansion slot %d left small rivet'%i,408,zz+17,5.5,F-.005,.003,socket_metal,20)
        annulus('expansion slot %d left rivet ring'%i,408,zz+17,4.5,2.5,F-.006,.002,steel,16)
        rect('expansion slot %d rectangular vent'%i,487,500,zz+15,zz+21,F-.0013,.001,black,.001)
        rect('expansion slot %d vent lower lip'%i,490,497,zz+20,zz+23,F-.0014,.001,black)
        cylinder('expansion slot %d round star hole'%i,673,zz+18,4.4,F-.0013,.002,black,8)
        annulus('expansion slot %d end socket'%i,753,zz+18,11,7,F-.005,.004,socket_metal,24)
        cylinder('expansion slot %d end recess'%i,753,zz+18,6.8,F+.001,.004,black,24)
        rect('latch rail square recess %d'%i,790,813,zz-17,zz+12,F-.0023,.004,black,.0015)
    # Long external retention bar visibly projects below the body in the targets.
    rect('vertical expansion card retaining bar',759,777,905,1189,F-.023,.013,steel,.0025)
    rect('retaining bar raised folded edge',760,764,950,1186,F-.026,.008,bright,.001)
    rect('retaining bar top tab',755,779,901,953,F-.028,.012,steel,.003)
    screw('retaining bar large screw',768,941,F-.033,9)
    cylinder('retaining bar upper pin',768,912,4,F-.031,.004,socket_metal,20)
    cylinder('retaining bar bottom hole',768,1182,4,F-.026,.002,black,20)
    rect('right rear small projecting latch',885,905,818,844,F-.012,.022,plastic,.001)

    # Local wear is actual thin geometry with material assignments. It does not
    # sample or project any image and survives export with the simple materials.
    wear_v,wear_f,wear_i=[],[],[]
    wear_mats=[chip_mat]+scratches+stains
    def wear_poly(points,normal,mat_index,thick=.00010):
        base=len(wear_v)
        n=len(points)
        normal=Vector(normal)
        wear_v.extend(tuple(Vector(p)+normal*thick) for p in points)
        wear_v.extend(tuple(Vector(p)) for p in points)
        # Small convex irregular patches or narrow scratch quadrilaterals.
        for i in range(1,n-1):
            wear_f.extend([(base,base+i,base+i+1),(base+n,base+n+i+1,base+n+i)])
            wear_i.extend([mat_index,mat_index])
        for i in range(n):
            j=(i+1)%n
            wear_f.append((base+i,base+j,base+n+j,base+n+i))
            wear_i.append(mat_index)

    # Large chipped top-coat silhouettes, near the connector/right top corner.
    def top_chip(cx,cy,rx,ry,n,seed):
        local=random.Random(seed)
        pts=[]
        for i in range(n):
            a=i*math.tau/n
            rr=local.uniform(.64,1.08)
            pts.append((cx+rx*rr*math.cos(a),cy+ry*rr*math.sin(a),.50012))
        # Radial star shape is filled with a central fan to avoid concave ngons.
        for i in range(n):
            wear_poly([(cx,cy,.50012),pts[i],pts[(i+1)%n]],(0,0,1),0)
    top_chip(.173,-.462,.032,.043,42,29)
    top_chip(.101,-.525,.021,.029,29,19)
    top_chip(.184,-.538,.006,.007,12,7)
    top_chip(.182,-.402,.004,.005,9,9)
    # Small dark islands left within the largest paint loss.
    for cx,cy,rx,ry in [(.173,-.453,.010,.009),(.185,-.479,.005,.008)]:
        box('paint island inside top chip '+str(cx),(cx,cy,.50038),(rx,.7*ry,.00030),paint)

    # A few hundred low-contrast abrasions, sparse on the broad painted panels.
    for side in (-1,1):
        for i in range(115):
            u=rng.uniform(-.555,.555)
            z=rng.uniform(-.471,.470)
            length=rng.uniform(.002,.012)
            width=rng.uniform(.00012,.00032)
            slope=rng.uniform(-.8,.8)
            xx=side*.2811
            pts=[(xx,u,z),(xx,u+length,z+slope*length),(xx,u+length,z+slope*length+width),(xx,u,z+width)]
            wear_poly(pts,(side,0,0),1 if rng.random()<.85 else 2)
    for i in range(95):
        x=rng.uniform(-.265,.265)
        y=rng.uniform(-.56,.56)
        le=rng.uniform(.002,.009)
        wi=rng.uniform(.00013,.00028)
        wear_poly([(x,y,.5001),(x+le,y+le*.5,.5001),(x+le,y+le*.5+wi,.5001),(x,y+wi,.5001)],(0,0,1),1)
    for i in range(85):
        x=rng.uniform(-.265,.265)
        z=rng.uniform(-.477,.477)
        le=rng.uniform(.002,.010)
        wi=.00017
        wear_poly([(x,D/2+.0031,z),(x+le,D/2+.0031,z+le*.6),(x+le,D/2+.0031,z+le*.6+wi),(x,D/2+.0031,z+wi)],(0,1,0),1)
    # Interrupted edge wear, exposing undercoat along folded panel boundaries.
    for side in (-1,1):
        for z in (-.484,.484):
            for i in range(35):
                yy=rng.uniform(-.565,.555)
                le=rng.uniform(.002,.013)
                wi=rng.uniform(.00018,.00048)
                xx=side*.2811
                wear_poly([(xx,yy,z),(xx,yy+le,z),(xx,yy+le,z+wi),(xx,yy,z+wi)],(side,0,0),0 if i%4==0 else 2)
    for edge in (-.275,.275):
        for i in range(38):
            zz=rng.uniform(-.488,.482)
            le=rng.uniform(.002,.011)
            wi=rng.uniform(.00015,.00045)
            wear_poly([(edge,F-.0001,zz),(edge+wi,F-.0001,zz),(edge+wi,F-.0001,zz+le),(edge,F-.0001,zz+le)],(0,-1,0),0 if i%3==0 else 2)

    # Galvanized patina is kept off the actual grille holes and port openings.
    patina_regions=[(358,367,448,915),(532,547,451,931),(552,880,773,898),
                    (780,880,902,1141),(358,383,942,1143),(546,880,437,449)]
    for region in patina_regions:
        x0,x1,z0,z1=region
        for i in range(55):
            x=rng.uniform(x0+1,x1-1)
            z=rng.uniform(z0+1,z1-1)
            rx=min(rng.uniform(.5,2.1),(x1-x0)/6)
            rz=rng.uniform(1.,4.)
            pts=[(X(x+rx*math.cos(a)),F-.00215,Z(z+rz*math.sin(a))) for a in (0,math.pi/2,math.pi,3*math.pi/2)]
            wear_poly(pts,(0,-1,0),4+rng.randrange(len(stains)))
    for row in range(4):
        for i in range(35):
            x=rng.uniform(414,738)
            z=rng.uniform(948+row*54,967+row*54)
            le=rng.uniform(1,7)
            pts=[(X(x),F-.0012,Z(z)),(X(x+le),F-.0012,Z(z+1)),(X(x+le),F-.0012,Z(z+1.4)),(X(x),F-.0012,Z(z+.4))]
            wear_poly(pts,(0,-1,0),4+rng.randrange(len(stains)))
    mesh('localized paint chips scratches and metal patina',wear_v,wear_f,wear_mats,wear_i)

    # Procedural surface coloration, independent of any input image. Bake only
    # mathematical color samples into an in-memory image (no render or files),
    # so the same subtle aging can travel in the self-contained GLB.
    def patina_image(mat, kind, seed):
        from array import array
        resolution = 512
        pixels = array('f')
        local = random.Random(seed)
        base = tuple(mat.diffuse_color[:3])
        def srgb(value):
            value = min(1.0, max(0.0, value))
            return 12.92*value if value <= .0031308 else 1.055*value**(1/2.4)-.055
        for row in range(resolution):
            v = row / (resolution-1)
            for col in range(resolution):
                u = col / (resolution-1)
                broad = surface_noise.noise(Vector((u*14.0, v*14.0, float(seed))))
                medium = surface_noise.noise(Vector((u*58.0, v*58.0, float(seed)+2.7)))
                grain = local.uniform(-1.0, 1.0)
                if kind == 'paint':
                    factor = 1.0 + .09*broad + .035*medium + .028*grain
                    tarnish = 0.0
                else:
                    strength = .35 if kind == 'shield' else .80
                    factor = 1.0 + strength*(.19*broad + .11*medium + .045*grain)
                    spot = surface_noise.noise(Vector((u*29.0, v*29.0, float(seed)+8.1)))
                    tarnish = strength * max(0.0, spot-.08) * .45
                rgb = [base[k]*factor*(1.0-tarnish*(.35,.50,.75)[k]) for k in range(3)]
                pixels.extend((srgb(rgb[0]),srgb(rgb[1]),srgb(rgb[2]),1.0))
        img = bpy.data.images.new('procedural '+kind+' surface color',
                                  width=resolution,height=resolution,alpha=False)
        img.colorspace_settings.name = 'sRGB'
        img.pixels.foreach_set(pixels)
        img.update()
        img.pack()
        nodes = mat.node_tree.nodes
        tex = nodes.new('ShaderNodeTexImage')
        tex.name = 'packed procedural surface color'
        tex.image = img
        tex.interpolation = 'Linear'
        tex.extension = 'REPEAT'
        uv = nodes.new('ShaderNodeUVMap')
        uv.uv_map = 'SurfacePatinaUV'
        mat.node_tree.links.new(uv.outputs['UV'],tex.inputs['Vector'])
        mat.node_tree.links.new(tex.outputs['Color'],nodes.get('Principled BSDF').inputs['Base Color'])

    for mat,kind,seed in [(paint,'paint',31),(steel,'steel',53),(shield,'shield',79)]:
        patina_image(mat,kind,seed)
    # Use physical planar surface coordinates on the existing solid meshes.
    # UV assignment does not alter the checked vertices, faces or bore walls.
    for ob in list(bpy.context.collection.objects):
        if ob.type != 'MESH' or not any(m in (paint,steel,shield) for m in ob.data.materials):
            continue
        ob.data.update()
        uv = ob.data.uv_layers.new(name='SurfacePatinaUV')
        for poly in ob.data.polygons:
            normal_axis = max(range(3),key=lambda a: abs(poly.normal[a]))
            axes = (1,2) if normal_axis == 0 else ((0,2) if normal_axis == 1 else (0,1))
            for loop_index in poly.loop_indices:
                co = ob.data.vertices[ob.data.loops[loop_index].vertex_index].co
                uv.data[loop_index].uv = (co[axes[0]]/1.25+.5,co[axes[1]]/1.25+.5)


    # Evaluate radii at the drafting scale, then bake the full affine map into
    # vertices. The mesh origins and units of all three GLBs are identical.
    calibration = Matrix.Diagonal((SX, SY, SZ, 1))
    calibration.translation = (0, -Y_MID * SY, -GROUND * SZ)
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    panels = list(bpy.context.collection.objects)
    for ob in panels:
        evaluated = ob.evaluated_get(depsgraph)
        me = bpy.data.meshes.new_from_object(evaluated, depsgraph=depsgraph)
        me.transform(calibration @ ob.matrix_world)
        if ob.name.startswith('rubber foot'):
            for vertex in me.vertices:
                if abs(vertex.co.z) < 1e-8:
                    vertex.co.z = 0.0  # Exact contact plane after float32 transformation.
        old = ob.data
        ob.modifiers.clear()
        ob.data = me
        ob.matrix_world = Matrix.Identity(4)
        bpy.data.meshes.remove(old)
    return panels


def object_from_mesh(name, mesh):
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def mesh_object(name, vertices, faces, material=None):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    if material:
        mesh.materials.append(material)
    return object_from_mesh(name, mesh)


def finish(name, rgb, metallic, roughness, coat=0.0, coat_roughness=0.22):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb, 1)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get('Principled BSDF')
    for prop, value in [('Base Color', (*rgb, 1)), ('Metallic', metallic), ('Roughness', roughness)]:
        shader.inputs[prop].default_value = value
    if coat > 0.0:
        shader.inputs['Coat Weight'].default_value = coat
        shader.inputs['Coat Roughness'].default_value = coat_roughness
    return mat


def cell_boundary(name, axes, occupied, position):
    """Stitch the outer faces of occupied cells with exactly shared BMesh vertices."""
    counts = [range(len(axis) - 1) for axis in axes]
    solid = set()
    for index in product(*counts):
        center = [(axis[i] + axis[i+1]) * 0.5 for axis, i in zip(axes, index)]
        if occupied(*center):
            solid.add(index)
    bm = bmesh.new()
    vertices = {}
    for index in sorted(solid):
        for axis, direction in product(range(3), (-1, 1)):
            neighbor = list(index)
            neighbor[axis] += direction
            if tuple(neighbor) in solid:
                continue
            corners = []
            for u, v in [(0, 0), (1, 0), (1, 1), (0, 1)]:
                node = list(index)
                node[axis] += int(direction > 0)
                node[(axis+1) % 3] += u
                node[(axis+2) % 3] += v
                key = tuple(node)
                if key not in vertices:
                    coords = [grid[i] for grid, i in zip(axes, node)]
                    vertices[key] = bm.verts.new(position(*coords))
                corners.append(vertices[key])
            bm.faces.new(corners if direction > 0 else corners[::-1])
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return object_from_mesh(name, mesh)


def socket_point(x, y, z):
    return tuple(MOUTH[i] + v * MM for i, v in enumerate((x, y, z)))


def socket_housing():
    xs = [-5.6, -3.5, 3.5, 5.2, 6.8, 7.6, 9.4]
    ys = [0, 0.7, 6.2, 11.5, 15.5, 18]
    zs = [-8.2, -6.05, -3.25, -2.2, 2.2, 3.25, 6.05, 8.2]

    def polymer(x, y, z):
        if y >= 15.5:
            return True
        tongue = abs(x) < 3.5 and abs(z) < 6.05
        neck = 3.5 < x < 5.2 and abs(z) < 3.25
        release = 5.2 < x < 6.8 and abs(z) < 2.2 and y < 6.2
        pocket = 5.2 < x < 7.6 and abs(z) < 3.25 and 6.2 < y < 11.5
        return not (tongue or neck or release or pocket)

    def station(x, y, z):
        # Offset the outline only at the front station. Each connecting wall
        # is planar at 45 degrees, including both reentrant latch steps.
        if y == 0:
            if x in (-3.5, 3.5, 5.2, 6.8):
                x += math.copysign(0.7, x)
            if abs(z) < 8.2:
                z += math.copysign(0.7, z)
        return socket_point(x, y, z)

    return cell_boundary('RJ45SocketCollider', (xs, ys, zs), polymer, station)


def simplified_body(socket_bounds, shield_bounds):
    # The projected opening continues through the full case. The rear face sits
    # flush with MOUTH.y (-211.03 mm), matching the visual IO shield, PCI slots,
    # fan grille and PSU surround instead of protruding 9-12 mm into empty air.
    # Only the narrow vertical expansion-card retaining bar extends to -220 mm.
    # The four square contact pads sit inside the four visual rubber feet.
    xfeet = [v * SX for v in (-.225, .225)]
    yfeet = [(v - Y_MID) * SY for v in (-.48, .48)]
    half = .006
    socket_lo, socket_hi = socket_bounds
    xlo, xhi = socket_lo[0] - BODY_SOCKET_GAP, socket_hi[0] + BODY_SOCKET_GAP
    zlo, zhi = socket_lo[2] - BODY_SOCKET_GAP, socket_hi[2] + BODY_SOCKET_GAP
    ret_xlo, ret_xhi = 0.0401, 0.0476
    ret_zhi = 0.1041
    xs = sorted([-.095, .095, xlo, xhi, ret_xlo, ret_xhi]
                + [c+d for c in xfeet for d in (-half, half)])
    ys = sorted([-.220, MOUTH.y, .220] + [c+d for c in yfeet for d in (-half, half)])
    zs = sorted([0, BODY_BASE, zlo, zhi, ret_zhi, BODY_BASE + .380])

    def solid(x, y, z):
        if z < BODY_BASE:
            return min(abs(x-c) for c in xfeet) < half and min(abs(y-c) for c in yfeet) < half
        if y < MOUTH.y:
            return ret_xlo < x < ret_xhi and z < ret_zhi
        return not (xlo < x < xhi and zlo < z < zhi)

    return cell_boundary('ATXBodyCollider', (xs, ys, zs), solid, lambda x, y, z: (x, y, z))


def visual_socket(collider):
    polymer = finish('Jack • molded anthracite PBT', (.014, .018, .022), .01, .48)
    recess = finish('Jack • matte interior PBT', (.006, .008, .010), 0, .64)
    recess.node_tree.nodes['Principled BSDF'].inputs['Specular IOR Level'].default_value = .23
    nickel = finish('Jack • satin nickel silver', (.78, .82, .85), .16, .26, .40, .18)
    gold = finish('Jack • contact gold', (.95, .58, .14), .79, .27)
    housing = object_from_mesh('RJ45 molded socket and backstop', collider.data.copy())
    housing.data.materials.append(polymer)
    housing.data.materials.append(recess)
    for face in housing.data.polygons:
        if face.center.y >= MOUTH.y + .70*MM:
            face.material_index = 1

    # Cross-section of the stamped bezel. Its bottom returns sit on the jack;
    # the 0.12 mm raised crown surrounds the full flared entry.
    bezel_loops = [
        (-5.72, 9.52, 8.32, 0.0), (-5.72, 9.52, 8.32, -.055),
        (-5.64, 9.44, 8.24, -.12), (-4.61, 7.94, 7.13, -.12),
        (-4.49, 7.82, 7.01, -.035), (-4.49, 7.82, 7.01, 0.0),
    ]
    vertices = [socket_point(x, y, z) for left, right, height, y in bezel_loops
                for x, z in [(left, -height), (right, -height), (right, height), (left, height)]]
    faces = []
    for i in range(len(bezel_loops)):
        j = (i+1) % len(bezel_loops)
        for k in range(4):
            n = (k+1) % 4
            faces.append((4*i+k, 4*i+n, 4*j+n, 4*j+k))
    bezel = mesh_object('RJ45 folded EMI bezel', vertices, faces, nickel)
    contacts = []
    # Each phosphor-bronze leaf is a closed bent strip. Its fixed ends enter
    # the left wall. Only the eight compliant leaves intrude into the throat.
    curve = [(-3.56, 2.55), (-3.32, 2.95), (-1.72, 8.30), (-1.67, 8.75),
             (-1.75, 9.12), (-3.54, 12.05)]
    for pin in range(8):
        center = (pin - 3.5) * 1.016
        vertices = [socket_point(x+dx, y, center+dz) for x, y in curve
                    for dx, dz in [(0, -.23), (0, .23), (-.15, .23), (-.15, -.23)]]
        faces = [(3, 2, 1, 0)]
        for i in range(len(curve) - 1):
            for k in range(4):
                n = (k+1) % 4
                faces.append((4*i+k, 4*i+n, 4*i+4+n, 4*i+4+k))
        faces.append(tuple(range(len(vertices)-4, len(vertices))))
        contact = mesh_object('RJ45 gold spring %02d' % (pin+1), vertices, faces, gold)
        contacts.append(contact)
    for ob in [bezel, *contacts]:
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        if ob in contacts:
            # Form a 40 µm radius on the leaves so their edges catch the light.
            # Work in millimeters to retain the very small bend and end faces.
            bmesh.ops.transform(bm, matrix=Matrix.Scale(1/MM, 4), verts=bm.verts[:])
            bmesh.ops.bevel(bm, geom=bm.edges[:], offset=.040, segments=3, affect='EDGES')
            bmesh.ops.transform(bm, matrix=Matrix.Scale(MM, 4), verts=bm.verts[:])
        bm.to_mesh(ob.data)
        bm.free()
    return [housing, bezel, *contacts]


def bbox(objects):
    coords = [v.co for ob in objects for v in ob.data.vertices]
    return [[op(p[k] for p in coords) for k in range(3)] for op in (min, max)]


def audit(mesh):
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    # Translate to the part's own frame before integrating its signed volume.
    bmesh.ops.translate(bm, verts=list(bm.verts), vec=-bm.verts[:][0].co.copy())
    bm.normal_update()
    bm.faces.index_update()
    bm.verts.index_update()
    faces = list(bm.faces)
    areas = [f.calc_area() for f in faces]
    indices = [set(v.index for v in f.verts) for f in faces]
    tree = BVHTree.FromBMesh(bm)
    intersections = sum(i < j and indices[i].isdisjoint(indices[j])
                        for i, j in tree.overlap(tree))
    result = dict(boundary_edges=sum(e.is_boundary for e in bm.edges),
                  non_manifold_edges=sum(not e.is_manifold for e in bm.edges),
                  wire_edges=sum(e.is_wire for e in bm.edges),
                  inconsistent_edges=sum(not e.is_contiguous for e in bm.edges),
                  degenerate_tris=sum(a <= 1e-12 for a in areas),
                  self_intersections=intersections, triangle_count=len(faces),
                  min_triangle_area_m2=min(areas), signed_volume_m3=bm.calc_volume(signed=True),
                  finite_coordinates=all(math.isfinite(c) for v in bm.verts for c in v.co))
    components = 0
    unseen = set(bm.verts)
    while unseen:
        stack = [unseen.pop()]
        components += 1
        while stack:
            v = stack.pop()
            for edge in v.link_edges:
                other = edge.other_vert(v)
                if other in unseen:
                    unseen.remove(other)
                    stack.append(other)
    result['connected_components'] = components
    bm.free()
    result['all_passed'] = (all(result[k] == 0 for k in ('boundary_edges', 'non_manifold_edges',
                            'wire_edges', 'inconsistent_edges', 'degenerate_tris', 'self_intersections'))
                            and components == 1 and result['finite_coordinates']
                            and result['signed_volume_m3'] > 0)
    if not result['all_passed']:
        raise ValueError(f'{mesh.name} failed topology audit: {result}')
    return result


def check_socket_interface(mesh):
    bm = bmesh.new()
    bm.from_mesh(mesh)
    tree = BVHTree.FromBMesh(bm)
    bm.free()
    probes = 0

    def wall(origin, axis, sign, expected):
        nonlocal probes
        direction = [0, 0, 0]
        direction[axis] = sign
        hit, _, _, _ = tree.ray_cast(socket_point(*origin), direction)
        measured = (hit[axis] - MOUTH[axis]) / MM if hit is not None else None
        if measured is None or abs(measured - expected) > .001:
            raise ValueError(f'Cavity probe from {origin} along {direction}: {measured} vs {expected} mm')
        probes += 1

    for y, delta, right in [(.005, .695, 7.495), (.35, .35, 7.15), (.7, 0, 6.8),
                            (6.199, 0, 6.8), (6.201, 0, 7.6), (11.499, 0, 7.6),
                            (11.501, 0, 5.2), (15.499, 0, 5.2)]:
        wall((0, y, 0), 0, -1, -3.5 - delta)
        wall((0, y, 0), 0, 1, right)
        wall((0, y, 5.8), 0, 1, 3.5 + delta)
        for sign in (-1, 1):
            wall((0, y, 0), 2, sign, sign*(6.05+delta))
            wall((4.8, y, 0), 2, sign, sign*(3.25+delta))
            if y <= 11.5:
                wall((6.35, y, 0), 2, sign, sign*((2.2+delta) if y < 6.2 else 3.25))
    wall((7.1, 9, .1), 1, -1, 6.2)
    wall((7.1, 9, .1), 1, 1, 11.5)
    wall((6.3, 9, 3), 1, -1, 6.2)
    for x, z in [(-2.9, -5.8), (.4, .75), (4.8, 2.9)]:
        wall((x, -2, z), 1, 1, 15.5)
    return probes


def check_corridor(meshes, lo, hi):
    # Bounding intervals are conservative for arbitrary triangles and exact
    # for the body panels. The test includes every triangle over the full
    # housing footprint, from outside the case to the rear of the jack.
    for mesh in meshes:
        mesh.calc_loop_triangles()
        for tri in mesh.loop_triangles:
            pts = [mesh.vertices[i].co for i in tri.vertices]
            if (min(v.y for v in pts) <= hi[1]
                    and all(max(v[k] for v in pts) >= lo[k] and min(v[k] for v in pts) <= hi[k]
                            for k in (0, 2))):
                raise ValueError(f'{mesh.name} triangle {tri.index} intrudes into socket corridor')


def check_body_interface(mesh, socket_bounds):
    lo, hi = socket_bounds
    # Test every triangle, including walls parallel to the rays. Allow the IO
    # face to touch the mouth plane, and require clearance through 18.5 mm.
    check_corridor([mesh], socket_point(-25, 0, -25),
                   (MOUTH.x + 25*MM, math.nextafter(MOUTH.y, -math.inf), MOUTH.z + 25*MM))
    check_corridor([mesh], (lo[0] - .50*MM, lo[1], lo[2] - .50*MM),
                   (hi[0] + .50*MM, MOUTH.y + 18.5*MM, hi[2] + .50*MM))

    bm = bmesh.new()
    bm.from_mesh(mesh)
    tree = BVHTree.FromBMesh(bm)
    bm.free()

    def probe(label, xmin_mm, xmax_mm, zmin_mm, zmax_mm, limit_y):
        pitch_mm = .2
        nx = round((xmax_mm - xmin_mm) / pitch_mm)
        nz = round((zmax_mm - zmin_mm) / pitch_mm)
        early_hits = 0
        for i, j in product(range(nx + 1), range(nz + 1)):
            x = MOUTH.x + (xmin_mm + i*pitch_mm)*MM
            z = MOUTH.z + (zmin_mm + j*pitch_mm)*MM
            hit, _, _, _ = tree.ray_cast((x, -.30, z), (0, 1, 0))
            if hit is not None and hit.y < limit_y:
                early_hits += 1
        count = (nx + 1) * (nz + 1)
        if early_hits:
            raise ValueError(f'{label}: {early_hits}/{count} rays hit {mesh.name} before Y={limit_y} m')
        return count, early_hits

    approach_count, approach_hits = probe('Approach corridor', -22, 22, -22, 22, MOUTH.y - .1*MM)
    footprint_count, footprint_hits = probe('Socket footprint', -5.9, 9.7, -8.5, 8.5, MOUTH.y + 18.2*MM)
    return dict(approach_corridor_rays=approach_count, approach_corridor_hits_before_mouth=approach_hits,
                socket_footprint_rays=footprint_count, socket_footprint_hits=footprint_hits,
                corridor_clearance_per_side_mm=BODY_SOCKET_GAP / MM)


def export_glb(objects, stem, visual=False):
    bpy.ops.object.select_all(action='DESELECT')
    for obj in objects:
        obj.select_set(True)
    path = ASSETS / (stem + '.glb')
    result = bpy.ops.export_scene.gltf(
        filepath=str(path), export_format='GLB', use_selection=True,
        export_yup=True, export_normals=visual, export_texcoords=visual,
        export_materials='EXPORT' if visual else 'NONE', export_animations=False)
    if result != {'FINISHED'} or path.stat().st_size <= 20:
        raise RuntimeError(f'GLB export failed for {path}')
    return path


def read_export(path, visual=False):
    """Inspect actual GLB indices/positions, undo glTF Y-up and audit that mesh."""
    import numpy as np
    data = path.read_bytes()
    magic, version, size, length, kind = struct.unpack_from('<4sIIII', data)
    assert (magic, version, size, kind) == (b'glTF', 2, len(data), 0x4E4F534A)
    doc = json.loads(data[20:20+length])
    binary = memoryview(data)[28+length:]

    def accessor(i):
        acc = doc['accessors'][i]
        view = doc['bufferViews'][acc['bufferView']]
        dtype = np.dtype({5121: 'u1', 5123: '<u2', 5125: '<u4', 5126: '<f4'}[acc['componentType']])
        width = {'VEC3': 3, 'SCALAR': 1}[acc['type']]
        return np.ndarray((acc['count'], width), dtype=dtype, buffer=binary,
                          offset=view.get('byteOffset', 0)+acc.get('byteOffset', 0),
                          strides=(view.get('byteStride', dtype.itemsize*width), dtype.itemsize))

    assert all(set(n).isdisjoint(('matrix', 'translation', 'rotation', 'scale', 'children'))
               for n in doc['nodes']), 'Expected a baked chassis coordinate frame'
    if visual:
        assert len(doc.get('images', [])) >= 3 and all('bufferView' in img for img in doc['images'])
    else:
        assert len(doc['nodes']) == len(doc['meshes']) == 1
        assert len(doc['meshes'][0]['primitives']) == 1
    bounds = []
    for geometry in doc['meshes']:
        for prim in geometry['primitives']:
            assert prim.get('mode', 4) == 4
            gltf = accessor(prim['attributes']['POSITION'])
            xyz = gltf[:, (0, 2, 1)].astype('float64')
            xyz[:, 1] *= -1
            tris = accessor(prim['indices']).reshape(-1, 3)
            a, b, c = xyz[tris].transpose(1, 0, 2)
            areas2 = np.linalg.norm(np.cross(b-a, c-a), axis=1)
            if not np.isfinite(xyz).all() or np.any(areas2 == 0):
                raise ValueError(f'{geometry["name"]} contains {np.count_nonzero(areas2 == 0)} collapsed export triangles')
            bounds.append((xyz.min(axis=0), xyz.max(axis=0)))
            if not visual:
                mesh = bpy.data.meshes.new(geometry['name']+' GLB round trip')
                mesh.from_pydata(xyz.tolist(), [], tris.tolist())
                mesh.update()
                return mesh
    return np.min([a for a, _ in bounds], axis=0), np.max([b for _, b in bounds], axis=0)


def build_assets():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = 'METRIC'
    ASSETS.mkdir(parents=True, exist_ok=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    panels = build_reference_panels()
    socket = socket_housing()
    slo, shi = bbox([socket])
    shield_bounds = bbox([ob for ob in panels if ob.name.startswith('IO shield recessed gasket')])
    body = simplified_body((slo, shi), shield_bounds)
    visuals = panels + visual_socket(socket)
    check_corridor([ob.data for ob in panels], slo, shi)
    validation = {}
    for ob, stem in [(body, 'atx_chassis_body_collider'), (socket, 'atx_chassis_rj45_socket_collider')]:
        before = audit(ob.data)
        path = export_glb([ob], stem)
        decoded = read_export(path)
        metric = audit(decoded)
        assert metric['triangle_count'] == before['triangle_count']
        assert math.isclose(metric['signed_volume_m3'], before['signed_volume_m3'], rel_tol=1e-5)
        if ob == body:
            metric.update(check_body_interface(decoded, (slo, shi)))
        else:
            metric['passed_cavity_ray_probes'] = check_socket_interface(decoded)
        bpy.data.meshes.remove(decoded)
        validation[ob.name] = metric
    path = export_glb(visuals, 'atx_chassis_visual', visual=True)
    lo, hi = read_export(path, visual=True)
    size = hi-lo
    for dim, target in zip(size, (.190, .440, .380+BODY_BASE)):
        assert abs(dim-target) < 1e-6, f'Unexpected assembled size {size}'
    for foot in [ob for ob in panels if ob.name.startswith('rubber foot')]:
        assert abs(min(v.co.z for v in foot.data.vertices)) < 5e-8
    assert all(abs(hi-lo-(mm*MM)) < 5e-8 for lo, hi, mm in zip(slo, shi, (15, 18, 16.4)))
    metadata = {
        'coordinate_frame': 'Meters, Blender Z-up. GLB coordinates are (x, z, -y).',
        'chassis_bbox_min_m': lo.tolist(), 'chassis_bbox_max_m': hi.tolist(),
        'chassis_size_m': size.tolist(), 'case_body_size_m': [.190, .440, .380],
        'rubber_foot_clearance_m': BODY_BASE, 'socket_mouth_center_m': list(MOUTH),
        'socket_axes': {'insertion': [0, 1, 0], 'latch': [1, 0, 0], 'pin_width': [0, 0, 1]},
        'socket_cavity_mm': {
            'main': {'x': [-3.5, 3.5], 'z': [-6.05, 6.05], 'y': [0, 15.5],
                     'width_x': 7, 'height_z': 12.1},
            'neck': {'x': [3.5, 5.2], 'z': [-3.25, 3.25], 'y': [0, 15.5],
                     'width_x': 1.7, 'height_z': 6.5},
            'release_slot': {'x': [5.2, 6.8], 'z': [-2.2, 2.2], 'y': [0, 6.2],
                             'width_x': 1.6, 'height_z': 4.4},
            'snap_pocket': {'x': [3.5, 7.6], 'z': [-3.25, 3.25], 'y': [6.2, 11.5],
                            'width_x': 4.1, 'height_z': 6.5, 'depth_y': 5.3},
            'retaining_ledge_y': 6.2, 'backstop_y': 15.5,
            'lead_in': {'y': [0, .7], 'outward_flare': .7, 'angle_degrees': 45},
        },
        'socket_collider_bbox_min_m': slo, 'socket_collider_bbox_max_m': shi,
        'socket_collider_size_mm': [(b-a)/MM for a, b in zip(slo, shi)],
        'validation': validation,
    }
    META_DIR.mkdir(parents=True, exist_ok=True)
    (META_DIR/'atx_chassis_metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(json.dumps(validation, indent=2), flush=True)
    for ob in (body, socket):
        ob.hide_render = True
    return socket


def studio_scene(scene, color, strength):
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 1080
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    world = bpy.data.worlds.new(scene.name+' environment')
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get('Background')
    bg.inputs[0].default_value = (*color, 1)
    bg.inputs[1].default_value = strength


def camera(scene, target, offset, scale):
    target = Vector(target)
    camera_data = bpy.data.cameras.new('Orthographic inspection lens')
    camera_data.type = 'ORTHO'
    camera_data.ortho_scale = scale
    camera_data.clip_start = .00005
    camera_data.clip_end = 10
    ob = bpy.data.objects.new('Inspection camera', camera_data)
    scene.collection.objects.link(ob)
    ob.location = target + Vector(offset)
    ob.rotation_euler = (-Vector(offset)).to_track_quat('-Z', 'Y').to_euler()
    scene.camera = ob
    return ob


def area(name, loc, target, power, size, color):
    lamp = bpy.data.lights.new(name, 'AREA')
    lamp.energy = power
    lamp.shape = 'DISK'
    lamp.size = size
    lamp.color = color
    light = bpy.data.objects.new(name, lamp)
    bpy.context.scene.collection.objects.link(light)
    light.location = loc
    light.rotation_euler = (Vector(target)-Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    return light


def render(scene, filename):
    scene.render.filepath = str(AUDIT/filename)
    bpy.ops.render.render(write_still=True, scene=scene.name)
    # Check the actual PNG dimensions and end marker as part of each run.
    data = (AUDIT/filename).read_bytes()
    assert data[:8] == b'\x89PNG\r\n\x1a\n' and data[-8:-4] == b'IEND'
    assert struct.unpack_from('>II', data, 16) == (scene.render.resolution_x, scene.render.resolution_y)


def render_chassis():
    scene = bpy.context.scene
    studio_scene(scene, (.50, .58, .70), .33)
    scene.view_settings.view_transform = 'AgX'
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -.00002))
    floor = bpy.context.object
    floor.name = 'Studio sweep'
    floor.data.materials.append(finish('Sweep • slate', (.10, .128, .15), .04, .76))
    target = (0, 0, .184)
    area('Large warm softbox', (-.46, -.62, .91), target, 13, .60, (1, .94, .86))
    area('Cool side strip', (.60, -.22, .56), target, 10, .41, (.82, .91, 1))
    area('Overhead rim', (-.14, .53, .84), target, 17, .48, (1, .97, .91))
    area('Rear face fill', (-.04, -.74, .26), (0, -.20, .21), 4, .42, (.91, .96, 1))
    camera(scene, (0, 0, .194), (.86, -1.65, .65), .700)
    render(scene, '01_chassis_iso_rear.png')
    # Seamless upright sweep behind the straight-on product view.
    bpy.ops.mesh.primitive_plane_add(size=10, location=(0, .7, .40), rotation=(math.pi/2, 0, 0))
    bpy.context.object.data.materials.append(floor.data.materials[0])
    floor.hide_render = True
    # Portrait frame uses more of the available pixels for the IO stack.
    scene.render.resolution_x = 1080
    scene.render.resolution_y = 1280
    camera(scene, (0, 0, .192), (0, -1.25, 0), .431)
    render(scene, '02_chassis_rear_ortho.png')

    scene.render.resolution_x = 1280
    scene.render.resolution_y = 1080
    scene.cycles.samples = 40
    center = MOUTH + Vector((.0017, .0008, 0))
    for light in [ob for ob in scene.objects if ob.type == 'LIGHT']:
        light.hide_render = True
    area('Macro upper softbox', socket_point(-26, -33, 34), MOUTH, .050, .030, (1, .93, .82))
    area('Macro side strip', socket_point(30, -24, 5), socket_point(-2, 6, 0),
         .028, .019, (.81, .89, 1))
    area('Macro contact reflection', socket_point(7, -21, -20), socket_point(-2, 5, 0),
         .014, .014, (1, .95, .84))
    camera(scene, center, (0, -.12, 0), .0268)
    render(scene, '03_rj45_port_macro_front.png')
    camera(scene, center, (.041, -.115, .026), .0302)
    render(scene, '04_rj45_port_macro_oblique.png')


def emissive(name, rgb):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    glow = tree.nodes.new('ShaderNodeEmission')
    glow.inputs['Color'].default_value = (*rgb, 1)
    tree.links.new(glow.outputs[0], tree.nodes.get('Material Output').inputs['Surface'])
    return mat


def render_section(socket):
    scene = bpy.data.scenes.new('Horizontal socket section')
    bpy.context.window.scene = scene
    studio_scene(scene, (.013, .023, .035), 1)
    scene.view_settings.view_transform = 'Standard'
    scene.cycles.samples = 6
    scene.cycles.use_denoising = False
    scene.render.resolution_x = 1440
    scene.render.resolution_y = 1120

    # Intersect the actual collider with S.z = 0 and tessellate the resulting
    # contour. A pure section omits every surface in front of or behind the cut.
    bm = bmesh.new()
    bm.from_mesh(socket.data)
    bmesh.ops.translate(bm, verts=list(bm.verts), vec=-MOUTH)
    cut = bmesh.ops.bisect_plane(bm, geom=bm.verts[:]+bm.edges[:]+bm.faces[:],
                                 plane_co=(0, 0, 0), plane_no=(0, 0, 1),
                                 dist=1e-9, clear_inner=True, clear_outer=True)
    edges = [e for e in cut['geom_cut'] if isinstance(e, bmesh.types.BMEdge) and e.is_valid]
    assert edges, 'Section has no intersection contour'
    bmesh.ops.triangle_fill(bm, edges=edges, use_dissolve=False)
    area_mm2 = sum(face.calc_area() for face in bm.faces) / MM**2
    # Outer area minus tongue, release slot, pocket, neck and two lead-in wedges.
    expected = 15*18 - (6.8+3.5)*6.2 - (7.6+3.5)*5.3 - (5.2+3.5)*4 - .7**2
    assert abs(area_mm2-expected) < .002, (area_mm2, expected)
    steel = emissive('Section • steel blue', (.23, .46, .55))
    section_mesh = bpy.data.meshes.new('Central cut polygon')
    bm.to_mesh(section_mesh)
    bm.free()
    obj = object_from_mesh('RJ45SocketCollider • section at Z = 0', section_mesh)
    obj.data.materials.append(steel)
    # Parallel hatch marks appear exclusively on the measured section surface.
    nodes = steel.node_tree.nodes
    links = steel.node_tree.links
    geo = nodes.new('ShaderNodeNewGeometry')
    vec = nodes.new('ShaderNodeVectorMath')
    vec.operation = 'DOT_PRODUCT'
    vec.inputs[1].default_value = (6500, -6500, 0)
    links.new(geo.outputs['Position'], vec.inputs[0])
    wave = nodes.new('ShaderNodeMath')
    wave.operation = 'SINE'
    links.new(vec.outputs['Value'], wave.inputs[0])
    palette = nodes.new('ShaderNodeValToRGB')
    palette.color_ramp.interpolation = 'CONSTANT'
    palette.color_ramp.elements[0].color = (.22, .42, .50, 1)
    palette.color_ramp.elements[1].position = .97
    palette.color_ramp.elements[1].color = (.34, .59, .66, 1)
    links.new(wave.outputs[0], palette.inputs[0])
    links.new(palette.outputs[0], nodes.get('Emission').inputs[0])

    ink = emissive('Section • type', (.86, .91, .93))
    muted = emissive('Section • secondary type', (.42, .56, .62))
    copper = emissive('Section • dimensions', (.98, .58, .24))

    def label(text, x, y, size, mat=ink):
        data = bpy.data.curves.new(text, 'FONT')
        data.body = text
        data.size = size * MM
        ob = bpy.data.objects.new(text, data)
        scene.collection.objects.link(ob)
        ob.location = (x*MM, y*MM, .00015)
        data.materials.append(mat)

    def line(name, points, mat=copper, radius=.036):
        curve = bpy.data.curves.new(name, 'CURVE')
        curve.dimensions = '3D'
        curve.bevel_depth = radius*MM
        curve.bevel_resolution = 2
        spline = curve.splines.new('POLY')
        spline.points.add(len(points)-1)
        for p, (x, y) in zip(spline.points, points):
            p.co = (x*MM, y*MM, .00010, 1)
        ob = bpy.data.objects.new(name, curve)
        scene.collection.objects.link(ob)
        curve.materials.append(mat)

    label('RJ45 socket', -13.6, 22.0, 1.78)
    label('Horizontal section   /   Socket frame S   /   Z = 0 mm', -13.53, 20.5, .84, muted)
    line('Section header rule', [(-13.55, 19.55), (23.3, 19.55)], muted, .018)
    for name, dim, y, start, end_y in [
        ('Backstop', 'Y = 15.50 mm', 15.5, 1.7, 16.35),
        ('Snap pocket', 'Y = 6.20 to 11.50 mm', 9.2, 7.6, 11.15),
        ('Retaining ledge', 'Y = 6.20 mm', 6.2, 7.21, 6.30),
        ('Entry chamfer', '0.70 mm at 45°', .35, 7.15, 1.7),
    ]:
        line(name+' leader', [(start, y), (9.85, end_y), (11.45, end_y)])
        label(name, 12.0, end_y+.04, 1.03)
        label(dim, 12.0, end_y-1.08, .76, muted)
    line('Insertion arrow', [(-9.8, 2.0), (-9.8, 8.0)])
    line('Insertion arrowhead', [(-10.12, 7.35), (-9.8, 8.0), (-9.48, 7.35)])
    label('+Y', -10.55, 8.65, .90, copper)
    label('Insertion', -11.46, .80, .81, muted)
    for x in (0, 5):
        line('Scale tick', [(x, -2.4), (x, -2.85)])
    line('5 mm scale', [(0, -2.65), (5, -2.65)])
    label('5 mm', 1.52, -3.83, .81, muted)
    cam = camera(scene, (.00485, .0097, 0), (0, 0, .25), .0408)
    cam.rotation_euler = (0, 0, 0)  # Page coordinates are S.x right and S.y up.
    render(scene, '05_rj45_socket_collider_section_xy.png')


def main():
    skip_renders = '--skip-renders' in sys.argv
    socket = build_assets()
    if not skip_renders:
        render_chassis()
        render_section(socket)
        print('ATX chassis build, GLB audits and five renders passed.', flush=True)
    else:
        print('ATX chassis build and GLB audits passed (renders skipped).', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        # Blender normally returns status 0 on a Python script exception.
        traceback.print_exc()
        sys.stderr.flush()
        sys.stdout.flush()
        os._exit(1)
