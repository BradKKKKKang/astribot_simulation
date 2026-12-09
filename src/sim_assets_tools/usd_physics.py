"""Write physics opinions against an already baked simulation mesh in Isaac Lab 3."""
import math
from pathlib import Path

from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

from .simulation_mesh import combined
from .usd_geometry import mesh as usd_mesh_define, stage_at
from src.simulation_config.asset_catalog import ASSET_PRESETS
from src.simulation_config.deformable_geometry import VBD_MATERIAL_FIELDS
from src.simulation_config.glb_geometry import read_glb, rotation_matrix


MAX_COLLISION_TRIANGLES = 16_000
COACD_DECIMATE_TRIGGER_TRIANGLES = 40_000
COACD_TARGET_TRIANGLES = 8_000
CONVEX_HULL_MAX_VERTICES = 128
DECOMPOSITION_PART_MAX_VERTICES = 64
RECTANGULAR_SUPPORT_FILL_RATIO = 0.95
SUPPORT_BOX_MJC_PRIORITY = 2
SUPPORT_BOX_MJC_SOLREF = (0.01, 1.0)
SUPPORT_BOX_MJC_SOLIMP = [0.95, 0.99, 0.001, 0.5, 2.0]
LIGHT_BODY_MASS_THRESHOLD_KG = 0.025
LIGHT_BODY_MJC_PRIORITY = 2
LIGHT_BODY_MJC_SOLREF = (0.005, 1.0)
LIGHT_BODY_MJC_SOLIMP = [0.95, 0.995, 0.0005, 0.5, 2.0]
LIGHT_ARTICULATION_LINK_MJC_PRIORITY = 1
LIGHT_ARTICULATION_LINK_MJC_SOLMIX = 100.0
RIGID_TARGET_MJC_PRIORITY = 2
RIGID_TARGET_MJC_SOLREF = (0.005, 1.0)
RIGID_TARGET_MJC_SOLIMP = [0.95, 0.995, 0.0005, 0.5, 2.0]


def _build_convex_hull(points, max_verts=CONVEX_HULL_MAX_VERTICES):
    """Build a bounded-vertex outer convex hull without Qhull's input-order TA truncation."""
    import numpy as np
    from scipy.spatial import ConvexHull

    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 4:
        return None
    if len(pts) > 50_000:
        ext = float(np.linalg.norm(pts.max(0) - pts.min(0)))
        tol = max(ext * 1e-5, 1e-9)
        q = np.round(pts / tol).astype(np.int64)
        _, uniq_idx = np.unique(q, axis=0, return_index=True)
        work = pts[uniq_idx]
    else:
        work = pts
    if len(work) < 4:
        return None
    try:
        full = ConvexHull(work)
    except Exception:
        return None
    hull_pts = work[full.vertices]
    if len(hull_pts) <= max_verts:
        remap = np.full(len(work), -1, dtype=np.int32)
        remap[full.vertices] = np.arange(len(hull_pts), dtype=np.int32)
        verts, tris = hull_pts, remap[full.simplices]
    else:
        # Seed with AABB and diagonal extrema so flat contact bases and corners stay exact.
        dirs = np.array([
            [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
            [1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1],
            [-1, 1, 1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1],
        ], dtype=np.float64)
        sel = []
        for direction in dirs:
            idx = int(np.argmax(hull_pts @ direction))
            if idx not in sel:
                sel.append(idx)
        while len(sel) < 4 and len(sel) < len(hull_pts):
            for idx in range(len(hull_pts)):
                if idx not in sel:
                    sel.append(idx)
                    break
        while len(sel) < max_verts:
            try:
                cur = ConvexHull(hull_pts[sel])
            except Exception:
                break
            dist = (hull_pts @ cur.equations[:, :3].T + cur.equations[:, 3]).max(axis=1)
            dist[sel] = -1e9
            best = int(np.argmax(dist))
            if dist[best] <= 1e-8:
                break
            sel.append(best)
        try:
            final = ConvexHull(hull_pts[sel])
        except Exception:
            return None
        used = final.vertices
        remap = np.full(len(sel), -1, dtype=np.int32)
        remap[used] = np.arange(len(used), dtype=np.int32)
        verts = hull_pts[sel][used]
        tris = remap[final.simplices]
    centroid = verts.mean(0)
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    flip = np.einsum('ij,ij->i', np.cross(v1 - v0, v2 - v0), v0 - centroid) < 0
    tris = np.asarray(tris, dtype=np.int32).copy()
    tris[flip] = tris[flip][:, ::-1]
    return verts, tris


def _simplify_convex_hull_prim(prim, max_verts=CONVEX_HULL_MAX_VERTICES):
    import numpy as np
    from .usd_geometry import points as usd_points

    usd_mesh = UsdGeom.Mesh(prim)
    raw_points = usd_mesh.GetPointsAttr().Get()
    if not raw_points:
        return
    built = _build_convex_hull(raw_points, max_verts=max_verts)
    if built is None:
        return
    sp, sf = built
    sp = np.asarray(sp, dtype=np.float32)
    sf = np.asarray(sf, dtype=np.int32)
    if not len(sp) or not len(sf) or not np.isfinite(sp).all():
        raise ValueError(f'{prim.GetPath()}: invalid convex hull mesh')
    usd_mesh.GetPointsAttr().Set(usd_points(sp))
    usd_mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(sf.ravel()))
    usd_mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(sf), 3, dtype=np.int32)))
    usd_mesh.GetExtentAttr().Set(usd_points([sp.min(0), sp.max(0)]))
    prim.AddAppliedSchema('NewtonMeshCollisionAPI')
    prim.CreateAttribute('newton:maxHullVertices', Sdf.ValueTypeNames.Int).Set(int(max_verts))


def _apply_mjc_contact_attrs(prim, priority, solref, solimp, *, solmix=None):
    prim.CreateAttribute('mjc:priority', Sdf.ValueTypeNames.Int,
                         variability=Sdf.VariabilityUniform).Set(int(priority))
    if solmix is not None:
        prim.CreateAttribute('mjc:solmix', Sdf.ValueTypeNames.Float,
                             variability=Sdf.VariabilityUniform).Set(float(solmix))
    prim.CreateAttribute('mjc:solref', Sdf.ValueTypeNames.Float2,
                         variability=Sdf.VariabilityUniform).Set(tuple(solref))
    prim.CreateAttribute('mjc:solimp', Sdf.ValueTypeNames.DoubleArray,
                         variability=Sdf.VariabilityUniform).Set(list(solimp))


def _apply_light_body_mjc_attrs(prim, physics):
    # MJWarp contact stiffness scales linearly with body mass; stiffen light rigid
    # bodies so gripper pinch does not collapse thin walls or small parts, while
    # allowing per-asset contact_solref overrides (e.g. softer pen tabletop contact).
    solref = tuple(float(v) for v in physics['contact_solref']) if 'contact_solref' in physics else LIGHT_BODY_MJC_SOLREF
    is_light = physics.get('body_type') == 'dynamic' and float(physics.get('mass', 1.0)) <= LIGHT_BODY_MASS_THRESHOLD_KG
    condim = physics.get('condim')
    if is_light or 'contact_solref' in physics:
        _apply_mjc_contact_attrs(prim, LIGHT_BODY_MJC_PRIORITY, solref, LIGHT_BODY_MJC_SOLIMP)
    elif condim is not None and int(condim) > 3:
        # Ensure condim > 3 is not overridden by tabletop SUPPORT_BOX_MJC_PRIORITY (2).
        prim.CreateAttribute('mjc:priority', Sdf.ValueTypeNames.Int,
                             variability=Sdf.VariabilityUniform).Set(SUPPORT_BOX_MJC_PRIORITY)
    if condim is not None:
        prim.CreateAttribute('mjc:condim', Sdf.ValueTypeNames.Int,
                             variability=Sdf.VariabilityUniform).Set(int(condim))


def _apply_light_articulation_link_mjc_attrs(prim, link):
    # Match S1 fingertip priority (1) with dominant solmix so light articulated links
    # stiffen fingertip contacts while preserving max(friction) for grasp and
    # yielding to priority-2 rigid targets (e.g., low-friction RJ45 socket).
    if float(link.get('mass', 1.0)) <= LIGHT_BODY_MASS_THRESHOLD_KG:
        _apply_mjc_contact_attrs(
            prim,
            LIGHT_ARTICULATION_LINK_MJC_PRIORITY,
            LIGHT_BODY_MJC_SOLREF,
            LIGHT_BODY_MJC_SOLIMP,
            solmix=LIGHT_ARTICULATION_LINK_MJC_SOLMIX,
        )


def _decimate_collision_mesh(collision, target_triangles=MAX_COLLISION_TRIANGLES):
    usd_mesh = UsdGeom.Mesh(collision)
    points = usd_mesh.GetPointsAttr().Get()
    indices = usd_mesh.GetFaceVertexIndicesAttr().Get()
    counts = usd_mesh.GetFaceVertexCountsAttr().Get()
    if not points or not indices or not counts or len(counts) <= target_triangles or any(n != 3 for n in counts):
        return

    import numpy as np
    import open3d as o3d
    from pxr import Vt
    from .usd_geometry import points as usd_points

    # Warp 1.17.0 tile_bvh.h can overflow its shared-memory query stack on high-poly meshes.
    pts = np.array(points, dtype=np.float64, order='C', copy=True)
    idx = np.array(indices, dtype=np.int32, order='C', copy=True).reshape(-1, 3)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(pts), o3d.utility.Vector3iVector(idx))
    extent = float(np.linalg.norm(pts.max(0) - pts.min(0)))
    if extent > 0:
        mesh.merge_close_vertices(1e-6 * extent)
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    if len(mesh.triangles) > target_triangles:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=target_triangles)
    sp = np.asarray(mesh.vertices, dtype=np.float32)
    sf = np.asarray(mesh.triangles, dtype=np.int32)
    if not len(sp) or not len(sf) or not np.isfinite(sp).all():
        raise ValueError(f'{collision.GetPath()}: invalid decimated collision mesh')

    usd_mesh.GetPointsAttr().Set(usd_points(sp))
    usd_mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(sf.ravel()))
    usd_mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(sf), 3, dtype=np.int32)))
    usd_mesh.GetExtentAttr().Set(usd_points([sp.min(0), sp.max(0)]))


def _rectangular_support_bounds(panel):
    if not panel.IsA(UsdGeom.Mesh):
        return None
    usd_mesh = UsdGeom.Mesh(panel)
    points = usd_mesh.GetPointsAttr().Get()
    indices = usd_mesh.GetFaceVertexIndicesAttr().Get()
    counts = usd_mesh.GetFaceVertexCountsAttr().Get()
    if not points or not indices or not counts or any(n != 3 for n in counts):
        return None
    import numpy as np
    pts = np.asarray(points, dtype=np.float64)
    idx = np.asarray(indices, dtype=np.int32).reshape(-1, 3)
    low, high = pts.min(0), pts.max(0)
    extent = high - low
    bbox_vol = float(np.prod(extent))
    bbox_xy = float(extent[0] * extent[1])
    if bbox_vol <= 0 or bbox_xy <= 0:
        return None
    v0, v1, v2 = pts[idx[:, 0]], pts[idx[:, 1]], pts[idx[:, 2]]
    volume = abs(float(np.sum(np.einsum('ij,ij->i', v0, np.cross(v1, v2))) / 6.0))
    if volume / bbox_vol < RECTANGULAR_SUPPORT_FILL_RATIO:
        return None
    top_tris = pts[idx[np.all(np.abs(pts[idx][:, :, 2] - high[2]) < 1e-4, axis=1)]]
    if not len(top_tris):
        return None
    top_area = 0.5 * float(np.sum(np.linalg.norm(
        np.cross(top_tris[:, 1] - top_tris[:, 0], top_tris[:, 2] - top_tris[:, 0]), axis=1)))
    if top_area / bbox_xy < RECTANGULAR_SUPPORT_FILL_RATIO:
        return None
    return 0.5 * (low + high), extent


def _author_support_box(stage, panel, mat, center, extent):
    # Replace thin rectangular support mesh panels (e.g. tabletop slabs) with an exact
    # analytic box collider so thin dynamic objects cannot suffer single-sided mesh
    # back-face tunneling under MJWarp/Newton while preserving the /Supports/panel_* path.
    cube = UsdGeom.Cube.Define(stage, panel.GetPath())
    prim = cube.GetPrim()
    for name in ('points', 'faceVertexIndices', 'faceVertexCounts', 'subdivisionScheme'):
        attr = prim.GetAttribute(name)
        if attr:
            attr.Block()
    cube.CreateSizeAttr(1.0)
    cube.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, 0.5, 0.5)]))
    cube.AddTranslateOp().Set(Gf.Vec3d(float(center[0]), float(center[1]), float(center[2])))
    cube.AddScaleOp().Set(Gf.Vec3f(float(extent[0]), float(extent[1]), float(extent[2])))
    cube.CreatePurposeAttr('guide')
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose='physics')
    prim.CreateAttribute('mjc:priority', Sdf.ValueTypeNames.Int,
                         variability=Sdf.VariabilityUniform).Set(SUPPORT_BOX_MJC_PRIORITY)
    prim.CreateAttribute('mjc:solref', Sdf.ValueTypeNames.Float2,
                         variability=Sdf.VariabilityUniform).Set(SUPPORT_BOX_MJC_SOLREF)
    prim.CreateAttribute('mjc:solimp', Sdf.ValueTypeNames.DoubleArray,
                         variability=Sdf.VariabilityUniform).Set(SUPPORT_BOX_MJC_SOLIMP)


def _clip_convex_to_aabb(verts, faces, bmin, bmax):
    """Clip a convex polyhedron against the original mesh AABB to keep flat bases coplanar."""
    import numpy as np
    from scipy.spatial import ConvexHull

    pts = np.asarray(verts, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int32)
    for axis in range(3):
        for sign, limit in ((1.0, float(bmin[axis])), (-1.0, float(bmax[axis]))):
            d = sign * (pts[:, axis] - limit)
            if d.min() >= -1e-9:
                continue
            if d.max() <= 1e-9:
                return None
            keep = pts[d >= 0.0]
            edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
            d0, d1 = d[edges[:, 0]], d[edges[:, 1]]
            cross = (d0 * d1) < 0.0
            if np.any(cross):
                ce = edges[cross]
                denom = pts[ce[:, 1], axis] - pts[ce[:, 0], axis]
                t = ((limit - pts[ce[:, 0], axis]) / denom)[:, None]
                inter = pts[ce[:, 0]] + t * (pts[ce[:, 1]] - pts[ce[:, 0]])
                inter[:, axis] = limit
                pts = np.vstack([keep, inter]) if len(keep) else inter
            else:
                pts = keep
            if len(pts) < 4:
                return None
            try:
                hull = ConvexHull(pts)
            except Exception:
                return None
            used = hull.vertices
            remap = np.full(len(pts), -1, dtype=np.int32)
            remap[used] = np.arange(len(used), dtype=np.int32)
            new_pts = pts[used]
            new_tris = remap[hull.simplices]
            centroid = new_pts.mean(0)
            v0, v1, v2 = new_pts[new_tris[:, 0]], new_pts[new_tris[:, 1]], new_pts[new_tris[:, 2]]
            flip = np.einsum('ij,ij->i', np.cross(v1 - v0, v2 - v0), v0 - centroid) < 0
            new_tris[flip] = new_tris[flip][:, ::-1]
            pts, tris = new_pts, new_tris
    pts = np.clip(pts, bmin, bmax)
    return pts, tris


def _author_convex_decomposition(stage, collision, mat, physics):
    usd_mesh = UsdGeom.Mesh(collision)
    points = usd_mesh.GetPointsAttr().Get()
    indices = usd_mesh.GetFaceVertexIndicesAttr().Get()
    counts = usd_mesh.GetFaceVertexCountsAttr().Get()
    if not points or not indices or not counts or any(n != 3 for n in counts):
        raise ValueError(f'{collision.GetPath()}: convex_decomposition requires a triangle mesh')

    import coacd
    import numpy as np
    import open3d as o3d

    pts = np.array(points, dtype=np.float64, order='C', copy=True)
    idx = np.array(indices, dtype=np.int32, order='C', copy=True).reshape(-1, 3)
    orig_min, orig_max = pts.min(0), pts.max(0)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(pts), o3d.utility.Vector3iVector(idx))
    extent = float(np.linalg.norm(orig_max - orig_min))
    if extent > 0:
        mesh.merge_close_vertices(1e-6 * extent)
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) > COACD_DECIMATE_TRIGGER_TRIANGLES:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=COACD_TARGET_TRIANGLES)
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_unreferenced_vertices()
    cpts = np.asarray(mesh.vertices, dtype=np.float64)
    cidx = np.asarray(mesh.triangles, dtype=np.int32)
    if not len(cpts) or not len(cidx) or not np.isfinite(cpts).all():
        raise ValueError(f'{collision.GetPath()}: invalid cleaned mesh for convex_decomposition')

    options = physics.get('convex_decomposition', {})
    coacd.set_log_level('warn')
    parts = coacd.run_coacd(
        coacd.Mesh(cpts, cidx),
        threshold=float(options.get('threshold', 0.05)),
        max_convex_hull=int(options.get('max_convex_hull', 32)),
        preprocess_mode='auto',
        preprocess_resolution=int(options.get('preprocess_resolution', 50)),
        resolution=2000,
        mcts_nodes=20,
        mcts_iterations=100,
        mcts_max_depth=3,
        decimate=True,
        max_ch_vertex=64,
        seed=0,
    )
    if not parts:
        raise ValueError(f'{collision.GetPath()}: CoACD produced no convex parts')

    clipped_parts = []
    for verts, faces in parts:
        clipped = _clip_convex_to_aabb(verts, faces, orig_min, orig_max)
        if clipped is not None:
            cv, cf = clipped
            if len(cv) > DECOMPOSITION_PART_MAX_VERTICES:
                reduced = _build_convex_hull(cv, max_verts=DECOMPOSITION_PART_MAX_VERTICES)
                if reduced is not None:
                    cv, cf = reduced
            clipped_parts.append((cv, cf))
    if not clipped_parts:
        raise ValueError(f'{collision.GetPath()}: no valid CoACD convex parts after AABB clipping')

    collision.SetActive(False)
    UsdGeom.Xform.Define(stage, '/Asset/CollisionParts')
    for i, (verts, faces) in enumerate(clipped_parts):
        verts = np.asarray(verts, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.int32)
        if not len(verts) or not len(faces) or not np.isfinite(verts).all():
            raise ValueError(f'{collision.GetPath()}: invalid CoACD convex part {i}')
        part = usd_mesh_define(stage, f'/Asset/CollisionParts/part_{i}', verts, faces)
        part.CreatePurposeAttr('guide')
        prim = part.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexHull')
        prim.AddAppliedSchema('NewtonMeshCollisionAPI')
        prim.CreateAttribute('newton:maxHullVertices', Sdf.ValueTypeNames.Int).Set(DECOMPOSITION_PART_MAX_VERTICES)
        _apply_contact_attrs(prim, physics)
        _apply_light_body_mjc_attrs(prim, physics)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose='physics')


def _source_transform_matrix(source_transform):
    import numpy as np
    if not source_transform:
        return np.eye(4)
    correction = np.eye(4)
    correction[:3, :3] = rotation_matrix(source_transform['quaternion_wxyz']) @ np.diag(source_transform['scale'])
    if 'translation' in source_transform:
        correction[:3, 3] = np.asarray(source_transform['translation'], dtype=float)
    return correction


def _make_physics_material(stage, path, friction, restitution, *, torsional_friction=None, rolling_friction=None):
    mat = UsdShade.Material.Define(stage, path)
    prim = mat.GetPrim()
    api = UsdPhysics.MaterialAPI.Apply(prim)
    api.CreateStaticFrictionAttr(float(friction))
    api.CreateDynamicFrictionAttr(float(friction))
    api.CreateRestitutionAttr(float(restitution))
    if torsional_friction is not None or rolling_friction is not None:
        prim.AddAppliedSchema('NewtonMaterialAPI')
    if torsional_friction is not None:
        prim.CreateAttribute('newton:torsionalFriction', Sdf.ValueTypeNames.Float).Set(float(torsional_friction))
    if rolling_friction is not None:
        prim.CreateAttribute('newton:rollingFriction', Sdf.ValueTypeNames.Float).Set(float(rolling_friction))
    return mat


def _apply_contact_attrs(prim, spec, defaults=None):
    defaults = defaults or {}
    gap = spec.get('contact_gap', defaults.get('contact_gap'))
    margin = spec.get('contact_margin', defaults.get('contact_margin'))
    if gap is not None or margin is not None:
        prim.AddAppliedSchema('NewtonCollisionAPI')
    if gap is not None:
        prim.CreateAttribute('newton:contactGap', Sdf.ValueTypeNames.Float).Set(float(gap))
    if margin is not None:
        prim.CreateAttribute('newton:contactMargin', Sdf.ValueTypeNames.Float).Set(float(margin))


def _apply_sdf_attrs(prim, spec):
    prim.AddAppliedSchema('NewtonSDFCollisionAPI')
    if 'sdf_target_voxel_size' in spec:
        prim.CreateAttribute('newton:sdfTargetVoxelSize', Sdf.ValueTypeNames.Float).Set(float(spec['sdf_target_voxel_size']))
    else:
        value = spec.get('sdf_resolution', 128)
        resolution = int(value)
        if resolution <= 0 or resolution % 8 or resolution != float(value):
            raise ValueError(f'sdf_resolution must be a positive multiple of 8, got {value!r}')
        prim.CreateAttribute('newton:sdfMaxResolution', Sdf.ValueTypeNames.Int).Set(resolution)
    if 'sdf_narrow_band' in spec:
        band = abs(float(spec['sdf_narrow_band']))
        prim.CreateAttribute('newton:sdfNarrowBandInner', Sdf.ValueTypeNames.Float).Set(-band)
        prim.CreateAttribute('newton:sdfNarrowBandOuter', Sdf.ValueTypeNames.Float).Set(band)
        prim.CreateAttribute('newton:sdfPadding', Sdf.ValueTypeNames.Float).Set(band)


def _decompose_axis_aligned_boxes(verts, faces, *, tol=1e-6):
    """Decompose an exact axis-aligned closed orthogonal mesh into non-overlapping solid boxes."""
    import numpy as np

    pts = np.asarray(verts, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    if len(pts) < 8 or len(tris) < 12 or not np.isfinite(pts).all():
        raise ValueError('box_decomposition requires a valid closed triangle mesh')
    v0, v1, v2 = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas2 = np.linalg.norm(cross, axis=1)
    valid = areas2 > 1e-14
    if not np.any(valid):
        raise ValueError('box_decomposition mesh has no non-degenerate triangles')
    normals = cross[valid] / areas2[valid, None]
    if float((1.0 - np.abs(normals).max(axis=1)).max()) > 1e-4:
        raise ValueError('box_decomposition requires an axis-aligned orthogonal mesh')
    mesh_vol = float(np.sum(np.einsum('ij,ij->i', v0, np.cross(v1, v2))) / 6.0)
    if mesh_vol <= 0.0:
        raise ValueError(f'box_decomposition requires positive signed volume, got {mesh_vol}')

    def _unique_sorted(values):
        sv = np.sort(values)
        groups = [[sv[0]]]
        for val in sv[1:]:
            if val - groups[-1][-1] <= tol:
                groups[-1].append(val)
            else:
                groups.append([val])
        return np.array([float(np.mean(g)) for g in groups], dtype=np.float64)

    xs = _unique_sorted(pts[:, 0])
    ys = _unique_sorted(pts[:, 1])
    zs = _unique_sorted(pts[:, 2])
    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
    if nx <= 0 or ny <= 0 or nz <= 0:
        raise ValueError('box_decomposition grid is degenerate')

    # Classify each grid cell center via exact +Z ray parity against horizontal triangles.
    horiz = np.zeros(len(tris), dtype=bool)
    horiz[valid] = np.abs(normals[:, 2]) > 0.5
    hv0, hv1, hv2 = v0[horiz], v1[horiz], v2[horiz]
    hz = hv0[:, 2]
    # Tiny deterministic irrational XY offset strictly inside every cell avoids edge/vertex ties.
    dx_min = float(np.diff(xs).min())
    dy_min = float(np.diff(ys).min())
    ox = min(1e-7, 1e-3 * dx_min) * 0.6180339887
    oy = min(1e-7, 1e-3 * dy_min) * 0.3819660113

    cx = 0.5 * (xs[:-1] + xs[1:]) + ox
    cy = 0.5 * (ys[:-1] + ys[1:]) + oy
    cz = 0.5 * (zs[:-1] + zs[1:])
    gx, gy = np.meshgrid(cx, cy, indexing='ij')
    px = gx.ravel()[:, None]
    py = gy.ravel()[:, None]

    # 2D point-in-triangle for all (nx*ny) columns vs all horizontal triangles.
    s0 = (px - hv1[:, 0]) * (hv0[:, 1] - hv1[:, 1]) - (hv0[:, 0] - hv1[:, 0]) * (py - hv1[:, 1])
    s1 = (px - hv2[:, 0]) * (hv1[:, 1] - hv2[:, 1]) - (hv1[:, 0] - hv2[:, 0]) * (py - hv2[:, 1])
    s2 = (px - hv0[:, 0]) * (hv2[:, 1] - hv0[:, 1]) - (hv2[:, 0] - hv0[:, 0]) * (py - hv0[:, 1])
    in_tri = ((s0 >= 0.0) & (s1 >= 0.0) & (s2 >= 0.0)) | ((s0 <= 0.0) & (s1 <= 0.0) & (s2 <= 0.0))
    inside = np.zeros((nx, ny, nz), dtype=bool)
    for k in range(nz):
        above = hz > cz[k]
        hits = np.sum(in_tri[:, above], axis=1)
        inside[:, :, k] = (hits % 2 == 1).reshape(nx, ny)

    cell_vols = np.einsum('i,j,k->ijk', np.diff(xs), np.diff(ys), np.diff(zs))
    grid_vol = float(cell_vols[inside].sum())
    if abs(grid_vol - mesh_vol) / mesh_vol > 1e-4:
        raise ValueError(f'box_decomposition volume mismatch: grid={grid_vol:.9f} vs mesh={mesh_vol:.9f}')

    # Greedily merge adjacent solid cells into maximal non-overlapping boxes.
    rem = inside.copy()
    boxes = []
    dims = (nx, ny, nz)
    orders = ((1, 0, 2), (1, 2, 0), (0, 1, 2), (0, 2, 1), (2, 0, 1), (2, 1, 0))
    while rem.any():
        i0, j0, k0 = (int(arr[0]) for arr in np.where(rem))
        best = None
        best_vol = -1.0
        for order in orders:
            lo = [i0, j0, k0]
            hi = [i0 + 1, j0 + 1, k0 + 1]
            for ax in order:
                while hi[ax] < dims[ax]:
                    sl, sh = list(lo), list(hi)
                    sl[ax] = hi[ax]
                    sh[ax] = hi[ax] + 1
                    if rem[sl[0]:sh[0], sl[1]:sh[1], sl[2]:sh[2]].all():
                        hi[ax] += 1
                    else:
                        break
                while lo[ax] > 0:
                    sl, sh = list(lo), list(hi)
                    sl[ax] = lo[ax] - 1
                    sh[ax] = lo[ax]
                    if rem[sl[0]:sh[0], sl[1]:sh[1], sl[2]:sh[2]].all():
                        lo[ax] -= 1
                    else:
                        break
            vol = float(cell_vols[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].sum())
            if vol > best_vol:
                best_vol = vol
                best = (tuple(lo), tuple(hi))
        (a0, b0, c0), (a1, b1, c1) = best
        rem[a0:a1, b0:b1, c0:c1] = False
        bmin = np.array([xs[a0], ys[b0], zs[c0]], dtype=np.float64)
        bmax = np.array([xs[a1], ys[b1], zs[c1]], dtype=np.float64)
        boxes.append((0.5 * (bmin + bmax), bmax - bmin))
    return boxes


def _author_custom_collision_parts(stage, collision, default_mat, physics, source_transform):
    import numpy as np
    if collision:
        collision.SetActive(False)
    UsdGeom.Xform.Define(stage, '/Asset/CollisionParts')
    tf = _source_transform_matrix(source_transform)
    rigid_target = physics.get('body_type') in ('static', 'kinematic')
    for part in physics['collision_parts']:
        pname = part['name']
        g = read_glb(str(Path(part['path']).expanduser().resolve(strict=True)), root_transform=tf)
        if g['sha256'] != part['sha256']:
            raise ValueError(f'collision_parts.{pname}: GLB digest changed')
        verts, faces = combined(g['primitives'])
        if 'friction' in part or 'restitution' in part:
            pmat = _make_physics_material(
                stage, f'/Asset/PhysicsMaterial_{pname}',
                part.get('friction', physics.get('friction', .6)),
                part.get('restitution', physics.get('restitution', 0.)),
            )
        else:
            pmat = default_mat
        mode = part['collision']
        if mode == 'box_decomposition':
            boxes = _decompose_axis_aligned_boxes(verts, faces)
            for idx, (center, extent) in enumerate(boxes):
                cube = UsdGeom.Cube.Define(stage, f'/Asset/CollisionParts/{pname}_box_{idx:02d}')
                cube.CreateSizeAttr(1.0)
                cube.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, 0.5, 0.5)]))
                cube.AddTranslateOp().Set(Gf.Vec3d(float(center[0]), float(center[1]), float(center[2])))
                cube.AddScaleOp().Set(Gf.Vec3f(float(extent[0]), float(extent[1]), float(extent[2])))
                cube.CreatePurposeAttr('guide')
                prim = cube.GetPrim()
                UsdPhysics.CollisionAPI.Apply(prim)
                _apply_contact_attrs(prim, part, physics)
                if rigid_target:
                    _apply_mjc_contact_attrs(
                        prim, RIGID_TARGET_MJC_PRIORITY, RIGID_TARGET_MJC_SOLREF, RIGID_TARGET_MJC_SOLIMP)
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(pmat, materialPurpose='physics')
            continue
        pmesh = usd_mesh_define(stage, f'/Asset/CollisionParts/{pname}',
                                np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32))
        pmesh.CreatePurposeAttr('guide')
        prim = pmesh.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        approx = {'convex_hull': 'convexHull', 'triangle_mesh': 'none', 'sdf': 'none'}[mode]
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approx)
        if mode == 'sdf':
            _apply_sdf_attrs(prim, part)
        _apply_contact_attrs(prim, part, physics)
        if rigid_target:
            _apply_mjc_contact_attrs(
                prim, RIGID_TARGET_MJC_PRIORITY, RIGID_TARGET_MJC_SOLREF, RIGID_TARGET_MJC_SOLIMP)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(pmat, materialPurpose='physics')


def _author_articulation(stage, root, physics, source_transform):
    import numpy as np
    UsdPhysics.ArticulationRootAPI.Apply(root)
    art = physics['articulation']
    if 'self_collision' in art:
        root.AddAppliedSchema('NewtonArticulationRootAPI')
        root.CreateAttribute('newton:selfCollisionEnabled', Sdf.ValueTypeNames.Bool).Set(bool(art['self_collision']))
    default_mat = _make_physics_material(
        stage, '/Asset/PhysicsMaterial', physics.get('friction', .6), physics.get('restitution', 0.))
    tf = _source_transform_matrix(source_transform)
    link_prims = {}
    for link in art['links']:
        lname = link['name']
        lprim = stage.GetPrimAtPath(f'/Asset/{lname}')
        if not lprim:
            raise ValueError(f'articulation link prim missing in geometry layer: /Asset/{lname}')
        link_prims[lname] = lprim
        UsdPhysics.RigidBodyAPI.Apply(lprim).CreateRigidBodyEnabledAttr(True)
        mass_api = UsdPhysics.MassAPI.Apply(lprim)
        mass_api.CreateMassAttr(float(link['mass']))
        if 'center_of_mass' in link:
            mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*[float(v) for v in link['center_of_mass']]))
        if 'diagonal_inertia' in link:
            mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*[float(v) for v in link['diagonal_inertia']]))
        if 'friction' in link or 'restitution' in link:
            lmat = _make_physics_material(
                stage, f'/Asset/PhysicsMaterial_{lname}',
                link.get('friction', physics.get('friction', .6)),
                link.get('restitution', physics.get('restitution', 0.)),
            )
        else:
            lmat = default_mat
        col = link['collider']
        cpath = f'/Asset/{lname}/Collider'
        if col['type'] == 'mesh':
            g = read_glb(str(Path(col['path']).expanduser().resolve(strict=True)), root_transform=tf)
            if g['sha256'] != col['sha256']:
                raise ValueError(f'articulation link {lname}: collider GLB digest changed')
            verts, faces = combined(g['primitives'])
            if 'offset' in col:
                verts = np.asarray(verts, dtype=np.float64) + np.asarray(col['offset'], dtype=np.float64)
            cmesh = usd_mesh_define(stage, cpath, np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32))
            cmesh.CreatePurposeAttr('guide')
            cprim = cmesh.GetPrim()
            UsdPhysics.CollisionAPI.Apply(cprim)
            cmode = col.get('collision', 'convex_hull')
            approx = {'convex_hull': 'convexHull', 'triangle_mesh': 'none', 'sdf': 'none'}[cmode]
            UsdPhysics.MeshCollisionAPI.Apply(cprim).CreateApproximationAttr(approx)
            if cmode == 'sdf':
                _apply_sdf_attrs(cprim, col)
        else:
            cap = UsdGeom.Capsule.Define(stage, cpath)
            cap.CreateAxisAttr(col.get('axis', 'Y'))
            cap.CreateRadiusAttr(float(col['radius']))
            cap.CreateHeightAttr(float(col['height']))
            cap.CreatePurposeAttr('guide')
            cprim = cap.GetPrim()
            UsdPhysics.CollisionAPI.Apply(cprim)
        _apply_contact_attrs(cprim, col, physics)
        _apply_light_articulation_link_mjc_attrs(cprim, link)
        UsdShade.MaterialBindingAPI.Apply(cprim).Bind(lmat, materialPurpose='physics')

    UsdGeom.Scope.Define(stage, '/Asset/Joints')
    deg_to_rad = math.pi / 180.0
    for joint in art.get('joints', []):
        jname = joint['name']
        jpath = f'/Asset/Joints/{jname}'
        jtype = joint['type']
        if jtype == 'revolute':
            j = UsdPhysics.RevoluteJoint.Define(stage, jpath)
            j.CreateAxisAttr(joint.get('axis', 'Z'))
            j.CreateLowerLimitAttr(float(joint['lower_limit_deg']))
            j.CreateUpperLimitAttr(float(joint['upper_limit_deg']))
            drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), 'angular')
            drive.CreateTypeAttr('force')
            drive.CreateTargetPositionAttr(0.0)
            drive.CreateStiffnessAttr(float(joint.get('stiffness', 0.0)) * deg_to_rad)
            drive.CreateDampingAttr(float(joint.get('damping', 0.0)) * deg_to_rad)
        elif jtype == 'd6':
            j = UsdPhysics.Joint.Define(stage, jpath)
            for axis in ('transX', 'transY', 'transZ'):
                lim = UsdPhysics.LimitAPI.Apply(j.GetPrim(), axis)
                lim.CreateLowAttr(1.0)
                lim.CreateHighAttr(-1.0)
            for axis, acfg in joint.get('axes', {}).items():
                lim = UsdPhysics.LimitAPI.Apply(j.GetPrim(), axis)
                lim.CreateLowAttr(-float(acfg['limit_deg']))
                lim.CreateHighAttr(float(acfg['limit_deg']))
                drv = UsdPhysics.DriveAPI.Apply(j.GetPrim(), axis)
                drv.CreateTypeAttr('force')
                drv.CreateTargetPositionAttr(0.0)
                drv.CreateStiffnessAttr(float(acfg.get('stiffness', 0.0)) * deg_to_rad)
                drv.CreateDampingAttr(float(acfg.get('damping', 0.0)) * deg_to_rad)
        else:
            raise ValueError(f'unsupported articulation joint type: {jtype}')
        j.CreateBody0Rel().SetTargets([f'/Asset/{joint["body0"]}'])
        j.CreateBody1Rel().SetTargets([f'/Asset/{joint["body1"]}'])
        j.CreateLocalPos0Attr(Gf.Vec3f(*[float(v) for v in joint.get('local_pos0', [0., 0., 0.])]))
        j.CreateLocalPos1Attr(Gf.Vec3f(*[float(v) for v in joint.get('local_pos1', [0., 0., 0.])]))
        j.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        j.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        if 'armature' in joint:
            arm = float(joint['armature'])
            j.GetPrim().CreateAttribute('newton:armature', Sdf.ValueTypeNames.Float).Set(arm)
            j.GetPrim().CreateAttribute('physxJoint:armature', Sdf.ValueTypeNames.Float).Set(arm)
            j.GetPrim().CreateAttribute('mjc:armature', Sdf.ValueTypeNames.Float).Set(arm)
        if 'limit_stiffness' in joint or 'limit_damping' in joint:
            j.GetPrim().AddAppliedSchema('NewtonJointAPI')
            if 'limit_stiffness' in joint:
                j.GetPrim().CreateAttribute('newton:limitStiffness', Sdf.ValueTypeNames.Float).Set(
                    float(joint['limit_stiffness']) * deg_to_rad)
            if 'limit_damping' in joint:
                j.GetPrim().CreateAttribute('newton:limitDamping', Sdf.ValueTypeNames.Float).Set(
                    float(joint['limit_damping']) * deg_to_rad)

    for a, b in art.get('filtered_pairs', []):
        fp = UsdPhysics.FilteredPairsAPI.Apply(link_prims[a])
        fp.CreateFilteredPairsRel().AddTarget(f'/Asset/{b}')


def rigid(stage, physics, preset, source_transform=None):
    root = stage.GetDefaultPrim()
    if physics['body_type'] == 'articulation':
        _author_articulation(stage, root, physics, source_transform)
        return
    collision = stage.GetPrimAtPath('/Asset/Collision')
    mat = _make_physics_material(
        stage,
        '/Asset/PhysicsMaterial',
        physics.get('friction', .6),
        physics.get('restitution', 0.),
        torsional_friction=physics.get('torsional_friction'),
        rolling_friction=physics.get('rolling_friction'),
    )
    mode = physics['collision']
    if mode == 'convex_decomposition':
        _author_convex_decomposition(stage, collision, mat, physics)
    elif mode == 'custom_parts':
        _author_custom_collision_parts(stage, collision, mat, physics, source_transform)
    else:
        UsdPhysics.CollisionAPI.Apply(collision)
        if mode in ('sdf', 'triangle_mesh'):
            _decimate_collision_mesh(collision)
        elif mode == 'convex_hull':
            _simplify_convex_hull_prim(collision, max_verts=int(physics.get('max_hull_vertices', CONVEX_HULL_MAX_VERTICES)))
        approximation = {'convex_hull': 'convexHull', 'triangle_mesh': 'none', 'sdf': 'none'}[mode]
        UsdPhysics.MeshCollisionAPI.Apply(collision).CreateApproximationAttr(approximation)
        if mode == 'sdf':
            _apply_sdf_attrs(collision, physics)
        _apply_contact_attrs(collision, physics)
        _apply_light_body_mjc_attrs(collision, physics)
        UsdShade.MaterialBindingAPI.Apply(collision).Bind(mat, materialPurpose='physics')
    supports = root.GetChild('Supports')
    for panel in supports.GetChildren() if supports else []:
        box = _rectangular_support_bounds(panel)
        if box is not None:
            _author_support_box(stage, panel, mat, *box)
        else:
            UsdPhysics.CollisionAPI.Apply(panel)
            UsdPhysics.MeshCollisionAPI.Apply(panel).CreateApproximationAttr('none')
            UsdShade.MaterialBindingAPI.Apply(panel).Bind(mat, materialPurpose='physics')
    if physics['body_type'] == 'dynamic':
        UsdPhysics.RigidBodyAPI.Apply(root).CreateRigidBodyEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(root).CreateMassAttr(physics['mass'])
    else:
        # A fixed body can be shared with the particle solver as a kinematic
        # proxy. Anonymous static shapes cannot be selected by a coupler mapping.
        UsdPhysics.RigidBodyAPI.Apply(root).CreateKinematicEnabledAttr(True)


def write_physics(path, geometry, kind, preset, phys, source_transform=None):
    if preset not in ASSET_PRESETS:
        raise ValueError(f'unknown compiled physics preset {preset}')
    import isaaclab.sim as sim
    from isaaclab.sim.spawners.materials.physics_materials import spawn_deformable_body_material
    stage = stage_at(path)
    root = stage.GetDefaultPrim()
    root.GetReferences().AddReference('./' + geometry.name)
    if kind == 'none':
        rigid(stage, phys, preset, source_transform=source_transform)
    else:
        v = phys
        simulation = stage.GetPrimAtPath('/Asset/Simulation')
        visual = stage.GetPrimAtPath('/Asset/Visual')
        UsdPhysics.CollisionAPI.Apply(simulation)
        if kind == 'cable':
            from isaaclab.sim.schemas.schemas import define_deformable_curve_properties
            from isaaclab.sim.spawners.materials import CableMaterialCfg
            define_deformable_curve_properties(str(simulation.GetPath()), stage)
            UsdGeom.Imageable(simulation).CreatePurposeAttr('default')
            visual.SetActive(False)
            material = CableMaterialCfg(thickness=UsdGeom.BasisCurves(simulation).GetWidthsAttr().Get()[0],
                density=v['density_kg_m3'], stretch_stiffness=v['stretch_pa'], bend_stiffness=v['bend_pa'])
        else:
            from isaaclab_newton.sim.spawners.materials import (
                NewtonSurfaceDeformableBodyMaterialCfg, NewtonDeformableBodyMaterialCfg)
            appearance = root.GetChild('SurfaceAppearance')
            if appearance:
                appearance.SetActive(True)
                if visual:
                    visual.SetActive(False)
            root.AddAppliedSchema('PhysicsDeformableBodyAPI')
            simulation.AddAppliedSchema(f'Physics{kind.title()}DeformableSimAPI')
            if kind == 'surface':
                material = NewtonSurfaceDeformableBodyMaterialCfg(density=v['areal_density_kg_m2'],
                    particle_radius=v.get('vbd_particle_radius_m', v['contact_offset_m']),
                    tri_ke=v['tri_ke_pa'], tri_ka=v['tri_ka_pa'], edge_ke=v['edge_ke_nm'],
                    **{k: v[k] for k in VBD_MATERIAL_FIELDS & v.keys()})
            else:
                e, nu = v['youngs_modulus_pa'], v['poissons_ratio']
                material = NewtonDeformableBodyMaterialCfg(density=v['density_kg_m3'],
                    particle_radius=v['contact_offset_m'], k_mu=e/(2*(1+nu)), k_lambda=e*nu/((1+nu)*(1-2*nu)),
                    k_damp=v.get('k_damp', 0.0))
        with sim.use_stage(stage):
            mat = UsdShade.Material(spawn_deformable_body_material('/Asset/PhysicsMaterial', material))
        if 'friction' in v:
            coefficients = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            coefficients.CreateStaticFrictionAttr(v.get('vbd_friction', v['friction']))
            coefficients.CreateDynamicFrictionAttr(v.get('vbd_friction', v['friction']))
        for prim in (root, simulation):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose='physics')
    stage.GetRootLayer().Save()
