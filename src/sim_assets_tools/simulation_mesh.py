"""Construct metric simulation topology independently of visual seams and materials."""
import itertools

import numpy as np
from scipy.spatial import cKDTree


def combined(parts, weld=False):
    points, faces = [], []
    offset = 0
    for part in parts:
        points.append(part['vertices'])
        faces.append(part['faces'] + offset)
        offset += len(points[-1])
    p, f = np.concatenate(points), np.concatenate(faces)
    if weld:
        p, inverse = np.unique(p, axis=0, return_inverse=True)
        f = inverse.reshape(-1)[f]
    return p, f


def triangle_topology(p, f):
    if f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.min() < 0 or f.max() >= len(p):
        raise ValueError('invalid triangle indices')
    tri = p[f]
    crosses = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    areas = np.linalg.norm(crosses, axis=1)
    if (not np.isfinite(areas).all() or areas.min() <= 1e-16 or
            len(np.unique(np.sort(f, axis=1), axis=0)) != len(f)):
        raise ValueError('degenerate or duplicate simulation faces')
    directed = np.stack([f.ravel(), np.roll(f, -1, axis=1).ravel()], axis=1)
    edges, inverse, counts = np.unique(np.sort(directed, axis=1), axis=0,
                                       return_inverse=True, return_counts=True)
    winding = np.bincount(inverse.ravel(), weights=np.sign(directed[:, 1] - directed[:, 0]))
    if np.any(counts > 2) or np.any(winding[counts == 2]):
        raise ValueError('non-manifold or inconsistently wound simulation edges')
    # Corners at each material vertex must form a single fan, even at a boundary.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    order = np.argsort(inverse.ravel(), kind='stable')
    first = np.cumsum(counts) - counts
    left = order[first[counts == 2]]
    right = order[first[counts == 2] + 1]
    next_corner = np.roll(np.arange(f.size).reshape(-1, 3), -1, axis=1).ravel()
    rows = np.concatenate([left, next_corner[left]])
    cols = np.concatenate([next_corner[right], right])
    fans = coo_matrix((np.ones(len(rows), bool), (rows, cols)), shape=(f.size, f.size))
    if connected_components(fans, directed=False, return_labels=False) != len(np.unique(f)):
        raise ValueError('non-manifold simulation vertex')
    return crosses / areas[:, None], areas, edges[counts == 1]


def weld_render_seams(p, f):
    """Join matching boundary edges. Coincident interiors and folded faces stay independent."""
    edges = np.stack([f.ravel(), np.roll(f, -1, axis=1).ravel()], axis=1)
    _, ids, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    _, pos = np.unique(p, axis=0, return_inverse=True)
    pos = pos.reshape(-1)
    positions = pos[edges]
    _, key, incidence = np.unique(np.sort(positions, axis=1), axis=0, return_inverse=True, return_counts=True)
    singles = np.flatnonzero((counts[ids.ravel()] == 1) & (incidence[key.ravel()] == 2))
    groups = {}
    parent = np.arange(len(p))
    for i in singles:
        j = groups.setdefault(key.ravel()[i], i)
        if i == j or not np.array_equal(positions[i], positions[j, ::-1]):
            continue
        if pos[f[j // 3, (j % 3 + 2) % 3]] in pos[f[i // 3]]:
            continue  # Two copies of the same triangle.
        for a, b in zip(edges[i], edges[j, ::-1]):
            while parent[a] != a:
                a = parent[a]
            while parent[b] != b:
                b = parent[b]
            parent[b] = a
    while not np.array_equal(parent, parent[parent]):
        parent = parent[parent]
    if np.array_equal(parent, np.arange(len(p))):
        return p, f
    ids, inverse = np.unique(parent[f], return_inverse=True)
    return p[ids], inverse.reshape(-1, 3)


def select(parts, nodes):
    if nodes is None:
        return parts
    if not nodes or set(nodes) - {p['node'] for p in parts}:
        raise ValueError(f'unknown or empty simulation node selection: {nodes}')
    return [p for p in parts if p['node'] in nodes]


def paired_sheet(p, f, normals, areas, tolerance):
    """Collapse only reciprocal skins whose entire rim consists of narrow bridges."""
    centers = p[f].mean(axis=1)
    tree = cKDTree(centers)
    mate = np.full(len(f), -1, int)
    vertices = {}
    for i, candidates in enumerate(tree.query_ball_point(centers, tolerance)):
        for j in candidates:
            if np.dot(normals[i], normals[j]) > -.95:
                continue
            delta = p[f[i], None] - p[f[j]][None, :]
            distances = np.linalg.norm(delta, axis=2)
            order = distances.argmin(axis=1)
            if len(set(order)) != 3 or distances[np.arange(3), order].max() > tolerance:
                continue
            offsets = delta[np.arange(3), order]
            normal_gap = offsets @ normals[i]
            if np.min(abs(normal_gap)) < 1e-9 or np.max(np.linalg.norm(
                    offsets - normal_gap[:, None] * normals[i], axis=1)) > tolerance * .25:
                continue
            if mate[i] != -1:
                raise ValueError('ambiguous facing skins; select wall groups or supply a midsurface')
            mate[i] = j
            for a, b in zip(f[i], f[j][order]):
                if vertices.setdefault(a, b) != b:
                    raise ValueError('inconsistent skin pairing')
    paired = np.flatnonzero(mate >= 0)
    rim = f[mate < 0]
    if (not len(paired) or not len(rim) or not np.array_equal(mate[mate[paired]], paired)
            or areas[paired].sum() < .8 * areas.sum()):
        raise ValueError('insufficient reciprocal skin coverage or missing sidewalls')
    gaps = np.abs(((centers[paired] - centers[mate[paired]]) * normals[paired]).sum(axis=1))
    if np.percentile(gaps, 95) > 4 * np.percentile(gaps, 5):
        raise ValueError('inconsistent skin gap distribution; isolate walls of different thickness')
    if any(not any(vertices.get(a) == b for a, b in itertools.permutations(face, 2)) for face in rim):
        raise ValueError('unpaired faces do not form narrow sidewalls')
    # Pick one consistently oriented connected skin, independently for each wall.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    edges = f[paired][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(p), len(p)))
    _, labels = connected_components(graph, directed=False)
    skin, other = labels[f[paired, 0]], labels[f[mate[paired], 0]]
    if np.any(skin == other):
        raise ValueError('opposite skins must separate after removing sidewalls')
    chosen = f[paired[skin < other]]
    ids, inverse = np.unique(chosen, return_inverse=True)
    midpoint = (p[ids] + p[[vertices[i] for i in ids]]) / 2
    return midpoint, inverse.reshape(-1, 3)


def voxel_sheet(p, f, options):
    """Sample opposing ray crossings of one explicitly isolated wall on a metric grid."""
    import open3d as o3d
    axis = options['projection_axis']
    pitch = options['voxel_size_m']
    if axis not in (0, 1, 2) or not np.isfinite(pitch) or pitch <= 0:
        raise ValueError('invalid wall projection axis or voxel size')
    axes = [i for i in range(3) if i != axis]
    lo, hi = p.min(0), p.max(0)
    grid = [np.linspace(lo[i] + pitch / 2, hi[i] - pitch / 2,
                        max(2, int(np.ceil((hi[i] - lo[i]) / pitch)))) for i in axes]
    xy = np.meshgrid(*grid, indexing='ij')
    rays = np.zeros((xy[0].size, 6), np.float32)
    rays[:, axes] = np.column_stack([v.ravel() for v in xy])
    rays[:, axis], rays[:, axis + 3] = lo[axis] - pitch, 1
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(p.astype('f')), o3d.core.Tensor(f.astype('uint32')))
    hits = scene.list_intersections(o3d.core.Tensor(rays))
    splits, t = hits['ray_splits'].numpy(), hits['t_hit'].numpy()
    points = rays[:, :3].copy()
    mask = np.zeros(len(points), bool)
    for i, (a, b) in enumerate(zip(splits[:-1], splits[1:])):
        crossings = np.unique(np.round(t[a:b], 8))
        if not len(crossings):
            continue
        if len(crossings) != 2 or np.ptp(crossings) > options['max_skin_gap_m']:
            raise ValueError('voxel ray crosses ambiguous walls; isolate a wall or supply a midsurface')
        points[i, axis] += crossings.mean()
        mask[i] = True
    idx = np.arange(len(mask)).reshape(xy[0].shape)
    a,b,c,d = idx[:-1,:-1],idx[1:,:-1],idx[1:,1:],idx[:-1,1:]
    faces = np.concatenate([np.stack(tri, axis=-1).reshape(-1,3) for tri in ((a,b,c),(a,c,d))])
    kept = faces[mask[faces].all(1)]
    ids, inverse = np.unique(kept, return_inverse=True)
    return points[ids], inverse.reshape(-1, 3)


def surface(parts, options):
    if 'walls' in options:
        # Each isolated garment panel has its own pairing tolerance. Explicit
        # stitches refer to the assembled vertex indices in panel order.
        pieces = [surface(parts, wall) for wall in options['walls']]
        p, f = combined([{'vertices':v,'faces':tri} for v,tri in pieces])
        parent = np.arange(len(p))
        for a,b in options.get('stitches', []):
            if not (0 <= a < len(p) and 0 <= b < len(p)) or np.linalg.norm(p[a]-p[b]) > options['seam_tolerance_m']:
                raise ValueError('invalid stitch across panel boundary')
            while parent[a] != a:
                a = parent[a]
            while parent[b] != b:
                b = parent[b]
            parent[b] = a
        while not np.array_equal(parent, parent[parent]):
            parent = parent[parent]
        ids, remap = np.unique(parent[f], return_inverse=True)
        p, f = p[ids], remap.reshape(-1,3)
        triangle_topology(p, f)
        return p, f
    if 'points_m' in options:
        p, f = np.asarray(options['points_m'], float), np.asarray(options['triangles'], int)
    else:
        p, f = combined(select(parts, options.get('nodes')))
        if options.get('weld_seams', True):
            p, f = weld_render_seams(p, f)
    if 'face_indices' in options:
        selected = np.asarray(options['face_indices'])
        if selected.ndim != 1 or selected.dtype.kind not in 'iu' or np.any(selected < 0) or np.any(selected >= len(f)):
            raise ValueError('invalid surface face selection')
        ids, remap = np.unique(f[selected], return_inverse=True)
        p, f = p[ids], remap.reshape(-1,3)
    normals, areas, boundary = triangle_topology(p, f)
    mode = options.get('method', 'auto')
    if mode == 'auto' and len(boundary):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        edges = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        graph = coo_matrix((np.ones(len(edges), bool), edges.T), shape=(len(p), len(p)))
        _, components = connected_components(graph, directed=False)
        labels = components[f[:, 0]]
        if len(np.unique(labels)) > 1:
            pieces = []
            for label in np.unique(labels):
                ids, tris = np.unique(f[labels == label], return_inverse=True)
                local = {**options, 'points_m': p[ids], 'triangles': tris.reshape(-1, 3)}
                local.pop('face_indices', None)
                v, tri = surface([], local)
                pieces.append({'vertices': v, 'faces': tri})
            return combined(pieces)
    if mode == 'voxel':
        p, f = voxel_sheet(p, f, options)
    elif mode == 'paired' or (mode == 'auto' and not len(boundary)):
        try:
            p, f = paired_sheet(p, f, normals, areas, options['max_skin_gap_m'])
        except ValueError:
            if 'voxel_size_m' not in options or 'projection_axis' not in options:
                raise
            p, f = voxel_sheet(p, f, options)
    elif mode not in ('auto', 'midsurface', 'single_side'):
        raise ValueError(f'unknown surface construction method: {mode}')
    triangle_topology(p, f)
    return p, f


def volume(parts, options):
    """Tetrahedralize the voxel union of the selected watertight physical shells."""
    import open3d as o3d
    from scipy.ndimage import label
    from src.simulation_config.deformable_geometry import tetrahedral_volume
    selected = select(parts, options.get('nodes'))
    p, _ = combined(selected)
    pitch = options['cell_size_m']
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError('cell_size_m must be positive')
    lo = p.min(0)
    shape = np.maximum(1, np.ceil(np.ptp(p, axis=0) / pitch).astype(int))
    centers = (np.indices(shape).reshape(3, -1).T + .5) * pitch + lo
    occupied = np.zeros(len(centers), bool)
    for node in sorted({part['node'] for part in selected}):
        v, faces = combined(select(selected, [node]), weld=True)
        _, _, boundary = triangle_topology(v, faces)
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(faces))
        if len(boundary) or not mesh.is_watertight() or len(mesh.cluster_connected_triangles()[1]) != 1:
            raise ValueError(f'{node}: physical shell must be closed, connected and free of self-intersections')
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        occupied |= scene.compute_occupancy(o3d.core.Tensor(centers.astype('f')), nsamples=3).numpy() > .5
    if label(occupied.reshape(shape))[1] != 1:
        raise ValueError('volume must have one face-connected interior at cell_size_m')
    cells = np.argwhere(occupied.reshape(shape))
    patterns = [np.vstack([np.zeros(3), np.cumsum(np.eye(3)[list(axes)], axis=0)])
                for axes in itertools.permutations(range(3))]
    corners = (cells[:, None, None, :] + np.asarray(patterns, int)).reshape(-1, 3)
    nodes, indices = np.unique(corners, axis=0, return_inverse=True)
    v, t = nodes * pitch + lo, indices.reshape(-1, 4)
    flip = np.linalg.det(v[t[:, 1:]] - v[t[:, :1]]) < 0
    t[flip] = t[flip][:, [1, 0, 2, 3]]
    tetrahedral_volume(v, t)
    return v, t


def ordered_line(segments):
    neighbors = {}
    for a, b in segments:
        a, b = tuple(a), tuple(b)
        if a == b or b in neighbors.get(a, ()):
            raise ValueError('duplicate or zero-length marked cable segment')
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
    ends = [p for p, ns in neighbors.items() if len(ns) == 1]
    if len(ends) != 2 or any(len(ns) > 2 for ns in neighbors.values()):
        raise ValueError('marked cable must be open and unbranched')
    line = [ends[0]]
    previous = None
    while True:
        next_points = [p for p in neighbors[line[-1]] if p != previous]
        if not next_points:
            break
        previous = line[-1]
        line.append(next_points[0])
    if len(line) != len(neighbors):
        raise ValueError('disconnected marked cable')
    return np.asarray(line)


def centerline(parts, options):
    p = np.asarray(options['centerline_m'], float)
    diameter = options['diameter_m']
    if (p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or len(np.unique(p, axis=0)) != len(p)
            or not np.isfinite(p).all() or np.linalg.norm(np.diff(p, axis=0), axis=1).min() <= 1e-8
            or not np.isfinite(diameter) or diameter <= 0):
        raise ValueError('cable requires one ordered open metric centerline and a positive diameter')
    v, _ = combined(parts)
    if cKDTree(v).query(p[[0, -1]])[0].max() > diameter:
        raise ValueError('centerline endpoints do not meet the visual cable')
    return p, diameter
