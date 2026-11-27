"""Fine-mesh swept BVHs and point/triangle and edge/edge IPC stencils on CUDA."""

import cupy as cp
import warp as wp


@wp.func
def dot_segment(p: wp.vec3d, e: wp.vec3d):
    return wp.clamp(
        wp.dot(p, e) / wp.max(wp.dot(e, e), wp.float64(1e-30)), wp.float64(0), wp.float64(1)
    )


@wp.func
def weights(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d, edge: int):
    zero = wp.float64(0)
    one = wp.float64(1)
    if edge == 1:
        u, v, w = b - a, d - c, a - c
        aa, bb, cc = wp.dot(u, u), wp.dot(u, v), wp.dot(v, v)
        dd, ee = wp.dot(u, w), wp.dot(v, w)
        den = aa * cc - bb * bb
        s = wp.float64(0)
        if den > wp.float64(1e-14) * aa * cc:
            s = wp.clamp((bb * ee - cc * dd) / den, zero, one)
        t = wp.clamp((bb * s + ee) / wp.max(cc, wp.float64(1e-30)), zero, one)
        s = wp.clamp((bb * t - dd) / wp.max(aa, wp.float64(1e-30)), zero, one)
        return wp.vec4d(one - s, s, t - one, -t)
    u, v = c - b, d - b
    normal = wp.cross(u, v)
    den = wp.max(wp.dot(normal, normal), wp.float64(1e-30))
    s = wp.dot(wp.cross(a - b, v), normal) / den
    t = wp.dot(wp.cross(u, a - b), normal) / den
    if s >= zero and t >= zero and s + t <= one:
        return wp.vec4d(one, s + t - one, -s, -t)
    s0, s1, s2 = dot_segment(a - b, u), dot_segment(a - c, d - c), dot_segment(a - d, b - d)
    d0 = wp.length_sq(a - b - s0 * u)
    d1 = wp.length_sq(a - c - s1 * (d - c))
    d2 = wp.length_sq(a - d - s2 * (b - d))
    if d0 <= d1 and d0 <= d2:
        return wp.vec4d(one, s0 - one, -s0, zero)
    if d1 <= d2:
        return wp.vec4d(one, zero, s1 - one, -s1)
    return wp.vec4d(one, -s2, zero, s2 - one)


@wp.kernel
def query(
    tree: wp.uint64,
    lo: wp.array[wp.vec3],
    hi: wp.array[wp.vec3],
    edges: wp.array[wp.vec2i],
    faces: wp.array[wp.vec3i],
    ncloth: int,
    worlds: wp.array[int],
    surface_ids: wp.array[int],
    self_contact: bool,
    edge: int,
    out: wp.array[wp.vec4i],
    kinds: wp.array[int],
    count: wp.array[int],
    capacity: int,
):
    i = wp.tid()
    if edge == 0 and surface_ids[i] == -2:
        return
    if edge == 1 and edges[i][0] >= ncloth:
        return
    it = wp.bvh_query_aabb(tree, lo[i], hi[i])
    j = int(0)
    while wp.bvh_query_next(it, j):
        ids = wp.vec4i()
        if edge == 0:
            f = faces[j]
            if i == f[0] or i == f[1] or i == f[2]:
                continue
            ids = wp.vec4i(i, f[0], f[1], f[2])
        else:
            if j <= i:
                continue
            a, b = edges[i], edges[j]
            if a[0] == b[0] or a[0] == b[1] or a[1] == b[0] or a[1] == b[1]:
                continue
            ids = wp.vec4i(a[0], a[1], b[0], b[1])
        k = 1
        if edge == 1:
            k = 2
        if ids[0] >= ncloth and ids[k] >= ncloth:
            continue
        if not self_contact and surface_ids[ids[0]] == surface_ids[ids[k]]:
            continue
        w0, w1 = worlds[ids[0]], worlds[ids[k]]
        if w0 >= 0 and w1 >= 0 and w0 != w1:
            continue
        t = wp.atomic_add(count, 0, 1)
        if t < capacity:
            out[t] = ids
            kinds[t] = edge


@wp.kernel
def distance(
    ids: wp.array[wp.vec4i],
    kinds: wp.array[int],
    x: wp.array[wp.vec3d],
    w: wp.array[wp.vec4d],
    normal: wp.array[wp.vec3d],
    dist: wp.array[wp.float64],
):
    i = wp.tid()
    v = ids[i]
    a, b, c, d = x[v[0]], x[v[1]], x[v[2]], x[v[3]]
    h = weights(a, b, c, d, kinds[i])
    gap = h[0] * (a - d) + h[1] * (b - d) + h[2] * (c - d)
    norm = wp.length(gap)
    w[i] = h
    normal[i] = gap / wp.max(norm, wp.float64(1.0e-30))
    dist[i] = norm


@wp.kernel
def ccd(
    ids: wp.array[wp.vec4i],
    kinds: wp.array[int],
    x: wp.array[wp.vec3d],
    dx: wp.array[wp.vec3d],
    thickness: wp.float64,
    result: wp.array[wp.float64],
):
    i = wp.tid()
    v = ids[i]
    a, b, c, d = x[v[0]], x[v[1]], x[v[2]], x[v[3]]
    vd = dx[v[3]]
    # Remove common translation for the relative-speed bound.
    u, vb, vc = dx[v[0]] - vd, dx[v[1]] - vd, dx[v[2]] - vd
    if kinds[i] == 1:
        speed = wp.max(wp.length(u), wp.length(vb)) + wp.length(vc)
    else:
        speed = wp.length(u) + wp.max(wp.length(vb), wp.length(vc))
    alpha = wp.float64(0)
    if speed < wp.float64(1e-16):
        return
    for j in range(48):
        aa, bb, cc = a + alpha * u, b + alpha * vb, c + alpha * vc
        h = weights(aa, bb, cc, d, kinds[i])
        gap = wp.length(h[0] * (aa - d) + h[1] * (bb - d) + h[2] * (cc - d)) - thickness
        if gap <= wp.float64(1e-15):
            break
        safe = gap / speed
        if alpha + safe >= wp.float64(1):
            return
        alpha += wp.float64(0.9) * safe
    wp.atomic_min(result, 0, alpha)


def array(a, dtype):
    return wp.from_dlpack(a, dtype=dtype)


class SurfaceContact:
    def __init__(self, faces, edges, worlds, ncloth, device, self_contact=True, planes=()):
        self.faces, self.edges = cp.asarray(faces, dtype="i"), cp.asarray(edges, dtype="i")
        self.worlds = array(cp.asarray(worlds, dtype="i"), wp.int32)
        self.ncloth, self.device = ncloth, device
        self.self_contact = self_contact
        import numpy as np
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        cloth_edges = edges[(edges < ncloth).all(1)]
        graph = coo_matrix((np.ones(len(cloth_edges)), cloth_edges.T), shape=(ncloth, ncloth))
        _, labels = connected_components(graph, directed=False)
        components = np.full(len(worlds), -1, dtype="i")
        components[:ncloth] = labels
        self.planes = []
        for anchor_ids in planes:
            a = np.asarray(anchor_ids, dtype="i")
            components[a] = -2
            w = worlds[a[0]]
            cloth = np.flatnonzero((worlds[:ncloth] == w) | (worlds[:ncloth] < 0) | (w < 0))
            if len(cloth):
                self.planes.append((cp.asarray(a), cp.asarray(cloth, dtype="i")))
        self.surface_ids = array(cp.asarray(components), wp.int32)
        self.capacity = max(4096, 8 * ncloth)
        self.trees = {}

    def candidates(self, x, y, margin):
        # BVH boxes are float32; exact distances and advancement use float64.
        eps = margin + 2e-6 * float(cp.maximum(cp.abs(x).max(), 1))
        low, high = cp.minimum(x, y), cp.maximum(x, y)
        bounds = {}
        for name, idx in (("edge", self.edges), ("face", self.faces)):
            lo = (low[idx].min(1) - eps).astype("f")
            hi = (high[idx].max(1) + eps).astype("f")
            if name not in self.trees:
                self.trees[name] = wp.Bvh(array(lo, wp.vec3), array(hi, wp.vec3))
            else:
                tree = self.trees[name]
                wp.copy(tree.lowers, array(lo, wp.vec3))
                wp.copy(tree.uppers, array(hi, wp.vec3))
                tree.refit()
            bounds[name] = (lo, hi)
        while True:
            count = wp.zeros(1, dtype=int, device=self.device)
            ids = wp.empty(self.capacity, dtype=wp.vec4i, device=self.device)
            kinds = wp.empty(self.capacity, dtype=int, device=self.device)
            for name, lo, hi, edge in (
                ("face", low.astype("f"), high.astype("f"), 0),
                ("edge", *bounds["edge"], 1),
            ):
                wp.launch(
                    query,
                    len(lo),
                    [
                        self.trees[name].id,
                        array(lo, wp.vec3),
                        array(hi, wp.vec3),
                        array(self.edges, wp.vec2i),
                        array(self.faces, wp.vec3i),
                        self.ncloth,
                        self.worlds,
                        self.surface_ids,
                        self.self_contact,
                        edge,
                        ids,
                        kinds,
                        count,
                        self.capacity,
                    ],
                    device=self.device,
                )
            n = int(count.numpy()[0])
            if n <= self.capacity:
                return ids[:n], kinds[:n]
            self.capacity = n + n // 4

    def active(self, x, threshold):
        ids, kinds = self.candidates(x, x, threshold)
        n = len(ids)
        if n:
            w = wp.empty(n, dtype=wp.vec4d, device=self.device)
            normals = wp.empty(n, dtype=wp.vec3d, device=self.device)
            d = wp.empty(n, dtype=wp.float64, device=self.device)
            wp.launch(
                distance, n, [ids, kinds, array(x, wp.vec3d), w, normals, d], device=self.device
            )
            values = [cp.asarray(a) for a in (ids, w, normals, d)]
            keep = values[-1] < threshold
            active = [a[keep] for a in values]
        else:
            active = [
                cp.empty((0, 4), "i"),
                cp.empty((0, 4), "d"),
                cp.empty((0, 3), "d"),
                cp.empty(0, "d"),
            ]
        for anchors, cloth in self.planes:
            origin, xaxis, yaxis = x[anchors]
            u, v = xaxis - origin, yaxis - origin
            normal = cp.cross(u, v)
            normal /= cp.linalg.norm(normal)
            rel = x[cloth] - origin
            gap = rel @ normal
            near = gap < threshold
            node = cloth[near]
            # A rigid transformation preserves the two orthonormal anchor axes.
            b, c = rel[near] @ u, rel[near] @ v
            plane = (
                cp.column_stack((node, cp.broadcast_to(anchors, (len(node), 3)))),
                cp.column_stack((cp.ones_like(b), b + c - 1, -b, -c)),
                cp.broadcast_to(normal, (len(node), 3)),
                gap[near],
            )
            active = [cp.concatenate((a, p)) for a, p in zip(active, plane)]
        return tuple(active)

    def stepsize(self, x, dx, thickness):
        ids, kinds = self.candidates(x, x + dx, thickness)
        result = cp.ones(1, dtype="d")
        if len(ids):
            wp.launch(
                ccd,
                len(ids),
                [
                    ids,
                    kinds,
                    array(x, wp.vec3d),
                    array(dx, wp.vec3d),
                    thickness,
                    array(result, wp.float64),
                ],
                device=self.device,
            )
        for anchors, cloth in self.planes:
            o, u, v = x[anchors]
            do, du, dv = dx[anchors]
            u, v, du, dv = u - o, v - o, du - do, dv - do
            rel, vel = x[cloth] - o, dx[cloth] - do
            n0, n1, n2 = cp.cross(u, v), cp.cross(du, v) + cp.cross(u, dv), cp.cross(du, dv)
            a0 = rel @ n0
            a1 = rel @ n1 + vel @ n0
            a2 = rel @ n2 + vel @ n1
            a3 = vel @ n2
            # This cubic signed volume vanishes at a point/plane crossing.
            # Bound its downward rate on [0,1] for conservative advancement.
            clearance = a0 - thickness * (
                cp.linalg.norm(n0) + cp.linalg.norm(n1) + cp.linalg.norm(n2)
            )
            rate = cp.maximum(-a1, 0) + 2 * cp.maximum(-a2, 0) + 3 * cp.maximum(-a3, 0)
            bound = cp.where(rate > 1e-20, clearance / cp.maximum(rate, 1e-20), 1.0)
            result = cp.minimum(result, cp.clip(bound, 0.0, 1.0).min())
        alpha = float(result[0])
        return 0.9 * alpha if alpha < 1 else 1.0
