"""Galerkin restriction, rank-aware affine enrichment and fine-space correction."""

import cupy as cp
import numpy as np
from cupyx.scipy import sparse
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee

# One CUDA warp owns one 32-node group. Each lane starts with its local
# adjacency mask and propagates reachability through warp shuffles.
_COMPONENTS = cp.RawKernel(
    r"""
extern "C" __global__ void components(unsigned *masks, int *labels, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned lane = threadIdx.x & 31u;
    unsigned reach = (i < n ? masks[i] : 0u) | (1u << lane);
    for (int stage = 0; stage < 5; ++stage) {
        unsigned snapshot = reach, merged = reach;
        for (int j = 0; j < 32; ++j) {
            unsigned peer = __shfl_sync(0xffffffffu, snapshot, j);
            if (snapshot & (1u << j)) merged |= peer;
        }
        reach = merged;
    }
    if (i < n) labels[i] = (i & ~31) + __ffs(reach) - 1;
}""",
    "components",
)


def locality_order(faces, n):
    a, b = faces.ravel(), np.roll(faces, 1, axis=1).ravel()
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)).tocsr()
    order = reverse_cuthill_mckee(graph + graph.T, symmetric_mode=True)
    return cp.asarray(np.argsort(order).astype("i"))


def prolongation(rest, faces, protected, order):
    n = len(rest)
    # No path around a protected triangle can merge its active vertices.
    locked = cp.zeros(n, dtype=bool)
    locked[faces[protected].ravel()] = True
    a, b = faces.ravel(), cp.roll(faces, 1, axis=1).ravel()
    keep = ~(locked[a] | locked[b])
    a, b = order[a[keep]], order[b[keep]]
    mapping, size = order, n
    for _ in range(8):
        same = (a >> 5) == (b >> 5)
        u, v = a[same], b[same]
        masks = cp.zeros(size, dtype="I")
        cp.bitwise_or.at(masks, u, cp.uint32(1) << (v.astype("I") & 31))
        cp.bitwise_or.at(masks, v, cp.uint32(1) << (u.astype("I") & 31))
        labels = cp.empty(size, dtype="i")
        _COMPONENTS(((size + 127) // 128,), (128,), (masks, labels, np.int32(size)))
        unique, compact = cp.unique(labels, return_inverse=True)
        if len(unique) == size:
            break
        compact = compact.astype("i")
        mapping = compact[mapping]
        a, b = compact[a], compact[b]
        diff = a != b
        a, b = a[diff], b[diff]
        size = len(unique)
        if not len(a):
            break
    count = cp.bincount(mapping, minlength=size)
    mean = cp.stack(
        [cp.bincount(mapping, weights=r, minlength=size) / count for r in rest.T], axis=1
    )
    local = rest - mean[mapping]
    big = cp.flatnonzero(count > 32)
    rank = cp.zeros(size, dtype="i")
    axes = cp.zeros((size, 3, 3), dtype="d")
    if len(big):
        covariance = cp.stack(
            [
                cp.bincount(mapping, weights=local[:, i] * local[:, j], minlength=size)
                for i in range(3)
                for j in range(3)
            ],
            axis=1,
        ).reshape(-1, 3, 3)
        eig, vec = cp.linalg.eigh(covariance[big])
        eig, vec = eig[:, ::-1], vec[:, :, ::-1]
        rank[big] = (eig > cp.maximum(eig[:, :1] * 1e-10, 1e-24)).sum(1)
        axes[big] = vec / cp.sqrt(cp.maximum(eig[:, None, :] / count[big, None, None], 1e-24))
    blocks = rank + 1
    offset = cp.cumsum(blocks) - blocks
    rows = cp.arange(n * 3, dtype="i").reshape(n, 3)
    xyz = cp.arange(3, dtype="i")
    rr, cc, vv = [rows.ravel()], [(offset[mapping, None] * 3 + xyz).ravel()], [cp.ones(n * 3)]
    for k in range(3):
        mask = rank[mapping] > k
        c = mapping[mask]
        weight = (local[mask] * axes[c, :, k]).sum(1)
        rr.append(rows[mask].ravel())
        cc.append(((offset[c, None] + k + 1) * 3 + xyz).ravel())
        vv.append(cp.repeat(weight, 3))
    return sparse.csr_matrix(
        (cp.concatenate(vv), (cp.concatenate(rr), cp.concatenate(cc))),
        shape=(n * 3, int(blocks.sum()) * 3),
    )


def block_preconditioner(A):
    # Three Cartesian components form a block for each translation or affine column.
    entries = A.tocoo()
    keep = entries.row // 3 == entries.col // 3
    row, col = entries.row[keep], entries.col[keep]
    blocks = cp.zeros((A.shape[0] // 3, 3, 3), dtype="d")
    blocks[row // 3, row % 3, col % 3] = entries.data[keep]
    u, v, w = blocks[:, 0], blocks[:, 1], blocks[:, 2]
    adj = cp.stack((cp.cross(v, w), cp.cross(w, u), cp.cross(u, v)), axis=2)
    det = (u * adj[:, :, 0]).sum(1)
    if bool((det <= 0).any()):
        raise ArithmeticError("IPC preconditioner has a singular block")
    return adj / det[:, None, None]


def pcg(A, b, x, iterations, tol):
    r = b - A @ x
    scale = float(cp.linalg.norm(b))
    if float(cp.linalg.norm(r)) <= max(tol * scale, 1e-16):
        return x
    inverse = block_preconditioner(A)
    z = (inverse @ r.reshape(-1, 3, 1)).ravel()
    p, rz = z.copy(), r @ z
    for _ in range(iterations):
        ap = A @ p
        denom = p @ ap
        if float(denom) <= 0:
            raise ArithmeticError("IPC search matrix lost positive definiteness")
        alpha = rz / denom
        x = x + alpha * p
        r = r - alpha * ap
        if float(cp.linalg.norm(r)) <= max(tol * scale, 1e-16):
            break
        z = (inverse @ r.reshape(-1, 3, 1)).ravel()
        new = r @ z
        p = z + (new / rz) * p
        rz = new
    return x


def direction(H, g, P):
    PT = P.T.tocsr()
    coarse_h = (PT @ (H @ P)).tocsr()
    rhs = -(PT @ g)
    coarse = pcg(coarse_h, rhs, cp.zeros_like(rhs), 256, 1e-3)
    return pcg(H, -g, P @ coarse, 10, 1e-3).reshape(-1, 3)
