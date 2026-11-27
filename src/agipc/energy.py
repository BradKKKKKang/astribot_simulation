"""Double precision incremental potential, gradient and Gauss–Newton proxy."""

import cupy as cp
from cupyx.scipy import sparse


def dot(a, b):
    return (a * b).sum(-1)


def length(v):
    return cp.sqrt(cp.maximum(dot(v, v), 1e-30))


class ClothEnergy:
    def __init__(self, model, faces):
        self.faces = cp.asarray(faces, dtype="i")
        inv = cp.asarray(model.tri_poses.numpy(), dtype="d")
        self.gradN = cp.concatenate((-inv.sum(1, keepdims=True), inv), axis=1)
        area = cp.asarray(model.tri_areas.numpy(), dtype="d")
        mat = cp.asarray(model.tri_materials.numpy(), dtype="d")
        self.membrane = area[:, None] * cp.stack(
            (2 * mat[:, 0], 2 * mat[:, 0], 4 * mat[:, 0], mat[:, 1]), axis=1
        )
        indices = model.edge_indices.numpy().reshape(-1, 4)
        valid = (indices >= 0).all(1)
        self.hinges = cp.asarray(indices[valid], dtype="i")
        self.bend = cp.asarray(
            (
                model.edge_bending_properties.numpy()[valid, 0]
                * model.edge_rest_length.numpy()[valid]
            ),
            dtype="d",
        )
        self.angle = cp.asarray(model.edge_rest_angle.numpy()[valid], dtype="d")
        self.mass = cp.asarray(model.particle_mass.numpy(), dtype="d")
        self.n = len(self.mass)

    def elastic(self, x, jacobian):
        F = x[self.faces].transpose(0, 2, 1) @ self.gradN
        u, v = F[:, :, 0], F[:, :, 1]
        strain = cp.stack(((dot(u, u) - 1) * 0.5, (dot(v, v) - 1) * 0.5, dot(u, v) * 0.5), 1)
        residual = cp.column_stack((strain, strain[:, 0] + strain[:, 1]))
        energy = 0.5 * cp.sum(self.membrane * residual**2)
        blocks = []
        if jacobian:
            gu, gv = self.gradN[:, :, 0, None], self.gradN[:, :, 1, None]
            du, dv = u[:, None, :] * gu, v[:, None, :] * gv
            for j, der in enumerate(
                (du, dv, 0.5 * (u[:, None, :] * gv + v[:, None, :] * gu), du + dv)
            ):
                blocks.append(
                    (self.faces, der, self.membrane[:, j] * residual[:, j], self.membrane[:, j])
                )
        if len(self.hinges):
            a, b, c, d = x[self.hinges].transpose(1, 0, 2)
            e = d - c
            el = length(e)
            n1, n2 = cp.cross(c - a, d - a), cp.cross(d - b, c - b)
            l1, l2 = length(n1), length(n2)
            n1, n2 = n1 / l1[:, None], n2 / l2[:, None]
            angle = cp.arctan2(dot(cp.cross(n1, n2), e) / el, dot(n1, n2))
            diff = (angle - self.angle + cp.pi) % (2 * cp.pi) - cp.pi
            energy += 0.5 * cp.sum(self.bend * diff**2)
            if jacobian:
                ga, gb = -n1 * (el / l1)[:, None], -n2 * (el / l2)[:, None]
                gc = ga * (dot(a - d, e) / el**2)[:, None] + gb * (dot(b - d, e) / el**2)[:, None]
                blocks.append(
                    (
                        self.hinges,
                        cp.stack((ga, gb, gc, -ga - gb - gc), 1),
                        self.bend * diff,
                        self.bend,
                    )
                )
        return energy, blocks, strain

    def assemble(self, x, predicted, dt, contact, dhat, stiffness, friction, jacobian=True):
        free = x[: self.n]
        E, blocks, strain = self.elastic(free, jacobian)
        ids, w, n, d = contact.active(x, dhat)
        if len(d):
            if bool((d <= 1e-12).any()):
                if jacobian:
                    raise ArithmeticError("Interpenetrating or coincident IPC contact primitives")
                return cp.inf
            h = d - dhat
            log = cp.log(d / dhat)
            E -= stiffness * cp.sum(h * h * log)
            if jacobian:
                bp = -stiffness * (2 * h * log + h * h / d)
                bpp = -stiffness * (2 * log + 4 * h / d - (h / d) ** 2)
                blocks.append((ids, w[:, :, None] * n[:, None, :], bp, bpp))
        if friction is not None:
            fid, fw, normal, force, old, eps = friction
            delta = (fw[:, :, None] * (x[fid] - old)).sum(1)
            tang = delta - normal * dot(normal, delta)[:, None]
            norm = cp.sqrt(dot(tang, tang) + eps**2)
            E += cp.sum(force * (norm - eps))
            if jacobian:
                slip = length(tang)
                ref = cp.eye(3)[cp.argmin(cp.abs(normal), axis=1)]
                transverse = cp.cross(normal, ref)
                transverse /= length(transverse)[:, None]
                parallel = cp.where((slip > 1e-12)[:, None], tang / slip[:, None], transverse)
                across = cp.cross(normal, parallel)
                blocks.append(
                    (
                        fid,
                        fw[:, :, None] * parallel[:, None, :],
                        force * dot(tang, parallel) / norm,
                        force * eps**2 / norm**3,
                    )
                )
                blocks.append(
                    (
                        fid,
                        fw[:, :, None] * across[:, None, :],
                        force * dot(tang, across) / norm,
                        force / norm,
                    )
                )
        m = self.mass / dt**2
        diff = free - predicted
        E += 0.5 * cp.sum(m[:, None] * diff**2)
        if not jacobian:
            return E
        g = (m[:, None] * diff).ravel()
        jac, coeff, curvature = [], [], []
        for vertices, derivative, first, second in blocks:
            # Prescribed rigid vertices enter the residual but contribute no
            # unknowns. Zero their Jacobian columns before sparse assembly.
            if len(vertices) and vertices is not self.faces and vertices is not self.hinges:
                free_columns = vertices < self.n
                derivative = derivative * free_columns[:, :, None]
                vertices = cp.minimum(vertices, self.n - 1)
            cols = (3 * vertices[:, :, None] + cp.arange(3, dtype="i")).reshape(len(vertices), -1)
            row_ptr = cp.arange(len(cols) + 1, dtype="i") * cols.shape[1]
            J = sparse.csr_matrix(
                (derivative.ravel(), cols.ravel(), row_ptr), shape=(len(cols), 3 * self.n)
            )
            jac.append(J)
            coeff.append(first)
            curvature.append(second)
        J = sparse.vstack(jac, format="csr")
        g += J.T @ cp.concatenate(coeff)
        weighted = J.multiply(cp.concatenate(curvature)[:, None]).tocsr()
        H = (J.T.tocsr() @ weighted + sparse.diags(cp.repeat(m, 3), format="csr")).tocsr()
        return E, g, H, strain


def lagged_friction(contact, x, old, dhat, stiffness, mu, dt):
    ids, w, n, d = contact.active(x, dhat)
    if not len(d) or mu == 0:
        return None
    if bool((d <= 1e-12).any()):
        raise ArithmeticError("IPC friction requires positive separation")
    h = d - dhat
    force = mu * stiffness * (2 * h * cp.log(d / dhat) + h * h / d)
    return ids, w, n, force, old[ids], max(dt * 1e-3, 1e-9)
