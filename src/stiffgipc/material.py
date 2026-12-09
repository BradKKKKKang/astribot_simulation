"""Native inputs for the dry towel and its finite tabletop contact pairs."""

import fcntl
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import gettempdir

import numpy as np

from src.simulation_config.deformable_geometry import validate_stiffgipc_profile


@contextmanager
def mesh_load_lock():
    # v0.8.5.5 stages OBJ files by load index in a shared temporary directory.
    lock_path = Path(gettempdir()) / f"astribot-stiffgipc-mesh-{os.getuid()}.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def configure_native_runtime():
    """Enable validated StiffGIPC 0.8.5.5 GPU kernel defaults unless explicitly overridden."""
    os.environ.setdefault("STIFF_MAS_FUSE", "1")
    os.environ.setdefault("STIFF_PCG_CHECK_K", "16")


def native_material(profile, material):
    validate_stiffgipc_profile(profile)
    return dict(
        dt=profile["dt"],
        cloth_young_modulus=profile["cloth_young_modulus"],
        bend_young_modulus=profile["bend_young_modulus"],
        poisson_rate=profile["poisson_rate"],
        strain_rate=profile["strain_rate"],
        absolute_dhat=profile["absolute_dhat"],
        newton_tol=profile["newton_tol"],
        newton_velocity_tol=profile["newton_velocity_tol"],
        pcg_tol=profile["pcg_tol"],
        energy_rel_tol=profile["energy_rel_tol"],
        semi_implicit_enabled=profile["semi_implicit_enabled"],
        semi_implicit_min_iter=profile["semi_implicit_min_iter"],
        semi_implicit_beta_tol=profile["semi_implicit_beta_tol"],
        friction_anchor=profile["friction_anchor"],
        absolute_epsv=profile["absolute_epsv"],
        cloth_thickness=material["thickness_m"],
        cloth_density=material["areal_density_kg_m2"] / material["thickness_m"],
        friction_rate=profile["cloth_cloth_mu"],
        gd_friction_rate=profile["cloth_table_mu"],
    )


def opposing_body_mu(pair_mu, cloth_mu):
    # StiffGIPC combines the two vertex materials by geometric mean.
    return pair_mu**2 / cloth_mu


def load_table(engine, center, half_extents, profile, rotation=None):
    # Subdivide long faces so a single table triangle does not overlap the
    # broad-phase boxes of nearly every triangle in the towel.
    cells = np.maximum(1, np.ceil(2 * half_extents / 0.08).astype(int))
    vertices, faces, indices = [], [], {}

    def index(grid):
        key = tuple(grid)
        if key not in indices:
            indices[key] = len(vertices)
            local = (2 * grid / cells - 1) * half_extents
            vertices.append(center + (local if rotation is None else rotation @ local))
        return indices[key]

    for normal in range(3):
        u, v = (normal + 1) % 3, (normal + 2) % 3
        for side in (0, 1):
            grid = np.zeros(3, dtype=int)
            grid[normal] = side * cells[normal]
            for i in range(cells[u]):
                for j in range(cells[v]):
                    quad = []
                    for a, b in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                        grid[u], grid[v] = a, b
                        quad.append(index(grid))
                    if not side:
                        quad.reverse()
                    faces.extend(([quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]))
    idx = engine.abd_body_count
    engine.load_mesh_from_data(
        np.asarray(vertices),
        np.asarray(faces),
        dimensions=2,
        body_type="ABD",
        boundary_type="Fixed",
    )
    engine.set_body_friction(
        idx, opposing_body_mu(profile["cloth_table_mu"], profile["cloth_cloth_mu"])
    )
    engine.add_ground_collision_skip(idx)
    return idx
