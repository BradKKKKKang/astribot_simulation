"""GPU-focused regressions for sparse affine projection and moving surface contact."""

import numpy as np
import pytest


@pytest.fixture(scope="module")
def gpu():
    cp = pytest.importorskip("cupy")
    wp = pytest.importorskip("warp")
    if not wp.is_cuda_available():
        pytest.skip("requires CUDA")
    return cp, wp.get_device("cuda:0")


def test_flat_affine_group_preserves_rotation(gpu):
    cp, _ = gpu
    from src.agipc.coarsen import locality_order, prolongation

    x, y = np.meshgrid(np.arange(9.0), np.arange(9.0))
    rest = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    i = np.arange(81).reshape(9, 9)[:-1, :-1].ravel()
    faces = np.vstack((np.stack((i, i + 1, i + 9), 1), np.stack((i + 1, i + 10, i + 9), 1))).astype(
        "i"
    )
    P = (
        prolongation(
            cp.asarray(rest),
            cp.asarray(faces),
            cp.zeros(len(faces), dtype=bool),
            locality_order(faces, len(rest)),
        )
        .get()
        .toarray()
    )
    assert P.shape == (243, 9)
    motion = np.cross(rest, [0.3, -0.1, 0.6]).ravel()
    np.testing.assert_allclose(P @ np.linalg.lstsq(P, motion, rcond=None)[0], motion, atol=1e-12)


def test_swept_point_triangle_and_edge_edge(gpu):
    cp, device = gpu
    from src.agipc.contact import SurfaceContact

    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype="i")
    edges = np.array([[0, 1], [1, 2], [0, 2], [3, 4], [4, 5], [3, 5]], dtype="i")
    geom = SurfaceContact(faces, edges, np.zeros(6, dtype="i"), 3, device)
    for corners in [
        ([0.0, 0.0, 0.2], [0.08, 0, 0.2], [0, 0.08, 0.2]),
        ([-1.0, -0.04, 0.2], [1.0, -0.04, 0.2], [1.0, 0.04, 0.2]),
    ]:
        x = cp.asarray([*corners, [-0.2, -0.5, 0], [0.2, -0.5, 0], [0, 0.5, 0]], dtype="d")
        displacement = cp.zeros_like(x)
        displacement[:3, 2] = -0.4
        alpha = geom.stepsize(x, displacement, 0.0)
        assert 0.4 < alpha < 0.5
        ids, w, normal, d = geom.active(x + 0.49 * displacement, 0.01)
        assert len(ids) and np.isclose(float(d.min()), 0.004)
        np.testing.assert_allclose(w.get().sum(1), 0, atol=1e-12)
        np.testing.assert_allclose(cp.linalg.norm(normal, axis=1).get(), 1, atol=1e-12)


def test_newton_state_and_reset(gpu):
    cp, device = gpu
    import newton
    import warp as wp
    from src.agipc.solver import SolverAGIPC

    builder = newton.ModelBuilder()
    builder.add_cloth_grid(
        pos=wp.vec3(0, 0, 0.25),
        rot=wp.quat_identity(),
        vel=wp.vec3(0),
        dim_x=9,
        dim_y=9,
        cell_x=0.02,
        cell_y=0.02,
        mass=0.01,
        tri_ke=500,
        tri_ka=500,
        edge_ke=0.01,
    )
    model = builder.finalize(device=device)
    solver = SolverAGIPC(model)
    a, b = model.state(), model.state()
    x0 = a.particle_q.numpy()
    solver.step(a, b, None, None, 0.0025)
    assert solver.last_stats["converged"]
    assert solver.last_stats["coarse_dofs"] < solver.last_stats["fine_dofs"]
    np.testing.assert_allclose(b.particle_q.numpy()[:, 2] - x0[:, 2], -9.81 * 0.0025**2, atol=1e-7)
    preserved = solver.last_cloth.copy()
    mask = wp.zeros(model.world_count + 1, dtype=wp.bool, device=device)
    solver.reset(a, world_mask=mask)
    np.testing.assert_array_equal(solver.last_cloth.get(), preserved.get())
    solver.reset(a)
    solver.step(a, b, None, None, 0.0025)
    np.testing.assert_allclose(b.particle_q.numpy()[:, 2] - x0[:, 2], -9.81 * 0.0025**2, atol=1e-7)


def test_project_navy_towel_dispatch():
    pytest.importorskip("isaaclab_newton")
    from src.simulation_config.asset_catalog import catalog, select_asset, USD_ROOT
    from src.simulation_config.physics_preset import physics_config

    if not (USD_ROOT / "manifest.json").is_file():
        pytest.skip("requires published navy towel USD")
    databases = catalog()
    req = {"id": "navy_towel", "variant": "dry"}
    agipc = select_asset(databases, req, "newton_agipc", [1, 1, 1])
    for preset in ("newton", "newton_vbd"):
        assert agipc["usd_path"] == select_asset(databases, req, preset, [1, 1, 1])["usd_path"]
    spec = [{"asset": agipc, "name": "towel"}]
    config = physics_config("newton_agipc", spec)
    from src.agipc.config import AGIPCSolverCfg

    assert isinstance(config.solver_cfg.entries[1].solver_cfg, AGIPCSolverCfg)
    assert isinstance(physics_config("newton_agipc", spec, False).solver_cfg, AGIPCSolverCfg)


def test_incremental_potential_gradient(gpu):
    cp, device = gpu
    import newton
    import warp as wp
    from src.agipc.energy import lagged_friction
    from src.agipc.solver import SolverAGIPC

    builder = newton.ModelBuilder()
    builder.add_cloth_grid(
        pos=wp.vec3(0, 0, 0.001),
        rot=wp.quat_identity(),
        vel=wp.vec3(0),
        dim_x=2,
        dim_y=2,
        cell_x=0.02,
        cell_y=0.02,
        mass=0.005,
        tri_ke=500,
        tri_ka=500,
        edge_ke=0.1,
    )
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    solver = SolverAGIPC(model)
    rest = solver.rest
    rng = np.random.default_rng(19)
    direction = cp.asarray(rng.normal(size=rest.shape))
    offset = cp.asarray(rng.uniform(-0.0003, 0.0003, size=rest.shape))
    x0 = cp.concatenate((rest, solver.rigid_points(model.state())))
    x = x0.copy()
    x[: len(rest)] += offset
    step = 0.0025
    friction = lagged_friction(solver.contact, x0, x0, solver.h, solver.stiffness, 0.3, step)
    assert friction is not None
    args = rest, step, solver.contact, solver.h, solver.stiffness, friction
    _, gradient, hessian, _ = solver.energy.assemble(x, *args)
    dx = cp.zeros_like(x)
    dx[: len(rest)] = direction
    eps = 1e-8
    diff = (
        solver.energy.assemble(x + eps * dx, *args, jacobian=False)
        - solver.energy.assemble(x - eps * dx, *args, jacobian=False)
    ) / (2 * eps)
    np.testing.assert_allclose(float(diff), float(gradient @ direction.ravel()), rtol=1e-5)
    eig = np.linalg.eigvalsh(hessian.toarray().get())
    assert eig.min() > 0


def test_infinite_plane_and_world_filter(gpu):
    cp, device = gpu
    from src.agipc.contact import SurfaceContact

    faces = np.array([[0, 1, 2]], dtype="i")
    edges = np.array([[0, 1], [1, 2], [0, 2]], dtype="i")
    x = cp.asarray(
        [[100, 100, 0.002], [101, 100, 0.002], [100, 101, 0.002], [0, 0, 0], [1, 0, 0], [0, 1, 0]],
        dtype="d",
    )
    geom = SurfaceContact(
        faces, edges, np.array([0, 0, 0, -1, -1, -1]), 3, device, planes=[(3, 4, 5)]
    )
    ids, w, n, d = geom.active(x, 0.01)
    assert len(ids) == 3
    np.testing.assert_allclose(d.get(), 0.002)
    np.testing.assert_allclose(
        (w[:, :, None] * x[ids]).sum(1).get(), (d[:, None] * n).get(), atol=1e-12
    )
    dx = cp.zeros_like(x)
    dx[:3, 2] = -0.004
    assert np.isclose(geom.stepsize(x, dx, 0), 0.45)
    other = SurfaceContact(
        faces, edges, np.array([0, 0, 0, 1, 1, 1]), 3, device, planes=[(3, 4, 5)]
    )
    assert len(other.active(x, 0.01)[0]) == 0
