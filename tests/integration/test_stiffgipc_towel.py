"""Exercise the mixed ABD/FEM state handoff used by the single-towel demo."""

import json
import os

import numpy as np
import pytest


@pytest.mark.parametrize("dt,native_dt,strict", [
    (0.0025, 0.0025, False), (0.0025, 0.01, True), (0.0025, 0.01, False), (0.01, 0.01, True),
])
def test_native_towel_state_and_jaw_rotation(tmp_path, monkeypatch, dt, native_dt, strict):
    newton = pytest.importorskip("newton")
    wp = pytest.importorskip("warp")
    pytest.importorskip("stiff_physics")
    if not wp.is_cuda_available():
        pytest.skip("requires CUDA")
    from scipy.spatial.transform import Rotation
    from scripts.white_cloth_shake.prepare import FINGERS, ROOT
    from scripts.white_cloth_shake.stiffgipc import StiffTowel
    from scripts.white_cloth_shake.stiffgipc_material import dry_profile

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("STIFF_MAS_FUSE", raising=False)
    monkeypatch.delenv("STIFF_PCG_CHECK_K", raising=False)
    builder = newton.ModelBuilder()
    table = builder.add_body(label="TabletopContact")
    builder.add_shape_box(table, hx=0.3, hy=0.4, hz=0.05, label="/Table/TabletopContact")
    jaw_mesh = newton.Mesh.create_box(0.005, 0.012, 0.032, duplicate_vertices=False)
    for x, label in zip((-0.14, 0.14), FINGERS):
        jaw = builder.add_body(label=label, xform=wp.transform((x, 0, 0.24), wp.quat_identity()))
        builder.add_shape_mesh(jaw, mesh=jaw_mesh)
    builder.add_cloth_grid(
        pos=(-0.04, -0.04, 0.20),
        rot=wp.quat_identity(),
        vel=(0, 0, 0),
        dim_x=8,
        dim_y=8,
        cell_x=0.01,
        cell_y=0.01,
        mass=0.000032,
    )
    model = builder.finalize(device="cuda:0")
    a, b = model.state(), model.state()
    material = json.loads((ROOT / "config/assets/navy_towel.json").read_text())["deformable"][
        "variants"
    ]["dry"]
    profile = {**dry_profile()[1], "dt": native_dt}
    if strict:
        profile.update(
            newton_tol=1e-5,
            pcg_tol=1e-8,
            newton_velocity_tol=0.0,
            energy_rel_tol=0.0,
            semi_implicit_enabled=False,
        )
    solver = StiffTowel(model, material, profile)
    # Moving the cloth before the first native step must preserve index order and inertia.
    start = a.particle_q.numpy() + np.float32([0.01, 0.0, 0.03])
    vel = np.zeros_like(start)
    vel[:, 0] = 0.1
    a.particle_q.assign(start)
    a.particle_qd.assign(vel)
    stride = round(native_dt / dt)
    for _ in range(stride - 1):
        solver.step(a, b, None, None, dt)
        np.testing.assert_array_equal(b.particle_q.numpy(), start)
        a, b = b, a
    solver.step(a, b, None, None, dt)
    assert solver.engine.native.get_total_frames_done() - solver.initial_native_frames == 1
    assert os.environ["STIFF_MAS_FUSE"] == "1"
    assert os.environ["STIFF_PCG_CHECK_K"] == "16"
    assert solver.parameters["dt"] == native_dt and solver.parameters["absolute_dhat"] == 0.001
    assert solver.parameters["strain_rate"] == 10
    assert solver.parameters["semi_implicit_enabled"] is (not strict)
    if not strict:
        assert solver.parameters["newton_velocity_tol"] == pytest.approx(0.03)
        assert solver.parameters["energy_rel_tol"] == pytest.approx(1e-6)
        assert solver.parameters["semi_implicit_min_iter"] == 6
        assert solver.parameters["semi_implicit_beta_tol"] == pytest.approx(0.002)
        assert solver.parameters["friction_anchor"] is False
        assert solver.parameters["absolute_epsv"] == pytest.approx(0.0005)
    points = b.particle_q.numpy()
    expected = start + vel * native_dt + [0, 0, -9.81 * native_dt**2]
    # At the asset tolerance the 10 ms solve can retain a few micrometres of
    # local residual. The handoff must copy every native value exactly.
    np.testing.assert_array_equal(points, solver.cloth.get_vertices().astype("f4"))
    assert solver.table_margin == pytest.approx((np.array([.3, .4]) - np.abs(points[:, :2])).min())
    np.testing.assert_array_equal(
        b.particle_qd.numpy(), solver.cloth.get_vertex_velocities().astype("f4")
    )
    np.testing.assert_allclose(points.mean(0), expected.mean(0), atol=3e-6, rtol=0)
    if strict or stride == 1:
        np.testing.assert_allclose(points, expected, atol=3e-6, rtol=0)
    jaw = solver.drives[0]
    hull = solver.engine.get_abd_body(jaw.collider)
    original = hull.get_vertices()
    poses = b.body_q.numpy()
    rotation = Rotation.from_euler("x", 3, degrees=True)
    desired = rotation.apply(original - poses[jaw.link, :3]) + poses[jaw.link, :3]
    poses[jaw.link, 3:] = rotation.as_quat()
    b.body_q.assign(poses)
    for _ in range(stride):
        solver.step(b, a, None, None, dt)
        a, b = b, a
    np.testing.assert_allclose(hull.get_vertices(), desired, rtol=0, atol=2e-5)
    np.testing.assert_array_equal(b.particle_q.numpy(), solver.cloth.get_vertices().astype("f4"))


def test_coupled_towel_external_contacts():
    pytest.importorskip("stiff_physics.engine")
    from isaaclab_newton.physics import MJWarpSolverCfg
    from scripts.white_cloth_shake.simulate import physics_config
    from scripts.white_cloth_shake.stiffgipc import (
        NewtonStiffTowelCouplerManager,
        _StiffTowelCoupledProxy,
    )

    cfg = physics_config("stiffgipc", "shake", towel=True)
    robot, cloth = cfg.solver_cfg.entries
    requires_contacts = NewtonStiffTowelCouplerManager._requires_external_contacts
    assert cfg.solver_cfg.class_type == "scripts.white_cloth_shake.stiffgipc:NewtonStiffTowelCouplerManager"
    assert hasattr(_StiffTowelCoupledProxy, "robot_cuda_graph_captured")
    assert robot.substeps == 4 and cloth.substeps == 1 and cfg.num_substeps == 1
    assert not requires_contacts(cloth.solver_cfg)
    assert not requires_contacts(robot.solver_cfg)
    assert requires_contacts(MJWarpSolverCfg(use_mujoco_contacts=False))


def test_native_finite_table_support_and_edge(tmp_path, monkeypatch):
    wp = pytest.importorskip("warp")
    stiff = pytest.importorskip("stiff_physics.engine")
    if not wp.is_cuda_available():
        pytest.skip("requires CUDA")
    from importlib.resources import files
    from scripts.white_cloth_shake.stiffgipc_material import (
        dry_profile,
        load_table,
        mesh_load_lock,
        native_material,
    )

    monkeypatch.chdir(tmp_path)
    (tmp_path / "scene").symlink_to(files("stiff_physics").joinpath("data", "scene"))
    material, profile = dry_profile()
    engine = stiff.Engine(
        stiff.Config(
            assets_dir=str(tmp_path) + "/",
            **native_material(profile, material),
            gravity=(0, 0, -9.81),
            ground_normal=(0, 0, 1),
            ground_offset=0,
        )
    )
    with mesh_load_lock():
        load_table(engine, np.array([0.0, 0.0, 0.18]), np.array([0.10, 0.10, 0.02]), profile)
        for x in (0.0, 0.16):
            points = np.array(
                [[x, 0, 0.23], [x + 0.02, 0, 0.23], [x + 0.02, 0.02, 0.23], [x, 0.02, 0.23]]
            )
            engine.load_mesh_from_data(points, np.array([[0, 1, 2], [0, 2, 3]]), dimensions=2)
        engine.finalize()
    for _ in range(20):
        engine.step()
    assert engine.get_fem_body(0).get_vertices()[:, 2].min() >= 0.199
    assert engine.get_fem_body(1).get_vertices()[:, 2].max() < 0.12


def test_stiffgipc_candidate_campaign():
    """Read the local campaign automatically, or a path provided by a GPU job."""
    import os
    from pathlib import Path
    from scripts.white_cloth_shake.stiffgipc_material import dry_profile
    from scripts.white_cloth_shake.stiffgipc_regression import evaluate, read_campaign

    from scripts.white_cloth_shake.prepare import ROOT

    explicit = os.environ.get("ASTRIBOT_STIFFGIPC_RESULTS")
    folder = Path(explicit) if explicit else ROOT / "outputs/navy_towel_robustness"
    if not explicit and not (folder / "manifest.json").is_file():
        pytest.skip("no measured GPU campaign available")
    profile = dry_profile()[1]
    specs, records = read_campaign(folder)
    matching = [
        s
        for s in specs
        if s["motion"] == "shake"
        and s["pad"] == profile["cloth_pad_mu"]
        and s["cloth"] == profile["cloth_cloth_mu"]
        and s["table"] == profile["cloth_table_mu"]
        and s["rate"] == profile["strain_rate"]
    ]
    assert matching, "no registered draws match the asset contact coefficients and strain rate"
    for group, result in evaluate(matching, records).items():
        assert result["passed"], (group, result)
