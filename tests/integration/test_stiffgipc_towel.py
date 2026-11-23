"""Exercise the mixed ABD/FEM state handoff used by the single-towel demo."""

import json

import numpy as np
import pytest


def test_native_towel_state_and_jaw_rotation(tmp_path, monkeypatch):
    newton = pytest.importorskip("newton")
    wp = pytest.importorskip("warp")
    pytest.importorskip("stiff_physics")
    if not wp.is_cuda_available():
        pytest.skip("requires CUDA")
    from scipy.spatial.transform import Rotation
    from scripts.white_cloth_shake.prepare import FINGERS, ROOT
    from scripts.white_cloth_shake.stiffgipc import StiffTowel

    monkeypatch.chdir(tmp_path)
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
    solver = StiffTowel(model, material)
    # Moving the cloth before the first native step must preserve index order and inertia.
    start = a.particle_q.numpy() + np.float32([0.01, 0.0, 0.03])
    vel = np.zeros_like(start)
    vel[:, 0] = 0.1
    a.particle_q.assign(start)
    a.particle_qd.assign(vel)
    dt = 0.0025
    solver.step(a, b, None, None, dt)
    np.testing.assert_allclose(
        b.particle_q.numpy(), start + vel * dt + [0, 0, -9.81 * dt**2], rtol=0, atol=3e-6
    )
    jaw = solver.drives[0]
    hull = solver.engine.get_abd_body(jaw.collider)
    original = hull.get_vertices()
    poses = b.body_q.numpy()
    rotation = Rotation.from_euler("x", 3, degrees=True)
    desired = rotation.apply(original - poses[jaw.link, :3]) + poses[jaw.link, :3]
    poses[jaw.link, 3:] = rotation.as_quat()
    b.body_q.assign(poses)
    solver.step(b, a, None, None, dt)
    np.testing.assert_allclose(hull.get_vertices(), desired, rtol=0, atol=2e-5)
