"""CPU checks for contact-pair mapping, material validation and physical gates."""

import copy
import os

import numpy as np
import pytest

from scripts.white_cloth_shake.stiffgipc_material import (
    configure_native_runtime,
    dry_profile,
    load_table,
    native_material,
    opposing_body_mu,
)
from scripts.white_cloth_shake.stiffgipc_regression import evaluate
from scripts.white_cloth_shake.stiffgipc_scores import MeshScores
from scripts.white_cloth_shake.stiffgipc_study import cases
from src.simulation_config.deformable_geometry import validate_stiffgipc_profile


def test_candidate_mapping_and_matrix():
    material, profile = dry_profile()
    validate_stiffgipc_profile(profile)
    cfg = native_material(profile, material)
    assert (cfg["dt"], cfg["absolute_dhat"], cfg["strain_rate"]) == (0.01, 0.001, 10)
    assert cfg["cloth_density"] == pytest.approx(160)
    assert cfg["newton_velocity_tol"] == pytest.approx(0.03)
    assert cfg["energy_rel_tol"] == pytest.approx(1e-6)
    assert cfg["semi_implicit_enabled"] is True
    assert cfg["semi_implicit_min_iter"] == 6
    assert cfg["semi_implicit_beta_tol"] == pytest.approx(0.002)
    assert cfg["friction_anchor"] is False
    assert cfg["absolute_epsv"] == pytest.approx(0.0005)
    schedule = cases()
    assert len(schedule) == len({s["id"] for s in schedule}) == 180
    grids = [s for s in schedule if s["group"].startswith("p")]
    assert len({(s["pad"], s["cloth"], s["table"]) for s in grids}) == 12
    for s in grids:
        assert np.sqrt(opposing_body_mu(s["pad"], s["cloth"]) * s["cloth"]) == pytest.approx(
            s["pad"]
        )
    for group in {s["group"] for s in schedule}:
        draws = [s for s in schedule if s["group"] == group]
        assert len(draws) == 10
        assert sorted({s["density_factor"] for s in draws}) == [0.8, 1, 1.2]
        assert sorted({s["pcg"] for s in draws}) == [1e-5, 1e-4]
        assert all(np.linalg.norm([s["dx"], s["dy"]]) == pytest.approx(0.005) for s in draws[2:])


def test_configure_native_runtime_defaults_and_preserves_overrides(monkeypatch):
    monkeypatch.delenv("STIFF_MAS_FUSE", raising=False)
    monkeypatch.delenv("STIFF_PCG_CHECK_K", raising=False)
    configure_native_runtime()
    assert os.environ["STIFF_MAS_FUSE"] == "1"
    assert os.environ["STIFF_PCG_CHECK_K"] == "16"

    monkeypatch.setenv("STIFF_MAS_FUSE", "0")
    monkeypatch.setenv("STIFF_PCG_CHECK_K", "4")
    configure_native_runtime()
    assert os.environ["STIFF_MAS_FUSE"] == "0"
    assert os.environ["STIFF_PCG_CHECK_K"] == "4"


@pytest.mark.parametrize(
    "key,value",
    [
        ("absolute_dhat", 0),
        ("cloth_cloth_mu", 0),
        ("dt", float("nan")),
        ("strain_rate", -1),
        ("pcg_tol", True),
        ("poisson_rate", 0.5),
        ("newton_velocity_tol", -0.01),
        ("energy_rel_tol", -1e-6),
        ("semi_implicit_enabled", 1),
        ("semi_implicit_min_iter", 0),
        ("semi_implicit_min_iter", True),
        ("semi_implicit_beta_tol", 0),
        ("friction_anchor", "no"),
        ("absolute_epsv", -1e-4),
    ],
)
def test_invalid_profile(key, value):
    _, profile = dry_profile()
    with pytest.raises(ValueError):
        validate_stiffgipc_profile({**profile, key: value})


def test_table_mesh_is_closed_oriented_and_has_correct_pair_mu():
    class Engine:
        abd_body_count = 4

        def load_mesh_from_data(self, vertices, faces, **opts):
            self.mesh = (vertices, faces)
            assert opts["boundary_type"] == "Fixed"

        def set_body_friction(self, index, mu):
            assert index == 4 and mu == pytest.approx(0.5**2 / 0.3)

        def add_ground_collision_skip(self, index):
            assert index == 4

    engine = Engine()
    center = np.array([0.1, 0.3, 0.73])
    half = np.array([0.35, 0.7, 0.017])
    load_table(engine, center, half, {"cloth_table_mu": 0.5, "cloth_cloth_mu": 0.3})
    p, f = engine.mesh
    np.testing.assert_allclose(p.min(0), center - half)
    np.testing.assert_allclose(p.max(0), center + half)
    t = p[f]
    normals = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    assert np.all(((t.mean(axis=1) - center) * normals).sum(axis=1) > 0)
    edges = np.sort(np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])), axis=1)
    assert np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2)


def test_area_strain_and_fold_geometry():
    p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float)
    score = MeshScores(p, np.array([[0, 1, 2], [2, 1, 3]]))
    np.testing.assert_allclose(score.sample(1.1 * p), [0.0, 10.0, 1.1], atol=1e-9)
    p[3] = [0.5, 0.5, 1]
    assert score.sample(p)[0] == 100.0


def test_regression_counts_all_scheduled_trials_and_enforces_thresholds():
    specs = [s for s in cases() if s["group"] == "central_r30"]
    rows = {
        s["id"]: dict(
            spec=s,
            status="completed",
            full=True,
            task_pass=True,
            cap_hits=0,
            sharp_pct=1,
            corner_hf_mm=0.08,
            strain_p99_pct=4,
            max_stretch=1.15,
            max_stretch_all_steps=1.18,
        )
        for s in specs
    }
    result = evaluate(specs, rows)["central_r30"]
    assert result["passed"] and result["task_iid_lower95"] == pytest.approx(0.741134, abs=1e-6)
    for key, bad in [
        ("full", False),
        ("cap_hits", 1),
        ("sharp_pct", 2.0),
        ("corner_hf_mm", 0.1),
        ("strain_p99_pct", 6),
        ("max_stretch", 1.2),
        ("max_stretch_all_steps", 1.2),
        ("status", "error"),
    ]:
        changed = copy.deepcopy(rows)
        changed[specs[0]["id"]][key] = bad
        assert not evaluate(specs, changed)["central_r30"]["passed"]
    rows.pop(specs[0]["id"])
    partial = evaluate(specs, rows)["central_r30"]
    assert not partial["passed"] and partial["can_still_pass"]
    assert partial["task_rate_observed"] == 1 and partial["task_iid_lower95"] is None
    rows[specs[1]["id"]]["cap_hits"] = 1
    assert not evaluate(specs, rows)["central_r30"]["can_still_pass"]


def test_regression_rejects_incomplete_manifest_and_stale_material(tmp_path):
    import json

    from scripts.white_cloth_shake.stiffgipc_regression import read_campaign

    specs = [s for s in cases() if s["group"] == "p0.6_c0.3_t0.3"]
    (tmp_path / "manifest.json").write_text(json.dumps(specs[:-1]))
    with pytest.raises(ValueError, match="full registered draws"):
        read_campaign(tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps(specs))
    path = tmp_path / specs[0]["id"]
    path.mkdir()
    material, profile = dry_profile()
    stale = {**profile, "absolute_dhat": 0.002}
    (path / "status.json").write_text(
        json.dumps(
            {"spec": specs[0], "profile": stale, "parameters": native_material(stale, material)}
        )
    )
    with pytest.raises(ValueError, match="differs from current asset"):
        read_campaign(tmp_path)


def test_registered_driver_samples_match_control_endpoints():
    from pathlib import Path
    from scripts.white_cloth_shake import stiffgipc_study as study

    with np.load(Path(study.__file__).with_name("stiffgipc_boundary.npz")) as z:
        boundary = dict(z)
    targets = boundary["targets"]
    num = len(targets)
    assert len(boundary["finger_poses"]) == num == 1191
    spec = next(s for s in study.cases() if s["group"] == "p0.6_c0.3_t0.3")
    trajectory = {"phase": np.full(num, "shake"), "tcp": np.zeros((num, 3))}
    args = (trajectory, {}, spec)
    actual = study.trajectory(boundary, *args)
    at_source_rate = {**boundary, "targets": np.repeat(targets, 4, axis=0)}
    old = study.trajectory(at_source_rate, *args)
    np.testing.assert_array_equal(actual[0], targets)
    np.testing.assert_array_equal(actual[0], old[0])
    np.testing.assert_array_equal(actual[1], old[1])
