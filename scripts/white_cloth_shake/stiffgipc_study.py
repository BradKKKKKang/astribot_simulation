"""Independent GPU replays using recorded jaw boundary conditions."""

import argparse
from itertools import combinations, product
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

from .prepare import DT, ROOT, sha, write_json
from .stiffgipc_material import (
    configure_native_runtime,
    dry_profile,
    load_table,
    mesh_load_lock,
    native_material,
    opposing_body_mu,
)


def cases():
    groups = [
        (f"p{p:g}_c{c:g}_t{t:g}", p, c, t, 10, "shake")
        for p, c, t in product((0.3, 0.6, 1.0), (0.3, 0.6), (0.3, 0.5))
    ]
    groups += [
        ("reference", 0.1, 0.1, 0.1, 10, "shake"),
        ("reference_r30", 0.1, 0.1, 0.1, 30, "shake"),
        ("central_r30", 0.6, 0.3, 0.3, 30, "shake"),
    ]
    groups += [(motion, 0.6, 0.3, 0.3, 10, motion) for motion in ("shake3", "drag", "fold")]
    nominal_pcg = dry_profile()[1]["pcg_tol"]
    patterns = [(0, 0, 1.0, nominal_pcg), (0, 0, 1.0, nominal_pcg)]
    for direction, density, pcg in product((-1, 1), (0.8, 1.2), (1e-5, 1e-4)):
        # Each perturbation has exactly 5 mm magnitude; balance X/Y at each density and PCG.
        on_x = (density < 1) == (pcg < 1e-4)
        patterns.append(
            (0.005 * direction if on_x else 0, 0 if on_x else 0.005 * direction, density, pcg)
        )
    return [
        dict(
            id=f"{name}_{i:02d}",
            group=name,
            rep=i,
            pad=pad,
            cloth=cloth,
            table=table,
            rate=rate,
            motion=motion,
            dx=dx,
            dy=dy,
            density_factor=den,
            pcg=pcg,
        )
        for i, (dx, dy, den, pcg) in enumerate(patterns)
        for name, pad, cloth, table, rate, motion in groups
    ]


def smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def trajectory(bound, tr, mesh, spec):
    poses = bound["targets"]
    commands = len(tr["phase"])
    if len(poses) == 4 * commands:
        poses = poses[3::4]
    if len(poses) != commands or len(bound["finger_poses"]) != commands:
        raise ValueError("jaw samples and trajectory length differ")
    drivers = poses.copy()
    fingers = bound["finger_poses"].copy()
    tr = dict(tr)
    shift = np.array([spec["dx"], spec["dy"], 0.0])
    motion = spec["motion"]
    if motion == "fold":
        shift[0] -= 0.22
        flat = mesh["points"][:, :2]
        tr["patch_ids"] = np.flatnonzero(np.linalg.norm(flat - [-0.22, 0], axis=1) <= 0.011)
    offset = np.tile(shift, (len(drivers), 1))
    phases = tr["phase"].copy()
    if motion == "shake3":
        ids = np.flatnonzero(phases == "shake")
        t = np.arange(1, len(ids) + 1) * 0.01
        center = drivers[ids, :, :3, 3].mean(axis=1)[:, 2]
        ramp = smooth(np.minimum(t, 2.0 - t) / 0.25)
        neutral = np.linspace(center[0], center[-1], len(t))
        offset[ids, 2] += neutral + 0.03 * ramp * np.sin(6 * np.pi * t) - center
    if motion in ("drag", "fold"):
        # Continue the measured trial pinch with paired rigid translations; retain
        # measured opening/retreat rotations and gap after the placement.
        first = np.flatnonzero(phases == "lift")[0]
        opening = np.flatnonzero(phases == "release")[0]
        base = drivers[first - 1, :, :3, 3].mean(axis=0)
        lift = 0.255 if motion == "fold" else 0.0
        travel = np.array([0.44, 0, 0]) if motion == "fold" else np.array([0, 0.13, 0])
        n = opening - first
        u = np.arange(1, n + 1) / n
        path = base + smooth((u - 0.18) / 0.57)[:, None] * travel
        path[:, 2] += lift * (smooth(u / 0.23) - smooth((u - 0.64) / 0.30)) - 0.026 * smooth(
            (u - 0.74) / 0.23
        )
        # Retain the original closed-jaw orientation throughout transport.
        drivers[first:opening] = drivers[first - 1]
        fingers[first:opening] = fingers[first - 1]
        offset[first:opening] += path - base
        from scipy.spatial.transform import Rotation

        closed_fingers = fingers[first - 1]
        closed_pads = closed_fingers[:, :3] + Rotation.from_quat(closed_fingers[:, 3:]).apply(
            tr["pad_local"]
        )
        axis = closed_pads[1] - closed_pads[0]
        # Link origins retain the physical left/right order at tight closure.
        line = closed_fingers[1, :3] - closed_fingers[0, :3]
        line /= np.linalg.norm(line)
        if np.dot(axis, line) < 0:
            axis = -axis
        axis = line if np.linalg.norm(axis) < 1e-6 else axis / np.linalg.norm(axis)
        drivers[opening:] = drivers[first - 1]
        fingers[opening:] = closed_fingers
        opened = 0.050 * smooth((np.arange(len(phases) - opening) + 1) / 20.0)
        for jaw, sign in enumerate((-1, 1)):
            drivers[opening:, jaw, :3, 3] += sign * opened[:, None] * axis
            fingers[opening:, jaw, :3] += sign * opened[:, None] * axis
        offset[opening:] += path[-1] - base
        retreat = np.flatnonzero(phases == "retreat")[0]
        offset[retreat:, 2] += 0.15 * smooth((np.arange(len(phases) - retreat) + 1) / 120)
        phases[first:opening] = motion
    drivers[:, :, :3, 3] += offset[:, None, :]
    fingers[:, :, :3] += offset[:, None, :]
    tr["tcp"] = tr["tcp"] + offset
    if motion in ("fold", "drag"):
        from scipy.spatial.transform import Rotation

        tr["tcp"][first:] = (
            fingers[first:, :, :3]
            + Rotation.from_quat(fingers[first:, :, 3:].reshape(-1, 4))
            .apply(np.tile(tr["pad_local"], (len(fingers) - first, 1)))
            .reshape(-1, 2, 3)
        ).mean(axis=1)
    tr["phase"] = phases
    return drivers, fingers, tr, shift


def replay(out, inputs, boundary, spec):
    from importlib.resources import files
    from importlib.metadata import version
    from stiff_physics.engine import Config, Engine
    from .measure import Recorder
    from .stiffgipc_scores import MeshScores, summarize

    path = out / spec["id"]
    path.mkdir()
    os.chdir(path)
    with np.load(boundary) as z:
        b = dict(z)
    for name in ("mesh", "trajectory"):
        if name + "_sha256" in b and str(b[name + "_sha256"]) != sha(inputs / (name + ".npz")):
            raise ValueError(f"{name} does not match the recorded jaw boundary")
    with np.load(inputs / "trajectory.npz") as z:
        tr = dict(z)
    with np.load(inputs / "mesh.npz") as z:
        mesh = dict(z)
    meta = json.loads((inputs / "asset.json").read_text())
    material, baseline = dry_profile()
    profile = {
        **baseline,
        "cloth_pad_mu": spec["pad"],
        "cloth_cloth_mu": spec["cloth"],
        "cloth_table_mu": spec["table"],
        "strain_rate": spec["rate"],
        "pcg_tol": spec["pcg"],
    }
    # This protocol has one measured endpoint and one scored sample per 10 ms.
    # A different native rate needs drivers and metrics at that rate.
    if profile["dt"] != DT:
        raise ValueError(f"the recorded study requires the {DT:g} s command timestep")
    values = native_material(profile, material)
    values["cloth_density"] *= spec["density_factor"]
    values.update(ground_normal=[0.0, 0.0, 1.0], ground_offset=0.0, gravity=[0.0, 0.0, -9.81])
    options = json.loads(str(b["mesh_options"]))
    drivers, fingers, tr, shift = trajectory(b, tr, mesh, spec)
    meshscore = MeshScores(b["vertices_4"], b["faces_4"])
    meta["thickness_m"] = values["cloth_thickness"]
    recorder = Recorder(path, mesh, meta, tr, False)
    initial = b["initial_points"]
    trace = []
    drag_support = []
    strain_peaks = []
    its = []
    shape = []
    saved = []
    saved_steps = []
    bounds = np.asarray(meta["table_bounds"])
    start = time.monotonic()
    status = dict(
        spec=spec,
        parameters=values,
        profile=profile,
        status="running",
        step=0,
        boundary_sha256=sha(boundary),
        trajectory_sha256=sha(inputs / "trajectory.npz"),
        wheel=version("stiff-physics"),
        table_bounds=bounds.tolist(),
    )
    write_json(path / "status.json", status)
    try:
        with TemporaryDirectory(prefix="stiff-towel-") as tmp:
            (Path(tmp) / "scene").symlink_to(files("stiff_physics").joinpath("data", "scene"))
            configure_native_runtime()
            cfg = Config(assets_dir=tmp + "/", **values)
            for k, v in values.items():
                actual = getattr(cfg.native, k)
                if isinstance(v, bool):
                    assert bool(actual) is v
                else:
                    np.testing.assert_allclose(actual, v, rtol=1e-7, atol=1e-12)
            engine = Engine(cfg)
            with mesh_load_lock():
                joints = []
                for i in (0, 2):
                    p = b[f"vertices_{i}"] + shift
                    engine.load_mesh_from_data(p, b[f"faces_{i}"], **options[i])
                    engine.set_body_friction(i, opposing_body_mu(spec["pad"], spec["cloth"]))
                    engine.load_mesh_from_data(
                        b[f"vertices_{i+1}"] + shift, b[f"faces_{i+1}"], **options[i + 1]
                    )
                    joints.append(
                        engine.add_fixed_joint(i + 1, i, p.mean(axis=0), [1, 0, 0], [0, 1, 0])
                    )
                table = load_table(
                    engine, bounds.mean(axis=0), (bounds[1] - bounds[0]) / 2, profile
                )
                for a, c in combinations(range(4), 2):
                    engine.add_collision_exclusion(a, c)
                for i in (0, 2):
                    engine.add_collision_exclusion(i, table)
                for i in (1, 3):
                    engine.add_collision_exclusion(i, table)
                    engine.add_collision_exclusion(i, table + 1)
                    engine.add_ground_collision_skip(i)
                engine.load_mesh_from_data(b["vertices_4"], b["faces_4"], **options[4])
                engine.finalize()
            engine.native.set_log_level(0)
            for i, j in zip((0, 2), joints):
                engine.native.set_body_apply_gravity(i, False)
                engine.native.set_fixed_joint_strength(j, 1e4)
            engine.teleport_fem_vertices(initial, b["initial_velocities"])
            engine.reset_transient_contact_state()
            shell = engine.get_fem_body(0)
            np.testing.assert_array_equal(shell.get_vertices(), initial)
            cap = cfg.native.newton_iter_cap
            status["newton_cap"] = cap
            previous = engine.native.get_total_newton_iters()
            for k, goal in enumerate(drivers):
                engine.teleport_abd_bodies([1, 3], goal)
                engine.step()
                current = engine.native.get_total_newton_iters()
                its.append(current - previous)
                previous = current
                p = shell.get_vertices().astype("f4")
                recorder.sample(k, p, fingers[k])
                phase = str(tr["phase"][k])
                if spec["rate"] == 30:
                    strain_peaks.append(meshscore.peak_stretch(p))
                xy_margin = np.minimum(p[:, :2] - bounds[0, :2], bounds[1, :2] - p[:, :2])
                margin = xy_margin.min()
                if phase == "drag":
                    gap = p[:, 2] - bounds[1, 2] - meta["thickness_m"] / 2
                    drag_support.append(
                        bool(np.any((xy_margin >= 0).all(axis=1) & (abs(gap) <= 0.003)))
                    )
                trace.append(float(margin))
                if k % 5 == 0 and phase in ("shake", "drag", "fold"):
                    shape.append(meshscore.sample(p))
                if k % 10 == 0 and spec["rep"] == 0:
                    saved.append(p.copy())
                    saved_steps.append(k + 1)
                status["step"] = k + 1
                if (k + 1) % 50 == 0:
                    status["wall_s"] = time.monotonic() - start
                    write_json(path / "status.json", status)
                if k == 120 and spec["rep"] != 0:
                    trial = Recorder.summarize(recorder.rows)
                    if not trial["trial_pickup"]:
                        status["early_failure"] = "trial_pickup"
                        break
                if phase == "shake" and spec["rep"] != 0:
                    row = recorder.rows[-1]
                    closed = recorder.rows[25]
                    slip = np.linalg.norm(
                        np.subtract(row["patch_in_gripper_m"], closed["patch_in_gripper_m"])
                    )
                    if (
                        row["whole_clearance_m"] < 0.01
                        or row["patch_to_gripper_m"] > 0.035
                        or slip > 0.035
                        or row["patch_m"][2] - closed["patch_m"][2] < 0.16
                    ):
                        status["early_failure"] = "shake_retention_or_clearance"
                        break
            status.update(
                summarize(
                    recorder.rows, its, shape, trace, spec, cap, initial, p, mesh, drag_support
                )
            )
            if strain_peaks:
                status["max_stretch_all_steps"] = max(strain_peaks)
                status["max_stretch_step"] = int(np.argmax(strain_peaks)) + 1
            status["status"] = "completed"
    except Exception as exc:
        status.update(status="error", error=repr(exc))
        raise
    finally:
        recorder.close()
        np.savez_compressed(
            path / "measurements.npz",
            newton=its,
            table_margin=trace,
            shape=shape,
            principal_peak=strain_peaks,
            drag_support=drag_support,
            points=np.asarray(saved, dtype="f4"),
            steps=saved_steps,
        )
        status["wall_s"] = time.monotonic() - start
        write_json(path / "status.json", status)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, default=ROOT / "outputs/navy_towel_stiffgipc")
    ap.add_argument(
        "--boundary", type=Path, default=Path(__file__).with_name("stiffgipc_boundary.npz")
    )
    ap.add_argument("--case")
    ap.add_argument(
        "--group", action="append", help="include these groups when creating a manifest"
    )
    ap.add_argument("--worker", action="store_true")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    if args.case or args.worker:
        if args.group:
            ap.error("set --group when creating the manifest")
        manifest = json.loads(manifest_path.read_text())
    else:
        generated = cases()
        known_groups = {s["group"] for s in generated}
        if args.group and set(args.group) - known_groups:
            ap.error(f"unknown groups: {set(args.group) - known_groups}")
        manifest = [s for s in generated if not args.group or s["group"] in args.group]
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            ap.error("this output already contains a different manifest")
    if args.case:
        spec = next(s for s in manifest if s["id"] == args.case)
        replay(out, args.inputs.resolve(), args.boundary.resolve(), spec)
    elif args.worker:
        # Claims are shared by independent GPU workers. A crashed attempt is visible
        # as an unfinished claim; never count or overwrite it as a scientific result.
        for s in manifest:
            name = s["id"]
            try:
                (out / (name + ".claim")).mkdir()
            except FileExistsError:
                continue
            with (out / (name + ".log")).open("w") as log:
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        __spec__.name,
                        "--out",
                        str(out),
                        "--inputs",
                        str(args.inputs.resolve()),
                        "--boundary",
                        str(args.boundary.resolve()),
                        "--case",
                        name,
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if proc.returncode:
                raise RuntimeError(f"{name}: exit {proc.returncode}; inspect its native log")
    else:
        write_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
