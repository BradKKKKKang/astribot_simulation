"""Score both TCPs at matching physical boundaries of recorded-command replays."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from real_eval_trial import PARTS, SLICES
from score_real_eval_trial import rmse, tcp_pose, verify_physics_trace


def phase_masks(command, case=None):
    grip = command[:, 14]
    close = np.flatnonzero(grip >= 30)
    motion = grip - grip[np.maximum(np.arange(len(grip)) - 10, 0)]
    masks = {
        "all": np.ones(len(grip), dtype=bool),
        "approach": np.arange(len(grip)) < (close[0] if close.size else len(grip)),
        "closed_target": grip >= 70,
        "opening": (grip >= 20) & (grip < 70) & (motion < -2),
    }
    # Reviewed real-camera windows, fixed across controller variants.
    windows = {"seal01": ("first_release", 10.5, 12.5), "seal00": ("first_release", 10.5, 12.5),
               "hammer00": ("hammer_grasp", 20., 26.), "hammer07": ("hammer_grasp", 9.5, 15.)}
    if case in windows:
        phase, start, end = windows[case]
        t = np.arange(1, len(grip) + 1) / 100.
        masks[phase] = (t >= start) & (t <= end)
    return masks


def errors(q, ref, side):
    pos, orientation = tcp_pose(q, side)
    true_pos, true_orientation = tcp_pose(ref, side)
    delta = (pos - true_pos) * 1000
    angle = np.rad2deg(np.linalg.norm((true_orientation.inv() * orientation).as_rotvec(), axis=1))
    return delta, angle


def metrics(delta, angle):
    distance = np.linalg.norm(delta, axis=1)
    return dict(x_rmse_mm=rmse(delta[:, 0]), y_rmse_mm=rmse(delta[:, 1]),
                z_rmse_mm=rmse(delta[:, 2]), z_bias_mm=float(delta[:, 2].mean()),
                z_p95_abs_mm=float(np.percentile(abs(delta[:, 2]), 95)),
                xyz_rmse_mm=rmse(distance), xyz_p95_mm=float(np.percentile(distance, 95)),
                angle_rmse_deg=rmse(angle), angle_p95_deg=float(np.percentile(angle, 95)))


def replay_context(trial):
    trace, = (trial / "physics").glob("run-*/episode-*/steps.jsonl")
    with trace.open() as handle:
        meta = json.loads(next(handle))
        start = next(event for line in handle if (event := json.loads(line)).get("event") == "state")
    if meta["event"] != "metadata" or meta["dt"] != .01 or start["step_id"] != 0:
        raise ValueError(f"Unexpected initial record in {trial}")
    sections = meta["resolved_config"]["sections"]
    for field in ("output", "name"):
        sections.pop(field)
    overrides = sections["robot"]["simulation_overrides"]
    sections["robot"]["simulation_overrides"] = {
        k: v for k, v in overrides.items() if not k.endswith("_control") and k != "joint_command_filters"}
    context = dict(sections=sections, seed=meta["seed"], objects=sorted(start["objects"]))
    checksum = hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()
    poses = np.array([start["objects"][name]["pose_world"] for name in context["objects"]])
    return checksum, poses


def score_case(case, profiles, output):
    with np.load(case / "real.npz") as real:
        command, ref, real_velocity = real["command"], real["position"][1:], real["velocity"][1:]
    rows, joint_rows, evidence = [], [], {}
    first_start = None
    for name in profiles:
        trial = case / name
        with np.load(trial / "result.npz") as f:
            sim = {k: f[k] for k in ("command", "position", "velocity")}
        if sim["position"].shape != (len(command) + 1, 25) or not np.array_equal(sim["command"], command[:, 3:]):
            raise ValueError(f"{trial}: incomplete trajectory or SDK commands differ")
        digest = verify_physics_trace(trial, sim)
        expected = hashlib.sha256(np.ascontiguousarray(command[:, 3:], dtype="<f8").tobytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"{trial}: received command digest differs")
        context, objects = replay_context(trial)
        if first_start is None:
            first_start = (context, objects, sim["position"][0])
        context_ref, objects_ref, q_ref = first_start
        object_diff = float(np.max(np.abs(objects - objects_ref)))
        q_diff = float(np.max(np.abs(sim["position"][0] - q_ref)))
        if context != context_ref or max(object_diff, q_diff) > 1e-7:
            raise ValueError(f"{trial}: different scene, initial conditions or runtime")
        evidence[name] = dict(steps=len(command), sha256=expected,
                              matched_context_sha256=context, reset_object_max_abs_diff=object_diff,
                              reset_position_max_abs_diff=q_diff,
                              config_fingerprint=(trial / "fingerprint").read_text().strip())
        data = {}
        states = sim["position"][1:]
        for part in PARTS:
            indices = SLICES[part]
            for joint, j in enumerate(range(indices.start, indices.stop), 1):
                residual = states[:, j] - ref[:, j]
                joint_rows.append(dict(case=case.name, profile=name, part=part, joint=joint,
                                       unit="pp" if "gripper" in part else "m" if j < 2 else "rad",
                                       state_rmse=rmse(residual), state_bias=float(residual.mean()),
                                       velocity_rmse=rmse(sim["velocity"][1:, j] - real_velocity[:, j]),
                                       real_state_minus_command_rmse=rmse(ref[:, j] - command[:, j]),
                                       sim_state_minus_command_rmse=rmse(states[:, j] - command[:, j]) if j >= 3 else None))
        masks = phase_masks(command, case.name)
        for side in ("left", "right"):
            d, a = errors(states, ref, side)
            data[side+"_xyz_mm"] = d
            data[side+"_angle_deg"] = a
            grip = SLICES["gripper_" + side].start
            for phase, mask in masks.items():
                if mask.any():
                    rows.append(dict(case=case.name, profile=name, side=side, phase=phase,
                                     n=int(mask.sum()), **metrics(d[mask], a[mask]),
                                     gripper_rmse_pp=rmse(states[mask, grip] - ref[mask, grip])))
        np.savez_compressed(output / f"{case.name}_{name}.npz", **data)
    return rows, joint_rows, evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--profiles", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    evidence, rows, joint_rows = {}, [], []
    for case in args.cases:
        entries, joints, evidence[case] = score_case(args.root / case, args.profiles, args.out)
        rows.extend(entries)
        joint_rows.extend(joints)
    for filename, records in (("tcp_metrics.csv", rows), ("joint_metrics.csv", joint_rows)):
        with (args.out / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    (args.out / "verified_commands.json").write_text(json.dumps(evidence, indent=2))
