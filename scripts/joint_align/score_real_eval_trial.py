"""Score recorded physical steps against their timestamp-matched real joint states."""
import argparse
import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
if __package__:
    from .real_eval_trial import ROOT, PARTS, SLICES
else:
    from real_eval_trial import ROOT, PARTS, SLICES


def tcp_pose(q, side):
    """Nominal TCP position and orientation in torso-base coordinates for batched encoder samples."""
    model = ROOT / "astribot_descriptions/urdf/astribot_s1_urdf/astribot_whole_body_with_head.urdf"
    joints = ET.parse(model).getroot().findall("joint")
    parent = {j.find("child").get("link"): j for j in joints}
    profile = json.loads((ROOT / "config/robots/astribot_s1.json").read_text())
    tcp = profile["tcp"][side]
    w, x, y, z = tcp["quaternion_wxyz"]
    orientation = Rotation.from_quat([x, y, z, w])
    xyz = np.broadcast_to(tcp["position"], (len(q), 3)).copy()
    link = tcp["body"]
    indices = {name: i for part in profile["parts"] for name, i in
               zip(part["feedback_joints"], part["command_indices"])}
    while link != profile["base_body"]:
        j = parent[link]
        if j.get("type") == "revolute":
            axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
            joint_rotation = Rotation.from_rotvec(q[:, indices[j.get("name")], None] * axis)
            xyz = joint_rotation.apply(xyz)
            orientation = joint_rotation * orientation
        elif j.get("type") != "fixed":
            raise ValueError(f"Unsupported joint {j.get('name')}")
        o = j.find("origin")
        origin_rotation = Rotation.from_euler("xyz", np.fromstring(o.get("rpy"), sep=" "))
        xyz = origin_rotation.apply(xyz) + np.fromstring(o.get("xyz"), sep=" ")
        orientation = origin_rotation * orientation
        link = j.find("parent").get("link")
    return xyz, orientation


def left_tcp(q):
    return tcp_pose(q, "left")[0]


def rmse(x):
    return float(np.sqrt(np.mean(np.square(x))))


def landmark(path, target):
    import cv2
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f"Missing camera image {path}")
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    limits = {"blue": ((89, 25, 60), (108, 160, 240)), "block": ((42, 55, 60), (82, 255, 230)),
              "seal": ((4, 44, 50), (29, 210, 240)), "green_left": ((42, 20, 70), (67, 130, 245))}
    mask = cv2.inRange(hsv, *limits[target])
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    if not contours:
        raise ValueError(f"No {target} contour in {path}")
    if target == "green_left":
        pads = [c for c in contours if cv2.contourArea(c) > 10000]
        if len(pads) != 3:
            raise ValueError(f"Expected three visible green pads in {path}")
        contour = min(pads, key=lambda c: cv2.boundingRect(c)[0])
    else:
        contour = max(contours, key=cv2.contourArea)
    moments = cv2.moments(contour)
    if moments["m00"] < 500:
        raise ValueError(f"No sufficiently large {target} contour in {path}")
    return np.array([moments["m10"], moments["m01"]]) / moments["m00"]


def camera_scores(case, trial):
    seal = case.name.startswith("seal")
    cameras = ("head_rgbd", "left_wrist_rgbd", "right_wrist_rgbd") if seal else ("head_rgbd",)
    result = {}
    for cam in cameras:
        target = "blue" if seal else "block"
        sim = landmark(trial / f"sim_{cam}_0000.jpg", target)
        real = landmark(case / f"real_{cam}_0000.jpg", target)
        result[cam + "_reset_xy_delta_px"] = (sim-real).tolist()
    known_release = case.name in ("seal01", "seal00")
    if known_release and (trial / "sim_head_rgbd_1400.jpg").exists():
        for label, path in (("sim", trial), ("real", case)):
            image = path / f"{label}_head_rgbd_1400.jpg"
            result[label + "_seal_to_blue_px_14s"] = float(np.linalg.norm(landmark(image, "seal") - landmark(image, "blue")))
    if known_release:
        end = 3600 if case.name == "seal01" else 3400
        for label, path in (("sim", trial), ("real", case)):
            image = path / f"{label}_head_rgbd_{end:04}.jpg"
            if image.exists():
                result[label + "_seal_to_original_pad_px"] = float(np.linalg.norm(landmark(image, "seal") - landmark(image, "green_left")))
    return result


def verify_physics_trace(trial, sim):
    """Check that Isaac logged the SDK payload and exactly the returned feedback at every boundary."""
    trace, = (trial / "physics").glob("*/episode-*/steps.jsonl")
    digest = hashlib.sha256()
    n_command = n_state = 0
    commands, positions = sim["command"], sim["position"]
    with trace.open() as handle:
        for line in handle:
            record = json.loads(line)
            event = record.get("event")
            if event == "command":
                cmd = np.concatenate([record["commands"]["astribot_"+part]["position"] for part in PARTS[1:]])
                if record["step_id"] != n_command+1 or not np.array_equal(cmd, commands[n_command]):
                    raise ValueError(f"Physical command mismatch at step {n_command+1}")
                digest.update(cmd.astype("<f8").tobytes())
                n_command += 1
            elif event == "state":
                q = np.concatenate([record["joints"]["astribot_"+part]["position"] for part in PARTS])
                if record["step_id"] != n_state or not np.array_equal(q, positions[n_state]):
                    raise ValueError(f"Physical state mismatch at step {n_state}")
                n_state += 1
    if n_command != len(commands) or n_state != n_command+1:
        raise ValueError(f"Incomplete physics trace in {trial}")
    return digest.hexdigest()


def summary(case, trial):
    real = np.load(case / "real.npz")
    sim = np.load(trial / "result.npz")
    q = sim["position"]
    n = len(q) - 1
    if n != len(sim["command"]) or n < 1:
        raise ValueError("Incomplete trial")
    ref = real["position"][:n+1]
    cmd = real["command"][:n]
    delta = (q-ref)[1:]
    vel = (sim["velocity"]-real["velocity"][:n+1])[1:]
    t = np.arange(1, n+1)*.01
    z = (left_tcp(q)[1:, 2] - left_tcp(ref)[1:, 2]) * 1000
    rows = []
    for part in PARTS:
        for j, i in enumerate(range(SLICES[part].start, SLICES[part].stop)):
            rows.append({"case": case.name, "profile": trial.name, "part": part, "joint": j+1,
                         "unit": ("pp" if "gripper" in part else "m" if i < 2 else "rad"),
                         "state_rmse": rmse(delta[:, i]), "state_bias": float(delta[:, i].mean()),
                         "abs_p95": float(np.percentile(abs(delta[:, i]), 95)),
                         "velocity_rmse": rmse(vel[:, i]),
                         "real_state_minus_command_rmse": rmse(ref[1:, i] - cmd[:, i]),
                         "sim_state_minus_command_rmse": None if i < 3 else rmse(q[1:, i] - sim["command"][:, i-3]),
                         "command_max_abs": None if i < 3 else float(max(abs(sim["command"][:, i-3]-cmd[:, i])))})
    release = (cmd[:, 14] < np.r_[cmd[0, 14], cmd[:-1, 14]] - .05) & (cmd[:, 14] < 90)
    # Independently chosen real-camera phases. Gripper percent increases when closing.
    window = {"seal01": (10.5, 12.5), "seal00": (10.5, 12.5),
              "hammer00": (20, 26), "hammer07": (9.5, 15)}.get(case.name)
    mask = (t >= window[0]) & (t <= window[1]) if window else np.zeros(n, dtype=bool)
    out = dict(steps=n, cmd_max_abs=float(np.max(abs(sim["command"]-cmd[:, 3:]))),
               arm_rmse_rad=rmse(delta[:, 7:14]), angular_rmse_rad=rmse(delta[:, list(range(3,14))+list(range(15,22))+[23,24]]),
               grip_rmse_pp=rmse(delta[:, 14]), z_rmse_mm=rmse(z), z_bias_mm=float(z.mean()),
               release_rmse_pp=rmse(delta[release,14]) if release.any() else None,
               phase_s=window, phase_z_rmse_mm=rmse(z[mask]) if mask.any() else None,
               phase_z_bias_mm=float(z[mask].mean()) if mask.any() else None,
               phase_grip_rmse_pp=rmse(delta[mask,14]) if mask.any() else None)
    def payload_hash(matrix):
        return hashlib.sha256(np.ascontiguousarray(matrix, dtype="<f8").tobytes()).hexdigest()
    out["sdk_position_sha256"] = payload_hash(sim["command"])
    out["real_100hz_position_sha256"] = payload_hash(cmd[:, 3:])
    out["isaac_position_sha256"] = verify_physics_trace(trial, {"command": sim["command"], "position": q})
    out["camera"] = camera_scores(case, trial)
    if case.name in ("seal00", "seal01"):
        def crossing(signal, level):
            events = np.flatnonzero((t >= 10.) & (t <= 13.) & (signal <= level))
            return float(t[events[0]]) if len(events) else None
        out["opening_s"] = {str(level): [crossing(sig, level) for sig in (ref[1:, 14], q[1:, 14])]
                            for level in (60, 40, 20, 10)}
    return out, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("profiles", nargs="+")
    args = p.parse_args()
    total, stats = [], {}
    for f in sorted(args.root.glob("*/real.npz")):
        for name in args.profiles:
            trial = f.parent / name
            if name == "hammer_arm" and not f.parent.name.startswith("hammer"):
                continue
            if name == "seal_soft" and not f.parent.name.startswith("seal"):
                continue
            s, rows = summary(f.parent, trial)
            stats[f.parent.name + "/" + name] = s
            total.extend(rows)
    (args.root / "scores.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    with (args.root / "joints.csv").open("w") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(total[0]))
        writer.writeheader()
        writer.writerows(total)
