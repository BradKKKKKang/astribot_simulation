"""Measure finger orientation and transport from experimental Atlas/ROS physics traces."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

PARTS = ("torso", "arm_left", "gripper_left", "arm_right", "gripper_right", "head")
LINKS = ("L1", "L11", "R1", "R11")


def read_trial(folder, reference):
    trace, = folder.glob("physics/*/episode-*/steps.jsonl")
    velocity_digest = hashlib.sha256()
    samples = []
    commands = 0
    idx = None
    with trace.open() as fh:
        meta, diag = json.loads(next(fh)), json.loads(next(fh))
        if meta["config_fingerprint"] != (folder/"fingerprint").read_text():
            raise ValueError("Unexpected experiment fingerprint")
        target = "hammer" if folder.parent.name.startswith("hammer") else "wooden_seal"
        target_id, = (i for i, p in enumerate(diag["filter_paths"]) if p.endswith("/" + target))
        for line in fh:
            row = json.loads(line)
            if row["event"] == "command":
                command = row["commands"]
                u = np.concatenate([command["astribot_"+p]["position"] for p in PARTS])
                v = np.concatenate([command["astribot_"+p]["velocity"] for p in PARTS])
                if row["step_id"] != commands + 1 or not np.array_equal(u, reference["command"][commands, 3:]):
                    raise ValueError("Input command mismatch")
                velocity_digest.update(v.astype("<f8").tobytes())
                commands += 1
            if row["event"] != "state":
                continue
            if row["step_id"] != len(samples):
                raise ValueError("State boundary mismatch")
            d = row["diagnostics"]
            if idx is None:
                idx = [d["joint_names"].index("astribot_gripper_left_joint_"+n) for n in LINKS]
            q = np.array(d["joints"]["position"])[idx]
            quats, forces = [], []
            for n in ("L11", "R11"):
                link = "astribot_gripper_left_Link_" + n
                quats.extend(d["finger_pose_world"][link][3:])
                if row["step_id"] == 0:
                    forces.append(0.)  # The reset precedes the first contact sample.
                else:
                    cs = d["contacts"][link]
                    if cs["status"] != "ok" or cs["possibly_truncated"]:
                        raise ValueError("Unusable finger-target contact data")
                    forces.append(sum(x["normal_force_sum_n"] for x in cs["pairs"] if x["filter_index"] == target_id))
            obj = row["objects"]
            p = obj[target]["pose_world"][:3]
            blue = obj["blue"]["pose_world"][:2] if target != "hammer" else [np.nan]*2
            home = obj["green_left"]["pose_world"][:2] if target != "hammer" else [np.nan]*2
            samples.append([*q, *quats, *forces, *p, *blue, *home])
    if len(samples) != commands + 1 or commands != len(reference["command"]):
        raise ValueError("Incomplete trial")
    a = np.array(samples)
    q = a[:, :4]
    left, right = np.rad2deg(q[:, 0]+q[:, 1]), np.rad2deg(q[:, 2]+q[:, 3])
    axes = []
    for start in (4, 8):
        wxyz = a[:, start:start+4]
        axes.append(Rotation.from_quat(wxyz[:, [1, 2, 3, 0]]).apply([0, 0, 1]))
    angle = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(*axes), axis=1), np.sum(axes[0]*axes[1], axis=1)))
    residual = np.max(np.abs(angle - np.abs((left-right+180)%360-180)))
    if residual > .2:
        raise ValueError(f"Body poses and joint axes disagree by {residual} degrees")
    bilateral = np.min(a[:, 12:14], axis=1) > .1
    u = np.r_[reference["position"][0,14], reference["command"][:,14]]
    common = u >= 60.
    xpos = np.load(folder/"result.npz")["position"][:,14]
    data = dict(q=q, left=left, right=right, angle=angle, force=a[:,12:14], xyz=a[:,14:17], cmd=u,
                grip=xpos, real_grip=reference["position"][:,14], blue=a[:,17:19], home=a[:,19:21])
    row = dict(case=folder.parent.name, profile=folder.name, steps=commands,
               sdk_velocity_sha256=velocity_digest.hexdigest(), pose_crosscheck_deg=residual,
               n_bilateral=int(bilateral.sum()), command_ge60_p95_deg=np.percentile(angle[common],95),
               bilateral_p95_deg=np.percentile(angle[bilateral],95) if np.any(bilateral) else None,
               bilateral_peak_deg=np.max(angle[bilateral]) if np.any(bilateral) else None,
               jaw_to_base_p95_deg=np.percentile(np.maximum(abs(left),abs(right))[common],95),
               bilateral_s=float(.01*bilateral.sum()), max_outward_deg=max(0., (left-right)[1:].max()),
               max_inward_deg=max(0., (right-left)[1:].max()), peak_deg=angle[1:].max(),
               jaw_rmse_pp=np.sqrt(np.mean((xpos[1:]-reference["position"][1:,14])**2)),
               max_lift_mm=1000*(a[:,16].max()-a[0,16]),
               blue14_mm=None, final_home_mm=None)
    substeps = meta["resolved_config"]["sections"]["runtime"]["simulation"].get("physics_substeps", 1)
    if substeps != 1:
        # The contact view samples the last substep and the recorder uses the outer dt.
        # It does not expose a comparable 10 ms force average for this numerical control.
        for key in ("n_bilateral", "bilateral_s", "bilateral_p95_deg", "bilateral_peak_deg"):
            row[key] = None
    data["physics_substeps"] = substeps
    if target == "wooden_seal":
        row.update(blue14_mm=1000*np.linalg.norm(a[1400,14:16]-a[1400,17:19]),
                   final_home_mm=1000*np.linalg.norm(a[-1,14:16]-a[-1,19:21]))
    return row, data


def main(root, source):
    rows = []
    for case in sorted(root.glob("*")):
        if not (source/case.name/"real.npz").is_file():
            continue
        ref = np.load(source/case.name/"real.npz")
        for trial in sorted(case.glob("*/result.npz")):
            folder = trial.parent
            row, data = read_trial(folder, ref)
            np.savez_compressed(folder/"finger_metrics.npz", **data)
            rows.append(row)
        if len({r["sdk_velocity_sha256"] for r in rows if r["case"] == case.name}) > 1:
            raise ValueError(f"Velocity inputs differ within {case}")
    with (root/"metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    args = p.parse_args()
    main(args.root, args.source)
