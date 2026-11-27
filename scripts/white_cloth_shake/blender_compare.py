"""Export link geometry and assemble synchronized Blender renders."""

import json
from pathlib import Path
import subprocess

import numpy as np

from .prepare import DT, sha, write_json

LABELS = {"physx": "PhysX XPBD", "vbd": "Newton VBD", "agipc": "Newton AGIPC"}


def export_robot(out):
    from pxr import Usd
    from src.placement_analysis.usd_export import export_robot_glb
    from src.simulation_config.robot_profile import default_robot_profile

    profile = default_robot_profile()
    motion = out / "physx/shake/motion.npz"
    if not motion.is_file():
        motion = out / "vbd/shake/motion.npz"
    with np.load(motion) as cache:
        return export_robot_glb(
            Usd.Stage.Open(str(profile.model_path)),
            profile.root_path,
            cache["body_names"].tolist(),
            out / "render_robot.glb",
        )


def compose(out, *, stiffgipc=False):
    trajectory = sha(out / "trajectory.npz")
    meta = json.loads((out / "asset.json").read_text())
    if meta["asset_name"] != "navy_towel":
        raise ValueError("Expected the navy towel")
    metrics, inputs, filters = {}, [], []
    with np.load(out / "trajectory.npz") as data:
        phases = data["phase"]
    count = len(range(0, len(phases), 5))
    pad_traces = []
    labels = {"stiffgipc": "StiffGIPC", "vbd": "Newton VBD"} if stiffgipc else LABELS
    for i, (key, label) in enumerate(labels.items()):
        case = out / key / "shake"
        status = json.loads((case / "status.json").read_text())
        if (
            status["backend"] != key
            or status["mode"] != "shake"
            or status["trajectory_sha256"] != trajectory
            or status["status"] != "completed"
            or status["step"] != len(phases)
        ):
            raise ValueError(f"Incomplete or mismatched {key} simulation")
        with (case / "metrics.jsonl").open() as file:
            rows = [json.loads(line) for line in file]
        if len(rows) != len(phases) or any(
            r["step"] != j + 1 or r["phase"] != phases[j] for j, r in enumerate(rows)
        ):
            raise ValueError(f"Trace and trajectory disagree for {key}")
        if stiffgipc:
            pad_traces.append(np.array([[*r["pad_center_m"], r["pad_gap_m"]] for r in rows]))
        m = dict(status["metrics"])
        if stiffgipc:
            m["final_mean_height_above_table_m"] = rows[-1]["mean_z_m"] - meta["table_bounds"][1][2]
        if stiffgipc and status["physics_asset_sha256"] != sha(out / "navy_towel_vbd.usda"):
            raise ValueError(f"Mismatched towel USD for {key}")
        if key == "stiffgipc":
            m["solver_statistics"] = status["stiffgipc"]
        if key == "agipc":
            m["solver_statistics"] = status["agipc"]
        start = int(np.flatnonzero(phases == "shake")[0])
        m["pre_shake_clearance_m"] = rows[start - 1]["whole_clearance_m"]
        closed = next(row for row in reversed(rows) if row["phase"] == "close")
        table_center = np.mean(meta["table_bounds"], axis=0)[:2]
        m["pinch_xy_error_m"] = float(np.linalg.norm(closed["pad_center_m"][:2] - table_center))
        m["passed"] = bool(
            m["trial_pickup"]
            and m["shake_retained"]
            and m["whole_towel_airborne"]
            and m["released_after_lower"]
            and m["pre_shake_clearance_m"] >= 0.01
            and status["initial_bottom_clearance_m"] > 0
            and m["pinch_xy_error_m"] <= 0.015
        )
        video = case / "blender.mp4"
        rendered = json.loads((case / "blender.json").read_text())
        if (
            rendered["backend"] != key
            or rendered["trajectory_sha256"] != trajectory
            or rendered["motion_sha256"] != sha(case / "motion.npz")
            or rendered["video_sha256"] != sha(video)
            or rendered["robot_sha256"] != sha(out / "render_robot.glb")
        ):
            raise ValueError(f"Stale Blender render for {key}")
        m["render"] = rendered
        probe = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=nb_frames,width,height,avg_frame_rate",
                    "-of",
                    "json",
                    str(video),
                ]
            )
        )["streams"][0]
        if (int(probe["nb_frames"]), probe["width"], probe["height"], probe["avg_frame_rate"]) != (
            count,
            800,
            600,
            "20/1",
        ):
            raise ValueError(f"Unexpected Blender video format for {key}")
        inputs += ["-i", str(video)]
        filters.append(
            f"[{i}:v]pad=iw:ih+48:0:48:color=0x18232d,drawtext=text='{label}':"
            f"fontcolor=white:fontsize=23:x=18:y=10[v{i}]"
        )
        metrics[key] = m
    panels = "".join(f"[v{i}]" for i in range(len(labels)))
    stack = f"{panels}hstack=inputs={len(labels)}"
    if stiffgipc:
        display = {"settle": "Settle", "approach": "Approach", "close": "Close jaws", "trial": "Trial lift",
                   "lift": "Lift", "hold": "Hold", "shake": "Shake", "lower": "Lower", "release": "Release",
                   "retreat": "Retreat", "rest": "Rest"}
        sampled = phases[::5]
        changes = np.r_[0, np.flatnonzero(sampled[1:] != sampled[:-1]) + 1, count]
        for start, end in zip(changes[:-1], changes[1:]):
            stack += (f",drawtext=text='{display[sampled[start]]}':fontcolor=white:fontsize=21:"
                      f"x=w-tw-18:y=12:enable='between(n,{start},{end-1})'")
    filters.append(stack + "[v]")
    stem = "stiffgipc-vs-vbd" if stiffgipc else "blender-comparison"
    dest = out / f"{stem}.mp4"
    temp = out / f"{stem}.tmp.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            *inputs,
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(temp),
        ],
        check=True,
    )
    temp.replace(dest)
    report = dict(
        trajectory_sha256=trajectory,
        steps=len(phases),
        control_dt_s=DT,
        frames=count,
        fps=20,
        backends=metrics,
    )
    if stiffgipc:
        report["video_sha256"] = sha(dest)
        report["physics_asset_sha256"] = sha(out / "navy_towel_vbd.usda")
        diff = pad_traces[0] - pad_traces[1]
        report["max_measured_pad_center_delta_m"] = float(np.linalg.norm(diff[:, :3], axis=1).max())
        report["max_measured_pad_gap_delta_m"] = float(np.abs(diff[:, 3]).max())
    write_json(out / f"{stem}.json", report)
    return report
