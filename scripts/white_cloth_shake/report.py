"""Validate both traces and pair camera frames at the same simulation time."""
import json

import cv2
import numpy as np

from .measure import Recorder
from .prepare import DEMO_BACKENDS, DT, SETTLE_STEPS, SUBSTEPS, sha, write_json


def compare(out):
    trajectory_path = out / "trajectory.npz"
    digest = sha(trajectory_path)
    with np.load(trajectory_path) as trajectory:
        phases = trajectory["phase"]
    expected = {"settle": SETTLE_STEPS, "trial": int(np.flatnonzero(phases == "lift")[0]),
                "empty": len(phases), "shake": len(phases)}
    meta = json.loads((out / "asset.json").read_text())
    name = meta.get("asset_name", "white_cloth")
    runs = {}
    for backend in DEMO_BACKENDS:
        results = {}
        physics_digest = sha(out / f"{name}_vbd.usda")
        for mode in ("settle", "empty", "trial", "shake"):
            case = out / backend / mode
            status = json.loads((case / "status.json").read_text())
            if status["status"] != "completed" or status["step"] != expected[mode]:
                raise ValueError(f"Incomplete {backend}/{mode}")
            if status.get("physics_asset_sha256", physics_digest) != physics_digest:
                raise ValueError(f"Physics asset mismatch in {backend}/{mode}")
            if mode != "settle" and status["trajectory_sha256"] != digest:
                raise ValueError(f"Trajectory mismatch in {backend}/{mode}")
            with (case / "metrics.jsonl").open() as records:
                rows = [json.loads(line) for line in records]
            if len(rows) != status["step"] or any(r["step"] != i for i, r in enumerate(rows, 1)):
                raise ValueError(f"Missing or unordered trace in {backend}/{mode}")
            if mode != "settle" and [r["phase"] for r in rows] != list(phases[:len(rows)]):
                raise ValueError(f"Phase mismatch in {backend}/{mode}")
            results[mode] = Recorder.summarize(rows)
            if name == "navy_towel" and mode == "shake":
                closed = next(r for r in reversed(rows) if r["phase"] == "close")
                center_xy = np.asarray(meta["table_bounds"]).mean(axis=0)[:2]
                results[mode]["pinch_xy_error_m"] = float(np.linalg.norm(closed["pad_center_m"][:2] - center_xy))
        results["video_sha256"] = sha(out / backend / "shake/demo.mp4")
        results["physics_asset_sha256"] = physics_digest
        results["passed"] = all((results["trial"]["trial_pickup"], results["shake"]["shake_retained"],
                                 results["shake"]["released_after_lower"]))
        if name == "navy_towel":
            shake_status = json.loads((out / backend / "shake/status.json").read_text())
            results["initial_bottom_clearance_m"] = shake_status["initial_bottom_clearance_m"]
            if backend == "vbd":
                trial_status = json.loads((out / backend / "trial/status.json").read_text())
                if not shake_status.get("coupling") or trial_status.get("coupling") != shake_status["coupling"]:
                    raise ValueError("Newton probe and shake must use the same recorded coupling")
                results["coupling"] = shake_status["coupling"]
            results["passed"] &= (results["initial_bottom_clearance_m"] > 0 and results["shake"]["whole_towel_airborne"]
                                  and results["shake"]["pinch_xy_error_m"] <= .015)
        runs[backend] = results
    count = comparison_video(out, phases)
    report = dict(source_sha256=meta["source_sha256"], trajectory_sha256=digest, steps=len(phases),
                  control_dt_s=DT, substeps=SUBSTEPS, physics_dt_s=DT / SUBSTEPS,
                  fps=20, frames=count, backends=runs)
    write_json(out / "comparison.json", report)
    return report


def comparison_video(out, phases):
    videos = [cv2.VideoCapture(str(out / b / "shake/demo.mp4")) for b in DEMO_BACKENDS]
    target = out / "comparison.mp4"
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), 20., (1600, 636))
    try:
        if not writer.isOpened() or any(not v.isOpened() for v in videos):
            raise ValueError("Camera video or comparison encoder unavailable")
        previous = [None, None]
        activity = [0., 0.]
        for step in range(0, len(phases), 5):
            tiles = []
            for j, (video, backend) in enumerate(zip(videos, DEMO_BACKENDS)):
                label = f"Newton {backend.upper()}"
                ok, frame = video.read()
                if not ok or frame.shape != (600, 800, 3):
                    raise ValueError(f"Missing {label} camera frame at step {step + 1}")
                thumb = cv2.resize(frame, (80, 60))
                if previous[j] is not None:
                    activity[j] = max(activity[j], cv2.absdiff(thumb, previous[j]).mean())
                previous[j] = thumb
                tile = cv2.copyMakeBorder(frame, 36, 0, 0, 0, cv2.BORDER_CONSTANT)
                legend = f"{label}     {(step + 1)*DT:5.2f} s     {phases[step]}"
                cv2.putText(tile, legend, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, .67, (240, 240, 240), 1, cv2.LINE_AA)
                tiles.append(tile)
            writer.write(np.hstack(tiles))
        if any(v.read()[0] for v in videos) or min(activity) <= .1:
            raise ValueError(f"Unexpected camera frame count or static footage: {activity}")
    finally:
        writer.release()
        for video in videos:
            video.release()
    return len(range(0, len(phases), 5))
