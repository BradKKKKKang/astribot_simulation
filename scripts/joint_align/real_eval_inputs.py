"""Prepare paired real HDF5 samples for the 100 Hz managed alignment test."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

TASKS = {"seal": ("put_seal_back", "wooden_seal_fixed"),
         "hammer": ("hammer_under_box_hit_cuboid", "hammer_under_box_fixed"),
         "towel": ("flatten_towel", "flatten_towel_fixed")}
PARTS = ("chassis", "torso", "arm_left", "gripper_left", "arm_right", "gripper_right", "head")
WIDTHS = (3, 4, 7, 1, 7, 1, 2)
CAMERAS = ("head_rgbd", "left_wrist_rgbd", "right_wrist_rgbd")


def segments(group, field):
    return [int(k[len(field) + 1:]) for k in sorted(group, key=lambda k: int(k.rsplit("_", 1)[1]))
            if k.startswith(field + "_")]


def stream(group, field):
    ids = segments(group, field)
    ts = np.concatenate([group[f"timestamp_{i}"][:] for i in ids])
    values = np.concatenate([group[f"{field}_{i}"][:] for i in ids])
    if len(ts) != len(values) or not len(ts) or not np.isfinite(ts).all() or not np.isfinite(values).all():
        raise ValueError(f"Invalid {group.name}/{field}")
    order = np.argsort(ts, kind="stable")
    return ts[order], values[order]


def timing(commands, states, start, end):
    result = {}
    for name, command, state in zip(PARTS, commands, states):
        row = {}
        for label, (ts, _) in (("command", command), ("state", state)):
            dt = np.diff(ts[(ts >= start) & (ts <= end)])
            if dt.size:
                row[label + "_median_ms"] = float(np.median(dt)*1000)
                row[label + "_max_gap_ms"] = float(dt.max()*1000)
        result[name] = row
    return result


def extract(path, dest, seconds, head_video=False):
    dest.mkdir(parents=True, exist_ok=False)
    with h5py.File(path) as f:
        raw = f["joints_dict"]
        commands, states, velocities = [], [], []
        for part, width in zip(PARTS, WIDTHS):
            g = raw["astribot_" + part]
            c, q, v = stream(g["command"], "command"), stream(g["states"], "position"), stream(g["states"], "velocity")
            if any(s[1].shape != (len(s[0]), width) for s in (c, q, v)):
                raise ValueError(f"Wrong DOF for {part}")
            commands.append(c)
            states.append(q)
            velocities.append(v)
        start = max(t[0] for t, _ in commands + states)
        end = min(t[-1] for t, _ in commands + states)
        steps = min(int(np.floor((end - start) * 100)), round(seconds * 100))
        if steps < 1:
            raise ValueError("No common sampling window")
        t = start + np.arange(steps + 1) / 100
        # Send the most recent measured setpoint at the START of each physics interval.
        cmd = np.column_stack([u[np.searchsorted(tu, t[:-1], side="right") - 1] for tu, u in commands])
        def interp(streams):
            return np.column_stack([np.interp(t, ts, col) for ts, arr in streams for col in arr.T])
        q, v = interp(states), interp(velocities)
        np.savez_compressed(dest / "real.npz", command=cmd, position=q, velocity=v, t=t-start)
        meta = {"file": path.name, "start_epoch_s": start, "samples": steps, "label": int(f.attrs.get("episode_success", -1)),
                "common_duration_s": end-start, "camera": {},
                "timing": timing(commands, states, start, t[-1])}
        for camera in CAMERAS:
            g = f["images_dict"][camera]["color"]
            stamps, locations = [], []
            for i in segments(g, "timestamp"):
                times = g[f"timestamp_{i}"][:]
                offsets = np.r_[0, np.cumsum(g[f"data_size_{i}"][:], dtype=np.int64)].astype(np.int64)
                stamps.extend(times)
                locations.extend((i, int(a), int(b)) for a, b in zip(offsets, offsets[1:]))
            stamps = np.asarray(stamps)
            if not len(stamps):
                raise ValueError(f"Missing {camera}")
            frames = {}
            if head_video and camera == "head_rgbd":
                from src.evaluation.demo import sample_due
                sample_steps = [n for n in range(steps + 1) if sample_due(n) or n == steps]
            else:
                sample_steps = range(0, steps + 1, 50)
            for n in sample_steps:
                j = int(np.argmin(abs(stamps - t[n])))
                if abs(stamps[j] - t[n]) > .06:
                    if head_video and camera == "head_rgbd":
                        raise ValueError(f"No synchronized head frame at step {n}")
                    continue
                i, a, b = locations[j]
                (dest / f"real_{camera}_{n:04}.jpg").write_bytes(g[f"data_{i}"][a:b].tobytes())
                frames[n] = round(float(stamps[j] - t[n]), 5)
            meta["camera"][camera] = frames
        (dest / "source.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("task", choices=TASKS)
    p.add_argument("episodes", type=int, nargs="+")
    p.add_argument("--seconds", type=float, default=40)
    p.add_argument("--head-video", action="store_true", help="extract head frames at managed recorder cadence")
    args = p.parse_args()
    name = f"real_eval-{TASKS[args.task][0]}-pi05_sync-id"
    for ep in args.episodes:
        filename = f"{name}_episode_abs_{ep}.hdf5"
        path = args.root / name / filename
        if not path.exists():
            path = args.root / filename
        extract(path, args.output / f"{args.task}{ep:02}", args.seconds, args.head_video)
