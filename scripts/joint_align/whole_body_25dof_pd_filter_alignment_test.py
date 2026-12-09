#!/usr/bin/env python3
"""Standalone 25-DOF PD/filter/gravity/gripper alignment test preserving atlas -> sdk -> ros2.

All tuned robot control parameters live exclusively inside this test script
(TUNED_25DOF_PARAMS) and are injected only into temporary per-trial experiment
YAML files. No global simulation parameter files (e.g.
config/astribot_s1/simulation_isaaclab_param.yaml or config/robots/astribot_s1.json)
are modified.

Pipeline preserved end-to-end:
    Real HDF5 100 Hz command -> Atlas/SDK (Astribot simulation_capture=True)
    -> ROS2 (/simulation/evaluation/control RawRequest, isolated ROS_DOMAIN_ID)
    -> astribot_simulation_integrate.py --managed-evaluation (IsaacLab 100 Hz)
    -> ROS2 snapshot (25-DOF joint states + 3 RGB cameras + GraspDiagnostics)

Usage (inside astribot-dev container):
    python scripts/joint_align/whole_body_25dof_pd_filter_alignment_test.py run \
        --case seal00 --hdf5 /path/to/put_seal_back_ep0.hdf5 \
        --scene-config config/experiments/evaluation/wooden_seal_fixed/pi05_sync-id/00.yaml \
        --out-dir outputs/evaluation/pd_filter_align_test \
        --profiles baseline tuned --domain-id 191 --gpu 1
"""

from __future__ import annotations

import argparse
import base64
import copy
import json
import math
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np

SIM_ROOT = Path(__file__).resolve().parents[2]
ATLAS_ROOT = SIM_ROOT.parent / "astribot_atlas"
SDK_ROS2_ROOT = SIM_ROOT.parent / "astribot_sdk_ros2"

PARTS_25 = (
    ("chassis", 3, ("chassis_x", "chassis_y", "chassis_yaw")),
    ("torso", 4, tuple(f"astribot_torso_joint_{i}" for i in range(1, 5))),
    ("arm_left", 7, tuple(f"astribot_arm_left_joint_{i}" for i in range(1, 8))),
    ("gripper_left", 1, ("astribot_gripper_left_joint_L1",)),
    ("arm_right", 7, tuple(f"astribot_arm_right_joint_{i}" for i in range(1, 8))),
    ("gripper_right", 1, ("astribot_gripper_right_joint_L1",)),
    ("head", 2, tuple(f"astribot_head_joint_{i}" for i in range(1, 3))),
)
ALL_25_NAMES = [n for _, _, ns in PARTS_25 for n in ns]
PART_SLICES = {
    "chassis": slice(0, 3),
    "torso": slice(3, 7),
    "arm_left": slice(7, 14),
    "gripper_left": slice(14, 15),
    "arm_right": slice(15, 22),
    "gripper_right": slice(22, 23),
    "head": slice(23, 25),
}
CAM_KEY_MAP = {
    "cam_high": "head_rgbd",
    "cam_left_wrist": "left_wrist_rgbd",
    "cam_right_wrist": "right_wrist_rgbd",
}

# ==============================================================================
# LOCAL TUNED 25-DOF ROBOT PARAMETERS (NEVER WRITTEN TO GLOBAL CONFIG FILES)
# ==============================================================================
# Scope: all 25 whole-body joints:
#   - Chassis (3 DOF): fixed base during tabletop tasks (real state - cmd = 0.000).
#   - Torso   (4 DOF): gravity over-comp & real lag alignment for j1/j3, crisp j2/j4.
#   - Head    (2 DOF): faster dynamic response matching real head_j1/j2 & reduced droop.
#   - Arms   (14 DOF): higher left-arm / right-arm stiffness to eliminate wrong-sign
#                      gravity sag on arm_left_j1/j2 and arm_right_j2/j4; matched arm_right_j1.
#   - Grippers(2 DOF): linear symmetric compliant PD (kp=85, kd=1.0, eff=3.5, vel=10,
#                      tau=4ms) preventing 40+ Nm over-pinch / fingertip wedging while
#                      eliminating release delay (+50ms -> 0ms) and L1-R1 asymmetry.
TUNED_25DOF_PARAMS: dict = {
    # --- Torso (4 DOF) ---
    "torso_joint_1_control": {
        "stiffness": 2400.0,
        "damping": 240.0,
        "effort_limit": 400.0,
        "gravity_compensation_scale": 1.55,
    },
    "torso_joint_2_control": {
        "stiffness": 3200.0,
        "damping": 280.0,
        "effort_limit": 400.0,
        "gravity_compensation_scale": 1.00,
    },
    "torso_joint_3_control": {
        "stiffness": 2400.0,
        "damping": 200.0,
        "effort_limit": 400.0,
        "gravity_compensation_scale": 2.08,
    },
    "torso_joint_4_control": {
        "stiffness": 1200.0,
        "damping": 55.0,
        "effort_limit": 400.0,
        "gravity_compensation_scale": 0.0,
    },
    # --- Head (2 DOF) ---
    "head_joint_1_control": {
        "stiffness": 1600.0,
        "damping": 24.0,
        "effort_limit": 400.0,
    },
    "head_joint_2_control": {
        "stiffness": 2000.0,
        "damping": 36.0,
        "effort_limit": 400.0,
    },
    # --- Left Arm (7 DOF) ---
    "arm_left_joint_1_control": {"stiffness": 8000.0, "damping": 100.0, "effort_limit": 400.0},
    "arm_left_joint_2_control": {"stiffness": 8000.0, "damping": 100.0, "effort_limit": 400.0},
    "arm_left_joint_3_control": {"stiffness": 4800.0, "damping": 60.0, "effort_limit": 400.0},
    "arm_left_joint_4_control": {"stiffness": 6400.0, "damping": 70.0, "effort_limit": 400.0},
    "arm_left_joint_5_control": {"stiffness": 2400.0, "damping": 30.0, "effort_limit": 400.0},
    "arm_left_joint_6_control": {"stiffness": 3600.0, "damping": 45.0, "effort_limit": 400.0},
    "arm_left_joint_7_control": {"stiffness": 2800.0, "damping": 32.0, "effort_limit": 400.0},
    # --- Right Arm (7 DOF) ---
    "arm_right_joint_1_control": {"stiffness": 1500.0, "damping": 34.0, "effort_limit": 400.0},
    "arm_right_joint_2_control": {"stiffness": 6400.0, "damping": 80.0, "effort_limit": 400.0},
    "arm_right_joint_3_control": {"stiffness": 2800.0, "damping": 38.0, "effort_limit": 400.0},
    "arm_right_joint_4_control": {"stiffness": 6400.0, "damping": 80.0, "effort_limit": 400.0},
    "arm_right_joint_5_control": {"stiffness": 2400.0, "damping": 30.0, "effort_limit": 400.0},
    "arm_right_joint_6_control": {"stiffness": 3600.0, "damping": 45.0, "effort_limit": 400.0},
    "arm_right_joint_7_control": {"stiffness": 3200.0, "damping": 40.0, "effort_limit": 400.0},
    # --- Grippers (2 DOF -> 12 coupled revolute joints) ---
    "gripper_left_control": {
        "stiffness": 85.0,
        "damping": 1.0,
        "effort_limit": 3.5,
        "velocity_limit_sim": 10.0,
    },
    "gripper_right_control": {
        "stiffness": 85.0,
        "damping": 1.0,
        "effort_limit": 3.5,
        "velocity_limit_sim": 10.0,
    },
    # --- Joint Command Filters (all 22 actuated feedback joints) ---
    "joint_command_filters": {
        "astribot_torso_joint_1": {"time_constant_s": 0.080, "velocity_lookahead_s": 0.0},
        "astribot_torso_joint_2": {"time_constant_s": 0.025, "velocity_lookahead_s": 0.0},
        "astribot_torso_joint_3": {"time_constant_s": 0.085, "velocity_lookahead_s": 0.0},
        "astribot_torso_joint_4": {"time_constant_s": 0.250, "velocity_lookahead_s": 0.0},
        "astribot_head_joint_1": {"time_constant_s": 0.220, "velocity_lookahead_s": 0.0},
        "astribot_head_joint_2": {"time_constant_s": 0.280, "velocity_lookahead_s": 0.0},
        "astribot_arm_left_joint_1": {"time_constant_s": 0.0, "velocity_lookahead_s": 0.0},
        "astribot_arm_left_joint_2": {"time_constant_s": 0.004, "velocity_lookahead_s": 0.0},
        "astribot_arm_left_joint_3": {"time_constant_s": 0.004, "velocity_lookahead_s": 0.0},
        "astribot_arm_left_joint_4": {"time_constant_s": 0.0, "velocity_lookahead_s": 0.0},
        "astribot_arm_left_joint_5": {"time_constant_s": 0.0, "velocity_lookahead_s": 0.0},
        "astribot_arm_left_joint_6": {"time_constant_s": 0.0, "velocity_lookahead_s": 0.0},
        "astribot_arm_left_joint_7": {"time_constant_s": 0.0, "velocity_lookahead_s": 0.0},
        "astribot_arm_right_joint_1": {"time_constant_s": 0.0, "velocity_lookahead_s": 0.0},
        "astribot_arm_right_joint_2": {"time_constant_s": 0.004, "velocity_lookahead_s": 0.0},
        "astribot_arm_right_joint_3": {"time_constant_s": 0.0, "velocity_lookahead_s": 0.0},
        "astribot_arm_right_joint_4": {"time_constant_s": 0.0, "velocity_lookahead_s": 0.0},
        "astribot_arm_right_joint_5": {"time_constant_s": 0.008, "velocity_lookahead_s": 0.0},
        "astribot_arm_right_joint_6": {"time_constant_s": 0.0, "velocity_lookahead_s": 0.0},
        "astribot_arm_right_joint_7": {"time_constant_s": 0.0, "velocity_lookahead_s": 0.0},
        "astribot_gripper_left_joint_L1": {"time_constant_s": 0.004, "velocity_lookahead_s": 0.0},
        "astribot_gripper_right_joint_L1": {"time_constant_s": 0.008, "velocity_lookahead_s": 0.0},
    },
}

# ==============================================================================
# ROUND-2 TUNED 25-DOF PARAMETERS (HEAD/ARM GRAV COMP + CALIBRATED GRIPPER & SCENE)
# ==============================================================================
# Requires opt-in gravity_compensation_scale support for head/arm in
# AstribotIsaacLabEnv (default 0.0 -> zero effect on global production configs).
TUNED_V2_25DOF_PARAMS: dict = copy.deepcopy(TUNED_25DOF_PARAMS)
TUNED_V2_25DOF_PARAMS.update(
    {
        # Slight torso rebalance now that arm_left_j1 reproduces its real -0.22 deg offset
        "torso_joint_1_control": {
            "stiffness": 2400.0,
            "damping": 240.0,
            "effort_limit": 400.0,
            "gravity_compensation_scale": 1.48,
        },
        "torso_joint_3_control": {
            "stiffness": 2400.0,
            "damping": 200.0,
            "effort_limit": 400.0,
            "gravity_compensation_scale": 2.02,
        },
        # Head pitch opt-in gravity over-comp: reproduces real -1.36 deg static droop
        # (and eliminates remaining ~19 px vertical shift in head_rgbd!)
        "head_joint_2_control": {
            "stiffness": 200.0,
            "damping": 12.0,
            "effort_limit": 400.0,
            "gravity_compensation_scale": 4.25,
        },
        # Arm opt-in gravity comp: eliminates wrong-sign passive gravity sag on arm_left_j1/j2/j4
        # and arm_right_j2/j4, matching real arm_left_j1 (-0.22 deg) without extreme stiffness
        "arm_left_joint_1_control": {
            "stiffness": 3200.0,
            "damping": 45.0,
            "effort_limit": 400.0,
            "gravity_compensation_scale": 3.20,
        },
        "arm_left_joint_2_control": {
            "stiffness": 3200.0,
            "damping": 45.0,
            "effort_limit": 400.0,
            "gravity_compensation_scale": 1.00,
        },
        "arm_left_joint_4_control": {
            "stiffness": 4800.0,
            "damping": 60.0,
            "effort_limit": 400.0,
            "gravity_compensation_scale": 1.00,
        },
        "arm_right_joint_2_control": {
            "stiffness": 3200.0,
            "damping": 55.0,
            "effort_limit": 400.0,
            "gravity_compensation_scale": 1.00,
        },
        "arm_right_joint_4_control": {
            "stiffness": 4800.0,
            "damping": 60.0,
            "effort_limit": 400.0,
            "gravity_compensation_scale": 1.00,
        },
        # Refined compliant gripper damping (kd=1.5) for rock-solid wooden_seal round-trip
        "gripper_left_control": {
            "stiffness": 90.0,
            "damping": 1.5,
            "effort_limit": 4.0,
            "velocity_limit_sim": 10.0,
        },
        "gripper_right_control": {
            "stiffness": 90.0,
            "damping": 1.5,
            "effort_limit": 4.0,
            "velocity_limit_sim": 10.0,
        },
    }
)
TUNED_V2_25DOF_PARAMS["joint_command_filters"]["astribot_head_joint_2"] = {
    "time_constant_s": 0.220,
    "velocity_lookahead_s": 0.0,
}

# Local per-trial calibration overrides applied only in tuned_v2 (no global file edits):
#   - radians_per_percent=0.0103: exact inner pad contact (1.008 rad) matches real empty-close 97.8%
#   - wooden_seal scale=1.0454545455 (0.115/0.11): matches real head_rgbd visual diameter (114.8 vs 111.5 px, +4.5%)
#     and real grasp handle width (~20-26 mm -> stops closer to real 79.3%)
#   - hammer00 cover_left (+ hammer underneath): shifted laterally by table_dxy=[-0.04018, +0.01726]
#     so cover_left centerline aligns with real grasp TCP & real head/left_wrist camera frames
TUNED_V2_EXTRA_OVERRIDES: dict = {
    "gripper_radians_per_percent": 0.0103,
    "scene_overrides_by_case": {
        "seal00": {
            "wooden_seal": {"scale": [1.0454545455, 1.0454545455, 1.0454545455]},
        },
        "hammer00": {
            "cover_left": {"placement": {"xy": [0.17537, -0.05803]}},
            "hammer": {"placement": {"xy": [0.17766, -0.05608]}},
        },
    },
}

PROFILES: dict[str, dict] = {
    "baseline": {},
    "tuned": TUNED_25DOF_PARAMS,
    "tuned_v2": TUNED_V2_25DOF_PARAMS,
}


# ==============================================================================
# STEP 1: EXTRACT REAL HDF5 TO 100 HZ NPZ + REFERENCE CAMERA FRAMES
# ==============================================================================
def extract_real_hdf5(hdf5_path: Path, out_dir: Path, image_steps: list[int], max_steps: int) -> Path:
    """Resample real HDF5 command/state to 100 Hz grid and extract timestamp-matched real images."""
    import cv2
    import h5py

    out_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(hdf5_path, "r") as f:
        t0, t1 = -1e18, 1e18
        raw = {}
        for part, dim, _ in PARTS_25:
            gp = f"joints_dict/astribot_{part}"
            if f"{gp}/states" not in f:
                raw[part] = None
                continue
            gs, gc = f[f"{gp}/states"], f[f"{gp}/command"]
            cs = sorted(int(k.split("_")[1]) for k in gs.keys() if k.startswith("timestamp_"))
            cc = sorted(int(k.split("_")[1]) for k in gc.keys() if k.startswith("timestamp_"))
            ts = np.concatenate([gs[f"timestamp_{c}"][:] for c in cs])
            ps = np.concatenate([gs[f"position_{c}"][:] for c in cs], axis=0)
            vs = (
                np.concatenate([gs[f"velocity_{c}"][:] for c in cs], axis=0)
                if f"velocity_{cs[0]}" in gs
                else np.zeros_like(ps)
            )
            tc = np.concatenate([gc[f"timestamp_{c}"][:] for c in cc])
            pc = np.concatenate([gc[f"command_{c}"][:] for c in cc], axis=0)
            _, us = np.unique(ts, return_index=True)
            _, uc = np.unique(tc, return_index=True)
            ts, ps, vs = ts[us], ps[us], vs[us]
            tc, pc = tc[uc], pc[uc]
            t0 = max(t0, float(ts[0]), float(tc[0]))
            t1 = min(t1, float(ts[-1]), float(tc[-1]))
            raw[part] = (ts, ps, vs, tc, pc)

        t_grid = np.arange(t0, t1, 0.01)
        if max_steps and len(t_grid) > max_steps + 1:
            t_grid = t_grid[: max_steps + 1]
        n = len(t_grid)
        pos = np.zeros((n, 25), dtype=np.float64)
        vel = np.zeros((n, 25), dtype=np.float64)
        cmd = np.zeros((n, 25), dtype=np.float64)
        col = 0
        for part, dim, _ in PARTS_25:
            if raw[part] is not None:
                ts, ps, vs, tc, pc = raw[part]
                for d in range(dim):
                    pos[:, col + d] = np.interp(t_grid, ts, ps[:, d])
                    vel[:, col + d] = np.interp(t_grid, ts, vs[:, d])
                    cmd[:, col + d] = np.interp(t_grid, tc, pc[:, d])
            col += dim

        # Save real camera frames matched to requested 100 Hz step indices
        saved_frames = {}
        for cam in ("head_rgbd", "left_wrist_rgbd", "right_wrist_rgbd"):
            if f"images_dict/{cam}/color" not in f:
                continue
            g = f[f"images_dict/{cam}/color"]
            chunks = sorted(int(k.split("_")[1]) for k in g.keys() if k.startswith("timestamp_"))
            ts_list, meta = [], []
            for c in chunks:
                ct = g[f"timestamp_{c}"][:]
                sz = g[f"data_size_{c}"][:]
                offs = np.cumsum(np.r_[0, sz[:-1]])
                for i in range(len(ct)):
                    ts_list.append(float(ct[i]))
                    meta.append((c, int(offs[i]), int(sz[i])))
            ts_arr = np.asarray(ts_list, dtype=np.float64)
            for sidx in image_steps:
                if sidx >= n:
                    continue
                target_t = float(t_grid[sidx])
                best = int(np.argmin(np.abs(ts_arr - target_t)))
                c, off, sz = meta[best]
                raw_bytes = g[f"data_{c}"][off : off + sz].tobytes()
                img = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                out_img = out_dir / f"real_{cam}_{sidx:04d}.jpg"
                cv2.imwrite(str(out_img), img)
                saved_frames[f"{cam}_{sidx:04d}"] = round(float(ts_arr[best] - target_t), 4)

    npz_path = out_dir / "real_100hz.npz"
    np.savez_compressed(
        npz_path,
        time_s=t_grid - t_grid[0],
        position=pos,
        velocity=vel,
        command=cmd,
        hdf5=str(hdf5_path),
    )
    (out_dir / "extract_meta.json").write_text(
        json.dumps(
            {
                "hdf5": str(hdf5_path),
                "steps": n - 1,
                "duration_s": round(float(t_grid[-1] - t_grid[0]), 3),
                "image_steps": [s for s in image_steps if s < n],
                "image_time_delta_s": saved_frames,
            },
            indent=2,
        )
    )
    return npz_path


# ==============================================================================
# STEP 2: GENERATE ISOLATED PER-TRIAL EXPERIMENT YAML (NO GLOBAL EDITS)
# ==============================================================================
def configure_trial(
    scene_config: Path,
    real_npz: Path,
    trial_dir: Path,
    profile_name: str,
    max_steps: int,
) -> Path:
    import yaml

    sys.path.insert(0, str(SIM_ROOT))
    from src.simulation_config.experiment_config import fingerprint, resolve_experiment
    from src.simulation_config.robot_profile import build_simulation_config

    layout = scene_config.resolve()
    spec = yaml.safe_load(layout.read_text())
    for key in ("robot", "scene", "robot_placement", "task"):
        if isinstance(spec.get(key), dict) and "ref" in spec[key]:
            spec[key]["ref"] = str((layout.parent / spec[key]["ref"]).resolve())

    real = np.load(real_npz)
    q0 = real["position"][0]
    init_pose = {
        "joint_targets_rad": {
            "astribot_" + p: q0[PART_SLICES[p]].tolist()
            for p in ("torso", "arm_left", "arm_right", "head")
        },
        "gripper_percent": {
            side: float(np.clip(q0[PART_SLICES["gripper_" + side]][0], 0.0, 100.0))
            for side in ("left", "right")
        },
    }

    sections = resolve_experiment(layout)["sections"]
    task = copy.deepcopy(sections["task"])
    task["initial_pose"] = init_pose
    spec["task"] = task

    robot = copy.deepcopy(sections["robot"])
    overrides = copy.deepcopy(PROFILES[profile_name])
    if "joint_command_filters" in overrides:
        base_filters = build_simulation_config(robot)["joint_command_filters"]
        for jn, change in overrides["joint_command_filters"].items():
            base_filters[jn].update(change)
        overrides["joint_command_filters"] = base_filters
    robot.setdefault("simulation_overrides", {}).update(overrides)
    if profile_name == "tuned_v2":
        rpp = TUNED_V2_EXTRA_OVERRIDES.get("gripper_radians_per_percent")
        if rpp is not None:
            for side in ("left", "right"):
                robot["grippers"][side]["radians_per_percent"] = float(rpp)
        case_name = trial_dir.parent.name
        scene_ov = TUNED_V2_EXTRA_OVERRIDES.get("scene_overrides_by_case", {}).get(case_name)
        if scene_ov:
            def _deep_merge(dst: dict, src: dict) -> dict:
                for k, v in src.items():
                    if isinstance(v, dict) and isinstance(dst.get(k), dict):
                        _deep_merge(dst[k], v)
                    else:
                        dst[k] = copy.deepcopy(v)
                return dst

            scene_spec = spec["scene"]
            objs_ov = scene_spec.setdefault("overrides", {}).setdefault("objects", {})
            for oname, ochange in scene_ov.items():
                _deep_merge(objs_ov.setdefault(oname, {}), ochange)
    spec["robot"] = robot

    n_cmd = min(len(real["command"]) - 1, max_steps) if max_steps else (len(real["command"]) - 1)
    spec["runtime"]["evaluation"]["episodes"] = 1
    spec["runtime"]["evaluation"]["max_steps"] = int(n_cmd)
    spec["name"] = f"pd_filter_align_{trial_dir.parent.name}_{profile_name}"
    spec["output"]["root"] = str((trial_dir / "physics").resolve())

    trial_dir.mkdir(parents=True, exist_ok=True)
    exp_yaml = trial_dir / "experiment.yaml"
    exp_yaml.write_text(yaml.safe_dump(spec, sort_keys=False))
    fp = fingerprint(resolve_experiment(exp_yaml)["sections"])
    (trial_dir / "fingerprint.txt").write_text(fp)
    return exp_yaml


# ==============================================================================
# STEP 3: ATLAS -> SDK -> ROS2 REPLAY WORKER (RUN INSIDE ATLAS PYTHON ENV)
# ==============================================================================
def replay_worker(real_npz: Path, trial_dir: Path, image_steps: list[int], max_steps: int) -> None:
    """Replay exact 100 Hz real commands through Atlas SimulationRPC + Astribot SDK over ROS2."""
    from astribot_eval.simulation.episode import validate_snapshot
    from astribot_eval.simulation.rpc import SimulationRPC, validate_description
    from astribot_sdk.core.astribot_api.astribot_client import Astribot

    if os.environ.get("ROS_LOCALHOST_ONLY") != "1" or not os.environ.get("ROS_DOMAIN_ID"):
        raise RuntimeError("Isolated ROS_LOCALHOST_ONLY=1 and ROS_DOMAIN_ID are required")

    rpc = SimulationRPC(timeout_s=120.0)
    sdk = None
    identity = None
    step = 0
    real = np.load(real_npz)
    img_set = set(image_steps)
    positions, velocities, sent_cmds = [], [], []

    def record(snap: dict, step_idx: int) -> None:
        positions.append(
            np.concatenate([snap["joints"]["astribot_" + p]["position"] for p, _, _ in PARTS_25])
        )
        velocities.append(
            np.concatenate([snap["joints"]["astribot_" + p]["velocity"] for p, _, _ in PARTS_25])
        )
        for cam_key, payload in snap.get("images", {}).items():
            cname = CAM_KEY_MAP.get(cam_key, cam_key)
            (trial_dir / f"sim_{cname}_{step_idx:04d}.jpg").write_bytes(
                base64.b64decode(payload["data_base64"])
            )

    try:
        desc = validate_description(rpc.call("describe"))
        expected_fp = (trial_dir / "fingerprint.txt").read_text().strip()
        if desc["config_fingerprint"] != expected_fp:
            raise RuntimeError(
                f"Live simulation config fingerprint mismatch: {desc['config_fingerprint']} != {expected_fp}"
            )
        identity = {
            "run_id": "pdalign-" + uuid.uuid4().hex[:12],
            "episode_id": 1,
            "config_fingerprint": desc["config_fingerprint"],
        }

        def check_snap(snap, expect_images: bool, sid: int):
            return validate_snapshot(
                snap, parts=desc["parts"], images=expect_images, step_id=sid, **identity
            )

        res = rpc.call(
            "reset",
            step_id=0,
            payload={"seed": desc["evaluation"]["seed"]},
            **identity,
        )
        snap = check_snap(res["snapshot"], True, 0)
        record(snap, 0)

        sdk = Astribot(freq=100.0, simulation_capture=True)
        capture = sdk.astribot_interface.simulation_capture
        sdk.set_head_follow_effector(False)
        capture.anchor(snap["joints"])

        sdk_part_names = ["astribot_" + p for p, _, _ in PARTS_25[1:]]
        n_steps = min(desc["evaluation"]["max_steps"], len(real["command"]) - 1)
        if max_steps:
            n_steps = min(n_steps, max_steps)

        t_start = time.monotonic()
        for idx in range(n_steps):
            # Command at step k=idx+1 drives transition from state[idx] -> state[idx+1]
            target = real["command"][idx + 1]
            values = [target[PART_SLICES[p]].tolist() for p, _, _ in PARTS_25[1:]]
            with capture.lock:
                capture.collected = {}
                capture.collecting = True
                try:
                    sdk.set_joints_position(
                        sdk_part_names,
                        values,
                        control_way="direct",
                        use_wbc=False,
                        add_default_torso=False,
                    )
                    if set(capture.collected) != set(sdk_part_names):
                        raise RuntimeError(
                            f"SDK capture incomplete: {sorted(capture.collected)} != {sorted(sdk_part_names)}"
                        )
                    cmd_payload = {
                        name: {
                            "joint_names": desc["parts"][name]["joint_names"],
                            "position": list(capture.collected[name][0]),
                            "velocity": list(capture.collected[name][1]),
                        }
                        for name in sdk_part_names
                    }
                finally:
                    capture.collecting = False

            step = idx + 1
            want_img = step in img_set
            step_res = rpc.call(
                "step",
                step_id=step,
                payload={"dt": 0.01, "commands": cmd_payload, "capture_images": want_img},
                **identity,
            )
            snap = check_snap(step_res["snapshot"], want_img, step)
            capture.bind_feedback(snap["joints"])
            record(snap, step)
            sent_cmds.append(
                np.concatenate([cmd_payload[name]["position"] for name in sdk_part_names])
            )
            if step % 500 == 0 or step == n_steps:
                dt_wall = time.monotonic() - t_start
                print(
                    f"[atlas->sdk->ros2] step {step}/{n_steps} ({dt_wall:.1f}s)",
                    flush=True,
                )
            if snap["terminal"]["done"]:
                break

        np.savez_compressed(
            trial_dir / "sim_result.npz",
            position=np.asarray(positions, dtype=np.float64),
            velocity=np.asarray(velocities, dtype=np.float64),
            sdk_command=np.asarray(sent_cmds, dtype=np.float64),
        )
    finally:
        try:
            if identity is not None:
                rpc.call("stop", step_id=step, payload={"reason": "aborted"}, **identity)
        except Exception:
            pass
        try:
            if sdk is not None:
                sdk.shutdown()
        finally:
            rpc.close()


# ==============================================================================
# STEP 4: EVALUATION & CAMERA / PHYSICS SCORING
# ==============================================================================
def _left_tcp_base(q25: np.ndarray) -> np.ndarray:
    import xml.etree.ElementTree as ET
    from scipy.spatial.transform import Rotation

    urdf = SIM_ROOT / "astribot_descriptions/urdf/astribot_s1_urdf/astribot_whole_body_with_head.urdf"
    joints = ET.parse(urdf).getroot().findall("joint")
    parent = {j.find("child").get("link"): j for j in joints}
    profile = json.loads((SIM_ROOT / "config/robots/astribot_s1.json").read_text())
    tcp = profile["tcp"]["left"]
    xyz = np.broadcast_to(np.asarray(tcp["position"], dtype=np.float64), (len(q25), 3)).copy()
    link = tcp["body"]
    j_idx = {
        name: i
        for part in profile["parts"]
        for name, i in zip(part["feedback_joints"], part["command_indices"])
    }
    while link != profile["base_body"]:
        j = parent[link]
        if j.get("type") == "revolute":
            axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
            xyz = Rotation.from_rotvec(q25[:, j_idx[j.get("name")], None] * axis).apply(xyz)
        o = j.find("origin")
        xyz = (
            Rotation.from_euler("xyz", np.fromstring(o.get("rpy"), sep=" ")).apply(xyz)
            + np.fromstring(o.get("xyz"), sep=" ")
        )
        link = j.find("parent").get("link")
    return xyz


def evaluate_trial(case_dir: Path, trial_dir: Path) -> dict:
    import cv2

    real = np.load(case_dir / "real_100hz.npz")
    sim = np.load(trial_dir / "sim_result.npz")
    q_sim = sim["position"]
    n = len(q_sim) - 1
    q_real = real["position"][: n + 1]
    cmd_real = real["command"][1 : n + 1]
    cmd_sdk = sim["sdk_command"][:n]

    # Verify exact command delivery through atlas -> sdk -> ros2 -> isaaclab
    sdk_cmd_max_diff = float(np.max(np.abs(cmd_sdk - cmd_real[:, 3:])))
    trace_files = list((trial_dir / "physics").glob("run-*/episode-*/steps.jsonl"))
    rpp_left = 0.01
    exp_yaml_path = trial_dir / "experiment.yaml"
    if exp_yaml_path.exists():
        import yaml

        exp_cfg = yaml.safe_load(exp_yaml_path.read_text()) or {}
        rpp_left = float(
            exp_cfg.get("robot", {})
            .get("grippers", {})
            .get("left", {})
            .get("radians_per_percent", 0.01)
        )
    isaac_cmd_max_diff = None
    diag_summary = {}
    if trace_files:
        trace_path = trace_files[0]
        jnames = None
        max_asym, max_splay, max_fn = 0.0, 0.0, 0.0
        obj_traj: dict[str, list[list[float]]] = {}
        cmd_diffs = []
        cmd_idx = 0
        with trace_path.open() as fh:
            for line in fh:
                r = json.loads(line)
                ev = r.get("event")
                if ev == "command":
                    cvec = np.concatenate(
                        [r["commands"]["astribot_" + p]["position"] for p, _, _ in PARTS_25[1:]]
                    )
                    if cmd_idx < len(cmd_sdk):
                        cmd_diffs.append(float(np.max(np.abs(cvec - cmd_sdk[cmd_idx]))))
                    cmd_idx += 1
                elif ev == "state":
                    gd = r.get("diagnostics") or {}
                    if not jnames and "joint_names" in gd:
                        jnames = gd["joint_names"]
                    if jnames and "joints" in gd:
                        pos = gd["joints"]["position"]
                        il1 = jnames.index("astribot_gripper_left_joint_L1")
                        ir1 = jnames.index("astribot_gripper_left_joint_R1")
                        il11 = jnames.index("astribot_gripper_left_joint_L11")
                        ir11 = jnames.index("astribot_gripper_left_joint_R11")
                        l1, r1 = -pos[il1] / rpp_left, pos[ir1] / rpp_left
                        l11, r11 = pos[il11] / rpp_left, -pos[ir11] / rpp_left
                        max_asym = max(max_asym, abs(l1 - r1))
                        max_splay = max(max_splay, abs(l11 - l1), abs(r11 - r1))
                    cts = gd.get("contacts", {})
                    if isinstance(cts, dict):
                        for k, v in cts.items():
                            if "left_Link_" in k and isinstance(v, dict):
                                for pair in v.get("pairs", []):
                                    max_fn = max(max_fn, float(pair.get("normal_force_sum_n", 0.0)))
                    for oname, opose in gd.get("objects", {}).items():
                        obj_traj.setdefault(oname, []).append(opose[:3])
        isaac_cmd_max_diff = max(cmd_diffs) if cmd_diffs else None
        diag_summary = {
            "trace_commands": cmd_idx,
            "max_gripper_L1_R1_asym_pct": round(max_asym, 3),
            "max_gripper_L11_L1_splay_pct": round(max_splay, 3),
            "max_left_finger_contact_fn_n": round(max_fn, 3),
        }
        if "wooden_seal" in obj_traj and len(obj_traj["wooden_seal"]) > 10:
            arr = np.asarray(obj_traj["wooden_seal"])
            i14 = min(1400, len(arr) - 1)
            # Fixed-scene blue pad center (0.768, -0.026) and green_left center (0.531, 0.383)
            d_blue = math.hypot(arr[i14, 0] - 0.768, arr[i14, 1] - (-0.026)) * 100.0
            d_green = math.hypot(arr[-1, 0] - 0.531, arr[-1, 1] - 0.383) * 100.0
            diag_summary["wooden_seal"] = {
                "init_xyz": np.round(arr[0], 4).tolist(),
                "max_z_m": round(float(arr[:, 2].max()), 4),
                "at_14s_xyz": np.round(arr[i14], 4).tolist(),
                "end_xyz": np.round(arr[-1], 4).tolist(),
                "dist_to_blue_14s_cm": round(d_blue, 2),
                "dist_to_green_end_cm": round(d_green, 2),
                "returned_to_green_pad": bool(d_green < 11.0 and arr[-1, 2] > 0.785),
            }
        if "cover_left" in obj_traj and len(obj_traj["cover_left"]) > 10:
            arr = np.asarray(obj_traj["cover_left"])
            diag_summary["cover_left"] = {
                "init_xyz": np.round(arr[0], 4).tolist(),
                "max_lift_cm": round(float((arr[:, 2].max() - arr[0, 2]) * 100.0), 2),
                "max_xy_disp_cm": round(
                    float(np.max(np.hypot(arr[:, 0] - arr[0, 0], arr[:, 1] - arr[0, 1])) * 100.0),
                    2,
                ),
            }

    # Per-joint 25-DOF metrics
    diff = q_sim[1:] - q_real[1:]
    per_joint = []
    for i, name in enumerate(ALL_25_NAMES):
        is_g = "gripper" in name
        is_c = "chassis" in name
        scale = 1.0 if (is_g or is_c) else 180.0 / math.pi
        unit = "%" if is_g else ("m/rad" if is_c else "deg")
        e = diff[:, i] * scale
        r_e = (q_real[1:, i] - cmd_real[:, i]) * scale
        s_e = None if is_c else (q_sim[1:, i] - cmd_sdk[:, i - 3]) * scale
        per_joint.append(
            {
                "joint": name,
                "unit": unit,
                "rmse_sim_vs_real": round(float(np.sqrt(np.mean(e**2))), 4),
                "bias_sim_vs_real": round(float(np.mean(e)), 4),
                "p95_sim_vs_real": round(float(np.percentile(np.abs(e), 95)), 4),
                "rmse_real_vs_cmd": round(float(np.sqrt(np.mean(r_e**2))), 4),
                "rmse_sim_vs_cmd": None if s_e is None else round(float(np.sqrt(np.mean(s_e**2))), 4),
            }
        )

    # 3D Left TCP error (mm)
    tcp_sim = _left_tcp_base(q_sim[1:])
    tcp_real = _left_tcp_base(q_real[1:])
    tcp_d = (tcp_sim - tcp_real) * 1000.0

    # Gripper release lag around first release (for seal)
    release_lag_ms = None
    if n >= 1250 and np.max(q_real[600:1050, 14]) > 70 and np.min(q_real[1100:1300, 14]) < 30:
        r50 = np.where(q_real[1050:1300, 14] <= 50.0)[0]
        s50 = np.where(q_sim[1050:1300, 14] <= 50.0)[0]
        if len(r50) and len(s50):
            release_lag_ms = int((s50[0] - r50[0]) * 10)

    # Camera alignment metrics & visual overlays
    cam_metrics = {}
    overlay_dir = trial_dir / "camera_overlays"
    overlay_dir.mkdir(exist_ok=True)
    for sim_img_path in sorted(trial_dir.glob("sim_*_*.jpg")):
        stem = sim_img_path.stem  # sim_<cam>_<step>
        rest = stem[4:]
        real_img_path = case_dir / f"real_{rest}.jpg"
        if not real_img_path.exists():
            continue
        im_r = cv2.imread(str(real_img_path))
        im_s = cv2.imread(str(sim_img_path))
        if im_r is None or im_s is None:
            continue
        if im_s.shape != im_r.shape:
            im_s = cv2.resize(im_s, (im_r.shape[1], im_r.shape[0]))
        gr = cv2.cvtColor(im_r, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gs = cv2.cvtColor(im_s, cv2.COLOR_BGR2GRAY).astype(np.float32)
        (dx, dy), resp = cv2.phaseCorrelate(gr, gs)
        mae = float(np.mean(np.abs(im_r.astype(np.float32) - im_s.astype(np.float32))))
        cam_metrics[rest] = {
            "phase_shift_sim_minus_real_px": [round(float(dx), 2), round(float(dy), 2)],
            "phase_response": round(float(resp), 3),
            "rgb_mae": round(mae, 2),
        }
        blend = (0.5 * im_r.astype(np.float32) + 0.5 * im_s.astype(np.float32)).astype(np.uint8)
        er = cv2.Canny(gr.astype(np.uint8), 50, 150)
        es = cv2.Canny(gs.astype(np.uint8), 50, 150)
        edge = np.zeros_like(im_r)
        edge[..., 2] = er  # Red = Real (BGR)
        edge[..., 0] = es  # Cyan = Sim
        edge[..., 1] = es
        panel = np.vstack([np.hstack([im_r, im_s]), np.hstack([blend, edge])])
        cv2.imwrite(str(overlay_dir / f"overlay_{rest}.jpg"), panel)

    deg = 180.0 / math.pi
    ang_cols = list(range(3, 14)) + list(range(15, 22)) + [23, 24]
    summary = {
        "steps": n,
        "pipeline_verification": {
            "chain": "atlas -> sdk (Astribot simulation_capture) -> ros2 (/simulation/evaluation/control) -> isaaclab",
            "sdk_vs_real_cmd_max_abs": sdk_cmd_max_diff,
            "isaac_vs_sdk_cmd_max_abs": isaac_cmd_max_diff,
        },
        "tcp_left_mm": {
            "rmse_3d": round(float(np.sqrt(np.mean(np.sum(tcp_d**2, axis=1)))), 2),
            "dx_mean": round(float(tcp_d[:, 0].mean()), 2),
            "dy_mean": round(float(tcp_d[:, 1].mean()), 2),
            "dz_mean": round(float(tcp_d[:, 2].mean()), 2),
            "dz_rmse": round(float(np.sqrt(np.mean(tcp_d[:, 2] ** 2))), 2),
        },
        "group_rmse_deg": {
            "all_20_angular": round(float(np.sqrt(np.mean((diff[:, ang_cols] * deg) ** 2))), 4),
            "torso_4dof": round(float(np.sqrt(np.mean((diff[:, 3:7] * deg) ** 2))), 4),
            "arm_left_7dof": round(float(np.sqrt(np.mean((diff[:, 7:14] * deg) ** 2))), 4),
            "arm_right_7dof": round(float(np.sqrt(np.mean((diff[:, 15:22] * deg) ** 2))), 4),
            "head_2dof": round(float(np.sqrt(np.mean((diff[:, 23:25] * deg) ** 2))), 4),
            "gripper_left_pct": round(float(np.sqrt(np.mean(diff[:, 14] ** 2))), 4),
            "gripper_right_pct": round(float(np.sqrt(np.mean(diff[:, 22] ** 2))), 4),
        },
        "gripper_release_50pct_lag_ms": release_lag_ms,
        "diagnostics": diag_summary,
        "cameras": cam_metrics,
        "per_joint_25dof": per_joint,
    }
    (trial_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


# ==============================================================================
# STEP 5: END-TO-END ORCHESTRATOR (ISOLATED ROS2 + GPU LAUNCHER)
# ==============================================================================
def run_trial_pipeline(
    case_dir: Path,
    scene_config: Path,
    profile_name: str,
    image_steps: list[int],
    max_steps: int,
    domain_id: int,
    gpu_id: int,
) -> dict:
    trial_dir = case_dir / profile_name
    if trial_dir.exists():
        import shutil
        shutil.rmtree(trial_dir)
    real_npz = case_dir / "real_100hz.npz"
    exp_yaml = configure_trial(scene_config, real_npz, trial_dir, profile_name, max_steps)

    fastdds_xml = SDK_ROS2_ROOT / "config/fastdds_loopback.xml"
    if not fastdds_xml.is_file():
        raise FileNotFoundError(f"Loopback FastDDS XML not found: {fastdds_xml}")

    sim_log = trial_dir / "simulator.log"
    atlas_log = trial_dir / "atlas_sdk_ros2.log"

    sim_cmd = (
        f"unset DISPLAY WAYLAND_DISPLAY; "
        f"export CUDA_VISIBLE_DEVICES={gpu_id} ROBOT_TYPE=S1 ROS_DOMAIN_ID={domain_id} "
        f"ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp "
        f"FASTRTPS_DEFAULT_PROFILES_FILE={fastdds_xml} FASTDDS_DEFAULT_PROFILES_FILE={fastdds_xml}; "
        f"cd {SIM_ROOT} && source .venv/activate-astribot.bash >/dev/null && "
        f"export ROS_DOMAIN_ID={domain_id} ROS_LOCALHOST_ONLY=1 "
        f"FASTRTPS_DEFAULT_PROFILES_FILE={fastdds_xml} FASTDDS_DEFAULT_PROFILES_FILE={fastdds_xml} && "
        f"exec python astribot_simulation_integrate.py --managed-evaluation --headless --no-viewer "
        f"--config {exp_yaml}"
    )

    img_arg = ",".join(str(s) for s in image_steps)
    atlas_cmd = (
        f"export ROBOT_TYPE=S1 ROS_DOMAIN_ID={domain_id} ROS_LOCALHOST_ONLY=1 "
        f"RMW_IMPLEMENTATION=rmw_fastrtps_cpp "
        f"FASTRTPS_DEFAULT_PROFILES_FILE={fastdds_xml} FASTDDS_DEFAULT_PROFILES_FILE={fastdds_xml}; "
        f"cd {ATLAS_ROOT} && "
        f"source packaging/sdk/environment.sh {ATLAS_ROOT}/src/sdk /opt/ros/humble/setup.bash / && "
        f"source env.sh && "
        f"exec {ATLAS_ROOT}/runtime/envs/atlas/bin/python {Path(__file__).resolve()} "
        f"replay-worker --real-npz {real_npz} --trial-dir {trial_dir} "
        f"--image-steps {img_arg} --max-steps {max_steps}"
    )

    print(f"\n>>> Launching [{case_dir.name} / {profile_name}] on GPU {gpu_id}, ROS_DOMAIN_ID={domain_id}", flush=True)
    with sim_log.open("w") as sfh:
        sim_proc = subprocess.Popen(
            ["bash", "-lc", sim_cmd], stdout=sfh, stderr=subprocess.STDOUT, start_new_session=True
        )
    try:
        # Wait for simulator readiness
        ready = False
        for _ in range(150):
            if sim_proc.poll() is not None:
                tail = sim_log.read_text()[-2000:]
                raise RuntimeError(f"Simulator exited early (code={sim_proc.returncode}):\n{tail}")
            if "Isaac Lab environment initialized successfully" in sim_log.read_text():
                ready = True
                break
            time.sleep(1.0)
        if not ready:
            raise TimeoutError("Timed out waiting for Isaac Lab simulator startup")
        time.sleep(2.0)

        # Run Atlas -> SDK -> ROS2 replay
        with atlas_log.open("w") as afh:
            res = subprocess.run(
                ["bash", "-lc", atlas_cmd], stdout=afh, stderr=subprocess.STDOUT, timeout=1200
            )
        if res.returncode != 0:
            raise RuntimeError(
                f"Atlas->SDK->ROS2 replay failed (code={res.returncode}):\n{atlas_log.read_text()[-2000:]}"
            )
    finally:
        if sim_proc.poll() is None:
            try:
                os.killpg(os.getpgid(sim_proc.pid), signal.SIGTERM)
                sim_proc.wait(timeout=15)
            except Exception:
                try:
                    os.killpg(os.getpgid(sim_proc.pid), signal.SIGKILL)
                except Exception:
                    pass

    return evaluate_trial(case_dir, trial_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run full atlas->sdk->ros2 baseline vs tuned alignment test")
    p_run.add_argument("--case", required=True, help="Case label (e.g. seal00, hammer00, press00)")
    p_run.add_argument("--hdf5", type=Path, default=None, help="Real robot HDF5 episode path (optional if real_100hz.npz already exists in out-dir/case)")
    p_run.add_argument("--scene-config", type=Path, required=True, help="Evaluation experiment YAML")
    p_run.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    p_run.add_argument("--profiles", nargs="+", choices=list(PROFILES), default=["baseline", "tuned"])
    p_run.add_argument("--image-steps", default="0,600,1100,1400", help="Comma-separated 100Hz steps to capture cameras")
    p_run.add_argument("--max-steps", type=int, default=4000)
    p_run.add_argument("--domain-id", type=int, default=191)
    p_run.add_argument("--gpu", type=int, default=1)

    p_work = sub.add_parser("replay-worker", help="Internal Atlas/SDK/ROS2 replay worker")
    p_work.add_argument("--real-npz", type=Path, required=True)
    p_work.add_argument("--trial-dir", type=Path, required=True)
    p_work.add_argument("--image-steps", default="0")
    p_work.add_argument("--max-steps", type=int, default=4000)

    args = parser.parse_args()
    if args.cmd == "replay-worker":
        img_steps = [int(x) for x in args.image_steps.split(",") if x.strip()]
        replay_worker(args.real_npz, args.trial_dir, img_steps, args.max_steps)
        return

    img_steps = [int(x) for x in args.image_steps.split(",") if x.strip()]
    case_dir = (args.out_dir / args.case).resolve()
    if args.hdf5 is not None:
        print(f"Extracting real HDF5 -> {case_dir}/real_100hz.npz ...", flush=True)
        extract_real_hdf5(args.hdf5.resolve(), case_dir, img_steps, args.max_steps)
    elif not (case_dir / "real_100hz.npz").is_file():
        raise FileNotFoundError(f"Missing {case_dir / 'real_100hz.npz'}; provide --hdf5")

    cmp_path = case_dir / "comparison_summary.json"
    results = json.loads(cmp_path.read_text()) if cmp_path.is_file() else {}
    for offset, prof in enumerate(args.profiles):
        summary = run_trial_pipeline(
            case_dir=case_dir,
            scene_config=(SIM_ROOT / args.scene_config if not args.scene_config.is_absolute() else args.scene_config),
            profile_name=prof,
            image_steps=img_steps,
            max_steps=args.max_steps,
            domain_id=args.domain_id + offset,
            gpu_id=args.gpu,
        )
        results[prof] = summary
        tcp = summary["tcp_left_mm"]
        grp = summary["group_rmse_deg"]
        print(
            f"<<< [{args.case} / {prof}] TCP_L 3D={tcp['rmse_3d']:.2f}mm dZ={tcp['dz_mean']:+.2f}mm (R={tcp['dz_rmse']:.2f}mm) | "
            f"ang20={grp['all_20_angular']:.3f}d torso={grp['torso_4dof']:.3f}d armL={grp['arm_left_7dof']:.3f}d "
            f"armR={grp['arm_right_7dof']:.3f}d head={grp['head_2dof']:.3f}d gL={grp['gripper_left_pct']:.2f}% | "
            f"cmd_diff(sdk/isaac)={summary['pipeline_verification']['sdk_vs_real_cmd_max_abs']:.2e}/"
            f"{summary['pipeline_verification']['isaac_vs_sdk_cmd_max_abs']}",
            flush=True,
        )

    cmp_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved full comparison report to {cmp_path}", flush=True)


if __name__ == "__main__":
    main()
