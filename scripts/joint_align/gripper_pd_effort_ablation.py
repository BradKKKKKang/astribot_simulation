#!/usr/bin/env python3
"""Controlled 6-group gripper PD & effort_limit ablation across 4 diagnostic scenarios.

Runs 6 gripper control configurations (G0_cur -> G5_base) under identical 100 Hz
command inputs inside IsaacLab (preserving global tuned_v2 whole-body torso/head/arm
parameters and rpp=0.0103), records full 6-joint finger telemetry + contact forces +
object trajectories, and renders synchronized 2x3 side-by-side H.264 comparison videos.

Scenarios:
  1. penholder_ep04 : Today's closed-loop trace (severe table-contact backwards blowback)
  2. cappen_ep01    : Today's closed-loop trace (right-hand asymmetric table-drag rebound)
  3. seal_cl_ep00   : Today's closed-loop trace (low-margin cmd~80% wooden_seal slip/drop)
  4. real_seal00    : Real-robot HDF5 replay (put_seal_back release lag, splay & round-trip)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SIM_ROOT = Path(__file__).resolve().parents[2]
SIGNS = {"L1": -1, "L2": -1, "R11": -1, "R1": 1, "R2": 1, "L11": 1}

# 6 controlled gripper configurations spanning tuned_v2 (G0) -> legacy baseline (G5).
# G1 (high kp=350, low eff=8) vs G3 (kp=400, eff=25) decouples stiffness from effort_limit.
GRIPPER_GROUPS: list[dict] = [
    {
        "id": "G0_cur_90_4",
        "label": "G0: Cur v2 (kp=90, kd=1.5, eff=4)",
        "short": "G0: 90/1.5/4Nm",
        "left": {"stiffness": 90.0, "damping": 1.5, "effort_limit": 4.0, "velocity_limit_sim": 10.0},
        "right": {"stiffness": 90.0, "damping": 1.5, "effort_limit": 4.0, "velocity_limit_sim": 10.0},
        "tau_left": 0.004,
        "tau_right": 0.008,
    },
    {
        "id": "G1_350_8",
        "label": "G1: High-Kp Low-Eff (kp=350, kd=7, eff=8)",
        "short": "G1: 350/7/8Nm",
        "left": {"stiffness": 350.0, "damping": 7.0, "effort_limit": 8.0, "velocity_limit_sim": 12.0},
        "right": {"stiffness": 350.0, "damping": 7.0, "effort_limit": 8.0, "velocity_limit_sim": 12.0},
        "tau_left": 0.004,
        "tau_right": 0.008,
    },
    {
        "id": "G2_250_20",
        "label": "G2: Mid (kp=250, kd=5, eff=20)",
        "short": "G2: 250/5/20Nm",
        "left": {"stiffness": 250.0, "damping": 5.0, "effort_limit": 20.0, "velocity_limit_sim": 12.0},
        "right": {"stiffness": 250.0, "damping": 5.0, "effort_limit": 20.0, "velocity_limit_sim": 12.0},
        "tau_left": 0.004,
        "tau_right": 0.008,
    },
    {
        "id": "G3_400_25",
        "label": "G3: Balanced (kp=400, kd=8, eff=25)",
        "short": "G3: 400/8/25Nm",
        "left": {"stiffness": 400.0, "damping": 8.0, "effort_limit": 25.0, "velocity_limit_sim": 14.0},
        "right": {"stiffness": 400.0, "damping": 8.0, "effort_limit": 25.0, "velocity_limit_sim": 14.0},
        "tau_left": 0.004,
        "tau_right": 0.008,
    },
    {
        "id": "G4_600_50",
        "label": "G4: Firm (kp=600, kd=12, eff=50)",
        "short": "G4: 600/12/50Nm",
        "left": {"stiffness": 600.0, "damping": 12.0, "effort_limit": 50.0, "velocity_limit_sim": 14.0},
        "right": {"stiffness": 600.0, "damping": 12.0, "effort_limit": 50.0, "velocity_limit_sim": 14.0},
        "tau_left": 0.004,
        "tau_right": 0.008,
    },
    {
        "id": "G5_base_800_400",
        "label": "G5: Legacy Base (kp=800/1600, eff=400)",
        "short": "G5: 800/8/400Nm",
        "left": {"stiffness": 800.0, "damping": 8.0, "effort_limit": 400.0, "velocity_limit_sim": 16.0},
        "right": {"stiffness": 1600.0, "damping": 12.0, "effort_limit": 400.0, "velocity_limit_sim": 16.0},
        "tau_left": 0.008,
        "tau_right": 0.000,
    },
]

SCENARIOS: dict[str, dict] = {
    "penholder_ep04": {
        "scene_config": "config/experiments/evaluation/penholder_fixed/pi05_sync-id/04.yaml",
        "trace_glob": "outputs/evaluation/penholder_fixed/pi05_sync-id/04/run-3f803c6340019d0d6aaf4fdd/*/steps.jsonl",
        "active_side": "left",
        "wrist_cam": "left_wrist_rgbd",
        "target_obj": "pen",
        "max_steps": 1750,
        "video_windows": [(350, 1750, 5)],
    },
    "cappen_ep01": {
        "scene_config": "config/experiments/evaluation/cap_pen_fixed/pi05_sync-id/01.yaml",
        "trace_glob": "outputs/evaluation/cap_pen_fixed/pi05_sync-id/01/run-456385597981e1305fffd93e/*/steps.jsonl",
        "active_side": "right",
        "wrist_cam": "right_wrist_rgbd",
        "target_obj": "pen",
        "max_steps": 1650,
        "video_windows": [(1150, 1650, 4)],
    },
    "seal_cl_ep00": {
        "scene_config": "config/experiments/evaluation/wooden_seal_fixed/pi05_sync-id/00.yaml",
        "trace_glob": "outputs/evaluation/wooden_seal_fixed/pi05_sync-id/00/run-64fd8d51604f8c75bd950c59/*/steps.jsonl",
        "active_side": "left",
        "wrist_cam": "left_wrist_rgbd",
        "target_obj": "wooden_seal",
        "max_steps": 1200,
        "video_windows": [(550, 1150, 4)],
    },
    "real_seal00": {
        "scene_config": "config/experiments/evaluation/wooden_seal_fixed/pi05_sync-id/00.yaml",
        "real_npz": "outputs/evaluation/pd_filter_align_25dof_20261125/seal00/real_100hz.npz",
        "active_side": "left",
        "wrist_cam": "left_wrist_rgbd",
        "target_obj": "wooden_seal",
        "max_steps": 3455,
        "video_windows": [(450, 1450, 5), (2400, 3350, 5)],
    },
}


def load_commands_and_init(sc_cfg: dict) -> tuple[list[dict], dict | None, np.ndarray | None]:
    """Return (commands_list, optional_initial_pose_override, optional_real_gL_series)."""
    if "trace_glob" in sc_cfg:
        matches = sorted(SIM_ROOT.glob(sc_cfg["trace_glob"]))
        if not matches:
            raise FileNotFoundError(f"No trace matching {sc_cfg['trace_glob']}")
        trace = matches[0]
        cmds = []
        with trace.open() as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("event") == "command":
                    cmds.append(r["commands"])
                    if len(cmds) >= sc_cfg["max_steps"]:
                        break
        return cmds, None, None

    # Real-robot 100 Hz NPZ
    npz = np.load(SIM_ROOT / sc_cfg["real_npz"])
    q0 = npz["position"][0]
    part_slices = {
        "torso": slice(3, 7),
        "arm_left": slice(7, 14),
        "gripper_left": slice(14, 15),
        "arm_right": slice(15, 22),
        "gripper_right": slice(22, 23),
        "head": slice(23, 25),
    }
    init_pose = {
        "joint_targets_rad": {
            "astribot_" + p: q0[part_slices[p]].tolist()
            for p in ("torso", "arm_left", "arm_right", "head")
        },
        "gripper_percent": {
            side: float(np.clip(q0[part_slices["gripper_" + side]][0], 0.0, 100.0))
            for side in ("left", "right")
        },
    }
    n = min(len(npz["command"]) - 1, sc_cfg["max_steps"])
    cmds = []
    for i in range(n):
        c = npz["command"][i + 1]
        cmds.append(
            {
                "astribot_" + p: {
                    "position": c[part_slices[p]].tolist(),
                    "velocity": [0.0] * (part_slices[p].stop - part_slices[p].start),
                }
                for p in ("torso", "arm_left", "gripper_left", "arm_right", "gripper_right", "head")
            }
        )
    return cmds, init_pose, npz["position"][: n + 1, 14]


def should_capture(step_idx: int, windows: list[tuple[int, int, int]]) -> bool:
    for s0, s1, stride in windows:
        if s0 <= step_idx <= s1 and (step_idx - s0) % stride == 0:
            return True
    return False


def render_tile(
    head_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    group_short: str,
    step_idx: int,
    cmd_v: float,
    l1_v: float,
    r1_v: float,
    l11_v: float,
    fn_v: float,
    obj_z: float | None,
) -> np.ndarray:
    """Create a 640x360 BGR tile with wrist camera PIP and crisp telemetry HUD."""
    tile = cv2.resize(cv2.cvtColor(head_rgb, cv2.COLOR_RGB2BGR), (640, 360))
    pip = cv2.resize(cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2BGR), (224, 126))
    cv2.rectangle(pip, (0, 0), (223, 125), (220, 220, 220), 1)
    tile[38 : 38 + 126, 640 - 224 - 6 : 640 - 6] = pip

    # Top dark HUD banner
    overlay = tile.copy()
    cv2.rectangle(overlay, (0, 0), (640, 34), (18, 18, 22), -1)
    cv2.addWeighted(overlay, 0.78, tile, 0.22, 0, tile)

    asym = abs(l1_v - r1_v)
    min_f = min(l1_v, r1_v, l11_v)
    if min_f < -3.0:
        badge_col, badge_txt = (40, 40, 240), f"BLOWBACK {min_f:.0f}%"
    elif asym > 18.0:
        badge_col, badge_txt = (0, 150, 255), f"ASYM {asym:.0f}%"
    elif fn_v > 55.0:
        badge_col, badge_txt = (20, 100, 255), f"OVERPINCH {fn_v:.0f}N"
    else:
        badge_col, badge_txt = (50, 200, 80), "OK"

    cv2.putText(tile, group_short, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        tile,
        f"t={step_idx/100:5.2f}s  cmd={cmd_v:4.0f} L1={l1_v:5.1f} R1={r1_v:5.1f} Fn={fn_v:4.1f}N",
        (195, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (210, 235, 255),
        1,
        cv2.LINE_AA,
    )
    # Bottom-left status pill
    cv2.rectangle(tile, (6, 330), (195, 354), (20, 20, 24), -1)
    cv2.rectangle(tile, (6, 330), (195, 354), badge_col, 2)
    ztxt = f" | z={obj_z*100:.1f}cm" if obj_z is not None else ""
    cv2.putText(tile, f"{badge_txt}{ztxt}", (12, 347), cv2.FONT_HERSHEY_SIMPLEX, 0.44, badge_col, 1, cv2.LINE_AA)
    return tile


def run_scenario(scenario_name: str, out_dir: Path) -> None:
    import gymnasium
    import src.astribot_envs  # noqa: F401
    from src.simulation_config.experiment_config import resolve_experiment
    from src.simulation_config.scene_profile import build_experiment_simulation_config

    sc = SCENARIOS[scenario_name]
    sc_dir = (out_dir / scenario_name).resolve()
    sc_dir.mkdir(parents=True, exist_ok=True)
    cmds, init_pose_ov, real_gL = load_commands_and_init(sc)

    resolved = resolve_experiment(SIM_ROOT / sc["scene_config"])
    if init_pose_ov is not None:
        resolved["sections"]["task"]["initial_pose"] = init_pose_ov
    data = build_experiment_simulation_config(resolved)
    data["mode"] = "rgb_array"
    data["camera_names"] = ["head_rgbd", sc["wrist_cam"]]
    data["camera_resolutions"] = {
        "head_rgbd": {"width": 640, "height": 360},
        sc["wrist_cam"]: {"width": 640, "height": 360},
    }
    data.pop("third_person_camera", None)
    rpp = float(resolved["sections"]["robot"]["grippers"][sc["active_side"]]["radians_per_percent"])

    print(f"\n>>> Starting scenario [{scenario_name}] ({len(cmds)} steps, active={sc['active_side']}, rpp={rpp})", flush=True)
    gym_env = gymnasium.make("astribot_envs/AstribotIsaacLabEnv-v0", param=data, max_episode_steps=-1)
    env = gym_env.unwrapped
    env.set_managed_lease(True)
    diag_dir = sc_dir / "_diag"
    diag_dir.mkdir(parents=True, exist_ok=True)
    diag_meta = env.managed_diagnostics_start(diag_dir)
    if diag_meta.get("status") == "unavailable":
        raise RuntimeError(f"GraspDiagnostics failed to start: {diag_meta}")

    pref = sc["active_side"]
    target_obj = sc["target_obj"]
    all_metrics: dict[str, dict] = {}
    tiles_by_group: dict[str, list[np.ndarray]] = {}

    err = None
    try:
        for grp in GRIPPER_GROUPS:
            gid = grp["id"]
            t0 = time.monotonic()
            env.configure_joint_control("gripper_left_control", grp["left"])
            env.configure_joint_control("gripper_right_control", grp["right"])
            env.joint_target_filter.settings["astribot_gripper_left_joint_L1"]["time_constant_s"] = grp["tau_left"]
            env.joint_target_filter.settings["astribot_gripper_right_joint_L1"]["time_constant_s"] = grp["tau_right"]
            env.reset(seed=0)
            # Re-apply after reset to guarantee drive properties stick
            env.configure_joint_control("gripper_left_control", grp["left"])
            env.configure_joint_control("gripper_right_control", grp["right"])
            env.joint_target_filter.reset()

            d0 = env.managed_diagnostics_sample(reset=True)
            jnames = d0["joint_names"]
            jidx = {k: jnames.index(f"astribot_gripper_{pref}_joint_{k}") for k in SIGNS}

            n = len(cmds)
            cmd_arr = np.zeros(n, dtype=np.float64)
            finger = {k: np.zeros(n, dtype=np.float64) for k in SIGNS}
            tau_l1 = np.zeros(n, dtype=np.float64)
            tau_r1 = np.zeros(n, dtype=np.float64)
            fn_arr = np.zeros(n, dtype=np.float64)
            obj_xyz = np.full((n, 3), np.nan, dtype=np.float64)
            frames: list[np.ndarray] = []

            for i, cdict in enumerate(cmds):
                cmd_arr[i] = float(cdict[f"astribot_gripper_{pref}"]["position"][0])
                env.managed_step(cdict)
                diag = env.managed_diagnostics_sample(reset=False)
                pos = diag["joints"]["position"]
                for k, sgn in SIGNS.items():
                    finger[k][i] = pos[jidx[k]] / (sgn * rpp)
                tq = diag["joints"].get("implicit_pd_estimate")
                if tq is not None:
                    tau_l1[i] = abs(float(tq[jidx["L1"]]))
                    tau_r1[i] = abs(float(tq[jidx["R1"]]))
                fn_max = 0.0
                for ck, cv in (diag.get("contacts") or {}).items():
                    if f"{pref}_Link_" in ck and isinstance(cv, dict):
                        for pair in cv.get("pairs", []):
                            fn_max = max(fn_max, float(pair.get("normal_force_sum_n", 0.0)))
                fn_arr[i] = fn_max
                if target_obj in (diag.get("objects") or {}):
                    obj_xyz[i] = diag["objects"][target_obj][:3]

                if should_capture(i, sc["video_windows"]):
                    head_rgb = env.managed_rgb("head_rgbd")
                    wrist_rgb = env.managed_rgb(sc["wrist_cam"])
                    oz = float(obj_xyz[i, 2]) if np.isfinite(obj_xyz[i, 2]) else None
                    frames.append(
                        render_tile(
                            head_rgb,
                            wrist_rgb,
                            grp["short"],
                            i,
                            cmd_arr[i],
                            finger["L1"][i],
                            finger["R1"][i],
                            finger["L11"][i],
                            fn_arr[i],
                            oz,
                        )
                    )

            tiles_by_group[gid] = frames
            np.savez_compressed(
                sc_dir / f"{gid}.npz",
                cmd=cmd_arr,
                L1=finger["L1"],
                R1=finger["R1"],
                L11=finger["L11"],
                R11=finger["R11"],
                L2=finger["L2"],
                R2=finger["R2"],
                tau_L1=tau_l1,
                tau_R1=tau_r1,
                Fn=fn_arr,
                obj_xyz=obj_xyz,
                rpp=rpp,
                **({"real_gL": real_gL} if real_gL is not None else {}),
            )

            l1, r1, l11, r11 = finger["L1"], finger["R1"], finger["L11"], finger["R11"]
            min_finger = float(min(l1.min(), r1.min(), l11.min(), r11.min()))
            max_asym = float(np.max(np.abs(l1 - r1)))
            max_splay = float(max(np.max(np.abs(l11 - l1)), np.max(np.abs(r11 - r1))))
            # Contact rebound metric: max drop of min(L1,R1) over 10 steps while cmd >= 60 & non-decreasing
            m_lr = np.minimum(l1, r1)
            dc10 = cmd_arr[10:] - cmd_arr[:-10]
            dm10 = m_lr[10:] - m_lr[:-10]
            valid = (cmd_arr[10:] >= 60.0) & (dc10 >= -0.5)
            max_rebound_10 = float(-dm10[valid].min()) if np.any(valid) else 0.0
            max_rebound_10 = max(0.0, max_rebound_10)

            obj_init_z = float(obj_xyz[0, 2]) if np.isfinite(obj_xyz[0, 2]) else float("nan")
            obj_max_lift_cm = float((np.nanmax(obj_xyz[:, 2]) - obj_init_z) * 100.0) if np.isfinite(obj_init_z) else 0.0
            obj_end_xyz = np.round(obj_xyz[-1], 4).tolist() if np.all(np.isfinite(obj_xyz[-1])) else None

            m = {
                "group": gid,
                "label": grp["label"],
                "wall_s": round(time.monotonic() - t0, 1),
                "min_finger_pct": round(min_finger, 2),
                "blowback_frames_lt_neg3": int(np.sum(np.minimum(l1, r1) < -3.0)),
                "max_L1_R1_asym_pct": round(max_asym, 2),
                "max_L11_L1_splay_pct": round(max_splay, 2),
                "max_contact_rebound_10step_pct": round(max_rebound_10, 2),
                "max_Fn_n": round(float(fn_arr.max()), 2),
                "p95_Fn_contact_n": round(float(np.percentile(fn_arr[fn_arr > 0.1], 95)), 2) if np.any(fn_arr > 0.1) else 0.0,
                "obj_max_lift_cm": round(obj_max_lift_cm, 2),
                "obj_end_xyz": obj_end_xyz,
            }
            if scenario_name == "real_seal00" and real_gL is not None:
                i14 = min(1400, n - 1)
                d_blue = math.hypot(obj_xyz[i14, 0] - 0.768, obj_xyz[i14, 1] - (-0.026)) * 100.0
                d_green = math.hypot(obj_xyz[-1, 0] - 0.531, obj_xyz[-1, 1] - 0.383) * 100.0
                r50 = np.where(real_gL[1050:1300] <= 50.0)[0]
                s50 = np.where(l1[1049:1299] <= 50.0)[0]
                lag_ms = int((s50[0] - r50[0]) * 10) if (len(r50) and len(s50)) else None
                g_rmse = float(np.sqrt(np.mean((l1 - real_gL[1 : n + 1]) ** 2)))
                m.update(
                    {
                        "real_gL_rmse_pct": round(g_rmse, 2),
                        "open50_lag_ms": lag_ms,
                        "dist_to_blue_14s_cm": round(d_blue, 2),
                        "dist_to_green_end_cm": round(d_green, 2),
                        "returned_to_green_pad": bool(d_green < 11.0 and obj_xyz[-1, 2] > 0.785),
                    }
                )
            elif scenario_name == "seal_cl_ep00":
                # Check if seal stayed lifted above table (> 0.825 m) and moved toward blue pad
                m["seal_held_lift_steps_gt_2cm"] = int(np.sum((obj_xyz[:, 2] - obj_init_z) > 0.02))
                m["seal_max_xy_disp_cm"] = round(
                    float(np.nanmax(np.hypot(obj_xyz[:, 0] - obj_xyz[0, 0], obj_xyz[:, 1] - obj_xyz[0, 1])) * 100.0),
                    2,
                )

            all_metrics[gid] = m
            print(
                f"  [{scenario_name}/{gid}] minF={m['min_finger_pct']:+6.1f}% asym={m['max_L1_R1_asym_pct']:5.1f}% "
                f"splay={m['max_L11_L1_splay_pct']:5.1f}% reb10={m['max_contact_rebound_10step_pct']:4.1f}% "
                f"Fn={m['max_Fn_n']:5.1f}N lift={m['obj_max_lift_cm']:4.1f}cm ({m['wall_s']}s)",
                flush=True,
            )

        (sc_dir / "metrics.json").write_text(json.dumps(all_metrics, indent=2, ensure_ascii=False))

        # Write synchronized 2x3 comparison MP4 (1920x720, 20 fps, H.264)
        gids = [g["id"] for g in GRIPPER_GROUPS]
        n_frames = min(len(tiles_by_group[g]) for g in gids)
        if n_frames > 0:
            raw_mp4 = sc_dir / f"compare_2x3_{scenario_name}_raw.mp4"
            h264_mp4 = sc_dir / f"compare_2x3_{scenario_name}.mp4"
            vw = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (1920, 720))
            for fi in range(n_frames):
                top = np.hstack([tiles_by_group[gids[0]][fi], tiles_by_group[gids[1]][fi], tiles_by_group[gids[2]][fi]])
                bot = np.hstack([tiles_by_group[gids[3]][fi], tiles_by_group[gids[4]][fi], tiles_by_group[gids[5]][fi]])
                grid = np.vstack([top, bot])
                # Divider lines
                cv2.line(grid, (640, 0), (640, 720), (90, 90, 90), 2)
                cv2.line(grid, (1280, 0), (1280, 720), (90, 90, 90), 2)
                cv2.line(grid, (0, 360), (1920, 360), (90, 90, 90), 2)
                vw.write(grid)
            vw.release()
            # Transcode to browser/player-compatible H.264 if ffmpeg exists
            ffmpeg_bin = shutil.which("ffmpeg")
            res = None
            if ffmpeg_bin:
                res = subprocess.run(
                    [
                        ffmpeg_bin, "-y", "-i", str(raw_mp4),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-preset", "fast",
                        "-movflags", "+faststart", str(h264_mp4),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            if res is not None and res.returncode == 0:
                raw_mp4.unlink(missing_ok=True)
                print(f"  >>> Saved H.264 demo video: {h264_mp4} ({n_frames} frames @ 20fps)", flush=True)
            else:
                raw_mp4.rename(h264_mp4)
                print(f"  >>> Saved mp4v demo video (ffmpeg not found): {h264_mp4} ({n_frames} frames @ 20fps)", flush=True)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        err = exc
    finally:
        try:
            env.close()
        except Exception:
            pass
    if err is not None:
        raise err


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True, choices=list(SCENARIOS))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/evaluation/gripper_ablation_20261126"))
    args = parser.parse_args()
    run_scenario(args.scenario, args.out_dir)


if __name__ == "__main__":
    main()
