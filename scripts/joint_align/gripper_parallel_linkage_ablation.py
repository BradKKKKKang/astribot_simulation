#!/usr/bin/env python3
"""Controlled 6-scheme parallel-gripper architecture ablation across 4 scenarios.

Evaluates whether Scheme B (tight joint limits + G3/G4 PD) alone eliminates outward
V/Y fingertip splay (L11/R11 rotating away from parallel-to-wrist during grasping),
and benchmarks 4 stronger architectural alternatives under identical 100 Hz inputs:

  Topology 1 (openloop USD):
    P0_cur_G0     : Current global config (kp=90, kd=1.5, eff=4 Nm, limits=+-90 deg, open-loop)
    P1_planB_only : Scheme B alone (kp=400, kd=8, eff=30 Nm, limits=[0, 60.5 deg], open-loop)
    P2_ctrl_track : Pure software closed-loop tip tracking (tgt[L11]=-q[L1], stiff tip PD, limits)

  Topology 2 (loop4bar USD):
    P3_loop4bar   : Physical closed-loop 4-bar RevoluteJoint (L2<->L11, R2<->R11, excludeFromArtic)

  Topology 3 (mimic USD):
    P4_mimic_30   : Native PhysxMimicJointAPI (L11=-L1, L2=L1, R11=-R1, R2=R1) @ 400/8/30 Nm + limits
    P5_mimic_50   : Native PhysxMimicJointAPI (L11=-L1, L2=L1, R11=-R1, R2=R1) @ 600/12/50 Nm + limits
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

SIM_ROOT = Path(__file__).resolve().parents[2]
SIGNS = {"L1": -1, "L2": -1, "R11": -1, "R1": 1, "R2": 1, "L11": 1}

# Physical stroke limits: [0 deg, +60.5 deg] = [0, 1.056 rad] (100% = 1.030 rad = 59.0 deg),
# with a tiny 0.5 deg (0.009 rad) buffer past 0 so q=0 spawn is strictly interior.
TIGHT_LIMIT_DEG = {
    "L1": (-60.5, 0.5),
    "L2": (-60.5, 0.5),
    "R11": (-60.5, 0.5),
    "R1": (-0.5, 60.5),
    "R2": (-0.5, 60.5),
    "L11": (-0.5, 60.5),
}
WIDE_LIMIT_RAD = (-1.570, 1.570)
TIGHT_LIMIT_RAD = {k: (math.radians(lo), math.radians(hi)) for k, (lo, hi) in TIGHT_LIMIT_DEG.items()}

SCHEMES: list[dict] = [
    {
        "id": "P0_cur_G0",
        "topology": "openloop",
        "label": "P0: Cur G0 (90/1.5/4Nm, open-loop)",
        "short": "P0: Cur G0 (90/4)",
        "prox": {"kp": 90.0, "kd": 1.5, "eff": 4.0, "vel": 10.0},
        "dist": {"kp": 90.0, "kd": 1.5, "eff": 4.0, "vel": 10.0},
        "sec": {"kp": 90.0, "kd": 1.5, "eff": 4.0, "vel": 10.0},
        "tight_limits": False,
        "ctrl_track": False,
    },
    {
        "id": "P1_planB_only",
        "topology": "openloop",
        "label": "P1: Plan B Only (400/8/30Nm + limits, open-loop)",
        "short": "P1: Plan B (Limits)",
        "prox": {"kp": 400.0, "kd": 8.0, "eff": 30.0, "vel": 14.0},
        "dist": {"kp": 400.0, "kd": 8.0, "eff": 30.0, "vel": 14.0},
        "sec": {"kp": 400.0, "kd": 8.0, "eff": 30.0, "vel": 14.0},
        "tight_limits": True,
        "ctrl_track": False,
    },
    {
        "id": "P2_ctrl_track",
        "topology": "openloop",
        "label": "P2: Soft-Track (tgt L11=-q_L1, stiff tip PD)",
        "short": "P2: Ctrl-Track",
        "prox": {"kp": 400.0, "kd": 8.0, "eff": 30.0, "vel": 14.0},
        "dist": {"kp": 3000.0, "kd": 30.0, "eff": 150.0, "vel": 20.0},
        "sec": {"kp": 1500.0, "kd": 15.0, "eff": 80.0, "vel": 20.0},
        "tight_limits": True,
        "ctrl_track": True,
    },
    {
        "id": "P3_loop4bar",
        "topology": "loop4bar",
        "label": "P3: Closed-Loop 4-Bar Joint (L2<->L11, 30Nm)",
        "short": "P3: 4-Bar Loop",
        "prox": {"kp": 400.0, "kd": 8.0, "eff": 30.0, "vel": 14.0},
        "dist": {"kp": 0.0, "kd": 0.0, "eff": 0.0, "vel": 20.0},
        "sec": {"kp": 0.0, "kd": 0.0, "eff": 0.0, "vel": 20.0},
        "tight_limits": True,
        "ctrl_track": False,
    },
    {
        "id": "P4_mimic_10",
        "topology": "mimic",
        "label": "P4: PhysX Mimic Scaled (180/5/10Nm + limits)",
        "short": "P4: Mimic 10Nm",
        "prox": {"kp": 180.0, "kd": 5.0, "eff": 10.0, "vel": 14.0},
        "dist": {"kp": 0.0, "kd": 0.0, "eff": 0.0, "vel": 20.0},
        "sec": {"kp": 0.0, "kd": 0.0, "eff": 0.0, "vel": 20.0},
        "tight_limits": True,
        "ctrl_track": False,
    },
    {
        "id": "P5_mimic_30",
        "topology": "mimic",
        "label": "P5: PhysX Mimic Firm (400/8/30Nm + limits)",
        "short": "P5: Mimic 30Nm",
        "prox": {"kp": 400.0, "kd": 8.0, "eff": 30.0, "vel": 14.0},
        "dist": {"kp": 0.0, "kd": 0.0, "eff": 0.0, "vel": 20.0},
        "sec": {"kp": 0.0, "kd": 0.0, "eff": 0.0, "vel": 20.0},
        "tight_limits": True,
        "ctrl_track": False,
    },
    # Predictive closed-loop parallel servo sweep (velocity-predictive tgt[L11]=-q_pred[L1], decoupled soft clamp)
    {
        "id": "P2v2_6Nm",
        "topology": "openloop_v2",
        "label": "P2+: Pred-Track Soft (prox 150/5/6Nm, tip 2500/35/100Nm)",
        "short": "P2+: Pred 6Nm",
        "prox": {"kp": 150.0, "kd": 5.0, "eff": 6.0, "vel": 14.0},
        "dist": {"kp": 2500.0, "kd": 35.0, "eff": 100.0, "vel": 20.0},
        "sec": {"kp": 1500.0, "kd": 20.0, "eff": 60.0, "vel": 20.0},
        "tight_limits": True,
        "ctrl_track": "predictive",
    },
    {
        "id": "P2v2_12Nm",
        "topology": "openloop_v2",
        "label": "P2+: Pred-Track Mid (prox 220/6/12Nm, tip 2500/35/100Nm)",
        "short": "P2+: Pred 12Nm",
        "prox": {"kp": 220.0, "kd": 6.0, "eff": 12.0, "vel": 14.0},
        "dist": {"kp": 2500.0, "kd": 35.0, "eff": 100.0, "vel": 20.0},
        "sec": {"kp": 1500.0, "kd": 20.0, "eff": 60.0, "vel": 20.0},
        "tight_limits": True,
        "ctrl_track": "predictive",
    },
    {
        "id": "P2v2_20Nm",
        "topology": "openloop_v2",
        "label": "P2+: Pred-Track Firm (prox 300/7/20Nm, tip 2500/35/100Nm)",
        "short": "P2+: Pred 20Nm",
        "prox": {"kp": 300.0, "kd": 7.0, "eff": 20.0, "vel": 14.0},
        "dist": {"kp": 2500.0, "kd": 35.0, "eff": 100.0, "vel": 20.0},
        "sec": {"kp": 1500.0, "kd": 20.0, "eff": 60.0, "vel": 20.0},
        "tight_limits": True,
        "ctrl_track": "predictive",
    },
]

SCENARIOS: dict[str, dict] = {
    "penholder_ep04": {
        "scene_config": "config/experiments/evaluation/penholder_fixed/pi05_sync-id/04.yaml",
        "trace_glob": "outputs/evaluation/penholder_fixed/pi05_sync-id/04/run-3f803c6340019d0d6aaf4fdd/*/steps.jsonl",
        "active_side": "left",
        "wrist_cam": "left_wrist_rgbd",
        "target_obj": "pen",
        "extra_obj": None,
        "max_steps": 1750,
        "video_windows": [(350, 1750, 5)],
    },
    "cappen_ep01": {
        "scene_config": "config/experiments/evaluation/cap_pen_fixed/pi05_sync-id/01.yaml",
        "trace_glob": "outputs/evaluation/cap_pen_fixed/pi05_sync-id/01/run-456385597981e1305fffd93e/*/steps.jsonl",
        "active_side": "right",
        "wrist_cam": "right_wrist_rgbd",
        "target_obj": "pen",
        "extra_obj": "cap",
        "max_steps": 1650,
        "video_windows": [(1150, 1650, 4)],
    },
    "seal_cl_ep00": {
        "scene_config": "config/experiments/evaluation/wooden_seal_fixed/pi05_sync-id/00.yaml",
        "trace_glob": "outputs/evaluation/wooden_seal_fixed/pi05_sync-id/00/run-64fd8d51604f8c75bd950c59/*/steps.jsonl",
        "active_side": "left",
        "wrist_cam": "left_wrist_rgbd",
        "target_obj": "wooden_seal",
        "extra_obj": None,
        "max_steps": 1200,
        "video_windows": [(550, 1150, 4)],
    },
    "real_seal00": {
        "scene_config": "config/experiments/evaluation/wooden_seal_fixed/pi05_sync-id/00.yaml",
        "real_npz": "outputs/evaluation/pd_filter_align_25dof_20261125/seal00/real_100hz.npz",
        "active_side": "left",
        "wrist_cam": "left_wrist_rgbd",
        "target_obj": "wooden_seal",
        "extra_obj": None,
        "max_steps": 3455,
        "video_windows": [(450, 1450, 5), (2400, 3350, 5)],
    },
}


def load_commands_and_init(sc_cfg: dict) -> tuple[list[dict], dict | None, np.ndarray | None]:
    if "trace_glob" in sc_cfg:
        matches = sorted(SIM_ROOT.glob(sc_cfg["trace_glob"]))
        if not matches:
            raise FileNotFoundError(f"No trace matching {sc_cfg['trace_glob']}")
        cmds = []
        with matches[0].open() as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("event") == "command":
                    cmds.append(r["commands"])
                    if len(cmds) >= sc_cfg["max_steps"]:
                        break
        return cmds, None, None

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
    scheme_short: str,
    step_idx: int,
    cmd_v: float,
    l1_v: float,
    r1_v: float,
    v_l_deg: float,
    v_r_deg: float,
    fn_v: float,
    obj_z: float | None,
) -> np.ndarray:
    """Create a 640x360 BGR tile with enlarged wrist close-up PiP & live V-angle HUD."""
    tile = cv2.resize(cv2.cvtColor(head_rgb, cv2.COLOR_RGB2BGR), (640, 360))
    # Enlarged 272x153 wrist camera inset so fingertip L11/R11 parallelism is unmistakable
    pip = cv2.resize(cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2BGR), (272, 153))
    cv2.rectangle(pip, (0, 0), (271, 152), (230, 230, 230), 1)
    tile[36 : 36 + 153, 640 - 272 - 5 : 640 - 5] = pip

    overlay = tile.copy()
    cv2.rectangle(overlay, (0, 0), (640, 34), (16, 16, 20), -1)
    cv2.addWeighted(overlay, 0.80, tile, 0.20, 0, tile)

    v_tot = v_l_deg + v_r_deg
    max_tilt = max(abs(v_l_deg), abs(v_r_deg))
    min_f = min(l1_v, r1_v)

    if min_f < -3.0:
        badge_col, badge_txt = (40, 40, 245), f"BLOWBACK {min_f:.0f}% | V={v_tot:+.1f}d"
    elif max_tilt > 3.0 or abs(v_tot) > 5.0:
        badge_col, badge_txt = (220, 70, 255), f"V-SPLAY {v_tot:+.1f}d (L{v_l_deg:+.1f} R{v_r_deg:+.1f})"
    elif abs(l1_v - r1_v) > 18.0:
        badge_col, badge_txt = (0, 165, 255), f"PARALLEL V={v_tot:+.1f}d | ASYM {abs(l1_v-r1_v):.0f}%"
    else:
        badge_col, badge_txt = (60, 220, 90), f"PARALLEL V={v_tot:+.1f}d"

    cv2.putText(tile, scheme_short, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        tile,
        f"t={step_idx/100:5.2f}s cmd={cmd_v:3.0f} L1={l1_v:5.1f} R1={r1_v:5.1f} V={v_tot:+5.1f}d Fn={fn_v:4.1f}N",
        (192, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (215, 238, 255),
        1,
        cv2.LINE_AA,
    )

    ztxt = f" | z={obj_z*100:.1f}cm" if obj_z is not None else ""
    pill_txt = f"{badge_txt}{ztxt}"
    (tw, _), _ = cv2.getTextSize(pill_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
    pw = min(628, max(210, tw + 18))
    cv2.rectangle(tile, (6, 330), (6 + pw, 355), (18, 18, 22), -1)
    cv2.rectangle(tile, (6, 330), (6 + pw, 355), badge_col, 2)
    cv2.putText(tile, pill_txt, (12, 347), cv2.FONT_HERSHEY_SIMPLEX, 0.43, badge_col, 1, cv2.LINE_AA)
    return tile


def make_topology_spawn_func(topology: str):
    """Return a USD spawn wrapper that injects 4-bar / mimic constraints before PhysX compile."""
    import isaaclab.sim as sim_utils
    from pxr import Gf, PhysxSchema, Usd, UsdPhysics

    def spawn_with_topology(prim_path, cfg, translation=None, orientation=None, **kwargs):
        prim = sim_utils.spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
        stage = prim.GetStage()

        # Index all gripper joint and link prims for BOTH left and right sides
        by_name = {}
        for p in Usd.PrimRange(prim):
            n = p.GetName()
            if "astribot_gripper_" in n:
                by_name[n] = p

        for side in ("left", "right"):
            jp = f"astribot_gripper_{side}_joint_"
            lp = f"astribot_gripper_{side}_Link_"

            if topology in ("loop4bar", "mimic"):
                # Apply tight physical joint limits directly on USD joints
                for suf, (lo_deg, hi_deg) in TIGHT_LIMIT_DEG.items():
                    jprim = by_name.get(jp + suf)
                    if jprim is not None:
                        rj = UsdPhysics.RevoluteJoint(jprim)
                        rj.GetLowerLimitAttr().Set(float(lo_deg))
                        rj.GetUpperLimitAttr().Set(float(hi_deg))
                # Zero drive on passive links so solver constraints own them without fighting PD
                for passive in ("L11", "L2", "R11", "R2"):
                    jprim = by_name.get(jp + passive)
                    if jprim is not None:
                        drv = UsdPhysics.DriveAPI.Get(jprim, "angular")
                        if drv:
                            drv.GetStiffnessAttr().Set(0.0)
                            drv.GetDampingAttr().Set(0.0)

            if topology == "mimic":
                # Native reduced-coordinate articulation mimic:
                # PhysX equation: q_follower + gearing * q_ref + offset = 0 => q_follower = -gearing * q_ref
                pairs = [
                    ("L11", "L1", +1.0),  # L11 = -L1 => L1 + L11 = 0 (strictly parallel to wrist)
                    ("L2", "L1", -1.0),   # L2  = +L1 (parallel visual secondary bar)
                    ("R11", "R1", +1.0),  # R11 = -R1 => R1 + R11 = 0 (strictly parallel to wrist)
                    ("R2", "R1", -1.0),   # R2  = +R1 (parallel visual secondary bar)
                ]
                for follower, ref, gear in pairs:
                    fp = by_name[jp + follower]
                    rp = by_name[jp + ref]
                    api = PhysxSchema.PhysxMimicJointAPI.Apply(fp, "rotY")
                    api.CreateReferenceJointRel().SetTargets([rp.GetPath()])
                    api.CreateGearingAttr().Set(float(gear))
                    api.CreateOffsetAttr().Set(0.0)

            elif topology == "loop4bar":
                # Closed-loop 4-bar parallelogram revolute joints (excludeFromArticulation=True)
                joints_parent = by_name[jp + "L1"].GetParent().GetPath()
                for finger, sx in (("L", 1.0), ("R", -1.0)):
                    jpath = joints_parent.AppendChild(f"astribot_gripper_{side}_loop_{finger}2_{finger}11")
                    rj = UsdPhysics.RevoluteJoint.Define(stage, jpath)
                    rj.CreateAxisAttr("Y")
                    rj.CreateExcludeFromArticulationAttr(True)
                    rj.CreateBody0Rel().SetTargets([by_name[lp + f"{finger}2"].GetPath()])
                    rj.CreateBody1Rel().SetTargets([by_name[lp + f"{finger}11"].GetPath()])
                    rj.CreateLocalPos0Attr().Set(Gf.Vec3f(sx * 0.04125, 0.0, 0.03637908))
                    rj.CreateLocalPos1Attr().Set(Gf.Vec3f(sx * 0.018, 0.0, 0.0))
                    rj.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
                    rj.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

        return prim

    return spawn_with_topology


def apply_scheme_runtime(env, scheme: dict) -> None:
    """Apply per-joint PD gains, effort/velocity limits, and position limits on both grippers."""
    import torch

    robot = env.robot
    jmap = env.joint_name_to_index
    device = env.device
    num_envs = getattr(env, "num_envs", 1)

    groups = [
        (("L1", "R1"), scheme["prox"]),
        (("L11", "R11"), scheme["dist"]),
        (("L2", "R2"), scheme["sec"]),
    ]
    for suffixes, cfg in groups:
        ids = [jmap[f"astribot_gripper_{side}_joint_{s}"] for side in ("left", "right") for s in suffixes]
        t_kp = torch.full((num_envs, len(ids)), float(cfg["kp"]), device=device)
        t_kd = torch.full((num_envs, len(ids)), float(cfg["kd"]), device=device)
        t_ef = torch.full((num_envs, len(ids)), float(cfg["eff"]), device=device)
        t_vl = torch.full((num_envs, len(ids)), float(cfg["vel"]), device=device)
        robot.write_joint_stiffness_to_sim(t_kp, joint_ids=ids)
        robot.write_joint_damping_to_sim(t_kd, joint_ids=ids)
        robot.write_joint_effort_limit_to_sim(t_ef, joint_ids=ids)
        robot.write_joint_velocity_limit_to_sim(t_vl, joint_ids=ids)

    # Position limits
    all_ids = [jmap[f"astribot_gripper_{side}_joint_{s}"] for side in ("left", "right") for s in SIGNS]
    lim = torch.zeros((num_envs, len(all_ids), 2), device=device)
    for idx_i, (side, s) in enumerate((side, s) for side in ("left", "right") for s in SIGNS):
        lo, hi = TIGHT_LIMIT_RAD[s] if scheme["tight_limits"] else WIDE_LIMIT_RAD
        lim[:, idx_i, 0] = lo
        lim[:, idx_i, 1] = hi
    robot.write_joint_position_limit_to_sim(lim, joint_ids=all_ids)

    # Preserve tuned_v2 gripper filter time constants
    env.joint_target_filter.settings["astribot_gripper_left_joint_L1"]["time_constant_s"] = 0.004
    env.joint_target_filter.settings["astribot_gripper_right_joint_L1"]["time_constant_s"] = 0.008


def run_topology(scenario_name: str, topology: str, out_dir: Path, device: str = "cuda:0") -> None:
    import gymnasium
    import src.astribot_envs  # noqa: F401
    from src.astribot_envs.astribot_isaaclab_env import AstribotIsaacLabEnv
    from src.simulation_config.experiment_config import resolve_experiment
    from src.simulation_config.scene_profile import build_experiment_simulation_config

    sc = SCENARIOS[scenario_name]
    sc_dir = (out_dir / scenario_name).resolve()
    sc_dir.mkdir(parents=True, exist_ok=True)
    cmds, init_pose_ov, real_gL = load_commands_and_init(sc)
    target_schemes = [s for s in SCHEMES if s["topology"] == topology]

    resolved = resolve_experiment(SIM_ROOT / sc["scene_config"])
    if init_pose_ov is not None:
        resolved["sections"]["task"]["initial_pose"] = init_pose_ov
    data = build_experiment_simulation_config(resolved)
    data["physics_device"] = device
    data["mode"] = "rgb_array"
    data["camera_names"] = ["head_rgbd", sc["wrist_cam"]]
    data["camera_resolutions"] = {
        "head_rgbd": {"width": 640, "height": 360},
        sc["wrist_cam"]: {"width": 640, "height": 360},
    }
    data.pop("third_person_camera", None)
    rpp = float(resolved["sections"]["robot"]["grippers"][sc["active_side"]]["radians_per_percent"])

    # Patch _create_robot_config ONLY in-memory for this test script (no repo edits)
    orig_create = AstribotIsaacLabEnv._create_robot_config

    def patched_create_robot_config(self):
        from isaaclab.actuators import ImplicitActuatorCfg

        cfg = orig_create(self)
        if topology in ("loop4bar", "mimic"):
            cfg.spawn.func = make_topology_spawn_func(topology)
            for side in ("left", "right"):
                cfg.actuators.pop(f"gripper_{side}_override", None)
                cfg.actuators[f"gripper_{side}_proximal"] = ImplicitActuatorCfg(
                    joint_names_expr=[f"^astribot_gripper_{side}_joint_(L1|R1)$"],
                    stiffness=400.0,
                    damping=8.0,
                    joint_effort_limit=30.0,
                    joint_velocity_limit=14.0,
                )
                cfg.actuators[f"gripper_{side}_passive"] = ImplicitActuatorCfg(
                    joint_names_expr=[f"^astribot_gripper_{side}_joint_(L11|L2|R11|R2)$"],
                    stiffness=0.0,
                    damping=0.0,
                    joint_effort_limit=0.0,
                    joint_velocity_limit=20.0,
                )
        return cfg

    AstribotIsaacLabEnv._create_robot_config = patched_create_robot_config

    print(
        f"\n>>> Starting [{scenario_name}] topology=[{topology}] schemes={[s['id'] for s in target_schemes]}",
        flush=True,
    )
    gym_env = gymnasium.make("astribot_envs/AstribotIsaacLabEnv-v0", param=data, max_episode_steps=-1)
    env = gym_env.unwrapped
    env.set_managed_lease(True)
    diag_dir = sc_dir / f"_diag_{topology}"
    shutil.rmtree(diag_dir, ignore_errors=True)
    diag_dir.mkdir(parents=True, exist_ok=True)
    diag_meta = env.managed_diagnostics_start(diag_dir)
    if diag_meta.get("status") == "unavailable":
        raise RuntimeError(f"GraspDiagnostics failed: {diag_meta}")

    # Install optional closed-loop tracking hook for P2_ctrl_track / P2v2 predictive tracking
    orig_sync = env._sync_gripper_joints
    ctrl_track_flag = {"mode": False}

    def hooked_sync_gripper_joints(joint_position_targets):
        import torch

        orig_sync(joint_position_targets)
        mode = ctrl_track_flag["mode"]
        if not mode:
            return
        q_cur = env.robot.data.joint_pos[0]
        qd_cur = env.robot.data.joint_vel[0]
        dt = float(getattr(env, "dt", 0.01))
        jmap = env.joint_name_to_index
        for side in ("left", "right"):
            jp = f"astribot_gripper_{side}_joint_"
            i_l1, i_r1 = jmap[jp + "L1"], jmap[jp + "R1"]
            q_l1, q_r1 = q_cur[i_l1], q_cur[i_r1]
            if mode == "predictive":
                # 1-step velocity-predictive parallel tracking (bounded between q_cur and cmd target)
                t_l1 = joint_position_targets[i_l1]
                t_r1 = joint_position_targets[i_r1]
                q_l1_p = (q_l1 + qd_cur[i_l1] * dt).clamp(torch.minimum(q_l1, t_l1), torch.maximum(q_l1, t_l1))
                q_r1_p = (q_r1 + qd_cur[i_r1] * dt).clamp(torch.minimum(q_r1, t_r1), torch.maximum(q_r1, t_r1))
                joint_position_targets[jmap[jp + "L11"]] = -q_l1_p
                joint_position_targets[jmap[jp + "R11"]] = -q_r1_p
                joint_position_targets[jmap[jp + "L2"]] = q_l1_p
                joint_position_targets[jmap[jp + "R2"]] = q_r1_p
            else:
                lo_l11, hi_l11 = TIGHT_LIMIT_RAD["L11"]
                lo_r11, hi_r11 = TIGHT_LIMIT_RAD["R11"]
                lo_l2, hi_l2 = TIGHT_LIMIT_RAD["L2"]
                lo_r2, hi_r2 = TIGHT_LIMIT_RAD["R2"]
                joint_position_targets[jmap[jp + "L11"]] = (-q_l1).clamp(lo_l11, hi_l11)
                joint_position_targets[jmap[jp + "R11"]] = (-q_r1).clamp(lo_r11, hi_r11)
                joint_position_targets[jmap[jp + "L2"]] = q_l1.clamp(lo_l2, hi_l2)
                joint_position_targets[jmap[jp + "R2"]] = q_r1.clamp(lo_r2, hi_r2)

    env._sync_gripper_joints = hooked_sync_gripper_joints

    pref = sc["active_side"]
    target_obj = sc["target_obj"]
    extra_obj = sc.get("extra_obj")
    err = None

    try:
        for scheme in target_schemes:
            sid = scheme["id"]
            t0 = time.monotonic()

            ctrl_track_flag["mode"] = False
            apply_scheme_runtime(env, scheme)
            env.reset(seed=0)
            apply_scheme_runtime(env, scheme)
            env.joint_target_filter.reset()
            ctrl_track_flag["mode"] = scheme["ctrl_track"]

            # Runtime readback verification of stiffness & limits
            jmap = env.joint_name_to_index
            l1_i = jmap[f"astribot_gripper_{pref}_joint_L1"]
            l11_i = jmap[f"astribot_gripper_{pref}_joint_L11"]
            kp_read = env.robot.data.joint_stiffness[0]
            lim_read = env.robot.data.joint_pos_limits[0]
            print(
                f"  [{sid}] Verified PhysX: L1 kp={float(kp_read[l1_i]):.0f} lim={np.degrees(lim_read[l1_i].cpu().numpy()).round(1).tolist()} | "
                f"L11 kp={float(kp_read[l11_i]):.0f} lim={np.degrees(lim_read[l11_i].cpu().numpy()).round(1).tolist()}",
                flush=True,
            )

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
            extra_xyz = np.full((n, 3), np.nan, dtype=np.float64)

            tile_mp4 = sc_dir / f"{sid}_tile.mp4"
            vw = cv2.VideoWriter(str(tile_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (640, 360))
            n_frames = 0

            deg_per_pct = rpp * 180.0 / math.pi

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
                objs = diag.get("objects") or {}
                if target_obj in objs:
                    obj_xyz[i] = objs[target_obj][:3]
                if extra_obj and extra_obj in objs:
                    extra_xyz[i] = objs[extra_obj][:3]

                if should_capture(i, sc["video_windows"]):
                    head_rgb = env.managed_rgb("head_rgbd")
                    wrist_rgb = env.managed_rgb(sc["wrist_cam"])
                    oz = float(obj_xyz[i, 2]) if np.isfinite(obj_xyz[i, 2]) else None
                    v_l = (finger["L11"][i] - finger["L1"][i]) * deg_per_pct
                    v_r = (finger["R11"][i] - finger["R1"][i]) * deg_per_pct
                    tile = render_tile(
                        head_rgb,
                        wrist_rgb,
                        scheme["short"],
                        i,
                        cmd_arr[i],
                        finger["L1"][i],
                        finger["R1"][i],
                        v_l,
                        v_r,
                        fn_arr[i],
                        oz,
                    )
                    vw.write(tile)
                    n_frames += 1

            vw.release()

            np.savez_compressed(
                sc_dir / f"{sid}.npz",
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
                extra_xyz=extra_xyz,
                rpp=rpp,
                **({"real_gL": real_gL} if real_gL is not None else {}),
            )

            l1, r1, l11, r11 = finger["L1"], finger["R1"], finger["L11"], finger["R11"]
            v_l_arr = (l11 - l1) * deg_per_pct  # >0 = outward V tilt on left pad
            v_r_arr = (r11 - r1) * deg_per_pct  # >0 = outward V tilt on right pad
            v_tot_arr = v_l_arr + v_r_arr

            grasp_mask = (cmd_arr >= 50.0) & (fn_arr > 0.2)
            mean_grasp_v = float(np.mean(v_tot_arr[grasp_mask])) if np.any(grasp_mask) else 0.0
            p95_abs_v = float(np.percentile(np.abs(v_tot_arr), 95))
            max_abs_v = float(np.max(np.abs(v_tot_arr)))
            max_tip_tilt = float(max(np.max(np.abs(v_l_arr)), np.max(np.abs(v_r_arr))))
            min_finger = float(min(l1.min(), r1.min(), l11.min(), r11.min()))
            max_asym = float(np.max(np.abs(l1 - r1)))

            obj_init_z = float(obj_xyz[0, 2]) if np.isfinite(obj_xyz[0, 2]) else float("nan")
            obj_max_lift_cm = float((np.nanmax(obj_xyz[:, 2]) - obj_init_z) * 100.0) if np.isfinite(obj_init_z) else 0.0

            m = {
                "scheme": sid,
                "label": scheme["label"],
                "topology": topology,
                "wall_s": round(time.monotonic() - t0, 1),
                "n_frames": n_frames,
                "max_V_total_deg": round(max_abs_v, 2),
                "p95_V_total_deg": round(p95_abs_v, 2),
                "mean_grasp_V_deg": round(mean_grasp_v, 2),
                "max_tip_tilt_deg": round(max_tip_tilt, 2),
                "min_finger_pct": round(min_finger, 2),
                "max_L1_R1_asym_pct": round(max_asym, 2),
                "max_Fn_n": round(float(fn_arr.max()), 2),
                "p95_Fn_contact_n": round(float(np.percentile(fn_arr[fn_arr > 0.1], 95)), 2) if np.any(fn_arr > 0.1) else 0.0,
                "obj_max_lift_cm": round(obj_max_lift_cm, 2),
                "obj_end_xyz": np.round(obj_xyz[-1], 4).tolist() if np.all(np.isfinite(obj_xyz[-1])) else None,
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
                m["seal_held_lift_steps_gt_2cm"] = int(np.sum((obj_xyz[:, 2] - obj_init_z) > 0.02))
                m["seal_max_xy_disp_cm"] = round(
                    float(np.nanmax(np.hypot(obj_xyz[:, 0] - obj_xyz[0, 0], obj_xyz[:, 1] - obj_xyz[0, 1])) * 100.0),
                    2,
                )
            elif scenario_name == "cappen_ep01" and np.all(np.isfinite(extra_xyz[-1])):
                m["cap_end_z_cm"] = round(float(extra_xyz[-1, 2] * 100.0), 2)
                m["cap_held_in_air"] = bool(extra_xyz[-1, 2] > 0.80)

            (sc_dir / f"{sid}_metrics.json").write_text(json.dumps(m, indent=2, ensure_ascii=False))
            print(
                f"  [{scenario_name}/{sid}] maxV={m['max_V_total_deg']:5.2f}d tipTilt={m['max_tip_tilt_deg']:5.2f}d "
                f"graspV={m['mean_grasp_V_deg']:+5.2f}d minF={m['min_finger_pct']:+6.1f}% asym={m['max_L1_R1_asym_pct']:5.1f}% "
                f"Fn={m['max_Fn_n']:5.1f}N lift={m['obj_max_lift_cm']:4.1f}cm ({m['wall_s']}s)",
                flush=True,
            )
    except Exception as exc:
        import traceback

        traceback.print_exc()
        err = exc
    finally:
        AstribotIsaacLabEnv._create_robot_config = orig_create
        try:
            env.close()
        except Exception:
            pass
    if err is not None:
        raise err


def compose_scenario(scenario_name: str, out_dir: Path, sids: list[str] | None = None, out_name: str | None = None) -> None:
    """Merge 6 scheme tile videos into one 1920x720 H.264 2x3 video + consolidated metrics.json."""
    sc_dir = (out_dir / scenario_name).resolve()
    if sids is None:
        sids = [s["id"] for s in SCHEMES[:6]]

    all_metrics = {}
    for s in SCHEMES:
        mp = sc_dir / f"{s['id']}_metrics.json"
        if mp.exists():
            all_metrics[s["id"]] = json.loads(mp.read_text())
    (sc_dir / "metrics.json").write_text(json.dumps(all_metrics, indent=2, ensure_ascii=False))

    caps = [cv2.VideoCapture(str(sc_dir / f"{sid}_tile.mp4")) for sid in sids]
    n_frames = min(int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps)
    stem = out_name or f"compare_2x3_{scenario_name}"
    raw_mp4 = sc_dir / f"{stem}_raw.mp4"
    h264_mp4 = sc_dir / f"{stem}.mp4"
    vw = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (1920, 720))
    written = 0
    for _ in range(n_frames):
        ok_frames = [c.read() for c in caps]
        if not all(ok for ok, _ in ok_frames):
            break
        fs = [f for _, f in ok_frames]
        grid = np.vstack([np.hstack(fs[:3]), np.hstack(fs[3:])])
        cv2.line(grid, (640, 0), (640, 720), (110, 110, 110), 2)
        cv2.line(grid, (1280, 0), (1280, 720), (110, 110, 110), 2)
        cv2.line(grid, (0, 360), (1920, 360), (110, 110, 110), 2)
        vw.write(grid)
        written += 1
    vw.release()
    for c in caps:
        c.release()

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        res = subprocess.run(
            [
                ffmpeg_bin, "-y", "-i", str(raw_mp4),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
                "-movflags", "+faststart", str(h264_mp4),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode == 0:
            raw_mp4.unlink(missing_ok=True)
            print(f">>> Composed H.264 2x3 video: {h264_mp4} ({written} frames @ 20fps)", flush=True)
            return
    raw_mp4.rename(h264_mp4)
    print(f">>> Composed mp4v 2x3 video: {h264_mp4} ({written} frames @ 20fps)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True, choices=list(SCENARIOS))
    parser.add_argument("--topology", choices=["openloop", "openloop_v2", "loop4bar", "mimic"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--compose", action="store_true")
    parser.add_argument("--compose-sids", nargs=6, default=None)
    parser.add_argument("--compose-name", default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/evaluation/gripper_parallel_ablation_20261126"))
    args = parser.parse_args()
    if args.compose:
        compose_scenario(args.scenario, args.out_dir, sids=args.compose_sids, out_name=args.compose_name)
    elif args.topology:
        run_topology(args.scenario, args.topology, args.out_dir, device=args.device)
    else:
        parser.error("Specify --topology or --compose")


if __name__ == "__main__":
    main()
