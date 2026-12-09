"""Generate an isolated managed test experiment, or replay real joint targets through Atlas."""
import argparse
import base64
import os
import uuid
from pathlib import Path

import numpy as np
if __package__:
    from . import gripper_parallel_test
else:
    import gripper_parallel_test

ROOT = Path(__file__).resolve().parents[2]
PARTS = ("chassis", "torso", "arm_left", "gripper_left", "arm_right", "gripper_right", "head")
SLICES = dict(zip(PARTS, (slice(0, 3), slice(3, 7), slice(7, 14), slice(14, 15),
                          slice(15, 22), slice(22, 23), slice(23, 25))))
CAMERAS = {"cam_high": "head_rgbd", "cam_left_wrist": "left_wrist_rgbd", "cam_right_wrist": "right_wrist_rgbd"}
SCENES = {"seal": "wooden_seal_fixed", "hammer": "hammer_under_box_fixed", "towel": "flatten_towel_fixed"}

# Parameters apply only to the generated experiment in the trial directory.
PROFILES = {
    "baseline": {},
    "hammer_arm": {
        "arm_left_joint_1_control": {"stiffness": 3900., "damping": 36.},
        "arm_left_joint_4_control": {"damping": 32.},
        "joint_command_filters": {
            "astribot_arm_left_joint_1": {"velocity_lookahead_s": .006},
            "astribot_arm_left_joint_4": {"velocity_lookahead_s": .008},
        },
    },
    "trial": {
        "gripper_left_control": {"stiffness": 600., "damping": 10.},
        "arm_left_joint_1_control": {"stiffness": 3900., "damping": 36.},
        "arm_left_joint_4_control": {"damping": 32.},
        "joint_command_filters": {
            "astribot_gripper_left_joint_L1": {"time_constant_s": .005},
            "astribot_torso_joint_3": {"time_constant_s": .080},
            "astribot_torso_joint_4": {"time_constant_s": .230},
            "astribot_head_joint_1": {"time_constant_s": .220},
            "astribot_head_joint_2": {"time_constant_s": .360},
        },
    },
}

PROFILES["seal_soft"] = {
    **PROFILES["trial"], "gripper_left_control": {"stiffness": 480., "damping": 8.},
}


# Both hands share the torso. These are simulation drive/feedback-filter settings,
# applied only after the live trial configuration is composed.
PROFILES["pose_load"] = {
    "torso_joint_1_control": {"stiffness": 2400., "damping": 210., "gravity_compensation_scale": 1.42},
    "torso_joint_2_control": {"gravity_compensation_scale": .89},
    "torso_joint_3_control": {"stiffness": 3200., "damping": 145., "gravity_compensation_scale": 2.0},
    "arm_left_joint_1_control": {"stiffness": 4400., "damping": 36.},
    "arm_left_joint_2_control": {"stiffness": 3800.},
    "arm_left_joint_4_control": {"damping": 32.},
    "joint_command_filters": {
        "astribot_torso_joint_3": {"time_constant_s": .075},
        "astribot_torso_joint_4": {"time_constant_s": .23},
        "astribot_arm_left_joint_1": {"velocity_lookahead_s": .009},
        "astribot_arm_left_joint_4": {"velocity_lookahead_s": .012},
    },
}


PROFILES["pose_fit"] = {
    "torso_joint_1_control": {"stiffness": 2400., "damping": 185., "gravity_compensation_scale": 1.24},
    "torso_joint_2_control": {"damping": 275., "gravity_compensation_scale": .85},
    "torso_joint_3_control": {"stiffness": 2400., "damping": 100., "gravity_compensation_scale": 2.6},
    "torso_joint_4_control": {"stiffness": 640., "damping": 52.},
    "arm_left_joint_1_control": {"stiffness": 4200., "damping": 36.},
    "arm_left_joint_2_control": {"stiffness": 5100.},
    "arm_left_joint_4_control": {"stiffness": 2700., "damping": 31.},
    "arm_right_joint_1_control": {"stiffness": 2100.},
    "arm_right_joint_4_control": {"stiffness": 2300., "damping": 35.},
    "joint_command_filters": {
        "astribot_torso_joint_1": {"time_constant_s": .012},
        "astribot_torso_joint_3": {"time_constant_s": .035},
        "astribot_torso_joint_4": {"time_constant_s": .19},
        "astribot_arm_left_joint_1": {"velocity_lookahead_s": .007},
        "astribot_arm_left_joint_2": {"velocity_lookahead_s": .012},
        "astribot_arm_left_joint_4": {"velocity_lookahead_s": .006},
        "astribot_arm_right_joint_1": {"velocity_lookahead_s": .013},
        "astribot_arm_right_joint_4": {"velocity_lookahead_s": .012},
    },
}


# Alternative for tests restricted to PD and command filtering.
PROFILES["pose_pd"] = {
    "torso_joint_1_control": {"stiffness": 900., "damping": 120.},
    "arm_left_joint_1_control": {"stiffness": 5200., "damping": 40.},
    "arm_left_joint_2_control": {"stiffness": 5200.},
    "arm_left_joint_4_control": {"stiffness": 4800.},
    "arm_right_joint_1_control": {"stiffness": 2750.},
    "arm_right_joint_4_control": {"stiffness": 4800.},
    "gripper_left_control": {"stiffness": 600., "damping": 10.},
    "joint_command_filters": {
        "astribot_torso_joint_1": {"time_constant_s": .010},
        "astribot_torso_joint_2": {"time_constant_s": .015},
        "astribot_torso_joint_3": {"time_constant_s": .065},
        "astribot_torso_joint_4": {"time_constant_s": .220},
        "astribot_arm_left_joint_1": {"velocity_lookahead_s": .004},
        "astribot_arm_left_joint_2": {"velocity_lookahead_s": .020},
        "astribot_arm_left_joint_3": {"velocity_lookahead_s": .008},
        "astribot_arm_right_joint_2": {"velocity_lookahead_s": .007},
        "astribot_arm_right_joint_3": {"velocity_lookahead_s": .014},
        "astribot_arm_right_joint_4": {"velocity_lookahead_s": .007},
        "astribot_gripper_left_joint_L1": {"time_constant_s": .005},
    },
}


PROFILES["pose_release"] = {
    **PROFILES["pose_fit"],
    "gripper_left_control": PROFILES["pose_pd"]["gripper_left_control"],
    "joint_command_filters": {
        **PROFILES["pose_fit"]["joint_command_filters"],
        "astribot_gripper_left_joint_L1": {"time_constant_s": .005},
    },
}

# Latest robot settings with only finger effort and derivative gain varied.
for effort in (4, 8, 12):
    for suffix, damping in (("1p5", 1.5), ("4", 4.0)):
        PROFILES[f"grip_e{effort}_d{suffix}"] = {
            f"gripper_{side}_control": {"effort_limit": float(effort), "damping": damping}
            for side in ("left", "right")
        }
# Secondary high-limit check for the later, sustained over-opening in the contact trace.
PROFILES["grip_e24_d1p5"] = {
    f"gripper_{side}_control": {"effort_limit": 24., "damping": 1.5}
    for side in ("left", "right")
}


PROFILES.update(gripper_parallel_test.PROFILES)


def configure(args):
    import yaml
    from src.simulation_config.experiment_config import resolve_experiment, fingerprint
    from src.simulation_config.robot_profile import build_simulation_config

    case = args.input.name
    scene = SCENES[case[:-2]]
    from scripts.flatten_towel_benchmark import FOLDERS
    layout = ROOT / "config/experiments/evaluation" / scene / FOLDERS[args.engine] / (case[-2:] + ".yaml")
    spec = yaml.safe_load(layout.read_text())
    # The generated experiment lives outside the batch directory. Rebase only the
    # sidecar path; retain the measured placement, checksum and preset clearance.
    for obj in spec["scene"].get("overrides", {}).get("objects", {}).values():
        nodal = obj.get("placement", {}).get("initial_nodal_state")
        if nodal:
            nodal["path"] = str((layout.parent / nodal["path"]).resolve(strict=True))
    for key in ("robot", "scene", "robot_placement", "task"):
        spec[key]["ref"] = str((layout.parent / spec[key]["ref"]).resolve())
    real = np.load(args.input / "real.npz")
    q = real["position"][0]
    pose = {"joint_targets_rad": {"astribot_" + part: q[SLICES[part]].tolist()
                                  for part in ("torso", "arm_left", "arm_right", "head")},
            "gripper_percent": {side: float(np.clip(q[SLICES["gripper_" + side]][0], 0, 100))
                                for side in ("left", "right")}}
    # Replace the complete pose so the original calibration-file provenance is not inherited.
    sections = resolve_experiment(layout)["sections"]
    task = sections["task"]
    task["initial_pose"] = pose
    spec["task"] = task
    robot = sections["robot"]
    overrides = dict(PROFILES[args.profile])
    if "joint_command_filters" in overrides:
        filters = build_simulation_config(robot)["joint_command_filters"]
        for name, change in overrides["joint_command_filters"].items():
            filters[name].update(change)
        overrides["joint_command_filters"] = filters
    robot["simulation_overrides"].update(overrides)
    gripper_parallel_test.apply_trial_layer(args.profile, robot, args.out, ROOT)
    spec["robot"] = robot
    if args.profile == "coupled_substeps4":
        spec["runtime"]["simulation"]["physics_substeps"] = 4
    spec["runtime"]["evaluation"]["max_steps"] = min(len(real["command"]), args.steps)
    spec["name"] = f"alignment_{case}_{args.profile}"
    spec["output"]["root"] = str(args.out.resolve() / "physics")
    args.out.mkdir(parents=True, exist_ok=True)
    config = args.out / "experiment.yaml"
    config.write_text(yaml.safe_dump(spec, sort_keys=False))
    (args.out / "fingerprint").write_text(fingerprint(resolve_experiment(config)["sections"]))


def replay(args):
    from astribot_eval.simulation.episode import validate_snapshot
    from astribot_eval.simulation.rpc import SimulationRPC, validate_description
    from astribot_sdk.core.astribot_api.astribot_client import Astribot
    if os.environ.get("ROS_LOCALHOST_ONLY") != "1" or not os.environ.get("ROS_DOMAIN_ID"):
        raise ValueError("Select the isolated loopback simulation domain")
    rpc = SimulationRPC(timeout_s=float(os.environ.get("REPLAY_RPC_TIMEOUT_S", 90)))
    sdk = None
    step = 0
    identity = None
    real = np.load(args.input / "real.npz")
    positions, velocities, sent = [], [], []
    recorded_velocity = real["recorded_velocity"] if "recorded_velocity" in real else None
    def record(snapshot):
        for field, store in (("position", positions), ("velocity", velocities)):
            store.append(np.concatenate([snapshot["joints"]["astribot_" + p][field] for p in PARTS]))
        for key, im in snapshot.get("images", {}).items():
            (args.out / f"sim_{CAMERAS[key]}_{step:04}.jpg").write_bytes(base64.b64decode(im["data_base64"]))
    try:
        desc = validate_description(rpc.call("describe"))
        if desc["config_fingerprint"] != (args.out / "fingerprint").read_text():
            raise ValueError("The live simulation differs from this trial configuration")
        identity = dict(run_id="align-" + uuid.uuid4().hex, episode_id=1,
                        config_fingerprint=desc["config_fingerprint"])
        def check(snapshot, images):
            return validate_snapshot(snapshot, parts=desc["parts"], images=images, step_id=step, **identity)
        snap = check(rpc.call("reset", step_id=0, payload={"seed": desc["evaluation"]["seed"]}, **identity)["snapshot"], True)
        record(snap)
        sdk = Astribot(freq=100., simulation_capture=True)
        capture = sdk.astribot_interface.simulation_capture
        sdk.set_head_follow_effector(False)
        capture.anchor(snap["joints"])
        names = ["astribot_" + p for p in PARTS[1:]]
        if "previous_command" in real:
            # Seed native finite differences with the archived preceding setpoint.
            # Discard this capture locally; it precedes the first replayed ROS step.
            with capture.lock:
                capture.collecting = True
                try:
                    previous = [real["previous_command"][SLICES[p]].tolist() for p in PARTS[1:]]
                    sdk.set_joints_position(names, previous, control_way="direct", use_wbc=False, add_default_torso=False)
                finally:
                    capture.collected = {}
                    capture.collecting = False
        for idx, target in enumerate(real["command"][:desc["evaluation"]["max_steps"]]):
            values = [target[SLICES[p]].tolist() for p in PARTS[1:]]
            with capture.lock:
                capture.collected = {}
                capture.collecting = True
                try:
                    sdk.set_joints_position(names, values, control_way="direct", use_wbc=False, add_default_torso=False)
                    if set(capture.collected) != set(names):
                        raise ValueError("SDK did not produce all six joint groups")
                    cmd = {name: {"joint_names": desc["parts"][name]["joint_names"],
                                  "position": list(capture.collected[name][0]),
                                  "velocity": list(capture.collected[name][1])} for name in names}
                finally:
                    capture.collecting = False
            step = idx + 1
            if recorded_velocity is not None and not np.allclose(
                np.concatenate([cmd[n]["velocity"] for n in names]), recorded_velocity[idx],
                rtol=0., atol=1e-10
            ):
                raise ValueError(f"SDK velocity differs from archive at step {step}")
            images = step % args.image_stride == 0
            snap = check(rpc.call("step", **identity, step_id=step, payload={
                "dt": .01, "commands": cmd, "capture_images": images})["snapshot"], images)
            capture.bind_feedback(snap["joints"])
            record(snap)
            sent.append(np.concatenate([cmd[n]["position"] for n in names]))
            if step % 250 == 0:
                print(f"{step} physical steps", flush=True)
            if snap["terminal"]["done"]:
                break
        np.savez_compressed(args.out / "result.npz", position=positions, velocity=velocities, command=sent)
    finally:
        try:
            if identity:
                rpc.call("stop", **identity, step_id=step, payload={"reason": "aborted"})
        finally:
            try:
                if sdk is not None:
                    sdk.shutdown()
            finally:
                rpc.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("configure", "replay"))
    p.add_argument("input", type=Path, help="directory from real_eval_inputs.py")
    p.add_argument("out", type=Path, help="new per-trial output directory")
    p.add_argument("--profile", choices=PROFILES, default="baseline")
    p.add_argument("--engine", choices=("newton", "newton_vbd", "newton_stiffgipc"), default="newton")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--image-stride", type=int, default=50)
    a = p.parse_args()
    if a.image_stride < 1:
        p.error("--image-stride must be positive")
    (configure if a.action == "configure" else replay)(a)
