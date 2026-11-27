"""Prepare a logged contact window or launch the isolated test simulator at its first boundary."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from real_eval_trial import PARTS, ROOT


def prepare(trace, output, start, end):
    if not 0 < start < end:
        raise ValueError("Choose a logged boundary with a preceding command and at least one following step")
    commands, velocities, states = [], [], []
    checkpoint = None
    prior = None
    with trace.open() as handle:
        for line in handle:
            row = json.loads(line)
            step = row.get("step_id", -1)
            if not start <= step <= end:
                continue
            if row["event"] == "command":
                parts = row["commands"]
                u = np.concatenate([[0.] * 3] + [parts["astribot_" + p]["position"] for p in PARTS[1:]])
                if step == start:
                    prior = u
                else:
                    commands.append(u)
                    velocities.append(np.concatenate([parts["astribot_" + p]["velocity"] for p in PARTS[1:]]))
            elif row["event"] == "state":
                states.append(np.concatenate([row["joints"]["astribot_" + p]["position"] for p in PARTS]))
                if step == start:
                    d = row["diagnostics"]
                    # The batch log exposes env-local world poses and world-space COM velocities.
                    objects = {k: {"pose": row["objects"][k]["pose_world"], "velocity": v[7:]}
                               for k, v in d["objects"].items()}
                    checkpoint = dict(source=str(trace), start=start, end=end,
                                      joint_names=d["joint_names"], joints=d["joints"], objects=objects)
    if prior is None or checkpoint is None or len(commands) != end-start or len(states) != len(commands)+1:
        raise ValueError("Incomplete archived window")
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "real.npz", command=commands, position=states,
                        previous_command=prior, recorded_velocity=velocities)
    (output / "checkpoint.json").write_text(json.dumps(checkpoint, indent=2))


def restore(env, point):
    from src.simulation_config.poses import pose_to_isaac
    robot = env.robot
    order = [point["joint_names"].index(n) for n in robot.joint_names]
    tensor = robot.data.default_joint_pos.torch.new_tensor
    def joint_array(key):
        return tensor(np.asarray(point["joints"][key])[order]).reshape(1, -1)
    robot.write_joint_state_to_sim(joint_array("position"), joint_array("velocity"))
    robot.set_joint_position_target(joint_array("position_target"))
    robot.set_joint_velocity_target(joint_array("velocity_target"))
    for name, data in point["objects"].items():
        body = env.scene[env.scene_object_keys["dynamic"][name]]
        body.write_root_pose_to_sim(tensor(pose_to_isaac(data["pose"])).reshape(1, 7))
        body.write_root_velocity_to_sim(tensor(data["velocity"]).reshape(1, 6))
        body.reset()
    for name in env.joint_target_filter.settings:
        target = point["joints"]["position_target"][point["joint_names"].index(name)]
        for grip in env.robot_profile_data["grippers"].values():
            if name in grip["model_joints"]:
                target /= grip["model_joints"][name] * grip["radians_per_percent"]
        env.joint_target_filter.previous[name] = target
    env.scene.write_data_to_sim()
    env.sim.physics_sim_view.update_articulations_kinematic()
    env.sim.forward()
    env.scene.update(dt=env.dt)


def launch(checkpoint, argv):
    # Only this test server process restores the archived state, before reset feedback and tracing.
    sys.path.insert(0, str(ROOT))
    import astribot_simulation_integrate
    from src.evaluation.managed import ManagedEvaluation
    point = json.loads(checkpoint.read_text())
    start_trace = ManagedEvaluation._start_trace
    def start_at_checkpoint(controller, env):
        restore(env, point)
        start_trace(controller, env)
    ManagedEvaluation._start_trace = start_at_checkpoint
    try:
        astribot_simulation_integrate.main(argv)
    finally:
        ManagedEvaluation._start_trace = start_trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("trace", type=Path)
    prep.add_argument("output", type=Path)
    prep.add_argument("start", type=int)
    prep.add_argument("end", type=int)
    server = sub.add_parser("launch")
    server.add_argument("checkpoint", type=Path)
    args, extra = parser.parse_known_args()
    if args.action == "prepare":
        if extra:
            parser.error(f"Unexpected arguments {extra}")
        prepare(args.trace, args.output, args.start, args.end)
    else:
        launch(args.checkpoint, extra)
