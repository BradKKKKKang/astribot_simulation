"""Plan a deterministic joint trajectory using the S1 USD joint frames and actual jaw pads."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from src.placement_analysis.reference_pose import UsdKinematics
from src.placement_analysis.robot_export import open_robot_stage
from src.simulation_config.robot_placement import resolve_robot_placement
from src.simulation_config.robot_profile import default_robot_profile
from .prepare import DT, FINGERS, sha, write_json

ARM = [f"astribot_arm_right_joint_{i}" for i in range(1, 8)]
# Calibrated S1 trajectory ceilings (rad/s), in the joint order used by both planners.
ARM_SPEED_LIMITS = np.array([8.4, 8.4, 8.4, 15., 20., 16.8, 16.8])
TORSO_SPEED_LIMIT = 1.8
WRIST = "astribot_arm_right_link_7"
# CAD inner pad plane in each L11/R11 collision mesh at the distal contact patch.
PAD_LOCAL = np.array([[-.00575, 0., .070], [.00575, 0., .070]])


def rot(pose):
    return Rotation.from_quat(np.roll(pose[3:], -1))


def smooth(t):
    return t**3 * (10 - 15*t + 6*t*t)


def phases(target):
    start = target + [-.085, 0., .085]
    high = target + [.060, .015, .215]
    rows = []
    position = start
    grip = 0.

    def go(name, n, dest, percent):
        nonlocal position, grip
        for t in np.arange(1, n+1)/n:
            s = smooth(t)
            rows.append((name, position + s*(dest-position), grip + s*(percent-grip)))
        position, grip = dest, percent

    go("settle", 35, start, 0.)
    go("approach", 130, target, 0.)
    go("close", 45, target, 100.)
    go("trial", 45, target + [0., 0., .03], 100.)
    go("trial", 30, position, 100.)
    go("lift", 120, high, 100.)
    go("hold", 50, high, 100.)
    for i in range(1, 201):
        t = i * DT
        ramp = smooth(np.clip(min(t, 2.-t)/.25, 0., 1.))
        rows.append(("shake", high + [0., 0., .03*ramp*np.sin(2*np.pi*1.5*t)], grip))
    go("lower", 135, target + [.055, 0., .085], 100.)
    go("release", 45, position, 0.)
    go("retreat", 80, start, 0.)
    go("rest", 100, start, 0.)
    return np.array([r[0] for r in rows]), np.stack([r[1] for r in rows]), np.array([r[2] for r in rows])


def material_patch(points, mesh, meta):
    boundary = mesh["boundary"]
    edge_x = meta["table_bounds"][0][0]
    top = meta["table_bounds"][1][2]
    desired = np.array([edge_x-.027, -.20, top-.012])
    candidates = boundary[(points[boundary, 0] < edge_x-.008) & (points[boundary, 2] > top-.09)]
    if not len(candidates):
        raise ValueError("No exposed hem on the robot side after settling")
    anchor = candidates[np.argmin(np.linalg.norm(points[candidates]-desired, axis=1))]
    source = mesh["points"]
    # Track material neighbours on the same sheet through folds.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    edges = mesh["edges"]
    lengths = np.linalg.norm(source[edges[:, 0]] - source[edges[:, 1]], axis=1)
    graph = coo_matrix((lengths, edges.T), shape=(len(source), len(source))).tocsr()
    distances = dijkstra(graph, directed=False, indices=int(anchor))
    patch = np.flatnonzero(distances < .015)
    free = boundary[distances[boundary] >= np.percentile(distances[boundary], 97)]
    return patch, free, points[patch].mean(0)


def plan_trajectory(out):
    from pxr import UsdPhysics
    profile = default_robot_profile()
    stage, root, bodies = open_robot_stage(profile.model_path)
    declaration = dict(frame="world", xy=[0., 0.], yaw=0., grounding="geometry_min")
    placement = resolve_robot_placement(profile, declaration, stage=stage)
    model = UsdKinematics(stage, root.GetPath(), bodies, world_transform=placement["world_transform"])
    seed = np.array([.05, .15, 1.26, 1.5, .32, -.18, -.33])
    home = dict(placement["initial_joint_positions"])
    for part, angles in [("torso", [.88, -1.65, .77, 0.]), ("arm_left", [-.05,.13,-1.24,1.46,-.27,-.12,.29])]:
        home.update({f"astribot_{part}_joint_{i}": v for i, v in enumerate(angles, 1)})
    limits = {}
    for p in stage.Traverse():
        if p.GetName() in ARM and p.IsA(UsdPhysics.RevoluteJoint):
            limits[p.GetName()] = np.deg2rad([p.GetAttribute("physics:lowerLimit").Get(),
                                              p.GetAttribute("physics:upperLimit").Get()])
    lower, upper = np.stack([limits[j] for j in ARM]).T
    data = np.load(out / "mesh.npz")
    meta = json.loads((out / "asset.json").read_text())
    # Recorded after two seconds of free settling. A fresh GPU settle
    # can expose a different fold, which changes the grasp and invalidates paired replay.
    settled_path = Path(__file__).with_name("settled_reference.npz")
    with np.load(settled_path) as checkpoint:
        points = checkpoint["points"]
    if points.shape != data["points"].shape or not np.all(np.isfinite(points)):
        raise ValueError("Invalid white-cloth reference checkpoint")
    patch, free, target = material_patch(points, data, meta)
    # Seat the jaw faces onto the patch rather than pinching the outer lip.
    target = target + [.007, 0., .005]
    labels, tcp, percent = phases(target)
    names = list(model.joint_names)
    q = np.array([[home[n] for n in names]] * len(tcp))
    grip_cfg = profile.as_dict()["grippers"]["right"]
    for name, sign in grip_cfg["model_joints"].items():
        q[:, names.index(name)] = percent * grip_cfg["radians_per_percent"] * sign

    # Compute the moving pad midpoint relative to the wrist once per gripper setting.
    def pose(arm):
        j = dict(home, **dict(zip(ARM, arm)))
        return np.array(model.snapshot(j, body_names=[WRIST])["body_poses_world"][0])

    offsets = {}
    for g in np.unique(percent):
        gripper = profile.sdk_joint_positions(dict(joint_targets_rad={}, gripper_percent={"right":g}))
        wrist, *jaws = model.snapshot({**home, **gripper}, body_names=[WRIST, *FINGERS])["body_poses_world"]
        centers = np.stack([p[:3] + rot(p).apply(v) for p,v in zip(jaws, PAD_LOCAL)])
        offsets[g] = rot(wrist).inv().apply(centers.mean(0) - wrist[:3])
    # Seat the lower jaw beneath the hem, approaching from outside the near table edge.
    adjacent = data["faces"][np.any(np.isin(data["faces"], patch), axis=1)]
    triangles = points[adjacent]
    z_normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]).sum(0)
    x = -z_normal / np.linalg.norm(z_normal)
    y = np.array([-.65, -.76, 0.])
    y -= x * (x @ y)
    y /= np.linalg.norm(y)
    axes = Rotation.from_matrix(np.column_stack((x, y, np.cross(x, y))))

    def error(joints, desired, offset):
        wrist = pose(joints)
        orientation = rot(wrist)
        position_error = wrist[:3] + orientation.apply(offset) - desired
        return np.r_[position_error, .20 * (axes.inv() * orientation).as_rotvec()]

    initial = least_squares(lambda j: np.r_[error(j, tcp[0], offsets[percent[0]]), .0002*(j-seed)],
                            seed, bounds=(lower, upper), max_nfev=100)
    arm = initial.x
    indices = [names.index(j) for j in ARM]
    # Warm-start successive targets. Preserve previous coordinates on redundant arm.
    last_key = None
    for i, (desired, g) in enumerate(zip(tcp, percent)):
        key = (*np.round(desired, 8), round(g, 6))
        if key != last_key:
            for _ in range(15):
                e = error(arm, desired, offsets[g])
                if np.linalg.norm(e) < .00005:
                    break
                eps = 1e-5
                jac = np.column_stack([(error(arm+d, desired, offsets[g])-e)/eps for d in np.eye(7)*eps])
                arm = np.clip(arm - jac.T @ np.linalg.solve(jac@jac.T + 1e-6*np.eye(6), e),
                              lower + 1e-6, upper - 1e-6)
            if np.linalg.norm(error(arm, desired, offsets[g])) > .0002:
                prior = arm.copy()
                arm = least_squares(lambda j: np.r_[error(j, desired, offsets[g]), .0003*(j-prior)],
                                    prior, bounds=(lower, upper), max_nfev=80).x
            if np.linalg.norm(error(arm, desired, offsets[g])) > .001:
                raise ValueError(f"Unreachable right pad pose at {labels[i]} step {i}, target {desired}")
            last_key = key
        q[i, indices] = arm
    velocity = np.abs(np.diff(q[:, indices], axis=0))/DT
    if np.any(velocity > ARM_SPEED_LIMITS):
        peak_steps = velocity.argmax(0)
        raise ValueError(f"Arm velocity limit exceeded: {velocity.max(0)}, steps {peak_steps}, phases {labels[peak_steps]}")
    np.savez_compressed(out/"trajectory.npz", phase=labels, tcp=tcp, gripper_percent=percent,
        joints=q, joint_names=names, pad_local=PAD_LOCAL, patch_ids=patch, free_ids=free,
        settled_points=points, world_transform=placement["world_transform"], spawn_pose=placement["spawn_pose_world"])
    write_json(out/"trajectory.json", dict(reference=settled_path.name, settled_sha256=sha(settled_path),
        robot_sha256=placement["model_composition_sha256"], steps=len(q), dt_s=DT,
        target_m=target.tolist(), patch_ids=patch.tolist(), peak_arm_speed_rad_s=velocity.max(0).tolist(),
        trajectory_sha256=sha(out/"trajectory.npz")))


def robot_config(traj, model_path=None):
    import isaaclab.sim as sim
    from isaaclab.assets import ArticulationCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from src.simulation_config.robot_profile import build_simulation_config
    profile = default_robot_profile()
    params = build_simulation_config(profile)
    joints = dict(zip(traj["joint_names"].tolist(), traj["joints"][0].tolist()))
    actuators = {}
    for name in joints:
        key = name.removeprefix("astribot_")
        if key.startswith("gripper"):
            key = key.split("_joint_")[0]
        cfg = params[key+"_control"]
        actuators[name] = ImplicitActuatorCfg(joint_names_expr=[name], stiffness=cfg["stiffness"],
                            damping=cfg["damping"], joint_effort_limit=cfg["effort_limit"],
                            joint_velocity_limit=cfg.get("velocity_limit_sim"))
    spawn = traj["spawn_pose"]
    return ArticulationCfg(prim_path="{ENV_REGEX_NS}/Robot", actuators=actuators,
        spawn=sim.UsdFileCfg(usd_path=str(model_path or profile.model_path)),
        init_state=ArticulationCfg.InitialStateCfg(pos=tuple(spawn[:3]), rot=tuple(np.roll(spawn[3:], -1)),
                                                    joint_pos=joints))
