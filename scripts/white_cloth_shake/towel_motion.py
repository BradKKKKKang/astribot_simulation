"""Vertical centre pinch, whole-body lift and shake for the table-centred towel."""
import json

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from src.placement_analysis.reference_pose import UsdKinematics
from src.placement_analysis.robot_export import open_robot_stage
from src.simulation_config.robot_placement import resolve_robot_placement
from src.simulation_config.robot_profile import default_robot_profile
from .prepare import DT, FINGERS, sha, write_json
from .towel import centered_table_pose
from .trajectory import ARM, ARM_SPEED_LIMITS, TORSO_SPEED_LIMIT, PAD_LOCAL, WRIST, rot, smooth

TORSO = [f"astribot_torso_joint_{i}" for i in range(1, 5)]


def towel_phases(center):
    start = center + [0., 0., .011]
    high = center + [0., 0., .622]
    rows = []
    position, grip = start, 72.

    def move(label, steps, goal, closure):
        nonlocal position, grip
        for t in np.arange(1, steps + 1) / steps:
            s = smooth(t)
            rows.append((label, position + s*(goal-position), grip + s*(closure-grip)))
        position, grip = goal, closure

    move("settle", 2, start, 72.)
    move("approach", 12, center, 84.)
    move("close", 12, center, 100.)
    move("trial", 65, center + [0., 0., .035], 100.)
    move("trial", 30, position, 100.)
    move("lift", 380, high, 100.)
    move("hold", 50, high, 100.)
    for i in range(1, 201):
        t = i*DT
        ramp = smooth(np.clip(min(t, 2.-t)/.25, 0., 1.))
        rows.append(("shake", high + [0., 0., .03*ramp*np.sin(2*np.pi*1.5*t)], 100.))
    # Open while the hanging sheet is still under tension, then let it land.
    move("lower", 100, high - [0., 0., .065], 100.)
    move("release", 20, position, 0.)
    move("release", 90, position, 0.)
    move("retreat", 120, start + [-.11, 0., .21], 0.)
    move("rest", 110, position, 0.)
    return np.array([r[0] for r in rows]), np.stack([r[1] for r in rows]), np.array([r[2] for r in rows])


def initial_jaw_clearance(out, model, joint_pose, points, faces, thickness):
    """Check an expanded body-local bounding box around each actual finger collider."""
    from pxr import Usd
    proxy = Usd.Stage.Open(str((out / "robot_newton.usda").resolve()))
    hulls = {p.GetParent().GetName(): np.asarray(p.GetAttribute("points").Get())
             for p in proxy.Traverse() if p.GetName() == "NewtonCollision"}
    poses = model.snapshot(joint_pose, body_names=FINGERS)["body_poses_world"]
    margin = thickness / 2 + .001
    for name, pose in zip(FINGERS, poses):
        local = rot(pose).inv().apply(points - pose[:3])[faces]
        hull = hulls[name]
        candidates = ((local.min(axis=1) <= hull.max(axis=0) + margin).all(axis=1)
                      & (local.max(axis=1) >= hull.min(axis=0) - margin).all(axis=1))
        if candidates.any():
            raise ValueError(f"Initial towel triangles overlap the expanded {name} bounding box")
    return margin


def plan_towel(out):
    from pxr import UsdPhysics

    meta = json.loads((out / "asset.json").read_text())
    mesh = np.load(out / "mesh.npz")
    local = mesh["points"]
    points = centered_table_pose(local, meta["cloth_position"])
    patch = np.flatnonzero(np.linalg.norm(local[:, :2], axis=1) <= .011)
    corners = np.flatnonzero(np.isclose(abs(local[:, 0]), .25) & np.isclose(abs(local[:, 1]), .50))
    bounds = np.asarray(meta["table_bounds"])
    center = bounds.mean(axis=0)
    center[2] = bounds[1, 2] + .040
    # Measured S1 tracking under gravity at the tabletop.
    center[:2] += [-.002, .002]
    phases, tcp, grip = towel_phases(center)

    profile = default_robot_profile()
    stage, root, bodies = open_robot_stage(profile.model_path)
    placement = resolve_robot_placement(profile, dict(frame="world", xy=[0., 0.], yaw=0., grounding="geometry_min"),
                                        stage=stage)
    model = UsdKinematics(stage, root.GetPath(), bodies, world_transform=placement["world_transform"])
    names = list(model.joint_names)
    home = dict(placement["initial_joint_positions"])
    moving = TORSO + ARM
    seed = np.array([.88, -1.65, .77, 0., .05, .15, 1.26, 1.5, .32, -.18, -.33])
    for i, v in enumerate([-.05, .13, -1.24, 1.46, -.27, -.12, .29], 1):
        home[f"astribot_arm_left_joint_{i}"] = v
    limits = {}
    for prim in stage.Traverse():
        if prim.GetName() in moving and prim.IsA(UsdPhysics.RevoluteJoint):
            limits[prim.GetName()] = np.deg2rad([prim.GetAttribute(k).Get() for k in
                ("physics:lowerLimit", "physics:upperLimit")])
    low, high = np.array([limits[j] for j in moving]).T
    vmax = np.r_[np.full(len(TORSO), TORSO_SPEED_LIMIT), ARM_SPEED_LIMITS]
    # Leave a small margin for the native float32 articulation limit check.
    low += .003
    high -= .003
    fingers = profile.as_dict()["grippers"]["right"]
    q = np.tile([home[n] for n in names], (len(grip), 1))
    for name, sign in fingers["model_joints"].items():
        q[:, names.index(name)] = grip * fingers["radians_per_percent"] * sign

    def wrist(j):
        return model.snapshot({**home, **dict(zip(moving, j))}, body_names=[WRIST])["body_poses_world"][0]

    last = seed.copy()
    # Solve at 20 Hz, include every phase boundary, then interpolate the joint targets to 100 Hz.
    boundaries = np.flatnonzero(phases[:-1] != phases[1:])
    keys = np.unique(np.r_[np.arange(0, len(tcp), 5), boundaries, boundaries + 1, len(tcp)-1])
    samples = []
    worst = 0.
    vertical = Rotation.from_matrix([[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]])
    for i in keys:
        jaws = profile.sdk_joint_positions(dict(joint_targets_rad={}, gripper_percent={"right": grip[i]}))
        w, left, right = model.snapshot({**home, **jaws}, body_names=[WRIST, *FINGERS])["body_poses_world"]
        pads = [p[:3] + rot(p).apply(v) for p, v in zip((left, right), PAD_LOCAL)]
        offset = rot(w).inv().apply(np.mean(pads, axis=0) - w[:3])
        tilt = smooth(np.clip((tcp[i, 2] - center[2] - .06) / .48, 0., 1.))
        orientation = Rotation.from_euler("y", -42.*tilt, degrees=True) * vertical

        def residual(j):
            p = wrist(j)
            rr = rot(p)
            return np.r_[p[:3]+rr.apply(offset)-tcp[i], .22*(orientation.inv()*rr).as_rotvec(),
                         .001*(j-last)]

        if np.linalg.norm(residual(last)[:6]) > .00010:
            fit = least_squares(residual, last, bounds=(low, high), max_nfev=65, ftol=1e-7)
            last = fit.x
        err = np.linalg.norm(residual(last)[:6])
        worst = max(worst, err)
        if err > .0018:
            raise ValueError(f"Unreachable centre trajectory at {phases[i]}[{i}], z={tcp[i,2]:.3f}, error={err:.4f}")
        samples.append(last.copy())
    joints = PchipInterpolator(keys, samples, axis=0)(np.arange(len(grip)))
    speed = np.abs(np.diff(joints, axis=0)).max(axis=0) / DT
    if np.any(speed > vmax):
        raise ValueError(f"Centre trajectory exceeds joint velocity limits: {list(zip(moving,speed,vmax))}")
    q[:, [names.index(j) for j in moving]] = joints
    clearance = initial_jaw_clearance(out, model, dict(zip(names, q[0])), points, mesh["faces"], meta["thickness_m"])
    if np.any(points[:, :2] < bounds[0, :2]) or np.any(points[:, :2] > bounds[1, :2]):
        raise ValueError("Initial towel extends outside the tabletop")
    np.savez_compressed(out/"trajectory.npz", phase=phases, tcp=tcp, gripper_percent=grip,
                        joint_names=names, joints=q, pad_local=PAD_LOCAL, patch_ids=patch,
                        free_ids=corners, initial_points=points, world_transform=placement["world_transform"],
                        spawn_pose=placement["spawn_pose_world"])
    write_json(out/"trajectory.json", dict(reference="authored_table_center", target_m=center.tolist(),
               steps=len(grip), dt_s=DT, lift_m=.622, shake_peak_m=.03, patch_ids=patch.tolist(),
               initial_jaw_exclusion_margin_m=clearance, corner_ids=corners.tolist(), max_ik_residual=worst, robot_sha256=placement["model_composition_sha256"],
               trajectory_sha256=sha(out/"trajectory.npz")))
