"""Isolated Isaac Lab 3 scene. No ROS nodes or hardware interfaces."""
from contextlib import chdir, nullcontext
import json
from time import perf_counter

import numpy as np

from .prepare import DT, FINGERS, ROOT, SETTLE_STEPS, SUBSTEPS, sha, write_json

ROBOT = "/World/envs/env_0/Robot"
CLOTH = "/World/envs/env_0/Cloth"
TABLETOP = "/World/envs/env_0/Table/TabletopContact"


def towel_vbd_contacts(model):
    # The Newton manager imports USD. Kit must load its USD runtime first.
    from .towel_vbd import collision_pipeline
    return collision_pipeline(model)


def physics_config(backend, mode, *, towel=False, vbd_contact="full"):
    if backend == "physx":
        from isaaclab_physx.physics import PhysxCfg
        return PhysxCfg()
    from isaaclab_newton.physics import (MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg,
                                         NewtonSoftContactCfg, VBDSolverCfg)
    from isaaclab_contrib.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg
    coupled_vbd = backend == "vbd" and towel and mode in ("trial", "shake")
    pads_only = coupled_vbd and vbd_contact == "pads"
    robot_substeps = 1
    if backend == "stiffgipc":
        from .stiffgipc_cfg import StiffGIPCTowelCfg
        if not towel or mode not in ("trial", "shake"):
            raise ValueError("StiffGIPC supports the navy_towel trial and shake with the prepared VBD layer")
        from .stiffgipc_material import dry_profile
        dry, profile = dry_profile()
        cloth_solver = StiffGIPCTowelCfg(material=dry, profile=profile)
        if np.isclose(profile["dt"], DT, rtol=0, atol=1e-10):
            robot_substeps = SUBSTEPS
    elif backend == "agipc":
        from src.agipc.config import AGIPCSolverCfg
        cloth_solver = AGIPCSolverCfg()
    else:
        cloth_solver = VBDSolverCfg(iterations=16, particle_enable_self_contact=True,
                                    particle_self_contact_radius=.0015, particle_self_contact_margin=.003,
                                    rigid_body_particle_contact_buffer_size=8192 if pads_only else 65536)
    solver = cloth_solver
    if mode == "empty":
        solver = MJWarpSolverCfg(integrator="implicitfast")
    elif mode != "settle":
        robot_bodies = [ROBOT, TABLETOP] if towel else [ROBOT]
        proxy_bodies = [ROBOT + "/.*astribot_gripper_right_Link_.*", ROBOT + "/.*astribot_arm_right_link_7"]
        if backend == "stiffgipc" or pads_only:
            proxy_bodies = [ROBOT + "/.*" + name for name in FINGERS]
        if towel:
            proxy_bodies.append(TABLETOP)
        pipeline = NewtonCollisionPipelineCfg(enable_rigid_soft_full_surface_contact=towel)
        if pads_only:
            pipeline = towel_vbd_contacts
        if coupled_vbd:
            cloth_solver.class_type = "scripts.white_cloth_shake.towel_vbd:NewtonTowelVBDManager"
        solver = CouplerProxyCfg(entries=[
            CouplerEntryCfg(name="robot", solver_cfg=MJWarpSolverCfg(integrator="implicitfast"),
                            bodies=robot_bodies, substeps=robot_substeps),
            CouplerEntryCfg(name="cloth", solver_cfg=cloth_solver, all_particles=True, include_static_shapes=not towel)],
            proxies=[CouplerProxyMappingCfg(source="robot", destination="cloth",
                        # The measured MJWarp jaw motion drives the towel contact proxy.
                        # Full-surface pinch impulses are unstable when fed back to this position servo.
                        bodies=proxy_bodies, proxy_relaxation=0. if towel else 1.,
                        mass_scale=64. if towel else 1.,
                        collide_interval=1, collision_pipeline=pipeline)])
    if backend in ("agipc", "stiffgipc") and mode in ("trial", "shake"):
        solver.proxies[0].mode = "staggered"
        solver.proxies[0].collision_pipeline = None
        solver.proxies[0].collide_interval = None
    if backend == "stiffgipc":
        solver.class_type = "scripts.white_cloth_shake.stiffgipc:NewtonStiffTowelCouplerManager"
    return NewtonCfg(solver_cfg=solver, num_substeps=SUBSTEPS if coupled_vbd else 1, use_cuda_graph=coupled_vbd,
                     soft_contact_cfg=NewtonSoftContactCfg(soft_contact_ke=6e4 if towel else 8e3, soft_contact_kd=.02,
                                                          soft_contact_mu=2.4 if towel else 1.6))


def cloth_config(backend, out, meta, author):
    import isaaclab.sim as sim
    from isaaclab.assets import DeformableObjectCfg
    name = meta.get("asset_name", "white_cloth")
    thickness = meta["thickness_m"]
    density = meta["areal_density_kg_m2"]
    initial = DeformableObjectCfg.InitialStateCfg(pos=tuple(meta["cloth_position"]),
                                                  rot=tuple(meta["cloth_rotation_xyzw"]))
    if not author:
        path = out / f"{name}_{backend}.usda"
        if not path.is_file():
            raise FileNotFoundError(f"Run {backend} settle first to author {path}")
        return DeformableObjectCfg(prim_path=CLOTH, spawn=sim.UsdFileCfg(usd_path=str(path)),
                                   init_state=initial)
    if backend == "physx":
        from isaaclab_physx.sim.schemas import PhysxCollisionCfg, PhysxDeformableBodyCfg
        from isaaclab_physx.sim.spawners.materials import PhysxSurfaceDeformableBodyMaterialCfg
        props = [sim.OmniPhysicsDeformableBodyCfg(mass=meta["assumed_mass_kg"]),
                 PhysxDeformableBodyCfg(solver_position_iteration_count=32, self_collision=True)]
        material = PhysxSurfaceDeformableBodyMaterialCfg(density=density / thickness,
                  surface_thickness=thickness, youngs_modulus=1e6, poissons_ratio=.3,
                  surface_bend_stiffness=1e4, elasticity_damping=.01, bend_damping=.01,
                  static_friction=2.0, dynamic_friction=1.6)
        offsets = {"/sim_mesh": [PhysxCollisionCfg(rest_offset=.001, contact_offset=.003)]}
    else:
        from isaaclab_newton.sim.spawners.materials import NewtonSurfaceDeformableBodyMaterialCfg
        props = []
        offsets = None
        material = NewtonSurfaceDeformableBodyMaterialCfg(density=density, particle_radius=.003 if name == "navy_towel" else .002,
                     tri_ke=500., tri_ka=500., tri_kd=.001,
                     edge_ke=.35 if name == "navy_towel" else .02, edge_kd=.0001)
    return DeformableObjectCfg(prim_path=CLOTH, spawn=sim.UsdFileCfg(
        usd_path=str(out / meta.get("physics_geometry", f"{name}.usdc")), surface_deformable_props=props,
        physics_material=material, collision_props=offsets),
        init_state=initial)


def export_asset(stage, backend, out, name, geometry):
    from pxr import Sdf, Usd, UsdGeom
    from .prepare import stage_with_root
    path = out / f"{name}_{backend}.usda"
    # Copy only the cloth subtree (and re-anchor its geometry reference).
    asset = stage_with_root(path, "Cloth")
    Sdf.CopySpec(stage.GetRootLayer(), Sdf.Path(CLOTH), asset.GetRootLayer(), Sdf.Path("/Cloth"))
    root = asset.GetPrimAtPath("/Cloth")
    root.GetReferences().SetReferences([Sdf.Reference(f"./{geometry}")])
    UsdGeom.Xformable(root).ClearXformOpOrder()
    asset.GetRootLayer().Save()
    return inspect_asset(Usd.Stage.Open(str(path)), "/Cloth")


def inspect_asset(stage, root_path):
    from pxr import UsdShade
    mesh = stage.GetPrimAtPath(root_path + "/sim_mesh")
    tokens = str(mesh.GetMetadata("apiSchemas"))
    material, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial("physics")
    if "SurfaceDeformableSimAPI" not in tokens or not material:
        raise RuntimeError(f"Invalid surface asset at {root_path}: {tokens}, material {material}")
    return dict(mesh=str(mesh.GetPath()), schemas=tokens, material=str(material.GetPath()))


def simulate(args):
    from isaaclab.app import launch_simulation
    out = args.out.resolve()
    meta = json.loads((out / "asset.json").read_text())
    for name, digest in meta["files"].items():
        if sha(out / name) != digest:
            raise ValueError("Prepared asset changed: " + name)
    path = out / args.backend / args.mode
    path.mkdir(parents=True, exist_ok=True)
    status = dict(backend=args.backend, mode=args.mode, status="starting", step=0)
    vbd_contact = getattr(args, "vbd_contact", "full")
    if args.backend == "agipc" and args.mode in ("trial", "shake"):
        status["coupling"] = "MJWarp measured proxies to AGIPC fine-mesh CCD and IPC contact"
    if args.backend == "vbd" and meta.get("asset_name") == "navy_towel" and args.mode in ("trial", "shake"):
        surfaces = "full-surface pads and point-box tabletop" if vbd_contact == "pads" else "full-surface gripper, wrist and tabletop"
        status["coupling"] = f"MJWarp to VBD, {surfaces}, one-way, proxy mass scale 64"
        status["vbd_contact"] = vbd_contact
    if args.backend == "stiffgipc":
        status["coupling"] = "MJWarp measured jaws drive StiffGIPC through one-way fixed-joint targets"
    write_json(path / "status.json", status)
    try:
        physics = physics_config(args.backend, args.mode, towel=meta.get("asset_name") == "navy_towel",
                                 vbd_contact=vbd_contact)
        # Kit also renders the same camera for both solvers.
        launcher = {"headless": True, "visualizer": ["none"], "require_kit": True,
                    "device": args.device, "enable_cameras": args.video}
        # The native StiffGIPC wheel writes timeCost.txt in the process working directory.
        native_workdir = chdir(path) if args.backend == "stiffgipc" else nullcontext()
        with native_workdir, launch_simulation(physics, launcher) as resolved:
            try:
                run(args, out, path, meta, status, resolved)
            except Exception as error:
                status.update(status="failed", error=str(error))
                write_json(path / "status.json", status)
                raise
    except (Exception, SystemExit) as error:
        status.update(status="failed", error=str(error))
        write_json(path / "status.json", status)
        raise


def run(args, out, path, meta, status, physics):
    import isaaclab.sim as sim_utils
    from isaaclab.utils import instantiate
    # The robot runs at 400 Hz on both coupled paths. VBD nests the four
    # coupled ticks in Newton; native 10 ms IPC nests them in the robot entry.
    ticks = SUBSTEPS
    if args.backend == "vbd":
        ticks = SUBSTEPS // physics.num_substeps
    elif args.backend == "stiffgipc":
        ticks = SUBSTEPS // physics.solver_cfg.entries[0].substeps
    tick_dt = DT / ticks
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
        device=args.device, dt=tick_dt, physics=physics, render_interval=ticks * 5))
    stage = sim_utils.get_current_stage()
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.assets import AssetBaseCfg
    scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=3., filter_collisions=False)
    for name, file in [("Table", out / "table.usdc"), ("Enclosure", ROOT / meta["background"])]:
        setattr(scene_cfg, name.lower(), AssetBaseCfg(prim_path="{ENV_REGEX_NS}/" + name,
                spawn=sim_utils.UsdFileCfg(usd_path=str(file))))
    scene_cfg.ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg(color=(0., 0., 0.)))
    # Both Newton cloth solvers consume the same authored topology and material layer.
    layer_backend = "vbd" if args.backend in ("agipc", "stiffgipc") else args.backend
    name = meta.get("asset_name", "white_cloth")
    layer_path = out / f"{name}_{layer_backend}.usda"
    author = args.mode == "settle" and not (args.backend == "agipc" and layer_path.is_file())
    if args.mode != "empty":
        cfg = cloth_config(layer_backend, out, meta, author=author)
        cfg.prim_path = "{ENV_REGEX_NS}/Cloth"
        if args.backend == "physx":
            cfg.cloning_contexts = ("isaaclab.cloner:UsdReplicateContext",)
        scene_cfg.cloth = cfg
    if args.mode != "settle":
        from .trajectory import robot_config
        with np.load(out / "trajectory.npz", allow_pickle=False) as samples:
            trajectory = dict(samples)
        status["trajectory_sha256"] = sha(out / "trajectory.npz")
        scene_cfg.robot = robot_config(trajectory, out / "robot_newton.usda" if args.backend in ("agipc", "stiffgipc", "vbd") else None)
    if args.video:
        from isaaclab.sensors import CameraCfg
        from scipy.spatial.transform import Rotation
        if meta.get("asset_name") == "navy_towel":
            eye, target = np.array([1.30, -1.36, 1.54]), [.43, 0., 1.02]
        else:
            eye, target = np.array([.98, -1.26, 1.34]), [.23, -.14, .91]
        backward = eye - target
        backward /= np.linalg.norm(backward)
        right = np.cross([0., 0., 1.], backward)
        right /= np.linalg.norm(right)
        orientation = Rotation.from_matrix(np.column_stack((right, np.cross(backward, right), backward)))
        scene_cfg.camera = CameraCfg(prim_path="{ENV_REGEX_NS}/DemoCamera", width=800, height=600,
                             offset=CameraCfg.OffsetCfg(pos=tuple(eye), rot=tuple(orientation.as_quat()),
                                                        convention="opengl"),
                             data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(
                                 focal_length=16. if meta.get("asset_name") == "navy_towel" else 18., clipping_range=(.03, 10.)))
    scene = instantiate(scene_cfg)
    robot = scene["robot"] if args.mode != "settle" else None
    if robot:
        from src.simulation_config.robot_placement import transform_world_fixed_anchors
        transform_world_fixed_anchors(stage, ROBOT + "/astribot_whole_body", trajectory["world_transform"].tolist())
        if args.backend == "physx" and meta.get("asset_name") == "navy_towel":
            from src.sim_assets_tools.newton_robot import bind_pad_material
            fingers = [stage.GetPrimAtPath(f"{ROBOT}/astribot_whole_body/{body}/collisions") for body in FINGERS]
            bind_pad_material(stage, "/World/FingertipRubber", fingers)
    camera = scene["camera"] if args.video else None
    cloth = scene["cloth"] if args.mode != "empty" else None
    if cloth is not None:
        status["asset"] = (export_asset(stage, layer_backend, out, name, meta.get("physics_geometry", f"{name}.usdc"))
                           if author else inspect_asset(stage, CLOTH))
        status["physics_asset_sha256"] = sha(layer_path)
    sim.reset()
    import torch
    mesh = np.load(out / "mesh.npz")
    if cloth is not None:
        from scipy.spatial.transform import Rotation
        expected = Rotation.from_quat(meta["cloth_rotation_xyzw"]).apply(mesh["points"]) + meta["cloth_position"]
        if meta.get("physics_geometry") == "navy_towel_center_fold.usdc":
            from .towel import centered_table_pose
            expected = centered_table_pose(mesh["points"], meta["cloth_position"])
        first = cloth.data.nodal_pos_w.torch[0].cpu().numpy()
        if first.shape != expected.shape:
            raise ValueError("Unexpected simulation vertex count")
        initial_error = np.linalg.norm(first - expected, axis=1)
        status["warmup_node_displacement_m"] = float(initial_error.max())
        if np.median(initial_error) > .003 or initial_error.max() > .025:
            raise ValueError(f"Warmup moved or reordered the mesh: max {initial_error.max():.5f} m")
        # PhysX advances a warmup step in reset. Start both tests at the identical pose/velocity.
        state = torch.zeros((1, len(expected), 6), dtype=torch.float32, device=sim.device)
        if robot:
            initial_points = trajectory["initial_points" if "initial_points" in trajectory else "settled_points"]
        elif meta.get("asset_name") == "navy_towel":
            from .towel import centered_table_pose
            initial_points = centered_table_pose(mesh["points"], meta["cloth_position"])
        else:
            initial_points = expected
        if meta.get("asset_name") == "navy_towel":
            half_thickness = meta["thickness_m"] / 2
            status["initial_bottom_clearance_m"] = float(initial_points[:, 2].min()
                                                        - meta["table_bounds"][1][2] - half_thickness)
            if status["initial_bottom_clearance_m"] <= 0:
                raise ValueError("Towel intersects the tabletop before simulation")
        state[0, :, :3] = torch.as_tensor(initial_points, dtype=torch.float32, device=sim.device)
        cloth.write_nodal_state_to_sim_index(state)
    if robot:
        names = trajectory["joint_names"].tolist()
        joint_ids = [robot.joint_names.index(name) for name in names]
        targets = torch.as_tensor(trajectory["joints"], dtype=torch.float32, device=sim.device)
        finger_ids = [robot.body_names.index(name) for name in FINGERS]
        robot.write_joint_state_to_sim_index(position=targets[0:1], velocity=torch.zeros_like(targets[0:1]),
                                             joint_ids=joint_ids)
        robot.set_joint_position_target(targets[0:1], joint_ids=joint_ids)
        robot.reset()
    phases = trajectory["phase"] if robot else []
    total = SETTLE_STEPS if not robot else len(phases)
    if args.mode == "trial":
        total = int(np.flatnonzero(phases == "lift")[0])
    status.update(status="running", steps_expected=total, device=sim.device)
    write_json(path / "status.json", status)
    from .measure import Recorder, metric_sample_steps
    metrics_interval = getattr(args, "metrics_interval", 1)
    sample_steps = metric_sample_steps(total, phases, metrics_interval)
    status.update(metrics_interval=metrics_interval, sim_steps_per_control=ticks, sim_dt_s=tick_dt)
    recorder = Recorder(path, mesh, meta, trajectory if robot else None, args.video)
    recorded_points, recorded_poses, recorded_steps = [], [], []
    agipc = None
    if args.backend == "agipc" and cloth is not None:
        from isaaclab_newton.physics import NewtonManager
        solver = NewtonManager._solver
        agipc = solver.solver("cloth") if robot else solver
        status["agipc"] = dict(substeps=0, iteration_total=0, unconverged_substeps=0,
                               coarse_dof_min=3*len(mesh["points"]), coarse_dof_max=0)
    native = None
    if args.backend == "stiffgipc":
        from isaaclab_newton.physics import NewtonManager
        native = NewtonManager._solver.solver("cloth")
        status["outer_collision_pipeline"] = NewtonManager._needs_collision_pipeline
    if sim.device.startswith("cuda"):
        torch.cuda.synchronize(sim.device)
    loop_start = perf_counter()
    try:
        for i in range(total):
            sample = i in sample_steps
            capture = getattr(args, "capture", False) and i % 5 == 0
            if native is not None:
                native.measure_jaw_error = sample
            if (robot and cloth and meta.get("asset_name") == "navy_towel" and phases[i] == "shake"
                    and phases[i - 1] != "shake" and recorder.rows[-1]["whole_clearance_m"] < .01):
                if not getattr(args, "capture", False):
                    raise ValueError("The whole towel must clear the tabletop by 1 cm before shaking")
                status["pre_shake_clearance_passed"] = False
            if robot:
                robot.set_joint_position_target(targets[i:i + 1], joint_ids=joint_ids)
            for _ in range(ticks):
                if robot:
                    robot.write_data_to_sim()
                sim.step(render=False)
                if agipc is not None:
                    stats, last = status["agipc"], agipc.last_stats
                    stats["substeps"] += 1
                    stats["iteration_total"] += last["iterations"]
                    stats["unconverged_substeps"] += int(not last["converged"])
                    stats["coarse_dof_min"] = min(stats["coarse_dof_min"], last["coarse_dofs"])
                    stats["coarse_dof_max"] = max(stats["coarse_dof_max"], last["coarse_dofs"])
                if robot:
                    robot.update(tick_dt)
                if cloth:
                    cloth.update(tick_dt)
            if sample or capture:
                points = cloth.data.nodal_pos_w.torch[0].detach().cpu().numpy() if cloth else None
            if capture:
                poses = robot.data.body_link_pose_w.torch[0].detach().cpu().numpy()
                recorded_points.append(points.copy())
                recorded_poses.append(poses.copy())
                recorded_steps.append(i + 1)
            if sample:
                fingers = None
                if capture:
                    fingers = poses[finger_ids]
                elif robot:
                    fingers = robot.data.body_link_pose_w.torch[0, finger_ids].detach().cpu().numpy()
                recorder.sample(i, points, fingers)
            if args.video and i % 5 == 0:
                sim.render()
                camera.update(5 * DT, force_recompute=True)
                rgb = camera.data.output["rgb"][0].detach().cpu().numpy()
                recorder.frame(rgb)
                if robot and phases[i] == "hold" and phases[max(0, i-5)] != "hold":
                    import cv2
                    cv2.imwrite(str(path / "hold.jpg"), rgb[:, :, :3][:, :, ::-1])
            status["step"] = i + 1
            if i % 50 == 0:
                write_json(path / "status.json", status)
                print(args.backend, args.mode, i, flush=True)
        if sim.device.startswith("cuda"):
            torch.cuda.synchronize(sim.device)
        status["control_loop_wall_s"] = perf_counter() - loop_start
        status["metric_samples"] = len(recorder.rows)
        if args.backend == "vbd" and physics.use_cuda_graph:
            from isaaclab_newton.physics import NewtonManager
            status["cuda_graph_captured"] = NewtonManager._graph is not None
            vbd = NewtonManager._solver.solver("cloth")
            peak = int(vbd.peak_body_contacts.numpy()[0])
            capacity = vbd.body_particle_contact_buffer_pre_alloc
            status["vbd"] = dict(peak_contacts_per_body=peak, contact_capacity_per_body=capacity)
            if peak > capacity:
                raise ValueError(f"VBD body contact buffer overflow: {peak} > {capacity}")
        if args.mode == "settle":
            np.save(path / "settled.npy", points)
        if recorded_steps:
            np.savez(path / "motion.npz", points=np.stack(recorded_points), poses=np.stack(recorded_poses),
                     steps=recorded_steps, body_names=robot.body_names, faces=mesh["faces"],
                     trajectory_sha256=status["trajectory_sha256"], dt=DT, backend=args.backend)
        if native is not None:
            from importlib.metadata import version
            status["stiffgipc"] = dict(version=version("stiff-physics"), parameters=native.parameters,
                                       profile=native.profile, table_contact="finite_box", newton_cap_hits=native.cap_hits,
                                       newton_p99=float(np.percentile(native.iterations, 99)),
                                       newton_peak=max(native.iterations),
                                       max_jaw_com_tracking_error_m=native.max_jaw_error,
                                       min_table_edge_distance_m=native.table_margin,
                                       native_steps=native.engine.native.get_total_frames_done() - native.initial_native_frames)
        status.update(status="completed", metrics=recorder.summarize(recorder.rows))
        write_json(path / "status.json", status)
    finally:
        recorder.close()
