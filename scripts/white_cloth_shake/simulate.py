"""Isolated Isaac Lab 3 scene. No ROS nodes or hardware interfaces."""
from contextlib import chdir, nullcontext
import json

import numpy as np

from .prepare import DT, ROOT, SETTLE_STEPS, SUBSTEPS, sha, write_json

ROBOT = "/World/envs/env_0/Robot"
CLOTH = "/World/envs/env_0/Cloth"
TABLETOP = "/World/envs/env_0/Table/TabletopContact"


def physics_config(backend, mode, *, towel=False):
    if backend == "physx":
        from isaaclab_physx.physics import PhysxCfg
        return PhysxCfg()
    from isaaclab_newton.physics import (MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg,
                                         NewtonSoftContactCfg, VBDSolverCfg)
    from isaaclab_contrib.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg
    if backend == "stiffgipc":
        from .stiffgipc_cfg import StiffGIPCTowelCfg
        if not towel or mode not in ("trial", "shake"):
            raise ValueError("StiffGIPC supports the navy_towel trial and shake with the prepared VBD layer")
        dry = json.loads((ROOT / "config/assets/navy_towel.json").read_text())["deformable"]["variants"]["dry"]
        cloth_solver = StiffGIPCTowelCfg(material=dry)
    else:
        cloth_solver = VBDSolverCfg(iterations=16, particle_enable_self_contact=True,
                                    particle_self_contact_radius=.0015, particle_self_contact_margin=.003,
                                    rigid_body_particle_contact_buffer_size=65536)
    solver = cloth_solver
    if mode == "empty":
        solver = MJWarpSolverCfg(integrator="implicitfast")
    elif mode != "settle":
        robot_bodies = [ROBOT, TABLETOP] if towel else [ROBOT]
        proxy_bodies = [ROBOT + "/.*astribot_gripper_right_Link_.*", ROBOT + "/.*astribot_arm_right_link_7"]
        if backend == "stiffgipc":
            from .prepare import FINGERS
            proxy_bodies = [ROBOT + "/.*" + name for name in FINGERS]
        if towel:
            proxy_bodies.append(TABLETOP)
        solver = CouplerProxyCfg(entries=[
            CouplerEntryCfg(name="robot", solver_cfg=MJWarpSolverCfg(integrator="implicitfast"),
                            bodies=robot_bodies),
            CouplerEntryCfg(name="cloth", solver_cfg=cloth_solver, all_particles=True, include_static_shapes=not towel)],
            proxies=[CouplerProxyMappingCfg(source="robot", destination="cloth",
                        # The measured MJWarp jaw motion drives the towel contact proxy.
                        # Full-surface pinch impulses are unstable when fed back to this position servo.
                        bodies=proxy_bodies, proxy_relaxation=0. if towel else 1.,
                        mass_scale=64. if towel else 1.,
                        collide_interval=1, collision_pipeline=NewtonCollisionPipelineCfg(
                            enable_rigid_soft_full_surface_contact=towel))])
    if backend == "stiffgipc":
        solver.proxies[0].mode = "staggered"
        solver.proxies[0].collision_pipeline = None
        solver.proxies[0].collide_interval = None
    return NewtonCfg(solver_cfg=solver, num_substeps=1, use_cuda_graph=False,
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
    if args.backend == "vbd" and meta.get("asset_name") == "navy_towel" and args.mode in ("trial", "shake"):
        status["coupling"] = "MJWarp to VBD, full-surface finger contact, one-way, proxy mass scale 64"
    if args.backend == "stiffgipc":
        status["coupling"] = "MJWarp measured jaws drive StiffGIPC through one-way fixed-joint targets"
    write_json(path / "status.json", status)
    try:
        physics = physics_config(args.backend, args.mode, towel=meta.get("asset_name") == "navy_towel")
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
    from .prepare import FINGERS
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
        device=args.device, dt=DT / SUBSTEPS, physics=physics, render_interval=SUBSTEPS * 5))
    stage = sim_utils.get_current_stage()
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.assets import AssetBaseCfg
    scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=3., filter_collisions=False)
    for name, file in [("Table", out / "table.usdc"), ("Enclosure", ROOT / meta["background"])]:
        setattr(scene_cfg, name.lower(), AssetBaseCfg(prim_path="{ENV_REGEX_NS}/" + name,
                spawn=sim_utils.UsdFileCfg(usd_path=str(file))))
    scene_cfg.ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg(color=(0., 0., 0.)))
    layer_backend = "vbd" if args.backend == "stiffgipc" else args.backend
    if args.mode != "empty":
        cfg = cloth_config(layer_backend, out, meta, author=args.mode == "settle")
        cfg.prim_path = "{ENV_REGEX_NS}/Cloth"
        if args.backend == "physx":
            cfg.cloning_contexts = ("isaaclab.cloner:UsdReplicateContext",)
        scene_cfg.cloth = cfg
    if args.mode != "settle":
        from .trajectory import robot_config
        with np.load(out / "trajectory.npz", allow_pickle=False) as samples:
            trajectory = dict(samples)
        status["trajectory_sha256"] = sha(out / "trajectory.npz")
        scene_cfg.robot = robot_config(trajectory, out / "robot_newton.usda" if args.backend in ("stiffgipc", "vbd") else None)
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
            from .prepare import bind_pad_material
            fingers = [stage.GetPrimAtPath(f"{ROBOT}/astribot_whole_body/{body}/collisions") for body in FINGERS]
            bind_pad_material(stage, "/World/FingertipRubber", fingers)
    camera = scene["camera"] if args.video else None
    cloth = scene["cloth"] if args.mode != "empty" else None
    if cloth is not None:
        name = meta.get("asset_name", "white_cloth")
        status["asset"] = (export_asset(stage, args.backend, out, name, meta.get("physics_geometry", f"{name}.usdc")) if args.mode == "settle"
                           else inspect_asset(stage, CLOTH))
        status["physics_asset_sha256"] = sha(out / f"{name}_{layer_backend}.usda")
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
    from .measure import Recorder
    recorder = Recorder(path, mesh, meta, trajectory if robot else None, args.video)
    try:
        for i in range(total):
            if (robot and cloth and meta.get("asset_name") == "navy_towel" and phases[i] == "shake"
                    and phases[i - 1] != "shake" and recorder.rows[-1]["whole_clearance_m"] < .01):
                raise ValueError("The whole towel must clear the tabletop by 1 cm before shaking")
            if robot:
                robot.set_joint_position_target(targets[i:i + 1], joint_ids=joint_ids)
            for _ in range(SUBSTEPS):
                if robot:
                    robot.write_data_to_sim()
                sim.step(render=False)
                if robot:
                    robot.update(DT / SUBSTEPS)
                if cloth:
                    cloth.update(DT / SUBSTEPS)
            points = cloth.data.nodal_pos_w.torch[0].detach().cpu().numpy() if cloth else None
            fingers = robot.data.body_link_pose_w.torch[0, finger_ids].detach().cpu().numpy() if robot else None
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
        if args.mode == "settle":
            np.save(path / "settled.npy", points)
        if args.backend == "stiffgipc":
            from importlib.metadata import version
            from isaaclab_newton.physics import NewtonManager
            native = NewtonManager._solver.solver("cloth")
            status["stiffgipc"] = dict(version=version("stiff-physics"), parameters=native.parameters,
                                       max_jaw_com_tracking_error_m=native.max_jaw_error,
                                       min_table_edge_distance_m=native.table_margin,
                                       native_steps=native.engine.native.get_total_frames_done())
        status.update(status="completed", metrics=recorder.summarize(recorder.rows))
        write_json(path / "status.json", status)
    finally:
        recorder.close()
