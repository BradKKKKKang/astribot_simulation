#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------
# Copyright (c) 2024-2025, Astribot Co., Ltd.
# License: BSD 3-Clause License
# -----------------------------------------------------------------------------
# Author: Tony Wang, tonywang@astribot.com
# -----------------------------------------------------------------------------

from __future__ import annotations

import os
import sys
import time
import json
import re
import threading
from contextlib import ExitStack
import numpy as np
from typing import Optional, Dict, List, TYPE_CHECKING

os.environ["CARB_LOGGING_ENABLED"] = "0"
os.environ["OMNI_LOG_LEVEL"] = "error"
os.environ["ISAAC_VERBOSE"] = "0"

import warnings
warnings.filterwarnings("ignore")

import logging
logging.basicConfig(level=logging.CRITICAL)
for logger_name in ["omni", "isaac", "carb", "omni.kit", "omni.isaac",
                    "isaacsim", "omni.physx", "omni.replicator", "omni.ext",
                    "omni.usd", "omni.hydra", "omni.graph"]:
    logging.getLogger(logger_name).setLevel(logging.CRITICAL)
    logging.getLogger(logger_name).propagate = False

from isaaclab.app import launch_simulation

from src.simulation_config.poses import pose_from_isaac, pose_to_isaac, quat_wxyz_to_xyzw

from src.simu_utils.simu_common_tools import astribot_simu_log
from src.astribot_envs.astribot_base_env import AstribotBaseEnv
from src.simulation_config.isaac_scene_config import (
    CAMERA_BODIES, SUPPORTED_ROBOT_ROOT, camera_prim_path,
    normalize_scene_simulation, spawn_scene_environment,
)

if TYPE_CHECKING:
    from isaaclab.assets import ArticulationCfg


class IsaacLabAppManager:
    _instance = None
    _app_launcher = None
    _simulation_app = None
    _ref_count = 0
    _modules_loaded = False

    @staticmethod
    def _suppress_output():
        class SuppressOutput:
            def __enter__(self):
                sys.stdout.flush()
                sys.stderr.flush()
                self.original_stdout_fd = sys.stdout.fileno()
                self.original_stderr_fd = sys.stderr.fileno()

                self.saved_stdout_fd = os.dup(self.original_stdout_fd)
                self.saved_stderr_fd = os.dup(self.original_stderr_fd)

                self.devnull_fd = os.open(os.devnull, os.O_WRONLY)

                os.dup2(self.devnull_fd, self.original_stdout_fd)
                os.dup2(self.devnull_fd, self.original_stderr_fd)

                return self

            def __exit__(self, *args):
                # Kit retains Python stream references during startup. Redirect only
                # their file descriptors; closing replacement streams breaks later logs.
                sys.stdout.flush()
                sys.stderr.flush()

                os.dup2(self.saved_stdout_fd, self.original_stdout_fd)
                os.dup2(self.saved_stderr_fd, self.original_stderr_fd)

                os.close(self.saved_stdout_fd)
                os.close(self.saved_stderr_fd)
                os.close(self.devnull_fd)

        return SuppressOutput()

    @classmethod
    def get_or_create_app(
        cls, headless: bool = False, width: int = 1920, height: int = 1080,
        enable_cameras: bool = False, device: str | None = None, physics=None,
    ):
        if cls._instance is None:
            cls._instance = cls()

        if cls._app_launcher is None:
            if enable_cameras:
                # Load Pillow's Python and binary modules together before Kit
                # adds its bundled Pillow version to the import paths.
                from PIL import Image  # noqa: F401

            launch_args = {
                "require_kit": True,
                "visualizer": [] if headless else ["kit"],
                "enable_cameras": enable_cameras,
                "width": width,
                "height": height,
            }
            if device:
                launch_args["device"] = device
            with ExitStack() as startup:
                with cls._suppress_output():
                    cls.physics = startup.enter_context(launch_simulation(physics, launch_args))
                import omni.kit.app
                cls._load_isaaclab_modules()
                cls._simulation_app = omni.kit.app.get_app()
                cls._app_launcher = startup.pop_all()

            try:
                import carb
                settings = carb.settings.get_settings()

                settings.set("/app/log/outputStreamLevel", 40)
                settings.set("/app/extensions/verboseLogging", False)
            except Exception:
                pass

        if physics is not None and type(cls.physics) is not type(physics):
            raise ValueError('The active launcher uses a different physics backend')
        cls._ref_count += 1
        return cls._app_launcher, cls._simulation_app

    @classmethod
    def _load_isaaclab_modules(cls):
        if not cls._modules_loaded:
            global torch, sim_utils, Articulation, ArticulationCfg
            global InteractiveScene, InteractiveSceneCfg, SimulationCfg, SimulationContext

            import torch
            import isaaclab.sim as sim_utils
            from isaaclab.assets import Articulation, ArticulationCfg
            from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
            from isaaclab.sim import SimulationCfg, SimulationContext

            cls._modules_loaded = True

    @classmethod
    def release_app(cls):
        if cls._instance is not None:
            cls._ref_count -= 1
            if cls._ref_count <= 0:
                if cls._simulation_app is not None:
                    astribot_simu_log("Closing Isaac Lab simulation app...")
                    cls._app_launcher.close()
                cls._app_launcher = None
                cls._simulation_app = None
                cls._modules_loaded = False
                cls._ref_count = 0


class AstribotIsaacLabEnv(AstribotBaseEnv):

    # Legacy fallback for callers without a robot profile. Profile-backed Eval
    # uses the same calibration for commands, feedback, and reset poses.
    _GRIPPER_RAD_PER_PERCENT = 0.93 / 100.0
    _GRIPPER_JOINT_DIRECTIONS = {
        'L1': -1, 'L2': -1, 'R11': -1,
        'R1': 1, 'R2': 1, 'L11': 1,
    }
    _GRIPPER_PARALLEL_DEFAULTS = {
        'enabled': False,
        'distal_stiffness': 2500.0,
        'distal_damping': 35.0,
        'distal_effort_limit': 100.0,
        'distal_velocity_limit_sim': 20.0,
        'secondary_stiffness': 1500.0,
        'secondary_damping': 20.0,
        'secondary_effort_limit': 60.0,
        'secondary_velocity_limit_sim': 20.0,
        'min_angle_deg': -0.5,
        'max_angle_deg': 60.5,
    }
    _CONTROL_PATTERNS = {
        **{f'arm_{side}_joint_{i}_control': f'astribot_arm_{side}_joint_{i}'
           for side in ('left', 'right') for i in range(1, 8)},
        **{f'torso_joint_{i}_control': f'astribot_torso_joint_{i}' for i in (1, 2, 3, 4)},
        **{f'head_joint_{i}_control': f'astribot_head_joint_{i}' for i in (1, 2)},
        **{f'gripper_{side}_control': f'astribot_gripper_{side}_joint_(L1|L2|L11|R1|R2|R11)'
           for side in ('left', 'right')},
    }

    def __init__(self, param):
        astribot_simu_log("Initializing Isaac Lab environment...")
        self.scene_simulation = normalize_scene_simulation(param.get('scene_simulation'))
        self.scene_object_specs = param.get('scene_objects', [])
        from src.simulation_config.physics_preset import physics_config
        self.physics_preset = param.get('physics_preset', 'physx_xpbd')
        self.physics_config = physics_config(self.physics_preset, self.scene_object_specs)
        if self.physics_preset in ('newton_vbd', 'newton_agipc'):
            from src.simulation_config.asset_catalog import newton_s1_layer
            self.newton_collision_layer = newton_s1_layer(self.scene_object_specs)
        self.num_envs = param.get('num_envs', 1)
        self._render_key = None
        self._rgb_cache = {}
        self._jpeg_cache = {}
        self._refreshed_cameras = set()
        self.task_reset = param.get('task_reset')
        self.physics_substeps = int(param.get('physics_substeps',1))
        self.task_scene = param.get('task_scene')
        self.scene_object_keys = {'dynamic': {}, 'static': {}, 'resources': None}
        self.robot_placement_declaration = param.get('robot_placement')
        self.robot_profile_data = param.get('robot_profile')
        self.resolved_robot_placement = None
        self._placement_publisher = None
        self.robot_root_path = param.get('robot_root_path', SUPPORTED_ROBOT_ROOT)
        if self.robot_root_path != SUPPORTED_ROBOT_ROOT:
            raise ValueError('Isaac scene adapter requires /World/astribot_whole_body robot root')
        self.camera_bodies = {**CAMERA_BODIES, **param.get('camera_bodies', {})}
        for camera_name in param.get('camera_names', []):
            camera_prim_path(camera_name, self.camera_bodies.get(camera_name, ''), self.robot_root_path)

        super().__init__(param)

        self.dt = param.get('dt', 0.01)
        if self.managed_evaluation and self.dt != 0.01:
            raise ValueError('managed evaluation requires dt=0.01')
        self.decimation = param.get('decimation', 1)
        self.physics_device = param.get("physics_device")
        self.use_fabric = param.get("use_fabric", True)
        for name in self._CONTROL_PATTERNS:
            setattr(self, name, self._validate_joint_control(name, param.get(name, {})))
        from src.simulation_config.joint_filter import JointTargetFilter
        self.joint_target_filter = JointTargetFilter(
            param.get('joint_command_filters', {}),
            {joint for joints in self.joint_names_list for joint in joints})
        if self.num_envs > 1:
            from copy import deepcopy
            self.slot_filters = [deepcopy(self.joint_target_filter) for _ in range(self.num_envs)]
        self.camera_resolutions = {
            name: (
                param.get("camera_resolutions", {}).get(name, {}).get("width", self.width),
                param.get("camera_resolutions", {}).get(name, {}).get("height", self.height),
            )
            for name in self.camera_names
        }
        self._camera_output_logged = False
        self.third_person_camera_cfg = param.get("third_person_camera")
        self._video_lock = threading.Lock()
        self._video_start_requested = False
        self._video_stop_requested = False
        self._video_started = threading.Event()
        self._video_stopped = threading.Event()
        self._video_writer = None
        self._video_error = None
        self._video_frame_count = 0
        self._video_start_sim_time = None
        self._video_end_sim_time = None
        self._video_next_capture_time = None
        self._video_record_service = None
        if self.third_person_camera_cfg:
            from std_srvs.srv import SetBool

            self._video_record_service = self.node.create_service(
                SetBool, "/simulation/video_recording", self._handle_video_recording,
            )

        headless = (self.render_mode != "human")
        self.app_launcher, self.simulation_app = IsaacLabAppManager.get_or_create_app(
            headless=headless, physics=self.physics_config,
            device=self.physics_device,
            width=self.width,
            height=self.height,
            enable_cameras=bool(self.camera_names or self.third_person_camera_cfg),
        )

        self.setup_simulation_and_scene()
        self._setup_camera_distortion()

        if self.num_envs > 1:
            self.multi_robot_ros_interface.setup_env_camera_publishers(self.num_envs, self.camera_names)
        self.setup_joint_mapping()
        self._managed_idle_deadline = 0.0
        if self.resolved_robot_placement is not None and self.node is not None:
            from std_msgs.msg import String
            self._placement_publisher = self.node.create_publisher(String, '/simulation/robot_placement', 10)
            self._publish_robot_placement()

        self.joint_names_all, self.controller_mode, self.joint_position_command_all, \
            self.joint_velocity_command_all, self.joint_torque_command_all = self.update_joint_states()

        astribot_simu_log("Isaac Lab environment initialized successfully")

    def setup_simulation_and_scene(self):
        import torch
        self.device = self.physics_device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        if self.physics_preset == 'physx_xpbd' and any(s['asset']['kind'] != 'none' for s in self.scene_object_specs):
            if not str(self.device).startswith('cuda'):
                raise ValueError('Deformable scene objects require GPU physics (cuda device)')
        if self.robot_placement_declaration is not None:
            from src.simulation_config.robot_profile import RobotProfile
            from src.simulation_config.robot_placement import resolve_robot_placement
            if self.robot_profile_data is None:
                raise ValueError('explicit robot placement requires a shared robot profile')
            self.resolved_robot_placement = resolve_robot_placement(
                RobotProfile(self.robot_profile_data), self.robot_placement_declaration)

        sim_cfg = SimulationCfg(
            physics=self.physics_config,
            dt=self.dt / self.physics_substeps,
            render_interval=self.decimation,
            device=self.device,
            use_fabric=self.use_fabric,
            gravity=(0.0, 0.0, -9.81),
            physics_prim_path="/physicsScene",
        )

        self.sim = SimulationContext(sim_cfg)

        astribot_simu_log(f"Physics device: {self.device}, Fabric: {self.use_fabric}")

        scene_settings = dict(self.scene_simulation)
        background = scene_settings.pop('background', None) if self.num_envs > 1 else None
        spawn_scene_environment(sim_utils, scene_settings)

        scene_cfg = InteractiveSceneCfg(
            num_envs=self.num_envs,
            env_spacing=100.0 if self.num_envs > 1 else 3.0,
        )

        if background:
            from isaaclab.assets import AssetBaseCfg
            scene_cfg.background = AssetBaseCfg(
                prim_path='{ENV_REGEX_NS}/scene_background',
                spawn=sim_utils.UsdFileCfg(usd_path=background['usd_path'],
                                           scale=tuple(background.get('scale', (1, 1, 1)))),
                init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(background['position']),
                     rot=tuple(quat_wxyz_to_xyzw(background['quaternion_wxyz']))))
        robot_cfg = self._create_robot_config()
        scene_cfg.robot = robot_cfg
        from src.simulation_config.isaac_scene_objects import attach_scene_objects
        self.scene_object_keys = attach_scene_objects(scene_cfg, self.scene_object_specs)

        if self.camera_names:
            if not self.model_path.endswith(('.usd', '.usda')):
                raise ValueError("Isaac Lab cameras require the USD robot model")
            from isaaclab.sensors import CameraCfg

            for camera_name in self.camera_names:
                if camera_name not in self.camera_bodies:
                    raise ValueError(f"Unknown Isaac Lab camera: {camera_name}")
                width, height = self.camera_resolutions[camera_name]
                # Existing USD cameras already use the OpenGL convention.
                # spawn=None preserves their link-relative poses and optics.
                setattr(scene_cfg, camera_name, CameraCfg(
                    prim_path=camera_prim_path(camera_name, self.camera_bodies[camera_name],
                                               self.robot_root_path, namespace="{ENV_REGEX_NS}"),
                    spawn=None,
                    data_types=["rgb"],
                    width=width,
                    height=height,
                ))

        if self.third_person_camera_cfg:
            if not self.model_path.endswith((".usd", ".usda")):
                raise ValueError("Third-person recording requires the USD robot model")
            from isaaclab.sensors import CameraCfg

            width = int(self.third_person_camera_cfg.get("width", 1280))
            height = int(self.third_person_camera_cfg.get("height", 720))
            fps = float(self.third_person_camera_cfg.get("fps", 30.0))
            eye = tuple(float(value) for value in self.third_person_camera_cfg["eye"])
            if len(eye) != 3 or width <= 0 or height <= 0 or fps <= 0:
                raise ValueError("Invalid third_person_camera dimensions, fps, or eye")
            setattr(scene_cfg, "third_person_camera", CameraCfg(
                prim_path="{ENV_REGEX_NS}/third_person_camera",
                offset=CameraCfg.OffsetCfg(pos=eye, convention="world"),
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=float(self.third_person_camera_cfg.get("focal_length", 24.0)),
                    focus_distance=10.0,
                    clipping_range=(0.1, 30.0),
                ),
                data_types=["rgb"],
                width=width,
                height=height,
                update_period=1.0 / fps,
            ))

        self.scene = InteractiveScene(scene_cfg)

        self.robot: Articulation = self.scene["robot"]

        if self.resolved_robot_placement is not None:
            from src.simulation_config.robot_placement import transform_world_fixed_anchors
            import omni.usd
            for i in range(self.num_envs):
                transform = np.array(self.resolved_robot_placement['world_transform'], copy=True)
                transform[3, :3] += self.scene.env_origins[i].cpu().numpy()
                transform_world_fixed_anchors(omni.usd.get_context().get_stage(),
                    f'/World/envs/env_{i}/Robot/astribot_whole_body', transform.tolist())

        self.sim.reset()
        if self.physics_preset == 'newton_vbd' and any(s['asset']['kind'] == 'cable' for s in self.scene_object_specs):
            from src.simulation_config.physics_preset import cable_scene_gravity
            self._cable_scene_gravity = cable_scene_gravity(self.robot)
        if self.num_envs == 1:
            self._restore_initial_state()
        else:
            self.managed_reset_wave({})
        if self.third_person_camera_cfg:
            eye = torch.tensor(
                [self.third_person_camera_cfg["eye"]], device=self.device, dtype=torch.float32,
            )
            target = torch.tensor(
                [self.third_person_camera_cfg.get("target", (0.0, 0.0, 0.9))],
                device=self.device,
                dtype=torch.float32,
            )
            self.scene["third_person_camera"].set_world_poses_from_view(eye, target)

    def _setup_camera_distortion(self):
        from src.simu_utils.camera_distortion import CameraDistortion
        import omni.usd

        self._camera_distortions = {}
        stage = omni.usd.get_context().get_stage()
        for env_id in range(self.num_envs):
            for name in self.camera_names:
                prim = stage.GetPrimAtPath(camera_prim_path(name, self.camera_bodies[name],
                    self.robot_root_path, namespace=f'/World/envs/env_{env_id}'))
                self._camera_distortions[env_id, name] = CameraDistortion.from_prim(prim)

    def _handle_video_recording(self, request, response):
        if not self.third_person_camera_cfg:
            response.success = False
            response.message = "Third-person camera is not configured"
            return response

        timeout_s = float(self.third_person_camera_cfg.get("control_timeout_s", 10.0))
        if request.data:
            with self._video_lock:
                if self._video_writer is not None or self._video_start_requested:
                    response.success = False
                    response.message = "Video recording is already active"
                    return response
                self._video_error = None
                self._video_started.clear()
                self._video_stopped.clear()
                self._video_start_requested = True
            if not self._video_started.wait(timeout_s):
                response.success = False
                response.message = "Timed out waiting for the first recorded frame"
                return response
            if self._video_error:
                response.success = False
                response.message = self._video_error
                return response
            response.success = True
            response.message = json.dumps(self._video_metadata(), allow_nan=False)
            return response

        with self._video_lock:
            if self._video_writer is None and not self._video_start_requested:
                response.success = False
                response.message = "Video recording is not active"
                return response
            self._video_stop_requested = True
        if not self._video_stopped.wait(timeout_s):
            response.success = False
            response.message = "Timed out waiting for video encoder shutdown"
            return response
        if self._video_error:
            response.success = False
            response.message = self._video_error
            return response
        response.success = True
        response.message = json.dumps(self._video_metadata(), allow_nan=False)
        return response

    def _video_metadata(self):
        fps = float(self.third_person_camera_cfg["fps"])
        return {
            "path": str(self.third_person_camera_cfg["output_path"]),
            "fps": fps,
            "width": int(self.third_person_camera_cfg["width"]),
            "height": int(self.third_person_camera_cfg["height"]),
            "frame_count": self._video_frame_count,
            "sim_time_start_s": self._video_start_sim_time,
            "sim_time_end_s": self._video_end_sim_time,
            "sim_duration_s": (
                self._video_end_sim_time - self._video_start_sim_time
                if self._video_start_sim_time is not None and self._video_end_sim_time is not None
                else 0.0
            ),
        }

    def _capture_video_frame(self):
        if not self.third_person_camera_cfg:
            return

        import cv2

        current_sim_time = self.sim.get_physics_step_count() * self.sim.get_physics_dt()
        with self._video_lock:
            if self._video_start_requested and self._video_writer is None:
                output_path = os.path.abspath(self.third_person_camera_cfg["output_path"])
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                fps = float(self.third_person_camera_cfg["fps"])
                size = (
                    int(self.third_person_camera_cfg["width"]),
                    int(self.third_person_camera_cfg["height"]),
                )
                writer = cv2.VideoWriter(
                    output_path,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    size,
                )
                if not writer.isOpened():
                    self._video_error = f"Could not open MP4 writer: {output_path}"
                    self._video_start_requested = False
                    self._video_started.set()
                    self._video_stopped.set()
                    return
                self._video_writer = writer
                self._video_frame_count = 0
                self._video_start_sim_time = current_sim_time
                self._video_end_sim_time = current_sim_time
                self._video_next_capture_time = current_sim_time
                self._video_start_requested = False

            if self._video_stop_requested and self._video_writer is not None:
                self._video_writer.release()
                self._video_writer = None
                self._video_stop_requested = False
                self._video_stopped.set()
                return

            writer = self._video_writer
            next_capture = self._video_next_capture_time
            if writer is None or next_capture is None or current_sim_time + 1e-8 < next_capture:
                return

            rgb = self.scene["third_person_camera"].data.output["rgb"][0]
            frame = np.ascontiguousarray(rgb.detach().cpu().numpy())
            if frame.shape != (int(self.third_person_camera_cfg["height"]),
                               int(self.third_person_camera_cfg["width"]), 3):
                self._video_error = f"Unexpected third-person frame shape: {frame.shape}"
                writer.release()
                self._video_writer = None
                self._video_stopped.set()
                self._video_started.set()
                return
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            self._video_frame_count += 1
            self._video_end_sim_time = current_sim_time
            period = 1.0 / float(self.third_person_camera_cfg["fps"])
            while self._video_next_capture_time <= current_sim_time + 1e-8:
                self._video_next_capture_time += period
            if self._video_frame_count == 1:
                self._video_started.set()

    def _create_robot_config(self) -> ArticulationCfg:
        is_usd = self.model_path.endswith(('.usd', '.usda'))

        if is_usd:
            spawn_cfg = sim_utils.UsdFileCfg(
                usd_path=self.model_path,
                activate_contact_sensors=True,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=False,
                    max_depenetration_velocity=1.0,
                ),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=True,
                    solver_position_iteration_count=8,
                    solver_velocity_iteration_count=4,
                ),
            )
        else:
            spawn_cfg = sim_utils.UrdfFileCfg(
                asset_path=self.model_path,
                activate_contact_sensors=True,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=False,
                    max_depenetration_velocity=1.0,
                ),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=True,
                    solver_position_iteration_count=8,
                    solver_velocity_iteration_count=4,
                ),
            )

        if getattr(self, 'physics_preset', None) in ('newton_vbd', 'newton_agipc') and is_usd:
            from src.simulation_config.physics_preset import spawn_newton_s1
            spawn_cfg = sim_utils.UsdFileCfg(usd_path=self.model_path, func=spawn_newton_s1)
            spawn_cfg.newton_collision_layer = self.newton_collision_layer
        from isaaclab.actuators import ImplicitActuatorCfg

        # All model joints now have disjoint groups, including head and torso 4.
        # Isaac Lab rejects regex actuator groups that match no joints.
        actuators_cfg = {}
        for name, pattern in self._CONTROL_PATTERNS.items():
            settings = getattr(self, name)
            parallel = settings.get('parallel_linkage') if name.startswith('gripper') else None
            if parallel and parallel.get('enabled'):
                side = 'left' if 'left' in name else 'right'
                actuators_cfg[f'gripper_{side}_proximal_override'] = ImplicitActuatorCfg(
                    joint_names_expr=[f'^astribot_gripper_{side}_joint_(L1|R1)$'],
                    stiffness=settings['stiffness'], damping=settings['damping'],
                    joint_effort_limit=settings['effort_limit'],
                    joint_velocity_limit=settings.get('velocity_limit_sim'),
                )
                actuators_cfg[f'gripper_{side}_distal_override'] = ImplicitActuatorCfg(
                    joint_names_expr=[f'^astribot_gripper_{side}_joint_(L11|R11)$'],
                    stiffness=parallel['distal_stiffness'], damping=parallel['distal_damping'],
                    joint_effort_limit=parallel['distal_effort_limit'],
                    joint_velocity_limit=parallel['distal_velocity_limit_sim'],
                )
                actuators_cfg[f'gripper_{side}_secondary_override'] = ImplicitActuatorCfg(
                    joint_names_expr=[f'^astribot_gripper_{side}_joint_(L2|R2)$'],
                    stiffness=parallel['secondary_stiffness'], damping=parallel['secondary_damping'],
                    joint_effort_limit=parallel['secondary_effort_limit'],
                    joint_velocity_limit=parallel['secondary_velocity_limit_sim'],
                )
            else:
                actuators_cfg[name.replace('_control', '_override')] = ImplicitActuatorCfg(
                    joint_names_expr=[f'^{pattern}$'],
                    stiffness=settings['stiffness'], damping=settings['damping'],
                    joint_effort_limit=settings['effort_limit'],
                    # None preserves authored USD limits for angular joints.
                    joint_velocity_limit=settings.get('velocity_limit_sim'),
                )

        placement = self.resolved_robot_placement
        spawn_pose = placement['spawn_pose_world'] if placement else [0., 0., 0., 1., 0., 0., 0.]
        initial_joints = placement['initial_joint_positions'] if placement else {'.*': 0.0}
        robot_cfg = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=spawn_cfg,
            init_state=ArticulationCfg.InitialStateCfg(
                pos=tuple(spawn_pose[:3]),
                rot=tuple(quat_wxyz_to_xyzw(spawn_pose[3:])),
                joint_pos=initial_joints,
                joint_vel={".*": 0.0},
            ),
            actuators=actuators_cfg,
        )

        return robot_cfg

    @classmethod
    def _validate_gripper_parallel_linkage(cls, name, settings):
        defaults = cls._GRIPPER_PARALLEL_DEFAULTS
        if not isinstance(settings, dict) or set(settings) - set(defaults):
            raise ValueError(f"Unknown {name}.parallel_linkage settings")
        enabled = settings.get('enabled', defaults['enabled'])
        if type(enabled) is not bool:
            raise ValueError(f"{name}.parallel_linkage.enabled must be a boolean")
        values = {'enabled': enabled}
        for key, default in defaults.items():
            if key == 'enabled':
                continue
            raw = settings.get(key, default)
            if type(raw) is bool:
                raise ValueError(f"{name}.parallel_linkage.{key} must be numeric")
            val = float(raw)
            if not np.isfinite(val):
                raise ValueError(f"{name}.parallel_linkage.{key} must be finite")
            values[key] = val
        for key in ('distal_stiffness', 'distal_damping', 'secondary_stiffness', 'secondary_damping'):
            if values[key] < 0:
                raise ValueError(f"{name}.parallel_linkage.{key} must be non-negative")
        for key in ('distal_effort_limit', 'distal_velocity_limit_sim',
                    'secondary_effort_limit', 'secondary_velocity_limit_sim'):
            if values[key] <= 0:
                raise ValueError(f"{name}.parallel_linkage.{key} must be positive")
        if values['min_angle_deg'] >= values['max_angle_deg'] or values['min_angle_deg'] < -90.0 or values['max_angle_deg'] > 90.0:
            raise ValueError(f"{name}.parallel_linkage angle limits must satisfy -90 <= min_angle_deg < max_angle_deg <= 90")
        return values

    @classmethod
    def _validate_joint_control(cls, name, settings):
        if name not in cls._CONTROL_PATTERNS:
            raise ValueError(f'Unknown joint control group: {name}')
        defaults = dict(stiffness=800.0, damping=40.0, effort_limit=400.0)
        optional = set()
        if name.startswith('torso'):
            defaults['gravity_compensation_scale'] = 0.0
        elif name.startswith(('head', 'arm')):
            optional.add('gravity_compensation_scale')
        elif name.startswith('gripper'):
            defaults['velocity_limit_sim'] = 1.0  # Historical USD gripper limit, rad/s.
            optional.add('parallel_linkage')
        if not isinstance(settings, dict) or set(settings) - (defaults.keys() | optional):
            raise ValueError(f"Unknown {name} settings")
        values = {key: float(settings.get(key, value)) for key, value in defaults.items()}
        for key in optional:
            if key in settings:
                if key == 'parallel_linkage':
                    values[key] = cls._validate_gripper_parallel_linkage(name, settings[key])
                else:
                    values[key] = float(settings[key])
        scalar_values = {k: v for k, v in values.items() if k != 'parallel_linkage'}
        if any(not np.isfinite(value) or value < 0 for value in scalar_values.values()):
            raise ValueError(f"{name} values must be finite and non-negative")
        if any(scalar_values.get(key) == 0 for key in ('effort_limit', 'velocity_limit_sim')):
            raise ValueError(f"{name} effort and velocity limits must be positive")
        return values

    @classmethod
    def _validate_torso_joint_1_control(cls, settings):
        return cls._validate_joint_control('torso_joint_1_control', settings)

    def configure_torso_joint_1(self, settings):
        self.configure_joint_control('torso_joint_1_control', settings)

    def _apply_gripper_position_limits(self, sides=('left', 'right')):
        """Enforce signed physical stroke limits when parallel_linkage is enabled."""
        import math
        import torch

        robot = getattr(self, 'robot', None)
        if robot is None or not hasattr(robot, 'write_joint_position_limit_to_sim'):
            return
        jmap = getattr(self, 'joint_name_to_index', None)
        if not jmap and hasattr(robot, 'joint_names'):
            jmap = {n: i for i, n in enumerate(robot.joint_names)}
        if not jmap:
            return
        num_envs = getattr(self, 'num_envs', 1)
        for side in sides:
            cfg = getattr(self, f'gripper_{side}_control', None)
            parallel = cfg.get('parallel_linkage') if isinstance(cfg, dict) else None
            if not (parallel and parallel.get('enabled')):
                continue
            lo_rad = math.radians(parallel['min_angle_deg'])
            hi_rad = math.radians(parallel['max_angle_deg'])
            calibration = self._gripper_calibration(side)
            ids, bounds = [], []
            for jname, direction in calibration['model_joints'].items():
                idx = jmap.get(jname)
                if idx is None:
                    continue
                ids.append(idx)
                bounds.append((-hi_rad, -lo_rad) if direction < 0 else (lo_rad, hi_rad))
            if ids:
                limits = torch.tensor(bounds, dtype=torch.float32, device=self.device).unsqueeze(0).expand(num_envs, -1, -1).contiguous()
                robot.write_joint_position_limit_to_sim(limits, joint_ids=ids)

    def configure_joint_control(self, name, settings):
        """Update one actuator group between replay trials on the sim thread."""
        import torch

        values = self._validate_joint_control(name, settings)
        num_envs = getattr(self, 'num_envs', 1)
        parallel = values.get('parallel_linkage') if name.startswith('gripper') else None
        if parallel and parallel.get('enabled'):
            side = 'left' if 'left' in name else 'right'
            subgroups = (
                (('L1', 'R1'), values['stiffness'], values['damping'], values['effort_limit'], values['velocity_limit_sim']),
                (('L11', 'R11'), parallel['distal_stiffness'], parallel['distal_damping'],
                 parallel['distal_effort_limit'], parallel['distal_velocity_limit_sim']),
                (('L2', 'R2'), parallel['secondary_stiffness'], parallel['secondary_damping'],
                 parallel['secondary_effort_limit'], parallel['secondary_velocity_limit_sim']),
            )
            all_ids = []
            for suffixes, kp, kd, eff, vel in subgroups:
                sub_ids = [self.joint_name_to_index[f'astribot_gripper_{side}_joint_{s}']
                           for s in suffixes if f'astribot_gripper_{side}_joint_{s}' in self.joint_name_to_index]
                if not sub_ids:
                    continue
                all_ids.extend(sub_ids)
                for val, writer in ((kp, self.robot.write_joint_stiffness_to_sim),
                                    (kd, self.robot.write_joint_damping_to_sim),
                                    (eff, self.robot.write_joint_effort_limit_to_sim),
                                    (vel, self.robot.write_joint_velocity_limit_to_sim)):
                    writer(torch.full((num_envs, len(sub_ids)), val, device=self.device), joint_ids=sub_ids)
            setattr(self, name, values)
            if all_ids:
                self.robot.set_joint_effort_target(torch.zeros((num_envs, len(all_ids)), device=self.device), joint_ids=all_ids)
            self._apply_gripper_position_limits(sides=(side,))
            return

        ids = [idx for joint, idx in self.joint_name_to_index.items()
               if re.fullmatch(self._CONTROL_PATTERNS[name], joint)]
        for key, writer in (("stiffness", self.robot.write_joint_stiffness_to_sim),
                            ("damping", self.robot.write_joint_damping_to_sim),
                            ("effort_limit", self.robot.write_joint_effort_limit_to_sim)):
            writer(torch.full((num_envs, len(ids)), values[key], device=self.device), joint_ids=ids)
        if 'velocity_limit_sim' in values:
            limit = values['velocity_limit_sim']
            self.robot.write_joint_velocity_limit_to_sim(
                torch.full((num_envs, len(ids)), limit, device=self.device), joint_ids=ids)
        setattr(self, name, values)
        self.robot.set_joint_effort_target(torch.zeros((num_envs, len(ids)), device=self.device), joint_ids=ids)

    def setup_joint_mapping(self):
        astribot_simu_log("Setting up joint mapping...")

        self.joint_name_to_index = {}
        self.joint_index_to_name = {}

        all_joint_names = self.robot.data.joint_names

        for idx, joint_name in enumerate(all_joint_names):
            self.joint_name_to_index[joint_name] = idx
            self.joint_index_to_name[idx] = joint_name

    def step(self, action: np.ndarray) -> tuple:
        # Replay keeps its existing live camera/video path.
        self.update_reset_flag()

        if not self.reset_flag:
            step_begin_time = time.time()

            self.joint_names_all, self.controller_mode, self.joint_position_command_all, \
                self.joint_velocity_command_all, self.joint_torque_command_all = self.update_joint_states()

            self.update_object_states()
            self.update_trajectory_pose()
            self.update_com_pose()
            self.update_sensor_states()

            self._apply_control()

            for _ in range(self.frame_skip):
                for substep in range(self.physics_substeps):
                    self.scene.write_data_to_sim()
                    self.sim.step(render=False)
                    self.scene.update(dt=self.dt/self.physics_substeps)
                if self.render_mode == 'human' or self.camera_names or self.third_person_camera_cfg:
                    self.sim.render()

            self._capture_video_frame()
            self.render()
            self._publish_robot_placement()

            step_end_time = time.time()
            self.real_time_fps = 1 / (step_end_time - step_begin_time) if (step_end_time - step_begin_time) > 0 else 50
        else:
            self.reset()

        observation = self._get_obs()
        reward = 0
        terminated = False
        info = self._get_info()

        return observation, reward, terminated, False, info

    def set_managed_lease(self, enabled):
        # Fence legacy callbacks while transitioning ownership. Replay starts
        # before its SDK is constructed, so its first free step must hold the
        # measured boundary rather than an old Eval/reset command buffer.
        enabled = enabled or getattr(self, "num_envs", 1) > 1
        self.multi_robot_ros_interface.managed_evaluation = True
        for interface in self.robot_dict.values():
            interface.managed_evaluation = True
        self.multi_robot_ros_interface.reset_flag = False
        self.multi_robot_ros_interface.pose_tuple_list.clear()
        if not enabled:
            for part, interface in self.robot_dict.items():
                values = list(self.get_joint_positions(self.robot_joint_map[part]))
                interface.controller_mode = 1
                interface.joint_position_command = values
                interface.joint_velocity_command = [0.] * len(values)
                interface.joint_torque_command = [0.] * len(values)
        self.managed_evaluation = bool(enabled)
        self.multi_robot_ros_interface.managed_evaluation = bool(enabled)
        for interface in self.robot_dict.values():
            interface.managed_evaluation = bool(enabled)

    def managed_step(self, commands):
        """Execute one validated whole-body batch on the Isaac main thread."""
        if not self.managed_evaluation:
            raise RuntimeError('managed stepping is disabled')
        if not self.sim.is_playing():
            raise RuntimeError('Isaac timeline is paused or stopped; managed step cannot execute')
        names, positions, velocities = [], [], []
        for part, command in commands.items():
            names.extend(self.robot_joint_map[part])
            positions.extend(command['position'])
            velocities.extend(command['velocity'])
        self.joint_names_all = names
        self.controller_mode = [1] * len(names)
        self.joint_position_command_all = positions
        self.joint_velocity_command_all = velocities
        self.joint_torque_command_all = [0.] * len(names)
        self._apply_control()
        substeps=getattr(self,'physics_substeps',1)
        for _ in range(substeps):
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(dt=self.dt/substeps)
        self.managed_publish_feedback()
        self._managed_video_tick()

    def managed_reset_wave(self, assignments):
        from src.simulation_config.isaac_scene_objects import reset_rigid_wave
        from src.simulation_config.task_reset import sample_task_objects
        self.reset_generation = getattr(self, 'reset_generation', 0) + 1
        self.scene.reset()
        self._apply_gripper_position_limits()
        root = self.robot.data.default_root_pose.torch.clone()
        root[:] = root.new_tensor(pose_to_isaac(self.resolved_robot_placement['articulation_root_pose_world']))
        root[:, :3] += self.scene.env_origins
        self.robot.write_root_pose_to_sim(root)
        self.robot.write_root_velocity_to_sim(self.robot.data.default_root_vel.torch * 0)
        joints = self.robot.data.default_joint_pos.torch.clone()
        samples = {}
        for i, (seed, layout) in assignments.items():
            if layout is not None:
                joints[i] = joints.new_tensor([layout['joints'].get(name, 0.) for name in self.robot.joint_names])
                samples[i] = layout['objects']
            elif self.task_reset:
                samples[i] = sample_task_objects(self.task_scene, self.task_reset, np.random.default_rng(seed))
        for target_filter in self.slot_filters:
            target_filter.reset()
        self._wave_targets = joints.clone()
        velocity = joints * 0
        def restore():
            self.robot.write_joint_state_to_sim(joints, velocity)
            self.robot.set_joint_position_target(joints)
            self.robot.set_joint_velocity_target(velocity)
            self.robot.set_joint_effort_target(velocity)
            reset_rigid_wave(self.scene, self.scene_object_keys, samples)
            self.scene.write_data_to_sim()
        restore()
        if any(layout is not None for _, layout in assignments.values()):
            self.sim.step(render=False)
            self.scene.update(dt=self.dt / self.physics_substeps)
            restore()
        for _ in range((self.task_reset or {}).get('settle_steps', 0)):
            self.robot.write_joint_state_to_sim(joints, velocity)
            for _ in range(self.physics_substeps):
                self.scene.write_data_to_sim()
                self.sim.step(render=False)
                self.scene.update(dt=self.dt / self.physics_substeps)
        self.robot.write_joint_state_to_sim(joints, velocity)
        if self.physics_preset == 'physx_xpbd':
            self.sim.physics_sim_view.update_articulations_kinematic()
        self.sim.forward()
        self.scene.update(dt=self.dt)

    def managed_step_wave(self, commands):
        if not self.managed_evaluation or not self.sim.is_playing():
            raise RuntimeError('managed wave requires a playing timeline and an evaluation lease')
        for i, parts in commands.items():
            row = self._wave_targets[i]
            for part, command in parts.items():
                for name, position, velocity in zip(self.robot_joint_map[part], command['position'],
                                                    command['velocity']):
                    row[self.joint_name_to_index[name]] = self.slot_filters[i].apply(
                        name, position, velocity, position, self.dt)
            self._sync_gripper_joints(row, env_idx=i, step_dt=self.dt)
        self.robot.set_joint_position_target(self._wave_targets)
        self._apply_gravity_targets()
        for _ in range(self.physics_substeps):
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(dt=self.dt / self.physics_substeps)
        self.managed_publish_feedback()

    def managed_diagnostics_start(self, directory):
        from src.evaluation.grasp_diagnostics import GraspDiagnostics
        self._grasp_diagnostics = None
        try:
            self._grasp_diagnostics = GraspDiagnostics(self, directory)
            metadata = self._grasp_diagnostics.metadata
            if metadata['status'] != 'ok' or metadata['geometry_status'] != 'ok':
                astribot_simu_log(f'Grasp diagnostics incomplete: {metadata}')
            return self._grasp_diagnostics.metadata
        except Exception as error:
            self._grasp_diagnostics_error = str(error)
            astribot_simu_log(f'Grasp diagnostics unavailable: {error}')
            return {'status': 'unavailable', 'error': str(error)}

    def managed_diagnostics_sample(self, reset=False):
        diagnostics = getattr(self, '_grasp_diagnostics', None)
        if diagnostics is None:
            return {'status': 'unavailable', 'error': getattr(self, '_grasp_diagnostics_error', 'not initialized')}
        try:
            return diagnostics.sample(reset=reset)
        except Exception as error:
            return {'status': 'unavailable', 'error': str(error)}

    def managed_video_start(self):
        if self.third_person_camera_cfg:
            if self._video_writer is not None:
                raise RuntimeError('prior video writer is still active')
            if os.path.exists(self.third_person_camera_cfg['output_path']):
                raise FileExistsError(self.third_person_camera_cfg['output_path'])
            self._video_start_requested = True
            self._managed_video_tick()

    def managed_video_stop(self):
        if self._video_writer is not None:
            self._video_stop_requested = True
            self._capture_video_frame()
            import json
            from pathlib import Path
            path = Path(self.third_person_camera_cfg['output_path'])
            path.with_suffix('.json').write_text(json.dumps(self._video_metadata(), indent=2))

    def _managed_video_tick(self):
        if not self.third_person_camera_cfg:
            return
        # Service start/stop is also pumped while physics is paused.
        if self._video_stop_requested:
            self._capture_video_frame()
            return
        now = self.sim.get_physics_step_count() * self.sim.get_physics_dt()
        due = self._video_writer is not None and now + 1e-8 >= self._video_next_capture_time
        if not self._video_start_requested and not due:
            return
        self._render_managed_boundary()
        self.scene['third_person_camera'].update(0.0, force_recompute=True)
        self._capture_video_frame()
        if self._video_error:
            raise RuntimeError(self._video_error)
        import json
        from pathlib import Path
        path = Path(self.third_person_camera_cfg['output_path']).with_suffix('.frames.jsonl')
        with path.open('a') as stream:
            stream.write(json.dumps({'frame': self._video_frame_count - 1,
                                     'physics_time_s': now,
                                     'relative_time_s': now - self._video_start_sim_time}) + '\n')

    def managed_publish_feedback(self):
        """Publish measured joints only after a completed reset or physics step."""
        for part, names in self.robot_joint_map.items():
            self.robot_dict[part].publish_joint_states(
                self.get_joint_positions(names), self.get_joint_velocities(names),
                self.get_joint_accelerations(names), self.get_joint_torques(names))
        self._publish_robot_placement()

    def _render_managed_boundary(self):
        key = (getattr(self, 'reset_generation', 0), self.sim.get_physics_step_count())
        if key != self._render_key:
            self.sim.render()
            self._refreshed_cameras.clear()
            self._jpeg_cache.clear()
            self._rgb_cache.clear()
            self._render_key = key

    def managed_rgb(self, camera, env_id=0):
        self._render_managed_boundary()
        key = (env_id, camera)
        if key not in self._rgb_cache:
            if camera not in self._refreshed_cameras:
                self.scene[camera].update(0.0, force_recompute=True)
                self._refreshed_cameras.add(camera)
            rgb = self.render_single_camera(camera, env_id)['rgb_img']
            if rgb.ndim != 3 or min(rgb.shape[:2]) <= 0 or rgb.shape[2] not in (3, 4):
                raise RuntimeError(f'snapshot RGB unavailable: {camera}, shape={rgb.shape}')
            self._rgb_cache[key] = rgb[:, :, :3]
        return self._rgb_cache[key]

    def _managed_jpeg(self, camera, env_id):
        import cv2
        rgb = self.managed_rgb(camera, env_id)
        key = (env_id, camera)
        if key not in self._jpeg_cache:
            ok, encoded = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if not ok:
                raise RuntimeError('snapshot JPEG encoding failed: ' + camera)
            self._jpeg_cache[key] = encoded.tobytes()
        return self._jpeg_cache[key], rgb.shape[1], rgb.shape[0]

    def managed_preview(self, env_id, identity):
        from std_msgs.msg import Header
        interface = self.multi_robot_ros_interface
        header = Header(stamp=interface.get_timestamp(), frame_id=json.dumps(identity))
        for camera in self.camera_names:
            if interface.env_camera_subscribed(env_id, camera):
                payload, _, _ = self._managed_jpeg(camera, env_id)
                interface.publish_env_camera_jpeg(env_id, camera, payload, header)

    def managed_snapshot(self, *, capture_images, env_id=0, identity=None):
        """Capture cameras and joints at the same paused physics boundary."""
        import base64
        joints = {}
        for part in self.robot_profile_data['parts']:
            name = part['name']
            if name not in self.robot_joint_map:
                continue
            model = self.robot_joint_map[name]
            joints[name] = {'joint_names': part['feedback_joints'],
                            'position': list(self.get_joint_positions(model, env_id)),
                            'velocity': list(self.get_joint_velocities(model, env_id))}
        joints['astribot_chassis'] = {
            'joint_names': ['astribot_chassis_x', 'astribot_chassis_y', 'astribot_chassis_z_rot'],
            'position': [0., 0., 0.], 'velocity': [0., 0., 0.]}
        images = {}
        jpeg_payloads = {}
        if capture_images:
            # Rendering is allowed while physics is paused. Force sensor refresh,
            # including reset at the same simulation timestamp as the prior frame.
            for camera in self.camera_names:
                payload, width, height = self._managed_jpeg(camera, env_id)
                jpeg_payloads[camera] = payload
                images[camera] = {'encoding': 'jpeg', 'data_base64': base64.b64encode(payload).decode('ascii'),
                                  'width': int(width), 'height': int(height)}
            # Console receives the same JPEG bytes as the model snapshot.
            # Publishing is display-only and cannot trigger another render.
            from std_msgs.msg import Header
            header = Header(stamp=self.multi_robot_ros_interface.get_timestamp(), frame_id=json.dumps(identity) if identity else 'simulation')
            for camera, payload in jpeg_payloads.items():
                if env_id == 0:
                    self.multi_robot_ros_interface.publish_sdk_camera_jpeg(camera, payload, header)
                if identity is not None:
                    self.multi_robot_ros_interface.publish_env_camera_jpeg(env_id, camera, payload, header)
        return {'joints': joints, 'images': images}

    def managed_idle(self):
        """Pump the Kit viewport between managed steps without advancing physics."""
        self._managed_video_tick()
        if self.render_mode != 'human':
            return
        now = time.monotonic()
        if now >= self._managed_idle_deadline:
            self._managed_idle_deadline = now + 0.05
            self.sim.update_visualizers(0.0)

    def _apply_control(self):
        import torch

        joint_position_targets = torch.zeros(self.robot.num_joints, device=self.device)
        joint_effort_targets = torch.zeros(self.robot.num_joints, device=self.device)

        for joint_id, mode in enumerate(self.controller_mode):
            if joint_id >= len(self.joint_names_all):
                continue

            joint_name = self.joint_names_all[joint_id]
            if joint_name not in self.joint_name_to_index:
                continue

            robot_joint_idx = self.joint_name_to_index[joint_name]

            if mode == 1:
                pos_cmd = self.vel_compensation_ctrl(
                    self.joint_position_command_all,
                    self.joint_velocity_command_all,
                    idx=joint_id
                )[0]
                target_filter = getattr(self, 'joint_target_filter', None)
                if target_filter is not None:
                    pos_cmd = target_filter.apply(
                        joint_name, self.joint_position_command_all[joint_id],
                        self.joint_velocity_command_all[joint_id], pos_cmd,
                        self.dt * self.frame_skip)
                joint_position_targets[robot_joint_idx] = pos_cmd

            elif mode == 2:
                current_pos = self.get_joint_positions([joint_name])[0]
                vel_cmd = self.vel_compensation_ctrl(
                    [current_pos],
                    [self.joint_velocity_command_all[joint_id]],
                    idx=0
                )[0]
                joint_position_targets[robot_joint_idx] = vel_cmd

            elif mode == 3:
                joint_effort_targets[robot_joint_idx] = self.joint_torque_command_all[joint_id]

        self._sync_gripper_joints(joint_position_targets)

        # Each torso DOF has independent gravity feedforward. Fetch the current
        # generalized forces once, and never compensate unselected joints.
        self.robot.set_joint_position_target(joint_position_targets.unsqueeze(0))
        self._apply_gravity_targets()

    def _apply_gravity_targets(self):
        import torch
        forces = None
        targets = [f'torso_joint_{i}' for i in (1, 2, 3)]
        extra_groups = (
            ['torso_joint_4', 'head_joint_1', 'head_joint_2']
            + [f'arm_{side}_joint_{i}' for side in ('left', 'right') for i in range(1, 8)]
        )
        for base in extra_groups:
            cfg = getattr(self, f'{base}_control', None)
            if isinstance(cfg, dict) and 'gravity_compensation_scale' in cfg:
                targets.append(base)
        for base in targets:
            joint_idx = self.joint_name_to_index.get(f'astribot_{base}')
            if joint_idx is None:
                continue
            scale = getattr(self, f'{base}_control', {}).get('gravity_compensation_scale', 0.0)
            effort = torch.zeros((getattr(self, 'num_envs', 1), 1), device=self.device)
            if self.gravity_compensation and scale:
                local_gravity = getattr(self, '_cable_scene_gravity', None)
                if forces is None:
                    forces = local_gravity() if local_gravity else self.robot.data.gravity_compensation_forces.torch
                force_idx = joint_idx + (0 if local_gravity or self.robot.is_fixed_base else 6)
                effort[:, 0] = scale * forces[:, force_idx]
            self.robot.set_joint_effort_target(effort, joint_ids=[joint_idx])

    def _torso_joint_1_gravity_effort(self):
        """PhysX generalized effort opposing gravity; only the chosen DOF is applied."""
        idx = self.joint_name_to_index["astribot_torso_joint_1"]
        forces = self.robot.data.gravity_compensation_forces.torch
        if not self.robot.is_fixed_base:
            idx += 6
        return forces[0, idx]

    def _gripper_calibration(self, side):
        profile = getattr(self, 'robot_profile_data', None)
        if profile is not None:
            return profile['grippers'][side]
        prefix = f'astribot_gripper_{side}_joint_'
        return {'radians_per_percent': self._GRIPPER_RAD_PER_PERCENT,
                'measured_joint': prefix + 'L1',
                'model_joints': {prefix + suffix: direction
                                 for suffix, direction in self._GRIPPER_JOINT_DIRECTIONS.items()}}

    def _sync_gripper_joints(self, joint_position_targets, env_idx=0, step_dt=None):
        """Convert compensated 0..100 commands to the six signed joint angles.

        When parallel_linkage is enabled for a gripper side, proximal jaws (L1/R1)
        track ±cmd_rad while distal fingertips (L11/R11) and visual secondary bars
        (L2/R2) track a bounded 1-step velocity-predicted proximal angle so the
        fingertip pads stay parallel to each other and perpendicular to the wrist.
        """
        import torch

        robot = getattr(self, 'robot', None)
        data = getattr(robot, 'data', None)
        q_all = getattr(data, 'joint_pos', None)
        qd_all = getattr(data, 'joint_vel', None)
        dt = float(step_dt if step_dt is not None else getattr(self, 'dt', 0.01) * getattr(self, 'frame_skip', 1))

        for side in ('left', 'right'):
            calibration = self._gripper_calibration(side)
            mapping = calibration['model_joints']
            measured = calibration.get('measured_joint', next(iter(mapping)))
            command_idx = self.joint_name_to_index.get(measured)
            if command_idx is None:
                continue

            command = joint_position_targets[command_idx].clamp(0.0, 100.0)
            gripper_qpos = command * calibration['radians_per_percent']
            for name, direction in mapping.items():
                idx = self.joint_name_to_index.get(name)
                if idx is not None:
                    joint_position_targets[idx] = direction * gripper_qpos

            cfg = getattr(self, f'gripper_{side}_control', None)
            parallel = cfg.get('parallel_linkage') if isinstance(cfg, dict) else None
            if not (parallel and parallel.get('enabled')) or q_all is None:
                continue
            jp = f'astribot_gripper_{side}_joint_'
            req = ('L1', 'R1', 'L11', 'R11', 'L2', 'R2')
            if any(jp + suf not in self.joint_name_to_index for suf in req):
                continue
            q_cur = q_all[env_idx]
            qd_cur = qd_all[env_idx] if qd_all is not None else None
            for prox, dist, sec in (('L1', 'L11', 'L2'), ('R1', 'R11', 'R2')):
                i_p = self.joint_name_to_index[jp + prox]
                q_p = q_cur[i_p]
                t_p = joint_position_targets[i_p]
                if qd_cur is not None:
                    q_pred = (q_p + qd_cur[i_p] * dt).clamp(torch.minimum(q_p, t_p), torch.maximum(q_p, t_p))
                else:
                    q_pred = q_p
                joint_position_targets[self.joint_name_to_index[jp + dist]] = -q_pred
                joint_position_targets[self.joint_name_to_index[jp + sec]] = q_pred

    def _gripper_joint_to_percent(self, joint_name, value):
        for side in ('left', 'right'):
            calibration = self._gripper_calibration(side)
            if joint_name in calibration['model_joints']:
                direction = calibration['model_joints'][joint_name]
                return value / (direction * calibration['radians_per_percent'])
        raise ValueError(f'Unknown gripper joint: {joint_name}')

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.reset_generation = getattr(self, 'reset_generation', 0) + 1

        self.scene.reset()
        fixed_layout = (options or {}).get('fixed_layout')
        self._restore_initial_state(fixed_layout=fixed_layout)
        self._publish_robot_placement()

        self.reset_flag = False

        observation = self._get_obs()
        info = self._get_info()

        return observation, info

    def _restore_initial_state(self, *, fixed_layout=None):
        """Creation and reset consume the same resolved placement and joint pose."""
        if hasattr(self, 'joint_target_filter'):
            self.joint_target_filter.reset()
        self._apply_gripper_position_limits()
        if self.resolved_robot_placement is not None:
            pose = self.robot.data.default_root_pose.torch
            pose[:] = pose.new_tensor(pose_to_isaac(self.resolved_robot_placement['articulation_root_pose_world']))
            velocity = self.robot.data.default_root_vel.torch
            velocity.zero_()
            self.robot.write_root_pose_to_sim(pose)
            self.robot.write_root_velocity_to_sim(velocity)
            joints = self.robot.data.default_joint_pos.torch
            initial = self.resolved_robot_placement['initial_joint_positions']
            if fixed_layout is not None:
                initial = fixed_layout['joints']
                joints = joints.new_tensor([[initial.get(name, 0.) for name in self.robot.data.joint_names]])
            velocity = self.robot.data.default_joint_vel.torch.clone()
            velocity.zero_()
            self.robot.write_joint_state_to_sim(joints, velocity)
            self.robot.set_joint_position_target(joints)
            if fixed_layout is not None:
                self.robot.set_joint_velocity_target(velocity)
                self.robot.set_joint_effort_target(velocity)
            grippers = {item['part']: item for item in self.robot_profile_data['grippers'].values()}
            for part, interface in self.robot_dict.items():
                values = [initial[name] for name in self.robot_joint_map[part]]
                if part in grippers:
                    gripper = grippers[part]
                    measured = self.robot_joint_map[part][0]
                    values = [values[0] / (gripper['model_joints'][measured] * gripper['radians_per_percent'])]
                interface.controller_mode = 1
                interface.joint_position_command = values
                interface.joint_velocity_command = [0.] * len(values)
                interface.joint_torque_command = [0.] * len(values)
        from src.simulation_config.isaac_scene_objects import reset_scene_objects
        sampled = None
        if fixed_layout is not None:
            sampled = fixed_layout['objects']
        elif self.task_reset is not None:
            from src.simulation_config.task_reset import sample_task_objects
            sampled = sample_task_objects(self.task_scene, self.task_reset, self.np_random)
        self.last_reset_layout = sampled
        reset_scene_objects(self.scene, self.scene_object_keys, sampled=sampled)
        self.scene.write_data_to_sim()
        if fixed_layout is not None:
            # A physics tick propagates the new camera mounts and deformable skins.
            # Restore the exact placement and zero velocities before policy step 0.
            self.sim.step(render=False)
            self.scene.update(dt=self.dt / self.physics_substeps)
            self.robot.write_joint_state_to_sim(joints, velocity)
            reset_scene_objects(self.scene, self.scene_object_keys, sampled=sampled)
            self.scene.write_data_to_sim()
        if self.resolved_robot_placement is not None:
            if getattr(self, 'physics_preset', 'physx_xpbd') == 'physx_xpbd':
                self.sim.physics_sim_view.update_articulations_kinematic()
            self.sim.forward()
        self.scene.update(dt=self.dt)
        # Initialization physics is completed before managed step 0 is returned.
        # Hold the robot pose during optional center grasp, then free settling.
        reset_config = self.task_reset or {}
        grasp = reset_config.get('cloth_grasp')
        hold_steps = grasp['hold_steps'] if grasp else 0
        initialization_steps = hold_steps + reset_config.get('settle_steps', 0)
        if grasp:
            from src.simulation_config.isaac_cloth_object import grasp_patch, hold_patch
            body = self.scene[self.scene_object_keys['deformable'][grasp['object']]['key']]
            patch = grasp_patch(body, grasp['radius_m'])
        for step in range(initialization_steps):
            self.robot.write_joint_state_to_sim(self.robot.data.default_joint_pos.torch,
                                                self.robot.data.default_joint_vel.torch * 0)
            self.robot.set_joint_position_target(self.robot.data.default_joint_pos.torch)
            for _ in range(self.physics_substeps):
                if step < hold_steps:
                    hold_patch(body, patch)
                self.scene.write_data_to_sim()
                self.sim.step(render=False)
                self.scene.update(dt=self.dt/self.physics_substeps)
        if initialization_steps:
            self.robot.write_joint_state_to_sim(self.robot.data.default_joint_pos.torch,
                                                self.robot.data.default_joint_vel.torch * 0)
            if getattr(self, 'physics_preset', 'physx_xpbd') == 'physx_xpbd':
                self.sim.physics_sim_view.update_articulations_kinematic()
            self.sim.forward()
            self.scene.update(dt=self.dt)

    def _publish_robot_placement(self):
        if self._placement_publisher is None:
            return
        from std_msgs.msg import String
        resolved = self.resolved_robot_placement
        indices, _ = self.robot.find_bodies(resolved['base_body'])
        if len(indices) != 1:
            raise ValueError('placement attestation requires a unique actual base body')
        actual = pose_from_isaac(self.robot.data.body_link_pose_w.torch[0, indices[0]].cpu().numpy()).tolist()
        value = {'source': 'isaaclab.body_pose_w', 'observed_system_ns': time.time_ns(),
                 'base_body': resolved['base_body'], 'actual_base_pose_world': actual,
                 'declaration': resolved['declaration'],
                 'robot_control_sha256': resolved['robot_control_sha256'], 'resolved': resolved}
        self._placement_publisher.publish(String(data=json.dumps(value, allow_nan=False)))

    def evaluation_state(self, env_id=0):
        from src.simulation_config.isaac_scene_objects import read_scene_object_states
        from src.simulation_config.poses import relative_pose
        objects = read_scene_object_states(self.scene, self.scene_object_keys, env_id=env_id)
        if self.robot_profile_data is not None:
            indices, _ = self.robot.find_bodies(self.robot_profile_data['base_body'])
            if len(indices) != 1:
                raise ValueError('evaluation requires a unique actual robot base body')
            base = pose_from_isaac(self.robot.data.body_link_pose_w.torch[env_id, indices[0]].cpu().numpy())
            if self.num_envs > 1:
                base[:3] -= self.scene.env_origins[env_id].cpu().numpy()
            for value in objects.values():
                value['pose_base'] = relative_pose(base, value['pose_world']).tolist()
        return {'objects': objects, 'events': [], 'observations': {}}

    def _get_obs(self) -> np.ndarray:
        if self.object_names:
            return np.zeros(7)
        return np.zeros(7)

    def _get_info(self) -> dict:
        robot_info = {}

        for robot_name in self.robot_list:
            joint_names = self.robot_joint_map[robot_name]

            if 'gripper' in robot_name:
                joint_names = joint_names[:1]
                robot_info[robot_name] = self.get_joint_positions(joint_names)
            elif 'chassis' in robot_name:
                pose = self.get_chassis_pose()
                robot_info[robot_name] = pose
            else:
                robot_info[robot_name] = self.get_joint_positions(joint_names)

        return robot_info

    def render(self):
        if self.render_mode in ("human", "rgb_array"):
            for camera_name in self.camera_names:
                camera_data = self.render_single_camera(camera_name)
                if camera_data is not None:
                    self._publish_camera_data(camera_name, camera_data)
            if self.camera_names and not self._camera_output_logged:
                streams = ', '.join(
                    f"{name} ({width}x{height})"
                    for name, (width, height) in self.camera_resolutions.items()
                )
                astribot_simu_log(
                    f"RGB output started: {streams} "
                    f"(rgb8, mode={self.render_mode})"
                )
                self._camera_output_logged = True

    def setup_async_camera_rendering(self):
        # Isaac Sim render products must be read on the simulation thread.
        self.camera_rendering_active = False

    def close(self):
        astribot_simu_log("Closing Isaac Lab environment...")
        with self._video_lock:
            if self._video_writer is not None:
                self._video_writer.release()
                self._video_writer = None
                self._video_stopped.set()
        self.shutdown_async_camera_rendering()
        self.sim.clear_instance()
        IsaacLabAppManager.release_app()

    def get_joint_position(self, joint_name: str, env_id=0) -> float:
        if joint_name not in self.joint_name_to_index:
            return 0.0

        idx = self.joint_name_to_index[joint_name]
        joint_pos = self.robot.data.joint_pos[env_id, idx].cpu().item()

        if 'gripper' in joint_name:
            return self._gripper_joint_to_percent(joint_name, joint_pos)

        return joint_pos

    def get_joint_positions(self, names: List[str], env_id=0) -> List[float]:
        return [self.get_joint_position(name, env_id) for name in names]

    def get_joint_velocity(self, joint_name: str, env_id=0) -> float:
        if joint_name not in self.joint_name_to_index:
            return 0.0

        idx = self.joint_name_to_index[joint_name]
        joint_vel = self.robot.data.joint_vel[env_id, idx].cpu().item()

        if 'gripper' in joint_name:
            return self._gripper_joint_to_percent(joint_name, joint_vel)

        return joint_vel

    def get_joint_velocities(self, names: List[str], env_id=0) -> List[float]:
        return [self.get_joint_velocity(name, env_id) for name in names]

    def get_joint_acceleration(self, joint_name: str, env_id=0) -> float:
        if joint_name not in self.joint_name_to_index:
            return 0.0

        idx = self.joint_name_to_index[joint_name]
        joint_acc = self.robot.data.joint_acc[env_id, idx].cpu().item()

        if 'gripper' in joint_name:
            return self._gripper_joint_to_percent(joint_name, joint_acc)

        return joint_acc

    def get_joint_accelerations(self, names: List[str], env_id=0) -> List[float]:
        return [self.get_joint_acceleration(name, env_id) for name in names]

    def get_joint_torque(self, joint_name: str, env_id=0) -> float:
        if joint_name not in self.joint_name_to_index:
            return 0.0

        idx = self.joint_name_to_index[joint_name]
        joint_torque = self.robot.data.applied_torque[env_id, idx].cpu().item()

        return joint_torque

    def get_joint_torques(self, names: List[str], env_id=0) -> List[float]:
        return [self.get_joint_torque(name, env_id) for name in names]

    def get_site_pose(self, site_name: str) -> np.ndarray:
        try:
            indices, _ = self.robot.find_bodies(site_name)
        except ValueError:
            indices = []
        if len(indices) == 0:
            return np.array([0, 0, 0, 1, 0, 0, 0])
        return pose_from_isaac(self.robot.data.body_link_pose_w.torch[0, indices[0]].cpu().numpy())

    def get_body_pose(self, body_name: str = None) -> np.ndarray:
        if body_name is None:
            return np.zeros(7)

        return self.get_site_pose(body_name)

    def get_chassis_pose(self) -> np.ndarray:
        return pose_from_isaac(self.robot.data.root_link_pose_w.torch[0].cpu().numpy())

    def get_ft_sensor_data(self, robot_name: str) -> Optional[np.ndarray]:
        return None

    def get_reset_status(self) -> bool:
        if self.simulation_app is not None:
            return not self.simulation_app.is_running()
        return False

    def get_camera_image(self, camera_name: str = 'head_rgbd') -> Dict:
        return self.render_single_camera(camera_name)

    def render_single_camera(self, camera_name, env_id=0):
        if camera_name == 'head':
            camera_name = 'head_rgbd'
        if camera_name not in self.camera_names:
            return None

        data = self.scene[camera_name].data
        rgb = data.output['rgb'][env_id]
        rgb = rgb.detach().cpu().numpy()
        distortion = self._camera_distortions.get((env_id, camera_name))
        if distortion is not None:
            matrix = data.intrinsic_matrices[env_id].detach().cpu().numpy()
            rgb = distortion.apply(rgb, matrix)
        # USD camera poses define image orientation.
        rgb = np.ascontiguousarray(rgb)
        return {
            'rgb_img': rgb,
            'depth_img': None,
            'point_cloud': None
        }
