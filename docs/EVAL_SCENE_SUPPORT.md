# Eval scene support

The integrated launcher and Atlas Console share the experiment resolver. Validate
a task before starting Isaac or ROS:

```bash
python astribot_simulation_integrate.py \
  --config config/experiments/evaluation/fold_tshirt.json \
  --managed-evaluation --check-config
```

`penholder`, `item_classification`, `press_button` and `fold_tshirt` use the same
launch path. Scene assets and their source digests must be available locally.
Robot settings come from the selected robot profile; tasks override only their
declared initial pose and runtime settings.

## Assets and observations

Assets declare rigid bodies, volumetric deformables or particle cloth through
`physics.body_type`. Deformables require a GPU physics device and explicit material
and meshing parameters. Cloth requires a single sewn midsurface and explicit
`particle_cloth` parameters. Rendered cloth vertices follow the physics state;
capturing a managed observation does not advance physics. Deformable pose reports
contain a fitted material frame and deformation residual, not a rigid-body pose.

Scenes can set `simulation.ambient_light_intensity`. Asset materials support a
vertex-color matrix and glTF texture wrap modes. Optional `plumb_bob` calibration
stored on USD cameras is applied to RGB output; cameras without calibration retain
their original pixels.

## Reset and time

Task initial poses can carry Parquet state-frame or HDF5 command-frame provenance.
The stored named joint targets are restored on reset; launch does not reopen the
source dataset. Joint filter history is cleared with the robot's initial state.

`uniform_in_regions` chooses a named tabletop region using the episode seed and
samples a supported placement within it. An infeasible selected region fails;
it is not silently replaced. `cloth_grasp` temporarily pins a central patch before
release, followed by `settle_steps` while holding the robot's initial pose.
These initialization periods finish before managed step zero and do not consume
the policy budget. The fold task's current settings use 250 hold periods and 400
settling periods. GPU settling is not guaranteed to be bitwise deterministic.

`runtime.simulation.physics_substeps` accepts integers from 1 to 16. With four
substeps and a 0.01 s control period, each PhysX tick is 0.0025 s; feedback and the
Eval step counter still advance once per control period. The default is one.

An explicit empty `success.predicates` list is supported. Evidence remains
`unknown`, budget completion is a timeout, and Atlas reports insufficient evidence
instead of a successful task. Rigid contact diagnostics do not establish cloth
grasp quality. Configuration and CPU tests do not validate GPU material behavior,
rendering, policy performance or real hardware.

## Fixed layouts from Real Eval

All seven fixed task sets use episodes 0–9 of the `pi05_sync-id` recordings. The annotations identify the source HDF5 and the SHA-256 of the decoded 1280 × 720 RGB24 head frame at time zero. [Real Eval Records](http://10.11.13.76:8080/)

| Task | Config for episode 0 | Source annotations |
| --- | --- | --- |
| Hit the block (`hammer_under_box_hit_cuboid`) | [00.yaml](../config/experiments/evaluation/hit_the_block_fixed/pi05_sync-id/00.yaml) | [Both covers, green block and hammer reveal](../config/experiments/evaluation/hit_the_block_fixed/review/annotations.json) |
| Cap pen | [00.yaml](../config/experiments/evaluation/cap_pen_fixed/pi05_sync-id/00.yaml) | [Pen and cap](../config/experiments/evaluation/cap_pen_fixed/review/annotations.json) |
| Swap food v2 | [00.yaml](../config/experiments/evaluation/swap_food_v2_fixed/pi05_sync-id/00.yaml) | [Food centers and plate occupancy](../config/experiments/evaluation/swap_food_v2_fixed/review/annotations.json) |
| Put block back | [00.yaml](../config/experiments/evaluation/put_block_back_fixed/pi05_sync-id/00.yaml) | [Four dishes and the cylinder's starting dish](../config/experiments/evaluation/put_block_back_fixed/review/annotations.json) |
| Penholder | [01_20261103-154119.json](../config/experiments/evaluation/penholder_fixed/01_20261103-154119.json) | [Photo and episode mapping](../config/experiments/evaluation/penholder_fixed/review/annotations.json) |
| Press button | [01.json](../config/experiments/evaluation/press_button_fixed/01.json) | [Photo and episode mapping](../config/experiments/evaluation/press_button_fixed/review/annotations.json) |
| Item classification | [01.json](../config/experiments/evaluation/item_classification_fixed/01.json) | [Photo and episode mapping](../config/experiments/evaluation/item_classification_fixed/review/annotations.json) |

The YAML sets use `pi05_sync-id/00.yaml` through `09.yaml`. The three photo-numbered sets use their original JSON entry points, where 01–10 correspond to episodes 0–9. Each photo annotation now includes the matching episode under `real_eval`. The matches use the colored button centers, pen and holder landmarks, and classification object positions. Classification 01 uses the projected centers of all seven objects in the existing scene.

The four YAML sets reference shared scenes in `config/scenes/<task>_fixed.yaml` and tasks in `config/tasks/<task>_fixed.yaml`. Their episodes specify object placements. The fixed S1 base is positioned once in [astribot_s1_fixed_base.yaml](../config/robots/astribot_s1_fixed_base.yaml).

To select the same robot joint pose for all four tasks, replace `{}` in [fixed_eval_initial_pose.yaml](../config/tasks/fixed_eval_initial_pose.yaml) with one of the following single lines.

```yaml
ref: initial_poses/real_eval_init_pose.yaml
```

```yaml
ref: initial_poses/real_eval_init_pose_2.yaml
```

Each preset stores frame 0 of the corresponding HDF5 file, including the torso, arms, head and grippers. Each records the source path, command dataset and file digest. To select a pose for one task, set its own top-level `ref` to either preset in `config/tasks/<task>_fixed.yaml`. That choice applies to all ten episodes of that task. The default `{}` leaves the choice open. Interactive simulation can use the robot defaults, and managed evaluation requires a selected pose.

After selecting a pose, check the synchronized hammer placement and start it from the project environment.

```bash
python astribot_simulation_integrate.py --config config/experiments/evaluation/hit_the_block_fixed/pi05_sync-id/00.yaml --managed-evaluation --check-config
python astribot_simulation_integrate.py --config config/experiments/evaluation/hit_the_block_fixed/pi05_sync-id/00.yaml
```

The four YAML sets use the common black enclosure, a white 1.24 × 0.62 m panel and a 0.75 m tabletop height. Width and depth are image-based estimates. The table fit used camera intrinsics, lens distortion, table edges and gripper landmarks. The selected initial joints determine the head and wrist views at reset. Object placements use meters in `table.tabletop`, with +X to the robot's left and +Y toward the robot.

Hit the block starts with two independently placed white covers and a green block. The operator briefly lifts both covers at the start of each recording. The hammer is under the image-left cover in episodes 0–4 and under the image-right cover in episodes 5–9. Each annotation includes the reveal frame, its registration to the reset image, the handle tip and the center of the hammer head. The cover is an open-bottom derivative of the published white box. The relative hammer and cover placement includes a clearance adjustment of up to 13 mm to fit within the modeled walls. The hammer rests on its head and handle.

For cap pen, the local −X axis points toward the writing tip. Episode 0 uses a later registered head frame. Episodes 4 and 7 use the visible shaft and estimated 12.7 cm pen length to infer the occluded rear plug. For swap food, both food centers are independent, including offsets from the plate center. Food yaw uses the model default. For put block back, each dish has its own location and heading and the cylinder starts upright in its recorded blue dish.

Each YAML experiment uses fixed reset poses, one episode, a 6,500-step budget and USD transform updates for the first paused RGB observation. Its task has empty success predicates. These sets support placement and observation checks. Automated success scoring requires task criteria.
