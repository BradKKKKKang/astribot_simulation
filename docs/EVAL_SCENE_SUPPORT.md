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

Each file reproduces one head-camera starting frame on the white table in the black enclosure. The two run directories retain the recording series and zero-based episode numbers. For example, `pi05-id/03.yaml` uses episode 3 of the corresponding `real_eval-<task>-pi05-id` series. The two series can have different layouts at the same index.

| Task | pi05-id | pi05_sync-id | Source annotations |
| --- | ---: | ---: | --- |
| Cap pen | 00–10 | 00–09 | [Pen and cap](../config/experiments/evaluation/cap_pen_fixed/review/annotations.json) |
| Swap food v2 | 00–13 | 00–09 | [Food centers and plate occupancy](../config/experiments/evaluation/swap_food_v2_fixed/review/annotations.json) |
| Put block back | 00–10 | 00–09 | [Four dishes and the cylinder's starting dish](../config/experiments/evaluation/put_block_back_fixed/review/annotations.json) |

From the project environment, select a task, run directory and episode. Each experiment has its own output directory, one episode, a 6,500-step budget and fixed reset poses.

```bash
python astribot_simulation_integrate.py --config config/experiments/evaluation/cap_pen_fixed/pi05-id/00.yaml --managed-evaluation --check-config
python astribot_simulation_integrate.py --config config/experiments/evaluation/cap_pen_fixed/pi05-id/00.yaml
```

The annotations identify the HDF5 recording and the SHA-256 of the decoded 1280 × 720 RGB24 head frame at time zero. They include the estimated tabletop corners in top-left, top-right, bottom-right, bottom-left order. The playback page supplies the head and wrist recordings. [Real Eval Records](http://10.11.13.76:8080/)

Placements use a 1.24 × 0.62 m white panel and the existing 0.75 m tabletop height. Width and depth are image-based estimates. The fit uses the head camera intrinsics, lens distortion and the table edges, extending cropped near corners. Table XY and yaw and the common robot starting posture were fitted against each task's table edges and gripper landmarks. The head angles vary by episode. Positions are in meters in `table.tabletop`, with +X to the robot's left and +Y toward the robot. Object heights use the scaled USD geometry. In occupied dishes, a small extra clearance accounts for the interior floor. All task objects are movable rigid bodies.

For cap pen, the writing tip is local −X. Episode 0 uses a later head frame registered to the stationary table in each series. Episodes 4 and 7 use the visible shaft and the estimated 12.7 cm pen length to infer the occluded rear plug. For swap food, both food centers were marked independently, including offsets from the plate center. Food yaw retains the model default. For put block back, the four dishes have independent positions and headings and the cylinder starts upright. Some outlines are partially occluded. The photographs establish approximate layouts. Masses and contact parameters are simulation estimates.

The eight props use physical layers referencing the existing geometry in the published USD catalog. On a fresh catalog, the normal asset build reads their profiles from `config/assets/`. The three fixed sets use USD transform updates for the first paused RGB observation. Their empty success predicate lists support placement and policy observation tests. Automated success scoring requires task criteria.
