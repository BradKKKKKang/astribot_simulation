# Eval scene support

The integrated launcher and Atlas Console share the experiment resolver. Validate
a task before starting Isaac or ROS:

```bash
python astribot_simulation_integrate.py \
  --config config/experiments/evaluation/fold_tshirt.json \
  --managed-evaluation --check-config
```

`penholder`, `item_classification`, `press_button` and `fold_tshirt` use the same
launch path. Eval resolves scene asset IDs against the locally published USD manifest.
Robot settings come from the selected robot profile; tasks override only their
declared initial pose and runtime settings.

## Assets and observations

Build the catalog in the Isaac Lab 3.0 environment. The full build scans
`/home/zihengkang/assets` and the mapped GLBs in `config/assets/*.json`.
An unconfigured GLB uses glTF metres and Y-up and gets a geometry-only record.
Profiles retain their explicit ID mapping, including `purple_plate` for `panzi.glb`.

```bash
python -m src.sim_assets_tools.build_usd
python -m src.sim_assets_tools.build_usd --asset navy_towel --deformable surface
python -m src.sim_assets_tools.build_usd --config config/assets/navy_towel.json \
  --geometry /home/zihengkang/assets/usd/navy_towel_geom.usd --variant wet
```

The last command needs a baked geometry layer, its relative textures and a physics
profile. A minimal physics profile contains `name` and either `deformable` or
rigid `physics`. The command preserves the geometry and writes the selected
variant's shared Newton physics layer. Single-asset builds also accept
`--deformable none|cable|surface|volume`. Selecting `none` keeps the declared rigid
physics. The full build reads the kind from each profile.

For a read-only asset mount, build with `--output outputs/usd-catalog-staging`.
On the machine with write access, run
`python -m src.sim_assets_tools.build_usd --publish-from outputs/usd-catalog-staging`.
The publisher verifies the copied USD and texture hashes before switching the
catalog. The default output is `/home/zihengkang/assets/usd/`. The manifest,
texture directory and named USDs there refer to one validated generation.
Eval pins that generation when resolving an experiment. A failed build leaves
existing readers and the previous manifest usable.

`<id>_geom.usd` has a metric Z-up `/Asset` default prim. Source axis, node
transforms, units and calibration scale are baked into vertices. Visuals, UVs,
normals and materials live under that prim. Preprocessing stores simulation
topology on `/Asset/Simulation` and rigid colliders under `/Asset/Collision`
and, for tabletop panels, `/Asset/Supports`. Rigid assets keep the collision
representation declared by the profile. The per-variant physics layer references
the geometry by a relative path.

- **Surface.** Configure `geometry.surface.method` as `auto`, `midsurface`,
  `paired`, `single_side` or `voxel`. Reciprocal opposing skins need consistent
  winding, gap, area coverage and narrow sidewalls. Use `nodes`, `face_indices`,
  explicit `points_m` and `triangles`, or separately identified `walls` with
  `stitches` for ambiguous topology. A projection-axis voxel fallback requires
  an isolated wall and explicit `voxel_size_m`, `projection_axis` and
  `max_skin_gap_m`. Each crossing must resolve a single pair. Openings and
  independent folded sheets have their own material connectivity.
- **Volume.** Select closed shells with `geometry.volume.nodes` and set
  `cell_size_m`. The offline voxel union produces a face-connected tet mesh.
  The geometry layer stores rest-space cell indices and barycentric weights for
  the visual vertices. Smaller cells retain more surface detail.
- **Cable.** Supply one ordered open `geometry.cable.centerline_m` in baked coordinates
  or select a GLB line node with `geometry.cable.centerline_node`. Set
  `diameter_m` for the visual and physical endpoints. The Newton layer uses linear BasisCurves.
  Cables run in single-environment evaluation with the VBD solver.

Scene objects select `asset: {id: navy_towel, variant: dry}`. The default
`runtime.simulation.physics_preset: newton` uses MJWarp for the S1 and rigid
bodies, coupled to VBD for cloth, volumes and cables. The explicit `newton_vbd`
preset uses the same solvers. Both support four-environment managed evaluation
for rigid, surface and volume assets. The `newton_agipc` and `newton_stiffgipc`
cloth presets run in one environment. All four presets read the same published
`newton` USD layer for a given asset and variant. StiffGIPC also requires a
native material profile for the selected cloth variant.

Native Newton particle friction
is model-wide. A single material uses its configured coefficient. When several
materials share the solver, it uses the smallest selected friction coefficient
and the largest selected surface self-contact distance. Surface and volume state is nodal,
and cable state is per segment. Rotation-dependent grounding and reset footprint
use the convex hull vertices of the baked visual mesh. Declare extra flexible
sizes as named scale triples in `geometry.sizes` before a build.

Friction and Poisson ratios are dimensionless. Solver iterations are counts.
Stiffness, size and density fields carry their units in the parameter names.
Rigid profiles have a separate units map. The visual layer exports a
UsdPreviewSurface network. glTF sheen and clearcoat-normal information is
preserved on the material for renderers that support these additional inputs.

The towel's dry and wet settings are simulation material presets. Areal density,
thickness, stiffness, contact offsets and self-collision belong to the physics
profile. Changing them preserves the geometry. See the
[asset profile](../config/assets/navy_towel.json) and
[eval example](../config/experiments/evaluation/navy_towel.yaml).

Scenes can set `simulation.ambient_light_intensity`. Asset materials support a
vertex-color matrix and glTF texture wrap modes. Optional `plumb_bob` calibration
stored on USD cameras is applied to RGB output; cameras without calibration retain
their original pixels.

## Evaluation bench

Tabletop evaluations inherit [fixed_eval_table.yaml](../config/scenes/fixed_eval_table.yaml).
The common white panel measures 1.24 × 0.62 m at a height of 0.75 m. Tasks with
separate placement calibrations override the size and pose. The button panel,
for example, uses its photo fit of 1.258 × 0.613 m. The put-block-back scene uses
a 1.242 × 0.598 m panel fitted to the median corners of its ten recorded head
frames with the pose-2 camera calibration. These widths and depths are
single-view estimates. The height comes from the existing support model.

The [bench USD](../config/scenes/backgrounds/eval_bench.usda) is authored in the
white table asset's coordinates. Background `match_object: table` uses the
static table's resolved position, orientation and XYZ scale. The glossy finish
is 0.2 mm above the collision surface. Rails, posts and three fabric panels add
no colliders. The near side is open to the robot. In this frame +X points left
and +Y points toward the robot. The long axis of `OverheadStrip` runs roughly
along Y. Adjust its width and position to tune the highlight, and `SoftFill`
intensity for the diffuse exposure. Restart the simulation to reload the USD.

Rigid tabletop evaluations use the S1 fixed-evaluation robot profile so Isaac
publishes reset transforms to USD for the first paused camera frame. Cloth
evaluations keep Fabric for rendering the deforming mesh. The navy towel
starts unfolded with its long side along the table, the head pitched down,
and eight settling steps before the first observation. A local alignment
check uses the same head-camera crop and pose to compare the far table edge,
an unobstructed panel patch, a rear curtain patch and the width of the central
highlight. Camera exposure and white balance can differ across recordings.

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
substeps and a 0.01 s control period, each Newton tick is 0.0025 s. Feedback and the
Eval step counter advance once per control period. The default is one.

An explicit empty `success.predicates` list is supported. Evidence remains
`unknown`, budget completion is a timeout, and Atlas reports insufficient evidence
instead of a successful task. Rigid contact diagnostics do not establish cloth
grasp quality. Configuration and CPU tests do not validate GPU material behavior,
rendering, policy performance or real hardware.

## Fixed layouts from Real Eval

The fixed task sets below use episodes 0–9 of the `pi05_sync-id` recordings. The annotations identify the source HDF5 and the SHA-256 of the decoded 1280 × 720 RGB24 head frame at time zero. [Real Eval Records](http://10.11.13.76:8080/)

| Task | Config for episode 0 | Source annotations |
| --- | --- | --- |
| Build with blocks | [00.yaml](../config/experiments/evaluation/build_with_blocks_fixed/pi05_sync-id/00.yaml) | [Six block outlines and registered views](../config/experiments/evaluation/build_with_blocks_fixed/review/annotations.json) |
| Hammer under box (`hammer_under_box_hit_cuboid`) | [00.yaml](../config/experiments/evaluation/hammer_under_box_fixed/pi05_sync-id/00.yaml) | [Both covers, green block and hammer reveal](../config/experiments/evaluation/hammer_under_box_fixed/review/annotations.json) |
| Cap pen | [00.yaml](../config/experiments/evaluation/cap_pen_fixed/pi05_sync-id/00.yaml) | [Pen and cap](../config/experiments/evaluation/cap_pen_fixed/review/annotations.json) |
| Swap food v2 | [00.yaml](../config/experiments/evaluation/swap_food_v2_fixed/pi05_sync-id/00.yaml) | [Food centers and plate occupancy](../config/experiments/evaluation/swap_food_v2_fixed/review/annotations.json) |
| Put block back | [00.yaml](../config/experiments/evaluation/put_block_back_fixed/pi05_sync-id/00.yaml) | [Four dishes and the cylinder's starting dish](../config/experiments/evaluation/put_block_back_fixed/review/annotations.json) |
| Penholder | [00.yaml](../config/experiments/evaluation/penholder_fixed/pi05_sync-id/00.yaml) | [Pen endpoints and holder outline](../config/experiments/evaluation/penholder_fixed/review/annotations.json) |
| Press button | [00.yaml](../config/experiments/evaluation/press_button_fixed/pi05_sync-id/00.yaml) | [Colored button caps](../config/experiments/evaluation/press_button_fixed/review/annotations.json) |
| Item classification | [00.yaml](../config/experiments/evaluation/item_classification_fixed/pi05_sync-id/00.yaml) | [Object outlines and registered views](../config/experiments/evaluation/item_classification_fixed/review/annotations.json) |

Build with blocks uses recorded pose 1 and the shared 1.24 × 0.62 m bench. Each member restores six movable pieces, including two instances of the cube. The table pose is fitted across the ten reset frames. Each layout uses its own table corners, calibrated head-camera intrinsics and projected block silhouettes to estimate tabletop XY and yaw. For occluded pieces, the annotations give the time and homography of the supplementary head frame. Silhouette symmetry limits heading estimates. The longest dimensions baked into the USDs are 29 mm for the cube, 91 mm for the marked foundation, 90 mm for the long plank, 56 mm for the short plank and 53 mm for the triangular prism. The rigid profiles estimate mass from those dimensions and an assumed wood density of 650 kg/m³. The batch allows 8,000 steps (80 s) per layout and uses empty success predicates.

The ten `flatten_towel_fixed/pi05_sync-id` layouts use the measured nodal
sidecars with 0.0015 m of placement clearance. This matches the dry towel's
VBD particle radius and the explicit `pi05_sync-id_newton_vbd` layouts.

The numbered YAML members map directly to recording episodes 0–9. Each batch manifest is in the same `pi05_sync-id/` directory. The members reference their task-specific scene and task YAML, the shared fixed S1 robot and the [fixed base placement](../config/robots/astribot_s1_fixed_base.yaml).

Penholder and item classification use recorded initial pose 1. Press button uses pose 2 and retains its head-angle correction in episode 07. For these three tasks the 1.24 × 0.62 m tabletop inherits the evaluation bench. Its world XY and heading are fitted once per task against the white tabletop edges in the ten head views. The near corners can extend outside the image.

Object XY was fitted by projecting the grounded asset geometry through the simulator head camera onto the decoded 1280 × 720 frames. The pen uses its cap and rear endpoints, the buttons use the colored cap centers, and the holder and classification objects use their silhouette centers. Bread, drumstick and pig heading also use the silhouette axis. Where a gripper covers the target, the annotations give the later frame time and the homography mapping it back to the reset image. Annotation boxes and pen endpoints are in reset-frame pixels. Image-axis angles are in degrees from the rightward pixel axis toward the downward pixel axis. Shape differences, occlusion and parallax limit the accuracy of these estimates.

Cap pen and hammer under box use `real_eval_init_pose.hdf5` (pose 1). Swap food v2 and put block back inherit `real_eval_init_pose_2.hdf5` (pose 2) from the [shared selector](../config/tasks/fixed_eval_initial_pose.yaml). Each selection applies to all ten episodes of its task.

The wooden seal task selects pose 2 explicitly for its single scene and all ten fixed layouts. [Wooden seal task](../config/tasks/wooden_seal_fixed.yaml)

To change a task's initial pose, set the top-level `ref` in `config/tasks/<task>_fixed.yaml` to `initial_poses/real_eval_init_pose.yaml`, `initial_poses/real_eval_init_pose_2.yaml` or `fixed_eval_initial_pose.yaml` to inherit the shared selector. The presets store frame 0 for the torso, arms, head and grippers, together with the HDF5 source path, dataset and file digest.

Check a synchronized hammer placement and start it from the project environment.

```bash
python astribot_simulation_integrate.py --config config/experiments/evaluation/hammer_under_box_fixed/pi05_sync-id/00.yaml --managed-evaluation --check-config
python astribot_simulation_integrate.py --config config/experiments/evaluation/hammer_under_box_fixed/pi05_sync-id/00.yaml
```

The synchronized layouts use the [evaluation bench](#evaluation-bench). The table fit used camera intrinsics, lens distortion, table edges and gripper landmarks. The selected initial joints determine the head and wrist views at reset. Object placements use meters in `table.tabletop`, with +X to the robot's left and +Y toward the robot.

Hammer under box starts with two independently placed white covers and a green block. The operator briefly lifts both covers at the start of each recording. The hammer is under the image-left cover in episodes 0–4 and under the image-right cover in episodes 5–9. Each annotation includes the reveal frame, its registration to the reset image, the handle tip and the center of the hammer head. The cover is an open-bottom derivative of the published white box. The relative hammer and cover placement includes a clearance adjustment of up to 13 mm. The shared scene scales the hammer USD uniformly to 0.160 (16 cm long), giving a minimum hammer-to-cover mesh clearance of about 1.69 mm across the ten reset poses. The hammer rests on its head and handle.

For cap pen, the local −X axis points toward the writing tip. Episode 0 uses a later registered head frame. Episodes 4 and 7 use the visible shaft and estimated 12.7 cm pen length to infer the occluded rear plug. For swap food, both food centers are independent, including offsets from the plate center. Food yaw uses the model default. For put block back, each dish has its own location and heading and the cylinder starts upright in its recorded blue dish.

Each YAML member runs one managed episode. Penholder has a 2,000-step budget and checks the ordered lift and insertion stages. Item classification and press button each have a 6,500-step budget and empty success predicates. The other tasks specify their budgets in the episode YAML.
