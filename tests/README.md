# Testing Guide

## Test Philosophy

**We test what users care about:**
1. ✅ Simulators installed correctly
2. ✅ Simulation pipeline works (create → reset → step)
3. ✅ ROS topics are published

**We don't test:**
- ❌ YAML parsing (PyYAML's job)
- ❌ Path concatenation (trivial)
- ❌ Factory pattern (Python's job)

## Test Structure

```
tests/
├── unit/
│   └── test_simulator_imports.py    # Verify installations
└── integration/
    └── test_simulation_pipeline.py  # Test complete data flow
```

## Running Tests

Managed evaluation queue, identity, atomic batch validation, terminal latch,
reporting, reset cancellation, Replay exclusivity and fixed-step tests run on CPU:
`python -m pytest tests/unit/test_managed_evaluation.py -o addopts='' -q`.
They use mock environments and extracted backend methods. They do not verify
DDS delivery, native WBC, Isaac physics or rendered image correctness.

`python -m pytest tests/unit/test_fixed_layout_batch.py -o addopts='' -q`
checks the seven shipped fixed batches against their published assets, the
07–08–09 head joint targets, and per-layout evidence across two managed resets.

In the ROS2/Isaac environment on an isolated localhost ROS domain, run
`python -m tests.integration.fixed_layout_reset press_button`. Pass a fixed
task name such as `cap_pen` to check its batch. Each invocation loads one scene,
resets all ten layouts in order, checks the measured object poses, joint targets,
zero joint velocities and three decoded RGB frames, and takes one hold step per layout.

Placement publication tests run without ROS or USD:
`python -m pytest tests/unit/test_placement_web_publish.py -o addopts='' -q`.
In `web/placement-viewer`, run `npm test` for data/filter tests and
`npx playwright test` with the dev server running on port 5173 for browser tests.
Browser tests require at least one task subdirectory under `public/data` with
`placement.json` and `robot.glb`;
they use its matching robot GLB with synthetic events served only through test routes.
Chrome uses CPU SwiftShader; the longer interaction test allows three minutes.

The gripper conversion regression suite uses CPU PyTorch tensors and mocked
ROS/Isaac startup dependencies. It checks the actual Isaac control and feedback
methods, including velocity compensation, both grippers, follower directions,
range clamping, and feedback units. It does not start a simulator or ROS node:

```bash
python -m pytest tests/unit/test_isaaclab_gripper.py -o addopts='' -q
```

The v4 control regressions also cover independent arm/head/torso gains,
simulation-time filtering before gripper conversion, filter override validation,
and clearing filter history when restoring the initial pose. They use CPU
tensors and mocked runtime dependencies:

```bash
python -m pytest -o addopts='' -q tests/unit/test_joint_filter.py \
  tests/unit/test_isaaclab_torso_control.py tests/unit/test_isaaclab_gripper.py \
  tests/unit/test_initial_pose.py
```

```bash
# Quick: Only check installations
pytest tests/unit/ -v

# Full: Test complete pipeline (requires ROS2)
source env.sh
pytest tests/integration/ -v

# All tests
pytest -v
```

## What Each Test Does

### Unit Tests (Fast, No ROS Required)
- `test_simulator_imports.py`: Verify MuJoCo, Genesis, ManiSkill, Isaac Lab can be imported

### Integration Tests (Slow, Requires ROS2)
- `test_simulation_pipeline.py`:
  - Create environment
  - Call reset() and step()
  - Verify ROS topics published:
    - `/robot/joint_space_states`
    - `/robot/camera/*/image_raw`
    - `/robot/camera/*/depth`
    - `/robot/camera/*/point_cloud`


## Placement configuration migration checks

Use a CPU Python with NumPy, PyArrow, PyYAML, OpenCV, pytest and a compatible
`pxr` build; CPU USD 25 is used for the complete FK/export checks. PyTorch is
needed for the mocked backend reset and base-coordinate tests.
Run:

```bash
python -m pytest -o addopts='' tests/unit/test_placement*.py \
  tests/unit/test_identification*.py tests/unit/test_parquet_replay.py \
  tests/unit/test_replay_artifacts_sdk_100hz.py tests/unit/test_online_evaluation.py \
  tests/unit/test_robot_placement.py tests/unit/test_scene_assets.py \
  tests/unit/test_grounded_capture_extraction.py
```

The v3 tests cover independent experiment schemas, flat/v1/v2 compatibility,
path-only relocation identity and explicit placement changes, simulator config
resolution without placement imports, and CLI replay
orchestration through actual CPU preflight/extraction subprocesses. That last test
mocks SDK feedback acquisition only, using explicit recorded-feedback fixtures;
it exercises real USD FK and artifact export. These tests do not start Isaac or
prove a live SDK/ROS/Isaac episode. Run the simulator import check separately;
missing optional backends are skips, not successful backend execution.

The geometry and runtime-state coverage is split by dependency:

- `test_simulation_integrate.py` checks all evaluation launcher configurations,
  runtime-free preflight, default paths, continuous operation past legacy step
  budgets, asset handoff and report
  persistence before closing Isaac. Factory tests use mocks; actual rendering
  and physics require a separate isolated Isaac run.
- `test_camera_viewer_lifecycle.py` exercises a real thread with mocked ROS/GUI
  dependencies, checking that context shutdown follows spin-thread termination
  and executor shutdown. `test_camera_viewer.py` itself remains the live viewer.
- `test_camera_grid.py` verifies head/wrist layout, partial frame arrival, pixel
  preservation, aspect ratio and one-window cleanup without a graphical desktop.
- `test_initial_pose.py` checks measured parquet frame selection and named joint
  mapping, task overrides, CLI display and reset of joint state/control targets.
  Parquet fixtures need PyArrow; the backend reset mock also needs PyTorch.
- `test_robot_placement.py` checks complete-geometry grounding at nonzero initial
  joints, world-fixed USD anchors, local TCP/camera invariance, placement evidence
  and capture-window validity. CPU PyTorch mocks exercise the actual backend reset
  and measured world-to-base conversion methods without starting ROS or Isaac.
- `test_scene_assets.py` uses synthetic GLBs for axis/scale/support geometry,
  nested references and usable tabletop bounds. Actual asset checks skip when the
  configured source GLBs are absent. With OpenUSD and the published Newton catalog,
  the authoring case checks the kinematic table, independent rigid bodies and
  the holder's SDF schema and resolution.
- `test_grasp_diagnostics.py` checks MJWarp contact orientation, normal and
  tangential force, buffer limits and per-environment cloth proximity using
  synthetic contact buffers and nodal positions.
- `test_grounded_capture_extraction.py` runs synthetic, explicitly marked mock
  captures through real CPU USD FK, GLB export and schema-5 publication. It checks
  nonzero translation/yaw, preservation of a measured pose offset, rejection of
  legacy-coordinate reinterpretation and changed FK/cache identity while reusing
  body-local geometry. It does not record actual ROS feedback or replay an SDK
  dataset.

Headless scene physics and isolated ROS backend smoke runs are separate runtime
checks, with their environment and evidence recorded in the development log.

Eval asset and reset checks run without starting Isaac or ROS:

```bash
python -m pytest -o addopts='' -q tests/unit/test_cloth_scene.py \
  tests/unit/test_deformable_scene_objects.py tests/unit/test_camera_distortion.py \
  tests/unit/test_scene_assets.py tests/unit/test_initial_pose.py \
  tests/unit/test_placement_scene_profile.py tests/unit/test_managed_evaluation.py
```

These tests cover material rejection, region selection, grasp release on errors,
nodal reset, physical substep timing, HDF5 pose provenance, camera warping, ambient
light and empty-success budgets. CPU tensor cases need PyTorch; pose data needs
PyArrow, and deformable geometry needs SciPy. USD camera and collision checks
use the OpenUSD Python bindings. Missing optional dependencies are reported as skips. None of these tests establishes GPU settling,
robot grasping or policy success.

### Published USD asset integration

Run the topology fixtures with `python -m pytest -q tests/unit/test_usd_topology.py`.
They cover flat and hemmed cloth, folded and overlapping sheets, an open bag with
handle cutouts, UV seams, marked cable segments and a nested reflected transform.

Build the [asset catalog](../docs/EVAL_SCENE_SUPPORT.md) before running the S1
fixtures. Use an Isaac Lab 3.0 GPU environment with ROS and localhost-only domains.
Run each command from the repository root. Each invocation owns its launcher.

```bash
source env.sh
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=187
python -m tests.integration.usd_towel_eval newton
python -m tests.integration.usd_towel_eval newton_vbd --variant wet
export ROS_DOMAIN_ID=185
python -m tests.integration.usd_scene_eval classification newton_vbd
python -m tests.integration.usd_scene_eval fold newton
```

The towel checks the first step and settled height, layer separation after folding,
S1 head movement and repeated seeded reset with the GLB reader disabled. Both
presets check cloth contacts against moving S1 jaw colliders. `--cameras` checks
decoding of all three managed RGB snapshots. The classification fixture checks the
seven movable objects after forty control periods. The folding fixture uses the
task's configured grasp and settling sequence.

The dimension fixtures need Isaac Lab 3.0, Open3D and a CUDA device. Preparing
them writes an empty temporary directory, builds the block and cable, removes
their source GLBs, adds a material and exercises failed-build rollback.

```bash
fixture_dir=$(mktemp -d)
python -m tests.integration.usd_deformable_smoke prepare "$fixture_dir"
python -m tests.integration.usd_deformable_smoke newton "$fixture_dir"
python -m tests.integration.usd_deformable_smoke newton_vbd "$fixture_dir"
```

With the full catalog available, the same fixture can run alongside S1 and the
white table. This also exercises rigid-submodel gravity compensation with rod
joints present.

```bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=185
python -m tests.integration.usd_deformable_smoke s1_cable "$fixture_dir"
```

The CUDA cloth regression suite checks affine projection on a flat sheet, swept
point–triangle and edge–edge contact, plane contact across separate worlds,
finite-difference energy gradients, and Newton state writeback after reset.
In the activated Isaac Lab 3 GPU environment, disable unrelated ROS pytest
plugins for this standalone test.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -o addopts= -q tests/integration/test_agipc_cloth.py
```

The navy towel Blender comparison records and scores the full robot trajectory.
See the Newton AGIPC section in the project README for its separate entry points.

The StiffGIPC GPU test steps a moving shell and a rotating jaw in a mixed
rigid/deformable model. It checks vertex order, injected velocity, and the
affine rotation convention against measured native vertices. Use the
StiffGIPC environment described in the [project README](../README.md#stiffgipc-and-newton-vbd-on-the-dry-navy-towel).

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -o addopts= -q tests/integration/test_stiffgipc_towel.py
```
