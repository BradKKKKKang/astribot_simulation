# Astribot Simulation

**A unified robot simulation platform** built on top of **MuJoCo**, **Genesis**, **ManiSkill** and **Isaac Lab**.
This project provides a common abstraction layer so that you can run your robot across different simulators with a consistent API.
It is designed as a **research tool** for users of Astribot.

<p align="center">
  <img src="docs/system.png" alt="Astribot Simulation System" width="600">
</p>

---

## Demo

<table align="center">
  <tr>
    <td align="center">
      <p><b>ManiSkill Environment</b></p>
      <img src="docs/maniskill.gif" alt="ManiSkill Demo" width="400">
    </td>
    <td align="center">
      <p><b>MuJoCo Simulation</b></p>
      <img src="docs/mujoco.gif" alt="MuJoCo Demo" width="400">
    </td>
  </tr>
</table>

---

### White cloth grasp and shake (Isaac Lab 3)

From the repository root inside `astribot-dev`, run the isolated GPU demo with the
Astribot Python environment and the mounted `/home/zihengkang/assets/white_cloth.usdc`.

```bash
source .venv/activate-astribot.bash
python -m scripts.white_cloth_shake demo
```

The right S1 gripper takes the exposed hem from the edge of the white table,
probes the grasp with a 3 cm lift, then lifts toward the table centre and shakes
vertically three times at 1.5 Hz (3 cm peak commanded amplitude). The 100 Hz
joint targets come from inverse kinematics on the S1 USD. Both runs start from
the same recorded 2-second PhysX settling checkpoint and use contact throughout
the motion. The separate settling tests start from the original garment shape.

The default output directory is `outputs/white_cloth_shake`. It contains the
metre-scale geometry, one reusable physics USD per backend, the shared joint
trajectory, per-step measurements, both camera videos, `comparison.mp4` and
`comparison.json`. The `prepare`, `run physx settle`, `run vbd settle`, `plan`,
`run <backend> <empty|trial|shake>` and `compare` subcommands can also be run
separately. Use `--video` on both full shake runs for the video comparison.
Pass `--out DIRECTORY` to each command to keep separate experiments.

PhysX uses a triangular XPBD FEM surface. Newton uses VBD membrane and bending
terms with fingertip contact proxies driven by MJWarp. Thickness (1 mm), areal
density (180 g/m²) and contact parameters are experimental assumptions. The
report records the tracked material patch throughout the shake, its distance
from the two finger pads, and the motion of the far hem. The trial must lift
the patch more than 15 mm with its centre within 25 mm of the gripper. During
all three oscillations, the patch must stay at least 160 mm above its height at
closure, within 35 mm of the gripper and within 35 mm of its initial gripper-frame
position. Release is checked after lowering and opening the jaws. See the
[PhysX surface model](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/deformables/deformable_migration.html)
and [Newton VBD model](https://newton-physics.github.io/newton/stable/solvers/vbd.html).

### Navy towel centre grasp (Isaac Lab 3)

The S1 right gripper picks up the centre of a 50 × 100 cm navy towel on the
white table. From the repository root in the Astribot Isaac Lab environment, run

```bash
python -m scripts.white_cloth_shake demo --asset navy_towel
```

The [metric towel GLB](config/assets/meshes/navy_towel.glb) is a flat, UV-mapped
triangle sheet. The demo imports it in metres, aligns its long axis with the table
and adds one shallow fold through its material centre for the two fingertips
to pinch. The initial lower surface is 5 mm above the tabletop. Torso and arm
joint targets lift the closed gripper vertically. The shake starts after every
simulated vertex, including the four corners, clears the tabletop by 1 cm
with half the towel thickness deducted. A run passes when the whole towel
stays airborne through all three cycles and the open gripper separates from it.

`outputs/navy_towel_shake` contains the flat USD, the centre-fold placement,
both solver USDs, the shared trajectory, per-step traces, paired camera footage
and the comparison report. To regenerate the flat GLB, run
`python -m scripts.white_cloth_shake generate-towel`.
The assumed surface density is 320 g/m² and the thickness is 2 mm. On Newton,
MJWarp drives the S1 articulation and sends its measured fingertip poses to VBD.
VBD resolves full-surface contact against the finger distance fields. Cloth
reaction forces are excluded from the position-controlled robot in this test.

### Newton AGIPC cloth and the three-solver Blender demo

Set `runtime.simulation.physics_preset: newton_agipc` to use GPU IPC for
triangular cloth in Isaac Lab 3. The solver reads the same Newton USD material
and topology as VBD. MJWarp advances S1. AGIPC owns the cloth vertices and
computes cloth–cloth and cloth–rigid contact on the fine mesh. The navy towel
benchmark sends measured fingertip poses to the cloth with one-way coupling.

Install the optional sparse CUDA dependency inside the project's activated
Python 3.12 environment:

```bash
uv pip install --python .venv/bin/python 'cupy-cuda13x>=14.2,<15'
```

To reproduce the Blender comparison in a fresh directory, prepare the geometry,
author the two input physics layers, and record the same trajectory on all three
solvers. Recording stores actual link poses and world-space vertex positions at
20 Hz. The simulation runs at 100 Hz with four physics substeps.

```bash
out=outputs/navy_towel_blender
python -m scripts.white_cloth_shake prepare --asset navy_towel --out "$out"
for backend in physx vbd; do
    python -m scripts.white_cloth_shake run "$backend" settle --out "$out"
done
python -m scripts.white_cloth_shake plan --out "$out"
for backend in physx vbd agipc; do
    python -m scripts.white_cloth_shake run "$backend" shake --out "$out" --capture
done
python -m scripts.white_cloth_shake export-render-robot --out "$out"
```

From the repository root on the machine with Blender and FFmpeg, render with
Blender 4.2 LTS Cycles. Use the same mounted output directory in both environments.
The three individual videos are in `<backend>/shake/blender.mp4`. The comparison
command checks frame timing, trajectory identity, and the original grasp criteria.

```bash
out=outputs/navy_towel_blender
for backend in physx vbd agipc; do
    blender -b --python-exit-code 1 --python scripts/white_cloth_shake/blender_render.py -- "$out" "$backend"
done
python -m scripts.white_cloth_shake compare-blender --out "$out"
```

AGIPC evaluates a double-precision membrane and hinge bending energy, a logarithmic
normal barrier, and regularized lagged friction. Swept point–triangle and
edge–edge queries bound each line search. Each nonlinear iteration projects the
fine system onto translation and affine modes, solves with PCG, and applies up to
ten fine-grid corrections. Flat aggregates omit linearly dependent affine columns.
The Newton public particle state uses float32. Solver statistics in `status.json`
include the actual coarse-DoF range and substeps reaching the iteration cap.
Algorithm reference: [Wang et al., SIGGRAPH 2026](https://doi.org/10.1145/3799902.3811199).

### StiffGIPC and Newton VBD on the dry navy towel

The isolated towel demo can run the StiffGIPC 0.8.5.5 Python wheel as the cloth
solver inside Isaac Lab's Newton proxy coupler. With the 10 ms dry profile,
the MJWarp entry takes four 2.5 ms robot steps per control command (captured in
a per-entry CUDA graph after step-0 warmup while keeping native StiffGIPC eager;
recorded as `stiffgipc.robot_cuda_graph_captured` in `status.json`). StiffGIPC
uses the measured fingertip poses at the endpoint and handles cloth contacts
internally, excluding jaw–tabletop rigid pairs while keeping the full
496-vertex jaw collision meshes intact. Shell positions return to Isaac Lab
directly from the GPU in USD vertex order. The 0.8.5.5 wheel exposes velocities
through its host getter. The free towel is grasped through friction. Both
backends use the same folded USD and 100 Hz joint targets. In
`config/assets/navy_towel.json`, the dry material defines mass and thickness.
The StiffGIPC-specific dry profile sets membrane and bending moduli, strain
limiting, solver tolerances (`newton_tol`, `newton_velocity_tol`, `pcg_tol`,
`energy_rel_tol`), semi-implicit early-exit thresholds, unanchored friction and
smoothing velocity, a fixed 1 mm barrier distance, and effective cloth–pad,
cloth–cloth and cloth–table friction; runtime setup defaults `STIFF_MAS_FUSE=1`
and `STIFF_PCG_CHECK_K=16` unless explicitly overridden.
The VBD trial and shake use four coupled substeps in a CUDA graph per command.
The default `--vbd-contact full` preserves the original gripper, wrist and
tabletop contact discretization. For faster timing runs, `--vbd-contact pads`
uses full-surface contact on both finger pads and vertex contact against the
finite tabletop box. This changes measured slip and can affect the 35 mm
retention gate. Each run records its contact mode and peak buffer usage.

Install the cp312 Linux x86-64 wheel in the activated Isaac Lab environment.
The native module also needs CUDA 12 cuBLAS, cuSPARSE, cuSOLVER and urdfdom
3.0 shared libraries on the loader path. CUDA 12 runtime libraries can coexist
with the Isaac Lab CUDA 13 environment. Check the native import before running.

```bash
uv pip install --python .venv/bin/python https://github.com/haoxiangNtu/stiff-physics/releases/download/v0.8.5.5/stiff_physics-0.8.5.5-cp312-cp312-linux_x86_64.whl
# For the astribot-dev image with the runtime libraries staged alongside this demo:
deps="$PWD/outputs/navy_towel_stiffgipc/dependencies"
export LD_LIBRARY_PATH="$deps/lib:$deps/jammy/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
python -c 'from stiff_physics.engine import Engine, Config'
```

With the navy towel inputs and VBD physics layer prepared, use
`python -m scripts.white_cloth_shake run stiffgipc shake --out "$out" --video`
to record the Isaac Lab camera. Use `trial` instead of `shake` for the short
pickup check.

The comparison reports use the default 100 Hz metrics. For timing runs, add
`--metrics-interval 5` to sample at 20 Hz plus the first and last command of
each phase. Metrics and jaw-error extrema then describe the sampled steps.
Motion capture and video keep their 20 Hz schedule. In `status.json`,
`control_loop_wall_s` times the synchronized command loop, including first-step
solver work, sampling and any live video. Kit startup and the final motion-cache
write occur outside that interval.

From the repository root, use a prepared navy towel output directory or build
the inputs and VBD reference as follows. The Blender commands use the same
renderer and lighting on both sets of simulated vertices.

```bash
out=outputs/navy_towel_stiffgipc_rerun
python -m scripts.white_cloth_shake prepare --asset navy_towel --out "$out"
python -m scripts.white_cloth_shake run vbd settle --out "$out"
python -m scripts.white_cloth_shake plan --out "$out"
for backend in vbd stiffgipc; do
    python -m scripts.white_cloth_shake run "$backend" shake --out "$out" --capture
done
python -m scripts.white_cloth_shake export-render-robot --out "$out"
for backend in vbd stiffgipc; do
    blender -b --python-exit-code 1 --python scripts/white_cloth_shake/blender_render.py -- "$out" "$backend"
done
python -m scripts.white_cloth_shake compare-blender --stiffgipc --out "$out"
```

With an existing VBD capture and render, only the StiffGIPC run, its Blender
render and the comparison command are needed. The pair is saved as
`stiffgipc-vs-vbd.mp4` with the grasp measurements in `stiffgipc-vs-vbd.json`.
The StiffGIPC adapter supports one towel and an axis-aligned tabletop. The solid
table has its measured dimensions, so overhanging cloth can slide off and reach
the floor. The status file records signed edge clearance, Newton iterations and
steps at the cap. See the [towel robustness protocol](docs/STIFFGIPC_TOWEL.md)
to reproduce the contact and material sweeps.

## Features

- **Multi-backend environments**: Switch between **MuJoCo**, **Genesis**, **ManiSkill**, and **NVIDIA Isaac Lab** with one line of code.
- **ROS & ROS2 Integration**: Comprehensive support for both ROS1 and ROS2 interfaces to bridge simulation and real robots.
- **Plug-and-play robot models**: Full support for **URDF**, **MJCF** and **USD** formats.
- **Config-driven setup**: Easily manage each simulator and robot variant via structured **YAML** configurations.
- **Research-friendly utilities**: Includes logging, common analysis tools, and a unified environment factory.
- **Placement analysis**: Extract grasp/release TCP events from Isaac Lab replay and inspect metric robot geometry and 3D density in a read-only Three.js viewer. See [placement analysis](docs/PLACEMENT_ANALYSIS.md).

---

## Project Structure

```
astribot_simulation/
├── astribot_simulation.py         # Main entry point
├── env.sh                         # Environment setup (sources ROS, sets ASTRIBOT_SIMU_ROOT)
├── pyproject.toml                 # Project metadata & version
├── requirements.txt               # Python dependencies
│
├── src/                           # Source code (src layout)
│   ├── version.py                 # Version string
│   ├── exceptions.py              # Custom exceptions
│   │
│   ├── astribot_envs/             # Environment wrappers for each simulator
│   │   ├── astribot_base_env.py       # Abstract base (extends gym.Env)
│   │   ├── astribot_mujoco_env.py     # MuJoCo backend
│   │   ├── astribot_genesis_env.py    # Genesis backend
│   │   ├── astribot_maniskill_env.py  # ManiSkill backend
│   │   ├── astribot_isaaclab_env.py   # Isaac Lab backend
│   │   └── astribot_envs_factory.py   # Factory: loads YAML, creates gym env
│   │
│   ├── simu_utils/                # Utility modules
│   │   ├── simu_common_tools.py       # Pose math, point cloud, logging
│   │   ├── robot_ros_interface.py     # ROS1/ROS2 publishers & subscribers
│   │   └── chassis_kinematics.py      # Omni-wheel kinematics
│   │
│   └── sim_assets_tools/          # Mesh & texture processing tools
│       ├── stl_to_dae.py, obj_to_dae.py, glb_to_dae.py
│       ├── add_logo_to_texture.py, add_logo_to_dae.py
│       ├── process_mujoco_xml.py, reduce_faces.py
│       └── lib/                       # Shared helpers for asset tools
│
├── config/                        # YAML configs for different robots & simulators
│   ├── astribot_s0/
│   ├── astribot_s1/
│   └── astribot_t1/
│
├── astribot_descriptions/         # Robot model files
│   ├── mjcf/                          # MuJoCo XML models (s0, s1, t1, worldbody)
│   ├── urdf/                          # URDF/SDF models (s0, s1, t1)
│   └── usd/                           # USD models (s1, for Isaac Lab)
│
├── astribot_msgs/                 # Custom ROS message/service/action definitions
│   ├── msg/                           # 22 message types
│   ├── srv/                           # 6 service types
│   ├── action/                        # 1 action type
│   ├── CMakeLists_ros1.txt / CMakeLists_ros2.txt
│   └── package_ros1.xml / package_ros2.xml
│
├── scripts/                       # Setup & build scripts
│   ├── install.sh                     # Full environment setup
│   ├── build.sh                       # Build astribot_msgs
│   ├── depends/                       # Miniconda installer
│   ├── lite_install/                  # Backend-specific installers
│   └── bugfix/                        # GLIBCXX / LIBFFI patches
│
├── tests/                         # Test suite
│   ├── unit/
│   └── integration/
│
└── docs/                          # Images and diagrams
```

---

## Installation

You can install the simulation either inside a Docker container or directly on your host machine.

### Manual simulator startup

After the uv lite installation below, open a fresh Bash or Zsh terminal in this
repository and load the environment before running either Python entry point:

```bash
source env.sh
python astribot_simulation.py
```

For a composed evaluation scene, use the integrated entry point instead:

```bash
source env.sh
python astribot_simulation_integrate.py --config config/experiments/evaluation/penholder.json
```

With no ROS environment already selected, `env.sh` loads the local `.venv`
activation generated by the uv installer, selecting Python 3.12 and Kit's Humble
runtime. A custom uv environment can still be selected by sourcing its
`activate-astribot.bash` directly. Existing explicitly selected ROS workspaces
continue to use their message overlay.

ROS 2 defaults to domain 197 and loopback-only communication. Another local
controller should independently select the same domain and compatible ROS
messages. Override `ROS_DOMAIN_ID` before sourcing when running multiple local
sessions. Set `ROS_LOCALHOST_ONLY=0` and provide the appropriate DDS configuration
for an explicitly networked session. Sourcing this environment creates no nodes
and starts no simulator.

The SDK is configured and run from its own repository and Python 3.10 environment;
these simulator entry points do not locate, install, or launch the SDK. Use separate
terminals so system Humble and Python 3.12 Kit libraries do not mix. For SDK
topic control, run either simulator in continuous mode, without
`--managed-evaluation`.

Add `--headless --no-cameras` for a state-only run. Configuration and dependency
checks can be run without starting the simulation:

```bash
python astribot_simulation.py --check-config
python astribot_simulation_integrate.py --check-config
python scripts/lite_install/check_isaaclab.py
```

### Isaac Lab 3.0 lite install

#### uv on the Astribot Humble container

From a fresh Bash shell on Ubuntu 22.04 x86_64 with GPU access, run:

```bash
bash scripts/lite_install/install_isaaclab_uv.sh
source .venv/activate-astribot.bash
python astribot_simulation_integrate.py --config config/experiments/evaluation/penholder.json --check-config
```

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first.
Use a writable checkout with access to the Astribot Git submodules and Git LFS assets.
The installer creates a Python 3.12 virtualenv, installs the common dependencies
from `pyproject.toml`, Isaac Lab 3.0.0, Isaac Sim 6.2.0.0 and CUDA 13.0 PyTorch
wheels. Camera previews use `opencv-python==4.14.0.94` with Qt GUI support.
The first Isaac Sim import prompts for NVIDIA’s license. It prepares
the USD assets and checks the installed versions, ROS serialization and camera
conversion. Use `IL_UV_ENV` to select a different virtualenv. To install the
Python and ROS packages before the asset submodules are available, run
`bash scripts/lite_install/install_isaaclab_uv.sh --env-only`.
The activation script works in Bash and Zsh. It sets `python`, `uv pip` and
`uv run` to the same environment. It sets `UV_NO_SYNC=1` for this wheel-based
installation so that `uv run` preserves the NVIDIA solver overrides.
When using the installed project Python directly, both simulation launcher scripts
load the project ROS environment before starting the backend if ROS is unset, or
if ROS 2 is selected and `cv_bridge` is missing. To use ROS from a Python REPL
or a different script, run `source .venv/activate-astribot.bash` in the shell.
Both entry points use the Kit viewport in human mode. Pass `--headless` to
render configured cameras offscreen, or combine it with `--no-cameras` for a
state-only run. The backend selects the renderer at startup. Robot and object
poses in Astribot configuration, placement records and evaluation observations
use `[x, y, z, qw, qx, qy, qz]`. The adapter converts to and from Isaac Lab
3.0's XYZW quaternion order when writing or reading simulator poses.

To update an existing uv installation, rerun the environment installer and
reload its activation script:

```bash
bash scripts/lite_install/install_isaaclab_uv.sh --env-only
source .venv/activate-astribot.bash
```

Both lite installers require a uv version supporting `uv pip install --excludes`.
They remove conflicting OpenCV wheels and exclude Isaac Sim's headless OpenCV
dependency so that only the selected GUI provider supplies `cv2`. The uv activation
script exports `UV_EXCLUDE` to preserve this selection for later
`uv pip install PACKAGE` commands. Installation checks verify GUI build support
without requiring a desktop, along with ROS image conversion.

With Isaac Lab 3.0.0 and Isaac Sim 6.2.0.0, `uv pip check` reports the intentionally
replaced `opencv-python-headless-noffmpeg` dependency as missing. It also reports
the existing `fsspec` and `urllib3` version conflicts: the Isaac Lab release
overrides require newer versions than the Isaac Sim wheels specify.

For automatic activation with direnv, enable its hook in your shell, then run
the following once from the repository root:

```bash
echo 'VIRTUAL_ENV_DISABLE_PROMPT=1 source .venv/activate-astribot.bash' > .envrc
direnv allow
```

Direnv restores the previous environment when you leave the repository.

The container supplies `/opt/astribot-kit-ros`, a native Python 3.12 Humble
overlay with `astribot_msgs`, `cv_bridge` and `tf_transformations`. The installer
copies this overlay into the virtualenv for use at runtime. On another
machine, provide an equivalent Kit overlay built from the same message
definitions via `IL_KIT_ROS_PREFIX`, or use the Conda installer below to build
the messages locally. The activation script loads the wheel’s Humble libraries
and defaults the project ROS domain to 197 with loopback-only discovery. Other
ROS nodes use their own environments and must select the same domain.

#### Conda with RoboStack Humble

Use an Ubuntu 22.04 x86_64 container with Conda and access to the Astribot
submodules. The simulator uses ROS 2 Humble built for Python 3.12 from
RoboStack. Other Humble nodes can use Ubuntu’s system Python 3.10 in their
own terminals. Check the host GPU and driver against the
[Isaac Sim 6.2 requirements](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html).

Open a fresh Bash shell with `docker exec -it astribot-dev bash --norc`.
Reserve `source /opt/ros/humble/setup.bash` for terminals running system ROS
nodes. From the Astribot repository root in the fresh shell, run:

```bash
bash scripts/lite_install/install_isaaclab.sh
```

The installer creates `astribot_simu_il3`, installs the CUDA 13.0 PyTorch
build and Humble’s `rclpy` and `cv_bridge`, then builds the Astribot messages
with the environment’s Python 3.12 interpreter. It pins Conda's
`py-opencv=4.13.0=qt6_*`, which supplies GUI support and matches RoboStack's
native `cv_bridge` dependency on `libopencv` 4.13. The installer restores this
binding after removing any old OpenCV wheels. The first Isaac Sim import
prompts for the NVIDIA license. For unattended installs,
set `OMNI_KIT_ACCEPT_EULA=YES` after accepting the terms.

In a fresh container shell opened the same way, run from the repository root:

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate astribot_simu_il3
# Conda activation also loads ROS 2 Humble.
export ASTRIBOT_MSGS_INSTALL="$CONDA_PREFIX/astribot_ros_humble/install"
source ./env.sh
echo "$ROS_DISTRO"
python -c 'from importlib.metadata import version; print(version("isaaclab"), version("isaacsim"))'
```

Use the activation path printed by the installer for a custom Conda location.
The expected output is `humble` followed by `3.0.0 6.2.0.0`. The installer follows the
published wheel procedure in the [Isaac Lab 3.0 installation guide](https://docs.nvidia.com/isaaclab/3.0/isaac-lab/installation).

To update an existing Conda installation with assets already prepared, rerun
`bash scripts/lite_install/install_isaaclab.sh --skip-system-deps --skip-submodules`
from a fresh shell. For later Python package additions in the activated Conda
environment, preserve the native OpenCV provider:

```bash
uv pip install --python "$CONDA_PREFIX/bin/python" \
  --excludes scripts/lite_install/isaaclab_conda_excludes.txt PACKAGE
```

### Option 1: Docker Installation

```bash
# Enter the Ubuntu 22.04 Docker container
docker exec -it <container_name> /bin/bash

# Clone the repository
git clone https://github.com/Astribot-Dev/astribot_simulation.git

# Navigate to the project directory
cd astribot_simulation

# Initialize and update all submodules recursively
git submodule update --init --recursive

# Batch pull LFS objects for all submodules
git submodule foreach git lfs pull

# Install all simulators (MuJoCo, Genesis, ManiSkill, IsaacLab)
bash scripts/install.sh
```

### Option 2: Host Machine Installation

```bash
# Clone the repository
git clone https://github.com/Astribot-Dev/astribot_simulation.git

# Navigate to the project directory
cd astribot_simulation

# Initialize and update all submodules recursively
git submodule update --init --recursive

# Batch pull LFS objects for all submodules
git submodule foreach git lfs pull

# (ROS1 only) Install Miniconda (Ubuntu 20.04)
bash scripts/depends/Miniconda3-py38_4.9.2-Linux-x86_64.sh

# Install dependencies
# Choose one of the following:

# Install only MuJoCo simulator
bash scripts/lite_install/install_mujoco.sh

# OR install all simulators (MuJoCo, Genesis, ManiSkill, IsaacLab)
bash scripts/install.sh
```

---

## Quick Start

### Launch Astribot Simulation:

```bash
# (ROS1 only) activate conda env
conda activate astribot_simu

# run simulation
source env.sh && python3 astribot_simulation.py
```

If you want to reset the robot state, press Backspace while the simulation is running.

### Replay a Parquet dataset and extract events

Placement analysis has capture, candidate extraction and identification stages.
`scripts/replay_extract_event.py` runs this workflow, with `--experiment` (alias
`--task-config`) selecting a modular experiment. Offline success evaluation has
a separate explicit entrypoint.
Placement experiments live under `config/placement_distribution/` and reference
`config/robots/`, `config/placement_distribution/candidates/` and
`config/placement_distribution/jev/`. They do not require
scene, evaluation task or success profiles. Dataset identity lives in `source`;
startup filtering lives in `candidates.selection`. Evaluation experiments are
separate under `config/experiments/evaluation/`. Schema 4 tasks own their instruction,
reset selection, ordered stages and `success` predicates in `config/tasks/`.
See [the placement architecture](docs/PLACEMENT_ARCHITECTURE.md) for configuration
composition, cache dependencies, result schemas and extension points.

Isaac Lab runs separately. Replay uses the existing SDK → ROS2 → Isaac Lab →
ROS2 feedback path. `--capture-only` records feedback without requiring CPU
extraction assets; `--resume` reuses matching completed captures. New experiments
declare world XY/yaw and geometry-based grounding through
`robot_placement`. Capture checks the separately launched simulator's actual
placement before replay; launch simulation with the same experiment. Robot TCP
and camera calibration remain local to the robot.

Launch the minimal replay environment from the same experiment:

```bash
python astribot_simulation.py \
  --experiment config/placement_distribution/press_cube.json --check-config
# Remove --check-config to launch; add --headless --no-cameras for state-only replay.
```

Replay/extraction no longer runs success evaluation automatically. The old
`--evaluate-only`, `--observations` and `--no-evaluate` placement options are removed;
use `python -m src.evaluation.placement` for explicit offline evaluation. This entry does
not implement policy rollout. Existing flat and modular v1/v2 input files remain
readable, but checked-in experiments use `schema_version: 3` and an explicit `kind`.
Legacy inputs preserve their original robot placement; only an explicit
`robot_placement` enables geometry-based grounding. Process historical captures
with their original configuration; new grounded declarations require matching
recorded runtime placement and cannot reinterpret an old capture.

For offline processing of existing captures:

```bash
python scripts/replay_extract_event.py /path/to/capture-batch \
  --extract-only --experiment config/placement_distribution/press_cube.json \
  --output /path/to/analysis/press_cube \
  --artifact-root /path/to/shared-artifacts --workers 2 --no-identify
```

`--resume-extraction` resumes matching episode checkpoints. `--incremental`
allows completed episodes in a partial batch; when used during replay it overlaps
CPU extraction with capture. Worker counts are bounded; keep them low when
sharing a machine with simulation. Use a new analysis directory after changing
candidate rules; compatible synchronization/FK caches remain reusable.

```bash
python scripts/replay_extract_event.py /path/to/analysis/press_cube \
  --identify-only --experiment config/placement_distribution/press_cube.json \
  --identify-workers 2
python -m src.evaluation.placement /path/to/analysis/press_cube \
  --experiment config/experiments/evaluation/press_cube.json
```

Identification uses original dataset videos and `DECISION_API_KEY` from the
environment. Frame/request caches and decision identities are separate: changing
timeout does not invalidate model results, and changing confidence thresholds
recomputes decisions from saved raw probabilities. Omit `--data-root` to reuse
verified archived frames without reopening the dataset; an explicit `--data-root`
always revalidates the requested source. `penholder.json` assigns the known object without a
model call. `cap_pen.json` remains `needs_annotation`. The `cap_pen` and `press_cube`
evaluation tasks have unconfigured success predicates (`unknown`); motion candidates
are not contact evidence.
`python -m src.evaluation.placement --observations /path/to/evidence.json` supplies explicit per-episode observations
to evaluation; its format is documented in the architecture guide.

The `penholder` evaluation task (also available as `table_penholder`) combines a white table, red pen and
yellow penholder with the shared S1 robot. Asset profiles under `config/assets/`
record source files, axis conversion, scale, collision and the tabletop frame.
Placement succeeds only when the pen satisfies `pen_inside_holder`: its tested
endpoint must be inside the holder bounds with the required axis alignment.
Lying across the rim no longer counts. Restart or reload the simulation
configuration before a new evaluation; historical results retain their original criteria.
Build the shared USD catalog once in Isaac Lab 3.0 with
`python -m src.sim_assets_tools.build_usd`. The builder reads the calibrated table
from the repository and the pen and holder from their configured source paths.
Eval uses the published files in `/home/zihengkang/assets/usd/`. The table measures 1.40 × 0.70 × 0.75 m.
Its tabletop center is 0.60 m in front of the robot base in the XY plane, with the
long edge along world Y. Validate the composition
without starting ROS or Isaac:

```bash
python astribot_simulation_integrate.py \
  --config config/experiments/evaluation/penholder.json --check-config
```

`astribot_simulation_integrate.py` is the evaluation entrypoint, copied from the
original launcher and adapted to evaluation JSON. It defaults to `penholder.json`
relative to the script, accepts `--experiment` as an alias for `--config`, and
loads the robot, scene assets and task through the shared configuration resolver.
In GUI mode it opens one resizable camera viewer: head on top, left and right
wrists below. Missing frames retain labeled slots. The default 1280 × 1080
combined image preserves sensor pixels and initially fits within a 900-pixel-high
window. Press `q` or close the viewer to stop previews. `--no-viewer` hides those
previews while retaining RGB rendering and ROS
publication; `--headless` opens no preview windows; `--no-cameras` disables the
camera sensors as well. Preview processes are stopped when the launcher exits.
The robot profile references `config/astribot_s1/simulation_isaaclab_param.yaml`,
which enables `head_rgbd` (1280 × 720), `left_wrist_rgbd` and `right_wrist_rgbd`
(640 × 360 each). Raw images use `/astribot_whole_body/camera/<name>/image_raw`.
The three link-relative camera poses are authored in
`astribot_descriptions/usd/astribot_s1_usd/astribot_s1.usda` and inherited by the
textured robot model. They use the penholder episode 3, frame 0 robot-image
alignment, with unchanged camera intrinsics. All experiments using this USD
inherit these poses; the head camera retains a visible alignment residual.
The original `astribot_simulation.py` also retains its YAML and experiment modes.
After activating the Isaac Lab environment and sourcing ROS and `env.sh`, launch:

```bash
python astribot_simulation_integrate.py --config config/experiments/evaluation/penholder.json
# Continuous headless run; stop with Ctrl+C:
python astribot_simulation_integrate.py --headless --no-cameras \
  --output-dir /tmp/astribot_integrate_check
```

By default, the integrated launcher runs continuously until the GUI is closed or Ctrl+C is
pressed. It has no `--max-steps` option and removes legacy configured step budgets
from its resolved runtime. `--output-dir` overrides the report directory. Runtime
and output changes are included in the resolved fingerprints.
`--check-config` validates asset files and geometry without starting ROS or Isaac.
The experiment's `runtime` section is optional and may be `{}`. Without runtime
overrides, simulation settings come from the robot's referenced configuration;
no separate runtime file is required.

The [wooden seal scene](config/experiments/evaluation/wooden_seal.yaml) reproduces
the initial layout of `real_eval-put_seal_back-pi05_sync-id` episode 0. The seal
starts on the left green pad. The task moves it to the blue pad and returns it
to its starting pad. For all ten recorded layouts, select
`simulation/wooden_seal_fixed_batch` in Atlas. The [batch manifest](config/experiments/evaluation/wooden_seal_fixed/pi05_sync-id/batch.json)
lists episodes 00–09 in recording order. Each reset restores all four pads and
the seal. Open the single scene with the standard evaluation launcher.

```bash
python astribot_simulation_integrate.py --config config/experiments/evaluation/wooden_seal.yaml
```

For a geometry-only catalog or an older build with static pads, build the
physics layers from those USD files once in the Isaac Lab environment.

```bash
for asset in green_mouse_pad blue_mouse_pad wooden_seal; do
  python -m src.sim_assets_tools.build_usd --config "config/assets/${asset}.json" \
    --geometry "$HOME/assets/usd/${asset}_geom.usd"
done
```

For a fixed, unfolded T-shirt centered on the table, with its collar pointing
to the robot's right (world −Y), use the YAML experiment:

```bash
python astribot_simulation_integrate.py \
  --config config/experiments/evaluation/fold_tshirt_fix.yaml
```

This preset keeps the garment at its original size, widens the table's short
side to 0.77 m, and places the garment's lowest point 4 mm above the tabletop.
Each reset restores the same flat pose. The original randomized `fold_tshirt`
experiment remains available. Add `--check-config` for CPU-only validation.

Both T-shirt experiments share `config/assets/fold_tshirt.json`. For grasp tuning,
`physics.cloth.rest_offset` is now 0.003 m (previously 0.0012 m), and
`contact_offset` is 0.006 m (previously 0.003 m). This increases the effective
collision thickness from approximately 2.4 mm to 6 mm; the rendered midsurface
keeps its original geometry. PhysX distinguishes the rest separation from the
distance at which contacts are generated; see the
[particle contact documentation](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/particles/particles.html).
Restart the simulation to apply changes. These trial settings still require a
dynamic grasp check; increasing collision thickness alone does not establish
successful pickup.

After restarting, managed T-shirt runs also record
`diagnostics.cloth_proximity.tshirt.left/right` in each `steps.jsonl` state.
`closing_axis_gap_m` measures the finger hulls' projected separation;
`between_fingers_candidates` counts particles in the expanded gap bounding box.
`rest_candidates` and `contact_candidates` count particles near each finger and
`both`, using cloth-only offset bands; rigid collider offsets are excluded.
These conservative geometric candidates can overcount at convex corners and do
not establish contact force or grasp success. `inside_hull_particles` counts
particles more than 0.1 mm inside a hull. Missing evidence is marked unavailable.
Older traces cannot reconstruct these counts from whole-garment bounds.

To run all ten fixed layouts with one Isaac process, select
`simulation/<task>_fixed_batch` in Atlas. Fixed recording batches select `pi05_sync-id/00.yaml` through
`09.yaml` in recording order. Choose **Start Simulation** and then **Start Eval** once.
Atlas advances the episodes and Simulation restores
the selected layout at step zero. Each layout keeps its own report directory.
The group summary is under `outputs/evaluation/<task>_fixed/batch/<model>_YYYYMMDD_HHMMSS_NNN/summary.json`.

For Atlas synchronous batches, launch with `--managed-evaluation` (ROS2/Isaac Lab).
Physics initially pauses; Atlas requests each complete 0.01 s step, resets each
episode, and owns batch scheduling. This mode requires explicit
`runtime.simulation: {"dt": 0.01, "frame_skip": 1}` and
`runtime.evaluation: {"episodes": 10, "max_steps": 3000, "seed": 0}` (the penholder
defaults, all batch values configurable). It retains the per-episode budget,
disables velocity prediction based on wall-clock FPS during Eval, and requires
the configured initial pose, an explicit success predicates list and all three RGB
cameras. An empty list leaves task evidence `unknown`; reaching the budget ends
the episode without declaring success.

The `item_classification`, `press_button` and `fold_tshirt` evaluation configs use
the same entrypoint. Initial poses may embed HDF5 command-frame provenance; launch
uses the saved joint values without reopening the original HDF5 file. Scene assets
use baked rigid, surface and volume USD layers. Newton also supports cables. Set
`runtime.simulation.physics_preset` to `newton` (default), `newton_vbd`, `newton_agipc` (triangular cloth),
or `newton_stiffgipc` (one S1, one profiled cloth and a fixed tabletop). Cloth resets can
sample named tabletop regions, hold a central patch, then release and settle before
returning managed step zero. `runtime.simulation.physics_substeps` subdivides each
control period without changing Atlas's 0.01 s step or charging reset settling to
the policy budget. See [Eval scene support](docs/EVAL_SCENE_SUPPORT.md).

The [fixed towel batches](config/experiments/evaluation/flatten_towel_fixed) share ten
recorded resets and a 12,000-step budget. Choose `pi05_sync-id` for `newton`,
`pi05_sync-id_newton_vbd` for `newton_vbd` or `pi05_sync-id_stiffgipc` for `newton_stiffgipc`.
With `newton` or `newton_vbd`, managed evaluation supports four parallel environments (`num_envs=4`).
Both `newton_stiffgipc` and `newton_agipc` require a single environment. StiffGIPC uses the CUDA 12 native
library path documented above. Its dry material profile ships in the USD catalog.

To reproduce the hold and two-gripper measurements with the Stage 1 camera calibration,
run from the repository root in the activated Isaac environment on an isolated ROS domain.

```bash
export CUDA_VISIBLE_DEVICES=0 ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=175
samples=$(mktemp -d)
(
  set -e
  for engine in newton newton_vbd newton_stiffgipc; do
    python -m scripts.flatten_towel_benchmark.hold "$engine" "$samples"
    python -m scripts.flatten_towel_benchmark.grasp "$engine" "$samples"
  done
  python -m scripts.flatten_towel_benchmark.report "$samples"
)
```

The [benchmark JSON](outputs/flatten_towel_engines/stage2_hold_benchmark.json) records
nodal drift, jitter, intersections, tabletop clearance, camera silhouette overlap and timing.
The [comparison sheet](outputs/flatten_towel_engines/stage2_hold_comparison.jpg) overlays
the measured final meshes on their reset outlines.

For the 55 s ep00 comparison, stage the episode HDF5 in a container-visible directory.
In `astribot-dev`, run the extractor and the managed trials from the repository root.
Each trial requires a new output directory and an unused loopback ROS domain.

```bash
export CUDA_VISIBLE_DEVICES=0 ROS_LOCALHOST_ONLY=1 REPLAY_TIMEOUT_S=10800 REPLAY_RPC_TIMEOUT_S=300
root=outputs/flatten_towel_replay
python -m scripts.joint_align.real_eval_inputs "$root/_staging_hdf5" "$root" towel 0 --seconds 55 --head-video
domain=176
for engine in newton newton_vbd newton_stiffgipc; do
  bash scripts/joint_align/run_real_eval_trial.sh "$root/towel00" baseline "$root/$engine" "$domain" 5500 5500 "$engine" || break
  domain=$((domain + 1))
done
```

The client sends each 100 Hz setpoint through Atlas SDK simulation capture and the
managed ROS2 service. The recorder samples steps 0, 3 and 7 of every ten steps.
After extraction, remove the staged copy. From the repository root on a machine with
OpenCV, SciPy, PyYAML and FFmpeg with libx264, run `python3 -m scripts.flatten_towel_benchmark.overlay`.
It checks the received commands and returned joint states against the simulator trace
and uses the Stage 1 tabletop measurements in `outputs/flatten_towel_align`.
For a tuning run, pass the trial directory relative to the replay root with
`--newton`, `--newton-vbd` or `--newton-stiffgipc`. Use
`--catalog /home/zihengkang/assets/usd/manifest.json` to verify the published
layers against the hashes captured during replay.

Managed Eval renders the RGB cameras only for reset/model-observation snapshots.
Intermediate physics steps use `render=False`; camera render products remain disabled
while waiting for inference or pumping GUI events. Each snapshot publishes the same
encoded JPEG bytes on the SDK camera topics for the Atlas Console, without a second
render or JPEG encoding. Replay retains its normal live camera path. GUI viewports
are suspended between snapshots; use headless mode when no Isaac window is needed.
Use `--managed-evaluation --check-config` for CPU validation before launch.
Reports are saved immediately under the output root in a directory named
`<model>_YYYYMMDD_HHMMSS_NNN`, with `episode-000001.json`, `episode-000001/{head,left_wrist,right_wrist}.mp4`, etc., and `summary.json`.
Replay acquires an explicit mutually exclusive lease before using the ordinary
ROS command path. See [managed evaluation protocol](docs/MANAGED_EVALUATION.md).

Tasks can declare `initial_pose` with `joint_targets_rad` (part names to joint
angle lists) and `gripper_percent` (`left`/`right`, 0–100). These targets override
the robot profile's initial joints and are restored together with the control
targets on reset. This requires an experiment `robot_placement`, which continues
to determine the fixed base placement. The penholder task already stores the
measured joint state from frame 0 of `penholder_merged_clean/episode_000003.parquet`,
including source path and SHA-256; the dataset need not remain mounted to use
the stored pose. Startup prints the pose, and the Isaac robot starts in it.

To override a task pose from another LeRobot episode (requires PyArrow and the
dataset's `meta/info.json` with joint names):

```bash
python astribot_simulation_integrate.py \
  --initial-pose-parquet /path/to/dataset/data/chunk-000/episode_000000.parquet \
  --initial-pose-frame 0
```

The frame is selected by `frame_index` from `joints_dict.joints_position_state`,
not from control commands. Angular states use radians and grippers use percent;
recorded chassis values are not applied to the fixed base. Add `--check-config`
to inspect the imported pose without starting the simulator.

The instruction is “拿起笔放进笔筒”. Creation and reset use `type: empirical` to draw
one recorded pen/holder XY pair from the 310 rows stored as
`placement.reset_xy_samples` in `config/scenes/penholder.json`. Pen rows come from
grasp candidates and holder rows from release candidates in the same episode.
This preserves observed spatial density and pairing. Each object's
`reset_xy_bounds` remains its calibrated envelope. Pairs that violate support or
the 2 cm separation rule are redrawn together. Recorded Z is discarded: each
object's geometry rests 1 mm above the simulated tabletop. The pen stays flat
with its cap-facing direction (asset-local -Z) centered on robot forward
(world +X in this scene), and draws a yaw offset from
`placement.reset_yaw_range_degrees: [-30, 30]` about the tabletop normal on each
creation/reset. The base quaternion `[0.5, -0.5, 0.5, 0.5]` accounts for the
table's +90° world yaw. Adjust this range in the scene JSON to change the swing,
or remove it to retain the configured forward orientation.
The holder keeps its configured orientation. Support and separation checks use
the rotated geometry; infeasible position/heading combinations are redrawn.
`reset(seed=...)` is reproducible; runtime needs no dataset files.

For the ten fixed layouts fitted to the synchronized Real Eval recordings, see
[the fixed penholder configs](config/experiments/evaluation/penholder_fixed/README.md).
Each config fixes the pen/holder poses on creation and reset, including the pen
heading, and can be selected with the integrated launcher's `--config` option.

The red marker's asset profile (`config/assets/red_markpen.json`) calibrates the
source GLB to the measured 15 cm length along local Z and the user-requested
1.526 cm maximum diameter in X/Y, using separate axial and radial scales. The original
`/home/zihengkang/assets/red_markpen.glb` is unchanged. Rebuild the asset and restart the simulation after changing its size.
The measured stages run in order: `pick_pen` checks that the pen body origin is at
least 8 cm above the tabletop; `place_pen` checks that its lower endpoint lies in
the holder's moving interior region and the pen's +Z axis has dot product ≥ 0.8
with the holder's +Z axis. These are geometric criteria, without a contact,
gripper-release or stability claim. Stage evidence is retained until reset.
On exit, it writes `outputs/evaluation/penholder/evaluation.json`.
It does not provide a movement policy. Missing measured evidence remains `unknown`.
The holder asset's `material` override uses `metallic: 0` and `roughness: 0.55`
for a nonmetallic ceramic appearance with broad highlights, preserving the source
colors and decoration. Restart the simulation to apply material configuration changes.

Tabletop evaluation scenes share the photo-matched bench. The white panel has
a glossy finish, silver perimeter rails and a slotted front edge. Black curtains
surround the rear and both sides. A narrow overhead strip produces the central
reflection and a broad fill illuminates the hands and objects. The fixture
follows the static table's pose and scale, including task-specific size overrides.
Its geometry is visual only. The table asset supplies the contact surface.
See [evaluation scene settings](docs/EVAL_SCENE_SUPPORT.md#evaluation-bench)
for dimensions, lighting controls and camera synchronization.

The table is centered at world X = 0.60 m to clear the torso in the stored initial
pose. Moving it back to X = 0.50 m overlaps the torso and pushes the robot away
from that pose on the first physics update.
Schema 5 `placement.json` is a manifest referencing shared immutable episode
shards, event snapshots and robot geometry. New extraction does not duplicate a
complete JSON/Parquet bundle or a robot GLB for every task. Web publication
registers a manifest in `.placement-catalog.json`; it does not copy result files
into `public/data`. `--no-web-publish` disables registration. Existing schema 1–4
bundles and legacy `public/data/<task>/placement.json` + `robot.glb` pairs remain
readable and are not rewritten or removed automatically.

Run `npm run build` after frontend code changes, then use Vite dev/preview. Its
read-only routes serve the registered artifact closure. The page checks the task
catalog every five seconds, reuses unchanged model resources and fetches full
robot snapshots only when selecting events. A generic server serving only
`dist` does not provide these runtime routes. Keep the referenced artifact store
available; recognition screenshots and raw responses remain local audit data.

Replay opens camera viewers by default. When simulator cameras are disabled,
add `--no-viewer`; these separate processes do not share CLI options. Neither
candidate extraction nor source-video identification requires simulator images.
CPU stages use the current Python or `--extract-python`. `--dry-run` validates
without replay or artifact writes (an explicit `--report` still writes its report).
Use `python scripts/replay_extract_event.py --help` for all options.

### Switch to Other Simulators

To switch simulators or robot setups, modify the YAML file path in `astribot_simulation.py` (line 16):

```python
from src.astribot_envs.astribot_envs_factory import AstribotEnvsFactory

def main(robot_type):
    # Load param from yaml, create a simulation env using the Factory Pattern
    astribot_yaml_file = f'config/astribot_s1/simulation_mujoco_param.yaml'
    astribot_envs_factory = AstribotEnvsFactory()
    astribot_data = AstribotEnvsFactory.load_yaml_file(astribot_yaml_file)
    astribot_simulation_thread = astribot_envs_factory.create_simulation_env(astribot_data)
```

---

## Architecture

To achieve high modularity and support multiple simulation backends, `astribot_simulation` is designed with a factory-pattern architecture.

### Class Diagram
<p align="center">
  <img src="docs/class_diagram.png" alt="Astribot Simulation Class Diagram" width="900">
</p>

### Design Highlights
*   **Unified API**: All simulation environments (MuJoCo, Genesis, Isaac Lab, ManiSkill) inherit from `AstribotBaseEnv`, which is compatible with `gym.Env`.
*   **Factory Pattern**: Users can switch between different simulators by simply changing the `simulator_type` in the configuration via `AstribotEnvsFactory`.
*   **Sim-to-Real Bridge**: The `MultiRobotRosInterface` ensures that the internal simulation states are perfectly aligned with ROS messages, facilitating seamless deployment to real hardware.

---

## YAML Configuration Files

The `config/` folder contains YAML files for each robot variant (`astribot_s0`, `astribot_s1`, `astribot_t1`). Each file defines a combination of **simulator backend**, **robot variant**, and **hardware configuration**:

| YAML File (under `config/astribot_s1/`) | Description |
|-----------|-------------|
| `simulation_mujoco_param.yaml` | MuJoCo backend with default configuration. |
| `simulation_mujoco_param_chassis_fixed.yaml` | MuJoCo backend with fixed chassis. |
| `simulation_mujoco_param_with_camera.yaml` | MuJoCo backend with three-camera setup. |
| `simulation_mujoco_param_with_hand.yaml` | MuJoCo backend with BrainCo hand. |
| `simulation_genesis_param_chassis_fixed.yaml` | Genesis backend with fixed chassis. |
| `simulation_maniskill_param_chassis_fixed.yaml` | ManiSkill backend with fixed chassis. |
| `simulation_isaaclab_param.yaml` | Isaac Lab backend. |

The S1 Isaac Lab YAML and shared [robot profile](config/robots/astribot_s1.json)
use the v4 joint-response parameters: independent PD gains for both arms, all
four torso joints, the head and both grippers, plus simulation-time command
filters with zero velocity lookahead. GPU physics runs at 100 Hz (`dt: 0.01`,
`frame_skip: 1`, `physics_substeps: 1`, `decimation: 1`). Filter time constants
remain in seconds. The original v4 calibration used 250 Hz; those results do
not establish alignment or wall-clock throughput at 100 Hz.

**Tip:**
To switch simulators or robot setups, modify the `astribot_yaml_file` variable in `astribot_simulation.py` to point to the desired YAML file. No code change is needed beyond this.

---

## System Requirements

For the Python 3.12 Isaac environment, see [Isaac Lab 3.0 lite install](#isaac-lab-30-lite-install).
The following specifications apply to the existing Python 3.10 installation.

- **Operating System:** Ubuntu 20.04 LTS / Ubuntu 22.04 LTS
- **Middleware:** ROS Noetic (for 20.04) / ROS2 Humble (for 22.04)
- **Python Version:** Python == 3.10 (use Conda environment)

| Hardware / Software | Recommended Specifications            |
| ------------------ | ----------------------------------- |
| CPU                | Intel i5-14600F or higher           |
| GPU                | NVIDIA RTX 2080 Ti or higher        |
| GPU Driver         | NVIDIA driver >= 535                 |
| CUDA               | CUDA >= 12.0                         |
| Python             | Python == 3.10 (Conda recommended)   |

> **Note:** For GPU-accelerated simulation, ensure the above hardware and driver requirements are met.

---

## Joint Space Command

If you want to directly control the joints, note: The robot exposes joint-space command topic (e.g., `/astribot_arm_left/joint_space_command`) for controlling the arm. The interpretation of the command depends on the control mode:

| Control Mode | Command Dimension | Meaning | Notes |
|--------------|-----------------|--------|-------|
| Position / Velocity Control | 7-14 | Values 7-14:<br>**First 7 values**: target joint **positions**<br>**Last 7 values**: target joint **velocities** | Includes **velocity compensation** and **gravity compensation** for smoother motion |
| Force Control | 7 | Each value represents the **torque/force** applied to the corresponding joint | Note: This mode does **not guarantee sim-to-real accuracy**, mainly for simulation purposes |

**Tip:**
If using **Astribot SDK**, you generally do **not** need to worry about these details — refer to the Astribot SDK documentation for more information. When using joint-space commands, ensure the control mode matches the command dimension to avoid unexpected behavior.

Gripper position commands and feedback use the SDK/dataset **0–100 scale**,
not radians or a normalized 0–1 value. In Isaac Lab, the compensated command is
clamped to this range and mapped to the model's 0–0.93 rad travel (negative for
L1/L2/R11, positive for R1/R2/L11). Thus an L1 command of 50 produces −0.465 rad
and reads back as 50. Velocity and acceleration feedback use scale units/s and
scale units/s² with the same direction conversion. Feedback is not clipped, so
small physical excursions beyond the commanded range remain visible.

---

## Sensors

The robot supports cameras on hands and head. After loading the correct YAML configuration, you can receive image data on the corresponding ROS topics:

- **Raw color image**: `/<robot_name>/camera/<camera_name>/image_raw`
- **Depth image**: `/<robot_name>/camera/<camera_name>/depth`
- **Point cloud (in camera frame)**: `/<robot_name>/camera/<camera_name>/point_cloud`

| Backend     | RGB | Depth | Point Cloud | Force/Torque | IMU |
|-------------|-----|-------|-------------|--------------|-----|
| **MuJoCo**   | Yes | Yes | Yes | Yes | Yes |
| **ManiSkill** | Yes | No | No | No | No |
| **Genesis**   | No | No | No | No | No |

**Tip:**
 - To enable sensors in **MuJoCo**, use: `simulation_mujoco_param_with_camera.yaml`
 - To enable sensors in **ManiSkill**, use: `simulation_maniskill_param_chassis_fixed.yaml`

---

## Scripts

| Script | Purpose |
|--------|---------|
| `scripts/install.sh` | Full environment setup |
| `scripts/build.sh` | Build `astribot_msgs` for ROS1 or ROS2 |
| `scripts/depends/Miniconda3-py38_4.9.2-Linux-x86_64.sh` | Install Miniconda |
| `scripts/lite_install/install_mujoco.sh` | MuJoCo-only install |
| `scripts/bugfix/fix_GLIBCXX_3.4.30_bug.sh` | Patch for GLIBCXX bug |
| `scripts/bugfix/fix_LIBFFI_BASE_7.0_bug.sh` | Patch for libffi bug |

---

## Documentation

- Environment wrappers: [`src/astribot_envs/`](src/astribot_envs/)
- Config examples: [`config/astribot_s1/`](config/astribot_s1/)
- Utilities: [`src/simu_utils/`](src/simu_utils/)

---

## Contributing

Contributions are welcome!
If you'd like to add support for new simulators or robots, please contact me at [tonywang@astribot.com].

---

## License

[BSD 3-Clause License](LICENSE)

---

## Acknowledgements

Built on top of:
- [MuJoCo](https://mujoco.org/)
- [Genesis](https://genesis-world.readthedocs.io/en/latest/)
- [ManiSkill](https://maniskill.ai/)
- [Isaac Lab](https://developer.nvidia.com/isaac/lab)
