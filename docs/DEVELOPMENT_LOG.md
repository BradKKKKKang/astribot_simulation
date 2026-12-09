# 开发日志

本日志供agent记录工作内容。最新改动放在文档最前面。

## 2026-12-04 — Interactive scene control at managed boundaries

Added the six single-environment Studio RPCs, measured scene snapshots, subscriber-gated ROS2 scene state, and SDK camera previews. Paused edits invalidate the image cache. Interactive episode resets preserve the run and episode identity and start a fresh step-zero boundary. Robot-only reset preserves cloth nodes, cable segments, and articulated object joints through the camera propagation tick. The scene builder retains support geometry for tasks with no reset, and the web catalog updater repairs outdated public symlinks with rollback.

Host CPU verification covered the managed protocol, native-state access with tensor doubles, geometry placement, the original managed and wave suites, and catalog rollback. The combined regression run had 238 passes and two failures. The rotated penholder predicate and the initial-pose gripper calibration expectation also failed with the previous scene builder. A real wooden-seal fixed-layout configuration retained the same resolved-sections fingerprint after composition and supported seeded surface placement. Live ROS2 and RTX execution in `astribot-dev` was unavailable because the host sandbox denied Docker socket access.

## 2026-11-27 — Deploy `m8_jaw496` StiffGIPC acceleration and MJWarp robot CUDA graph

Deployed the validated `m8_jaw496` StiffGIPC solver settings (preserving the original 496-vertex jaw collision meshes to avoid low-friction/heavy/offset grasp drops) and per-entry CUDA graph capture for the 4-substep MJWarp robot entry inside the StiffGIPC towel coupler.

- Updated `config/assets/navy_towel.json` (`deformable.stiffgipc.dry`) and `src/simulation_config/deformable_geometry.py` (`validate_stiffgipc_profile`) with the 7 `m8` solver parameters: `newton_velocity_tol=0.03`, `energy_rel_tol=1e-6`, `semi_implicit_enabled=True`, `semi_implicit_min_iter=6`, `semi_implicit_beta_tol=0.002`, `friction_anchor=False`, and `absolute_epsv=0.0005`.
- Updated `scripts/white_cloth_shake/stiffgipc_material.py` with `configure_native_runtime()` (`os.environ.setdefault` for `STIFF_MAS_FUSE=1` and `STIFF_PCG_CHECK_K=16`) and forwarded all `m8` fields in `native_material()`.
- Updated `scripts/white_cloth_shake/stiffgipc.py` (`StiffTowel`, `NewtonStiffTowelCouplerManager`, `_StiffTowelCoupledProxy`), `scripts/white_cloth_shake/simulate.py`, and `scripts/white_cloth_shake/stiffgipc_study.py` to call `configure_native_runtime()`, add jaw-collider–tabletop collision exclusions (keeping 496-vertex jaws intact), capture the 4-substep MJWarp `robot` entry in a per-entry CUDA graph via `NewtonQueries.capture_graph(..., relaxed=True)`, and record `stiffgipc.robot_cuda_graph_captured` in `status.json`.
- Updated tests (`tests/unit/test_stiffgipc_robustness.py`, `tests/integration/test_stiffgipc_towel.py`) and docs (`README.md`, `docs/STIFFGIPC_TOWEL.md`).
- Verification in `astribot-dev` (`.venv/bin/python`, CPython 3.12, RTX 4090):
  - CPU unit tests passed for `test_stiffgipc_robustness.py`, `test_white_cloth_shake.py`, and `test_scene_assets.py` (107 passed across the run; 2 pre-existing unrelated failures in `test_cloth_scene.py` on `_apply_gripper_position_limits`).
  - GPU integration tests `tests/integration/test_stiffgipc_towel.py -k "not candidate_campaign"` passed 6/6 in 3.87 s (`[pcg-device-loop] self-tail graph active (K=16)` verified).
  - 25-step Isaac Lab eager vs CUDA-graph comparison verified `MAX_POS_DIFF_M = 0.0`, `MAX_QUAT_DIFF = 0.0`, and steady-state non-native step time reduced from `58.84 ms` to `4.56 ms` (12.9× faster).
  - Full 1,191-step Isaac Lab integrated `stiffgipc shake` (GPU 0, `metrics_interval=1`, `--capture`, apples-to-apples pre-`d9cdf22` actuator gains): `control_loop_wall_s` dropped from `553.12 s` to `99.51 s` (5.56×), native solve from `502.61 s` to `90.74 s` (5.54×, 26,673 → 5,667 Newton iters, `cap_hits=0`), non-native overhead from `50.50 s` to `8.77 s` (5.76×, `robot_cuda_graph_captured=true`), all task gates passed (`shake_max_slip_m=0.127 mm`), and fingertip trajectory matched `outputs/navy_towel_stiffgipc` to `0.000 mm` max delta.
  - 10-draw `p0.6_c0.3_t0.3` robustness campaign (`outputs/navy_towel_m8_campaign`): 10/10 task pass, 9/10 zero cap hits (improved from baseline 8/10; all 6 draws at asset `pcg_tol=1e-5` had 0 cap hits; draw 05 at 192 g / `pcg_tol=1e-4` hit cap once at step 387), wall time `80.6–126.6 s` (mean `94.1 s` vs baseline `585.0 s`, 6.22× faster).
  - Noted pre-existing `d9cdf22` discrepancy: `config/astribot_s1/simulation_isaaclab_param.yaml` lowered `torso_joint_1/3` and `gripper_right_control` stiffness (`2400` / `150`, `effort_limit=6`) with `gravity_compensation_scale` and `parallel_linkage`, which isolated `scripts/white_cloth_shake/trajectory.py:robot_config()` does not apply (causing ~10 mm arm sag into the tabletop on `white_cloth_shake`).

## 2026-11-25 — Rename `hit_the_block_fixed` configs to `hammer_under_box_fixed`

Renamed the covered-hammer fixed-layout configuration set from `hit_the_block_fixed` to `hammer_under_box_fixed` to align with Atlas (`configs/simulation/hammer_under_box_fixed_batch*.yaml`).

- Renamed `config/scenes/hit_the_block_fixed.yaml`, `config/tasks/hit_the_block_fixed.yaml`, and `config/experiments/evaluation/hit_the_block_fixed/` (10 episode YAMLs `00.yaml`–`09.yaml`, `batch.json`, and `review/annotations.json`) to `hammer_under_box_fixed*`, updating scene/batch/episode `name`, `scene.ref`, `task.ref`, and `output.root` while keeping `task.overrides.name` (`hammer_under_box_hit_cuboid`), poses, and hammer scale (`0.160`) unchanged.
- Updated `tests/unit/test_fixed_layout_batch.py`, `tests/unit/test_real_eval_fixed_layouts.py`, and `docs/EVAL_SCENE_SUPPORT.md`; left historical `docs/DEVELOPMENT_LOG.md` entries and existing `outputs/evaluation/hit_the_block_fixed/` untouched.
- Verification in `astribot-dev` (`.venv/bin/python`, CPython 3.12): `--check-config --managed-evaluation` passed for `batch.json` (1-env and `--num-envs 4`) and all 10 episode YAMLs; `pytest` passed for `test_fixed_layout_batch.py -k hammer_under_box` (1/1) and `test_real_eval_fixed_layouts.py -k hammer_under_box` (1/1). Full `test_fixed_layout_batch.py` retains the 2 pre-existing `wooden_seal_fixed`/`cap_pen_fixed` budget mismatches from existing staged WIP changes; no GPU simulation, ROS control, or git commit was executed to avoid touching the existing staged index.

## 2026-11-24 — Refresh three fixed Real Eval layouts

Penholder, item classification and press button now each have ten YAML members in recording order and a sibling-style batch manifest under `pi05_sync-id/`. All 30 reset head frames matched the recorded RGB24 digests. The shared table, fixed S1 base and recorded initial poses are referenced from YAML. Penholder retains the lift and insertion predicates. Press button retains its episode 07 head correction.

Isolated Isaac Lab PhysX resets restored all 30 layouts, joint targets and first head/wrist observations. At 1280 × 720 the median distance between rendered and recorded colored button centers was 1.0 px (maximum 1.6 px across 30 caps). The steamer and plate contour centers were within 2.1 px across the ten classification layouts. Occluded object locations use registered later views. These measurements cover initial placement. The model policy was not run.

## 2026-11-23 Match the tabletop evaluation station to head-camera references

Rigid and cloth tabletop evaluations share a table-mounted visual fixture. Its
rails, posts, curtains and lights follow each support's fitted footprint and
pose. The put-block-back fit uses the median of ten recorded table outlines
and the existing pose-2 camera calibration. At 1280 × 720 the RMS distance
from projected to annotated panel corners fell from 86.7 to 9.0 pixels.
Rigid tasks use the synchronized S1 profile for single and batch resets.
The towel uses Fabric and settles before its first downward-facing observation.

In the cropped button-07 camera view, median sRGB in the same unobstructed
panel patch was (186, 191, 192) in the photo, (176, 178, 177) in the old
station and (187, 193, 194) in the updated station. The rear cloth patch was
(14, 14, 14), (0, 0, 0) and (13, 14, 16), respectively. The new strip has an
8-pixel median bright core versus 10 pixels in the photo at 907-pixel image
width, using a threshold of 243 in every channel.

All 84 bench configurations resolved, including 70 fixed layouts and their
seven batches. The focused CPU tests passed 161 cases and skipped three
optional dependency cases. Isaac Lab and PhysX rendered head and both wrist
views for button 07, dish layout 00 and the unfolded towel on a localhost-only
ROS domain. Local comparison images are under
`outputs/evaluation/bench_alignment_20261123/`.

## 2026-11-23 Assign recorded starting poses to the four fixed YAML task sets

Cap pen and hit the block use recorded pose 1. Swap food v2 and put block back inherit recorded pose 2 from the shared selector. The managed CLI configuration check passed for all forty synchronized episodes. The source digests, torso, arms, head and gripper commands were checked against frame 0 of the selected HDF5 files. All nine fixed-layout CPU regression cases passed. [Configuration details](EVAL_SCENE_SUPPORT.md#fixed-layouts-from-real-eval)

## 2026-11-23 Select the initial robot pose independently of the fixed object layouts

Moved the four synchronized YAML scene and task definitions into `config/scenes/` and `config/tasks/`. Removed the estimated joint targets from the tasks and the per-episode head overrides. The forty experiments reference a shared S1 base placement. The joint pose selector starts empty. A task can select either of the two recorded S1 poses directly or inherit the common choice. Each preset stores the SDK joint and gripper commands from frame 0 of its source HDF5 file. [Pose selection](EVAL_SCENE_SUPPORT.md#fixed-layouts-from-real-eval)

Compared the forty resolved configurations with their pre-migration equivalents after excluding the intentionally changed task joint pose. All forty matched. Both presets were checked against their HDF5 command data and exercised through managed configuration validation for all forty layouts. The independent per-task selection was also verified. The focused placement, initial-pose and fixed-batch CPU suites passed 31 tests. This migration was verified at the configuration and CLI boundary.

## 2026-11-23 Synchronized fixed placements and the covered hammer task

The seven fixed task sets each retain the ten placements from their Real Eval `pi05_sync-id` series. Removed 36 `pi05-id` configs from cap pen, swap food v2 and put block back. The ten photo-numbered configs in each of penholder, press button and item classification were matched to the synchronized recordings in order. Their annotations now identify the source episode and decoded head-frame digest. The first classification layout was checked by projecting its seven model centers onto the recording.

Added ten hit-the-block layouts from `hammer_under_box_hit_cuboid`. The operator's initial reveal located the hammer under the left cover for episodes 0–4 and the right cover for 5–9. Two published geometry assets gained physical layers. An open-bottom derivative of the white box gives the hammer room under the cover. [Placement and recording details](EVAL_SCENE_SUPPORT.md#fixed-layouts-from-real-eval)

All 13 focused CPU cases passed across the placement and fixed-batch suites, including configuration checks for all 70 single layouts. In Isaac Lab with PhysX and ROS 2 loopback, all ten hammer resets produced three RGB views. Objects settled within 5.5 mm of their initial centers over 35 hold steps at 0.01 s. Lifting the two covers for inspection left the hammer on the table in every layout. Its displacement on the next step was below 0.06 mm. These checks cover the initial scene and object contact. Task success remains unscored.

## 2026-11-23 Fixed layouts for cap pen, swap food v2 and put block back

The two Real Eval recording series yielded 21 pen layouts, 24 food layouts and 21 block layouts. Each experiment resolves a single fixed reset. The per-task annotations identify the source episode and store the image landmarks used for the table and props. The tabletop footprint and initial robot posture were estimated from the recordings. Eight new asset profiles build movable physics layers around the existing catalog geometry.

All 66 configurations passed managed evaluation configuration validation. The three focused CPU regression cases passed. In Isaac Lab with PhysX and ROS 2 loopback, every reset reproduced the configured object centers and produced head and both wrist RGB images before the first physics step. While holding the initial joint targets for 35 steps at 0.01 s, the largest observed object center displacement was 2.7 mm for cap pen, 3.3 mm for swap food and 2.6 mm for put block back. Policy success and real hardware execution were outside this placement check. [Configuration and source mapping](EVAL_SCENE_SUPPORT.md#fixed-layouts-from-real-eval)

## 2026-11-21: Decouple simulator and SDK startup

- Supersedes the preceding runtime-wrapper design at the user's request. Removed the newly added `run_robot.sh`, `sdk_simulation.py`, SDK installer/requirements, and wrapper-specific tests from this repository. The simulator's existing Python entry points retain their responsibilities. No new launch shell or SDK example wrapper replaces them.
- `source env.sh` in a fresh Bash/Zsh shell now selects the local uv simulator environment when no ROS environment is selected; explicit ROS/message environments still work. ROS 2 defaults to domain 197 and loopback, with normal ROS environment overrides. ROS 1 keeps its previous domain default. The simulator environment only references simulator-owned resources.
- SDK-owned setup lives in the SDK repository: its `env.sh` activates its own Python 3.10 `.venv` and sources portable local Humble overlays. `source env.sh simulation` selects the SDK's own loopback profile and domain 197; plain source retains hardware mode/default domain 25. SDK requirements and native libraries reside there. The old simulation-side `.venv-sdk` was removed after the independent environment passed import checks. Existing `examples/101-get_joint_states.py` and `examples/105-set_joint_position_direct.py` need no wrapper or simulator Python imports.
- Validation: 4 focused Bash/Zsh environment tests passed, including preservation of an explicitly selected ROS workspace/domain/network. Both shells successfully sourced each real repository's environment; SDK native/example imports and serialization passed, and a Python 3.10 SDK command serialized to CDR decoded correctly under the simulator's Python 3.12 messages. Both original simulator entry points passed `--check-config`. This change started no ROS nodes, simulator, or robot actions; previous dynamic evidence remains recorded below and was not rerun.
- Updated both repositories' user instructions. Existing staged changes were preserved; no commit was created, as requested.

## 2026-11-21: SDK to ROS 2 to Isaac Lab runtime

- Added `scripts/run_robot.sh` with independent `sim`, `sdk`, `sdk-python`, `check-sdk`, and `check-sim` entry points. Paths derive from the checkout, with explicit overrides. The current simulator remains in Python 3.12 / Isaac Lab 3.0.0 / Isaac Sim 6.2.0.0; the SDK uses a separate Python 3.10 runtime and its existing local Humble overlays. The launcher removes inherited Python/ROS paths, selects domain 197 by default, and applies UDP loopback-only DDS configuration instead of the SDK's hardware environment script.
- Added a local SDK runtime installer and dependency list. SDK dependencies and extracted Ubuntu native libraries live in ignored `.venv-sdk`; simulator packages and system packages are unchanged. The container administrator created the native SDK's required writable log directories under `/opt/astribot_ros`. Import checks now report actionable errors before the native logger can abort. SDK source and robot assets were not modified.
- Added `sdk_simulation.py`: `state` obtains measured SDK joint feedback; `hold` forwards that measured pose through `set_joints_position` with direct control, WBC disabled, and original radian/gripper-percent units. Preflight reuses the existing simulation feedback contract, checks simulation mode, and refuses discovered managed evaluation or an existing SDK controller. ROS service waiting uses an executor tied to its own context. The built-in SDK command has a process-level timeout and closes its subscriptions, controller, middleware, executor, and spin thread.
- Static/mock validation: shell syntax and help, Python syntax, whitespace checks, and 8 focused tests passed. Cases cover invalid/overflowing domain values, direct invocation without the project loopback profile, managed/busy controller rejection, scoped ROS executor cleanup, and measured-pose forwarding without unit conversion. SDK native imports and ROS message serialization passed in Python 3.10; simulator dependency checks and robot `--check-config` passed in Python 3.12.
- Isolated connection check (2026-11-20): confirmed domain 197 had no other nodes, started the current robot headless with cameras disabled, and held the measured pose for one second through the actual SDK. Each of the six controlled parts had 97 matching ROS commands and subsequent valid simulation feedback. SDK and simulator both exited with code 0, without a forced stop. Logs: `/tmp/astribot-sdk-runtime-vlo3dbxr/{result.json,sdk.log,simulation.log}`. The earlier preflight attempt failed before SDK command dispatch because it used the default executor with a scoped context; the explicit-context executor fix was checked by both mock coverage and this successful run.
- Scope: this validates runtime setup and command/feedback routing, not motion tracking, grasp success, camera streaming, or hardware. No old cloth baseline was reproduced. Newton robot integration, T-shirt scenes, and VBD/XPBD/PBD comparisons remain for the next task. User startup instructions are in README.

## 2026-11-16：排查 T-shirt 闭合间隙并补充逐粒子夹持诊断

- **已有运行证据**：离线读取加厚后的 `fold_tshirt_fix/run-4e95fd1f513e548ac3760256/episode-000001`，分析 step 0–5943（59.43 s）的实际指尖位姿、关节目标／反馈与 PhysX cooked convex hull。沿闭合轴的名义间隙为 90%→11.79 mm、95%→6.31 mm、98%→3.03 mm、100%→0.85 mm。step 612 左手反馈 98.77%，投影间隙约 2.18 mm；step 4095 右手反馈 100.01%，投影间隙约 0.84 mm。数据不支持“夹爪始终关不拢”为唯一原因。
- **夹持与受力边界**：闭合超过 95% 的采样中，六关节最大跟踪误差的中位数为左 0.000383 rad／右 0.000230 rad；有左 77 帧／右 143 帧的指尖最低碰撞顶点距桌面小于 0.1 mm。PD 估计未达到 400 的驱动限幅，但它不是实测夹持力，不能据此证明法向力充分。旧日志缺少布料粒子位置，无法确定是否进入两指或何时滑出。汇总与首轮动作图位于 `outputs/diagnostics/tshirt_grasp_20261116/`；没有重跑或修改历史轨迹。
- **新增观测**：`GraspDiagnostics` 使用当前粒子和 cooked 指尖凸包，在每个 managed state（含 reset）记录 `cloth_proximity`：闭合轴投影间隙、两指间包围区域候选数、分别接近两指与同时接近两指的候选数，以及深入凸包超过 0.1 mm 的粒子数。几何带只用 cloth offsets，不含刚体 offsets；偏移半空间在凸角处会保守高估，候选数不等于接触报告、夹持力或抓取成功。缺失 view／凸包明确报 unavailable。保持控制、碰撞参数和物理状态不变；README 说明重启生效及旧日志限制。
- **验证**：`astribot_simu_il` Python 3.10，CPU／mock 聚焦测试共 101 passed（grasp_diagnostics、cloth_scene、isaaclab_gripper、managed_evaluation）；覆盖双侧／单侧／空夹候选、刚体变换不变性、分离凸包、凸角高估、缺失 view，以及 reset／step 记录。用本次运行的 cooked 凸包和真实衣服初始几何检查空接触结果；源网格规模的近指尖 CPU 计算约 2.9 ms／手，不代表完整仿真开销。未启动新的 Isaac、ROS 或硬件会话，新增 GPU 运行时采样及实际夹取需下一次运行确认。

## 2026-11-16：增加 T-shirt 抓取试验的碰撞厚度

- **参数**：共享 `config/assets/fold_tshirt.json` 的 `cloth.rest_offset` 从 0.0012 m 提高到 0.003 m，`contact_offset` 从 0.003 m 提高到 0.006 m。现有 authoring 同时将它们传给 solid rest／particle contact offset，作用于衣服与刚体以及粒子间接触；名义碰撞厚度由约 2.4 mm 增至 6 mm。固定平铺与随机释放实验均继承这一调整，渲染中面、质量、摩擦和弹簧参数保持原值。
- **摆放与说明**：固定平铺配置的最低中面顶点间隙从 2 mm 改为 4 mm，高于新的 3 mm rest offset；更新现有几何检查与 README 参数说明。重新启动仿真加载新参数。
- **验证**：`astribot_simu_il` Python 3.10.22，禁用 user site、pytest 插件自动加载和字节码写入，追加已有 `/tmp/astribot-identification-deps` 提供 CPU USD；执行 `pytest -o addopts= -p no:cacheprovider -q -rs tests/unit/test_fold_tshirt_fix.py tests/unit/test_cloth_scene.py`，27 passed。两套 tshirt 实验均通过解析和场景组合，确认输出包含 0.003／0.006 m 偏移及原有 4 个物理子步。未启动 Isaac／ROS 或执行动态夹取，抓取成功率和加厚后的折叠稳定性尚未验证。

## 2026-11-16：新增固定平铺的 fold_tshirt_fix YAML

- **摆放**：新增 `config/experiments/evaluation/fold_tshirt_fix.yaml`，复用现有机器人、衣服资产和任务初态。衣服保持原尺寸，在桌面中央水平展开，领口朝机器人右手侧（世界 −Y）；最低顶点距桌面 2 mm。新配置将桌面短边加宽到 0.77 m，保持桌面长度和高度，保证衣服完整落在可用桌面内。
- **重置**：将继承的 `task.reset` 覆盖为 `null`，每次恢复资产声明的相同初始姿态与零速度，不再执行随机区域采样、中心悬挂释放或初始化沉降序列。衣服继续使用原有动态粒子布料与 100 Hz 控制／400 Hz 物理设置；原 `fold_tshirt.json` 保留。
- **入口**：评测配置及其模块引用支持 `.yaml`／`.yml`，与 JSON 共用后续校验和配置指纹；YAML 使用安全加载，拒绝重复字段、非字符串键、非有限数值以及不能表示为 JSON 的数据。集成入口帮助和 README 增加 YAML 用法。
- **验证**：CPU 几何检查确认模型领口方向、完整支持边界、桌面居中和 2 mm 间隙；普通与 managed evaluation 的 `--check-config` 均通过。新增配置／YAML 专项 12 passed；扩展配置、布料、场景及启动入口回归为 170 passed、3 skipped、1 failed。失败来自既有 `table_penholder` 实验引用缺失的 `config/scenes/table_penholder.json`，修改前解析器可复现相同错误；未修改这一无关配置。未启动 Isaac、ROS 或真实硬件，未验证动态夹持和 GPU 渲染。

## 2026-11-16：同步独立 Eval 的场景与任务实现

- 从 `eef_align` 的 `a0b9481` 选择迁移 Eval 源码：布料与体积软体资产校验/创建/状态/重置，四区域采样、中心临时固定与释放落稳，物理子步，HDF5 初始位姿来源，空成功判据，以及相机畸变、环境光、顶点颜色和纹理 wrap。保持 managed 0.01 s 控制周期及初始化不计入策略预算。
- 未迁入 EEF Web、对齐工具/脚本或 `JointAlignmentStepper` 服务；共享 Isaac 后端逐块审阅后移除标定服务初始化。原有 v4 YAML、机器人 JSON、滤波器、配置解析器、工厂、基类保持逐字节不变；执行器创建和控制方法 AST 一致，初始状态清除滤波历史及其回归保留。场景/任务参数与子模块资源未改动。
- 同步对应测试，补齐子步 mock 并验证物理时间细分，覆盖四类任务的无运行时 preflight。`astribot_simu_il` Python 3.10，`PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`，将已有 `/tmp/astribot-identification-deps` 追加到 `sys.path` 提供 CPU USD 25.5；在临时候选树执行 `pytest -o addopts= -p no:cacheprovider -q -rs`，覆盖 cloth、deformable、camera_distortion、initial_pose、managed_evaluation、scene_assets、placement_scene_profile、joint_filter、isaaclab_torso_control、isaaclab_gripper、simulation_integrate、factory_continuous、placement_experiment_config、online_evaluation、robot_placement 共 15 个测试文件：318 passed、1 skipped、2 failed。跳过项需要 Isaac Kit 的 `pxr.PhysxSchema`。
- 两项失败均已在修改前的实际 main 独立复现：`test_evaluation_configs_compose_before_runtime_import[table_penholder]` 引用缺失的 `config/scenes/table_penholder.json`；`test_penholder_stages_use_moving_holder_and_clear_history_on_reset[placement1]` 的旧横放期望与当前收紧后的笔筒判据不一致。未修改这些无关用例或任务标准以获得绿灯，按仓库规则暂不创建 commit。
- Atlas 的真实 `resolve_simulation_launch` 通过候选树验证 34 份 Console 域配置，覆盖四类基础任务及 30 个 fixed 布局。两个 GT 专用配置因不同 deployment/DDS 被标准 Console target 拒绝，未更改隔离设置。静态编译与范围/控制逻辑保留检查通过。
- 用户说明见 `docs/EVAL_SCENE_SUPPORT.md`，测试依赖和边界见 `tests/README.md`。本次是源码同步及 CPU/mock 验证，未启动 Isaac/GPU、ROS、模型推理或真实机器人，不将历史布料物理证据当作本次运行结果。

## 2026-11-16：默认机器人配置同步 eef_align 的 v4 参数

- **配置来源**：将 `eef_align` 的 `a0b9481` 中 S1 Isaac Lab 默认 YAML 与共享机器人 JSON 同步到 `main`，启用 v4 的 22 组独立 PD 参数和 22 组指令滤波参数；GPU 仿真时间为 100 Hz（`dt=0.01`、`frame_skip=1`、`physics_substeps=1`、`decimation=1`）。滤波时间常数保持秒单位，速度前瞻为零。
- **加载与控制**：同步双臂、头部及躯干第四关节的执行器分组和参数校验，移除不再匹配任何关节的兜底执行器组；引入原分支的 `JointTargetFilter` 和机器人配置覆盖逻辑。位置指令先按仿真时间滤波，再做夹爪百分比与六关节角度转换；恢复初始状态时清除滤波历史。
- **验证**：在现有 `astribot_simu_il` Python 环境中，滤波、躯干／双臂／头部控制、夹爪、初始位姿、实验配置、场景配置、managed evaluation 和仿真节拍专项测试共 171 passed。默认 YAML、机器人 JSON、滤波模块及机器人配置解析模块与来源逐字节一致；22 组控制与滤波参数及时间设置均与来源的 `multitask_v4_candidate_100hz_gpu.yaml` 一致，核心执行器创建、参数校验和控制方法与来源 AST 一致。
- **边界**：本次仅做 CPU／mock 和静态检查，未启动 Isaac、ROS、SDK 回放或真实硬件。v4 原始拟合使用 250 Hz，本次配置同步不证明 100 Hz 下的物理对齐精度或墙钟吞吐率。未迁入源分支的相机畸变、布料仿真和标定服务；保留现有子模块改动。

## 2026-10-30: Fix empty RGB on managed Eval reset

- Reproduced Atlas `INIT_MOVE_FAILED` during the first managed reset with the actual headless Isaac environment: disabling/re-enabling Lab-owned Hydra textures caused all three previously valid RGB annotators to return empty arrays, followed by a three-dimensional indexing error. Five and forty render-only warmup frames did not restore the render variables; the warmup-only candidate was discarded.
- Keep Lab render products/annotators alive and use simulation render modes for GUI idle/capture/Replay transitions. Headless idle still performs no render; snapshots use one render without a physics step, validate RGB shape before encoding, and publish the same complete JPEG set to the model and Console. No new cameras, dummy images, physics advancement, configuration/schema changes or SDK/model changes.
- In the existing `astribot_simu_il` environment, 80 focused CPU tests passed across managed/online evaluation, continuous factory behavior, and Isaac gripper/torso control. Tests cover render-mode transitions, no headless idle rendering, JPEG reuse, missing images on each stream, and cleanup on capture failure.
- Isolated localhost DDS/GPU comparison reproduced the original failure and validated the final backend file with two reset runs and repeated captures. Head RGB was 1280x720 and both wrists 640x360; all JPEGs decoded successfully. A guard rejected any `sim.step()` during reset/capture, and each completed reset remained at step/time zero. Evidence: `/tmp/atlas-sim-reset-evidence/final/result.json`; test logs: `/tmp/atlas-sim-reset-final.log`. Kit exits with status zero even for the failing baseline, so acceptance uses the result artifact, not process exit alone.
- Existing model/message submodule edits and user evaluation output were preserved. Full policy inference, Atlas end-to-end batches, GUI GPU behavior, other simulator backends and real hardware were not validated.

## 2026-10-26: Fixed robot opacity in the placement viewer

- Fixed robot materials at 65% opacity and removed the opacity slider, percentage output, input handler and unused material-update method.
- Validation: all 23 Web unit tests and the production build passed; source and built markup no longer contain the removed control. Runtime result data is unchanged.

## 2026-10-26: Modular placement stages and shared artifacts

- Replaced copied task definitions with independently referenced robot, scene, task, candidate, success and JEV profiles. Strict composition rejects duplicate/unknown placement fields, cycles and invalid roles; explicit choice order survives canonical JSON. Robot command/feedback/gripper mappings are shared by replay and extraction. Scene ground/light/background/camera controls reach the Isaac backend through the same experiment; named coordinate frames are consumed by region evaluation. The simulator `--check-config` path does not import ROS/Isaac.
- Reduced full-trajectory FK to base/wrist endpoints, retaining complete snapshots only at event/reference frames and calculating diagnostic derivatives at candidate windows. Added synchronization/FK caches, bounded process workers, immutable episode shards, resumable/incremental extraction and coalesced background CPU work during replay. Candidate/recognition/evaluation writes use one per-analysis lock; no-op resume retains downstream results, while appended captures invalidate them.
- Added schema 5 manifests and shared content-addressed assets. Geometry caching fingerprints composed USD geometry layers and export inputs; unused MDL/texture dependencies do not block neutral-material export, while missing geometry composition fails. Web publication registers immutable revisions without copying bundles/models into public/data; snapshots load on demand and unchanged geometry is reused across revisions. Historical results are preserved.
- Separated frame/request caches from probability decisions. Archived immutable evidence supports new questions or decisions without source video access unless an explicit source override requests revalidation. Invalid responses retain their source/frame/raw audit references; changed recognition invalidates earlier evaluation. Success predicates return passed/failed/unknown and consume explicit per-episode observations; shipped tasks remain unknown until criteria are configured.
- Verification: 282 placement/replay/timing CPU tests passed using Python 3.10.12 with the placement NumPy/Arrow/USD/OpenCV environment plus system pytest/PyYAML; 33 isolated gripper/torso CPU-tensor tests passed in the existing Isaac Python 3.10.22 environment. Node 23/23 and browser 8/8 tests passed; frontend production build passed with the existing Three.js chunk-size warning. Additional real Python publication → Vite → browser checks confirmed lazy snapshots and a single GLB/page load across event revisions.
- Existing capture episode_000080 (1,617 samples, three candidates) matched all original event fields and snapshots: reference extraction 1.520 s, optimized cold 0.509 s, warm 0.145 s; timings exclude model preparation, simulation and remote inference. Real S1 geometry export produced the existing 42,473,540-byte/33-body model (3.50 s initial export, 0.33 s cached lookup). A real capture completed the CLI extraction/evaluation/publication path into temporary outputs with no duplicated public bundle; success remained unknown as configured.
- No SDK/ROS control, simulator/GPU launch or live JEV request was performed. Scene runtime assembly was exercised with fake configuration classes; live simulation timing and remote service throughput are not claimed. Source capture data, model/message submodules and existing public results were not modified. Work was isolated from the preexisting dirty tree before guarded delivery.

## 2026-10-23：统一数据集回放、反馈同步与按压事件提取

合并当日 8 条记录及回放说明、同步分析；重复改动以原日志靠上的记录为准。

### 架构与入口

- **完整链路**：原始 25 DOF Parquet → Astribot SDK → ROS → 独立 Isaac Lab 进程 → ROS 关节反馈录制 → CPU 同步／USD FK／TCP 事件检测 → 静态 Web 查看器。事件位置来自实测关节反馈与模型运动学；ROS header 使用墙钟，不等同于 PhysX 时间。
- **入口收敛**：`scripts/replay_extract_event.py` 替代原回放入口；候选提取与模型导出分别移入 `src/placement_analysis/extraction.py`、`robot_export.py`。默认串联校验、回放、录制、SDK／相机窗口清理和事件包导出；`--extract-only`、`--export-robot-only` 复用 CPU 流程，`--extract-python` 分离 SDK 与 USD 依赖环境。修改检测参数可直接重提取已有录制。
- **数据与展示**：每个 episode 保存 `sim_states.parquet`、`api_commands.parquet`、`run_metadata.json`，批次由 `batch_manifest.json` 管理；导出包包含 `placement.json`、`events.parquet`、`metadata.json`、`robot.glb`。常驻网页 `http://10.11.12.73:4173/` 只读取静态数据，新包需前端 build 后加载；固定使用 S1 USD 导出的真实模型，缺失或 body 不匹配直接报错。SDK Cartesian 接口虽存在，但当前捕获未记录 endpoint 状态，离线提取继续使用 USD FK，tool／TCP 语义尚未数值对照。

### 主要代码改动

- **回放调度与运行参数**：`replay_extract_event.py` 默认 `direct`，原始帧、保持指令及预定位共用最小 10 ms SDK 调用间隔；保留全部源帧和实际调用时间，延迟后按节拍发送，避免突发追帧，因此高于 100 Hz 的源数据或 SDK 阻塞会延长回放。保留可选 `move` 点到点模式。`astribot_simulation.py` 新增 `--no-cameras`，仅覆盖当前进程的相机列表；配合 `--headless` 关闭渲染与 GUI，不修改默认 YAML、`frame_skip` 或其它参数。
- **反馈收尾与同步**：`replay_capture.py`、`ros_feedback.py` 及回放入口统一命令窗口和订阅生命周期：末尾保持订阅 drain 0.1 s，再最多等待 2 s 让各部件 header 覆盖末条命令；窗口终点仍取最后一次 dataset SDK 调用结束时间。同步到躯干第一关节的 header 时间，裁剪无法同步的首尾，记录命令窗口、同步窗口、裁剪量及缺口。最大插值跨度仍为 0.1 s，内部缺口保留并切断检测；缺失关节、非法时钟或采样不足仍失败。该策略取代早期“首尾覆盖不足即整段失败”的实现；实录曾出现命令窗口 `[0, 19.405]s`、有效窗口 `[0.159, 19.105]s` 和 8 个内部缺口。
- **失败留存与恢复**：同步失败仍保存原始 Parquet 和 `status: failed` 元数据。`--resume` 校验来源、设置及捕获哈希，跳过完整录制；匹配的失败 episode 先归档到 `_failed/` 再重试。回放前检查提取依赖、模型／TCP 配置和输出冲突；不完整批次不自动提取，非空事件包目录拒绝覆盖。
- **终端进度**：使用 `tqdm` 显示 episode／帧进度，固定单行、最多每 0.5 s 刷新；非 TTY 自动关闭，支持 `--no-progress`，完成清条、中断保留实际进度。`pyproject.toml` 增加 `tqdm>=4.66`。
- **按压检测**：`events.py`／`recorder.py` 新增可选 `motion_detector: press`，配置位于 `config/placement/placement_press_buttons.json`，通用模式仍为停留检测。连续反馈段内按 0.2 s 平滑高度，要求下压 ≥20 mm、抬起 ≥15 mm、横向偏移 ≤25 mm，两阶段各持续 0.08–1.5 s 且保持闭爪；以最低点定位、抬起后确认，保存该时刻原始 TCP／机器人快照，缺口及浅波动不拼接为重复候选。规则不硬编码手侧、时刻或候选数量。
- **按压数据与前端**：按压包升级为 schema 3，JSON／Parquet 增加 `press_depth_m`、`press_retract_m`、`press_lateral_m`；网页支持按压筛选、位移证据与事件姿态，默认显示运动候选。新包独立输出至 `public/data/press_buttons_press/`，保留原包。

### 验证结果与限制

- **反馈与入口**：当日边界裁剪／失败重试聚焦测试记录为 **87 passed、2 skipped**；统一入口此前完成 **82 项** CPU 测试，并以合成反馈串联独立提取解释器和完整 USD 导出，得到 33 个 S1 body、约 42.5 MB GLB。不同批次测试不累加；这些检查不代表重新执行了 SDK／GPU 轨迹。
- **按压参考与批量结果**：`press_buttons/episode_000003` 有 1,517 个同步采样、无缺口，原速度／加速度条件在三个标注窗口均为 0/77 命中。新检测得到左手 **5.650、8.794、12.351 s** 三个候选，右手为零；分别调整平滑、下压、抬起和横向阈值 ±20% 仍保留三个。基于已有录制完成 319 个 episode 的 CPU 重提取：共 1,587 个事件、949 个按压候选，其中 311 个 episode 各三个、8 个各两个；JSON／Parquet 事件 ID 与位移字段一致。
- **检测与网页验证**：带 CPU USD 依赖的检测／同步／模型导出测试 **53 passed**，前端单元测试 **11 passed**，新增按压浏览器用例 **1 passed**；4173 页面加载参考包显示三个按压点且无浏览器异常。以上为原记录证据，本次仅整理文档并检查结构、路径与空白，未重跑测试或仿真。
- **证据边界**：最初同步失败未留下完整录制，其异步收尾原因来自运行路径分析，后续实录补充了边界滞后证据。按压候选仅描述运动形态，未测接触力或按钮触发；整批数量不代表人工标注准确率，浅按压可能低于阈值，未证明硬实时 100 Hz 或真机等价性。

操作入口见 [README](../README.md)，故障分析见 [REPLAY_FEEDBACK_SYNC_ANALYSIS_2026-10-23.md](REPLAY_FEEDBACK_SYNC_ANALYSIS_2026-10-23.md)。

## 2026-10-22：原始 Parquet 整目录回放与 Web 数据衔接

- **批量回放**：`replay_parquet.py` 直接读取原始 25 DOF 数据目录，经 SDK → ROS → Isaac Lab 逐 episode 回放，支持无查看器运行、反馈保存、断点续跑和校验报告。默认沿用 SDK 103 逐帧运动，保留原始时间间隔；反馈统计排除预定位，恢复时核对输入、设置和捕获文件。
- **Web 数据**：`extract_placement_events.py` 移除对逐关节对齐入口的依赖，按完整批次提取候选及配套模型；`export_placement_robot.py` 继续负责默认模型和参考姿态。运行入口见 [README](../README.md)。
- **验证与限制**：press_buttons 全目录 dry-run 覆盖 **319 episodes、220,191 帧、约 2.04 小时**；缺少关节元数据，明确采用现有 Astribot 顺序。CPU 测试 **70 passed**，网页 `npm test`、语法及空白检查通过。实际 SDK／ROS／Isaac 重放尚未执行，由用户运行。


## 2026-10-22：Simulation 网页内网部署与开机自启

网页部署至 `http://10.11.12.73:4173/`，由用户级 systemd 服务 `astribot-placement-viewer` 后台运行。已启用开机自启和用户 linger，无需登录即可启动，异常退出后每 5 秒重试。

配置校验及服务重启验证通过，本机经内网地址访问页面和机器人模型均返回 HTTP 200；未进行整机重启验证。启动与管理见 [操作说明](PLACEMENT_ANALYSIS.md#内网访问)。

## 2026-10-22：示例停留点与 episode 热力场联动修正

- **原因**：示例数据将所有 episode 的独立按压停留点固定在 `[0.63, ±0.25, 0.79]`，导致“低速且低加速度”模式从 1–24 缩小到 23–24、仅 24 时，剩余点仍集中于同一位置。筛选链路原已按当前计入统计的点重算三维密度并重建纹理。
- **修正**：沿用固定随机种子，分别生成各 episode、各手的按压停留坐标；候选数量、关联去重和初始排除规则保留。功能说明同步明确当前点集归一化、视线最大密度与空结果清除的含义，真实数据的热点位置仍取决于剩余点位。
- **回归保护**：新增三个 episode 区间的密度峰位置检查；浏览器通过真实滑条输入检查 72 → 6 → 2 个样本及实际纹理和渲染颜色，确认热点移动、原热点降温、恢复区间结果一致和空结果清除。新增浏览器用例使用简化示意机器人，不依赖可选 USD 模型导出。
- **验证与边界**：Node 20.20.1 下 `npm test` 与 `npm run build` 成功；分别直接运行 `tests/data.test.js`、`tests/field.test.js` 共 **10 项通过**。Chrome SwiftShader 软件渲染下，区间热力场、局部密度颜色及文件导入导出共 **3 项浏览器用例通过**；完整 USD 模型的桌面／手机综合用例两次达到 120 秒上限，分别停在末尾的桌面截图和显示模式切换，该项未完成。验证服务使用独立本机 5187 端口，临时 Playwright 配置仅覆盖 `baseURL` 和测试目录；未更改原有测试超时与断言。本轮仅执行前端 CPU 验证。

## 2026-10-22：Torso 调参文档归档

为躯干三个关节加入独立 PD 与 PhysX 重力前馈：第一关节 Kp/Kd=3200/320、重力系数 1.1，第二、第三关节 3200/160、系数 1.0，驱动力矩上限均为 400 N m。
双夹爪采用 Kp/Kd=800/8、PhysX 速度上限 16 rad/s，并关闭额外 100 ms 速度预测，改善开合滞后与过冲。
此前三轨迹物理对照及 SDK → ROS → Isaac Lab 回放显示位置误差明显下降，专项回归 41 项通过；启动瞬态和夹爪速度偏差仍存在，未验证硬实时 100 Hz 或力矩等价性。
调参配置与原始证据保留在 `config/torso*_tuning*.json`、`results/torso*/`，两份独立调参文档删除；本轮仅核对文档引用与空白。

## 2026-10-22：Placement 改为 SDK → ROS → Isaac 反馈链路

- **项目规范**：在实际根协作文件 `agents.md` 的“项目边界”加入一句话：数据集轨迹统一经 SDK → ROS → Isaac Lab → ROS 状态反馈回放，placement 基于该链路反馈，不另建绕过 SDK／ROS 的回放路径。未创建重复的 `AGENT.md`。
- **实现变化**：复用现有 `replay_artifacts_sdk_100hz.py` 回放并保存反馈；`extract_placement_events.py` 不再初始化 Isaac 环境、直接设置关节或推进物理步，改为接受完成录制的 episode 目录，读取 `sim_states.parquet`、`api_commands.parquet` 和 `run_metadata.json`。提取仅在 CPU 上执行；调整检测阈值可复用录制，无需重跑轨迹。`--dry-run` 在 USD／ROS／SDK 导入和输出写入前返回。
- **坐标和同步契约**：`ros_feedback.py` 按 ROS header 时间将各关节插值到躯干第一关节采样时间，仅保留首个 API 调用至最后调用结束后 10 ms 的窗口；缺少括点、跨度大于检测器 `max_gap_s` 的样本不插值，大间隔保留为缺口。拒绝非 simulation、缺失关节、无效值、重复／倒退时间戳、首尾覆盖不足和不完整 API 捕获。质量统计及捕获文件哈希进入 metadata。`reference_pose.py` 编译 USD 关节树并重复计算反馈 FK；`recorder.py` 接受同步位姿样本，沿用两类候选、初始阶段标记及网页 schema v2。
- **解释边界**：当前 ROS header 使用墙钟，速度／加速度亦基于墙钟，不能声称使用 PhysX 时间。采用固定底座的 USD 世界位姿；TCP 从关节反馈和 USD link 坐标计算，其他指节由实测 L1 百分比推算。录制时模型必须与 `--usd` 一致，旧回放 metadata 无模型哈希，不能自动验证匹配。用户说明同步更新至 `PLACEMENT_ANALYSIS.md`，历史直接回放记录保留为历史证据。
- **CPU 验证**：系统 Python 3.10，关闭 pytest 插件自动加载；通过 Isaac 自带的 `pxr` 库在 CPU 加载 USD，未导入 SimulationApp。placement 检测、ROS 反馈同步／异常拒绝／无运行时 dry-run／CPU 转换、USD 导出／FK、SDK runner 离线测试共 **30 passed**。实际已有两条录制 dry-run 成功，分别同步得到 1,535／2,228 帧，均无大缺口；另一次尝试的第三条 pour 目录缺 `run_metadata.json`，明确失败后未纳入成功证据。
- **实际离线转换**：仅读取已有 `replay_train_20261020_213902` SDK 捕获，在 `/tmp/placement-sdk-cpu-review/` 完整生成 GLB、Parquet 和 JSON 候选包（1,535 帧）；这不是重新执行轨迹。完整转换用例另以合成 ROS 捕获验证事件及 schema，模型网格导出有独立测试。Python 语法、变更空白检查通过。网页代码未变，未重跑浏览器；本轮未启动 ROS 节点、SDK 控制连接、Isaac 仿真、GPU 或真实硬件。

CPU 聚焦测试（USD 库环境设置同功能说明）：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -o addopts='' \
  tests/unit/test_placement_analysis.py \
  tests/unit/test_placement_ros_feedback.py \
  tests/unit/test_placement_usd_export.py \
  tests/unit/test_replay_artifacts_sdk_100hz.py -q
```

## 2026-10-22：SDK 回放逐关节对齐分析（含夹爪）

- **数据与比较方法**：使用选中的躯干第一关节配置，分析三条已保存的 SDK 回放记录，每条 22 个关节，共 66 组关节／轨迹对比。按仿真消息头时间戳插值真机反馈，保留启动瞬态，不拟合时间偏移。角关节位置误差采用度，夹爪采用 SDK 0–100 标度的百分比点；速度误差采用 rad/s 或百分比点/s。力矩等价性尚未验证，不纳入比较。
- **躯干持续偏差**：按 20261020_213902 / guess / pour 的顺序，躯干第二关节位置 RMSE 为 5.008 / 4.925 / 4.027 度，仿真减真机的平均偏差为 −4.910 / −4.837 / −3.883 度；第三关节位置 RMSE 为 1.650 / 1.114 / 1.728 度。这些偏差持续存在，并非只有孤立峰值；第一关节调参不代表全身已对齐。
- **夹爪差异**：左夹爪位置 RMSE 为 16.084 / 8.284 / 4.322 个百分比点，瞬时最大误差为 75.664 点；右夹爪为 0.131 / 1.502 / 6.947 点，瞬时最大误差为 51.155 点。曲线显示开合过渡阶段差异明显，其中 20261020_213902 的仿真左夹爪响应慢于真机。这些问题在第一关节调参前已存在，本轮未确定唯一根因，也未修改夹爪控制器。
- **其他偏差与后续顺序**：头部第二关节、左臂第一／第四关节和右臂第四关节也有剩余位置偏差。建议后续依次检查躯干第二关节、第三关节和夹爪瞬态响应；本轮分析未继续调参。
- **结果产物**：完整逐关节表、各轨迹的位置／速度误差、带符号偏差、p95、峰值时间、样本数及与基线的差异，见[分析报告](../results/torso_joint_1_tuning/joint_alignment/report.md)、[CSV](../results/torso_joint_1_tuning/joint_alignment/per_joint.csv) 和 [JSON](../results/torso_joint_1_tuning/joint_alignment/per_joint.json)。[对比曲线](../results/torso_joint_1_tuning/joint_alignment/largest_mismatches.png) 覆盖三条轨迹的躯干第二关节及双夹爪。
- **验证与边界**：重新计算全部 66 组位置 RMSE，并核对保存的 SDK 误差文件中的样本数；人工检查生成曲线。此前调参的最终专项回归共 30 项通过，覆盖夹爪、躯干控制、SDK 回放和仿真节拍。本轮仅分析已有记录，未新增仿真、SDK 控制、真实硬件操作或运行代码修改。

## 2026-10-22：躯干 2、躯干 3 与夹爪 SDK 对齐修正

- **躯干控制**：为躯干第二、第三关节增加独立隐式执行器和逐关节 PhysX 重力前馈。默认均为 Kp=3200、Kd=160、力矩上限 400 N m、重力系数 1.0；每步只向对应 DOF 写入补偿，避免修改其他躯干或整机关节。
- **夹爪控制**：为左右夹爪增加独立六关节执行器组，默认 Kp=800、Kd=8、力矩上限 400 N m、PhysX 速度上限 16 rad/s。Isaac Lab 2.1 的隐式执行器会忽略旧 `velocity_limit` 字段，本轮改为 `velocity_limit_sim`，并保留 SDK 0–100 标度和原有六关节符号映射。
- **SDK 过冲修正**：SDK direct position 帧已附带由位置差分得到的速度；仿真之前又对夹爪启用了 100 ms 速度预测。关闭左右夹爪的 `vel_compensation` 后，避免快速开合时重复前推。配置顺序为 `[True, True, True, False, True, False]`，对应躯干、头、左臂、左夹爪、右臂、右夹爪。
- **物理结果**：三条完整轨迹上，躯干第二关节位置 RMSE 从 4.743/4.758/4.005° 降至 0.445/0.350/0.292°，第三关节从 1.533/0.959/1.726° 降至 0.514/0.387/0.511°。左夹爪从 15.896/8.339/4.500 降至 3.774/1.099/1.486 个百分比点；右夹爪从 0.124/2.824/7.628 降至 0.110/0.649/1.617。
- **SDK 结果**：基线和最终候选均由新脚本管理仿真器，在 ROS 域 198、`ROS_LOCALHOST_ONLY=1` 中完成三轨迹回放；SDK、仿真器退出码均为 0，每条轨迹各部件收到全部 command 帧（最终 pour 的一次 angular payload 审计误差为 0.000116 rad）。最终 SDK 位置 RMSE（213902/guess/pour）为：躯干 2 0.909/0.694/0.308°，躯干 3 0.698/0.562/0.555°，左夹爪 3.286/1.249/1.534，右夹爪 0.113/0.792/1.696 个百分比点。
- **结果产物**：参数筛选、最终物理基线／候选、SDK 基线／首次候选／最终候选和逐关节报告见 `results/torso_gripper_{screen,refinement,final_physics,sdk_baseline,sdk_selected,sdk_final}/` 及 `results/torso_gripper_tuning/`，试验参数见 `config/torso_gripper_tuning_{trials,refinement,selected}.json`。
- **验证**：专项回归 41 passed，覆盖逐组控制参数、三躯干补偿、六关节夹爪映射、关闭夹爪预测、SDK 回放与仿真节拍；Python、Shell 语法和空白检查通过。全仓 unit 测试未完成收集：未加载 ROS overlay 的 Isaac Python 缺少 `cv_bridge`，系统 Python 存在 pytest／anyio 插件版本冲突。
- **边界**：最终 SDK 状态观测约 91.28–95.85 Hz，未证明硬实时 100 Hz；预定位残差和启动瞬态保留在误差中。躯干 1 在 213902/guess 的位置 RMSE 从 0.169/0.288° 增至 0.318/0.389°；213902 右夹爪静止段速度 RMSE 从 3.378 增至 11.798 个百分点/s，左夹爪瞬时最大位置误差仍有 28.216 个百分点。力矩只作诊断，未宣称与真机等价；未操作真实硬件。

## 2026-10-22：躯干第一关节的独立 PD 与重力补偿调参

- **范围与配置**：新增可选 Isaac 配置 `torso_joint_1_control`，为该自由度配置独立隐式执行器，仅改变其增益与 PhysX 重力前馈。默认 YAML 采用 Kp=3200、Kd=320、力矩上限 400 N m、重力补偿系数 1.1；其他关节增益保持 800/40。试验参数见 `config/torso_tuning_{trials,refinement}.json`，曲线与原始记录见下述结果目录。
- **物理回放筛选**：在 pour/guess 上测试 8 组初选参数和 4 组局部微调参数，再用未参与筛选的 20261020_213902 轨迹验证基线及两组候选，共完成 27 次物理回放。每帧指令推进一次 10 ms 物理步，每轮恢复记录中的初始位置／速度。该关节位置 RMSE 从 1.050/1.768/3.529 度降至 0.174/0.157/0.185 度。
- **SDK 链路验证**：使用已有 SDK 100 Hz 回放脚本，在仅限本机通信的 ROS 域 198 中，对三条轨迹分别重跑基线和选中参数。位置 RMSE 从 1.353/2.189/3.552 度降至 0.180/0.292/0.183 度；选中参数的状态观测频率为 96.31–97.55 Hz。两个本任务仿真器均以零退出码关闭，未控制真实硬件。
- **结果依据**：保存于 `results/torso_joint_1_tuning/`、其中引用的原始实验目录及 `results/torso_tuning_sdk_{baseline,selected}/`。未完成的调试目录不计入结果；隐式执行器力矩仅作诊断。
- **限制**：动力学耦合使其他 19 个角关节的综合位置 RMSE 略增，其中 pour 的躯干第二关节 RMSE 增加 0.01078 rad。SDK guess 在非零预定位残差下仍有早期 1.588 度峰值；未参与筛选轨迹的第一关节速度 RMSE 仍为 0.05244 rad/s。
- **验证**：控制专项测试共 22 项通过，覆盖既有夹爪和新增躯干用例；Python 语法、Shell 语法及空白检查通过。本结果不代表整机已标定或 SDK 反馈满足硬实时要求。

## 2026-10-22：Simulation 操作候选点提取与 Three.js 查看器

- **范围与入口**：新增 `src/placement_analysis/`、`scripts/extract_placement_events.py` 和 `web/placement-viewer/`。Isaac Lab 离线提取操作候选；网页只读本地文件或同源静态数据，显示真实机器人、米制点位和三维体素密度，不提供 SDK、ROS 或仿真控制入口。提取脚本依赖 `scripts/replay_artifacts_data.py`，当前输入为 22 关节、完整 100 Hz 公共时间网格的 artifacts；不支持直接传入 25 DOF LeRobot 宽表。
- **两条检测路径**：左右手独立运行夹爪开合和 TCP 持续停留检测。开合采用滞回和持续确认，输出 `grasp / release`；停留要求速度与加速度同时低于阈值并持续至少 0.2 s，输出 `dwell`，每段停留只记录一个代表点。再次产生停留候选前需持续运动至少 0.08 s、位移至少 1 cm，防止噪声重复计数。导数使用实际物理时间，采样缺口切断检测窗口。
- **复杂操作关联与展示**：开合区间与同手停留区间按 0.15 s 默认容差关联，保留检测来源和 `related_event_ids`。网页提供“夹爪开合”“低速且低加速度”“任一满足”“同时满足”四种候选依据；任一满足对关联点去重，同时满足显示停留附近发生的开合点，不将另一只手的静止或单帧低速度视为证据。
- **初始位姿行为排除**：按 episode、按左右手，以首帧 TCP 的底座坐标为初始位置；持续离开 5 cm 半径至少 0.15 s 后解除初始阶段标记，后续返回原位不重新排除。默认同时忽略 episode 开头 1 s；网页允许取消初始阶段排除、调整开头忽略秒数，并显示灰色已排除候选供检查。原始候选全部保存，灰色检查点不计入事件统计、episode 数和密度热力图。
- **数据契约**：新增 `config/placement_analysis.json`。`events.parquet`、`placement.json`、`metadata.json` 保存两类检测候选、时间区间、世界／底座 TCP 位姿、运动量、初始阶段与排除依据，以及事件帧完整 body 位姿和关节状态；逐帧轨迹只在内存中用于检测。JSON 升级为 `schema_version: 2`，保留 v1 导入能力，旧文件缺少停留与初始阶段数据时禁用对应选项并提示重新提取。筛选导出保留 `metadata.view_filters`。
- **机器人模型、坐标与默认姿态**：`usd_export.py` 和 `scripts/export_placement_robot.py` 在 CPU 上将 Isaac 使用的同一份 USD 可视网格导出为 GLB，保留 body 局部几何及 Z-up、米制坐标；当前模型导出 33 个 body、1,158,401 个三角面，约 42.5 MB。`reference_pose.py` 使用 USD 关节局部坐标在 CPU 上计算参考姿态，`config/placement_reference_pose.json` 的头、躯干、双臂和 50% 夹爪目标逐项对应 SDK ROS2 `examples/103-move_to_joint_position.py`，没有执行该 SDK 示例。真实事件姿态仍从文件快照恢复。
- **网页最终交互**：品牌及页面标题从 Placement Atlas 改为 **Simulation**；支持左右手、episode、高度、坐标系、体素大小、模型透明度筛选和点击事件查看姿态。紫色方点以“停留点”复选框与“抓取点”“释放点”并排，控制显示及对应计数。“代表帧也需低速且低加速度”复选框及 `lowMotion` 网页筛选逻辑已移除；持续停留检测和数据中的运动量仍保留。排除区域标题统一为“初始位姿行为排除”。
- **验证证据与边界**：本功能的 CPU Python 检测／格式／坐标／USD 导出及参考姿态测试合计 **14 passed**；网页数据测试与生产构建通过；候选模式、去重、初始排除、导入导出和桌面／手机布局的浏览器用例 **2 passed**，使用禁用硬件 GPU 的 Chrome SwiftShader 软件渲染。后续停留点复选框、代表帧筛选移除和文案调整通过前端数据检查与构建；未把此前浏览器结果描述为这些后续调整的重新验证。输入 `--dry-run` 已验证 1,584 帧，不启动仿真。本功能未运行 Isaac/GPU 轨迹提取，页面分布为明确标注的合成示例；实际端到端提取仍待验证。TCP 的名义 15 cm 偏移尚未标定，候选点不等于物体中心、按压接触或最终落点。
- **文档收敛**：使用说明、检测语义、配置及输出契约保留在 [PLACEMENT_ANALYSIS.md](PLACEMENT_ANALYSIS.md)，同步最终筛选项名称；删除 `web/placement-viewer/README.md` 中与该说明重复的启动／测试文档，并移除功能说明中重复的 CPU 测试章节。测试代码继续保留，复现命令统一记录如下。本轮只修改文档，校对引用与格式，不重跑测试或轨迹。

CPU 测试复现（USD 用例需能导入 `pxr`；现有 Isaac USD 库的 CPU 加载方式见功能说明）：

export PLACEMENT_USD_LIBS="$CONDA_PREFIX/lib/python3.10/site-packages/isaacsim/extscache/omni.usd.libs-1.0.1+d02c707b.lx64.r.cp310"
export PYTHONPATH="$PLACEMENT_USD_LIBS${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$PLACEMENT_USD_LIBS/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -o addopts='' \
  tests/unit/test_placement_analysis.py \
  tests/unit/test_placement_usd_export.py -q

cd web/placement-viewer
npm test
npm run build
# 另一个终端先启动 npm run dev；浏览器使用 CPU 软件渲染。
npx playwright test
```

浏览器默认使用 `/usr/bin/google-chrome`，可通过 `PLACEMENT_CHROME` 指定其他可执行文件。没有导出的机器人模型时，先按功能说明在 CPU 上导出，才能运行检查真实 USD 模型的浏览器用例。

## 2026-10-22：无窗口 GPU 基准与 100 Hz 完整轨迹对齐

- **性能边界**：RTX 3090、4 ms 物理步长的 headless 长测中，完整 `env.step`（含 ROS executor、无相机）约 118.6 Hz，三相机约 29.9 Hz；physics-only 约 283.0 Hz，不能据此宣称完整回放稳定达到 250 Hz。
- **100 Hz 数据与唯一回放入口**：`resample_replay_commands.py` 将三条原始 command 线性采样到共同 10 ms 网格，输出 1,584 / 2,314 / 3,597 帧、22 关节；原始 state 行和采集元数据不变，交集裁边与 synthetic command 来源见 `artifacts/resampled_100hz/manifest.json`。当前唯一回放脚本是 `scripts/replay_artifacts_sdk_100hz.py`：每帧调用 `Astribot.set_joints_position(control_way="direct")`，经 ROS2 command topic 到 Isaac，再从 ROS2 state topic 录反馈。SDK command、仿真 state、API 调用时间、header/接收时间和逐关节误差均保存在 `results/alignment_sdk_100hz/`。
- **旧入口清理**：移除过时的 250 Hz `replay_artifacts_to_sim.py`、同进程无 SDK 的 `replay_artifacts_100hz.py`、其专属单元测试和 `README_replay_artifacts.md`。公共 100 Hz 数据校验、关节映射和仿真初态设置迁至 `scripts/replay_artifacts_data.py`，`extract_placement_events.py` 改为依赖该共享模块，不再依赖无 SDK replay runner。
- **SDK 链路结果**：三条轨迹均完整执行；每个部件收到全部 SDK command 帧，command payload RMSE 为 0 或极小。仿真 state topic 观测约 96.01–96.94 Hz。按 simulator header time 配对时，20 个角关节 position RMSE 为 0.022861–0.024468 rad，velocity RMSE 为 0.060635–0.067402 rad/s；2 个夹爪 position RMSE 为 5.816284–11.320950 percentage points。SDK receive-time 指标相近。角关节目标 0.01 rad / 0.05 rad/s 尚未达到；当前 actuator 仍为统一 800/40/400，torque 仅诊断。完整汇总见 `results/alignment_sdk_100hz/consolidated_summary.md`。
- **100 Hz 墙钟 pacing**：`ASTRIBOT_ISAAC_CONTROL_HZ=100` 为可选环境循环节拍，默认不启用；以绝对 monotonic deadline 调度，step 耗时不再额外叠加一个 period，超期时跳过过期 deadline。100 Hz 指 physics step 语义；实际 SDK 回放 state 观测约 96 Hz，因此未证明硬实时。
- **第三人称视频尝试**：本地保留 `results/video_100hz/replay_train_pour_third_person.mp4`，1280×720、30 fps、470 帧、15.67 s。相机在 SDK 预定位稳定后才启动，动作期间持续运行、没有逐帧暂停；但该视频只覆盖约 15.64 s 仿真时间，而 `pour` command span 为 35.96 s。该次运行同时只观察到约 43.53 Hz state 频率，说明相机负载下未实现完整 100 Hz 回放；视频是部分片段，不应作为完整轨迹交付。本轮不重录。
- **验证**：SDK replay 离线测试 5 项通过；`python -m py_compile` 覆盖 SDK runner、Isaac env 和 simulation factory。删除旧测试后未再运行被删的无 SDK 测试。placement 的 Isaac/GPU 提取流程未重跑。
- **清理后验证**：SDK runner、simulation timing、placement analysis 和 USD export 离线测试共 16 passed、1 skipped；`extract_placement_events.py --dry-run` 验证 100 Hz 输入 1,584 帧成功；未启动 Isaac/GPU 或 SDK 回放。
- **SDK 回放运行契约**：仿真终端使用 `astribot_simu_il` + ROS2 Humble，SDK 终端 source `astribot_sdk_ros2/env.zsh`；两端必须使用同一个隔离 `ROS_DOMAIN_ID`，测试使用 `ROS_LOCALHOST_ONLY=1`。仿真配置 `ASTRIBOT_FRAME_SKIP=1` 和可选 `ASTRIBOT_ISAAC_CONTROL_HZ=100`；SDK runner 输出 API command、ROS command capture、ROS state capture、payload audit、tracking error 和 run metadata。
- **旧结果的证据边界**：`results/alignment_100hz/` 是已保留的历史同进程物理基线，metadata 中引用的旧 runner 文件已清理；当前可复用回放只认 `scripts/replay_artifacts_sdk_100hz.py`。`results/alignment_sdk_100hz/` 是 SDK-to-Isaac 三轨迹结果，`artifacts/resampled_100hz/manifest.json` 是输入来源与裁边依据。

## 2026-10-20：标定入口可用性状态

- **保留实现**：保留独立 `scripts/calibrate_joints.py`、显式零增益执行器、PD／滤波／时延回放及确定性检查实现。
- **实际状态**：当前 Isaac Kit 串行 GPU 检查可初始化 USD、32 个关节系统自由度和 CUDA PhysX，但在结果 Parquet 写出前自行退出，尚无可复验的端到端输出；因此仍需定位该入口，才能用于 `fit` 闭环。
- **验证边界**：Atlas 侧 21 项共享控制核心无硬件测试通过，不能替代 Isaac 物理验证。未启动 ROS1 或真实硬件。

## 2026-10-20：离线关节响应标定

- **范围与入口**：新增 `scripts/calibrate_joints.py` 和 `docs/JOINT_CALIBRATION.md`。入口直接读取 Atlas 异步记录契约和逐关节 YAML，不依赖 ROS、SDK、相机或已有环境工厂。
- **控制与数据语义**：采用固定底座、显式零增益执行器，由 Atlas 的 PD／滤波／时延控制驱动，使用固定力矩限制和物理时间指令回放；反馈只用于初始状态。双夹爪使用已有的带符号六关节映射，SDK 夹爪力矩仅用于诊断。
- **检查能力**：运行时检查隐式驱动已关闭、执行器力矩已提交；`--verify` 检查重复性、渲染无关性和半物理步长收敛。帮助入口和 Python 3.8 语法检查通过。Atlas 测试使用测试对象验证共享回放／控制器，不代表 Isaac 物理验证。
- **GPU 尝试与未完成项**：Isaac Sim 可见本机 RTX 3090，驱动版本 580.178.04。串行无窗口运行已到达 USD 加载、关节系统创建、零增益执行器设置和 CUDA PhysX 初始化，但 Isaac Kit 在结果文件写出前退出，未输出 Python 异常或结果产物。重置路径已缩减为一次关节状态写入，半步长检查改用独立 Kit 进程，但端到端 `--verify` 仍未验证。
- **范围边界**：未运行 ROS1 真机采集；保留用户已有的 ROS 回放、环境、配置、资源和开发日志修改。

## 2026-10-16：采用 SDK 103 接口的 Parquet 回放模式

- **范围与接口**：为 `scripts/replay_parquet.py` 新增 `--control-mode move`。初始位姿和每个数据帧均调用 SDK 示例 103 使用的 `move_joints_position`，以相邻帧时间戳间隔作为阻塞运动时长；原有指令流通过 `--control-mode direct` 保留。
- **对比结果**：在隔离 Isaac Lab 环境中回放 326 帧样本，move 模式的数据集阶段耗时 11.770 s，原始记录为 10.833 s。SDK 生成的手臂指令位置单步变化最大为 0.00904 rad，direct 模式为 0.05069 rad；左夹爪观测反馈的最大单步变化分别为 13.46 和 47.24 SDK 单位。move 模式最终目标误差低于 6e-6。
- **运行行为与限制**：三路相机持续输出；move 与 direct 两次运行及各自的本任务仿真器均正常退出。move 模式不与仿真时间同步，不保证帧边界速度连续，也不消除渲染负载或数据本身的不连续。
- **验证**：`tests/unit/test_parquet_replay.py -o addopts='' -q` 共 20 项通过，语法和空白检查通过；在隔离 ROS2/Isaac Lab 环境中完成样本的 move/direct 全轨迹回放。未使用真实硬件。

## 2026-10-15：USD 外观与 Isaac Lab 相机标定

- **USD 外观**：新增 `src/sim_assets_tools/adapt_s1_usd_appearance.py`，从 MuJoCo 资源生成材质、贴图及轮子视觉层；`astribot_descriptions/usd/astribot_s1_usd/` 新增 `astribot_s1_appearance.usdc`、`astribot_s1_textured.usda`，覆盖 42 个视觉网格（4 个贴图），保留原物理结构。
- **配置与输出**：`config/astribot_s1/simulation_isaaclab_param.yaml` 默认加载 textured USD，头部设为 1280×720、双腕 640×360；`src/astribot_envs/astribot_isaaclab_env.py` 支持逐路分辨率，移除输出端翻转，直接发布传感器原图。
- **相机外参**：修改 `astribot_s1.usda` 三个 Camera prim；头部采用 OpenCV 位姿并转换为 USD/OpenGL，消除旧光心被头壳遮挡的黑屏；双腕绕各自光轴旋转 180°，位置和视线不变。垂直 FOV 为头部 51.4175°、双腕 57°，方向修正在外参中完成。
- **核查与文档**：新增 `scripts/verify_s1_usd_appearance.py`、`scripts/render_s1_usd_appearance.py`、`scripts/diagnose_isaaclab_head_camera.py`，扩展 `scripts/verify_isaaclab_rgb.py`；三路实际渲染、内外参及 ROS/SDK 检查通过，API 与传感器原始像素一致。

## 2026-10-15：重构仿真仓库协作规范

- **范围与依据**：基于分区阅读的源码、配置、测试、安装脚本、ROS 消息和模型引用结构，重写根 agents.md 与 AGENT.md；保留中文正文及通用协作、安全、Git 和证据规则，用实际仿真架构替换导入的外仓机制与路径。
- **结构与内容**：agents.md 保留七节结构及实现偏好，明确文档职责和中文规范例外；AGENT.md 保留主标题及七节结构，其余二级标题原样保留，按用户确认使用“垃圾回收”中文标题，并将该节合并为一条要求。配置、后端能力、ROS、相机、资产和测试描述区分现有行为与工程要求。
- **接口与运行**：N/A；仅调整协作规范，未修改运行代码、配置、依赖、模型或消息子模块，也未修复审阅中发现的其它问题。
- **验证**：使用 Python 标准库核对标题结构、本地链接、外仓机制残留、文件格式、日志历史字节及变更前文件哈希；35 个链接有效，80 个受保护文件内容未变，两个子模块状态未变。git diff --check 与两份未跟踪规范相对修改前快照的 git diff --no-index --check 未报告空白错误；本次未启动安装器、仿真、ROS、GPU 渲染或真实硬件，不据此推断运行能力。

## 2026-10-15：回放运行依赖与 SDK 控制节拍

- **依赖定位与修复**：在加载 `astribot_sdk_ros2/env.zsh` 的系统 Python SDK 环境中复现缺少 PyArrow；在仿真器 `astribot_simu_il` Python 环境中复现缺少 `cryptography`，原生 SDK 将后者掩盖为 `robotics_library_py ... is not a package` 导入错误。为本地系统 Python 安装 PyArrow 17，新增 `scripts/requirements-replay.txt` 以复现依赖安装。
- **启动检查**：等待仿真前先检查 `cryptography.fernet` 并导入 SDK；缺少依赖时明确指出解释器和安装命令。SDK 客户端仍在仿真及相机就绪检查后构造。
- **控制节拍**：初始位姿渐变和数据集目标均以 100 Hz 发送，与 SDK 频率一致，避免将 100/30 Hz 调用与 250 Hz SDK 混用。在相邻数据时间戳之间保持当前目标，跳过已延误的控制节拍。
- **文档**：恢复缺失的回放设置说明并从 README 链接，分别说明仿真器和 SDK 的 Python 环境，以及加载 SDK `env.zsh` 后需要设置的 ROS 环境变量。
- **离线验证**：18 项 pytest 测试、语法及空白检查通过。
- **实际回放验证**：使用真实 326 帧、10.833 秒轨迹，在 ROS2 Humble、`astribot_simu_il` 中的 Isaac Lab，以及加载 SDK `env.zsh` 的 `/usr/bin/python` 环境下回放。域 187 通过仅限本机发现和回环 UDP 传输隔离。六个可动部件各收到 1,386 条指令，最终指令与数据集的误差为零；每个部件产生 211–212 个包含运动的反馈样本，最终躯干／双臂／头部反馈误差不超过 0.076 rad，夹爪不超过 0.125 SDK 单位。观察器收到头部／左腕／右腕 RGB 图像分别为 64/94/106 帧。回放、查看器和本任务仿真器均退出，回放与仿真器退出码为零；本次未出现调用频率不匹配警告。
- **限制**：SDK 内部期望状态同步订阅仍记录 QoS 可靠性警告，但未阻止仿真器或观察器接收指令；本次没有修改外部 SDK。仅验证该 Isaac Lab/ROS2 环境，未验证真机或其他后端。

## 2026-10-15：修复回放探针的 ROS2 上下文

- **根因与修复**：就绪探针改用绑定自身 `Context` 的 `SingleThreadedExecutor`，避免在默认上下文尚未初始化时调用全局执行器。正常和异常路径均按执行器、节点、上下文的顺序关闭资源。
- **反馈兼容**：接受仿真器合成的固定底盘反馈中已有的空 `frame_id`；可动部件反馈仍须包含仿真坐标系标记。
- **离线验证**：回放测试共 15 项通过，覆盖就绪、超时、拒绝非仿真反馈及资源清理。
- **ROS2 验证与边界**：在 ROS2 Humble、域 197、本机回环通信中，收到七路合成关节状态话题及三路相机话题；两次无发布者探针均超时并正常清理，默认 ROS 上下文始终未初始化。未构造 SDK 客户端，未运行运动、GUI 或 GPU。

## 2026-10-15：Parquet 片段的 SDK 回放工具

- **范围与入口**：新增 `scripts/replay_parquet.py`，通过 ROS2 SDK 临时回放 Parquet 中的 Astribot 25 自由度关节位置片段，支持帧范围、时间戳／FPS、速度和初始位姿设置。固定底盘不参与回放，夹爪沿用 SDK 的 0–100 标度。
- **数据与启动检查**：校验指令和时间戳的有限性、可选 LeRobot 元数据及轨迹边界；确认反馈来自仿真且三路相机都有数据后，启动已有的头部、左腕和右腕查看器。
- **文档与测试**：新增 `docs/PARQUET_REPLAY.md`，说明仅限本机通信的环境设置和清理行为，并在 `tests/unit/test_parquet_replay.py` 中补充离线测试。
- **验证**：`python -m py_compile scripts/replay_parquet.py` 通过；使用真实 326 帧 Parquet 和 60 帧半速片段完成 dry-run；隔离离线测试 `tests/unit/test_parquet_replay.py -o addopts='' -q` 共 12 项通过。未运行 ROS/GPU 或真机回放。

## 2026-10-14：统一 Isaac Lab GPU 仿真、相机输出与 SDK 接口

完成 SDK 103 运动显示修复、三路 RGB 相机接入、SDK 300 图像接口适配及终端环境脚本修复。以下按当日最终实现合并记录。

### 运行版本与最终配置

- 修正 editable 安装路径至 Isaac Lab 2.1.1，`scripts/lite_install/install_isaaclab.sh` 默认版本同步更新；使用 Isaac Sim 4.5。
- `astribot_simulation.py` 切换为加载 `config/astribot_s1/simulation_isaaclab_param.yaml`。最终配置为 `physics_device: "cuda:0"`、`use_fabric: True`，启用头部及左右腕三路 640×480 RGB 相机；默认 `mode: "human"` 显示场景窗口并发布图像，`mode: "rgb_array"` 用于无窗口采集。

### GPU 运动显示与仿真生命周期

- 问题表现为 SDK 控制后关节状态及 Fabric 刚体姿态变化，但界面停留在初始姿态，定位到渲染同步链路。
- `src/astribot_envs/astribot_isaaclab_env.py` 将物理设备与 Fabric 配置传入 `SimulationCfg`，增加状态日志；启动时显式设置 `/app/asyncRendering=false`，并将普通及持久化的 `rtx/hydra/readTransformsFromFabricInRenderDelegate` 均设为 `false`，使用 Hydra 场景委托读取 PhysX Fabric 变换。
- 启动时仅重定向标准输出/错误的文件描述符，避免关闭 Kit 持有的 Python 流；退出前清理回调和仿真单例，避免关闭时卡住。

### 三路 RGB 输出与 SDK 300 接口

- `astribot_descriptions/usd/astribot_s1_usd/astribot_s1.usda`：为从 MuJoCo 迁移的三个 `Camera` prim 补齐单位 `xformOp:scale` 及 translate/orient/scale 操作顺序，满足 Isaac Lab 变换校验。
- `src/astribot_envs/astribot_isaaclab_env.py`：通过 `CameraCfg(spawn=None)` 绑定模型已有的 `head_rgbd`、`left_wrist_rgbd`、`right_wrist_rgbd`，保留安装位置、朝向和光学参数；启动时启用 `--enable_cameras`，在仿真主线程读取 RGB，并增加首帧 `RGB output started` 日志。
- `src/astribot_envs/astribot_base_env.py`：通过统一 RGB 发布链路输出原始图像并接入 SDK 压缩图像发布。
- `src/simu_utils/robot_ros_interface.py`：新增 `/astribot_camera_control`（`SetBool`）服务及三路 SDK 压缩图像话题；JPEG 编码前执行 RGB→BGR 转换，仅在服务启用且有订阅者时编码，无相机配置时拒绝启用。压缩图像 QoS 为 BEST_EFFORT、depth 1。

| 用途 | ROS2 话题 |
| --- | --- |
| 原始 RGB（`sensor_msgs/Image`，`rgb8`） | `/astribot_whole_body/camera/{head_rgbd,left_wrist_rgbd,right_wrist_rgbd}/image_raw` |
| SDK JPEG（`sensor_msgs/CompressedImage`） | `/astribot_camera/{head_rgbd,left_wrist_rgbd,right_wrist_rgbd}/color_compress/compressed` |

Python 内可通过 `env.get_camera_image("head_rgbd")["rgb_img"]` 直接取得 `(480, 640, 3)` 的 `uint8` RGB 数组。主窗口显示场景视口；独立 Camera Viewer 在另一个终端订阅三路原始图像，需与仿真使用相同 ROS 域（`ROS_DOMAIN_ID=25`）。

### 终端环境脚本

- `env.sh`：修复未加载 ROS 时执行 `exit 1` 导致被 `source` 的终端退出的问题，错误分支改为提示后 `return 1`；使用兼容的 `=` 判断 ROS 版本，根据 Bash/Zsh 加载对应消息工作区 setup，并检查文件及加载结果。
- 修正 Zsh 脚本路径解析和路径引用，显式导出 `PYTHONPATH` 并避免重复追加项目路径。每个新终端先加载 ROS；Bash 使用 `setup.bash`，Zsh 使用 `setup.zsh`。

在仓库根目录的新 Zsh 终端中预览（原终端保持仿真运行）：

```zsh
conda activate astribot_simu_il
source /opt/ros/humble/setup.zsh
source env.sh
python tests/unit/test_camera_viewer.py \
  --cameras head_rgbd left_wrist_rgbd right_wrist_rgbd
```

### 当日验证结果与已知限制

- **SDK 103**：隔离 ROS 域中运行原始 `103-move_to_joint_position.py`，GPU 物理与 Fabric 开启时退出码为 `0`，双臂、躯干和头部运动可见，视口及相机画面随运动更新。
- **RGB 输出**：`scripts/verify_isaaclab_rgb.py` 检查三路图像尺寸、类型、非空画面、ROS 消息编码及负载大小，并保存 PNG，三路 GPU 验证均通过。窗口模式主入口运行 60 步，三路各收到 60 帧；另一次对运行中仿真订阅 8 秒，收到头部 46 帧、左右腕各 45 帧，确认日志静默时仍持续输出。
- **SDK 300**：成功激活三路 RGB，8 秒显示 118 帧头部图像（640×480）；新增 `tests/unit/test_sdk_camera_ros2.py`，启停与 JPEG、无相机拒绝启用、无订阅者跳过编码共 3 项协议测试通过。
- **环境脚本**：Bash 与 Zsh 下，ROS 版本未设置、无效或消息 setup 缺失时均返回失败且保留 shell；加载 ROS2 Humble 后，项目路径、消息包路径及 `ROS_DOMAIN_ID=25` 设置正确。
- **验证范围**：当前仅单环境（`num_envs=1`），多环境批量控制与状态读取尚未实现，大规模 GPU 并行吞吐量未评估；仅输出 RGB，深度和点云字段仍为 `None`；SDK 300 原例退出路径中的未定义 `robot_shutdown()` 未修改或验证。
- **故障归因限制**：Isaac Sim 4.5 GUI experience 原已关闭异步渲染，本项目显式设置用于固定启动配置，不能单独据此解释修复原因。Hydra 开关控制变换读取路径；尚未完成异步渲染与 Hydra 设置的单变量对照，底层原生插件失效原因未确认。

## 2026-10-23：回放文档分层与网页更新流程

- 回放操作说明整理为操作手册，区分 validate/dry-run、候选提取、静态构建和浏览器刷新；补充输出目录与 dataset URL 的对应关系、已有录制重提取、新数据回放、输出目录不覆盖和 preview 服务使用方式。
- `REPLAY_FEEDBACK_SYNC_ANALYSIS_2026-10-23.md` 集中保存同步故障的历史证据、当前同步契约、episode 3 按压特征和整批验证结果。将最初未保留反馈的故障归因明确标记为假设，区分边界裁剪与缺失运动重建，历史测试结果不冒充本次重跑。
- 文档显式使用当前存在的 `config/placement/placement_press_buttons.json`，说明脚本中仍指向已缺失文件的检测／参考姿态默认路径；本次未修改配置移动或恢复已删除文件。
- 验证：在线 bundle 为 schema 3、press、complete，319 episodes／949 press candidates；现路径下 episode 3 extract-only dry-run 通过（1,517 samples，0 gaps），CPU extraction preflight 通过。两份文档的本地链接、代码围栏、Bash/Zsh 命令语法、空白检查和 git diff --check 通过。本次未重新导出、构建网页、调用 SDK/ROS 或启动仿真；在线结果来自此前已完成的构建。两份文档原为已有未跟踪文件，未整体纳入提交。

## 2026-10-23：Web 任务选择与提取后自动发布

- **任务选择**：统计上方的来源灰框改为任务下拉框，支持已发布任务、示例和当前导入文件。页面每 5 秒读取运行时任务索引；初次打开跟随最新任务，手动选择后只跟踪该任务的新版本。显式 dataset URL 与本地导入不被轮询切换；切换失败保留原数据与选择。
- **自动发布**：`replay_extract_event.py` 的正常回放／`--extract-only` 在完整提取成功后发布 `placement.json` 及配套 `robot.glb`，同步 `public/data` 与已有 `dist/data`，无需再次构建或重启 preview。`--task-name` 默认使用输出目录名，同名更新；`--no-web-publish` 可关闭发布。dry-run、部分／失败提取不发布，原有输出目录不覆盖规则保持不变。
- **文件一致性**：发布使用进程间锁、不可变内容版本目录及原子索引替换，旧浏览器请求仍能读取旧版本；历史版本不会自动删除。只同步 Web 展示所需 JSON／GLB，完整原始导出仍留在 `--output` 目录。
- **本地部署**：已将现有 `press_buttons`、`press_buttons_press` 完整包登记为任务，并构建本次前端更新。在线 preview 根页面验证默认载入 `press_buttons_press`，范围为 319 episodes，筛选后 949 个有效候选，页面脚本错误为空。未启动仿真、SDK／ROS 或真实硬件。
- **Python／数据测试**：自动发布及 CLI 接线聚焦测试 9 passed；前端 Node 测试 11 passed。回放与发布的完整 Python 回归为 53 passed、6 failed；6 项失败均遇到仓库已有的默认 `config/placement_analysis.json` 缺失，本轮未调整该配置迁移。按压任务须显式传入现有 `config/placement/placement_press_buttons.json`。
- **用户整理数据后的调整**：验证期间 `public/data/demo` 被外部移除，按压数据目录被改名为 `press_cube_olddemo`。用户明确要求任务列表只保留 `press_cube`，因此将现有完整按压包以该名称发布并收敛索引，移除网页示例入口；不删除原始数据或已发布历史版本。浏览器测试改为从已发布任务读取配套真实 GLB，并仅在测试路由中生成合成点，不再依赖已删除的 demo 资产。
- **最终浏览器验证**：任务发布／切换／后台更新／失败保留、按压证据、全部筛选与桌面／移动端布局、本地导入及导出共 4 passed。完整筛选用例在 CPU SwiftShader 下约 2.1 分钟，超时由 120 秒调整为 180 秒，断言未放宽。此前一次重跑遇到源码热更新干扰，另一次遇到外部删除 demo 资产；最终使用发布任务模型的固定测试路由完整通过。语法与空白检查通过。本次未提交混有既有改动的工作树；完整 Python 回归中的既有配置缺失仍未解决。
- **最终上线核对**：重新构建后，常驻 preview 页面只有 `press_cube` 一个任务选项、无“查看示例”入口；实际加载 319 episodes／949 有效候选，页面脚本错误为空。用于测试的本地 5173 dev 服务已停止，常驻 4173 preview 服务保持运行。

## 2026-10-23：任务选择直接使用 data 子目录

- **任务来源**：按用户要求取消 `tasks.json`，任务名称直接取 `public/data` 的一级子目录名；目录内需要 `placement.json` 和 `robot.glb` 两个普通文件，隐藏目录、符号链接和缺少配套文件的目录不列入。现有目录显示为 `press_cube_olddemo`。
- **服务与更新**：Vite dev／preview 共享只读目录扫描与文件服务，`/api/tasks` 每次直接扫描文件系统，`/data/` 始终读取 `public/data`，缺失时不回退到过时的 dist 副本。浏览器每 5 秒检查新增、改名、删除及数据修改；当前目录消失后切换到现存任务，全部移除时清空点位和机器人。文件版本用于模型请求校验，避免任务替换时把旧 JSON 与新 GLB 混用。
- **导出行为**：完整提取后复制 JSON／GLB 到 `public/data/<输出目录名>`，`--task-name` 仅覆盖实际目标目录名，不再写显示名称索引；输出已经在该目录时无需复制。替换已有任务时保留其它文件，并在目录切换失败时恢复原目录。build 只构建前端资产；数据新增／改名／更新无需 build 或服务重启，首次采用服务插件需要重启现有 preview。
- **测试**：Node 数据／目录扫描／HTTP 动态读取与版本校验共 13 passed；Python 发布及 CLI 接线聚焦测试 17 passed。检查覆盖目录改名／删除、不读取伪索引、排除符号链接、目录名限制、配套模型缺失、原目录输出不自复制和同目录其它文件保留。未运行 SDK、ROS、仿真或硬件。
- **浏览器与上线**：任务切换／改名／删除／空场景及本地导入回归 2 passed；构建与语法／空白检查通过。已重启原有 `astribot-placement-viewer` 用户服务。在线 API 只返回 `press_cube_olddemo`，旧索引地址返回 404，dist 无数据副本；页面直接加载 public 原目录，显示 319 episodes／949 有效候选，无页面脚本错误。测试 dev 服务已停止。

## 2026-10-26: Decision 3.0 image recognition CLI

- Filled the existing empty `scripts/jev_test.py` with a standard-library client for `POST https://decision.vllm-sr.ai/v1/systemone`, using `vllm-sr/d3-turbo` by default. The original PNG/JPEG/WebP image is sent as a base64 data URL with the requested Chinese question and red/blue/yellow block choices. No expected answer is included in the request.
- Usage: set `DECISION_API_KEY`, then run `python3 scripts/jev_test.py --image /path/to/photo.png`. The script prints the original JSON response, selected label, available option probabilities and request duration. `--dry-run` validates local input and previews the request with image data omitted, without requiring a key or making a network request. `--timeout` defaults to 60 seconds.
- Validation: Python syntax, actual supplied-image dry-run, base64 round-trip, mocked request/response handling, HTTP/network errors and missing credentials passed. No live inference, ROS, simulator or hardware calls were made; model accuracy remains for the user to evaluate.

## 2026-10-26：任务配置、JEV 识别与 Web 物体展示

- **任务配置**：在 `config/placement/` 扩展 `press_cube.json`，新增待标注的 `cap_pen.json`、`penholder.json`；保留原检测参数与 TCP。`--task-config` 串联提取、识别和发布，与纯位置提取的 `--detector-config` 互斥，保存配置快照并修正失效默认路径。
- **源帧关联**：按实际命令时间及源帧索引映射原始 Parquet 和视频，支持变速、起始帧偏移与重复命令，保留 SHA256 和越界校验。旧按压 capture 304–318 已验证对应新数据 305–319：恢复原文件后哈希完全一致，仅编号字段变化；映射证据保存在 capture 旁，原录制不变。
- **JEV 识别**：共享客户端使用 `DECISION_API_KEY`，每个事件选择配置候选中概率最高的一项写入 `object`；并列按配置顺序，概率缺失或非法则失败。`--identify-only` 支持逐事件检查点和中断续跑，缓存原响应会按最新规则重算，无需重复调用模型；单个事件失败不阻断整批。
- **进度与输出**：tqdm 显示有效事件进度、预计剩余时间及成功／复用／失败计数，阶段日志覆盖校验、截帧、请求耗时和保存，长等待定期提示；`--no-progress` 只关闭进度条。schema 4 的 JSON／Parquet 同步保存物体、概率、选择规则及来源，截图和原响应留在处理目录，凭据不落盘。
- **Web 展示**：按 `object` 名称分配点位颜色，提供逐物体显示开关，同步过滤列表、统计和热力场；无结果显示灰色“未识别”。发布仅复制 JSON／GLB，兼容 schema 1–3，沿用任务发现和自动刷新；常驻 `http://10.11.12.73:4173/` 已构建并重启 preview。
- **验证**：相关 Python 回归 164 passed、前端 Node 19 passed、浏览器 7 passed；949 个有效事件全部通过来源检查，修复涉及的 45 个事件实际截帧通过。验收及修复报告分别位于 `results/identification_acceptance/`、`results/source_relocation_repair/`；修改验证使用 mock／dry-run，未额外调用真实模型或重新回放。

## 2026-10-26：由任务 type 唯一决定候选依据

- **配置与提取**：配置顶层 `type` 统一决定候选类型：`gripper` 只提取抓取／释放，`press` 只提取下压／低点／抬起；移除 `motion_detector` 和 `identification.event_types` 两处重复选择。Recorder 不再同时运行两套检测器或关联两种候选。输出保存类型与对应事件计数，仍保留初始阶段候选供排除检查。`press_cube.json` 清除停留和夹爪转换的无关参数，按压阈值不变。
- **penholder 标注**：配置为 `gripper`，采用归一化闭合量 5% 的合拢起点，达到 75% 闭合并持续 0.08 s 后回溯确认；中止合拢或超过 0.1 s 的缺帧重置起点。释放取离开闭合带的时刻，进入张开带持续 0.08 s 后确认。`identification.enabled: false` 配合固定 `object: 笔`，不读取源视频、不要求 API key、不调用 JEV。episode0 源 Parquet 只读核对得到左手 grasp 3.00 s／确认 4.13 s、release 9.30 s／确认 9.53 s，右手无事件；这不是仿真反馈提取结果。`cap_pen` 保留 `type: null` 与待标注状态，等待用户定义。
- **Web**：移除候选依据下拉框与组合去重，显示任务固定操作类型；列表、物体筛选、统计、热力图和导出都限定该类型。旧包按原默认类型读取并隐藏其它检测器候选，事件详情也只显示该任务的依据。任务切换重建对应事件图例，任务清空后清空类型与图例。
- **验证**：使用 `/usr/bin/python3`，禁用不兼容的自动加载 pytest 插件，相关 Python 用例合计 170 passed；其中最初因缺少 pxr 跳过的 2 项 CPU 提取用例，使用已有 `/tmp/astribot-identification-deps` 内 usd-core 25.5.1 后通过。Node 19 passed；浏览器全套 7 passed，最后补充跨类型切换、清空任务与详情检查后，相关 2 项再次通过。前端构建、语法／JSON／空白检查通过。在线 `http://10.11.12.73:4173/` 实际加载 press_cube，类型为按压、949 个有效候选、模式选择器数量为 0、页面错误为空。未运行 SDK／ROS／仿真回放或调用真实模型。

## 2026-10-27 — Separate placement configuration from evaluation

- Replaced the checked-in `config/placement` hierarchy with shared robot, scene,
  task, candidate and JEV profiles plus explicit v2 `placement_test` and
  `evaluation` experiment directories. Dataset identity now belongs to `source`,
  readiness to the placement experiment and startup filtering to
  `candidates.selection`. Evaluation tasks own `success`.
- Moved CPU-only resolution, robot mapping and scene composition to
  `src/simulation_config`. Simulator startup no longer imports placement modules.
  Retained explicit readers for previously supported flat/v1 inputs and the
  normalized capture metadata contract; extraction/request identities remain
  stable across v1/v2 inputs with equivalent semantics.
- Removed automatic success evaluation and evaluation options from replay/extract.
  `scripts/evaluate_placement.py` explicitly consumes an evaluation experiment and
  an existing bundle. No policy rollout runner or task-object spawning was added.
- Validation in an isolated checkout: 280 placement/replay/identification tests
  passed, followed by 36 focused configuration/extraction tests including five new
  migration cases. The latter includes actual CPU CLI children, USD FK and GLB
  export with SDK acquisition mocked. Tests used system CPython 3.10 with the
  existing `.venv-placement` NumPy 1.26.4, PyArrow 17 and USD 25.5 packages;
  unrelated globally installed pytest plugins were disabled. Isaac's bundled
  USD lacks the existing exporter's `GetCompositionErrors` interface and was not
  used for the final CPU export checks.
- Simulator import checks in `astribot_simu_il`: 5 passed, 3 skipped (MuJoCo,
  Genesis and ManiSkill unavailable). Placement simulator `--check-config` passed.
- Actual data checks: a 610-frame source episode passed replay dry-run. A completed
  2,416-frame capture produced three events with the new configuration; comparison
  against the original checkout's extraction found identical events and reference
  snapshots. Outputs were written only under task-specific `/tmp` paths.
- Coverage limits: no live SDK/ROS/Isaac replay or external JEV request was run.
  Existing dirty model/message submodules were used read-only and excluded from
  the change. No installation, asset conversion or deployment was performed.


## 2026-10-27 — V3 configuration assembly and measured-state evaluation

- Moved the three placement entrances to `config/placement_distribution/`, with
  their candidate and JEV components below the same directory. Removed the
  override example; recursive reference overrides remain supported. Candidate
  settings, JEV choice order and the pending `cap_pen` status retain their prior
  business meaning. Flat/v1/v2 read adapters and historical placement semantics
  remain available; only explicit new robot placement changes extraction identity.
- Added v3 independent `success` and evaluation `runtime` sections. V2
  `task.success` resolves to the same success contract. Offline evaluation is
  available through `python -m src.evaluation.placement`; the already deleted
  standalone scripts were not restored.
- Connected online evaluation to actual reset/step state through the factory.
  Object-region predicates consume measured body poses with source metadata.
  Missing object/contact evidence remains unknown, and a step budget does not
  fabricate event completeness. The table/pen/penholder composition demonstrates
  a region criterion and writes an explicit evaluation report; it supplies no
  movement policy or contact/insertion claim.
- Final Python regression: 367 passed and 1 skipped in 62.87 seconds using the
  existing `astribot_simu_il/bin/python`, with
  `PYTHONPATH=/tmp/astribot-identification-deps:.` and
  `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`. The test arguments were
  `-m pytest -o addopts='' tests/unit --ignore=tests/unit/test_camera_viewer.py
  --ignore=tests/unit/test_simulator_imports.py -q --tb=short`. The sole skip was
  the `PhysxSchema` authoring case; the separate Kit asset suite passed 11/11,
  including that case. Earlier focused runs are included in this regression
  count rather than added to it. Separate checks passed 23 Web unit tests and
  5 simulator-import tests, with 3 absent optional backends skipped.
  Both placement and table/penholder `--check-config` commands and the offline
  module's `--help` passed without ROS or Isaac imports.
- V3 extraction acceptance cases passed using explicitly marked
  synthetic capture evidence with real CPU USD FK, GLB export and schema-5
  publication. They preserved nonzero translation/yaw and a 2 micrometer measured
  offset, rejected historical-coordinate reinterpretation, and verified that
  changed actual placement invalidates FK/cache identity while body-local GLB
  geometry remains reusable. These are mock captures, not actual ROS recordings;
  their counts overlap subsequent suite runs and are not an additional total.
- A separate headless Isaac scene smoke run completed 480 finite CPU-physics
  steps with the actual white table, red pen and yellow penholder. The bodies
  settled, a repositioned pen dropped into the open holder collision geometry,
  and dynamic reset restored initial poses. This run created no ROS nodes and
  did not test robot policy control; output was recorded in a task-owned `/tmp`
  log.
- The actual Isaac backend also passed a finite GPU-physics smoke run in the
  existing `astribot_simu_il` environment, with ROS2 discovery restricted to
  localhost and `ROS_DOMAIN_ID=137`. The robot used XY `[-0.4, -0.3]` m,
  yaw `0.4` rad and torso joints `[0.29, -0.58, 0.29]` rad. Its measured base
  pose matched the resolved placement before and after three simulation steps;
  reset restored the root, initial joints and dynamic objects after deliberate
  state perturbations. An actual `/simulation/robot_placement` subscription
  accepted the matching declaration and rejected a mismatched XY declaration.
  Online evaluation consumed the measured pen pose outside the tabletop target
  and correctly returned `failed`. The process exited successfully; evidence is
  in `/tmp/astribot_grounding_smoke_result.json` and its companion log.
  The launch used Bash without login startup, sourced `/opt/ros/humble/setup.bash`
  and `./env.sh`, then exported `ROS_DOMAIN_ID=137`, `ROS_LOCALHOST_ONLY=1` and
  `OMNI_KIT_ACCEPT_EULA=YES`. It ran `timeout 180s` with the existing
  `astribot_simu_il/bin/python` interpreter and `/tmp/astribot_grounding_smoke.py`,
  redirecting both output streams to `/tmp/astribot_grounding_smoke.log`.
  The project script supplied the message overlay and repository Python path;
  no extra `PYTHONPATH` or library-path override was added for this run.
- Coverage limits: these finite checks do not exercise a complete SDK dataset
  replay or a robot movement policy. No SDK control-right request, remote JEV
  call or physical hardware operation was performed. Optional-backend skips
  do not establish runtime coverage for those backends.

## 2026-10-27 — Task-owned success and calibrated penholder reset

- Added evaluation schema 4: `task` owns `instruction`, `reset`, `stage_order`,
  stage criteria and `success`. Migrated every checked-in evaluation entry and
  removed the independent success profiles. V2/v3 evaluation readers normalize
  their existing criteria into `task.success`; task fingerprints include criteria.
- Referenced x2real's `object_to_cup/vnext_dag.yaml` ownership of instruction,
  runtime sampling targets and ordered stages. The JSON implementation retains
  this repository's measured-evidence predicates and does not import x2real.
- Added a calibrated repository GLB for the table, preserving its original mesh
  topology/materials with a source-scene scale transform. Measured bounds are
  1.40 × 0.70 × 0.75 m. Tabletop height is 0.75 m; its origin's XY distance from
  the configured robot base is 0.50 m. The original external GLB is unchanged.
- `penholder` now contains the complete three-object scene. Creation/reset samples
  pen and holder positions reproducibly from the environment RNG, checks their
  complete footprints and 2 cm separation, and writes selected poses with zero
  velocity. The `table_penholder` entry reuses this scene/task.
- Added ordered `pick_pen` / `place_pen` geometric criteria, measured moving-holder
  coordinates, retained stage evidence and reset clearing. Thresholds are explicit
  task parameters, not calibrated contact/grasp/release or stable-insertion claims.
- Validation: all four evaluation entries resolve and compose without ROS/Isaac;
  `penholder --check-config` passes. In the existing `astribot_simu_il` environment,
  the nine focused configuration/asset/evaluation/robot-placement/import test files
  pass (108 passed, 7 skipped), using `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` and
  `-o addopts=''`. Skips cover unavailable standalone USD/PhysX modules and optional
  MuJoCo/Genesis/ManiSkill imports. Earlier system-Python import checks exposed a
  missing Gymnasium package and unrelated pytest-plugin incompatibility; no
  environment packages were installed or modified. `git diff --check` passes.
- Coverage: CPU geometry, mock runtime state/tensor writes and import checks only.
  No Isaac physics launch, ROS graph, movement policy or real hardware operation
  was performed in this change.

## 2026-10-27 — Integrated evaluation launcher

- Copied `astribot_simulation.py` into the adjacent
  `astribot_simulation_integrate.py`, then adapted config selection to evaluation
  JSON. The default is the script-relative penholder evaluation entry; `--config`
  and `--experiment` select another evaluation file. The original launcher is
  unchanged. Shared composition supplies the robot, resolved GLB assets, physical
  scene, reset sampling and task evaluator to the existing environment factory.
- Added positive `--max-steps` and `--output-dir` overrides, updating the affected
  fingerprints, plus CPU-only `--check-config`. Preserved headless/camera switches,
  main-thread Isaac creation and stop handlers. Reports and ROS cleanup occur
  before closing Kit: an initial live run showed that app shutdown can terminate
  the process before code placed after `env.close()` executes.
- Validation: 28 launcher, online-evaluation and scene-profile unit tests passed
  in `astribot_simu_il` with pytest plugin autoload disabled and `-o addopts=''`.
  All four checked-in evaluation entries passed launcher preflight. Tests cover
  runtime-free config checks, default paths outside the repository working
  directory, input rejection, asset handoff and report persistence before close.
- Actual runtime verification used the existing Isaac environment, ROS2 domain
  183 and localhost-only discovery, with a 180-second timeout. The sandbox launch
  could not access CUDA; the authorized run outside the sandbox initialized the
  real Isaac Lab environment on CUDA, loaded the table/pen/penholder, reset them,
  advanced five physics/control steps and exited with code 0. The report contains
  `isaac_usd_stage` table state and `isaaclab_rigid_object` pen/holder states.
  Evidence: `/tmp/astribot_integrate_smoke.log` and
  `/tmp/astribot_integrate_smoke/evaluation.json`.
- This smoke used `--headless --no-cameras`; GUI/camera rendering was not exercised.
  Task success was correctly `failed` because no pickup policy was run. No SDK
  control-right request or physical robot operation was performed.

## 2026-10-27 — Ceramic penholder and automatic camera previews

- The source holder contains 22 visual materials, with metallic factors up to
  0.56 and roughness as low as 0.24. Added validated asset-level `material`
  overrides and configured the holder with metallic 0 and roughness 0.55.
  The USD author applies these values to every visual material while retaining
  colors, decoration, topology, collision and the immutable source GLB.
- Confirmed that the robot JSON references the Isaac YAML camera configuration:
  head RGB 1280 × 720 and left/right wrist RGB 640 × 360. Previously the integrated
  launcher rendered/published these images but never started a preview process.
- Per the user's selected behavior, GUI launch now opens the existing ROS camera
  viewer for the resolved camera list. Headless mode opens no preview; disabling
  cameras also suppresses previews. Added `--no-viewer` for GUI without camera
  windows while retaining image output. The launcher stops only its owned viewer
  before shutting down ROS and Kit, including when environment creation fails.
- Validation: 57 launcher/config tests passed in `astribot_simu_il`; 18 asset tests
  passed with the existing CPU USD dependency path, with two skips for standalone
  PhysXSchema/PyTorch availability. The material test verified actual authored USD
  shader inputs. `git diff --check` passes.
- An isolated CUDA headless run (ROS domain 183, localhost-only, 180-second limit,
  five steps) verified all 22 live shader overrides and nonconstant RGB tensors
  at all three configured resolutions. Evidence is in
  `/tmp/astribot_ceramic_camera_smoke.json` and the matching log.
- An isolated GUI run of the integrated entrypoint completed 50 steps with exit
  code 0. The automatic viewer received and displayed all three camera streams;
  its log records native resolutions. It was terminated by launcher cleanup.
  Evidence: `/tmp/astribot_ceramic_camera_gui.log` and
  `/tmp/astribot_ceramic_camera_gui/evaluation.json`. These checks do not execute
  a pickup policy or any physical robot operation.

## 2026-10-27 — Continuous integrated GUI and orderly viewer shutdown

- Removed the integrated launcher's `--max-steps` option and the checked-in
  evaluation runtime's default step budget. The integrated launcher also removes
  legacy `runtime.evaluation.max_steps` from externally supplied configurations,
  updates the runtime fingerprint and keeps evaluating until the user closes the
  GUI or sends an interrupt. Finite budgets remain supported by the general
  evaluator for other callers.
- Traced the reported `Thread-1 (spin)` failure to the camera viewer's
  MultiThreadedExecutor: ROS's default SIGTERM handler could invalidate its context
  while the background thread was constructing a wait set. The viewer now disables
  ROS-owned signal handling, translates SIGINT/SIGTERM into a stop event, uses
  bounded `spin_once`, joins the spin thread, shuts down the executor, then destroys
  its node and ROS context. The launcher allows eight seconds for graceful viewer
  exit before its existing owned-process kill fallback.
- Validation: 19 focused launcher/evaluation/viewer-lifecycle tests passed, including
  continuous evaluation beyond 1,000 observations despite a legacy two-step limit,
  preservation of valid context until spin completion, and no context destruction
  when a spin thread cannot stop. CLI help no longer exposes `--max-steps`;
  `git diff --check` passes.
- Actual isolated GUI verification used ROS domain 183, localhost-only discovery
  and a 180-second external test timeout. A temporary config deliberately retained
  a two-step limit; the real GUI and three previews stayed active through 50 steps.
  Only then did the test harness send SIGTERM. The viewer logged `Camera Viewer
  Stopped`, the report was saved, and the process exited with code 0 without a
  traceback, RCLError or invalid-context error. This 50-step signal belongs solely
  to the test harness, not the persistent launcher. Evidence:
  `/tmp/astribot_continuous_shutdown_smoke.log` and
  `/tmp/astribot_continuous_shutdown/evaluation.json`.

## 2026-10-27 — Remove the factory's implicit Gym episode limit

- The GUI shutdown at exactly 300 steps came from Gymnasium's registered
  `TimeLimit`, independently of the already removed integrated evaluation budget.
  The simulation factory now passes `max_episode_steps=-1` to `gymnasium.make`,
  disabling that wrapper for its interactive loops across backends. Explicit
  evaluator budgets and actual environment termination still stop the loop.
- Added a regression using real Gymnasium registration, wrappers and factory
  methods with a fake Isaac backend. It runs 1,001 steps before a simulated window
  close or stop event, and separately verifies genuine termination still stops.
- Validation: all 20 focused factory, online evaluation and integrated launcher
  tests passed in `astribot_simu_il`; the three factory cases passed again after
  tightening the stop-event assertion. `git diff --check` passed. No ROS, Isaac
  GUI, GPU or hardware runtime was started by these tests.

## 2026-10-27 — Combined camera viewer and task initial robot posture

- Replaced per-camera preview windows with one resizable viewer: head above,
  left/right wrists below, stable labeled slots while frames arrive. The default
  composite is 1280 × 1080 with native source pixels; its initial display fits
  within 900 pixels of height. Other image sizes retain their aspect ratio.
  Closing this viewer or pressing `q` stops previews and preserves ordered ROS
  cleanup; the simulation retains its independent lifetime.
- Added evaluation `task.initial_pose`, containing SDK part angle lists in
  radians and left/right gripper percentages. Composition expands gripper joints
  through the shared robot mapping and overrides profile initial joints without
  mutating the shared profile. Existing grounding, creation and reset consume
  this effective pose and restore its joint control targets. Explicit
  `robot_placement` is required and remains authoritative for the fixed base.
- Stored the measured `joints_dict.joints_position_state` from frame_index 0 of
  `penholder_merged_clean/data/chunk-000/episode_000000.parquet` in the penholder
  task, together with source path and SHA-256. This snapshot does not require the
  original parquet at launch. The integrated CLI accepts `--initial-pose-parquet`
  and `--initial-pose-frame`, validates metadata joint names and units, updates
  task fingerprints and prints the imported posture before starting Isaac.
- Validation: 95 focused tests passed, two standalone USD tests skipped in the
  CPU test environment. Tests cover reordered metadata, frame identity, invalid
  states, gripper conversion, task override and reset, mosaic positions, partial
  arrival and single-window cleanup. The default CLI preflight passes, the stored
  pose exactly matches the source parquet, and `git diff --check` passes.
- A real GPU/GUI run used ROS domain 187 with localhost-only discovery and an
  external 180-second timeout. Initial measured joints matched the snapshot
  within 4.6e-8 radians (angular joints); all three RGB streams rendered, and the
  1280 × 1080 composite was inspected. At step 40 the harness sent SIGTERM and
  both viewer and simulator exited normally with code 0. Control targets remained
  equal to the snapshot, while measured torso posture drifted up to 0.126 rad
  under physics; this change initializes posture, not controller tuning or
  trajectory replay. Evidence: `/tmp/astribot_pose_viewer_fix/smoke.json`,
  `camera_grid.png`, `smoke.log` and `evaluation/evaluation.json` in that directory.

## 2026-10-27 — Penholder black enclosure and ceiling strip

- Added a scene-local USD background with four matte black walls and a ceiling:
  2 m × 2 m clear interior centered at world XY (0, 0), with 2.2 m headroom.
  Panels are visual only; the existing ground plane retains floor collision and
  is now black. Existing robot placement and task objects are preserved.
- Disabled the inherited dome light. A single downward white RectLight measures
  1 m × 0.12 m at Z = 2.165 m, intensity 300 and exposure 0, with a visible white
  diffuser and black housing. Brightness can be adjusted in the USD asset.
- Validation: the integrated launcher --check-config passed; 27 existing scene
  profile and integrated launcher tests passed using the Isaac environment's
  Python and USD 22.11 bindings. A CPU USD composition check verified referenced
  material bindings, clear wall dimensions, ceiling height, light count, size,
  color and downward orientation. git diff --check passed.
- No ROS, GPU rendering or hardware run was performed. Visual brightness under
  the live camera exposure remains to be checked after restarting the scene.

## 2026-10-27 — Shorter penholder ceiling strip

- Shortened the white ceiling light and visible diffuser to 0.5 m, with a
  matching 0.54 m housing. Width remains 0.12 m; position, intensity and exposure
  are unchanged.
- Validation: CPU USD inspection verified the light width, diffuser/housing
  world bounds and center, and retained intensity. git diff --check passed.
  No renderer or ROS runtime was started.

## 2026-10-27 — Penholder initial-pose collision diagnosis

- Reproduced the integrated penholder configuration in bounded headless Isaac
  runs with localhost-only ROS domain 193. Creation/reset exactly restored joint
  targets, but the first environment step displaced torso joint 2 by 0.1244 rad;
  sustained error was 0.1263 rad. Contact reporting identified torso link 2,
  with first-step normal forces approximately (-27.9, -0.007, -33.6) kN.
  Disabling self-collision did not remove the error; removing scene objects did.
- Moved the penholder table center from world X = 0.50 m to 0.60 m. The robot
  initial pose remains unchanged. The shifted scene has no measured robot
  contacts over the sampled 50-step run; the largest settled angular error is
  0.00863 rad at an arm joint, rather than the torso contact-induced jump.
- Validation: 33 existing initial-pose, gripper control and placement tests passed;
  integrated --check-config and git diff --check passed. Diagnostic artifacts
  are under `/tmp/penholder-pose-diagnosis/`, including baseline/table-shift
  contact records and camera images. No hardware was accessed.
- The separately reported gripper linkage appearance remains under diagnosis.
  Measured primary/follower pivot gaps at the stored initial pose and after
  settling were below 0.02 mm; local USD mesh bounds match source STL bounds.
  A lit close-up was captured with temporary diagnostic illumination, without
  changing the configured enclosure light. No gripper geometry or joint mapping
  has been changed based on this evidence.

## 2026-10-27 — Penholder posture from episode 3

- Updated the penholder task's stored initial pose to measured frame 0 of
  `penholder_merged_clean` episode 3, replacing episode 0. All 20 angular joints
  and both gripper percentages are copied without rounding; source provenance
  includes the new parquet SHA-256. Updated the README's source episode.
- Inspected all 442 frames and 10 parquet columns: joint command/state vectors
  have 25 values, Cartesian command/state vectors have 34, and all numeric
  entries are finite. The fixed base continues to use `robot_placement`; dataset
  chassis coordinates are not imported into the simulation world frame.
- Validation: exact source-to-config comparison passed for every imported value
  and the hash, including expansion to 32 model joints. With system Python 3.10
  and external pytest plugin autoload disabled, the focused import/validation
  tests passed (9 passed, 1 reset test skipped for missing Torch, 2 integration
  cases deselected). `git diff --check` passed.
- Full integrated `--check-config` is blocked by the pre-existing deleted
  `config/runtime/evaluation.json`, still referenced by the penholder experiment.
  No runtime configuration was changed, and no simulator or ROS run was performed.

## 2026-10-27 — Remove penholder's obsolete runtime reference

- Replaced the penholder experiment's reference to the deleted runtime file
  with an empty runtime section. Runtime overrides are optional; the robot's
  simulation configuration supplies defaults. Documented this in the README.
- The integrated `--check-config` now passes and selects episode 3 frame 0.
  Focused initial-pose and integrated-launcher tests returned 17 passed,
  1 skipped (missing Torch), and 7 failures because their existing shared fixture
  reads the separately deleted `config/scenes/table_penholder.json`. These fixture
  failures do not occur in the successful penholder launcher preflight.
- No simulator or ROS run was performed. The remaining fixture failures were
  left outside this configuration fix; no local commit was created with failing
  checks.

## 2026-10-27 — Penholder static hold and reset clearance

- Disabled the penholder enclosure background and enabled the inherited dome
  light. Kept the background asset and physical ground available.
- In isolated GPU runs, unchanged initial targets and zero robot contact forces
  still produced a 0.008684 rad arm error. Existing feedforward compensated only
  the first three torso joints. Added an opt-in `whole_body` gravity compensation
  mode for position/velocity-controlled DOFs, including gripper followers, and
  selected it in the penholder experiment. Other configurations retain the
  calibrated `torso` mode. The whole-body path preserves explicit torque commands
  and clears feedforward when compensation is disabled.
- A second reproducible issue was object placement: seed 8 placed the holder at
  approximately world XY (0.4435, -0.2254), causing robot contact and gripper
  displacement even with gravity compensated. Restricted the scene-local table
  usable bounds to object footprints within world X [0.55, 0.93] and Y
  [-0.68, 0.68], away from the initial hands. Moved the declared holder position
  inside this region; shared table geometry and assets are unchanged.
- Updated the real-scene test fixture to the current penholder scene and checked
  the restricted bounds across 30 random seeds. Focused control, initial-pose,
  launcher and asset tests: 82 passed, 3 skipped (standalone USD unavailable),
  1 existing failure from the separate table_penholder experiment still referencing
  its deleted scene. Syntax and `git diff --check` passed; penholder launcher
  `--check-config` passed. No local commit was made with that remaining failure.
- Real Isaac GPU validation used localhost-only ROS domain 197 and a 240-second
  timeout per run. The fixed configuration held for 500 steps with zero robot
  contact force, maximum source-pose error 4.53e-8 rad (float32 conversion), and
  maximum measured joint speed 4.66e-8 rad/s. A further three-camera run received
  40 ROS head commands requesting a 0.05 rad yaw change, reached the target within
  8.95e-8 rad, then reset with seed 48 and held the original pose again. All three
  RGB streams rendered, captured images were inspected, and both final runs
  exited normally. No hardware was accessed.
- Evidence is under `/tmp/penholder-hold-episode3/`: baseline and comparison
  logs, per-joint states/contact forces, the `fixed_seed8` and `visual` runs,
  camera snapshots and `summary.json`. Evaluation reports mark the manipulation
  task failed because these diagnostics deliberately do not pick/place the pen;
  they verify holding, reset, camera output and ROS command response.

## 2026-10-27 — Roll back the static-hold changes at user request

- Restored the pre-diagnosis background/lighting, object placement and sampling
  bounds, controller implementation, experiment overrides, tests and README.
  The preceding static-hold entry describes a reverted implementation.
- Preserved episode 3 frame 0 as the penholder initial pose, the earlier empty
  runtime section, and all unrelated pre-existing working-tree changes.
- Compared restored files with the pre-change backups and checked the penholder
  configuration without starting ROS or the simulator.

## 2026-10-28 — Penholder episode 3 camera extrinsic alignment

- Added `config/calibration/penholder_cameras.usda` and selected it only through
  the penholder experiment's robot model override. The layer inherits the
  textured S1 model and overrides the three cameras' link-relative translations
  and OpenGL orientations. Shared model files, optics, geometry, controllers,
  initial joints and scene configuration were not changed by this task.
- Reference: `penholder_merged_clean`, episode 3, decoded video frame 0, with the
  existing measured-state task initial pose. Used depth-backed finger/wrist
  landmarks for a bounded head-camera fit and depth-backed finger contours for
  regularized wrist-camera fits. Only robot features entered fitting; the scene
  objects and background were excluded. This is single-frame image alignment,
  not an independently established physical camera calibration.
- Local translation change magnitudes: head 36.74 mm, left wrist 9.68 mm, right
  wrist 9.80 mm. Rotation magnitudes: 3.13, 4.64 and 3.99 degrees respectively.
  The bounded head fit remains approximate; its finger/wrist landmarks cannot
  all be made coincident within the selected adjustment bounds.
- Added `scripts/compare_penholder_cameras.py`: native-resolution, fixed-ROI
  finger contours with neutral/dark pixel filtering, largest-component selection,
  image-border exclusion and symmetric nearest-contour distance. Head scores
  cover upper fingers; wrists cover visible fingers. Chromatic pixels are
  excluded to prevent a projected red marker from joining a finger component.
  This diagnostic requires the documented posture/exposure and is not a general
  segmentation benchmark. Updated the README and testing guide.
- Fresh Isaac Lab GPU launch from the modified experiment passed. USD attribute
  comparison found exactly six changed attributes: translate/orient on the three
  cameras. Intrinsics and reset joint positions matched the baseline exactly.
  Both bounded runs used localhost-only ROS domain 198 and exited with code 0.
  At reset the maximum joint error was zero; at step 40 it was 0.008684 rad in
  both runs. No real hardware was accessed. GUI windows were not exercised;
  the same three sensor streams were rendered and published headlessly.
- Reset-frame symmetric mean contour distance, before -> after (native pixels):
  head 11.24 -> 6.22; left wrist 9.55 -> 2.93; right wrist 8.76 -> 2.95.
  At step 40: head 10.31 -> 6.56; left wrist 11.25 -> 3.18; right wrist
  10.11 -> 2.83. These scores reuse the calibration reference and do not constitute
  held-out accuracy. Visible head residual remains.
- Evidence: `outputs/evaluation/penholder_camera_calibration/` contains real,
  baseline and final RGB images, simulated depths, camera/joint metadata,
  `calibration.json`, `metrics.json`, `comparison.png`, the step-40 comparison,
  and USD attribute validation. Temporary capture/fitting harnesses and logs
  are under `/tmp/penholder-camera-calibration/`. The evaluation reports mark the
  manipulation task failed because these camera checks do not execute pick/place.
- CPU `--check-config` passed. Focused existing initial-pose/launcher tests:
  17 passed, 1 skipped (standalone USD absent), 6 failed because `real_scene()`
  still reads the already-deleted `config/scenes/table_penholder.json`, and
  1 table_penholder case was deselected. No unrelated fixtures were changed.
  System pytest's incompatible auto-loaded anyio plugin required
  `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`; no dependencies were installed or changed.

## 2026-10-28 — Promote camera calibration into the robot USD

- At the user's request, moved the validated head/left-wrist/right-wrist camera
  translations and orientations directly into the existing camera prims in
  `astribot_descriptions/usd/astribot_s1_usd/astribot_s1.usda`. Preserved all
  unrelated pre-existing submodule edits. The textured model inherits these
  values, so all experiments using that model now share the calibration.
- Removed the penholder model-path override, the temporary calibration USD,
  `scripts/compare_penholder_cameras.py`, its testing documentation, the generated
  `outputs/evaluation/penholder_camera_calibration/` directory, and this task's
  `/tmp/penholder-camera-calibration/` harnesses/logs. Other pre-existing outputs
  were preserved. The preceding entry records historical evidence; its temporary
  artifacts have now been intentionally removed.
- Before deleting the overlay, a CPU USD composition comparison confirmed that
  all composed model attributes and relationship targets matched between the
  textured model and the calibrated overlay. All three cameras matched,
  including optics and transforms. Penholder configuration validation and
  whitespace checks passed. No new simulation run was needed for this equivalent
  relocation of already-rendered values.

## 2026-10-28 — Candidate-calibrated penholder XY reset bounds

- Calibrated separate pen/grasp and penholder/release origin rectangles from all
  310 left-hand pairs in `results/placement/penholder/placement.json` (SHA-256
  `bb5515dc3bc18d0a36cf7ab7dca2421492cc882ecdad3f7c8d54424462c06b7f`).
  With the current base XY/yaw and table XY `[0.6, 0]`, yaw 90 degrees, projected
  base coordinates using `x_table = y_base`, `y_table = 0.6 - x_base`. Rounded
  bounds outward to six decimal places: pen min `[-0.043112, -0.230502]`, max
  `[0.509455, 0.197223]`; holder min `[-0.029945, -0.138122]`, max
  `[0.514546, 0.050187]`. Recorded Z is not used. Static default XY placements
  use the episode 3 candidate pair, inside the calibrated rectangles.
- The scene stores these `placement.reset_xy_bounds`; the task selects
  `uniform_in_bounds`. Each object is sampled independently inside its rectangle
  intersected with the supported origin range. Geometry-minimum grounding and
  1 mm clearance determine Z; configured orientations, full footprint support,
  2 cm separation, bounded retries and seeded reproducibility are retained.
  Missing/invalid bounds and impossible placement fail explicitly; no fallback
  to whole-table sampling is allowed. Runtime needs no replay/dataset files.
- Updated the existing real-scene test fixture to use `scenes/penholder.json`
  and the current 0.60 m table placement. Added checks for calibrated bounds,
  support clipping without double footprint subtraction, invalid/missing bounds,
  changed tabletop height, and exhausted overlap retries. Updated README and
  architecture documentation with the reset contract and calibration frame.
- Validation: `astribot_simulation_integrate.py --check-config` passed on CPU;
  a separate read-only calculation reproduced both configured envelopes from
  the saved candidates. In `astribot_simu_il` (Python 3.10.22, pytest 9.1.1),
  `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -B -m pytest -o addopts='' -p
  no:cacheprovider tests/unit/test_scene_assets.py
  tests/unit/test_simulation_integrate.py` reported 39 passed, 3 skipped (USD
  modules not loaded), and 1 existing failure: the separate `table_penholder`
  evaluation entry references the already-deleted `scenes/table_penholder.json`.
  The penholder entry and all new tests passed. No simulator, ROS or hardware
  run was performed. Changes remain uncommitted alongside the pre-existing
  working-tree changes; the unrelated broken alias was not modified.

## 2026-10-28 — Preserve penholder candidate density with paired empirical reset

- Replaced penholder's rectangle-uniform reset with `type: empirical`. Scene
  `placement.reset_xy_samples` arrays contain all 310 paired observations in
  episode order 000000 through 000309: pen uses grasp XY, holder uses release XY.
  Source is the same candidate bundle and SHA-256 recorded above. The sampler
  draws one shared row for both objects, retaining observation multiplicity,
  density peaks and pair relationships. No Gaussian fit, jitter or runtime
  dataset dependency is introduced. Existing XY envelopes remain enforced.
- Verified every configured observation by transforming its tabletop XY back
  into the current robot base frame. Maximum discrepancy against the original
  candidate XY is below 5e-10 m after rounding sample coordinates to nine decimal
  places. The table/base conversion and object mapping were already correct;
  the previous rectangle-uniform policy changed the spatial density.
- Kept geometry-minimum Z, 1 mm clearance, configured orientations, full support
  and 2 cm separation. An invalid draw rejects the whole pair without clipping
  or replacing either object independently. Under the current model footprints,
  297 of 310 pairs satisfy support/separation; the other 13 are rejected by the
  separation condition. Sampling therefore preserves the empirical distribution
  conditioned on feasible placement, rather than claiming identical raw mass.
- A CPU check exercised 1,000 calls to the actual reset sampler through resolved
  runtime configuration with RNG seed 20261028. Every result matched one intact
  feasible source pair and both geometry minima were Z=0.751 m. Pen base-X
  medians were 0.520496 m (all source points), 0.514577 m (feasible source pairs)
  and 0.513687 m (sampled resets); holder medians were 0.652452, 0.652689 and
  0.652689 m. Pen mass at base X < 0.55 m was 63.23%, 64.98% and 66.0%,
  respectively. These are CPU sampling checks, not simulation motion results.
- Added regression coverage for a 9:1 density mixture, shared-row pairing,
  invalid or mismatched samples, whole-pair retries, unsupported-point rejection
  without clipping and preventing accidental uniform sampling. Updated the real
  scene reset test for discrete sampling, plus README and architecture docs.
  In `astribot_simu_il` (Python 3.10.22, pytest 9.1.1), the scene-assets and
  integrated-launcher tests with plugin auto-loading disabled, empty pytest
  addopts and `-k 'not table_penholder'` reported 51 passed, 3 skipped (USD
  modules not loaded), 1 deselected (the previously documented broken alias).
  CPU launcher configuration, syntax and whitespace checks passed. No simulator,
  ROS or hardware run was performed; pre-existing working-tree changes remain.

## 2026-10-28 — Use the 3 m black enclosure in penholder

- Enabled `config/scenes/backgrounds/black_enclosure.usda` in the penholder
  scene at the world origin with identity rotation. Disabled the inherited dome
  light and selected a black ground plane, using the background's existing
  downward white ceiling strip (0.5 x 0.12 m, intensity 300, exposure 0).
- Expanded the clear horizontal interior from 2 x 2 m to 3 x 3 m by moving the
  wall centers to +/-1.525 m and extending the wall spans and ceiling. Retained
  5 cm wall thickness, 2.2 m ceiling underside, strip geometry and lighting
  attributes. Panels remain visual-only; floor collision uses the ground plane.
  Updated README to the current background path and dimensions.
- Validation: CPU launcher `--check-config` and whitespace checks passed.
  All 14 `test_placement_scene_profile.py` tests passed in `astribot_simu_il`
  with plugin auto-loading disabled and pytest addopts cleared. A CPU USD
  composition check referenced the asset at `/World/scene_background`, verified
  the 3 m clear width/depth and 2.2 m ceiling, and compared the strip housing,
  diffuser and light attributes with their pre-change values. Resolved scene
  settings select this background, disable the dome and retain the black floor.
  No simulation, rendered-image validation, ROS or hardware run was performed.

## 2026-10-29 — Illuminate penholder grippers and arm joints

- Increased the enclosure ceiling strip from intensity 300 to 30000 and added
  two white rectangular fill lights at world `(1.1, +/-1.1, 1.45)`, each
  0.8 x 0.6 m and intensity 8000. Both point toward `(0.25, 0, 1.05)` to illuminate
  gripper sides, wrist mechanisms and shoulder/elbow contours. All lights retain
  exposure 0 and unnormalized intensity. Dome lighting remains disabled; existing
  enclosure geometry, materials and source robot attributes were not changed.
- Compared several intensity settings in two bounded headless Isaac Lab/CUDA
  sessions on the RTX 3090. Both used localhost-only ROS domain 196, checked that
  the domain had no other nodes before launch, and exited with code 0. The
  preview harness reset with seed 42 and rendered a frozen initial pose without
  task stepping or SDK commands. Three robot cameras and a temporary overview
  camera were inspected; the overview camera is not part of the saved scene.
- Selected the 30000/8000/8000 setting after inspecting the rendered gripper
  holes, links and arm joint contours. In matched dark gripper pixels of the
  head image, median mean-RGB rose from 24 to 59.67 (left) and 58.0 (right).
  The final head image's maximum channel value was 237; no pixels had all three
  channels at or above 250. This is visual evidence for the stored initial pose,
  not a lighting guarantee for every future pose or camera exposure.
- Before/after head and overview images plus the capture settings are saved in
  `outputs/evaluation/penholder_lighting_20261029/`. Temporary harnesses and
  additional comparison images are under `/tmp/penholder-lighting-zvwdwyip/`.
  CPU USD comparison verified that final intensities match the selected rendered
  variant, fill directions point into the workspace and existing geometry/material
  attributes remain unchanged. Launcher configuration, whitespace checks and
  all 14 scene-profile tests passed. No real hardware was accessed. Updated
  README with the three-light configuration and tuning fields.

## 2026-10-29 — Calibrate the red marker to physical dimensions

- Measured the source GLB bounds as 0.10899999737739563 x
  0.10899999737739563 x 1.0, with the pen axis along local Z. The previous
  uniform 0.14 scale produced a 14 cm length and 1.526 cm maximum diameter.
  Set `config/assets/red_markpen.json` X/Y scales to 0.11009174576813847
  and Z scale to 0.15 for the user's measured 15 cm length and approximately
  1.2 cm diameter. The external GLB, digest, materials and physical parameters
  remain unchanged; visual and collision geometry consume the same transform.
- Updated the penholder insertion predicate's local endpoint from Z=-0.07 m
  to -0.075 m to match the calibrated geometry. Documented the calibration
  and restart requirement in README.
- Validation in `astribot_simu_il` (Python 3.10.22, NumPy 1.26.4): CPU checks
  verified local and loaded-instance extents of 0.012 x 0.012 x 0.15 m,
  endpoint alignment, source SHA-256 and a 1 mm tabletop clearance. The
  integrated launcher's `--check-config` passed. Existing scene-asset and
  task-evaluation tests reported 48 passed and 3 skipped (standalone USD
  unavailable), with plugin auto-loading disabled, pytest addopts cleared and
  cacheprovider disabled. Whitespace checks passed. No simulation, rendering,
  ROS or hardware run was performed; existing working-tree edits were preserved.

## 2026-10-29 — Restore the red marker's maximum diameter

- At the user's request, restored the red marker's X/Y scales to 0.14,
  yielding a maximum diameter of approximately 1.526 cm. Retained the Z scale
  of 0.15 for the 15 cm length and the insertion endpoint at local Z=-0.075 m.
  Updated the asset description and README to distinguish the requested
  diameter from the measured length.
- CPU geometry checks verified loaded extents of 1.526 x 1.526 x 15 cm,
  endpoint alignment, source SHA-256 and 1 mm tabletop clearance. Existing
  scene-asset tests passed (39 passed, 3 skipped: standalone USD unavailable)
  in `astribot_simu_il`, with plugin auto-loading disabled, pytest addopts
  cleared and cacheprovider disabled. Whitespace checks passed. No simulation,
  rendering, ROS or hardware run was performed.

## 2026-10-29 — Add Atlas-managed synchronous evaluation

- Added the explicit `--managed-evaluation` ROS2/Isaac Lab mode, a queued
  RawRequest control service, run/episode/step identity, retry receipts and
  immutable completed snapshots carrying all seven feedback parts and three
  RGB JPEGs. Atlas alone schedules episodes; Replay uses an exclusive lease.
- Managed steps execute exactly one 0.01 s physics step with complete six-part
  commands and no wall-clock FPS prediction. Idle GUI rendering and periodic
  measured feedback keep the process/SDK responsive without advancing physics.
  Reset restores zero joint velocity, holding modes, configured robot/objects
  and evaluator history; the continuous loop also observes later ROS resets.
- Declared configurable penholder defaults: 10 episodes, 3000 steps per episode,
  base seed 0, physics dt 0.01 and frame_skip 1. Added explicit config preflight,
  per-step success latching, timeouts, abort/error outcomes, per-episode reports
  and a batch summary. Unknown evidence is recorded separately from outcomes.
- Validation used an exact current-worktree staging copy with read-only asset
  links, `astribot_simu_il` Python 3.10.22, NumPy 1.26.4 and pytest 9.1.1.
  The focused 11-module CPU/mock regression run reported 125 passed, 2 skipped
  (standalone pxr/USD unavailable), 1 deselected. A subsequent focused run with
  the added managed gripper, snapshot-failure, report-failure, heartbeat and
  lease-retirement regressions passed 49 tests. Syntax checks passed.
  The deselected existing table_penholder launcher case fails identically in
  the untouched baseline because its scene file is already deleted; that user
  deletion was preserved. No ROS graph, real Isaac runtime/rendering, native
  WBC solve, external model, or hardware was started. DDS/camera/native and
  end-to-end batch validation remain outstanding; these tests do not certify
  the runtime integration.

## 2026-10-29 — Render managed Eval cameras only for model observations

- Managed steps advance physics with `render=False`. Lab-owned camera render products
  are reused and disabled outside snapshot capture, including GUI-only idle updates;
  headless idle does not render. Snapshot capture restores camera updates only for
  the three RGB inputs and disables them in `finally`. Replay restores live products.
- Snapshot capture publishes its already-encoded JPEG bytes to the SDK camera topics,
  so Atlas Console displays the same source images without additional rendering or
  JPEG encoding. Existing streaming-switch and subscriber checks remain in place.
- Validation: 39 managed-evaluation CPU tests passed in `astribot_simu_il`, including
  physics-step count, cached snapshots, idle throttling, byte-identical Console/model
  JPEGs, RGB/BGR preservation, failure cleanup and publication gating. No Isaac GPU,
  ROS runtime, real model, hardware or speed benchmark was run. Existing resource
  and message submodule changes were preserved.


## 2026-10-30 — GT motion test (in progress)

Added explicit motion-only managed configuration and third-person sampling at completed physics boundaries. Validation pending; no runtime success claimed.

Validation: managed evaluation tests 39 passed; empty-scene configuration check passed. Isolated domain 187 GPU run acknowledged 1113 of 1498 steps, then rejected a gripper command outside 0..100. Recording finalized through service (334 frames, 30 FPS, decoded). No full-run success claimed. Added stop-path encoder finalization following the failure. Atlas session contains the detailed evidence.


## 2026-10-30 — Random pen heading in penholder resets

- Added optional `placement.reset_yaw_range_degrees` and enabled `[-180, 180]`
  for the pen. Each reset draws a support-frame yaw offset from its configured
  flat orientation using the existing seeded RNG; the holder retains its pose
  orientation and empirical XY rows remain paired.
- Recompute rotated footprints and feasible origin limits before support and
  separation checks. Rejected position/heading draws retry within the existing
  attempt budget; geometry-based grounding retains the 1 mm table clearance.
- Validation: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest
  tests/unit/test_scene_assets.py -o addopts='' -q` reported 48 passed, 4 skipped
  (optional USD/Torch dependencies unavailable). Coverage includes real asset
  sampling across 30 seeds, reproducibility, flat headings, paired positions,
  support, separation, invalid ranges, retry exhaustion and scene immutability.
  The penholder launcher `--check-config` and `git diff --check` passed.
  System Python 3.10 required disabling unrelated pytest plugin autoload because
  the installed AnyIO plugin is incompatible with system pytest 6.2.5.
  No Isaac/ROS runtime or hardware was started; visual validation remains unrun.


## 2026-10-30 — Set red marker maximum diameter to 18.25 mm

- Set the shared red marker asset X/Y scales to 0.1674311966890439,
  giving a maximum cross-section diameter of 18.25 mm while retaining the
  150 mm length. Visual and convex-hull collision geometry use the same
  transformed vertices; friction, mass and the source GLB are unchanged.
- Validation: measured transformed source bounds are exactly
  0.01825 x 0.01825 x 0.15 m within 1e-10 m; integrated launcher
  `--check-config` passed; focused scene-asset tests reported 48 passed,
  4 skipped (optional dependencies). No Isaac/ROS runtime was started.


## 2026-11-02 — Accept horizontal top placement in penholder stage 2

- `place_pen` now accepts either `pen_across_holder_top` or the existing
  `pen_inside_holder` predicate using `mode: any`. The top alternative checks
  the pen origin in holder-local XY ±0.043 m, Z 0.063–0.078 m, and axis dot
  -0.2–0.2. Insertion bounds and ordered stage history are preserved.
- Added optional `max_axis_dot` to relative-region predicates with finite,
  range and bound-order validation. Both placements use measured holder poses;
  geometric acceptance does not prove release, contact or stable placement.
- Validation: system Python 3.10, NumPy 1.21.5, pytest 6.2.5;
  `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest
  tests/unit/test_placement_task_evaluation.py tests/unit/test_online_evaluation.py
  tests/unit/test_simulation_integrate.py -o addopts='' -q` reported 45 passed
  and 1 failed. The failure is the existing `table_penholder` experiment reference
  to absent `config/scenes/table_penholder.json`; the penholder configuration
  check passed. Tests cover both alternatives, rejected positions/tilts, moving
  holders, missing evidence, stage order and reset history. `git diff --check`
  passed. No Isaac/ROS runtime or hardware was started. Changes remain uncommitted
  because the expanded validation contains a failure.


## 2026-11-02 — Keep the pen cap facing forward within ±30 degrees

- Set the pen's reset yaw range to `[-30, 30]` and its support-frame base
  quaternion to `[0.5, -0.5, 0.5, 0.5]`. The source marker's cap occupies the
  local -Z end (the long red section below the ivory barrel); accounting for
  table yaw +90 degrees makes that direction world +X, robot forward in the
  penholder scene. The pen remains flat with geometry-based table clearance.
- Updated the existing real-asset checks for the nominal cap direction and
  sampled headings within ±30 degrees across 30 seeds. Empirical paired XY
  placement, support, separation and reproducibility checks remain covered.
- Validation: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest
  tests/unit/test_scene_assets.py -o addopts='' -q` reported 48 passed, 4 skipped
  (optional USD/Torch dependencies). The penholder launcher `--check-config`
  and `git diff --check` passed. No Isaac/ROS runtime or visual validation ran.


## 2026-11-02 — Set red marker friction to 1.0

- Changed `config/assets/red_markpen.json` physics friction from 2.0 to 1.0.
- Validation: the penholder launcher `--check-config` and `git diff --check`
  passed. No Isaac/ROS runtime was started.

## 2026-11-03 — Add ten temporary photo-based penholder layouts

- Added ten independent evaluation JSONs under
  `config/experiments/evaluation/penholder_fixed/`, ordered by the supplied
  photographs from `20261103-154119.jpg` to `20261103-154047.jpg`. Their README
  maps each config to its photo and records estimated tabletop XY and pen heading.
- Reused the existing scene, robot initial pose and task success criteria;
  `task.overrides.reset: null` selects the existing default-pose reset path,
  disabling inherited empirical position and yaw sampling. Each layout has a
  separate output directory and a one-episode managed evaluation budget.
  The standard random penholder config and runtime implementation are unchanged.
- Positions and pen headings use a per-image planar estimate from table edges
  and the existing 1.40 m by 0.70 m tabletop. Photo 01's occluded pen uses the
  visible cap and 15 cm model length. These are approximate layouts, without
  lens/parallax calibration; the holder retains its default upright rotation.
- Validation: system Python 3.10 / NumPy 1.21.5; all ten integrated launcher
  `--check-config` calls passed. CPU geometry checks verified disabled sampling,
  table/world coordinate conversion, full support, 1 mm clearance, flat pens,
  upright holders and distinct output roots. An initial axis-aligned separation
  check rejected photo 08; convex-footprint separating-axis checks confirmed
  all ten have at least 2 cm separation (photo 08: 4.95 cm), without changing
  the estimated poses. `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest
  tests/unit/test_scene_assets.py -o addopts='' -q` reported 48 passed and
  4 skipped for optional USD/Torch dependencies. No Isaac/ROS runtime, robot
  collision check or rendered-photo comparison was performed.

## 2026-11-03 — Reduce penholder head and wrist camera washout

- Retuned `config/scenes/backgrounds/black_enclosure.usda` against the supplied
  real-camera reference: ceiling intensity 30000 -> 20000, both fill lights
  8000 -> 4000. Explicit light specular contributions are 0.6 for the ceiling
  and 0.1 for each fill (previously the USD default 1). Diffuse contribution
  remains 1, exposure 0 and normalization disabled; the dome stays disabled.
  Light positions/sizes, enclosure geometry, asset/robot materials, camera
  settings and image processing are unchanged.
- Rendered eight parameter variants and independently reloaded the saved final
  configuration through the integrated launcher. All three bounded Isaac Lab
  sessions on the RTX 3090 exited with code 0. Each required an empty localhost
  ROS domain 197, reset seed 42, and captured all three cameras at the current
  fixed-layout 01 initial pose with no subsequent physics steps or SDK commands.
- In identical simulation image regions, median mean-RGB table brightness fell
  from 212.3 to 188.3 (head), 210.0 to 185.3 (left wrist), and 210.3 to 185.7
  (right wrist). Finger regions fell from 61.7 to 44.3 and 57.3 to 41.3 in the
  wrist views. Both old and new images have zero pixels with all channels >=250:
  the reproduced issue is bright, washed-out shading, not hard white clipping.
  These are 8-bit RGB statistics, not linear photometric measurements. Reference
  framing, pose and real-camera exposures differ, so this is visual tuning,
  not a camera calibration or a guarantee for all moving poses.
- Raw before/after frames, a comparison figure, parameter/ROI metadata and USD
  checks are in `outputs/evaluation/penholder_lighting_20261103/`. Temporary
  sweep harnesses/logs are in `/tmp/penholder-lighting-20261103/`. USD comparison
  verified that only light intensity/specular values changed; all prim types,
  other attribute values and relationship targets were preserved.
- Validation: 14 scene-profile tests passed; the standard experiment and all
  ten fixed-layout configurations resolve with the intended background, three
  cameras and disabled dome. `git diff --check` passed. Updated README tuning
  instructions; restarting the simulation applies this shared penholder preset.
  No real hardware or dynamics/task-success validation was performed.

## 2026-11-04 — Require insertion for penholder placement success

- Removed `pen_across_holder_top` from the shared penholder task. The
  `place_pen` stage now uses `mode: all` with only `pen_inside_holder`;
  existing insertion position/orientation bounds and pickup history remain
  unchanged. Fixed layouts, including Atlas layout 07 and image replay,
  inherit the shared task when the simulation configuration is reloaded.
- Updated the existing rotated-holder cases so pens lying across the rim
  fail, while upright insertion passes. Kept missing-evidence and reversed/
  out-of-region rejection coverage.
- Validation: 28 focused CPU task-evaluation tests passed. No ROS, simulator,
  GPU or hardware was started; historical session artifacts were not changed.

## 2026-11-17：fold_tshirt 夹持位置与闭合间隙串行对照及视频

- **入口与范围**：新增 `scripts/diagnostics/tshirt_grasp_sweep.py`、分析／视频导出脚本及同目录 README。通过既有 managed ROS 接口使用已记录的 850 步接近命令，随后设置闭合程度、保持、反馈 FK/IK 上提 20 mm、再保持；每组新建并退出独立 Isaac 进程，使用 loopback-only DDS domain 203。按用户授权关闭原有 fold_tshirt_fix 仿真，保留 Atlas 控制台，全程串行。未修改生产机器人、布料或接触参数。
- **矩阵**：11 组，包括 90／93／95.5／98／100% 闭合、95.5% 下衣服世界 X/Y 各 ±10 mm 平移，以及另两次基线重复。位置变化通过平移衣服实现，包含接近过程中的接触历史变化；初始高度和朝向不变。
- **视频与观测**：两个独立固定相机同步记录全景／右夹爪近景，20 fps、每组 247 帧。保存控制边界、cooked 凸包间隙、粒子快照、关节反力及视频时间映射；导出 11 个 H.264 单组视频、两个同步对比视频和本地视频索引。初期两次启动／重置超时及两次相机问题的尝试保留并排除；双视角须通过差异检测，避免将重复全景误标为近景。
- **结果**：固定位置的实测闭合间隙分别为 10.57／8.17／5.92／3.35／1.34 mm，对应固定局部布料区域上移 4.43／13.19／12.30／0.82／−0.57 mm；各组手腕实际上提约 19.36 mm。衣服 X−10／X+10／Y−10／Y+10 mm 对应局部布料上移 17.77／12.20／16.46／11.24 mm。三次基线五项指标完全一致。位置组机器人指令、关节／指尖反馈及已记录关节反力与基线逐帧一致，布料运动不同，与此前反作用力诊断相符。
- **验证与限制**：11 组均完成 1230 控制步、轨迹检查通过、服务器 exit code 0；2717 个单组视频帧逐帧解码，两个对比视频各 97 帧。间隙组在干预前粒子状态完全一致；所有组 22452 粒子，位置组去除预定平移后的初态残差不超过 5.1e-8 m。静态配置核对、脚本语法、已有试验拒绝覆盖、报告链接和空白检查通过；结束时 GPU 无计算进程。候选数是 6 mm 几何接近带，不是夹持力；局部带起不代表整件抓取或折叠成功，布料→articulation 反作用力问题未修复。完整产物位于 `outputs/diagnostics/tshirt_grasp_sweep_20261117/`（`index.html`、`report.md`、`summary.csv`、`validation.json`）。

## 2026-11-18：fold_tshirt 反作用力通路与实际间隙反馈实验

- **范围**：在诊断进程内增加独立碰撞壳与固定关节，原指节和碰撞壳各保留原质量及惯量的一半。成对条件只切换固定关节的 `physics:excludeFromArticulation`，比较关节链内碰撞壳与普通动态碰撞壳。没有向布料施加人为力、固定粒子或夹持附件；未修改生产机器人资源或生产配置。新增 `tshirt_reaction_probe.py`、`tshirt_reaction.py`、`analyze_tshirt_reaction.py`，为既有 sweep 增加可选反力实验矩阵。
- **通路验证**：无 ROS、零重力的六通道冲击对照中，两种壳的空载滑台均无位移，刚体载荷均使滑台位移约 −377.6 mm；布料载荷只使普通动态壳连接的滑台移动（−163.51 mm），关节链内壳为 0。证据来自实际机械运动，不依赖粒子接触力报告。
- **抓取矩阵**：11 月 17–18 日完成八组，每组新建 Isaac 进程并使用 loopback DDS domain 204。固定衣服世界 X−10 mm、初态、850 步接近命令及抬升协议。包括原模型、反力关／开及各自重复、实际间隙反馈关／开和开启反馈复测。最后一组在 agent 服务重启后续跑，未重跑或覆盖此前七组。初态 22452 粒子逐项相同，跨组跟踪相同 35 个材料粒子。
- **结果**：固定 95.5% 闭合指令时，反力关闭实际间隙为 5.912 mm，开启为 8.206–8.235 mm。共享材料区域抬升从关闭组 16.18 mm 变为开启组 9.54–16.12 mm；后者出现重复运行波动。闭合后的实际间隙反馈对齐到 5.906／5.916 mm 后，开启组抬升为 12.99／13.18 mm，相对滑移 8.18／12.74 mm；关闭组滑移为 11.69 mm，未观察到一致改善。原模型复测与上一轮所有保存粒子及位姿边界完全相同；关闭组重复和反馈空白对照也完全一致。
- **解释边界**：间隙反馈在抬升阶段 RMS 误差为 0.072／0.116 mm，最大瞬时误差 0.441／0.566 mm，未触及 100% 闭合上限。反力开启已在接近阶段造成约 2 mm 腕部位置差异；普通固定关节有约 0.54 mm 位移误差，普通刚体与 articulation 的迭代设置也不同。因此这是恢复反力通路的诊断方案测试，并非其它条件绝对相同的理想反力开关，不足以断言缺失反力无关或已修复抓取。
- **验证与产物**：八组均完成 1230 控制步、1231 状态和 78 个有限粒子快照，服务器退出码均为 0，腕部相对抬升检查通过。1976 个单组 H.264 视频帧解码通过，两个同步比较视频各 97 帧；10 项聚焦单元测试通过，配置、几何、脚本语法和空白检查通过。报告、CSV、轨迹、粒子、视频、配置及诊断源码快照位于 `outputs/diagnostics/tshirt_reaction_20261117/`，主报告为 `report.md`。

## 2026-11-19 · Isaac Lab 3.0 lite 环境

- Isaac lite 安装器采用 NVIDIA 的 Isaac Lab 3.0.0 wheel、Isaac Sim 6.2.0.0 extra 和 v3.0.0 发布的依赖覆盖文件。默认 Conda 环境为 `astribot_simu_il3`，使用 Python 3.12 和 CUDA 13.0 版 PyTorch。项目依赖声明按 Python 版本区分 NumPy 与 OpenCV。
- Docker 安装目标为 Ubuntu 24.04 和 ROS 2 Jazzy。在新环境内编译 Astribot 消息及匹配 NumPy 2 的 cv_bridge。README 记录了安装、激活和版本查询命令。
- 已核对 NVIDIA 发布索引、Bash/Zsh 语法、安装器帮助、错误参数与 Humble 环境的提前退出、Python 3.10/3.12 依赖标记、安装后检查代码的语法。在临时工作区验证了 Bash 和 Zsh 加载默认和自定义 ROS 消息目录以及缺失目录时的行为。Docker 配置留待后续，当前未执行依赖安装、ROS 编译或 GPU 仿真。

## 2026-11-19 · Ubuntu 22.04 / ROS 2 Humble 的 Isaac lite 安装

- 根据部署环境，将 Isaac Lab 3.0.0 / Isaac Sim 6.2.0 的安装目标调整为 Ubuntu 22.04 x86_64 和 ROS 2 Humble。Conda 从 conda-forge 与 RoboStack 安装同一 Python 3.12 环境的 rclpy、cv_bridge 和消息工具链，并在该环境的独立目录构建 Astribot 消息。系统 Python 3.10 的 Humble 节点使用各自的终端与消息工作区。
- 在临时目录用 micromamba 对安装器的全部 Conda 依赖做 linux-64、glibc 2.35 的 dry-run。求解成功，包含 Python 3.12.16、NumPy 2.5.5、Humble rclpy 3.3.21、cv_bridge 3.2.1 及 rosidl-default-generators 1.2.1 的 Python 3.12 构建。通过 Bash 语法和帮助检查、内嵌 Python 语法检查，以及四种系统 ROS 路径混入和未知参数的提前退出检查。未在目标容器安装软件、编译消息或启动 GPU 仿真。

## 2026-11-19 — Isaac Lab uv lite install

- Added a uv-managed Python 3.12 installation for the Astribot Humble container, with the project's common dependencies and the released Isaac Lab 3.0.0 / Isaac Sim 6.2.0.0 wheels. Both lite installers use the same NVIDIA overrides, asset preparation and post-install checks.
- The uv environment loads Humble from the Isaac Sim ROS wheel and the prebuilt CPython 3.12 Astribot overlay. SDK processes continue to load system Humble under Python 3.10.
- Verified a fresh uv interpreter and dependency resolution, script syntax and argument errors. Using the real ROS wheel and overlay, verified custom message and service serialization, RGB/BGR conversion, and a localhost-only topic and service exchange with system Python 3.10. The complete simulator wheel installation, asset download and GPU startup were not exercised.

## 2026-11-19 — Project-local Isaac uv environment

- The uv installer supports installing the Isaac runtime before fetching the robot asset submodules. It copies the compiled Humble overlay into the virtualenv and configures the shell, uv and Kit to load the same project installation. README documents optional directory-scoped activation.
- Installed 278 packages and verified module origins and loaded library paths. Ran the project backend import, ROS message serialization and camera conversion, the press_button configuration check, and one headless Kit update on an RTX 4090. Verified that Zsh selects the project environment on entry and restores the container environment on exit.
- Constrained NumPy, packaging and Newton USD schemas within the upstream override ranges. The two remaining `uv pip check` conflicts are Isaac Sim's exact fsspec and urllib3 pins versus the Isaac Lab release overrides. The asset submodules were uninitialized, so the full robot scene was not exercised.

## 2026-11-19 — ROS loading for the Python launchers

- The two standalone simulation launchers activate the current project's installed Kit ROS environment when running with its Python from a shell without ROS, or with ROS 2 and a missing cv_bridge. The process restarts with the native library paths in effect. An explicitly selected ROS domain is retained.
- Backend lookup distinguishes an absent simulator module from an import or construction failure inside that backend. Isaac argument parsing now reports its errors on stderr.
- Running the default command from a plain project Python on an isolated localhost ROS domain reached node and joint interface initialization. The installed Isaac Lab 3.0 launcher then rejected the existing camera argument. The default textured USD is also absent from the pinned descriptions checkout. Isaac compatibility and model generation are separate work.
- The factory and integrated launcher tests passed 11 cases and skipped seven cases that require user-supplied GLBs. Also verified partial ROS 2 activation and the original CLI error path.

## 2026-11-19 — Isaac Lab 3.0 runtime and pose migration

Both simulation entry points now map the requested display mode and configured
cameras to the Isaac Lab 3.0 Kit launcher. Camera capture, simulation time,
implicit drive limits and reset buffers use the 3.0 interfaces. Astribot
configuration, ROS feedback, TCP placement records and evaluation files use
WXYZ. The adapter converts at Isaac Lab reads and writes. USD Gf and the
project's pose math retain their own conventions.
[Isaac Lab migration guide](https://docs.nvidia.com/isaaclab/3.0/isaac-lab/migrating-to-3-0)
and [PhysX launcher documentation](https://docs.nvidia.com/isaaclab/3.0/concepts/isaac-sim-phys-x).

On an RTX 4090 and localhost-only ROS 2, the YAML entry point reset and stepped
the S1 base USD and read a nonblack third-person RGB frame. The integrated button
scene returned the expected 0.6 rad base yaw and dynamic-object rotations after
reset, updated a drive limit, and stepped physics. A temporary USD layer with
three test camera prims exercised RGB and JPEG snapshots. Launcher resolution
covered all four viewport/camera combinations. The GUI window and production
camera calibration were not exercised.

The focused suite recorded 258 passes, 10 skips and four missing-file failures.
This checkout lacks the default textured S1 USD and external GLBs for several
evaluation scenes. Nine skips require user assets and one requires PhysxSchema
in the standalone test process.

## 2026-11-21 — Recorded high-lift cloth backend comparison

Added `scripts/diagnostics/cloth_compare.py` with preparation, isolated native
trials, a six-condition matrix, quantitative reporting and offline video
rendering. The complete 2,430-command / 24.3-second high-lift trace supplies
measured kinematic robot boundary motion. This diagnostic starts no ROS or SDK
nodes and is not a replacement for the SDK / ROS dataset replay workflow.
Prepared input hashes, runtime versions, implementation hashes, raw sampled
vertices and failure boundaries are retained. Reports reject mismatched input
data, motion boundaries, schedules, ambiguous attempts and unrelated runtime
errors. PhysX native error events invalidate contact-overflow results even when
returned vertices remain finite.

The purple shirt uses 22,462 welded vertices and 44,568 triangles. The SimReady
cleaning-cloth USD is authored as a rigid asset; its derived surface preserves
53,641 vertices, 107,214 triangles, original dimensions and two disconnected
components. Native membrane, spring, bending and contact models differ; equal
coefficient values do not establish calibrated material equivalence. Newton
VBD uses centimetres internally with explicit dimensional conversion; XPBD
and PhysX use metres. All recorded geometry and metrics use SI units.

On RTX 4090 with Newton 1.6.1, Warp 1.17 and Isaac Sim 6.2, the default 100 Hz,
four-substep, 32-iteration matrix completed all three shirt trajectories and
the SimReady XPBD trajectory. Shirt control-step medians were 266.54 ms (VBD),
20.19 ms (XPBD) and 35.20 ms (PhysX); these include boundary and collision work
and are single-run observations. Both XPBD assets had severe initial
distortion. Shirt VBD and PhysX did not reproduce effective pickup. SimReady
VBD was nonfinite at the 0.25-second sampled check; SimReady PhysX overflowed
surface contact capacity during initialization. A separate 33,554,432-contact
probe also overflowed and approached the 24 GB device limit. Failed cases have
no full-trajectory or performance score. This is a recorded baseline and input
compatibility investigation, not a successful grasp or solver superiority claim.

Six focused CPU unittest cases passed, covering mesh welding/components,
command/trace agreement, quaternion interpolation and report rejection of
invalid or mismatched evidence. Static syntax and whitespace checks passed.
Physics tests used isolated native simulation only; no hardware, ROS replay,
robot force feedback or material calibration was exercised. Local outputs are
under `outputs/diagnostics/cloth_compare_20261121_final`; superseded probes are
kept separately for diagnosis. Existing staged work and source assets remain
untouched. Native physics failures are retained, so no completion commit is
created for this experimental baseline.

Both comparison videos were encoded and decoded successfully: 487 frames each,
20 fps, 1920 × 544, with sampled timestamps from 0 to 24.30 s. The extra initial
sample makes each container 24.35 s long. Keyframes were visually inspected;
numerical failures freeze at the last valid state and initialization failures
show an error card. `verification.json` records video hashes, trial outcomes
and unchanged source hashes. Rendering uses cached frames so an interrupted
offline batch can resume without repeating physics.

## 2026-11-21 — S1 white-cloth contact grasp and shake

Added an isolated Isaac Lab 3.0 test under `scripts/white_cloth_shake`. It
prepares the supplied centimetre-scale white USDC as an open, oriented
triangle surface in metres (13,667 vertices, 27,026 triangles, 312 boundary
edges). The two settling passes author a PhysX surface XPBD FEM asset and a
Newton VBD asset. The grasp tests reload those USD layers from disk. The S1,
black enclosure and calibrated white tabletop come from the existing project
assets. Newton's right fingertip proxies use the convex hulls of the original
S1 collision meshes.

The six-vertex material patch is selected by distance along the mesh from a
boundary vertex. IK produces a 100 Hz joint trajectory for the actual right
finger pads. After a 3 cm probe, the arm lifts 21.5 cm toward the table centre,
shakes for three cycles at 1.5 Hz, lowers the garment and releases it. Both
backends start the robot runs from the included 2-second PhysX settling
checkpoint with zero nodal velocity. This fixes the approach geometry across
GPU runs. All cloth nodes remain dynamic during grasp and release. An earlier
outward lift slipped after the probe. Independent settling can expose a
different fold and invalidate the same approach angle.

The isolated GPU runs used Isaac Lab 3.0.0, Isaac Sim 6.2.0, Newton 1.6.1 and
Warp 1.17.0 on an RTX 4090. The recorded cloth area was 1.1074 m². The mass
(199 g), thickness (1 mm), friction and bending parameters are experimental.
Both backends completed the separate settling, empty robot and probe runs,
and lifted the material patch through all three shake cycles. In the clean
replay the minimum patch rise during shaking was 188.6 mm for PhysX and
177.4 mm for VBD. The maximum patch-to-pad-centre distance was 6.5 and
12.8 mm respectively. The far hem stays largely supported by the table.
The camera comparison pairs 203 measured frames per backend at 20 fps.
All 27 focused white-cloth and existing cloth-scene CPU tests passed with the
Torch-enabled interpreter.

## 2026-11-21 — Centre grasp and shake of a 50 × 100 cm navy towel

The temporary S1 demo generates a metric GLB with a connected, two-sided
triangle surface (0.50 m², 6,771 vertices and 13,200 triangles). The scene
aligns the towel centre with the white tabletop centre and starts the lower
surface 5 mm above it. A separate placement layer gives the cloth a symmetric
52 mm fold through its material centre. Every node remains free throughout
the run. A solid box fitted to the visible top supports the cloth. The right
finger pads close across the fold and the arm and torso raise the towel. The
controller checks clearance across the entire mesh before starting three
vertical oscillations at 1.5 Hz. The test ends with a measured release.

Both Isaac Lab 3 backends passed the settle, empty-arm, probe and full-motion
checks on the same 1,191-step joint trajectory. PhysX and Newton reached
10 mm clearance for the entire towel at 3.79 s and 3.73 s, respectively.
Shaking began at 5.52 s. Minimum clearance over the three cycles was 84.4 mm
for PhysX XPBD and 30.7 mm for Newton VBD. The horizontal offsets of the
closed pads from the table centre were 6.9 mm and 7.1 mm. The paired recording
contains 239 synchronized frames per solver at 20 fps.

The assumed density is 320 g/m² and thickness is 2 mm. Newton uses one-way
MJWarp fingertip motion and full-surface VBD contacts with a proxy mass
scale of 64. The peak local edge extension relative to the flat rest mesh
was 171% in VBD and 13.3% in PhysX. These contact and fabric parameters
are experimental. PhysX recorded a transient 3.7 mm cloth-node penetration
of the tabletop on release. The focused CPU tests passed (30 tests).

## 2026-11-21 — Offline USD assets and preset-selected eval

The compiler built the 20 GLBs in the local library and six mapped repository
models. The validated catalog contains 26 metric geometry layers, 32
variant/backend physics layers, 43 distinct textures and an S1 Newton fingertip
collision layer. Eleven unconfigured assets have geometry-only status. The
builder reopens its products and checks relative references and materials.
Publication verifies the copied digests and switches the manifest atomically. A failed material build preserved
the previous version. A wet-only build from the towel geometry and a source-free
material profile preserved the inode and digest of both dry layers and the
geometry. The towel geometry SHA-256 was
`533590ad68c91580efe5379d036c40b61183ca00e26cb3b4fa529d25a06eea18`.

Headless Isaac Lab 3.0.0 ran the normal S1 environment in isolated ROS domains on
RTX 4090 GPUs. Both backends supported towel drop, overlapping-layer separation,
head joint control and repeated seeded reset with GLB reads disabled. At 100
control periods, the lowest dry towel node was 0.7510 m on PhysX and 0.7530 m
on Newton above a 0.7500 m tabletop. Both final presets gave approximately 2 mm
median separation in the fold probe. Newton reported particle contacts on both
right fingertip colliders. Dry and wet variants ran on both engines. Three
managed RGB snapshots per backend decoded successfully in headless RTX mode.

Mesh fixtures checked flat and thickened fabric, a folded sheet and a bag with
separately connected front and back walls, an open mouth and handle cutouts.
After removal of the source GLBs, the closed block deformed on both engines and
the Newton cable settled on the ground and restored its segment state. In a
separate S1 scene, cable segment centers settled between 0.75410 and 0.75412 m
on the white table and returned to their configured 0.84 m height on reset.
The coupled scene computes S1 gravity compensation in the rigid submodel because
the native full-model inverse-dynamics function rejects rod joints.

All 41 eval configurations resolved against the catalog. The ten classification
layout checks passed. Fold and classification both loaded, reset and stepped on
each backend. The physics probes verify the configured simulations. The dry and
wet material coefficients remain experimental. The runs did not estimate policy
scores or measure fabric properties.

The focused CPU regression passed 259 tests with one optional USD test skipped.
The broader host regression, excluding two modules that import removed
diagnostics and one that needs ROS cv_bridge, reported 652 passes, five skips and
three failures. The same three failures reproduced against the pre-refactor Git
index in an independent checkout. They concern a horizontal pen success
expectation, an unresolved-sublayer message assertion and replay velocity
compensation. GPU integration and CPU regression commands are in
[the test guide](../tests/README.md).

## 2026-11-23 — Managed fixed layouts in one Isaac process

The penholder, item classification and press button fixed directories each have a
`batch.json` listing the ten existing layouts in episode order. Atlas schedules
one episode per member. Simulation restores the selected joints, hold targets
and movable object states in the existing scene. An initialization tick updates
camera mounts and deformable meshes before Simulation reapplies the initial
state and captures step zero. The batch fingerprint includes the ordered member
fingerprints. Each member receives its episode report and trace. The batch
output directory receives the run summary.

Isolated ROS2/Isaac GPU tests ran all thirty layouts through Atlas
`SimulationEpisode` and `SimulationRPC`, with one Isaac process per group and
one hold step per episode. All ninety reset JPEGs decoded with visible content.
Measured movable object poses and joint positions matched the configured targets,
and measured joint velocities were zero within tolerance. Button layout 08 used
its own head pose between 07 and 09. For classification 02, the cyan part of
the deformable bear was within 0.16 pixels of its cold-start image centroid
after switching from 01. The reusable GPU reset regression also passed all
thirty layouts. The smoke test used temporary one-step budgets and exercised no
policy inference. The existing optional fingertip contact diagnostics reported
partial geometry coverage.

The focused and configuration CPU regression passed 142 tests with two optional
USD tests skipped where `pxr` was unavailable. Commands are in the
[test guide](../tests/README.md).

## 2026-11-23 — Four recorded-layout batches for Atlas

Cap pen, hit the block, put block back and swap food v2 each have a
`pi05_sync-id/batch.json` alongside their ten recorded layouts. Each batch
references `00.yaml` through `09.yaml` in order. Its members supply the
task instruction, initial joints, object placements, seed 0 and the 6,500-step
budget. Per-layout reports use the original member directories. The group
summary goes to `outputs/evaluation/<task>_fixed/batch`.

All four production configs passed Atlas Console discovery and its launch
fingerprint check. In an isolated ROS2 domain, Atlas completed ten consecutive
resets and hold steps in one Isaac GPU process per task using temporary one-step
budgets. All 40 Atlas records matched the Simulation reports, and all 120
step-zero JPEGs decoded. Joint positions, velocities and movable object poses
matched the configured resets. The four tasks have empty success predicates,
so the Atlas records report insufficient evidence at the step limit. The smoke
test used a hold adapter and did not run the VLA model. The GPU regression also
exercised the four production manifests directly. The focused Simulation suite
passed 68 tests.

## 2026-11-23 — Limit four fixed-layout tasks to 30 simulated seconds

Each of the ten pi05_sync-id layouts for cap_pen, hit_the_block, put_block_back
and swap_food_v2 now allows 3,000 managed steps per episode at 0.01 s per step.
The shipped-batch configuration test passed for all seven task groups.

## 2026-11-23 — Newton AGIPC cloth and Blender comparison

The `newton_agipc` preset uses Newton triangular shell assets and the existing
MJWarp articulation. The project implements an independent GPU version of the
paper's in-solve algebraic coarsening. Warp builds swept fine-mesh contact
candidates and bounds trial steps. CuPy assembles the FP64 sparse system. The
restriction uses a connectivity ordering, warp-local bit masks, a Green strain
increment test and affine basis enrichment. The implementation uses reverse
Cuthill–McKee ordering and removes rank-deficient affine columns for planar
aggregates. Material forces use Green-strain membrane and dihedral hinge
potentials. The CUDA solver uses block Jacobi PCG, displacement prolongation
and fine-space correction. This implementation uses regularized lagged
friction and a distance-based barrier. The scene benchmarks use each engine's
own contact and shell model.

The navy towel recorder stores per-frame solver vertices, measured link poses,
triangle indices and the trajectory hash. Blender Cycles reconstructs the
robot from link-local visual meshes, renders from one camera, and records hashes
of the motion, robot geometry and video. The comparison checks the trace phases,
frame count and original lift, retention, clearance and release criteria.

On the dry navy towel, the three runs used the same 6,771 vertices, 13,200
triangles and 1,191 joint commands. Each solver passed trial pickup, retained
the towel throughout the 200-step shake, kept the whole towel at least 10 mm
above the table throughout the shake, and released it after lowering.

| Backend | Minimum whole-towel clearance during shaking | Maximum grasp-patch slip during shaking |
| --- | ---: | ---: |
| Newton AGIPC | 94.35 mm | 0.14 mm |
| Newton VBD | 23.96 mm | 22.81 mm |
| PhysX XPBD | 84.36 mm | 0.88 mm |

AGIPC used 12 to 20,310 coarse DoFs for 20,313 fine DoFs. Of 4,764 physics
substeps, 237 reached the configured Newton iteration limit before satisfying
the stopping tolerance. The maximum edge extension relative to rest was 223.3%
at 8.72 s as the fingers opened. This peak was localized: one control step
earlier, 32 of 19,970 edges exceeded 100% extension. These results characterize
the demo's grasp behavior; validating quantitative textile strain or a paper
speedup requires separate measurements. The standard managed S1 environment
also completed a five-step dry towel drop and seeded reset with this preset.

## 2026-11-23 — StiffGIPC towel contact in Isaac Lab 3

The navy towel demo runs the official StiffGIPC 0.8.5.5 CPython 3.12 wheel as
the destination solver in Newton's staggered proxy coupler. The two measured
MJWarp fingertip transforms drive StiffGIPC affine bodies through fixed joints.
Only the rigid drivers receive positional targets. StiffGIPC computes shell
dynamics, self-contact and frictional grasping and publishes nodal positions
and velocities to the Isaac Lab deformable object after each 2.5 ms step.

The dry 2 mm shell uses 160 kg/m³ volume density, 1 MPa stretch modulus,
10 kPa bending modulus and 3 mm contact activation distance. These come from
the towel profile. The native semi-implicit solver uses the upstream performance
example's 0.05 Newton and beta tolerances. The adapter checks the input-order
FEM state after initialization and measures jaw-centre tracking error during
the run. The tabletop contact plane uses the actual Newton box height and
the cloth must stay within its finite footprint throughout.

The isolated CUDA regression checked an injected shell velocity and a rotated
jaw against the resulting native vertices. A separate 121-control-step trial
completed all 484 physics substeps and passed pickup. The comparison reuses
the existing VBD capture with matching trajectory, physics USD and render
geometry digests. Both renderings use Blender 4.2.10 Cycles.

Both full runs used 6,771 vertices, 13,200 triangles, 1,191 joint commands and
239 recorded frames. Every recorded link pose matched. StiffGIPC advanced
4,764 native physics steps. Its largest jaw-centre tracking error was 0.33 mm.
All towel vertices stayed at least 92.4 mm inside the tabletop footprint.

| Measured quantity | StiffGIPC | Newton VBD |
| --- | ---: | ---: |
| Maximum grasp-patch slip during shaking | 0.80 mm | 22.81 mm |
| Minimum whole-towel clearance during shaking | 131.99 mm | 23.96 mm |
| Final mean vertex height above the table | 169.58 mm | 22.72 mm |
| Final nearest pad-to-towel distance | 14.04 mm | 201.00 mm |
| End-of-release criterion (at least 50 mm from pads) | Failed | Passed |

Both retained the towel through all three oscillations. The StiffGIPC cloth
separated when the jaws opened and remained bunched above the table as the
arm retreated. This left it too close to the final gripper pose to pass the
existing release test. These measurements describe this material configuration
and trajectory. The native timing counter accumulated about 50.6 minutes for
11.91 simulated seconds on an RTX 4090, including an overlapping short trial
on the same GPU. The archived VBD run has no comparable isolated timing.

### 2026-11-24 — Dry navy towel robustness study

The StiffGIPC dry asset profile now drives the 10 ms shell step, 1 mm absolute
barrier, membrane and bending moduli, strain parameter and three effective
contact-pair coefficients. MJWarp still supplies measured 400 Hz robot motion.
A finite fixed mesh represents the tabletop and allows real overhang. GPU
tests exercise state handoff, a rotating jaw and a patch falling beyond the
table. The paired replay harness covers friction, material strain, grasp
offsets, mass, PCG tolerance, higher shake frequency, tabletop drag and fold.
The artifact-backed regression counts failed draws and Newton caps.
See the [replay protocol](STIFFGIPC_TOWEL.md).

## 2026-11-24 — Four-slot managed rigid evaluation

The managed Isaac entry point accepts one or four environments. A four-slot reset binds each native clone to its own episode, seed, scene-local poses, evaluator and trace. The v2 service validates the complete active command set before stepping physics. Per-episode videos sample the completed 100 Hz physics clock at 30 FPS and include the terminal frame. Camera snapshots and videos reuse rendered frames at coincident boundaries. The three existing camera topics also serve env 0, and twelve identified ROS streams serve the four-slot Console.

The ten original penholder layouts ran in three waves on an RTX 4090 with the Atlas dual-WebSocket hold policy, reaching their 2000-step budgets. All ten reports agreed with Atlas and all ten videos had 601 frames at 30 FPS. With a matched 214-step budget, four serial episodes and one four-slot wave had matching seeds, resolved physical inputs, evidence status and terminal steps. Across all 215 sampled states, maximum scene-local translation error was 1.37 mm, maximum orientation error 0.032 rad, and maximum non-gripper joint error 1.44e-6 rad. These are observations for this scene and GPU. At ordinary non-sampling steps the render count was zero. Simultaneous video or snapshot reads shared one render per physical boundary. Twelve-JPEG p95 round trips exceeded the 50 ms PoC target. See the Atlas development log for the evidence location and timing breakdown.

The affected Python test modules passed 195 tests with three USD-dependent skips in the host environment. The Isaac Python environment passed 194 with four skips for external GLB fixtures or PhysxSchema. A broader run passed 216 tests, skipped three and failed five. Four failures require previously removed put-block-back or swap-food layout files. The rotated-pen fixture also fails on the unmodified HEAD predicate and test. The current task definition and scoring thresholds were preserved.

## 2026-11-24 — Wooden seal return scene

The wooden seal experiment uses the shared fixed S1, recorded pose 2 and white
evaluation bench. Pad sizes and positions were estimated from the table outline
and pad contours in head frame 0 of `real_eval-put_seal_back-pi05_sync-id`,
episode 0. The three green pads and the blue pad provide fixed contact surfaces.
The seal starts upright on the left pad. Its 90 g mass and the friction
coefficients are simulation estimates.

Built physics layers against the published seal and pad geometry. The launcher
resolved the scene in ordinary and managed configuration checks. In an isolated
PhysX run, all three cameras returned RGB frames at their configured sizes.
The seal moved less than 0.1 mm over 100 idle steps and a second reset restored
the initial object positions. The reference and simulation head views showed
brighter pad colors with the supplied textures. This scene has no scoring
predicates or recorded grasp validation.

## 2026-11-24 — Wooden seal fixed batch

The fixed batch follows head frame 0 of episodes 00–09 of
`real_eval-put_seal_back-pi05_sync-id`. The annotations retain the table
corners, object bounds and source frame digest for each layout. The pads are
kinematic rigid bodies so a reset can reposition them and the seal can rest on
their collision surfaces. All ten layouts share the S1, table, task instruction
and 4500-step per-episode budget.

An isolated Isaac/PhysX run verified ten successive resets and the three RGB
cameras in one instance. A second run stepped each layout 100 times and checked
that each pad stayed within 0.1 mm of its target and the seal within 4 mm.

## 2026-11-24 — Wooden seal scene color calibration

Calibrated the two pad face textures and the wooden seal against the episode 0
head-camera reset frame. The seal uses a second UV set for the base color so
the handle and disk can carry distinct wood tones while sharing the original
normal map. Rebuilt the three geometry layers and verified their visual and
collision meshes against the previous catalog. The six PhysX and Newton
physics layers matched their previous contents byte for byte.

A fresh Isaac Lab reset loaded the published USDs. Across the three green
pads, the blue pad and the seal disk, the mean absolute difference between
real and rendered median RGB values in interior sample regions fell from
25.5 to 1.1 on the 8-bit scale. The blue pad measured (125, 147, 156) against
(124, 146, 156) in the real frame. The seal disk measured (164, 127, 98) in both.

## 2026-11-24 — Wooden seal recorded robot pose

The wooden seal task now references the pose 2 preset directly. The single
experiment and all ten fixed batch members resolve torso, arm, head and
gripper targets equal to frame 0 of `real_eval_init_pose_2.hdf5`.

## 2026-11-24 — Covered hammer clearance

Reduced the hit-the-block hammer's uniform USD scale from 0.174 to 0.160.
At the recorded placements, the original hammer mesh touched the cover in
all ten layouts. The closest triangle-to-triangle distances at reset now range
from 1.69 to 3.42 mm. The regression checks the hammer's extent in the
selected cover's frame and its clearance above the tabletop.

All ten Isaac Lab PhysX resets produced the expected poses and three camera
views. After 35 hold steps, lifting both covers left the hammer on the table
in every layout.

The completed 18-by-10 campaign contains 214,380 native steps. All 120 friction
sweep replays passed the 1.5 Hz task and both appearance limits. The asset
baseline passed the combined convergence gate 8/10. Its two capped steps
occurred during release of the 192 g towel. The lower-pad-friction 0.3/0.3/0.3
group passed that gate 10/10. With the asset contact pairs, strain rate 30 passed
both stretch targets in one of ten replays. Higher-frequency shaking, drag and
fold passed their combined task and quality checks 0/10, 10/10 and 0/10.
The measured asset regression therefore remains red.

## 2026-11-25 — Build with blocks fixed batch

Built five textured rigid-body assets from their pinned GLBs with the USD catalog compiler. Each profile bakes a uniform metric scale and supplies a dynamic convex-hull collider for PhysX and Newton. The ten synchronized recordings provide six starting pieces per episode, including two instances of the cube. The fixed scene inherits the evaluation bench and the task selects recorded S1 pose 1. The layout annotations link each source HDF5 to the decoded head-frame hash, table corners, piece outlines and registered supplementary views.

Checked all five new catalog records, their layer and texture hashes, all ten standalone configs and the managed batch. In one isolated PhysX instance, each reset restored the six target poses and recorded joints and returned RGB from all three cameras. Over 50 steps holding the initial joint targets the largest piece displacement was 1.32 mm. The new batch regression passed. The wider fixed-batch suite also reported two existing budget mismatches in cap pen and wooden seal. Policy inference and automatic success scoring were outside this check.

## 2026-11-30 — Blue microfiber towel dimensions and fixed resets

Surveyed 1,320 head-camera samples from ten flatten-towel recordings. Episodes 00 and 02 exposed both hems in 21 frames. Their episode-balanced median was 27.53 × 59.40 cm on the calibrated 0.750 m tabletop. The rebuilt 27.5 × 59.5 cm mesh has 3,040 vertices and 5,846 triangles. Two independent two-gripper lifts gave pad-center spans of 56.2 and 56.6 cm. The independent RGB-D plane estimate gave a pooled towel median of 26.96 × 58.98 cm.

Refit the ten nodal states and their table placements. Median frame-0 silhouette IoU rose from 0.478 to 0.805 in the registered projection and from 0.466 to 0.682 in the direct managed PhysX camera. The ten resets had zero intersecting triangle pairs and a minimum nonincident clearance of 2.565 mm. With the original physics settings, 20 held steps produced a median 60.7 mm RMS nodal displacement and new intersections in four layouts. The saved folds provide a frame-0 match and continue to move under simulation.

The managed config check passed. The two requested unit-test files returned 18 passes and three failures. The wooden-seal and cap-pen step expectations and the button-layout joint-name mock also failed with the previous USD catalog. Measurements, per-layout checks, layer hashes and both real-camera overlays are in [the Stage 1 report](../outputs/flatten_towel_align/dimension_report.json).

## 2026-11-30 — Three physics engines for the fixed towel layouts

Published the blue towel's dry backend settings and the blue and navy native material profiles. The 36 catalog geometry hashes match Stage 1. PhysX now takes separate friction and damping settings. The VBD cloth solver sizes contact buffers for the shell and uses SDF edge and face contacts on the four S1 pads. The native StiffGIPC solver reads the selected cloth profile, drives the same four pads from MJWarp, and builds the finite support from the named, transformed tabletop panel. Both Newton cloth solvers use one-way robot coupling.

Ran all ten recorded states on GPU 0 in the development container, with loopback ROS domain 175. Each run restored the saved vertices with zero velocity and held joint targets through 100 camera-free steps of 10 ms. The median PhysX 20-step nodal displacement fell from 60.7 mm to 21.7 mm. At one second the median nodal displacements were 22.2 mm for PhysX, 22.0 mm for VBD and 27.5 mm for StiffGIPC. The corresponding median horizontal centroid displacements were 1.90, 1.17 and 1.62 mm. All 3,030 sampled meshes had zero intersecting triangle pairs, and all vertices stayed above the tabletop. The largest change in registered silhouette occurred as the folds settled after reset.

Each engine also ran a separate dual-gripper lift and spread on a controlled pair of folds in the same unpinned towel. The two grasped patches spread by 61.9, 63.0 and 63.5 mm against a 64 mm command. The material line joining the crests lengthened by 4.0, 14.8 and 23.7 mm, respectively. The rest of the increased span came from opening the folds.

All three batch config checks passed. The requested unit suites returned 76 passes with 11 unrelated cases deselected. Additional asset, deformable scene and USD topology tests returned 78 passes and three skips. Six live StiffGIPC integration tests passed. Its offline navy campaign assertion failed on archived material fields, and the newer navy archive recorded one capped step where the gate requires zero. The [measurements](../outputs/flatten_towel_engines/stage2_hold_benchmark.json) include the static holds and controlled grasp checks. The [comparison sheet](../outputs/flatten_towel_engines/stage2_hold_comparison.jpg) shows the static holds. Policy completion over the full 12,000-step budget was outside these measurements.

## 2026-11-30 — Recorded flatten-towel trajectory, episode 00

Replayed the recorded 100 Hz position targets through Atlas, Astribot SDK simulation capture, the loopback ROS2 managed service and Isaac Lab. Each trial uses its engine's fixed layout, including the measured nodal state and clearance. The single-layout reset now refreshes the head camera and deformable skin before returning the first observation. StiffGIPC uses a private process working directory for native timing output throughout managed execution and releases its mesh cache on reset.

The real head camera shows the first lift at 4 s, a hanging towel at 15 s, a two-handed spread at 32 s and a laid-down towel at 36 s. Five calibrated flat sightings span 49.899–53.890 s. The comparison covers reset through 55 s and pairs each of the 1,651 recorded head frames with the nearest real image. The contours use a common blue-pixel mask. Projected mesh areas use the calibrated table plane.

The original StiffGIPC trial produced 2,907 solver states and hit its 1,000-iteration cap five times before an Atlas step exceeded its 90 s deadline. A VBD trial with eight substeps, higher friction and higher edge stiffness threw the cloth off the panel. These trials remain in the replay output for audit.

With a 5 ms native timestep, a stiffer shell and a softer jaw drive, StiffGIPC passed the first pinch but reached the iteration cap four times at the late press. That trial ended at step 5,293. Reducing pad friction to 0.35, increasing friction smoothing to 0.005 and setting the jaw weld strength to 500 kept the measured maximum jaw error to 1.59 mm. The complete trial used 11,000 native solves, with 2.183 Newton iterations on average, a maximum of 57 and zero cap hits. All vertices stayed above the panel. Its maximum centerline extension from reset was 6.12 mm.

The final VBD trial captured its CUDA graph on all 5,500 dynamic steps. Increasing panel contact stiffness and cloth damping reduced worst penetration from 7.40 to 0.37 mm. Mean flat-phase silhouette IoU rose from 0.001 to 0.073. All three engines missed the early real lift and the later right-hand grasp. The comparable five-frame real flat footprint was 0.1472 m² with mean spans of 27.8 × 60.4 cm. VBD reached 26% of that area and StiffGIPC 19%.

PhysX retained friction 0.65, bend stiffness 600 Pa, linear damping 5 and 16 substeps. The matched 16-substep damping-9 replay lowered overall high-frequency nodal motion from 0.700 to 0.659 mm but reduced the flat footprint from 49.0% to 38.6% of real, lowered flat-phase IoU from 0.141 to 0.051 and increased worst penetration from 3.05 to 3.81 mm. Damping 5 produced the best flattening among the measured PhysX runs. It still exhibited jitter and transient sinking at the late press. The separate eight-substep trial at the original contact offset kept worst penetration to 0.42 mm and reached 31.2% of the real area.

Each selected engine returned 5,501 joint states including reset and consumed the same 5,500 real SDK position payloads. The selected USD layers and fixed-layout parameters were verified against the published catalog and source layouts. The [replay report](../outputs/flatten_towel_replay/ep00_replay_report.json) includes per-frame silhouette overlap, nodal measurements and engine-specific solver diagnostics. The [eight-frame comparison](../outputs/flatten_towel_replay/ep00_three_engines_keyframes.jpg) and [three-engine video](../outputs/flatten_towel_replay/ep00_three_engines_overlay.mp4) show the remaining grasp and unfolding errors. End-to-end timings include ROS, rendering and periods of shared GPU 0 use.

The selected PhysX outer command returned 124 after the SDK saved its terminal data. The StiffGIPC outer command returned 143. Independent checks matched every recorded command and every returned position to each managed physics trace, and decoded the four final videos through frame 1,651. An additional one-step native shutdown probe exposed an Atlas ROS teardown error. A 100-step repeat exited successfully and released both the managed timing directory and the solver asset cache. All three fixed batch config checks passed. The requested engine and managed suites passed 80 tests, and the separate fixed-layout selection passed one test with 11 deselected.

## 2026-12-01 — Full Isaac Lab PhysX-to-Newton physics backend migration

Migrated the Isaac Lab simulation stack in `astribot_simulation` off PhysX (`isaaclab_physx`, `PhysxCfg`, `PhysxSchema`, `omni.physx`, `physics_sim_view`, `physx_xpbd`) onto a unified Newton physics backend (`newton`, `newton_vbd`, `newton_agipc`, `newton_stiffgipc`), while preserving non-Isaac simulators (`mujoco`, `genesis`, `maniskill`), Atlas managed-evaluation RPC/batch contracts, and unmodified Git LFS S1 USD sources.

Upgraded `src/sim_assets_tools/newton_robot.py` to compile all 17 collidable S1 links into `astribot_s1_newton_collisions.usd` (4 fingertip SDF convex-hull meshes at `newton:sdfMaxResolution=96` plus 8 cylinder and 5 sphere analytic colliders with exact local rigid transforms) and deactivate all legacy `collisions` scopes. Unified `asset_catalog.py`, `usd_physics.py`, and `build_usd.py` on `ASSET_PRESETS = ('newton',)` using `NewtonCfg`, `NewtonSDFCollisionAPI` (`newton:sdfMaxResolution=128`), and kinematic rigid bodies for static/kinematic coupler targets. Added lazy Open3D quadric decimation (`MAX_COLLISION_TRIANGLES = 16_000`) inside `usd_physics.py` for high-poly rigid `sdf`/`triangle_mesh` physics layers only (leaving all 36 `*_geom.usd` files and visual meshes untouched); this eliminates the Warp 1.17.0 `tile_bvh.h` 2,048-entry shared-memory stack overflow (`CUDA error 700`) observed on `wooden_seal` (651k tris) and `purple_plate` (133k tris), preserves sub-0.2 mm surface fidelity and open vessel cavities, and cuts `wooden_seal` builder finalization from 4.80 s to 0.43 s.

Updated `physics_preset.py`, `towel_contacts.py`, `astribot_isaaclab_env.py`, `managed.py`, `towel_replay.py`, `grasp_diagnostics.py`, all 33 evaluation YAMLs under `config/experiments/evaluation/`, alignment/benchmark scripts, unit/integration tests, and docs (`README.md`, `docs/EVAL_SCENE_SUPPORT.md`, `tests/README.md`). Key runtime fixes verified on RTX 4090: `MJWarpSolverCfg(integrator='implicitfast', use_mujoco_contacts=False, iterations=20, ls_iterations=30, njmax=4096/2048, nconmax=1024/512)` with `NewtonCollisionPipelineCfg(broad_phase='explicit', reduce_contacts=True)`; `NewtonCfg(bvh_constructor_geometry='lbvh')`; `VBDSolverCfg(rigid_body_particle_contact_buffer_size=32768)`; one-way rigid-to-cloth coupling (`proxy_relaxation=0.0, mass_scale=64.0`) across all surface scenes to prevent two-way VBD impulses on S1 body cylinders from destabilizing MJWarp; multi-world `/World/envs/env_[^/]+/` coupler selectors, `@clone`-wrapped `spawn_newton_s1`, and Python `int` `soft_contact_max` in `full_pad_contacts`; and native MJWarp `GraspDiagnostics` with zero-contact empty-slice guarding against Warp 1.17.0 `wp_array[0:0].numpy()` `TypeError`.

Static and CPU checks (`astribot-dev`): `git diff --check` clean; global audit for `isaaclab_physx|PhysxCfg|PhysxSchema|omni.physx|physics_sim_view|physx_xpbd` across `src/`, `config/experiments/`, `scripts/`, `tests/`, and `README.md` leaves only the intentional negative test in `tests/unit/test_towel_three_engines.py`. All 10 migration-relevant unit test suites passed (261 passed, 3 skipped, 0 failed); the broader non-pyarrow unit suite reported 548 passed, 15 skipped, and 14 pre-existing unrelated failures (excluding 10 pyarrow-dependent placement-analysis files, 2 files importing removed `scripts.diagnostics`, and 8 pyarrow fixture errors in `test_initial_pose.py`). All 8 fixed evaluation batch manifests passed `--managed-evaluation --check-config` for both `num_envs=1` and `num_envs=4` (16/16).

Isolated RTX 4090 GPU verification (`ROS_LOCALHOST_ONLY=1`, isolated `ROS_DOMAIN_ID`, headless): all 36 rebuilt catalog assets and the 17-link S1 overlay finalized in Newton with zero warnings (10/10 GPU SDFs active, S1 collider transform error ~1e-16 m). All 8/8 fixed evaluation batches (`build_with_blocks`, `cap_pen`, `hammer_under_box`, `penholder`, `press_button`, `wooden_seal`, `item_classification`, `flatten_towel`) passed 80/80 consecutive resets and 240 RGB camera views. Integration scripts `usd_scene_eval classification newton`, `usd_towel_eval newton --cameras`, `usd_towel_eval newton --variant wet`, and `usd_deformable_smoke` (`prepare`, `newton`, `s1_cable`) all passed. Parallel 4-env managed waves passed for rigid (`penholder_fixed`, 12 RGB cameras), coupled VBD cloth (`flatten_towel_fixed`, CUDA graph captured), and coupled volume+SDF (`item_classification_fixed`). Live `GraspDiagnostics` passed 40/40 steps (`status=ok`, peak jaw squeeze force 152.26 N, 31 zero-contact steps plus an explicit zero-contact step) and a vertical pen drop settled 6.36 cm below the rim inside hollow `yellow_penholder`. Known caveats: `fold_tshirt` (44,568 triangles) passes 40 flat steps (peak 22,374 per-body contacts, zero buffer overflows) and 40 `hold_patch`+release steps, but its full 650-step randomized drop reset (`hold_steps=250, settle_steps=400`) still diverges to NaN during late settling; additionally, MJWarp ignores `ImplicitActuatorCfg.joint_velocity_limit`, so gripper motion shaping relies on `joint_target_filter` and `parallel_linkage`.


## 2026-12-02 — Newton/MJWarp 25-DOF PD, filter & dry-friction real-robot alignment across 7 fixed sync-id tasks

Calibrated `config/astribot_s1/simulation_isaaclab_param.yaml` for the 400 Hz Newton/MJWarp `implicitfast` backend (`dt=0.01`, `physics_substeps=4`) against real S1 evaluation recordings at `/mnt/nfs_share/temp-data/real_eval_records/` across all 7 rigid fixed `pi05_sync-id` tasks (`build_with_blocks_fixed`, `cap_pen_fixed`, `hammer_under_box_fixed`, `item_classification_fixed`, `penholder_fixed`, `press_button_fixed`, `wooden_seal_fixed`). Every verification episode ran through the full `Atlas -> SDK (simulation_capture=True) -> loopback ROS2 -> astribot_simulation_integrate.py --managed-evaluation` pipeline with SHA-256 command attestation, preserving both grippers' `parallel_linkage` fingertip-perpendicularity configuration (`PerpP95` 0.34–0.77 deg across all 13 completed runs).

Added optional non-negative `friction` (`dof_frictionloss`) validation and propagation to `src/astribot_envs/astribot_isaaclab_env.py` (`_validate_joint_control`, `_create_robot_config`, `configure_joint_control`) and optional `armature`/`friction` merge support in `src/simulation_config/robot_profile.py`. Identified MJWarp's regularized dry-friction creep damping (`B_mjwarp ~ 1000 * (m_link + armature)` within the default `solref/solimp` cone, matching live Newton traces to 0.33–1.08 mrad) to reproduce real torso and head directional hysteresis (`torso_1..4` friction 8/10/10/24 Nm, `head_1..2` friction 4.8/2.5 Nm with armature 0.8), calibrated arm joint stiffness against real contact deflections (high shoulder stiffness 1500–3400, medium elbow 1800–2800, compliant wrist 1000–1680) with band-limited lead-lag command filters (`time_constant_s` 15–36 ms, `velocity_lookahead_s` 42–55 ms) to cancel ZOH/actuator lag without amplifying SDK velocity noise, and tuned symmetric gripper proximal drives (`stiffness=450, damping=5.0, effort_limit=6.0, velocity_limit_sim=16.0, armature=0.025, velocity_lookahead_s=0.006`) while keeping `parallel_linkage` untouched.

Full-episode results (`outputs/newton_pd_align_20261202/`):
- **Train split (6 completed baseline tasks + `classify00`)**: 20-DOF body RMSE `7.37 -> 5.97 mrad` (-19.0%; torso -20.7%, head -19.7%, ArmL -17.3%, ArmR -18.9%), Left/Right TCP 3D RMSE `12.7 -> 10.5 mm` / `10.1 -> 8.6 mm`, gripper free-space RMSE Left `1.27 -> 0.34 pp` (-73%) / Right `0.33 -> 0.11 pp` (-67%), with all 22/22 actuated joints improved. Additionally, `classify00` completed all 6,030 steps without NaN (baseline crashed at step 4,928; valid-prefix body RMSE `6.83 -> 5.69 mrad`, GripL `7.27 -> 2.23 pp`).
- **Held-out validation split (6 unseen episodes: `blocks04`, `button07`, `cappen00`, `hammer04`, `penholder02`, `seal01`)**: 20-DOF body RMSE `7.01 -> 5.50 mrad` (-21.5%; torso -24.4%, head -20.1%, ArmL -18.8%, ArmR -20.0%), Left/Right TCP 3D RMSE `12.9 -> 10.0 mm` (-22.5%) / `9.7 -> 7.4 mm` (-23.7%), with all 20/20 body joints improved and `PerpP95` 0.34–0.60 deg. (`classify08` hit the same pre-existing `item_classification` VBD/SDF scene NaN around step 5,000+ in both baseline and tuned configs.)
- **Checks**: 133/133 unit tests passed (`test_joint_filter.py`, `test_isaaclab_torso_control.py`, `test_isaaclab_gripper.py`, `test_managed_evaluation.py`, `test_experiment_yaml.py`); 8/8 fixed evaluation batch manifests passed `--managed-evaluation --check-config`; zero-override production YAML verification on `cappen00` matched `cand_final`.

## 2026-12-02 — Newton VBD cloth contacts and crumpled T-shirt resets

`deformable_geometry.py` validates cloth contact settings and converts target pair friction to Newton shape friction. `towel_contacts.py` applies separate tabletop and fingertip materials and enables edge and face contacts on the four S1 pads. `physics_preset.py` passes the soft-contact, self-contact and friction settings to VBD. The pre-Kit solver configuration in `towel_vbd_cfg.py` loads without importing `pxr` or `newton`. The one-way solver and its per-body contact buffer are in `towel_vbd.py`.

Both dry profiles use self-collision, pad contacts and a 4 mm soft-contact gap. Both evaluations use four physics substeps per 10 ms step.

| Published setting | [Blue microfiber towel](../config/assets/blue_microfiber_towel.json) | [Fold T-shirt](../config/assets/fold_tshirt.json) |
| --- | --- | --- |
| Areal density (kg/m²), iterations | 0.38, 32 | 0.18, 48 |
| `tri_ke_pa` / `tri_ka_pa` / `tri_kd` | 70000 / 70000 / 0.0018 | 35000 / 35000 / 0.0006 |
| `edge_ke_nm` / `edge_kd` | 0.0022 / 0.00035 | 0.00025 / 0.00005 |
| Particle radius, self-contact radius, self-contact margin (mm) | 1.5, 2.5, 3.0 | 2.1, 1.2, 3.6 |
| Cloth / tabletop / pad friction, friction epsilon | 0.55 / 0.45 / 1.6, 0.0015 | 0.30 / 0.22 / 2.2, 0.0012 |
| Contact stiffness / damping (tabletop, pad, soft) | 2500000 / 2, 400000 / 1.5, 120000 / 0.05 | 2500000 / 2, 500000 / 1.5, 100000 / 0.05 |
| Physics USD SHA-256 | `63f23d47d03e4ce87da1bf2e1ec985842fd1ba7f33f44a521e789624f198e879` | `750c2ae8da0369f9a5976211063207ba229a6ecdc29af71b8a608a8304d4c744` |
| Geometry USD SHA-256 (unchanged) | `95698f809f0473c4ac50f1a327833f5e398b55b512e0972efd6efc9c81e07324` | `440ac660f4453bb7872ea211333a3b918b435b539555ad46b7551fceb77a6295` |

The shirt uses a 5 mm rest-shape contact exclusion radius and a topological filter threshold of 2. In the towel micro-benchmark, candidate `c7_ke400k_r15` (cloth/tabletop friction 0.40/0.20) spread the cloth 63.09 mm at 98% closure and 63.30 mm at 96%. Its 100-step holds on layouts 00–02 had median RMS displacement of 29.94 mm and zero below-table samples. The published shirt (`r8a_m36_e50`) stayed finite through the 650-step drop and 100 subsequent steps on seeds 0–2. The scripted 355-step hem fold lifted the patch 11.66 cm with 7.55 mm pinch slip and reduced the footprint by 22.97%. Minimum clearance was −0.189 mm and peak single-edge stretch was 1730.71% during the fold. [Towel measurements](../outputs/cloth_tuning_20261201/towel_r2/c7_ke400k_r15/metrics.json) · [Shirt measurements](../outputs/cloth_tuning_20261201/tshirt_r8/r8a_m36_e50/metrics.json)

The four closed-loop `pi05` sync episodes reached their step budgets. Atlas recorded `evidence_insufficient` for all four because the tasks have no success predicates.

| Episode | Steps | Measured result |
| --- | ---: | --- |
| [`flatten_towel` 00.yaml](../outputs/cloth_tuning_20261201/towel_pi05_round4_ep00/metrics.json) | 12,000 | 6 lifts above 15 cm, peak height 51.22 cm. Peak/final projected hull area 48.1%/25.1% of flat, mean nodal jitter 0.200 mm. Minimum clearance +0.927 mm, zero below-table samples. |
| [`flatten_towel` 01.yaml](../outputs/cloth_tuning_20261201/towel_pi05_round4_ep01/metrics.json) | 12,000 | 4 lifts above 15 cm, peak height 66.21 cm. Peak/final projected hull area 65.7%/18.0% of flat, mean nodal jitter 0.151 mm. Minimum clearance −0.061 mm, three below-table samples. |
| [Flat `fold_tshirt_fix`](../outputs/cloth_tuning_20261201/tshirt_pi05_eval/flat_ep00) | 6,500 | Peak height 8.11 cm, final XY span 57.84 × 57.41 cm, minimum clearance −0.786 mm. |
| [Crumpled `fold_tshirt`](../outputs/cloth_tuning_20261201/tshirt_pi05_eval/drop_ep00) | 6,500 | Used 100 hold + 200 settle steps. The lowest node started 125.86 mm above the tabletop. Peak height 67.46 cm, final XY span 28.29 × 42.34 cm, minimum clearance −0.388 mm. |

[The production task](../config/tasks/fold_tshirt.json) now sets `hold_steps=80` and `settle_steps=280`. The 300-step schedule took about 66–71 s. The 650-step resets took 152.78, 183.25 and 151.99 s on seeds 0–2, exceeding Atlas’s 120 s `simulation.timeout_s`. A separate seed-0 reset with the 360-step schedule took 75.94 s, or 81.63 s including the three-camera step-0 snapshot. All 22,462 nodes were finite and inside the usable tabletop footprint by at least 76.86 mm. The lowest node was 1.97 mm above the panel, 182 nodes were within 3 mm, and the crumpled shirt reached 26.28 cm high.

In `astribot-dev`, the six focused unit files returned 208 passed, 10 skipped and 3 previously documented failures (wooden seal and cap pen step budgets, press-button joint-name mock). All three managed configuration checks and `git diff --check` passed.

## 2026-12-03 — Full 35-asset Newton physics & RTX rendering audit and USD pipeline fixes

Audited all 35 active scene assets in `/home/zihengkang/assets/usd/` (`atx_chassis_rj45`, `rj45_blue_cable`, `white_table`, and 4 deformables excluded from edits) after the PhysX-to-Newton migration, targeting both interpenetration (`穿模`) under Newton/MJWarp and unrealistic rendering (`渲染不真实`) under Isaac Sim 6.2 RTX (notably `jitui` in `item_classification` and `bigai` in `cap_pen`).

Root causes & pipeline fixes:
- **Collision geometry & MJWarp contact compliance (`src/sim_assets_tools/usd_physics.py`)**:
  - Replaced raw high-poly `convex_hull` meshes (4k–1.55M verts) with greedy max-error bounded hulls (`_build_convex_hull`, `<= 128` verts seeded by AABB/diagonal extrema + `NewtonMeshCollisionAPI` `newton:maxHullVertices = 128`), and enforced `<= 64` verts *after* `_clip_convex_to_aabb` in `_author_convex_decomposition` (`newton:maxHullVertices = 64`), eliminating Newton's Qhull `"Qt TA60"` arbitrary-order truncation (`2.5–8.0 mm` shrinkage reduced to `0.11–1.18 mm`, `0.00 mm` flat-base error).
  - Fixed `_apply_sdf_attrs()` to author `newton:sdfPadding = band` alongside `newton:sdfNarrowBandInner/Outer`, shrinking SDF bounding boxes from Newton's default `±0.10 m` padding down to tight bands (`bigai` voxel `1.91 -> 0.41 mm`, `wooden_seal` `0.98 mm`, `yellow_penholder` `1.05 mm`, dishes `1.28–1.30 mm`, plates/`lanzi` `1.72–1.88 mm`).
  - Added `_apply_light_body_mjc_attrs()` (`mjc:priority = 2`, `mjc:solref = (0.005, 1.0)`, `mjc:solimp = [0.95, 0.995, 0.0005, 0.5, 2.0]`, honoring the `2 * dt_sub` 400 Hz stability floor) for dynamic rigid bodies `<= 25 g` (`bigai` 3 g, `whiteboard_pen_nocap` 14 g, wooden blocks 13.6–15.9 g, `blue_cylinder` 18 g, `red_markpen` 20 g), preventing lightweight bodies from collapsing under compliant S1 fingertip contacts (`solref = 0.015`).
  - Preserved exact unmodified `UsdGeom.Mesh` (`approximation = 'none'`) on non-rectangular `/Asset/Supports/panel_*` (`blue_mouse_pad`, `green_mouse_pad`) so `_spawn_newton_support_usd` deactivates duplicate `/Collision` prims and avoids thin-disc convex-hull normal flips.
- **Material & normal fidelity (`src/sim_assets_tools/usd_geometry.py`, `src/simulation_config/scene_assets.py`)**:
  - Extended `asset.material` schema with `clearcoat`, `clearcoat_roughness`, `base_color_scale`, and `base_color_matrix`; omitted `clearcoat` when `<= 0.0` and removed dangling `inputs:clearcoatNormal` attributes on `UsdShade.Material` prims.
  - Decoupled overridden scalar `metallic`/`roughness` from GLB `MetalRough` texture channels (preventing `MetalRough.b = 1.0` metallic warnings and `MetalRough.g * roughness` unintended multiplication) and fixed `inputs:roughness` scalar fallback when `MetalRough` is active.
  - Repaired zero-length / degenerate vertex normals on both authored-normal and computed-normal mesh paths (eliminating 3,850 bad normals on `white_box_cover`).
- **Per-asset config updates (`config/assets/`) & rebuilds**: Updated 14 configs (`bigai`, `jitui`, `donut`, `hamburger`, `purple_plate`, `pink_plate`, `lanzi`, `blue_bone_dish`, `green_bone_dish`, `wooden_seal`, `blue_button`, `white_box_cover`, `yellow_penholder`, `hammer`) and rebuilt all 30 affected rigid assets in `/home/zihengkang/assets/usd/`.

Verification (CPU + RTX 4090 GPU 0, `DISPLAY=` unset, `ROS_LOCALHOST_ONLY=1`):
- **Static & unit checks**: `35/35` active assets passed `validate_asset` + `inspect_geometry` + `inspect_physics` with `bad_normals = 0`, `dangling_ccn = 0`, `over64_coacd_parts = 0`. Added regression tests in `tests/unit/test_scene_assets.py`; `pytest -o addopts='' -q tests/unit/test_scene_assets.py tests/unit/test_build_usd_prune.py tests/unit/test_managed_evaluation.py tests/unit/test_deformable_scene_objects.py` returned `154 passed, 3 skipped, 0 failed`. All `7/7` rigid fixed evaluation `batch.json` manifests passed `--managed-evaluation --check-config`. `git diff --check` clean.
- **Newton/MJWarp physics**: All 28 dynamic rigid assets settled on the tabletop within `<= 0.61 mm` (`jitui` `+2.21 -> +0.61 mm`, `bigai` `+0.02 mm`, `donut` `-0.02 mm` stable). Container drops: `wanjuzhu` in `purple_plate` `+7.91 -> +0.56 mm`, `jitui` in `lanzi` `+2.23 -> +0.81 mm`, `baozi` in `lanzi` `+0.17 mm`, `donut` (8-part CoACD) in `pink_plate` `-0.14 mm` (`max_ncon = 662`, zero buffer overflow vs 1,588 with 24 parts), `red_markpen` in `yellow_penholder` (tight-band SDF) `+0.02 mm` (`max_ncon = 113`), `blue_cylinder` in `blue/green_bone_dish` `+0.01/+0.00 mm`, `hammer` under lifted `white_box_cover` `0.00 mm` drift, `whiteboard_pen_nocap` smooth insertion into `bigai` at `0.0/0.3/0.7 mm` radial offsets. Real S1 fingertip SDF 15 N pinch: `bigai` `+14.15 -> +0.79 mm` (`+0.40 mm/side`), `hammer` handle `+0.88 mm`, `pen` shaft `+0.38 mm`, `red_markpen` `+0.53 mm`, `blue_cylinder` `+0.33 mm`, `wooden_cube` `+0.19 mm`, `yellow_penholder` `+1.53 mm`.
- **Live Isaac Sim 6.2 RTX fixed scenes (`head_rgbd`, 50-step settle)**: All 6 tested fixed scenes (`item_classification_fixed`, `cap_pen_fixed`, `penholder_fixed`, `press_button_fixed`, `hammer_under_box_fixed`, `wooden_seal_fixed`) settled finite and clean, with Real-Eval RGB error reduced 54%–84% (`jitui` `[147,67,20] -> [130,76,32]` vs Real `[124,79,42]`; `bigai` `[139,21,23] -> [111,14,18]` vs Real `[104,20,22]`; `purple_plate` `[93,81,126] -> [142,134,156]` vs Real `[156,145,174]`; `blue_button` `[11,181,197] -> [47,119,164]` vs Real `[58,125,159]`; `yellow_penholder` `[182,147,25] -> [175,118,43]` vs Real `[168,123,46]`) and matte PBR restored on `hamburger` and `white_box_cover`.

## 2026-12-03 — `blue_microfiber_towel` Newton VBD folded-state self-contact tuning

Tuned the Newton `SolverVBD` self-contact parameters of `blue_microfiber_towel` (`dry` variant in `config/assets/blue_microfiber_towel.json`, rebuilt via `python -m src.sim_assets_tools.build_usd --config config/assets/blue_microfiber_towel.json --geometry /home/zihengkang/assets/usd/blue_microfiber_towel_geom.usd --variant dry`) to suppress sustained multi-layer self-excited jitter on the 10 fixed folded layouts (`flatten_towel_fixed/pi05_sync-id/00..09.yaml`) without sacrificing dual-arm grasp stability or layer thickness:

- **Parameter changes (`config/assets/blue_microfiber_towel.json` `variants.dry`)**:
  - `vbd_self_contact_radius_m`: unset (default `0.0025`) -> explicit `0.0025` (preserves exact `2.5 mm` physical layer thickness and pinched double-layer jaw grip).
  - `vbd_self_contact_margin_m`: unset (default `0.003`, only `0.5 mm` / `1.2×` shell) -> `0.0045` (`1.8×` detection radius, `2.0 mm` buffer gap, raising isotropic per-substep truncation cap from `765` to `1147.5 mm/s` while staying below the `5.30 mm` flat-grid non-incident distance and keeping buffers overflow-free).
  - `vbd_soft_contact_ke`: `120000.0` -> `10000.0` (12× softer VBD Gauss-Seidel self-contact conditioning; sweeps showed `ke >= 15k` still sustained limit cycles on at least one layout while `ke <= 3.5k` + `r = 2.2 mm` caused 12 self-intersections and slip under the `400k` dual-arm pinch).
  - `vbd_soft_contact_kd`: `0.05` (~1.6% critical damping for `2.045e-5 kg` vertices) -> `0.6` (~66% critical damping at `ke = 10k`, avoiding overdamped discontinuous `gap_rate < -1e-6` Hessian switching).
  - `vbd_topological_contact_filter_threshold`: unset (default `2`) -> `1` (eliminates sharp 2-ring crease/hem self-intersections without false flat-cloth contacts and cuts solver initialization from `9.03 s` to `1.84 s`).
- **Verification (published USD, zero runtime overrides, `astribot-dev`, RTX 4090, `ROS_LOCALHOST_ONLY=1`)**:
  - **Unit & config checks**: Added self-contact solver assertions in `tests/unit/test_towel_three_engines.py`; `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -o addopts="" -q tests/unit/test_towel_three_engines.py tests/unit/test_deformable_scene_objects.py tests/unit/test_scene_assets.py tests/unit/test_managed_evaluation.py` returned `243 passed, 3 skipped`; `--check-config` passed on `flatten_towel_fixed/pi05_sync-id/batch.json` and `blue_microfiber_towel.yaml`.
  - **10-episode parallel static hold (`num_envs=10`, `spacing=8 m`, `5.0 s`)**: vs baseline, worst-episode steady `v_rms` (`4–5 s`) dropped `14.70 -> 1.36 mm/s` (10.8×; median `5.82 -> 0.80 mm/s`), worst `2–5 s` `p2p p95` dropped `3.502 -> 0.595 mm` (5.9×; `4–5 s` worst `0.118 mm`, median `0.065 mm`, 9/10 episodes `< 0.10 mm`), worst steady `hf_jitter` dropped `0.0578 -> 0.0063 mm` (9.2×), `v_max` stayed at `552.1 mm/s` (zero truncation-ceiling hits vs `765.0 mm/s` baseline), Open3D self-intersections `0/0/0` across all 10 episodes, contact buffers `24/32` vertex and `42/64` edge (`0` overflows), `min_clear = 1.400 mm`. Separate 12-second hold (`1200` steps, 10 envs) confirmed sustained decay (`8–12 s` worst `v_rms = 1.22 mm/s`, worst `hf_jitter = 0.0053 mm`, `si = 0/0/0`).
  - **Dual-arm grasp & control scenarios**: `grasp.py` two-fold pinch/lift/spread completed with `0` self-intersections (`cloth_span_increase = 61.4 mm`, `max_patch_span_backstep = 0.86 mm` vs baseline `1.57 mm`, `centerline_arc` `381.6 -> 380.9 mm` with zero over-stretch); neat double-layer hold kept exact `2.500 mm` gap, `0` self-intersections, `hf_jitter = 0.00003 mm`; flat single-layer hold stayed `p2p_max = 0.000255 mm`.
  - **Closed-loop VLA policy evaluation (`pi05_sync-id_20261203_091404_007` vs baseline `pi05_sync-id_20261202_115035_006`, `memory_pi` `ckpt-51320` on `10.11.5.2:8000`, 10 fixed layouts × 12,000 steps in 4-env managed batch)**: `10/10` episodes completed cleanly (`aborted = 0`, `error = 0`, `10/10` 3,601-frame demo videos intact; total 3-wave wall time `9,251 s` vs `9,657 s` baseline, `-4.2%`). Pre-contact folded bounding-box velocity RMS median dropped `24.57 -> 1.47 mm/s` (`16.7×`; `ep02` `114.59 -> 1.80`, `ep05` `90.26 -> 0.85`, `ep04` `47.81 -> 5.43`, `ep07` `39.93 -> 2.44 mm/s`) and high-frequency 2nd-diff jitter median dropped `0.1335 -> 0.0055 mm` (`24.3×`). Closed-loop manipulation/flattening metrics also improved across the 10 layouts: mean final `deformation_rms_m` `126.5 -> 119.1 mm`, mean final XY footprint coverage `53.8% -> 61.1%`, mean final height `80.9 -> 69.1 mm`, mean `between_fingers_candidates > 0` steps `703 -> 1,075` (`+52.9%`), `inside_hull_particles > 0` steps `1,823 -> 1,594` (`-12.6%`), and `0/10` off-table/table-penetration incidents (`min_zmin >= 0.750 m` vs `1/10` dipping to `0.709 m` in baseline).

## 2026-12-04 — `rj45_blue_cable` light articulation contact stiffness fix (Fix 1)

Investigated left-gripper right-finger (`astribot_gripper_left_Link_R11`) sticking observed in `plug_in_ethernet_cable_fixed` (`outputs/evaluation/plug_in_ethernet_cable_fixed/pi05_sync-id/00..03/pi05_sync-id_20261203_115054_003/`). In the pre-fix published `rj45_blue_cable_default_newton_phys.usd` (SHA-256 `033cb106c87e7d49a8c152fae495331b5632d42b3bbc51fb818a700752456b82`), `_author_articulation()` did not author MJWarp contact stiffness attributes on lightweight articulation links (`PlugBody` 4.2 g, `PlugLatch` 0.35 g, `CableSeg_0..7` 0.61 g, `CableTail` 5.4 g — all `<= 25 g`), leaving them at `mjc:priority = 0` so S1 fingertip contacts (`mjc:priority = 1`, `solref = [0.015, 1.0]`, `solimp = [0.90, 0.96, 0.001, 0.5, 2.0]`) won every tie-break and let pinched links sink `1.4–2.4 mm` into the fingertip SDF, catching on the chamfered fingertip bevel and sticking/dragging on release.

Changes:
- **`src/sim_assets_tools/usd_physics.py`**: Extended `_apply_mjc_contact_attrs()` to support uniform `mjc:solmix` (`Sdf.ValueTypeNames.Float`), added `_apply_light_articulation_link_mjc_attrs()` (`mjc:priority = 1`, `mjc:solmix = 100.0`, `mjc:solref = (0.005, 1.0)`, `mjc:solimp = [0.95, 0.995, 0.0005, 0.5, 2.0]` for links with `mass <= 0.025 kg`), and applied it in `_author_articulation()`. Matching `priority = 1` with `solmix = 100.0` yields `mix = 100/101` (~70× stiffer `solref ≈ [0.0051, 1.0]`, `solimp ≈ [0.9495, 0.9947, ...]`) against S1 fingertips while preserving S1 rubber friction (`max(1.4, 0.3/0.6) = 1.4`), and keeps `priority = 1 < 2` so `atx_chassis_rj45` (`priority = 2`, socket friction `0.15`) and `white_table` (`priority = 2`) retain priority.
- **`src/sim_assets_tools/build_usd.py`**: Updated `inspect_physics()` (`body_type == 'articulation'`) to require `mjc:priority`, `mjc:solmix`, `mjc:solref`, and `mjc:solimp` on every link collider with `mass <= 0.025 kg`.
- **`tests/unit/test_plug_in_ethernet_cable_fixed.py`**: Added unit and published-asset regression tests (`test_articulation_light_links_author_stiff_mjc_attrs_and_skip_heavy_links`, `test_published_rj45_cable_usd_uses_stiff_light_articulation_contacts`).
- **Asset rebuild**: Rebuilt `/home/zihengkang/assets/usd/rj45_blue_cable_default_newton_phys.usd` in `astribot-dev` (new SHA-256 `9b1e54acb68edcc6542d3249e0d4e8b411c37ca44d09491fb2dac619b8459509`; `rj45_blue_cable_geom.usd` and all other assets unchanged).

Verification (`astribot-dev`, RTX 4090 GPU 0, 400 Hz `implicitfast`, `use_mujoco_contacts=False`, `cone='elliptic'`, `impratio=10.0`, `iterations=40`, `ls_iterations=40`, `reduce_contacts=True`):
- **Static & unit checks**: `git diff --check` clean; `tests/unit/test_plug_in_ethernet_cable_fixed.py` `7 passed`; combined suite (`test_plug_in_ethernet_cable_fixed.py`, `test_scene_assets.py`, `test_build_usd_prune.py`, `test_managed_evaluation.py`) `136 passed, 3 skipped, 0 failed`; `--managed-evaluation --check-config` passed on `config/experiments/evaluation/plug_in_ethernet_cable_fixed/pi05_sync-id/batch.json`.
- **Isolated live Newton/MJWarp BEFORE vs AFTER**:
  - **S1 fingertip SDF pinch + release on `PlugBody` (EP 01/03 gravity vector)**: At `15 N` / `30 N`, `min_pad_gap` improved `7.05 -> 10.47 mm` / `5.36 -> 10.26 mm`, `max_pen_R` dropped `1.40 -> 0.40 mm` / `1.75 -> 0.47 mm`, negative-X bevel contacts on `R11` dropped `272 -> 0` / `115 -> 0`, post-release rightward drag dropped `+26.08 -> +0.26 mm` / `+26.22 -> +0.19 mm`, `200 ms` post-release drop changed from stuck (`1.8` / `1.2 mm`, `contact@200ms = True`) to natural free-fall (`154.5` / `153.2 mm`, `contact@200ms = False`), and resolved contact params confirmed `solref = [0.0051, 1.0]`, `solimp = [0.9495, 0.9947, 0.0005, 0.5, 2.0]`, `friction = 1.4`.
  - **S1 fingertip SDF pinch + release on `CableSeg_0` (`0.61 g`, 3 depths `z_plug = 114 / 120.5 / 126 mm` × `15 / 30 N`, priority-2 shelf)**: `max_pen_R` dropped `1.38–1.63 mm -> 0.31–0.40 mm` (~4× reduction), `min_pad_gap` improved `1.78–3.90 mm -> 3.62–5.63 mm`, hold velocity stayed `<= 0.04 m/s`, post-release drag `<= 0.38 mm` (vs up to `+4.32 mm` before), `200 ms` drop `140.5–167.7 mm`, `contact@200ms = False`.
  - **Production `atx_chassis_rj45` insertion & `white_table` settle**: All 3 offsets (`[0, 0]`, `[+0.4, +0.4]`, `[-0.4, -0.4]` mm) seated to `14.99–15.00 mm` with latch deflection `-10.89°` to `-11.37°` and preserved socket contact `solref = [0.005, 1.0]`, `friction = 0.15`; tabletop settle remained finite and quiet (`min_z = 0.75467 m`, `max_lin_vel = 0.117 mm/s`). Full closed-loop VLA policy evaluation remains to be re-run to confirm behavior on full trajectories.

## 2026-12-04 — Metric scale baking for all 22 non-metric GLB/USD assets and scene scale cleanup

Eliminated split asset/scene scaling across the asset library so all 37 configured assets in `config/assets/*.json` ship metric-scale GLB and USD geometry with `source_transform.scale == [1, 1, 1]` and no duplicate object-level `scale` overrides in fixed scene configs.

Changes:
- **Lossless metric GLB baking (22 assets)**: Wrapped root scene nodes in a glTF 2.0 `CalibratedMetricRoot` scale node (preserving the binary chunk byte-for-byte, child node names, and matrices; backups of the 21 external GLBs saved outside `/home/zihengkang/assets/` at `/home/zihengkang/astribot-il3/assets_pre_metric_backup_20261204/`):
  - **14 previously scene-scaled assets**: `bigai` (`0.045`), `whiteboard_pen_nocap` (`0.127`), `white_box_cover` (`0.21`, in-repo `config/assets/meshes/white_box_cover.glb`), `hammer` (`0.16`), `green_cube` (`0.084`), `blue_bone_dish` (`0.15`), `green_bone_dish` (`0.148`), `blue_cylinder` (`0.052`), `pink_plate` (`0.201`), `hamburger` (`0.108`), `donut` (`0.124`), `blue_mouse_pad` (`0.215`), `green_mouse_pad` (`0.215`), `wooden_seal` (`0.11`).
  - **8 previously `source_transform.scale`-scaled GLBs**: `purple_plate` (`panzi.glb`, `0.2`), `red_markpen` (`[0.14678899435751797, 0.14678899435751797, 0.15]`), `yellow_penholder` (`0.12`), `wooden_cube` (`0.029`), `wooden_foundation_cube` (`0.091`), `wooden_long_cube` (`0.09`), `wooden_short_cube` (`0.056`), `wooden_triangle` (`0.053`).
- **Asset profiles & USD catalog (`config/assets/*.json`, `/home/zihengkang/assets/usd/`)**: Updated `source.sha256` and set `source_transform.scale = [1, 1, 1]` on all 22 configs; scaled `surfaces.top` (`position` and `usable_bounds`) by `0.215` on `blue_mouse_pad.json` and `green_mouse_pad.json`; rebuilt only those 22 rigid USD assets in `astribot-dev` via `src.sim_assets_tools.build_usd` (leaving all deformables, articulations, `white_table`, and other published layers unchanged). Unconfigured `white_box.glb` (reference source for `white_box_cover.glb`) remains untouched.
- **Scene & test/script updates**: Removed duplicate object-level `scale` fields from `config/scenes/{cap_pen_fixed,hammer_under_box_fixed,put_block_back_fixed,swap_food_v2_fixed,wooden_seal_fixed}.yaml` (retaining intentional bench-footprint `table.scale`); updated metric interior-bound check in `tests/unit/test_real_eval_fixed_layouts.py` (`hammer_under_box`) and relative `wooden_seal` scale (`0.115/0.11`) in `scripts/joint_align/whole_body_25dof_pd_filter_alignment_test.py`.

Verification (`astribot-dev`, RTX 4090 GPU 0, `DISPLAY=` unset, `ROS_LOCALHOST_ONLY=1`, `ROS_DOMAIN_ID=199`):
- **Static, parity & config checks**: `git diff --check` clean; all 37 `config/assets/*.json` passed `validate_asset` with `source_transform.scale == [1, 1, 1]` and `0.00e+00` baked vertex/normal error. BEFORE-vs-AFTER pose/bounds parity across all 92 evaluation experiments and 5 fixed scenes passed with `max_pose_world_err = 8.894e-10 m`, `max_bounds_world_err = 3.322e-09 m`, and `scale == [1, 1, 1]` on every non-table object. `--managed-evaluation --check-config` passed on all 10 1-env batch manifests, all 7 4-env rigid batch manifests, and standalone `wooden_seal.yaml` / `penholder.json` / `item_classification.json`.
- **Unit tests**: `test_scene_assets.py`, `test_build_usd_prune.py`, `test_managed_evaluation.py`, `test_deformable_scene_objects.py`, `test_plug_in_ethernet_cable_fixed.py`, `test_real_eval_fixed_layouts.py`, `test_fixed_layout_batch.py` returned `174 passed, 3 skipped, 8 failed` (all 8 failures are pre-existing: deleted `swap_food_v2_fixed`/`put_block_back_fixed` experiment dirs, `penholder_fixed` task stages mismatch, `wooden_seal`/`cap_pen` 4000-step budget mismatch, and press-button mock `joint_names`; `cap_pen` and `hammer_under_box` fixed-layout tests passed; with `HOME=/home/zihengkang`, `test_penholder_reset_is_seeded_supported_and_separated` passed and `test_real_white_panel_geometry_and_scaled_objects` passed all geometry/pose checks before hitting pre-existing `yellow_penholder` `sdf` vs `convex_decomposition` assertion).
- **Live isolated Newton/Isaac Sim 6.2 RTX verification**: `tests/integration/fixed_layout_reset.py` passed all 60/60 episodes across all 6 active affected fixed suites (`cap_pen`, `hammer_under_box`, `wooden_seal`, `build_with_blocks`, `penholder`, `item_classification`) with exact reset poses and 3-camera RTX frames. 0.5 s (200 steps @ 400 Hz) production Newton/MJWarp (`use_mujoco_contacts=False`, `lbvh`) gravity settle across all 5 newly scale-baked scenes (`cap_pen_fixed`, `hammer_under_box_fixed`, `wooden_seal_fixed`, `put_block_back_fixed`, `swap_food_v2_fixed`) settled finite and clean with `<= 0.13 mm` penetration across all 14 newly baked assets.
