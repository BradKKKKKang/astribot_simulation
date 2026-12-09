# Managed synchronous evaluation

Atlas owns the batch and episode schedule. Simulation owns robot/object reset,
one physics step, measured snapshots and config-defined task evaluation.
The default integrated launcher is continuous. `--managed-evaluation` selects
ROS2/Isaac Lab control and starts paused, with no free-running physics.

## Transport and identity

Use `astribot_msgs/srv/RawRequest` at `/simulation/evaluation/control`. Both string
fields contain JSON; no message submodule changes are needed. Requests use
`schema_version: 1`, `op`, `request_id`, and optionally `payload`.
`describe`, `heartbeat`, and the single-environment `get_catalog` require only
the first three fields. Batch operations require `run_id`, `episode_id`,
`step_id`, and `config_fingerprint`. Studio scene requests use the identity
rules below.

Responses contain `schema_version`, `request_id`, `status` (`accepted`,
`completed`, or `error`) and either `result` or
`error: {code, message, execution_uncertain}`. An accepted response is only a
queue receipt. Repeat the identical request with the same ID to poll completion;
reusing an ID with different content is an error. Recent completed responses are
cached (128 receipts); an older ID is explicitly rejected without re-execution.
The ROS callback only queues work. The Isaac main thread performs reset, step,
camera reads and report writes. Heartbeat works independently of physics.

`describe.result` contains `managed: true`, the configuration fingerprint,
`dt: 0.01`, `frame_skip: 1`, `evaluation: {episodes, max_steps, seed}`,
`task: {name, instruction, success_configured}`, seven feedback `parts`, and
`state: {run_id, episode_id, step_id, phase}`. Part descriptions contain
`joint_names`, `dof`, `position_unit`: radians (`rad`) for torso/arms/head,
`percent` for the two grippers, and `m,m,rad` for the fixed chassis.
The fingerprint covers the resolved launch configuration, including output and
initial pose. For a fixed layout batch it also covers the ordered list of member
fingerprints. A changed configuration requires a new connection/run.

Each `pi05_sync-id/batch.json` lists `00.yaml` through `09.yaml` in recording order.
Each member supplies one fixed reset in the same instantiated
scene. `describe.result.evaluation.layouts` contains one
`{name, fingerprint, seed}` entry per episode. Episode 1 selects entry 0.
The batch uses the first member to construct the scene and the selected member
to restore joints, place movable objects and evaluate the episode on reset.
Fixed reset advances one initialization physics tick to refresh camera mounts and
deformable meshes, then restores the member's joint and object state with zero
velocities. The first observation has `step_id=0` and `sim_time_s=0`.

## Operations

- `reset`: step 0, episode starting at 1, `payload: {seed}`. Fixed batches
  take the selected layout's seed. Other experiments use their configured base
  seed plus episode ID minus one. The first reset starts a new
  run; subsequent resets require the preceding episode to be terminal. Robot
  root pose, joints, velocities, holding targets, objects and evaluator history
  reset together. Initial pose and task predicates come from the task config.
- `step`: next consecutive step number, `payload: {dt: 0.01, commands,
  capture_images: false}`. `commands` contains exactly the six non-chassis
  parts, each with ordered feedback `joint_names`, finite `position` and
  `velocity` arrays. Gripper positions use 0–100 percent; other positions use
  radians. Partial batches, stale identities and wrong dt are rejected before
  physics. Exactly one `sim.step()` runs. FPS prediction is disabled.
- `snapshot`: current completed step, empty payload. Captures all three RGB
  images without physics advancement. Repeated full snapshots at that identity
  are immutable. Request this between chunks; ordinary step receipts can omit
  images. Reset always captures images.
- `stop`: current or in-flight step; optional `payload: {reason: "aborted"}` or
  `"error"`. Cancels queued work, prevents subsequent steps and finalizes a
  running episode. An already executing physics step may complete, then stops.
- `heartbeat`: returns alive, configuration fingerprint, monotonic time and
  current state; no physics. An optionally supplied mismatching fingerprint is
  rejected. Clients pin the returned fingerprint and, once their run starts,
  verify the owner in state.
- `replay`: `payload: {enabled: true|false}`, episode 1, step 0. Acquire only
  while idle/stopped, before creating the SDK. Release with the same owner.
  Replay enables the ordinary continuous ROS command path. Pause retains the
  lease; release follows SDK teardown on completion/Stop/failure. Released owner
  IDs are retired and cannot acquire again under a new request ID. A repeated
  release of a retired owner (or repeated Stop of a retired Eval owner) returns
  completed without changing the current owner, even with a new request ID.
  Full identity/fingerprint and operation payload validation still apply. Eval reset is
  rejected while Replay owns control. Eval stop releases its lease; the
  simulation remains paused until a new explicit owner starts. Releasing Eval
  synchronizes legacy targets to measured joints with zero velocity, so Replay
  holds the completed boundary while its SDK initializes. Ownership changes
  discard queued legacy reset/object commands.

## Interactive scene operations

`describe.result.interactive_scene_ops` lists the operations supported by a
single environment. Waves advertise an empty list. `get_catalog` returns the
published asset summary immediately and validates a fingerprint when supplied.
The other five operations run on the simulation thread in idle, stopped, ready,
or terminal phase. Supply the configuration fingerprint. Optional run, episode,
and step IDs must match the current boundary.

- `get_scene` returns the scene specification, measured scene state, joints,
  and the three mapped images. With `capture_images: false` it skips capture.
- `set_object_poses` accepts a `poses` mapping of movable object names to
  world poses in XYZ + WXYZ order or support placements. A support placement
  includes a named `frame`, local `xy`, and `grounding: "geometry_min"`.
  Orientation can use `quaternion_wxyz` or `yaw` in radians. Optional
  `clearance` is in meters. `settle_steps` accepts 0 through 100 physics ticks.
- `randomize_scene` returns the seed, sampled world poses, and resulting state.
  Omit `objects` and `surface` to use the task reset when configured. Ad-hoc
  sampling accepts `min_separation` in meters and `yaw_range_degrees`.
- `reset_robot` restores the initial robot pose and preserves movable object
  poses, articulation joints, cloth nodes, and cable segments. `reset_scene`
  also restores the configured object layout and accepts world-pose overrides
  in `layout`. Both accept `interactive_eval: true` with the active `run_id`
  in ready or terminal phase to restart the same episode at step zero with
  measured feedback, a fresh evaluator, and all three images.

Scene edits refresh the snapshot at the current step. A new snapshot request
ID reads that edited boundary. Reusing an earlier request ID retrieves its
original receipt. Use `capture_images: false` on edits to skip optional images.

Single-environment snapshots include `scene_state`. The ROS2
`/simulation/scene_state` topic carries the same measured robot links, object
poses, and articulated object links as JSON in `std_msgs/String`. Its physics
clock includes initialization and settling ticks. Publication is subscriber
gated, throttled to 30 Hz, and refreshed immediately after teleports and resets.
Subscribed SDK cameras can also receive display previews at up to 10 Hz between
requested image captures.

## Snapshots and outcomes

Reset/step/snapshot completion returns `result.snapshot` with `snapshot_id`,
`config_fingerprint`, run/episode/step IDs, `sim_time_s = step_id * 0.01`, seven
measured `joints` (names, position, velocity), actual initial object
`reset_layout`, evaluator `evaluation`, and `terminal: {done, reason}`.
`images` maps `cam_high`, `cam_left_wrist`, `cam_right_wrist` to
`{encoding: "jpeg", data_base64, width, height}`, or is empty for a step without
image capture. Images and joints belong to the same paused physics boundary.
Camera render products and annotators stay allocated throughout the managed
session. Headless idle does not render; GUI idle uses `NO_RENDERING` to pump
events, and snapshots temporarily restore rendering. Do not disable/re-enable
the underlying Hydra textures: this invalidates RGB render variables on the
supported Isaac Sim 4.5 path. Snapshot capture validates RGB shape before JPEG
encoding and publishes nothing if any camera is unavailable.
Atlas retains its desired/WBC observation-state semantics and associates that
state with the matching acknowledged boundary. Repeated ROS feedback while
paused keeps SDK liveness; it is not a new snapshot or physics step.

Evaluator `failed` and `unknown` are nonterminal. `passed` latches success and
prevents further steps in that episode. Reaching `max_steps` yields timeout
unless that same step passed. A Stop accepted before completion takes priority
over a newly observed pass and reports aborted/error with done=true; an already
latched terminal result is retained. Reasons are `success`, `timeout`, `aborted`, or
`error`; nonterminal reason is null. Evidence status is recorded separately,
so timeout with unknown evidence cannot be counted as success. Native,
communication or physics errors are execution failures, not task failures.
An uncertain execution error requires stopping the faulted run.

Each terminal episode writes its own report and updates the batch summary
immediately. Reports include owner/episode/config identity, seed, actual reset
layout, environment steps, simulated duration, wall time, evidence and reason.
In a fixed batch each snapshot, episode report and summary entry includes the
selected `layout`. Episode reports and traces use each member's `output.root`.
The batch manifest supplies the root for the run summary. A CLI `--output-dir`
override places that summary under the supplied root and member outputs under
its per-member-name subdirectories.
Simulation never starts the next episode. GUI/application exit finalizes an
active episode as aborted. Legacy Empty reset is ignored with a warning during
an Eval lease; object reset returns an error and direct joint commands are
ignored. The managed service is the authoritative completion interface.

## Validation limits

CPU tests cover queue/retry/conflict behavior, stale and partial requests,
one-step execution ordering, reset isolation, terminal latching, cancellation,
Replay exclusion and reports. Actual Isaac cameras/physics, ROS2 DDS transport,
SDK/WBC state alignment, and full model-driven batches require isolated runtime
validation. A GUI-paused/stopped Isaac timeline fails a requested step promptly
rather than entering Isaac's blocking timeline-resume path.

## Four rigid environments

Start the managed Isaac entry point with `--num-envs 4` and a rigid evaluation experiment or fixed-layout batch. A v1 `describe` announces `num_envs` and `managed_rpc_versions`. Four-slot writes use schema version 2. The batch owner pins the fingerprint and wave ID. Reset allocates consecutive episodes to env IDs starting at zero. Each step supplies commands for exactly the previously active IDs and advances the shared scene by 0.01 simulated seconds. The next wave begins once every allocated member reaches a terminal boundary. Snapshot and receipt polling leave the physical clock paused.

Each member writes its episode report, diagnostic trace and three separate 30 FPS videos (`head.mp4`, `left_wrist.mp4`, `right_wrist.mp4`) beneath its output root under `<model>_YYYYMMDD_HHMMSS_NNN/episode-XXXXXX/`. Sampling follows completed steps 0, 3, 7, 10 and so on. The final step is included once. Stream paths, frame count, FPS, last step and encoder errors appear in the report under `demo`. Rendering is shared at a physical boundary, including a synchronous model snapshot on that step. The simulation publishes slot JPEGs on `/astribot_camera/env_{i}/{camera}/color_compress/compressed` with run, wave, episode, env and step in the message header. The default camera topics continue to mirror env 0.
