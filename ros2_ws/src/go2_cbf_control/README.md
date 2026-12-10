# World-frame CBF

The controller defaults to `circle`. Select the experimental footprint controller
with the launch argument `cbf_formulation:=footprint`.
The supplied configuration uses four body-corner circles at `(0.22, ±0.14)` and
`(-0.27, ±0.14)` m, plus a head circle at `(0.3183, 0)` m in `base_link`.
Each has a 0.20 m radius; `footprint_d_margin_m` is added to each radius.
Configure 1–8 points using matching `footprint_x_m`, `footprint_y_m`, and
`footprint_radius_m` arrays. Solver capacity is derived from the point count.
Inspect `/cbf/debug_markers` in RViz and check leg coverage before hardware use.
These initial circles can be conservative and are not a validated gait envelope.

Footprint mode requires the C++ world-state node and a valid aligned angular
velocity from `/estimated_velocity`; it rejects snapshots without a valid yaw
rate. It jointly filters planar body-frame velocity derivatives and yaw
acceleration, including the configured yaw command slew limit. The angular
rate is the world-vertical component of the aligned angular velocity; treating
it as heading rate is a planar approximation when the robot is tilted. The
tracking time constant and relative objective weight are configurable with
`footprint_yaw_tracking_tau_s` and `footprint_{x,y,yaw}_weight`. It skips the output
deadzone for accepted solutions so it does not invalidate QP constraints.
Fallback still holds the previous command briefly, then slews to a stop; neither
the tracking model nor the fallback is a collision-free guarantee.

Each obstacle/circle pair has a bounded slack; its penalty is normalized by
the number of pairs before pruning. Diagnostics report original and retained
constraint counts and workspace capacity. With `cbf_trace:=true`, record
`/cbf/footprint_trace` along with `/cbf/solve_trace`; the analyzer
shows footprint circles, per-pair margins and slack, and a translational QP
slice at the recorded yaw acceleration. Validate performance and clearance in
recorded replay and simulation before low-speed hardware trials.

Circle QP settings retain their existing names (`d_margin_m`, `gamma1`,
`gamma2`, `tracking_tau_s`, `slack_penalty`, `max_cbf_slack`, and
`solver_time_limit_s`). Footprint mode uses the corresponding `footprint_`
parameters. Obstacle selection, command limits, and the publish deadline are
shared. The configured margins are 0.3 m for circle and 0.1 m for footprint.

A preliminary laptop replay of a crowded-environment bag produced many
infeasible or iteration-limited solves with these circles and zero slack. The
replay approximated yaw commands and was not a hardware test. Tune using
footprint traces and measured tracking response before enabling it on the robot.

The snapshot definition and available trace messages have changed. Rebuild the messages
and all dependent packages on every ROS host before running the updated nodes.

The C++ launch can add short-lived rear obstacle memory with
`cbf_obstacle_memory:=true` (disabled by default). Its defaults are 10 cm
cells, 2 m radius, 3 s lifetime, and 100 cells; configure
these under `cbf_world_state` in `config/cbf_control.yaml`. Up to 16 remembered rear
points are added to the existing 64 QP points. Cells expire after 3 s without
a new observation; distance and capacity limits can also remove them. Record
`/cbf/memory_trace` with `cbf_trace:=true` to inspect memory in CBF replay.
For live RViz visualization, add a **PointCloud2** display for `/cbf/debug_memory`
with best-effort QoS. Set the style to squares and size to 0.1 m to show stored
cells in `cbf_world` at 10 Hz;
the topic is available when obstacle memory is enabled.
Memory points inside a robot-oriented 0.44 × 0.28 m nominal stance rectangle
are cleared; its half dimensions are configurable with `memory_footprint_half_length_m`
and `memory_footprint_half_width_m`. This is an approximation, not a live leg
footprint: increasing it can erase real obstacles near the robot.
Remembered constraints inflate the configured clearance by one cell diagonal
to account for the unobserved extent of an occupied cell.
The number of additional points can be lowered with `memory_max_constraints`
under `cbf_control`.

The circle CBF optimizes **physical horizontal acceleration in `cbf_world`**.
Policy targets, component limits, and the locomotion command retain the robot's
forward/lateral planar command-axis convention. The QP uses yaw rotation for
those axes; this is not a derivative of rotating body-coordinate velocity.

## Frames and observations

`cbf_world_state` waits for the initial `camera_init_correct <- camera_init`
leveling transform. It freezes that transform for a session, and broadcasts its
inverse as **`camera_init -> cbf_world`**. This avoids giving `camera_init` a
second parent. Later standing/releveling changes do not move the CBF reference.
RViz can continue using `camera_init_correct` as its Fixed Frame.

The pipeline is:

```
completed deskewed XYZ -> /cbf/scan_xyz -> cbf_world_state
  /Odometry + /estimated_velocity -----------^
                    |
                    +-> /cbf/world_scan (capture-time world points)
                    +-> /cbf/snapshot   (atomic evaluated state + eligible scan)
                                                 |
                                            cbf_control
                                                 |
                                              /cmd_vel
```

The old `/cbf/scan` and policy observations remain available. They do not drive
the migrated controller. The new XYZ reduction preserves point height through
the full attitude transform. Rear reduction selects a measured XYZ return
nearest the configured percentile, rather than manufacturing a percentile XY.
Front capture rays retain the existing capture-reduction convention.

World scans contain double-precision XY, hit masks, front/rear bin identities,
capture yaw, reference/oldest-point timestamps, sequence, and session ID.
Full XYZ is transformed before dropping world Z. The `body -> base_link`
translation is included; a nonidentity rotation on that static edge is rejected.
Raw FAST-LIO pose must be `camera_init` / child `body`; velocity must be a
three-component physical linear velocity of the base, expressed in `base_link`.

## Native world-state node

`cbf_world_state` is implemented twice. The Python node lives in
`go2_dds_ros2_bridge` and remains the reference implementation for
`backend:=python`. The native node lives in this package as
`cbf_world_state_cpp` (`src/cbf_world_node.cpp`, pure geometry in
`include/go2_cbf_control/world_core.hpp`) and is selected by `backend:=cpp`.
Both publish the same topics with the same frames, timestamps, session IDs and
failure reasons; the controller does not know which one is running.

The native node keeps received scans by shared pointer, reuses its snapshot and
world-scan messages, transforms each capture into a stack buffer, and only
publishes `/cbf/world_scan` when something subscribes (the predictor does this
in dynamic mode only). It also deduplicates `/cbf/snapshot` by content
(`publish_on_change`, default true): the evaluated timestamp is
`min(newest pose, newest velocity, now)` and the pose stream is 10 Hz, so most
100 Hz ticks produce a byte-identical snapshot. Skipping those publications
removes roughly five sixths of the snapshot traffic without changing the
controller, which ages a snapshot from `header.stamp`, not from arrival time.
Set `publish_on_change:=false` to restore the Python node's publish-every-tick
behavior.

## Native map-obstacle node

`cbf_map_obstacles` is also implemented twice. The Python node lives in
`go2_dds_ros2_bridge` and stays the reference. The native node lives here as
`cbf_map_obstacles_cpp` (`src/cbf_map_node.cpp`, pure geometry in
`include/go2_cbf_control/map_core.hpp`) and is selected by `backend:=cpp`.
Both consume the same localization PCD and publish the same four topics, so
`cbf_world_state` cannot tell them apart.

Why the port matters. The Python node spent ~66% of one Jetson core while the
robot stood still: ~15 ms per 10 Hz tick was NumPy call overhead inside an
80-iteration RANSAC loop (`rng.choice(n, 3, replace=False)` alone permuted 1432
indices per iteration), ~6 ms built a floor `MarkerArray` for a topic with no
subscribers, and everything was recomputed although the map is static and the
pose moves at most 10 cm per tick.

The native node differs in three ways:

- **Scalar C++ RANSAC.** 80 fixed-seed iterations with no per-iteration
  temporaries, a hash-grid support filter instead of a rebuilt `cKDTree`, and a
  dense 2D grid over the map built once at load time. The full pipeline is
  microseconds instead of tens of milliseconds.
- **Recompute gated on motion.** The floor plane and rear set are reused until
  the pose moves `recompute_translation_m`, turns `recompute_rotation_deg`, or
  `max_recompute_period_s` elapses.
- **Publishing decoupled from recomputation.** `/cbf/map_rear_obstacles` is still
  refreshed every tick from the cached result, because `cbf_world_state` drops
  map obstacles whose stamp is older than 200 ms. Only the geometry is cached,
  never the freshness. Each cloud is skipped entirely when its topic has no
  subscriber, so the floor marker and the two debug clouds cost nothing in the
  normal stack.

Extra parameters, all optional and defaulted in
`go2_dds_ros2_bridge/config/cbf_map_obstacles.yaml`:

| parameter | default | meaning |
| --- | --- | --- |
| `max_map_file_bytes` | 268435456 (256 MiB) | maximum complete PCD file size before decoding; decoded points and voxel indexing require additional RAM |
| `recompute_translation_m` | 0.05 | pose translation that invalidates the cache |
| `recompute_rotation_deg` | 2.0 | attitude change that invalidates the cache |
| `max_recompute_period_s` | 1.0 | safety refresh when the motion gate never trips |
| `debug_publish_rate_hz` | 5.0 | rate of the filtered/rejected debug clouds |
| `publish_floor_markers` | true | build `/cbf/map_floor` when subscribed |
| `map_grid_cell_m` | 1.0 | cell size of the static map index |
| `ransac_iterations` | 80 | RANSAC budget (matches the Python reference) |
| `ransac_seed` | 42 | RANSAC seed (the draw order differs from numpy) |

Measured on the Jetson with the real 16.7k-voxel localization map, 10 Hz tick,
one subscriber per cloud and `OPENBLAS_NUM_THREADS=1` as the launch sets it, over
10 s of `/proc` sampling:

| node | stationary | walking (0.3 m/s) | RSS |
| --- | --- | --- | --- |
| Python reference | 49.8% | 42.7% | 100 MB |
| `cbf_map_obstacles_cpp` | **2.60%** | **4.79%** | 22 MB |

The C++ node is lower while standing than while walking because the motion gate
holds: at 0.3 m/s the 5 cm threshold trips about six times per second, so the
walking figure is the honest worst case. About 0.9 points of the stationary
figure are CycloneDDS threads; the rest is the main thread doing the TF lookup
and the cloud copies for the three publishers. In the original stack (no
subscribers, RViz not listening to the floor topic) the Python node used 66% of
a core, most of it in the NumPy RANSAC and the unsubscribed marker.

The C++ RANSAC draws a different sample stream than numpy, so the parity test
in `go2_dds_ros2_bridge/test/test_cbf_map_cpp_parity.py` compares geometry: exact
plane/point equality on the deterministic fixtures, and ≤0.2° normal angle,
≤5 mm offset and 95% rear-point agreement on randomized maps. Unit tests live in
`test/test_map_core.cpp`; the ROS integration test is
`go2_dds_ros2_bridge/test/test_cbf_map_cpp_ros.py`.

## Time contract

The snapshot is evaluated at the newest velocity sample for which pose history
covers its attitude. Translation and quaternion attitude are interpolated at
sample times; velocity is transformed with its own attitude. State preparation
runs at 100 Hz and the QP at 50 Hz. There is no pose extrapolation to wall time.

The separate limits in `config/cbf_control.yaml` are:

- Robot state age: 200 ms maximum.
- Pose/velocity interpolation gap: 100 ms maximum, only when interpolation is required.
- Scan age: 500 ms maximum from `scan_start`, not from publication time.

A 200 ms-old scan is valid with a fresh state. Static world points stay fixed,
while relative position and nearest-64 selection are recomputed at every tick.
Future observations cannot be paired with an earlier evaluation state. Missing
TF/state never blocks the control timer; it produces an invalid snapshot.
The controller independently checks frame/session/time consistency.

The same state/scan limits should be configured for both nodes. The old
controller parameter `velocity_timeout_s` is now `state_timeout_s`; its standalone
`velocity_topic` parameter is removed because state arrives atomically.

## Reset and failure behavior

After FAST-LIO restart or a deliberate localization reset, call:

```bash
ros2 service call /cbf/reset_world std_srvs/srv/Trigger '{}'
```

This clears observations and histories, assigns a new session ID, and waits for
fresh samples. A backward ROS-clock jump invalidates the session and requires
this reset. Duplicate/out-of-order samples are ignored. Arbitrary unannounced
SLAM jumps cannot reliably be distinguished from estimated motion; the operator
must reset after an estimator restart. A session change also clears held commands
and reference-governor state in the controller.

QP candidates, including time-limited iterates, must have finite acceleration,
valid slack, and unscaled row violations no larger than `1e-3`. This validates
barrier and rotated acceleration/command-envelope rows. Existing gains, slack
cap, solver defaults, output deadzones, yaw shaping, and ordinary fault
hold/braking behavior are preserved. QP validation does **not** certify the
subsequent deadzone or fallback command.

Diagnostics include state/scan ages, evaluation timestamp, interpolation gap,
session, alignment failure reason, solver residuals and maximum constraint
violation. Candidate/selected clouds and velocity arrows use `cbf_world` at the
snapshot's evaluation timestamp.

## Switchable dynamic CBF

Set `cbf_mode: static` or `cbf_mode: dynamic` under `cbf_control` in
`config/cbf_control.yaml`, then restart the launch. The current YAML selects dynamic mode.
For dynamic mode, also set `cbf_velocity_predictor.velocity_predictor_jit_path`
to a TorchScript model with `projection_contract.txt` and `num_frames.txt`
metadata. Supported combinations are four frames with `temporal_lidar_v3` or
`temporal_lidar_v4`, and eight frames with `temporal_lidar_v4`. The model is
probed at startup; a missing contract, wrong output shape, or nonfinite output
keeps dynamic prediction idle and the controller on static CBF.
The predictor node is idle in static mode. It never publishes `/cmd_vel`.

The world scan carries the original 256 sparse front rays and states alongside
the legacy 128 front and 64 side/rear CBF bins. The predictor node retains the
model's four or eight newest-first captures, projects them at each snapshot's
evaluation position and yaw, and publishes `/cbf/dynamic_snapshot`. It selects
consecutive capture sequences from the snapshot's embedded scan, independent of
delivery order across ROS topics. Four-frame models keep the existing zero-validity
padding for missing history. Eight-frame models use static CBF until eight
consecutive captures are available after startup, a reset, or a scan gap. The
warmup reason appears as `insufficient_predictor_history` in `/cbf/status`.
Its 128 output velocities are
**absolute obstacle velocities in evaluation-yaw axes**. Only newest-frame
reflection winners become CBF points. Each winner's velocity is rotated into
`cbf_world`; its measured world position is advanced by velocity times the
capture-end-to-evaluation interval. Side/rear returns retain zero velocity.
The ROS propagation differs from the current Isaac Lab PLAY dynamic CBF, which
uses measured held-scan positions.

The C++ QP uses robot minus obstacle velocity in the barrier terms. Invalid or
stale dynamic data triggers the existing static CBF, with its reason shown in
`/cbf/status`. If the static snapshot also fails, the existing hold-then-stop
path applies. A session reset discards predictor history. Predictor inference
runs in its own latest-snapshot worker, outside the 50 Hz control timer.
In RViz, add `/cbf/debug_markers` as a MarkerArray and set the fixed frame to
`cbf_world`. In dynamic mode, cyan spheres show every reflected front bin,
including bins outside the active CBF radius. Magenta arrows start at the
matching sphere and show its predicted world velocity at a scale of 1 m per
1 m/s. The `cbf_front_bin_position` and `cbf_front_bin_velocity` marker IDs
are the 0–127 bin indices. A sphere without an arrow has effectively zero
predicted velocity. `/cbf/candidate_points` and `/cbf/selected_points` show
the smaller sets admitted to the CBF radius and QP; all use `cbf_world`.
The per-bin markers expire when dynamic mode falls back to static.
If RViz shows no markers, confirm that the `cbf_control` node is running and
that `/cbf/debug_markers` has a subscriber. Set the RViz MarkerArray display's
Reliability Policy to Best Effort. The markers use `cbf_world`; RViz can use
`cbf_world` or a connected fixed frame. `/cbf/status` reports `dynamic_active` and
`dynamic_reason`; static mode shows command arrows but no per-bin spheres or
obstacle-velocity arrows.

The configured `lidar_velocity_predictor_4_frames_jit.pt` declares
`temporal_lidar_v3` and is accepted as a four-frame model. Validate its
prediction quality on deployment scans before relying on dynamic constraints.
To use the existing eight-frame artifact, change only
`cbf_velocity_predictor.velocity_predictor_jit_path` to
`lidar_velocity_predictor_8_frames_jit.pt` and restart the launch. Restore the
four-frame path and restart to roll back. Both capture histories use the roughly
130 ms completed-scan cadence; the policy observation remains four frames.
Before selecting eight frames on the robot, replay recorded scans to compare ROS
projection with the training projector and check finite predictions, dynamic
activation after warmup, predictor latency, and CBF freshness fallbacks. The node
logs its selected path, contract, frame count, startup probe time, and periodic
inference mean/maximum latency. It warns when total prediction processing exceeds
50 ms. A local shape check does not establish model
accuracy or timing on the deployment computer.

## Reproduce validation

From `ros2_ws`, with ROS Humble sourced:

```bash
colcon build --packages-select go2_dds_ros2_bridge_msgs go2_cbf_control go2_dds_ros2_bridge --cmake-args -DBUILD_TESTING=ON
source install/setup.bash
colcon test --packages-select go2_cbf_control go2_dds_ros2_bridge --event-handlers console_direct+
colcon test-result --verbose
```

The ROS test uses domain 187 and remaps controller output to `/cbf/test_command`.
It runs real ROS nodes with synthetic state/TF/scan publishers; no robot commands
are sent on the deployment domain. Do not use domain 187 for a robot during tests.

With a Python environment containing MuJoCo, NumPy and pytest, from the repository
root:

```bash
PYTHONPATH=source/unitree_mujoco/ros2_ws/src/go2_dds_ros2_bridge python -m pytest -q -s source/unitree_mujoco/ros2_ws/src/go2_dds_ros2_bridge/test/test_cbf_world_mujoco.py
```

Coverage includes homogeneous-transform oracles, roll/pitch and lever arm,
yaw wrapping, time gaps, frame invariance, stale/future/out-of-order data, session
reset, 200 randomized QP frame comparisons, 72 analytic barrier projections,
asymmetric bounds, slack/infeasibility, and invalid time-limited candidates.
The QP equivalence fixture uses tighter tolerances to isolate coordinate errors;
deployment retains OSQP's existing `1e-3` tolerances and 500 iterations.

MuJoCo tests load the actual Go2 model and evaluate 1,500 prescribed poses over
stationary, approaching, retreating, lateral, turning, and combined trajectories.
These are kinematic transform regressions, **not closed-loop locomotion or
stopping-distance tests**. Hardware replay and stopping validation remain separate.

## Record CBF solves

Launch localization with `cbf_trace:=true` to enable per-cycle tracing (disabled by default).
Record a bag while testing:

```bash
ros2 bag record -o cbf_debug /cbf/solve_trace /cbf/footprint_trace /cbf/timing_trace /cbf/snapshot /joint_states /Odometry /tf /tf_static
```

Open the bag with ROS and the workspace sourced:

```bash
python3 src/go2_dds_ros2_bridge/scripts/analyze_fast_lio_bag.py cbf_debug
```

Select **CBF replay**. Traces are batched at 10 Hz; sequence gaps and the drop
count identify missing cycles. Distance is from the robot center to a selected
return, not measured body clearance. Leave tracing disabled for deployment.

The posture view needs recorded `/joint_states` and the local Three.js files. Run
`npm ci` in `src/go2_dds_ros2_bridge/scripts/analyzer_web` once on the analysis machine. Joint states
older than 0.2 s are hidden; CBF yaw is shown, but roll and pitch are unavailable.
