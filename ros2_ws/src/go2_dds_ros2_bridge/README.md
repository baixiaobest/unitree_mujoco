> Supported deployment uses `backend:=cpp`. Python controller and IMU backends are deprecated and retain legacy DDS interfaces; compatibility with the migrated ROS stack is not maintained. Standalone Python scripts are unchanged. C++ simulation support is a separate follow-up; the frozen Python workflow remains available for laptop simulation.

# Go2 DDS ROS 2 bridge

Run these commands from `source/unitree_mujoco/ros2_ws`. See
[architecture.html](architecture.html) for the system design.

## Build

```bash
source /opt/ros/humble/setup.bash
colcon build --packages-up-to go2_dds_ros2_bridge fast_lio icp_relocalization
source install/setup.bash
```

Source `/opt/ros/humble/setup.bash` and `install/setup.bash` in each new terminal.

## FAST-LIO

Use `run_mode:=simulation` instead of `hardware` when using the simulator.
Set `rviz:=true` to open the matching RViz view.
The Go2 RobotModel and animated legs are enabled by default. Pass
`robot_model:=false` to omit the model and joint-state publisher. When enabled,
`/joint_states` carries the 12 motor joints, `/robot_description` carries the
URDF, and `go2_robot_state_publisher` supplies the leg transforms. These are
also available to an RViz instance started separately from the launch.

```bash
# Odometry only
ros2 launch go2_dds_ros2_bridge fast_lio.launch.py run_mode:=hardware rviz:=true

# Build a map
ros2 launch go2_dds_ros2_bridge fast_lio_mapping.launch.py \
  run_mode:=hardware navigation:=false cbf:=false rviz:=true

# Resume the latest mapping checkpoint; RViz opens in the map frame
ros2 launch go2_dds_ros2_bridge fast_lio_mapping.launch.py \
  run_mode:=hardware navigation:=false cbf:=false rviz:=true \
  resume:=true

# Or resume a specific checkpoint (saved under the same name family)
# Add checkpoint_map_path:=/absolute/path/to/test_map1.pcd instead of resume:=true.

# Save the map while mapping is running (run in another terminal)
ros2 service call /map_save std_srvs/srv/Trigger '{}'

# Localize in the saved map
ros2 launch go2_dds_ros2_bridge fast_lio_localization.launch.py \
  run_mode:=hardware navigation:=false cbf:=false rviz:=true
```

The legacy `occupancy_2d` and `occupancy_scan` nodes are disabled by default
in all three launch modes. To use either one, pass `occupancy:=true` or
`occupancy_scan:=true` to the launch command.

The default map is `~/.local/share/go2_fast_lio/maps/map.pcd`. Pass
`map_path:=/absolute/path/to/map.pcd` to the mapping or localization launch
to use another file. For localization, set the initial pose near the robot's
location in the saved map with RViz's **2D Pose Estimate**. ICP waits for this
pose before matching scans; FAST-LIO waits for ICP to initialize. Send another
**2D Pose Estimate** at any time to run ICP again and reset the map alignment.
On an accepted new match, FAST-LIO resets its filter and IMU initialization.
Keep the robot still until localized odometry resumes.

### Inspect FAST-LIO scan matches in a bag

Enable scan correspondences with `match_debug:=true`. Learned velocity fusion
is enabled by default; use `velocity_mode:=imu_lidar` for the original mode.
Set `learned_velocity.stddev` in `config/fast_lio.yaml` to tune its x/y/z
measurement noise (default 0.5 m/s per axis). The `imu_bridge` publishes
`/estimated_velocity` and `/odom` when the controller is running.

```bash
ros2 launch go2_dds_ros2_bridge fast_lio_localization.launch.py \
  run_mode:=hardware navigation:=false cbf:=false map_path:=/absolute/path/to/map.pcd \
  match_debug:=true
```

Record both inputs and diagnostics in another sourced terminal:

```bash
ros2 bag record /Odometry /fast_lio/estimator_diagnostics /fast_lio/pose_information /fast_lio/match_debug \
  /fast_lio/velocity_fusion_debug /utlidar/time_corrected/cloud \
  /imu/data_fastlio /imu/data_raw /odom /estimated_velocity /tf /tf_static
```

From the sourced ROS workspace, open the Plotly viewer or rerun a bag with a
different estimator mode:

```bash
python3 src/go2_dds_ros2_bridge/scripts/analyze_fast_lio_bag.py BAG_DIR \
  --map-pcd /absolute/path/to/map.pcd
python3 src/go2_dds_ros2_bridge/scripts/replay_fast_lio_bag.py INPUT_BAG \
  --mode imu_lidar_learned_velocity --output learned_result
python3 src/go2_dds_ros2_bridge/scripts/analyze_fast_lio_bag.py BASELINE_BAG \
  --compare-bag learned_result
```

Omit `BAG_DIR` to choose a bag in the web page; the comparison bag and PCD
can be selected there too. Relative paths use the terminal's current
directory. In **3D scan match**, load the reference PCD,
select a scan, and click a matched return to see its five map neighbors.
Each time-series plot has its own smoothing control. **Compare estimates**
aligns the two paths at their first shared timestamp; neither is ground truth.
The replay result includes its parameters, run manifest, and velocity fusion
acceptance and late-drop counts. Use `--inspect` to check input topics before
replay. Bags without the corrected cloud and processed body IMU cannot be
rerun; the November 25 debug bag is one such example.

### Debug CBF on Jetson

In sourced Jetson terminals, start localization with tracing enabled and record
the solves. Launch locomotion separately as usual.

```bash
ros2 launch go2_dds_ros2_bridge fast_lio_localization.launch.py cbf_trace:=true
```

For footprint mode, add `cbf_formulation:=footprint` to the launch command.
Omitting it uses the controller's `circle` default with the supplied configuration.

```bash
ros2 bag record -o cbf_debug /cbf/solve_trace /cbf/footprint_trace /cbf/timing_trace /cbf/memory_trace /cbf/snapshot /joint_states /Odometry /tf /tf_static
```

Stop recording with Ctrl+C. On the laptop, from the ROS workspace, copy and open
the bag (use a new bag name for each recording):

```bash
scp -r unitree@192.168.123.18:~/unitree_mujoco/ros2_ws/cbf_debug .
source /opt/ros/humble/setup.bash
source install/setup.bash
npm ci --prefix src/go2_dds_ros2_bridge/scripts/analyzer_web  # once
python3 src/go2_dds_ros2_bridge/scripts/analyze_fast_lio_bag.py cbf_debug
```

Select **CBF replay** to inspect each solve and its constraint residuals. Build
and source the workspace on the laptop so the trace message type is available.
Tracing is disabled by default; omit `cbf_trace:=true` for normal operation.

To include short-lived rear obstacle memory, launch with
`cbf_obstacle_memory:=true`. The default is disabled. CBF replay shows
retained and selected memory cells when `/cbf/memory_trace` was recorded.
Memory uses recent physical LiDAR returns and expires after 3 seconds by
default; it does not replace the prior map. Up to 16 memory constraints are
added beyond the existing 64 slots.

Localization includes mapped obstacles behind the LiDAR origin in CBF by default when `cbf:=true`.
Pass `cbf_map_obstacles:=false` to disable them. RViz's
**CBF Map Floor** and **CBF Map Rear Obstacles** displays show the fitted local
floor and filtered PCD points; **CBF Selected Points** shows the points passed
to the solver. Map points are cleared on a new 2D Pose Estimate and resume
after successful ICP and fresh odometry. The CBF retains 16 of its 64 point
slots for side/rear obstacles when they exist, lending unused slots to the
front. This includes the near-side strip ahead of `base_link` but behind the
forward-mounted LiDAR. Mapped points are considered within 3 m of the LiDAR
by default; change this
in `config/cbf_map_obstacles.yaml` (or pass another file with
`cbf_map_obstacles_config:=/absolute/path/to/config.yaml`) without changing
the live LiDAR CBF range. The PCD cannot detect newly moved obstacles in the
rear blind spot.
The map node also publishes `/cbf/map_filtered_obstacles` (all retained rear
points before 64-bin reduction) and `/cbf/map_rejected_obstacles` (isolated
returns). The localization RViz config shows retained points by default;
enable **CBF Map Rejected Obstacles** to tune `support_radius_m` and
`min_support_points` in `config/cbf_map_obstacles.yaml`.

Fresh mapping publishes an identity transform from `map` to
`camera_init_correct`, so RViz can use `map` as its fixed frame. The existing
gravity and height correction remains between `camera_init_correct` and
`camera_init`.

During mapping, `/sparse_map` provides a visualization-only map at 1 Hz.
Its `sparse_map_voxel_size` FAST-LIO parameter defaults to 0.1 m. The saved
map retains its original density; `/prior_map` remains the ICP target.

For resumed mapping, give an RViz **2D Pose Estimate** near the robot after the
checkpoint appears. Mapping and map saving wait for a successful ICP match.
Each save creates the next numbered checkpoint, such as `mapping1.pcd`,
`mapping2.pcd`, or `test_map2.pcd`, and updates `map.pcd` for localization.
Existing numbered checkpoints are never overwritten. By default `resume:=true`
loads the highest numbered `mapping` checkpoint in the map directory. Pass
`map_path:=/absolute/path/to/map.pcd` to change the latest-map location.
Send another pose estimate to pause mapping
and realign against the accumulated map; a failed match keeps mapping paused.
Use the same `/map_save` service to write the merged map. ICP does not provide
continuous drift correction between pose estimates.

## View a saved map without localization

```bash
ros2 run pcl_ros pcd_to_pointcloud --ros-args \
  -p file_name:=/home/baixiao/.local/share/go2_fast_lio/maps/map.pcd \
  -p tf_frame:=map
```

Open `rviz2` in another terminal. Set **Fixed Frame** to `map`, add a
**PointCloud2** display on `/cloud_pcd`, and use the **Orbit** view for 3D.
## Learned motion timestamps and odometry

The velocity-control controller publishes one `/go2/learned_motion` ROS sample per policy estimate. It contains the LowState millisecond `tick` captured with the policy observation, a sequence number, body-frame linear and angular velocity, and an angular-source code (`0` learned, `1` raw gyroscope fallback for linear-only policies). The C++ `imu_bridge` maps that tick using the same clock mapping as `/imu/data_fastlio`, then publishes `/estimated_velocity` (`TwistStamped`) and `/odom` (`Odometry`) with matching ROS timestamps. The controller no longer publishes `rt/estimated_velocity` or `rt/odom` directly. Do not also launch `odom_bridge` to publish those ROS topics.

`/odom` starts at zero position and identity orientation and integrates the learned linear velocity and selected angular velocity. Its pose is relative, with no global alignment. Tick repeats do not advance the pose; an input gap over 0.2 seconds skips stale integration. The policy's three-output model uses the gyroscope for angular velocity, while a six-output model uses learned angular velocity.

### Shared IMU bridge and CPU affinity

FAST-LIO and locomotion launches share one IMU bridge per user and ROS domain.
Use matching DDS settings and IMU configuration in both launches. The bridge publishes
raw `/imu/data_raw`, calibrated `/imu/data_fastlio` (uncalibrated in simulation),
`body`-frame monitor IMU at 20 Hz, joint states, odometry and estimated velocity.
The former `/imu/data_fastlio_raw` output is replaced by `/imu/data_raw`.

FAST-LIO's `cpu_affinity:=0-3` applies to every node it launches, including its
IMU bridge. Locomotion sets its bridge affinity separately with `imu_cpu_affinity`.
These may differ: the active bridge uses its owner's affinity, and a replacement
uses the new owner's setting. Empty affinity inherits the launch process's CPU set.
Use CPUs available on your machine.

Either launch can start first. Conflicting bridge settings report an error.
Stopping the owner causes the other launch to start a replacement; stopping both
stops the bridge. Failover has a startup gap and resets timestamp estimation and
learned-motion integration, so odometry may be discontinuous. Manually started
legacy bridges are not coordinated. A live but hung bridge is not auto-restarted.

### Bridge backend

Launch with `backend:=cpp` (default) or `backend:=python`. This selects the shared
IMU bridge and, in Fast LIO launches, the clock-offset, temporal LiDAR and navigation nodes.
It also selects the CBF world-state and mapped-obstacle nodes:
`cbf_world_state_cpp` and `cbf_map_obstacles_cpp` from `go2_cbf_control` under
`backend:=cpp`, and the Python `cbf_world_state` / `cbf_map_obstacles` from this
package under `backend:=python`. The velocity predictor remains Python only.
See the native map-obstacle section in `go2_cbf_control/README.md` for the
motion-gated recomputation and the extra `cbf_map_obstacles` parameters.
The native navigation build also requires PyTorch headers and libraries from the selected Python interpreter.
Set `torch_threads` and `profile` in the navigation parameters to control PyTorch CPU threads and optional timing logs.
All native backends are built inside `go2_dds_ros2_bridge`.
Both locomotion and Fast LIO launches must select the
same backend and bridge affinity. Stop both launches before changing backend.
For C++ build dependencies, validation, and CPU comparison commands, see
[the C++ bridge guide](../go2_dds_ros2_bridge/cpp/imu/README.md).

### Temporal LiDAR backends and profiling

`backend:=cpp` selects `temporal_lidar_cpp` by default.
Both use `config/temporal_lidar.yaml` and the same topics/messages. The native
node uses the Fast LIO launch's `cpu_affinity`. See the
[native temporal LiDAR guide](cpp/temporal_lidar/README.md) for tests and profiling.

### Controller ROS communication

The C++ controller consumes `/cmd_vel` (`geometry_msgs/TwistStamped`) directly. No `odom_bridge` relay is needed. Navigation requires a command received within 0.5 seconds and an explicit `/go2/set_locomotion_mode` request.

`/go2/learned_motion` (`go2_dds_ros2_bridge_msgs/LearnedMotion`) carries each policy estimate, its observation LowState tick, and sequence to the C++ IMU bridge. The bridge retains timestamp mapping and publishes `/estimated_velocity` and `/odom`. Publication runs outside the motor loop. Frame correction consumes `/go2/posture`; web control uses the existing ROS services and topics.

Rebuild the message package, bridge, and controller together, then restart participating nodes together. Raw Unitree DDS remains for robot state, motor commands, and MotionSwitcher.
