# Native LiDAR clock-offset bridge

C++ equivalent of the Python clock-offset bridge. Fast LIO mapping and localization
select both native bridges with `backend:=cpp`; `backend:=python` remains the default.
Topics, CLI options, QoS, frame names, time-field inference, and offset estimation
are compatible with Python. The deprecated `--filter-alpha` option is accepted and has no effect.

## Build and launch

Requires the same Unitree SDK2/CycloneDDS 0.10.2 installation as `go2_imu_bridge_cpp`.
On Jetson use the existing CycloneDDS runtime shared with Python and ROS:

```bash
cd ros2_ws
colcon build --packages-select go2_clock_offset_bridge_cpp go2_imu_bridge_cpp go2_dds_ros2_bridge \
  --parallel-workers 1 --cmake-args \
  -Dunitree_sdk2_DIR=$HOME/.local/opt/unitree_sdk2/lib/cmake/unitree_sdk2 \
  -DGO2_CYCLONEDDS_LIBRARY_DIR=$HOME/cyclonedds_ws/install/cyclonedds/lib
source install/setup.bash
ros2 launch go2_dds_ros2_bridge fast_lio_localization.launch.py backend:=cpp cpu_affinity:=0-3
```

Laptop builds can use the existing SDK at `/opt/unitree_robotics` without those CMake overrides.
Keep the existing CycloneDDS environment on Jetson. The launch affinity applies to both bridges.
Stop existing launches before switching backend; do not run both clock bridges on production topics.

## Data path

- Decode metadata once per distinct field layout, point size, and endian setting.
- Read the DDS payload in place during the callback; no intermediate payload copy.
- Infer scan end from point times and apply the existing rolling fifth-percentile offset to scan start.
- Cache the LiDAR transform and update it atomically when rotation parameters change.
- Filter XYZ in float32; preserve nonfinite XYZ points and the exact bytes/order of retained records.
- Compute the removal mask before allocating and compacting retained records once.
- Construct each cloud only when it has subscribers; skip filtering without filtered-cloud subscribers.
- Continue offset estimation/reporting and configured TF publication without cloud subscribers.

The main filtered output packs rows into an unorganized cloud. The debug/unfiltered
output preserves row padding and layout. Invalid layouts fall back to unfiltered publication
with throttled warnings. Filters use inclusive box boundaries. Float32 arithmetic may classify
points extremely close to boundaries differently from Python's float64 calculations; the
first representable float32 outside each boundary is tested explicitly.

## Validation

```bash
colcon test --packages-select go2_clock_offset_bridge_cpp
colcon test-result --verbose
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q src/go2_dds_ros2_bridge/test/test_cpp_clock_parity.py
```

Synthetic test uses raw DDS domain 173 and ROS domain 174, loopback only:

```bash
unset CYCLONEDDS_URI
ROS_DOMAIN_ID=174 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp python3 \
  src/go2_clock_offset_bridge_cpp/tools/check_synthetic.py \
  install/go2_clock_offset_bridge_cpp/lib/go2_clock_offset_bridge_cpp/clock_offset_bridge
```

Use your installed ROS middleware for laptop tests; Jetson validation uses CycloneDDS.
The synthetic test checks Python byte parity, subscriber reconnection, rotation changes,
and malformed-layout fallback without sending robot commands.

For CPU comparison, use identical cloud inputs, subscriber sets, and affinity. Warm up each
backend and take three sequential 10-second process samples with the IMU bridge's
`tools/sample_cpu.py`. Compare delivered rates, gaps, timestamps, and retained point counts.
Subscriber gating makes a no-subscriber sample a different workload from an active Fast LIO run.
