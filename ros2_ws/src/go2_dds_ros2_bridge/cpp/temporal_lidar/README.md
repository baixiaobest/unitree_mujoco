# Native temporal LiDAR

Part of `go2_dds_ros2_bridge`. Fast LIO mapping/localization launches select it
with `backend:=cpp`; `backend:=python` remains the default. All nodes launched
by Fast LIO use its `cpu_affinity` argument.

## Build and run

From `ros2_ws`, with ROS sourced:

```bash
colcon build --packages-select go2_dds_ros2_bridge
source install/setup.bash
ros2 launch go2_dds_ros2_bridge fast_lio_localization.launch.py backend:=cpp cpu_affinity:=0-3
```

The temporal node itself needs Eigen3 and ROS dependencies, not the Unitree SDK.
The IMU and clock backends still need SDK2. `-DGO2_BUILD_CPP_BRIDGES=OFF` builds
only Python nodes. Restart launches when changing backend; the shared IMU
backend and affinity must match the locomotion launch.

## Behavior and optimization

The implementation preserves two-cloud pairing, point-time deskew, exact TF
with the bounded 50 μs lookback, optional bounded motion prediction, four-frame
history, all three output messages, debug topics, and frozen observations.
It retains float64 geometry and integer nanosecond stamps. The fixed CbfScan3D
message requires 256 capture rays; invalid configurations fail at startup.

Clouds are decoded once per queue entry, including during TF retries and
prediction. Field layouts and decode failures are cached. Point deskew uses
quaternions directly and a reusable pair buffer. Reduction groups points once
per bin, and selection reproduces interpolated NumPy quantiles. Rear 2D and 3D
outputs share intermediates but retain their distinct geometry rules. Debug
clouds are built only for subscribed outputs in both backends.

Near floating-point bin boundaries or exactly tied return-selection distances,
platform math may choose a neighboring bin/return. Tests compare discrete
outputs exactly away from these boundaries and geometry within 1e-6 m.

## Profiling

Prefix either launch with:

```bash
GO2_TEMPORAL_LIDAR_PROFILE=1 ros2 launch go2_dds_ros2_bridge fast_lio_localization.launch.py backend:=cpp cpu_affinity:=0-3
```

Reports every five seconds include stage count/average/p95/max and cloud,
point, retry, drop and pair counters. Timings use a steady clock and bounded
2048-sample windows; avg/max/count cover the complete reporting interval.
Profiling is disabled by default. Python installs timing wrappers only when
enabled. Native disabled mode bypasses all timing clock reads and sample storage.
Stages are decoding, TF lookup, deskew, reduction, CBF output, history projection
and debug output. Python deskew is timed per cloud and native deskew per pair;
compare summed time/count over matched inputs rather than only per-call averages.

For CPU comparisons, replay the same cloud/TF/motion stream separately into
Python and C++, use the same affinity, output subscribers and parameters, and
wait past startup. Measure ten-second process CPU samples with profiling off.
Repeat with no debug subscribers and with RViz. Also compare completed scan rate,
scan age, TF retries and drops; a lower CPU number caused by dropped scans is
not an improvement. Target at least 50% lower CPU on Jetson; this remains a
measurement target, not a guaranteed result.

## Tests

```bash
colcon test --packages-select go2_dds_ros2_bridge --ctest-args -R 'test_cpp_temporal|test_temporal_(runtime|lidar_processing)' --output-on-failure
colcon test-result --verbose
```

Tests compile native/Python geometry comparisons, exercise decoder layout,
endian and malformed-input cases, and replay synthetic ROS clouds/TF through
both executables on an isolated ROS domain. They cover prediction, delayed TF,
lookback, timeout recovery, history, debug, frozen observations and decode-once
profiling. They do not command the robot. Validate recorded/live data on the
Jetson while laid down before evaluating navigation and walking.
