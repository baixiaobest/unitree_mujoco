# C++ IMU bridge

Supported native implementation of the shared Go2 IMU bridge. C++ is the default; the Python backend is deprecated.
The `backend` launch argument selects the IMU bridge and, in Fast LIO launches,
the clock-offset bridge. Both native bridges are built within `go2_dds_ros2_bridge` when the Unitree SDK2 is available.

## Build

Requires the Unitree SDK2 C++ development installation (headers, static SDK library,
and its CycloneDDS 0.10.2 libraries), yaml-cpp, and the usual ROS dependencies.
The SDK installation used by this repository is `/opt/unitree_robotics`.
For another installation, pass `-Dunitree_sdk2_DIR=/path/to/lib/cmake/unitree_sdk2`.
Build on both ROS Humble/laptop and ROS Foxy/Jetson with the same commands:

```bash
cd ros2_ws
colcon build --packages-select go2_dds_ros2_bridge_msgs go2_dds_ros2_bridge go2_locomotion_controller
source install/setup.bash
```

For Jetson, configure the C++ bridge to use the same CycloneDDS 0.10.2
installation as the existing Python bridge and ROS middleware:

```bash
colcon build --packages-select go2_dds_ros2_bridge --cmake-args \
  -Dunitree_sdk2_DIR=$HOME/.local/opt/unitree_sdk2/lib/cmake/unitree_sdk2 \
  -DGO2_CYCLONEDDS_LIBRARY_DIR=$HOME/cyclonedds_ws/install/cyclonedds/lib
```

Use `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp` and ensure the same library directory
is first in `LD_LIBRARY_PATH`. The library must be ABI-compatible with SDK2's
CycloneDDS 0.10.2 headers and C++ library. Check the loaded library in
`/proc/WORKER_PID/maps` when changing the environment.

Learned motion arrives on `/go2/learned_motion` using the shared ROS message
`go2_dds_ros2_bridge_msgs/LearnedMotion`. Only robot LowState uses raw DDS.

## Select implementation

```bash
ros2 launch go2_locomotion_controller controller.launch.py backend:=cpp
ros2 launch go2_dds_ros2_bridge fast_lio_localization.launch.py backend:=cpp
# Mapping also supports backend:=cpp in fast_lio.launch.py.
```

The frozen `backend:=python` uses legacy raw DDS learned motion and is incompatible
with the migrated C++ controller. Both launches must request the same
backend, configuration, and bridge affinity. Stop both launches before switching.
The shared supervisor rejects conflicting requests, starts only one worker, and
restarts that same backend after a crash. There is no automatic backend fallback.
C++ controller simulation is a separate follow-up; the frozen Python simulation workflow remains available.

## Preserved behavior

- Reliable ROS publishers, queue depth 10; existing topic and frame names.
- Millisecond tick rollover/restart handling and monotonic output timestamps.
- Five-second clock-offset window, sampled at up to 100 Hz, fifth percentile at 10 Hz.
- Raw and calibrated IMU, scaled covariance, normalized quaternion, invalid sample rejection.
- Joint states at up to 30 Hz and calibrated monitor IMU at the configured rate (default 20 Hz).
- Learned-motion matching by LowState tick, `/estimated_velocity`, and relative `/odom` integration.
- `GO2_IMU_PROFILE=1` enables five-second callback timing reports; off by default.

## Validate and compare

```bash
colcon test --packages-select go2_dds_ros2_bridge
colcon test-result --verbose
# From ros2_ws, with Python bridge available on PYTHONPATH:
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q \
  src/go2_dds_ros2_bridge/test/test_cpp_imu_parity.py \
  src/go2_dds_ros2_bridge/test/test_shared_imu_supervisor.py
```

Synthetic test on loopback, isolated from robot DDS and normal ROS domains:

```bash
ROS_DOMAIN_ID=172 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp python3 \
  src/go2_dds_ros2_bridge/cpp/imu/tools/check_synthetic.py \
  install/go2_dds_ros2_bridge/lib/go2_dds_ros2_bridge/imu_bridge_cpp \
  --config src/go2_dds_ros2_bridge/config/imu_bridge_fastlio.yaml
```

For Jetson CPU comparison, run each backend **sequentially**, with identical bridge
configuration, CPU affinity, subscribers, and robot state. Warm up first; take three
30-second samples. Start stationary, then use inference testing, then normal operation.

```bash
pgrep -af '/imu_bridge '
python3 src/go2_dds_ros2_bridge/cpp/imu/tools/sample_cpu.py WORKER_PID --seconds 30
```

Use the worker PID, not `imu_bridge_supervisor`. This includes DDS background threads.
Compare CPU time, RSS, delivered IMU rates/gaps, timestamp age, and locomotion overruns.
Measure baseline CPU with `GO2_IMU_PROFILE` unset on both versions. Enable it separately
for callback diagnosis. Lower CPU is only a success if outputs and delivery remain correct.
