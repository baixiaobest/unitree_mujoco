# Go2 ROS 2 workspace

This workspace contains the Go2 controller, web monitor, DDS bridges and
FAST-LIO mapping and localization. See the [controller](src/go2_locomotion_controller/README.md),
[monitor](src/go2_status_web/README.md) and [bridge](src/go2_dds_ros2_bridge/README.md)
guides for dependencies and configuration.

## Deploy to Jetson

The current Jetson uses Ubuntu 20.04, ROS 2 Foxy and `~/unitree_mujoco`.
Install its ROS, Unitree SDK, CUDA-enabled PyTorch, Node.js and package
system dependencies before building. The C++ controller and bridges are the
hardware defaults; Python remains available for laptop simulation.

On the Jetson, update the repository and its submodules after committing and
pushing your changes from the laptop:

```bash
ssh unitree@192.168.123.18
cd ~/unitree_mujoco
git status --short                    # preserve or commit local changes first
git pull --ff-only
git submodule update --init --recursive
```

Changes inside a submodule, including FAST-LIO, need a submodule commit **and**
an updated submodule pointer in the parent repository before they can be pulled.
Review submodule changes before updating; the command checks out the recorded
revisions. Git does not transfer uncommitted laptop changes.

Build the monitor UI and workspace on Jetson:

```bash
cd ~/unitree_mujoco/ros2_ws
(cd src/go2_status_web/web && npm ci && npm run build)
source /opt/ros/foxy/setup.bash
source ~/cyclonedds_ws/install/setup.bash
export LD_LIBRARY_PATH="$HOME/cyclonedds_ws/install/cyclonedds/lib:$LD_LIBRARY_PATH"
colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release \
  -DGO2_BUILD_CPP_CONTROLLER=ON -DGO2_BUILD_CPP_BRIDGES=ON \
  -DGO2_CYCLONEDDS_LIBRARY_DIR="$HOME/cyclonedds_ws/install/cyclonedds/lib" \
  -DPython3_EXECUTABLE=/usr/bin/python3
source install/setup.bash
```

For later updates, rebuild the affected packages with `colcon build
--packages-select PACKAGE ...`; rebuild the UI before the ROS package when its
frontend changes. Restart affected processes after rebuilding.

### Jetson environment

The current `~/.bashrc` sets these values; adapt paths and interface to your
machine. The model files, TLS certificate and private key must already exist.
Keep the token and private key private and out of Git.

```bash
export GO2_DDS_INTERFACE=eth0
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="$HOME/cyclonedds_ws/cyclonedds.xml"
export ROS_DOMAIN_ID=42
export GO2_LOCOMOTION_MODEL_PATH="$HOME/.local/share/go2_control/models/locomotion_velocity_estimator_jit.pt"
export GO2_NAVIGATION_MODEL_PATH="$HOME/.local/share/go2_control/models/navigation_policy_jit.pt"
export GO2_MONITOR_TOKEN='YOUR_OPERATOR_TOKEN'
export GO2_MONITOR_TLS_CERT="$HOME/.config/go2-monitor/go2.pem"
export GO2_MONITOR_TLS_KEY="$HOME/.config/go2-monitor/go2-key.pem"
```

In each terminal, source Foxy, the CycloneDDS overlay and the workspace as in
the build commands above (omit the build commands themselves). The Jetson's ROS selection in `.bashrc` sources the
CycloneDDS overlay and sets its library path when Foxy is selected. ROS domain
42 must match the laptop's ROS domain; Unitree DDS uses its own domain and
interface. See the [monitor setup](src/go2_status_web/README.md) for HTTPS
certificates and token setup.

### Run on Jetson

Use separate sourced terminals. This six-core affinity example keeps locomotion
on CPUs 4–5 and the shared IMU bridge and monitor on CPUs 0–3:

```bash
ros2 launch go2_locomotion_controller controller.launch.py \
  cpu_affinity:=4-5 imu_cpu_affinity:=0-3
ros2 launch go2_status_web monitor.launch.py cpu_affinity:=0-3
```

Open `https://192.168.123.18:8443/` on a trusted client. For FAST-LIO, for example,
use `cpu_affinity:=0-3`. The shared IMU bridge uses the affinity of whichever
launch owns it; the two launches may specify different affinities. Affinity does
not reserve CPUs.

## Laptop build and simulation

Use the installed ROS 2 distribution (Humble on the development laptop), then
build the packages needed for your test:

```bash
cd source/unitree_mujoco/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --packages-up-to go2_dds_ros2_bridge fast_lio icp_relocalization
source install/setup.bash
```

For the legacy Python simulation controller, use `backend:=python
run_mode:=simulation` and configure its dependencies and DDS interface as
shown in the [controller guide](src/go2_locomotion_controller/README.md).

## Mapping and localization

```bash
# Fresh mapping; add rviz:=true when running RViz on this machine
ros2 launch go2_dds_ros2_bridge fast_lio_mapping.launch.py

# Resume the latest mapping checkpoint, or use checkpoint_map_path:=/path/to/file.pcd
ros2 launch go2_dds_ros2_bridge fast_lio_mapping.launch.py resume:=true

# In another sourced terminal, save a numbered checkpoint and update map.pcd
ros2 service call /map_save std_srvs/srv/Trigger '{}'

# Localize using the latest map
ros2 launch go2_dds_ros2_bridge fast_lio_localization.launch.py
```

The default map directory is `~/.local/share/go2_fast_lio/maps`. For resumed
mapping or localization, use RViz **2D Pose Estimate** near the robot and keep
it still until ICP alignment succeeds. During mapping, visualize `/sparse_map`
instead of `/Laser_map`. See the [bridge guide](src/go2_dds_ros2_bridge/README.md)
for map paths, RViz and additional options.
