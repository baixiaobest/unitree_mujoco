> Supported deployment uses `backend:=cpp`. Python controller and IMU backends are deprecated and retain legacy DDS interfaces; compatibility with the migrated ROS stack is not maintained. Standalone Python scripts are unchanged. C++ simulation support is a separate follow-up; the frozen Python workflow remains available for laptop simulation.

# Go2 ROS 2 locomotion controller

This package provides Python and optional C++ hardware locomotion controllers under the same ROS 2 interface. The Python backend reuses `simulate_python`. The same `run_mode:=hardware` launch works on a laptop connected to the Go2 or on Jetson. `run_mode:=simulation` uses the existing lockstep MuJoCo environment.

## Build

Use a Python environment containing ROS 2 Humble, PyTorch, `unitree_sdk2py`, and NumPy. Simulation also needs MuJoCo and pygame in the Python interpreter used by ROS (here `/usr/bin/python3`). Install the tested versions on the laptop with:

```bash
/usr/bin/python3 -m pip install --user mujoco==3.17.0 pygame==2.6.1
```

The optional web monitor needs FastAPI and Uvicorn; build its static UI first:

```bash
cd source/unitree_mujoco/ros2_ws/src/go2_status_web/web
npm ci
npm run build
cd ../../..
source /opt/ros/humble/setup.bash
colcon build --packages-up-to go2_locomotion_controller go2_status_web
source install/setup.bash
```

## Deployment and launch

### Models and DDS

The launch defaults to the same TorchScript model as `simulate_python/scripts/control_robot_hardware.py`: `logs/rsl_rl/ObstacleAvoidance/Locomotion/locomotion_velocity_estimator_jit.pt` at the IsaacLab repository root. If that file is unavailable, it looks for `~/.local/share/go2_control/models/locomotion_velocity_estimator_jit.pt`. Set `GO2_LOCOMOTION_MODEL_PATH` to override the path, or pass `model_path:=/absolute/path/to/model.pt` when the variable is unset. Navigation uses `GO2_NAVIGATION_MODEL_PATH` when set; otherwise it uses `navigation_policy_path` or `navigation.yaml`. The launch file installs the Go2 MuJoCo scene and assets into the package share directory.

Set `GO2_DDS_INTERFACE` to select the Unitree DDS network interface, for example `export GO2_DDS_INTERFACE=eth0` on the Jetson. An explicit `dds_interface:=...` launch argument takes precedence. This setting applies to hardware and simulation launches.

On the deployed Foxy Jetson, use its CycloneDDS overlay library before `/usr/local/lib` (put this after sourcing ROS and the overlay in `~/.bashrc`):

```bash
export LD_LIBRARY_PATH="$HOME/cyclonedds_ws/install/cyclonedds/lib:$LD_LIBRARY_PATH"
```

That Jetson also has a different `/usr/local/lib/libddsc.so.0` build whose Iceoryx write path crashes with the installed SDK Python binding. Import order does not fix it. This path setting is specific to that Jetson; laptop testing needs no change. Restart existing ROS processes from a new terminal after changing it.

### Launch

```bash
ros2 launch go2_locomotion_controller controller.launch.py \
  backend:=python run_mode:=simulation device:=cpu \
  dds_interface:=wlo1

ros2 launch go2_locomotion_controller controller.launch.py \
  run_mode:=hardware \
  dds_interface:=YOUR_ROBOT_NETWORK_INTERFACE
```

Hardware locomotion defaults to GPU inference; simulation defaults to CPU. Override with `device:=cpu` or `device:=cuda`. Observation and command construction stay on CPU; only assembled observations and policy inputs transfer to the GPU, and policy outputs return to CPU. The default hardware DDS domain is `0`; the simulation DDS domain is `1`. `ROS_DOMAIN_ID` controls ROS discovery separately. Use `input_source:=browser` (default) for web gamepad control. The Python backend also supports `input_source:=local`, required for `policy_mode:=position_control`.

### CPU affinity

On hardware, set `cpu_affinity:=CPU_LIST` if the Jetson needs CPU pinning (for example, `cpu_affinity:=2-5`; choose CPUs available on that machine). This applies to the controller and existing DDS threads, as in the original script. `/diagnostics` reports `control_rate_hz` (target 50), updated once per second. Set `GO2_CONTROL_PROFILE=1` to also report `control_max_step_ms`, `control_max_interval_ms`, cumulative `step_overruns`, and inference-test timing; these detailed measurements are disabled by default.

Choose affinity from the Jetson's available CPUs (`nproc` and `lscpu -e`), then keep the controller's control and DDS threads on a small set of cores and move the monitor and IMU bridge to other cores. Start with this example on a six-core Jetson, then inspect `/diagnostics` and the Controller tab while walking; adjust if the 50 Hz rate drops or overruns increase. Affinity narrows where a process can run, it does not reserve those cores.

To place the controller on cores 4–5 and the IMU bridge and web monitor on cores 0–3:

```bash
ros2 launch go2_locomotion_controller controller.launch.py cpu_affinity:=4-5 imu_cpu_affinity:=0-3
ros2 launch go2_status_web monitor.launch.py cpu_affinity:=0-3
```

The launch files use `taskset` for the bridge and monitor; install it with the system `util-linux` package if needed. Empty affinity arguments leave the process affinity unchanged. These settings do not reserve cores from other processes or kernel work.

### Simulation

In simulation mode, MuJoCo physics advances at its configured 5 ms timestep, simulated DDS state publishes at 100 Hz, and the policy runs at `rate` (50 Hz by default). The loop targets real time. The Controller tab shows the measured simulation speed; a laptop can still run slower if physics, rendering, DDS, and policy inference exceed the available CPU time.

### Posture commands and ROS interfaces

The monitor's **Emergency damping** button asks for confirmation and calls `/go2/emergency_damping` (`std_srvs/srv/Trigger`). The controller latches Kp 0 / Kd 1 damping at the motor-send boundary, including during posture transitions and inference testing. Restart the controller to recover. It requires a working browser/server/ROS/DDS connection and may let a standing robot collapse; it is not a hardware power cut.

```bash
ros2 service call /go2/stand_up std_srvs/srv/Trigger '{}'
ros2 service call /go2/lay_down std_srvs/srv/Trigger '{}'
```

The controller publishes `/go2/posture` (`UInt8`: 0 laid down, 1 standing, 2 standing up, 3 laying down, 4 stand holding), `/go2/locomotion_mode` (`UInt8`: 0 controller, 1 navigation), `/go2/active_cmd_vel` (`TwistStamped`), and `/diagnostics`. The launch starts the existing `imu_bridge` for `/joint_states`, `/imu/data_raw`, `/odom`, and `/estimated_velocity`. Do not start a second `imu_bridge` or `odom_bridge` publishing those topics.

Browser input is `/go2/teleop/joy` (`sensor_msgs/Joy`) with standard Gamepad API axes `[left_x, left_y, right_x, right_y]` and buttons (A index 0). Stick motion drives when the browser has the control lease and the controller is in Controller mode. A sample older than 250 ms is ignored. The browser does not publish Unitree `rt/lowcmd`.

## Web monitor

Run the ROS controller and web server on the Jetson. Open the website from a laptop on the same LAN. The laptop needs to trust the Jetson's HTTPS certificate; the browser does not need ROS installed.

### Laptop: create and copy the certificate

Replace the example IP and SSH user. Use the same IP in the certificate and browser URL. If you use a hostname instead, include that hostname in the `mkcert` command.

```bash
sudo apt install mkcert libnss3-tools
mkcert -install
JETSON_IP=192.168.0.50
JETSON_USER=ubuntu
mkdir -p ~/go2-tls
cd ~/go2-tls
mkcert -cert-file go2.pem -key-file go2-key.pem "$JETSON_IP"
ssh "$JETSON_USER@$JETSON_IP" 'mkdir -p ~/.config/go2-monitor && chmod 700 ~/.config/go2-monitor'
scp go2.pem go2-key.pem "$JETSON_USER@$JETSON_IP":~/.config/go2-monitor/
ssh "$JETSON_USER@$JETSON_IP" 'chmod 600 ~/.config/go2-monitor/go2-key.pem'
```

Keep mkcert's `rootCA-key.pem` on the laptop. Copy only `go2.pem` and `go2-key.pem` to the Jetson. Do not commit certificates, private keys, or the operator token.

### Jetson: start the web server

Run the controller in one terminal. In another terminal, source the same ROS workspace and use the same `ROS_DOMAIN_ID` as the controller:

```bash
source /opt/ros/humble/setup.bash
source /path/to/ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=0  # change this if the controller uses another ROS_DOMAIN_ID
export GO2_MONITOR_TLS_CERT="$HOME/.config/go2-monitor/go2.pem"
export GO2_MONITOR_TLS_KEY="$HOME/.config/go2-monitor/go2-key.pem"
umask 077
mkdir -p "$HOME/.config/go2-monitor"
test -s "$HOME/.config/go2-monitor/token" || openssl rand -hex 32 > "$HOME/.config/go2-monitor/token"
export GO2_MONITOR_TOKEN="$(cat "$HOME/.config/go2-monitor/token")"
echo "$GO2_MONITOR_TOKEN"
ros2 launch go2_status_web monitor.launch.py cpu_affinity:=0-3
```

The launch starts two nodes: `monitor_aggregator_cpp` (native, does the
high-rate telemetry fan-in and republishes one 10 Hz `MonitorStatus`) and the
Python `server` (HTTPS + WebSocket + the ROS command services). Starting
`ros2 run go2_status_web server` alone leaves the dashboard empty because
nothing publishes `/go2/monitor/status`.

### Laptop: sign in and drive

Open `https://JETSON_IP:8443/` using the IP entered above, then enter the token printed on the Jetson. The token file keeps the same token across restarts, so the browser cookie remains valid for up to 12 hours after sign-in. If the browser shows a certificate warning, check that `mkcert -install` succeeded and that the URL matches the certificate.

Select **Take control**, press a gamepad button so the browser detects it, and move the left stick to drive. Press A to switch controller/navigation mode. Select **Release control** when finished. Stand-up and lay-down require the robot to be stationary; wait for it to settle if a request is rejected.

The monitor tab can stay visible while the MuJoCo viewer has keyboard focus. Hiding the tab or losing the gamepad connection sends neutral input; the controller also discards Joy samples older than 250 ms.

The header reports Web, Controller, and Robot connections separately. If Controller is disconnected, check both terminals use the same `ROS_DOMAIN_ID` and workspace, then run `ros2 topic echo /diagnostics` in the web server terminal. If Robot is disconnected while Controller is connected, check the Controller tab for `low_state_fresh` and the controller fault message. In simulation mode, Robot refers to the simulated DDS LowState.

The original PyQt monitor remains in `simulate_python/scripts/status_monitor.py` for comparison during migration. It uses DDS directly; the website uses ROS topics and services.


### Inference test (hardware)

Use this hardware-only test while the robot is laid down. It runs command and observation updates, policy inference, and action conversion with motor and odometry output disabled. Posture requests are blocked; disable returns to idle. Stale state stops the test and keeps motor output inhibited until restart.

Use the monitor's **Controller** tab or call:

```bash
ros2 service call /go2/inference_test_enable std_srvs/srv/Trigger '{}'
ros2 service call /go2/inference_test_disable std_srvs/srv/Trigger '{}'
```

For timing diagnostics, launch with `GO2_CONTROL_PROFILE=1`. The controller reports five-second stage timings and CPU-to-wall ratios, including separate overrun and within-budget summaries. Compare steady walking windows; profiling does not synchronize CUDA, so GPU completion may be reflected in a later transfer measurement. Profiling is off by default. Inference test does not measure DDS motor-write time or moving-state inputs.

### Controller and bridge backend

The monitor's gamepad A button and phone Switch mode button request Controller
or Navigation mode through `/go2/set_locomotion_mode`. Navigation requires a
fresh navigation velocity command; the displayed mode comes from the controller.
Directly connected gamepads are supported by the Python backend only.

`backend:=cpp` (default) selects the native hardware velocity controller and shared IMU bridge.
Use `backend:=python` for simulation, position control, or the existing Python controller;
Fast LIO uses the same argument for its native bridges. Both launches must use matching
backend and IMU affinity. Stop both before changing backend.

Build the native controller using the Python interpreter that contains PyTorch:

```bash
colcon build --packages-up-to go2_locomotion_controller --cmake-args \
  -DGO2_BUILD_CPP_CONTROLLER=ON -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

On a six-core Jetson, an initial comparison configuration is:

```bash
GO2_CONTROL_PROFILE=1 ros2 launch go2_locomotion_controller controller.launch.py \
  backend:=cpp device:=cuda cpu_affinity:=4-5 imu_cpu_affinity:=0-3
```

Use the same affinity and workload for the Python comparison. First enable the existing
laid-down inference test in the monitor. Validate posture/damping before walking;
compare overruns and motor-command intervals as well as CPU usage. Profiling is disabled
when `GO2_CONTROL_PROFILE` is unset. Native inference timing includes device transfers
and completion; CPU/wall ratios exclude the loop's intentional sleep.

See [native controller validation and build details](cpp/README.md) for dependencies, tests, and logging.

### Controller ROS communication

The C++ controller consumes `/cmd_vel` (`geometry_msgs/TwistStamped`) directly. No `odom_bridge` relay is needed. Navigation requires a command received within 0.5 seconds and an explicit `/go2/set_locomotion_mode` request.

`/go2/learned_motion` (`go2_dds_ros2_bridge_msgs/LearnedMotion`) carries each policy estimate, its observation LowState tick, and sequence to the C++ IMU bridge. The bridge retains timestamp mapping and publishes `/estimated_velocity` and `/odom`. Publication runs outside the motor loop. Frame correction consumes `/go2/posture`; web control uses the existing ROS services and topics.

Rebuild the message package, bridge, and controller together, then restart participating nodes together. Raw Unitree DDS remains for robot state, motor commands, and MotionSwitcher.
