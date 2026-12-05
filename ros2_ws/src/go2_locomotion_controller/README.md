# Go2 ROS 2 locomotion controller

This package runs the existing `simulate_python` policy and Unitree DDS control code under a ROS 2 node. The same `run_mode:=hardware` launch works on a laptop connected to the Go2 or on Jetson. `run_mode:=simulation` uses the existing lockstep MuJoCo environment.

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

The launch defaults to the same TorchScript model as `simulate_python/scripts/control_robot_hardware.py`: `logs/rsl_rl/ObstacleAvoidance/Locomotion/locomotion_velocity_estimator_jit.pt` at the IsaacLab repository root. If that file is unavailable, it looks for `~/.local/share/go2_control/models/locomotion_velocity_estimator_jit.pt`. Set `GO2_LOCOMOTION_MODEL_PATH` to override the path, or pass `model_path:=/absolute/path/to/model.pt` when the variable is unset. Navigation uses `GO2_NAVIGATION_MODEL_PATH` when set; otherwise it uses `navigation_policy_path` or `navigation.yaml`. The launch file installs the Go2 MuJoCo scene and assets into the package share directory.

Set `GO2_DDS_INTERFACE` to select the Unitree DDS network interface, for example `export GO2_DDS_INTERFACE=eth0` on the Jetson. An explicit `dds_interface:=...` launch argument takes precedence. This setting applies to hardware and simulation launches.

On the deployed Foxy Jetson, use its CycloneDDS overlay library before `/usr/local/lib` (put this after sourcing ROS and the overlay in `~/.bashrc`):

```bash
export LD_LIBRARY_PATH="$HOME/cyclonedds_ws/install/cyclonedds/lib:$LD_LIBRARY_PATH"
```

That Jetson also has a different `/usr/local/lib/libddsc.so.0` build whose Iceoryx write path crashes with the installed SDK Python binding. Import order does not fix it. This path setting is specific to that Jetson; laptop testing needs no change. Restart existing ROS processes from a new terminal after changing it.

```bash
ros2 launch go2_locomotion_controller controller.launch.py \
  run_mode:=simulation device:=cpu \
  dds_interface:=wlo1

ros2 launch go2_locomotion_controller controller.launch.py \
  run_mode:=hardware \
  dds_interface:=YOUR_ROBOT_NETWORK_INTERFACE
```

Hardware locomotion defaults to GPU inference; simulation defaults to CPU. Override with `device:=cpu` or `device:=cuda`. Observation and command construction stay on CPU; only assembled observations and policy inputs transfer to the GPU, and policy outputs return to CPU. The default hardware DDS domain is `0`; the simulation DDS domain is `1`. `ROS_DOMAIN_ID` controls ROS discovery separately. Set `input_source:=browser` (default) for web gamepad control. `input_source:=local` uses the existing pygame controller, and is required for `policy_mode:=position_control`.

On hardware, set `cpu_affinity:=CPU_LIST` if the Jetson needs CPU pinning (for example, `cpu_affinity:=2-5`; choose CPUs available on that machine). This applies to the controller and existing DDS threads, as in the original script. `/diagnostics` reports `control_rate_hz` (target 50), updated once per second. Set `GO2_CONTROL_PROFILE=1` to also report `control_max_step_ms`, `control_max_interval_ms`, cumulative `step_overruns`, and inference-test timing; these detailed measurements are disabled by default.

Choose affinity from the Jetson's available CPUs (`nproc` and `lscpu -e`), then keep the controller's control and DDS threads on a small set of cores and move the monitor and IMU bridge to other cores. Start with this example on a six-core Jetson, then inspect `/diagnostics` and the Controller tab while walking; adjust if the 50 Hz rate drops or overruns increase. Affinity narrows where a process can run, it does not reserve those cores.

To place the controller on cores 4–5 and the IMU bridge and web monitor on cores 0–3:

```bash
ros2 launch go2_locomotion_controller controller.launch.py cpu_affinity:=4-5 imu_cpu_affinity:=0-3
ros2 launch go2_status_web monitor.launch.py cpu_affinity:=0-3
```

The launch files use `taskset` for the bridge and monitor; install it with the system `util-linux` package if needed. Empty affinity arguments leave the process affinity unchanged. These settings do not reserve cores from other processes or kernel work.

In simulation mode, MuJoCo physics advances at its configured 5 ms timestep, simulated DDS state publishes at 100 Hz, and the policy runs at `rate` (50 Hz by default). The loop targets real time. The Controller tab shows the measured simulation speed; a laptop can still run slower if physics, rendering, DDS, and policy inference exceed the available CPU time.

Headless posture commands:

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
ros2 run go2_status_web server
```

### Laptop: sign in and drive

Open `https://JETSON_IP:8443/` using the IP entered above, then enter the token printed on the Jetson. The token file keeps the same token across restarts, so the browser cookie remains valid for up to 12 hours after sign-in. If the browser shows a certificate warning, check that `mkcert -install` succeeded and that the URL matches the certificate.

Select **Take control**, press a gamepad button so the browser detects it, and move the left stick to drive. Press A to switch controller/navigation mode. Select **Release control** when finished. Stand-up and lay-down require the robot to be stationary; wait for it to settle if a request is rejected.

The monitor tab can stay visible while the MuJoCo viewer has keyboard focus. Hiding the tab or losing the gamepad connection sends neutral input; the controller also discards Joy samples older than 250 ms.

The header reports Web, Controller, and Robot connections separately. If Controller is disconnected, check both terminals use the same `ROS_DOMAIN_ID` and workspace, then run `ros2 topic echo /diagnostics` in the web server terminal. If Robot is disconnected while Controller is connected, check the Controller tab for `low_state_fresh` and the controller fault message. In simulation mode, Robot refers to the simulated DDS LowState.

The original PyQt monitor remains in `simulate_python/scripts/status_monitor.py` for comparison during migration. It uses DDS directly; the website uses ROS topics and services.


### Inference test (hardware)

In the monitor's **Controller** tab, select **Enable inference test** while the robot is resting laid down. The controller rejects entry while standing, transitioning, with stale state, or after a rollover. During testing, posture commands are rejected and all motor output is inhibited, including requests through ROS or the shared environment. Driving input is ignored. The loop runs observations, model inference and action conversion; CUDA completion is included in the displayed inference time. Compare the loop rate, inference time, max step and max interval in this tab.

**Disable inference test** returns to laid-down idle without starting locomotion. Loss of fresh state stops testing with a controller fault and keeps motor output inhibited until restart. This mode does not measure motor publication time. Simulation mode currently rejects this diagnostic mode.

The same controller checks apply to ROS service calls:
```bash
ros2 service call /go2/inference_test_enable std_srvs/srv/Trigger '{}'
ros2 service call /go2/inference_test_disable std_srvs/srv/Trigger '{}'
```

Monitor telemetry processing defaults to 20 Hz per topic. Set `GO2_MONITOR_TELEMETRY_HZ=10` before starting the web server to use 10 Hz (allowed range: 1–60). The monitor keeps the latest received sample; ROS topic publishers keep their original rates. Browser snapshots remain at 10 Hz.

The IMU bridge publishes `/go2/monitor/imu` at up to 20 Hz for the web monitor, alongside the full-rate `/imu/data_raw`. Configure the bridge through `monitor_imu_rate:=20` and `monitor_imu_topic:=/go2/monitor/imu` in the controller launch. Set `GO2_MONITOR_IMU_TOPIC` on the web server to match a custom topic. An empty bridge topic disables the monitor stream; the monitor will show IMU as stale if the bridge is not running.

IMU clock mapping collects offsets at up to 100 Hz and refreshes the cached fifth percentile at up to 10 Hz over a five-second window. Every IMU message still uses its own robot tick. Startup, robot restart and host-clock rollback force an immediate estimate; published timestamps remain nondecreasing. Enable `GO2_IMU_PROFILE=1` when launching to compare timestamp cost before and after this change.

When lay-down is rejected because the robot is moving, the monitor asks for confirmation. Confirming calls `/go2/lay_down_override` (`std_srvs/srv/Trigger`), which bypasses the stationary check only. Inference-test, fault, stale-state and transition restrictions still apply. This executes the existing lay-down trajectory; it is not an immediate motor stop and does not interrupt an already running posture transition.

Inference testing executes command updates, observations, inference, action conversion, motor packet construction and CRC, motion-message preparation, and configured logging. Motor packets are inhibited only at the final DDS write. Learned-motion packets are also not transmitted, preventing test predictions from producing false odometry. Command observations remain neutral during testing. Actual DDS transmission costs and moving-state inputs are not represented.

Set `GO2_CONTROL_PROFILE=1` before launching hardware control to log five-second stage summaries (count, average, p95, maximum). During steady walking, compare `control_start_interval`, `motor_send_interval`, and `low_state_age` with `controller_work`; interval and work summaries also count samples over 20 ms. Motor intervals include actual DDS writes only, so posture commands and LowState hold commands also appear. `CONTROL_PROFILE` includes command handling, observations, inference dispatch, action conversion, motor packet preparation/publication, motion telemetry, logging, controller work and sleep/wake delay. Timings are wall time, include scheduling effects, and nested totals must not be added together. Profiling adds no CUDA synchronization; asynchronous GPU work can be charged to a later CPU synchronization point. Compare steady walking windows separately from idle and posture transitions.

In ROS hardware mode, learned-motion telemetry is published by a worker thread. It keeps the latest pending sample if DDS publication falls behind; `motion_telemetry` measures the handoff rather than DDS publication time. Simulation and the standalone control script retain synchronous publication.

Observation profiling includes total term updates and assembly. `inference_roundtrip` measures model dispatch through the CPU output transfer; it includes any GPU completion wait at that transfer, without adding a synchronization. It excludes observation upload.

`CONTROL_EXECUTION` reports control-thread CPU time divided by wall time for active controller work and major stages. It shows the fifth percentile and median ratio, plus counts of samples over 20 ms and those slow samples with ratio below 0.5. Sleep is excluded from controller work. A low ratio indicates time spent waiting or descheduled; it does not by itself identify CPU contention and excludes CPU work by other threads.

`CONTROL_OVERRUN_EXECUTION` compares ratio p5, median, p95, and counts below 0.5 for controller cycles above and within the configured cycle budget. Each group also reports median, p95 and maximum wall time and control-thread CPU time in milliseconds. It uses paired measurements from each cycle; an empty group reports `n=0`. Percentiles of different measurements can refer to different cycles.

CPU control data is separate from the model device: ROS and the legacy hardware launcher receive sensor tensors on CPU; commands, observations, history, safety and joint mapping run on CPU. `device:=cuda` selects GPU model execution only. Each step uploads the assembled observation and copies packed action/velocity outputs back to CPU. Profiling reports this completion/transfer cost as `output_transfer`; observation timing includes the input transfer. The existing history layout and initialization remain unchanged in this first optimization.
