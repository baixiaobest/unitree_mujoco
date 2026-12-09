# Go2 status monitor

HTTPS dashboard and browser gamepad for the Go2 ROS graph. The browser sees a
JSON snapshot at 10 Hz; the ROS side is split into two processes:

```
ROS topics (up to ~200 msg/s)            one 10 Hz topic
/joint_states /go2/monitor/imu /cmd_vel
/diagnostics /cbf/status ...        ->   monitor_aggregator_cpp (C++)
                                              |
                                              v
                                     /go2/monitor/status  (MonitorStatus)
                                              |
                                              v
                                     server (Python: FastAPI + uvicorn)
                                              |
                                              v
                                     browser (HTTPS + /ws/status)
```

## Why the aggregator exists

Measured on the Jetson, this process used **41% of one core** while the browser
was idle-ish: the rclpy executor thread alone took 35.3%, the asyncio/JSON/TLS
thread 2.6%, CycloneDDS 1.8%. The cost was not the payload — it was the fan-in.
A node with a single 20 Hz timer costs 2.4% of a core on that CPU, one
subscription ~7%, and the adapter's ten subscriptions plus seven service clients
34%. rclpy pays a deserialisation and an executor wakeup per message, and the
message stream (not its size) sets the price.

`monitor_aggregator_cpp` performs the same fan-in in C++, keeps the latest value
per key, and publishes `go2_dds_ros2_bridge_msgs/MonitorStatus` at 10 Hz. The
Python adapter opens a single subscription, so the executor sees ~10
messages/second instead of ~200. Per-key and per-diagnostic-entry arrival stamps
travel with the aggregate, so the UI still ages each field independently and a
component that stops publishing goes stale on its own. Receipt stamps use Unix
wall time and the heartbeat runs on wall time, including when `use_sim_time` is
enabled and `/clock` is paused.

`/go2/teleop/joy` is published by the server and consumed by the locomotion
controller; the server records what it published as its own `controller_input`
instead of subscribing to its own output. The consumer-side proof of delivery is
the controller's `browser_joy_fresh` diagnostic, which the Controller tab shows.

## Run

```bash
ros2 launch go2_status_web monitor.launch.py cpu_affinity:=0-3
```

Both nodes are started together; `cpu_affinity` is applied through `taskset`.
`server` alone renders no telemetry because nothing publishes
`/go2/monitor/status`.

Environment (unchanged): `GO2_MONITOR_TOKEN`, `GO2_MONITOR_TLS_CERT`,
`GO2_MONITOR_TLS_KEY`, `GO2_MONITOR_HOST`, `GO2_MONITOR_PORT`.

`GO2_MONITOR_TELEMETRY_HZ` now sets the aggregator's default rate
(`aggregate_rate_hz` parameter, 10 Hz, clamped to 1–50).
`GO2_MONITOR_IMU_TOPIC` is retired: the aggregator always reads
`/go2/monitor/imu`.

## Build

The web UI is built separately and is not tracked in git:

```bash
cd src/go2_status_web/web && npm ci && npm run build
```

Then `colcon build --packages-up-to go2_status_web`.

## Tests

- `test/test_server.py` — HTTP/WebSocket behaviour and the aggregate-to-JSON
  mapping (no ROS graph needed).
- `test/test_aggregator_ros.py` — native aggregator: forwarding, per-key stamps,
  10 Hz rate, and diagnostic merging across publishers.

## Measured result

Jetson, 10 s `/proc` samples, real stack, one browser client: see the
"Monitor CPU" note in `go2_locomotion_controller/README.md`.
