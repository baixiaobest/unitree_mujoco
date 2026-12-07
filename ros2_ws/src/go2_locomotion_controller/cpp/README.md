# Native locomotion controller

The C++ build requires Unitree SDK2 and the installed PyTorch headers/shared libraries.
It isolates LibTorch behind a C interface and a local dynamic loader to support differing
ROS/PyTorch C++ ABIs. It uses the same model file and `GO2_LOCOMOTION_MODEL_PATH`.
Native simulation and position-policy modes are not implemented; select Python for those.

## Components

- `core.hpp`: observation/history layout, command shaping, joint mapping, limits and posture trajectories.
- `output.hpp` and `packet.hpp`: serialized emergency gate and Python-compatible CRC packing.
- `transport.cpp`: Unitree state reception, motor writes, motion-switcher and DDS telemetry.
- `policy.cpp`: LibTorch model execution; `policy_loader.cpp` isolates it from ROS C++ symbols.
- `controller.cpp`: ROS services, control thread, posture/safety state machine and telemetry timer.

The native controller supports hardware velocity policies only. It preserves the existing
ROS endpoints and raw DDS motion contract. Motor generation and transmission share the
control thread; only the bounded stand-to-policy handoff has a temporary hold thread.

## Validation

Native `logging:=true` writes CSV at up to 10 Hz from the telemetry timer, with columns:
host monotonic seconds, LowState tick, 48 current observation values, and 12 policy actions.
This format differs from the Python training/debug logger.

Run native tests after building:

```bash
colcon test --packages-select go2_locomotion_controller
colcon test-result --verbose
```

Tests include observation/trajectory/packet parity against Python, LibTorch CPU/CUDA
parity, and ROS service/safety scenarios using a non-installed executable with a fake
transport. The fake executable cannot connect to robot DDS or call motion services.

For native bridge dependencies, see [the bridge guide](../../go2_dds_ros2_bridge/cpp/imu/README.md).

For a real-model comparison without robot transport, set `GO2_POLICY_TEST_MODEL` to
its path and `GO2_POLICY_TEST_LIBRARY` to the built `libgo2_policy.so`, then run
`python3 -m pytest test/test_native_policy.py` from the package directory.

The optional build locates PyTorch through the ROS Python interpreter. Override
`-DPython3_EXECUTABLE=/path/to/python3` if necessary. SDK discovery includes
`/opt/unitree_robotics` and `~/.local/opt/unitree_sdk2`; `unitree_sdk2_DIR` can override it.
Use the same `GO2_CYCLONEDDS_LIBRARY_DIR` as the native IMU bridge when configured.

## Interrupted posture recovery and motion telemetry

Posture flags become unknown at the start of a trajectory and remain unknown through
stand holding. Interrupted motion enters `recovery_required` with soft damping;
`posture_recovery_required=True` is reported in diagnostics and `/go2/posture`
reports 255 (unknown). Fresh telemetry alone
cannot resume inference or enable inference testing. An explicit successful stand-up
or lay-down establishes posture again. Emergency and rollover latches retain priority.

Learned-motion DDS output uses a notified worker at the policy rate, independently of
the 20 Hz ROS status timer. DDS writes never run in the motor loop. Under backpressure,
the queue retains at most eight estimates and skips samples queued for over 50 ms;
it does not block control or replay an unbounded backlog. Shutdown joins the publisher
before destroying robot transport.
