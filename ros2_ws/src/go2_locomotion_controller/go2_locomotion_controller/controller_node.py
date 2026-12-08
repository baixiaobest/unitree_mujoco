#!/usr/bin/env python3
"""ROS 2 ownership of the existing Go2 controller and posture transitions."""

from __future__ import annotations

import os
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import TwistStamped
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Joy
from std_msgs.msg import UInt8
from std_srvs.srv import Trigger
from go2_dds_ros2_bridge_msgs.srv import SetLocomotionMode

from go2_locomotion_controller.gamepad import BrowserGamepadSource


@dataclass
class PostureRequest:
    name: str
    done: threading.Event = field(default_factory=threading.Event)
    success: bool = False
    message: str = ""
    cancelled: bool = False


class ControllerNode(Node):
    def __init__(self) -> None:
        super().__init__("go2_locomotion_controller")
        self.get_logger().warning("Python controller backend is deprecated; use backend:=cpp. ROS interface compatibility is no longer maintained.")
        defaults = {
            "run_mode": "hardware", "model_path": "", "policy_mode": "velocity_control",
            "device": "cuda", "rate": 50.0, "kp": 30.0, "kd": 0.5,
            "dds_domain_id": 0, "dds_interface": "enp108s0", "logging": False,
            "log_dir": str(Path.home() / ".local/share/go2_control/logs"),
            "cpu_affinity": "", "sim_scene_path": "",
            "input_source": "browser",
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.config = {name: self.get_parameter(name).value for name in defaults}
        if self.config["run_mode"] not in ("hardware", "simulation"):
            raise ValueError("run_mode must be hardware or simulation")
        if self.config["policy_mode"] not in ("position_control", "velocity_control"):
            raise ValueError("invalid policy_mode")
        if self.config["input_source"] not in ("browser", "local"):
            raise ValueError("input_source must be browser or local")
        if self.config["policy_mode"] == "position_control" and self.config["input_source"] == "browser":
            raise ValueError("position_control requires input_source=local")
        if not Path(self.config["model_path"]).is_file():
            raise ValueError(f"TorchScript model not found: {self.config['model_path']}")
        if self.config["rate"] <= 0:
            raise ValueError("rate must be positive")
        self._affinity_cpus = None
        if self.config["cpu_affinity"]:
            cpus = set()
            for part in str(self.config["cpu_affinity"]).split(","):
                bounds = [int(x) for x in part.split("-")]
                cpus.update(range(bounds[0], bounds[-1] + 1))
            self._affinity_cpus = cpus

        self.gamepad = BrowserGamepadSource()
        self._requests: queue.Queue[PostureRequest] = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._fault: str | None = None
        self._state = "starting"
        self._step_overruns = 0
        self._low_state_gap_start = None
        self._control_rate_hz = 0.0
        self._control_max_step_ms = 0.0
        self._control_max_interval_ms = 0.0
        self._inference_test = False
        self._env = None
        self._sim = None
        self._group = ReentrantCallbackGroup()
        self.create_subscription(Joy, "/go2/teleop/joy", self._on_joy, 10)
        self.create_service(SetLocomotionMode, "/go2/set_locomotion_mode", self._set_mode, callback_group=self._group)
        self.create_service(Trigger, "/go2/stand_up", self._stand_up, callback_group=self._group)
        self.create_service(Trigger, "/go2/emergency_damping", self._emergency_damping, callback_group=self._group)
        self.create_service(Trigger, "/go2/lay_down", self._lay_down, callback_group=self._group)
        self.create_service(Trigger, "/go2/inference_test_enable", lambda req, res: self._request_posture("test_enable", res), callback_group=self._group)
        self.create_service(Trigger, "/go2/inference_test_disable", lambda req, res: self._request_posture("test_disable", res), callback_group=self._group)
        self.create_service(Trigger, "/go2/lay_down_override", lambda req, res: self._request_posture("lay_down_override", res), callback_group=self._group)
        self._posture_pub = self.create_publisher(UInt8, "/go2/posture", 10)
        self._mode_pub = self.create_publisher(UInt8, "/go2/locomotion_mode", 10)
        self._command_pub = self.create_publisher(TwistStamped, "/go2/active_cmd_vel", 10)
        self._diagnostics_pub = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.create_timer(0.1, self._publish_status)
        self._worker = threading.Thread(target=self._run_control, name="go2_control", daemon=False)
        self._worker.start()

    def _on_joy(self, msg: Joy) -> None:
        if self.config["input_source"] == "browser":
            self.gamepad.update(msg.axes, msg.buttons)

    def _stand_up(self, _request, response):
        return self._request_posture("stand_up", response)

    def _set_mode(self, request, response):
        if request.mode not in (request.CONTROLLER, request.NAVIGATION):
            response.success, response.message = False, "unknown locomotion mode"
            return response
        return self._request_posture("mode_navigation" if request.mode == request.NAVIGATION else "mode_controller", response)

    def _emergency_damping(self, _request, response):
        if self._env is None:
            response.success, response.message = False, "Controller not initialized"
            return response
        comm = self._env.robot_comm
        with comm.motor_send_lock:
            comm.emergency_damping = True
            self._env.rollover_latched = True
            self._env.robot_initialized = False
            self._inference_test = self._env.inference_test = False
            comm.motor_output_disabled = False
            response.success = comm.send_position_commands([0.0] * self._env.num_joints, self._env.num_joints, kp=0.0, kd=1.0)
        self._state = "damping"
        response.message = "Emergency damping latched; restart controller to recover" if response.success else "Damping latched but DDS write failed"
        return response

    def _lay_down(self, _request, response):
        return self._request_posture("lay_down", response)

    def _request_posture(self, name, response):
        if self._state in ("starting", "warming_up"):
            response.success, response.message = False, "Controller initializing; wait for policy warm-up"
            return response
        if self._env is not None and getattr(self._env.robot_comm, "emergency_damping", False) is True:
            response.success, response.message = False, "Emergency damping latched; restart controller to recover"
            return response
        if name.startswith("test_") and self.config["run_mode"] != "hardware":
            response.success, response.message = False, "Inference test currently requires hardware mode"
            return response
        if self._fault or self._stop.is_set():
            response.success, response.message = False, self._fault or "controller stopping"
            return response
        if self._state in ("stand_up", "lay_down"):
            response.success, response.message = False, "posture transition in progress"
            return response
        request = PostureRequest(name)
        try:
            self._requests.put_nowait(request)
        except queue.Full:
            response.success, response.message = False, "posture transition already pending"
            return response
        mode_request = name.startswith("mode_")
        if not request.done.wait(timeout=2.0 if mode_request else 90.0):
            request.cancelled = True
            response.success, response.message = False, ("mode response timed out; check reported mode" if mode_request else "posture response timed out; outcome unknown, check /go2/posture")
            return response
        response.success, response.message = request.success, request.message
        return response

    def _state_fresh(self) -> bool:
        if self._env is None:
            return False
        last = self._env.robot_comm.last_low_state_monotonic
        return last is not None and time.monotonic() - last <= 0.2

    def _low_state_age(self) -> float | None:
        if self._env is None:
            return None
        last = self._env.robot_comm.last_low_state_monotonic
        return None if last is None else max(0.0, time.monotonic() - last)

    def _process_request(self) -> None:
        try:
            request = self._requests.get_nowait()
        except queue.Empty:
            return
        if request.cancelled:
            request.done.set()
            return
        try:
            if getattr(self._env.robot_comm, "emergency_damping", False) is True:
                raise RuntimeError("Emergency damping latched; restart controller to recover")
            if request.name in ("mode_controller", "mode_navigation"):
                manager = self._env.command_manager
                hybrid = next((item for _, item in manager.command_instances if hasattr(item, "set_locomotion_mode")), None) if manager else None
                if hybrid is None:
                    raise RuntimeError("velocity mode switching unavailable")
                request.success, request.message = hybrid.set_locomotion_mode(1 if request.name == "mode_navigation" else 0)
                return
            if request.name in ("test_enable", "test_disable"):
                enable = request.name == "test_enable"
                if enable and (self.config["run_mode"] != "hardware" or not self._state_fresh()
                               or self._env.rollover_latched or not self._env.is_laid_down or self._env.is_standing):
                    raise RuntimeError("Inference test requires fresh, laid-down hardware state without rollover")
                self._inference_test = enable
                self._env.inference_test = enable
                self._env.robot_comm.motor_output_disabled = enable
                self._env.robot_initialized = False
                self._env._pending_remote_command = None
                request.success = True
                request.message = "Inference test enabled; motor output disabled" if enable else "Inference test disabled; laid-down idle"
                return
            if self._inference_test:
                raise RuntimeError("Posture commands are blocked during inference testing")
            if not self._state_fresh():
                raise RuntimeError("LowState is stale")
            override = request.name == "lay_down_override"
            command = "lay_down" if override else request.name
            if command == "lay_down" and not override and not self._env._is_stationary_for_remote_command():
                request.message = "MOVING_CONFIRMATION_REQUIRED: Robot is moving. Confirm lay-down override to proceed."
                return
            self._state = command
            request.success = bool(self._env.execute_posture_command(command, require_stationary=not override))
            request.message = "completed" if request.success else "stationary check or motion failed"
        except Exception as exc:
            request.message = str(exc)
        finally:
            self._state = "running"
            request.done.set()

    def _run_control(self) -> None:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        from robot_comm.robot_communication import RobotCommunication
        from env.go2_hardware_environment import GO2HardwareEnvironment

        try:
            cfg = self.config
            ChannelFactoryInitialize(int(cfg["dds_domain_id"]), str(cfg["dds_interface"]))

            if cfg["run_mode"] == "simulation" and cfg["device"] == "cpu":
                import torch
                torch.set_num_threads(1)

            if cfg["run_mode"] == "simulation":
                class SimulationEnvironment(GO2HardwareEnvironment):
                    def _init_unitree_services(self):
                        pass  # no high-level SDK services in MuJoCo

                env_type = SimulationEnvironment
            else:
                env_type = GO2HardwareEnvironment

            robot_comm = RobotCommunication(device="cpu")
            self._env = env_type(
                robot_comm=robot_comm, model_path=cfg["model_path"], device=cfg["device"],
                kp=cfg["kp"], kd=cfg["kd"], rate=cfg["rate"],
                log_dir=cfg["log_dir"], enable_logging=cfg["logging"],
                policy_mode=cfg["policy_mode"], runtime_mode=cfg["run_mode"],
                browser_gamepad_source=self.gamepad if cfg["input_source"] == "browser" else None,
            )
            if self._affinity_cpus:
                # Match the original script's taskset --all-tasks after SDK/DDS
                # threads have been created. Linux affinity is per thread.
                for task in Path("/proc/self/task").iterdir():
                    try:
                        os.sched_setaffinity(int(task.name), self._affinity_cpus)
                    except ProcessLookupError:
                        pass  # A short-lived thread exited during enumeration.
                self.get_logger().info(f"CPU affinity applied to all current threads: {sorted(self._affinity_cpus)}")
            from utils.policy_warmup import warm_up_policy
            self._state = "warming_up"
            self.get_logger().info("Warming up policy without motor output")
            observation_dim = self._env._observation_manager.get_observation_dim(
                self._env.policy_observation_layout)
            if cfg["policy_mode"] == "velocity_control":
                observation_shape = (self._env.policy_history_length, observation_dim)
            else:
                observation_shape = (observation_dim,)
            warmup_seconds = warm_up_policy(
                self._env.policy, observation_shape, self._env.model_device,
                estimate_velocity=cfg["policy_mode"] == "velocity_control")
            self.get_logger().info(f"Policy warm-up complete in {warmup_seconds:.3f}s")
            if self._stop.is_set():
                return
            if cfg["run_mode"] == "simulation":
                self._run_simulation()
            else:
                self._run_hardware()
        except Exception as exc:
            self._fault = str(exc)
            self._state = "fault"
            self.get_logger().error(f"Controller stopped: {exc}")
        finally:
            while True:
                try:
                    request = self._requests.get_nowait()
                    request.message = self._fault or "controller stopped"
                    request.done.set()
                except queue.Empty:
                    break
            if self._sim is not None:
                self._sim.pause()
            if self._fault is None and self._env is not None and self._env.is_standing and self._state_fresh():
                try:
                    if not self._env.execute_posture_command("lay_down"):
                        self.get_logger().error("Shutdown lay-down did not complete")
                except Exception as exc:
                    self.get_logger().error(f"Shutdown lay-down failed: {exc}")
            if self._sim is not None:
                self._sim.stop()
            if self._env is not None:
                self._env.cleanup()
            self.gamepad.clear()

    def _run_simulation(self) -> None:
        cfg = self.config
        from env.hardware_simulation_environment import HardwareSimulationEnvironment

        node = self

        class RosSimulationEnvironment(HardwareSimulationEnvironment):
            def __init__(self, control_rate, **kwargs):
                super().__init__(**kwargs)
                self.control_period = 1.0 / control_rate
                self.next_control_time = 0.0
                self.realtime_factor = 0.0
                self.policy_step_ms = 0.0
                self.physics_step_ms = 0.0
                self._perf_wall_start = time.perf_counter()
                self._perf_sim_start = self.mj_data.time
                self._perf_control_wall = 0.0
                self._perf_physics_wall = 0.0
                self._perf_control_count = 0
                self._perf_physics_count = 0

            def simulation_step(self):
                node._process_request()
                if self.mj_data.time - self.next_control_time > self.control_period:
                    # Posture motions step MuJoCo through a separate callback.
                    # Resume at the current simulated time instead of trying
                    # to replay every missed policy tick.
                    self.next_control_time = self.mj_data.time
                start = time.perf_counter()
                # Physics runs at the MuJoCo timestep; policy inference runs
                # at the requested controller rate.
                if self.mj_data.time + self.mj_model.opt.timestep >= self.next_control_time:
                    super().simulation_step()
                    self.next_control_time += self.control_period
                    self._perf_control_wall += time.perf_counter() - start
                    self._perf_control_count += 1
                else:
                    with self.locker:
                        import mujoco
                        mujoco.mj_step(self.mj_model, self.mj_data)
                    self._perf_physics_wall += time.perf_counter() - start
                    self._perf_physics_count += 1
                now = time.perf_counter()
                if now - self._perf_wall_start >= 3.0:
                    self.realtime_factor = (self.mj_data.time - self._perf_sim_start) / (now - self._perf_wall_start)
                    self.policy_step_ms = 1000.0 * self._perf_control_wall / max(1, self._perf_control_count)
                    self.physics_step_ms = 1000.0 * self._perf_physics_wall / max(1, self._perf_physics_count)
                    node.get_logger().info(
                        f"Simulation: {self.realtime_factor:.2f}x real time, "
                        f"control step {self.policy_step_ms:.1f} ms, "
                        f"physics step {self.physics_step_ms:.1f} ms"
                    )
                    self._perf_wall_start = now
                    self._perf_sim_start = self.mj_data.time
                    self._perf_control_wall = self._perf_physics_wall = 0.0
                    self._perf_control_count = self._perf_physics_count = 0

        scene = cfg["sim_scene_path"]
        if not Path(scene).is_file():
            raise ValueError("sim_scene_path must point to a MuJoCo scene")
        self._sim = RosSimulationEnvironment(control_rate=cfg["rate"], scene_path=scene,
                                             state_publish_interval=0.01)
        self._sim.hardware_env = self._env
        self._sim.start()
        self._state = "running"
        while not self._stop.is_set() and self._sim.running:
            time.sleep(0.05)
        if self._sim.error is not None:
            raise RuntimeError(f"MuJoCo simulation stopped: {self._sim.error}")

    def _run_hardware(self) -> None:
        cfg = self.config
        from utils.odometry_publisher import AsyncEstimatedOdometryPublisher
        if self._env._estimated_odometry_publisher is not None:
            self._env._estimated_odometry_publisher = AsyncEstimatedOdometryPublisher(
                self._env._estimated_odometry_publisher
            )
        deadline = time.monotonic() + 5.0
        while not self._state_fresh() and time.monotonic() < deadline and not self._stop.is_set():
            time.sleep(0.05)
        if not self._state_fresh():
            raise RuntimeError("no fresh LowState within 5 seconds")
        self._env.initialize_control_session()
        self._state = "running"
        profile = None
        if os.environ.get("GO2_CONTROL_PROFILE") == "1":
            from utils.control_profiler import ControlProfiler
            profile = ControlProfiler(self.get_logger().info, control_period=1.0 / cfg["rate"])
            self._env.control_profiler = profile
            self._env.robot_comm.motor_send_profiler = profile
        period = 1.0 / cfg["rate"]
        window_start = time.perf_counter()
        window_steps = 0
        window_max_step = window_max_interval = 0.0
        previous_start = None
        while not self._stop.is_set():
            start = time.perf_counter()
            cpu_start = time.thread_time() if profile else 0.0
            if profile and previous_start is not None:
                window_max_interval = max(window_max_interval, start - previous_start)
                profile.record("control_start_interval", start - previous_start)
            if profile:
                previous_start = start
            self._process_request()
            age = self._low_state_age()
            if profile and age is not None:
                profile.record("low_state_age", age)
            if self._inference_test:
                self._state = "inference_test"
                if age is None or age > 0.2 or not self._env.is_laid_down or self._env.is_standing:
                    raise RuntimeError("Inference test stopped: laid-down state or fresh telemetry lost")
                self._env.step()
            elif self._env.enforce_rollover_failsafe():
                self._state = "damping"
            elif age is None or age > 0.2:
                self._env._finish_stand_handoff()
                if self._low_state_gap_start is None:
                    self._low_state_gap_start = time.monotonic()
                    self.get_logger().warn(f"LowState delayed ({age if age is not None else float('nan'):.3f} s); holding last command")
                if time.monotonic() - self._low_state_gap_start > 1.0:
                    raise RuntimeError(f"LowState unavailable for more than 1 second (latest age: {age})")
                previous = self._env.robot_comm.previous_position_commands
                if previous is not None and self._env.robot_initialized:
                    if not self._env.robot_comm.send_position_commands(
                        previous, self._env.num_joints, kp=cfg["kp"], kd=cfg["kd"]
                    ):
                        raise RuntimeError("failed to hold last position command")
            else:
                if self._low_state_gap_start is not None:
                    self.get_logger().info(f"LowState recovered (age {age:.3f} s)")
                    self._low_state_gap_start = None
                self._env.step()
            elapsed = time.perf_counter() - start
            if profile:
                profile.record_execution("controller_work", elapsed, time.thread_time() - cpu_start)
                self._step_overruns += elapsed > period
                window_max_step = max(window_max_step, elapsed)
            window_steps += 1
            if start - window_start >= 1.0:
                duration = start - window_start
                self._control_rate_hz = window_steps / duration
                self._control_max_step_ms = window_max_step * 1000.0
                self._control_max_interval_ms = window_max_interval * 1000.0
                window_start = start
                window_steps = 0
                window_max_step = window_max_interval = 0.0
            requested_sleep = max(0.0, period - elapsed)
            sleep_start = time.perf_counter() if profile else 0.0
            self._stop.wait(requested_sleep)
            if profile:
                woke = time.perf_counter()
                profile.record("controller_work", elapsed)
                profile.record("requested_sleep", requested_sleep)
                profile.record("wake_delay", max(0.0, woke - sleep_start - requested_sleep))
                profile.record("cycle_total", woke - start)
                profile.report()

    def _publish_status(self) -> None:
        if self._env is not None:
            self._posture_pub.publish(UInt8(data=int(self._env.posture_state)))
            mode = self._env.command_manager
            if mode is not None:
                try:
                    command = mode.get_command("game_controller_velocity_command")
                    twist = TwistStamped()
                    twist.header.stamp = self.get_clock().now().to_msg()
                    twist.header.frame_id = "base_link"
                    twist.twist.linear.x = float(command[0].item())
                    twist.twist.linear.y = float(command[1].item())
                    twist.twist.angular.z = float(command[2].item())
                    self._command_pub.publish(twist)
                    hybrid = next((item for name, item in mode.command_instances
                                   if name == "game_controller_velocity_command"), None)
                    if hybrid is not None:
                        self._mode_pub.publish(UInt8(data=int(hybrid._mode)))
                except Exception:
                    pass
        diagnostic = DiagnosticStatus()
        diagnostic.name = "go2_locomotion_controller"
        diagnostic.hardware_id = "go2"
        diagnostic.level = DiagnosticStatus.ERROR if self._fault else (
            DiagnosticStatus.OK if self._state in ("running", "inference_test") and self._low_state_gap_start is None
            else DiagnosticStatus.WARN
        )
        diagnostic.message = self._fault or self._state
        _, _, joy_fresh = self.gamepad.snapshot()
        age = self._low_state_age()
        diagnostic.values = [KeyValue(key="inference_test", value=str(self._inference_test)),
                             KeyValue(key="emergency_damping", value=str(bool(self._env and getattr(self._env.robot_comm, "emergency_damping", False)))),
                             KeyValue(key="low_state_fresh", value=str(self._state_fresh())),
                             KeyValue(key="low_state_age_ms", value="unknown" if age is None else f"{age * 1000.0:.1f}"),
                             KeyValue(key="control_rate_hz", value=f"{self._control_rate_hz:.1f}"),
                             KeyValue(key="control_target_rate_hz", value=f"{self.config['rate']:.1f}"),
                             KeyValue(key="input_source", value=str(self.config["input_source"])),
                             KeyValue(key="browser_joy_fresh", value=str(joy_fresh)),
                             KeyValue(key="manual_input_active", value=str(joy_fresh))]
        if self._env is not None and getattr(self._env, "control_profiler", None) is not None:
            diagnostic.values.extend([
                KeyValue(key="inference_ms", value=f"{getattr(self._env, 'inference_ms', 0.0):.2f}"),
                KeyValue(key="step_overruns", value=str(self._step_overruns)),
                KeyValue(key="control_max_step_ms", value=f"{self._control_max_step_ms:.1f}"),
                KeyValue(key="control_max_interval_ms", value=f"{self._control_max_interval_ms:.1f}"),
            ])
        if self._sim is not None:
            diagnostic.values.extend([
                KeyValue(key="simulation_realtime_factor", value=f"{self._sim.realtime_factor:.2f}"),
                KeyValue(key="control_step_ms", value=f"{self._sim.policy_step_ms:.1f}"),
                KeyValue(key="physics_step_ms", value=f"{self._sim.physics_step_ms:.1f}"),
            ])
        message = DiagnosticArray()
        message.header.stamp = self.get_clock().now().to_msg()
        message.status = [diagnostic]
        self._diagnostics_pub.publish(message)

    def close(self) -> None:
        self._stop.set()
        self._worker.join(timeout=120.0)
        if self._worker.is_alive():
            self.get_logger().error("Controller worker did not stop within 120 seconds")


def main() -> None:
    rclpy.init()
    node = ControllerNode()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
