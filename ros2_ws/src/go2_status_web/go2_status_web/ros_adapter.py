"""ROS-only data and command adapter for the web monitor."""

from __future__ import annotations

import asyncio
import math
import os
import threading
import time

import rclpy
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState, Joy
from types import SimpleNamespace
from std_msgs.msg import UInt8
from std_srvs.srv import Trigger
from go2_dds_ros2_bridge_msgs.srv import SetLocomotionMode


class MonitorRosAdapter(Node):
    def __init__(self):
        super().__init__("go2_status_web")
        self._lock = threading.Lock()
        self._latest = {}
        self._pending = {}
        self.declare_parameter("telemetry_rate_hz", float(os.environ.get("GO2_MONITOR_TELEMETRY_HZ", "20")))
        rate = float(self.get_parameter("telemetry_rate_hz").value)
        if not math.isfinite(rate) or not 1.0 <= rate <= 60.0:
            raise ValueError("telemetry_rate_hz must be between 1 and 60")
        self.create_timer(1.0 / rate, self._flush_telemetry)
        self._joy_pub = self.create_publisher(Joy, "/go2/teleop/joy", 10)
        self._mode_client = self.create_client(SetLocomotionMode, "/go2/set_locomotion_mode")
        self._test_enable = self.create_client(Trigger, "/go2/inference_test_enable")
        self._test_disable = self.create_client(Trigger, "/go2/inference_test_disable")
        self._stand = self.create_client(Trigger, "/go2/stand_up")
        self._lay_override = self.create_client(Trigger, "/go2/lay_down_override")
        self._lay = self.create_client(Trigger, "/go2/lay_down")
        self._emergency = self.create_client(Trigger, "/go2/emergency_damping")
        for msg_type, topic, key, converter in (
            (UInt8, "/go2/posture", "posture", lambda m: int(m.data)),
            (UInt8, "/go2/locomotion_mode", "mode", lambda m: int(m.data)),
            (JointState, "/joint_states", "joints", self._joint_state),
            (Imu, os.environ.get("GO2_MONITOR_IMU_TOPIC", "/go2/monitor/imu"), "imu", self._imu),
            (Odometry, "/odom", "odom", self._odom),
            (TwistStamped, "/go2/active_cmd_vel", "active_command", self._twist),
            (Joy, "/go2/teleop/joy", "controller_input", self._joy),
            (TwistStamped, "/cmd_vel", "navigation_command", self._twist),
            (DiagnosticArray, "/diagnostics", "diagnostics", self._diagnostics),
            (DiagnosticArray, "/cbf/status", "cbf_status", self._diagnostics),
        ):
            self.create_subscription(msg_type, topic, self._receive_latest(key, converter), 1)

    def _receive_latest(self, key, converter):
        def receive(message):
            received_at = time.time()
            if key in ("diagnostics", "cbf_status"):
                # Preserve distinct components even when several publishers share a topic.
                pending = self._pending.setdefault(key, (converter, {}))[1]
                for status in message.status:
                    pending[status.name] = (status, received_at)
            else:
                self._pending[key] = (converter, message, received_at)
        return receive

    def _flush_telemetry(self):
        pending, self._pending = self._pending, {}
        for key, item in pending.items():
            if key in ("diagnostics", "cbf_status"):
                converter, entries = item
                for status, received_at in entries.values():
                    self._callback(key, converter)(SimpleNamespace(status=[status]), received_at)
            else:
                converter, message, received_at = item
                self._callback(key, converter)(message, received_at)

    def _callback(self, key, converter):
        def receive(message, received_at=None):
            received_at = time.time() if received_at is None else received_at
            value = converter(message)
            with self._lock:
                if key in ("diagnostics", "cbf_status"):
                    for entry in value:
                        entry["received_at"] = received_at
                    previous = self._latest.get(key, {}).get("value", [])
                    value = value + [entry for entry in previous
                                     if entry["name"] not in {item["name"] for item in value}]
                self._latest[key] = {"value": value, "received_at": received_at}
        return receive

    @staticmethod
    def _joint_state(msg):
        return [{"name": name, "position": float(position),
                 "velocity": float(msg.velocity[i]) if i < len(msg.velocity) else None}
                for i, (name, position) in enumerate(zip(msg.name, msg.position))]

    @staticmethod
    def _imu(msg):
        return {"angular_velocity": [msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z],
                "linear_acceleration": [msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z],
                "orientation": [msg.orientation.w, msg.orientation.x, msg.orientation.y, msg.orientation.z]}

    @staticmethod
    def _odom(msg):
        return {"position": [msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z],
                "linear_velocity": [msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z]}

    @staticmethod
    def _twist(msg):
        return [msg.twist.linear.x, msg.twist.linear.y, msg.twist.angular.z]

    @staticmethod
    def _joy(msg):
        return {"axes": list(msg.axes), "buttons": list(msg.buttons)}

    @staticmethod
    def _diagnostics(msg):
        return [{"name": status.name,
                 "level": int.from_bytes(status.level, "little") if isinstance(status.level, bytes) else int(status.level),
                 "message": status.message,
                 "values": {entry.key: entry.value for entry in status.values}}
                for status in msg.status]

    def snapshot(self):
        with self._lock:
            latest = dict(self._latest)
        now = time.time()
        diagnostics = latest.get("diagnostics", {})
        controller = next((item for item in diagnostics.get("value", [])
                           if item["name"] == "go2_locomotion_controller"), None)
        controller_fresh = controller is not None and now - controller.get("received_at", 0) < 1.0
        controller_connected = controller_fresh
        robot_connected = (controller_connected and controller["level"] == 0
                           and controller["values"].get("low_state_fresh") == "True")
        latest["connection"] = {
            "controller": controller_connected,
            "robot": robot_connected,
            "stand_service": self._stand.service_is_ready(),
            "lay_service": self._lay.service_is_ready(),
            "reason": ("Controller diagnostics missing/stale" if not controller_connected else
                       controller["message"] if controller["level"] != 0 else
                       "Robot LowState missing/stale" if not robot_connected else "Receiving robot state"),
        }
        return latest

    def send_gamepad(self, axes, buttons):
        if not isinstance(axes, list) or len(axes) != 4 or not isinstance(buttons, list) or len(buttons) < 6:
            raise ValueError("expected four axes and at least six buttons")
        if any(not isinstance(value, (int, float)) or isinstance(value, bool)
               or not math.isfinite(value) or abs(value) > 1 for value in axes):
            raise ValueError("axes must be finite and between -1 and 1")
        if any(not isinstance(value, bool) for value in buttons):
            raise ValueError("buttons must be booleans")
        msg = Joy()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.axes = [float(value) for value in axes]
        msg.buttons = [int(value) for value in buttons]
        self._joy_pub.publish(msg)

    def neutral(self):
        self.send_gamepad([0.0] * 4, [False] * 16)

    async def set_mode(self, mode):
        if not self._mode_client.service_is_ready():
            return {"success": False, "message": "mode service unavailable"}
        request = SetLocomotionMode.Request()
        request.mode = mode
        future = self._mode_client.call_async(request)
        deadline = time.monotonic() + 3.0
        while not future.done() and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        if not future.done():
            return {"success": False, "message": "mode request timed out; check reported mode"}
        try:
            result = future.result()
            return {"success": bool(result.success), "message": result.message}
        except Exception as exc:
            return {"success": False, "message": str(exc)}

    async def posture(self, name: str):
        client = {"emergency": self._emergency, "stand": self._stand, "lay": self._lay, "lay_override": self._lay_override, "test_enable": self._test_enable, "test_disable": self._test_disable}[name]
        if not client.service_is_ready():
            return {"success": False, "message": "controller service unavailable"}
        future = client.call_async(Trigger.Request())
        deadline = time.monotonic() + 95.0
        while not future.done() and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        if not future.done():
            return {"success": False, "message": "controller response timed out; outcome unknown, check posture status"}
        try:
            result = future.result()
            return {"success": bool(result.success), "message": result.message}
        except Exception as exc:
            return {"success": False, "message": str(exc)}


class RosRuntime:
    def __init__(self):
        rclpy.init()
        self.node = MonitorRosAdapter()
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()

    def close(self):
        self.node.neutral()
        self.executor.shutdown()
        self.thread.join(timeout=2)
        self.node.destroy_node()
        rclpy.try_shutdown()
