"""ROS-only data and command adapter for the web monitor.

The telemetry fan-in happens in C++ (`monitor_aggregator_cpp`): this node keeps
one 10 Hz subscription to `/go2/monitor/status` instead of one subscription per
monitored topic. On the Jetson the Python-side fan-in was the single largest
cost of this process (~35% of a core: rclpy pays a deserialisation and an
executor wakeup per message).

`/go2/teleop/joy` is publish-only here. The locomotion controller is the real
consumer, so the adapter records the message it just published as its own
`controller_input` state instead of subscribing to its own output. The
consumer-side delivery evidence lives in the controller diagnostics
(`browser_joy_fresh`), which the UI already renders.
"""

from __future__ import annotations

import asyncio
import math
import threading
import time

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Joy
from std_srvs.srv import Trigger
from go2_dds_ros2_bridge_msgs.msg import MonitorStatus
from go2_dds_ros2_bridge_msgs.srv import SetLocomotionMode

MONITOR_TOPIC = "/go2/monitor/status"
JOY_TOPIC = "/go2/teleop/joy"
AGGREGATE_TIMEOUT_S = 1.0
CONTROLLER_TIMEOUT_S = 1.0
SERVICE_REFRESH_S = 1.0


class MonitorRosAdapter(Node):
    def __init__(self):
        super().__init__("go2_status_web")
        self._lock = threading.Lock()
        self._latest = {}
        self._service_ready = {"stand": False, "lay": False}
        self._last_aggregate_at = 0.0
        self.create_timer(SERVICE_REFRESH_S, self._refresh_service_ready)
        self._joy_pub = self.create_publisher(Joy, JOY_TOPIC, 10)
        self._mode_client = self.create_client(SetLocomotionMode, "/go2/set_locomotion_mode")
        self._test_enable = self.create_client(Trigger, "/go2/inference_test_enable")
        self._test_disable = self.create_client(Trigger, "/go2/inference_test_disable")
        self._stand = self.create_client(Trigger, "/go2/stand_up")
        self._lay_override = self.create_client(Trigger, "/go2/lay_down_override")
        self._lay = self.create_client(Trigger, "/go2/lay_down")
        self._emergency = self.create_client(Trigger, "/go2/emergency_damping")
        self.create_subscription(MonitorStatus, MONITOR_TOPIC, self._on_monitor_status, 1)

    # -- telemetry ---------------------------------------------------------

    @staticmethod
    def _seconds(stamp):
        return stamp.sec + stamp.nanosec * 1e-9

    @staticmethod
    def _present(stamp):
        return stamp.sec != 0 or stamp.nanosec != 0

    def _store(self, key, stamp, value):
        self._latest[key] = {"value": value, "received_at": self._seconds(stamp)}

    def _on_monitor_status(self, message):
        """Translate the aggregate into the JSON fields the browser already reads.

        A zero stamp means the aggregator never received that key; leaving it
        absent keeps the UI on "Stale" instead of inventing a 1970 timestamp.
        """
        received_at = time.time()
        with self._lock:
            self._last_aggregate_at = received_at
            if self._present(message.posture_stamp):
                self._store("posture", message.posture_stamp, int(message.posture))
            if self._present(message.mode_stamp):
                self._store("mode", message.mode_stamp, int(message.mode))
            if self._present(message.joints_stamp):
                self._store("joints", message.joints_stamp, self._joint_state(message.joints))
            if self._present(message.imu_stamp):
                self._store("imu", message.imu_stamp, self._imu(message.imu))
            if self._present(message.odom_stamp):
                self._store("odom", message.odom_stamp, self._odom(message.odom))
            if self._present(message.active_command_stamp):
                self._store("active_command", message.active_command_stamp,
                            self._twist(message.active_command))
            if self._present(message.navigation_command_stamp):
                self._store("navigation_command", message.navigation_command_stamp,
                            self._twist(message.navigation_command))
            if self._present(message.diagnostics_stamp):
                self._store("diagnostics", message.diagnostics_stamp,
                            [self._status(entry) for entry in message.diagnostics])
            if self._present(message.cbf_status_stamp):
                self._store("cbf_status", message.cbf_status_stamp,
                            [self._status(entry) for entry in message.cbf_status])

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

    @classmethod
    def _status(cls, entry):
        status = entry.status
        level = status.level
        return {"name": status.name,
                "level": int.from_bytes(level, "little") if isinstance(level, bytes) else int(level),
                "message": status.message,
                "values": {item.key: item.value for item in status.values},
                "received_at": cls._seconds(entry.received_at)}

    def _refresh_service_ready(self):
        # rcl graph queries belong in the ROS thread; snapshot() runs on the
        # asyncio thread and must not make them at 10 Hz per browser tab.
        ready = {"stand": self._stand.service_is_ready(), "lay": self._lay.service_is_ready()}
        with self._lock:
            self._service_ready = ready

    def _record_controller_input(self, message):
        with self._lock:
            self._latest["controller_input"] = {"value": self._joy(message),
                                                "received_at": time.time()}

    # -- web ---------------------------------------------------------------

    def snapshot(self):
        with self._lock:
            latest = dict(self._latest)
            services = dict(self._service_ready)
            aggregate_at = self._last_aggregate_at
        now = time.time()
        aggregator_alive = now - aggregate_at < AGGREGATE_TIMEOUT_S
        diagnostics = latest.get("diagnostics", {})
        controller = next((item for item in diagnostics.get("value", [])
                           if item["name"] == "go2_locomotion_controller"), None)
        controller_fresh = controller is not None and now - controller.get("received_at", 0) < CONTROLLER_TIMEOUT_S
        controller_connected = controller_fresh
        robot_connected = (controller_connected and controller["level"] == 0
                           and controller["values"].get("low_state_fresh") == "True")
        if not aggregator_alive:
            reason = "Monitor aggregator silent; check monitor_aggregator_cpp"
        elif not controller_connected:
            reason = "Controller diagnostics missing/stale"
        elif controller["level"] != 0:
            reason = controller["message"]
        elif not robot_connected:
            reason = "Robot LowState missing/stale"
        else:
            reason = "Receiving robot state"
        latest["connection"] = {
            "controller": controller_connected,
            "robot": robot_connected,
            "aggregator": aggregator_alive,
            "stand_service": services["stand"],
            "lay_service": services["lay"],
            "reason": reason,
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
        self._record_controller_input(msg)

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
