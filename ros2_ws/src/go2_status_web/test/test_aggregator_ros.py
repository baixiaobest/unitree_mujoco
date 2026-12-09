"""Native monitor aggregator: fan-in rate, forwarding and diagnostic merging."""
from pathlib import Path
import os
import subprocess
import time

import pytest

rclpy = pytest.importorskip("rclpy")
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from ament_index_python.packages import get_package_prefix
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import UInt8
from go2_dds_ros2_bridge_msgs.msg import MonitorStatus


def aggregator_executable():
    executable = os.environ.get("MONITOR_AGGREGATOR_EXECUTABLE")
    if executable:
        return executable
    return str(Path(get_package_prefix("go2_status_web")) /
               "lib/go2_status_web/monitor_aggregator_cpp")


def spin(executor, seconds):
    deadline = time.time() + seconds
    while time.time() < deadline:
        executor.spin_once(timeout_sec=0.02)


def diagnostics_message(name, level=DiagnosticStatus.OK):
    message = DiagnosticArray()
    status = DiagnosticStatus()
    status.name = name
    status.level = level
    message.status = [status]
    return message


@pytest.fixture
def harness(request):
    assert int(os.environ.get("ROS_DOMAIN_ID", "0")) != 0, "Use an isolated ROS domain"
    rclpy.init()
    node = Node("aggregator_harness")
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executable = aggregator_executable()
    if not Path(executable).exists():
        rclpy.shutdown()
        pytest.skip("native aggregator not built: {}".format(executable))
    log = open("/tmp/monitor_aggregator_test.log", "w")
    process = subprocess.Popen(
        [executable, "--ros-args", "-p", "aggregate_rate_hz:=10.0",
         "-p", "use_sim_time:=" + str(getattr(request, "param", False)).lower()],
        stdout=log, stderr=log)
    try:
        yield node, executor, log, process
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        log.close()
        node.destroy_node()
        rclpy.shutdown()


def test_aggregate_forwards_latest_values_once_per_period(harness):
    node, executor, log, process = harness
    received = []
    node.create_subscription(MonitorStatus, "/go2/monitor/status", received.append, 50)
    posture_pub = node.create_publisher(UInt8, "/go2/posture", 10)
    joints_pub = node.create_publisher(JointState, "/joint_states", 10)
    imu_pub = node.create_publisher(Imu, "/go2/monitor/imu", 10)
    navigation_pub = node.create_publisher(TwistStamped, "/cmd_vel", 10)
    spin(executor, 1.0)

    posture = UInt8()
    posture.data = 4
    posture_pub.publish(posture)
    joints = JointState()
    joints.name = ["FL_hip_joint"]
    joints.position = [0.5]
    joints_pub.publish(joints)
    imu = Imu()
    imu.angular_velocity.z = 0.25
    imu_pub.publish(imu)
    command = TwistStamped()
    command.twist.linear.x = 0.3
    command.twist.angular.z = -0.1
    navigation_pub.publish(command)
    spin(executor, 0.6)

    assert received, "no aggregate published: " + open("/tmp/monitor_aggregator_test.log").read()[-800:]
    latest = received[-1]
    assert latest.posture == 4
    assert latest.posture_stamp.sec > 0
    assert latest.joints.name == ["FL_hip_joint"]
    assert latest.imu.angular_velocity.z == pytest.approx(0.25)
    assert latest.navigation_command.twist.linear.x == pytest.approx(0.3)
    # Keys that were never published keep a zero stamp: the adapter must not
    # invent values for them.
    assert latest.mode_stamp.sec == 0 and latest.mode == 0
    assert latest.diagnostics_stamp.sec == 0 and list(latest.diagnostics) == []

    before = len(received)
    spin(executor, 1.0)
    published = len(received) - before
    assert 7 <= published <= 13, published


def test_diagnostics_merge_across_publishers_and_keep_stale_entries(harness):
    node, executor, log, process = harness
    other = Node("aggregator_harness_second_publisher")
    other_executor = SingleThreadedExecutor()
    other_executor.add_node(other)
    received = []
    node.create_subscription(MonitorStatus, "/go2/monitor/status", received.append, 50)
    controller_pub = node.create_publisher(DiagnosticArray, "/diagnostics", 10)
    navigation_pub = other.create_publisher(DiagnosticArray, "/diagnostics", 10)
    spin(executor, 1.0)

    controller_pub.publish(diagnostics_message("go2_locomotion_controller"))
    spin(executor, 0.3)
    navigation_pub.publish(diagnostics_message("navigation", DiagnosticStatus.WARN))
    spin(executor, 0.4)

    latest = received[-1]
    names = {entry.status.name for entry in latest.diagnostics}
    # The controller published once and then went silent; its entry must persist
    # so the web monitor can still report the controller.
    assert names == {"go2_locomotion_controller", "navigation"}, names
    navigation = next(entry for entry in latest.diagnostics
                      if entry.status.name == "navigation")
    assert navigation.status.level == DiagnosticStatus.WARN
    for entry in latest.diagnostics:
        assert entry.received_at.sec > 0

    other.destroy_node()


def test_web_adapter_consumes_the_aggregate(harness):
    """End-to-end: C++ aggregator -> Python adapter -> browser snapshot."""
    from go2_status_web.ros_adapter import MonitorRosAdapter

    node, executor, log, process = harness
    adapter = MonitorRosAdapter()
    executor.add_node(adapter)
    try:
        posture_pub = node.create_publisher(UInt8, "/go2/posture", 10)
        spin(executor, 1.0)
        posture = UInt8()
        posture.data = 4
        posture_pub.publish(posture)
        deadline = time.time() + 3.0
        while time.time() < deadline:
            spin(executor, 0.05)
            if adapter.snapshot().get("posture", {}).get("value") == 4:
                break
        snapshot = adapter.snapshot()
        assert snapshot["posture"]["value"] == 4
        assert snapshot["posture"]["received_at"] > 0
        assert snapshot["connection"]["aggregator"]
        assert "joints" not in snapshot, "absent keys must stay absent"
    finally:
        executor.remove_node(adapter)
        adapter.destroy_node()


@pytest.mark.parametrize("harness", [True], indirect=True)
def test_simulated_time_keeps_wall_time_freshness_and_heartbeat(harness):
    """A paused simulation must not stale live telemetry or the monitor itself."""
    from go2_status_web.ros_adapter import MonitorRosAdapter

    node, executor, log, process = harness
    adapter = MonitorRosAdapter()
    executor.add_node(adapter)
    received = []
    node.create_subscription(MonitorStatus, "/go2/monitor/status", received.append, 50)
    clock_pub = node.create_publisher(Clock, "/clock", 10)
    posture_pub = node.create_publisher(UInt8, "/go2/posture", 10)
    diagnostic_pub = node.create_publisher(DiagnosticArray, "/diagnostics", 10)
    try:
        spin(executor, 1.0)
        started_at = time.time()
        deadline = time.monotonic() + 0.6
        while time.monotonic() < deadline:
            clock = Clock()
            clock.clock.sec = 123  # Deliberately frozen and far from Unix time.
            clock_pub.publish(clock)
            posture_pub.publish(UInt8(data=4))
            diagnostic = diagnostics_message("go2_locomotion_controller")
            diagnostic.status[0].values = [KeyValue(key="low_state_fresh", value="True")]
            diagnostic_pub.publish(diagnostic)
            spin(executor, 0.05)
        snapshot = adapter.snapshot()
        assert snapshot["connection"]["robot"], snapshot["connection"]
        for stamp in (snapshot["posture"]["received_at"],
                      snapshot["diagnostics"]["value"][0]["received_at"]):
            assert started_at <= stamp <= time.time()
        before = len(received)
        spin(executor, 1.2)
        assert len(received) - before >= 8, "heartbeat stopped with paused /clock"
        snapshot = adapter.snapshot()
        assert snapshot["connection"]["aggregator"]
        assert not snapshot["connection"]["controller"], "silent diagnostics must age out"
    finally:
        executor.remove_node(adapter)
        adapter.destroy_node()
