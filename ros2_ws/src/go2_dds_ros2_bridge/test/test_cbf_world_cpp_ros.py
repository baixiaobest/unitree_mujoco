"""C++ world-state node against the existing controller; no robot/DDS SDK needed."""
from pathlib import Path
import math
import os
import subprocess
import time

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from geometry_msgs.msg import TransformStamped, TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2, PointField
from diagnostic_msgs.msg import DiagnosticArray
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster
from go2_dds_ros2_bridge_msgs.msg import CbfScan3D, CbfControlSnapshot
from go2_dds_ros2_bridge.cbf_world import pose_at
from ament_index_python.packages import get_package_prefix


def world_executable():
    executable = os.environ.get("CBF_WORLD_EXECUTABLE")
    if executable:
        return executable
    return str(Path(get_package_prefix("go2_cbf_control")) / "lib/go2_cbf_control/cbf_world_state_cpp")


def controller_executable():
    executable = os.environ.get("CBF_TEST_EXECUTABLE")
    if executable:
        return executable
    return str(Path(get_package_prefix("go2_cbf_control")) / "lib/go2_cbf_control/cbf_control")


def stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


class Process:
    def __init__(self, executable, parameters, remaps, log_path):
        if not Path(executable).exists():
            pytest.skip(f"native executable not built: {executable}")
        self.log = open(log_path, "w")
        arguments = [executable, "--ros-args"]
        for key, value in parameters.items():
            if isinstance(value, bool):
                value = "true" if value else "false"
            arguments.extend(["-p", f"{key}:={value}"])
        for source, destination in remaps.items():
            arguments.extend(["-r", f"{source}:={destination}"])
        self.process = subprocess.Popen(arguments, stdout=self.log, stderr=self.log)

    def log_text(self):
        self.log.flush()
        return Path(self.log.name).read_text()

    def close(self):
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5)
        self.log.close()


def static_transforms(node):
    broadcasts = []
    for parent, child, xyz in [
        ("camera_init_correct", "camera_init", [0.7, -0.2, 0.1]),
        ("body", "base_link", [0.03, 0.0, -0.04]),
    ]:
        transform = TransformStamped()
        transform.header.frame_id = parent
        transform.child_frame_id = child
        transform.header.stamp = node.get_clock().now().to_msg()
        transform.transform.rotation.w = 1.0
        transform.transform.translation.x = xyz[0]
        transform.transform.translation.y = xyz[1]
        transform.transform.translation.z = xyz[2]
        broadcasts.append(transform)
    return broadcasts


def test_cpp_world_pipeline_and_controller(tmp_path):
    assert int(os.environ.get("ROS_DOMAIN_ID", "0")) != 0, "Use an isolated ROS domain"
    rclpy.init()
    harness = Node("cbf_world_cpp_harness")
    executor = SingleThreadedExecutor()
    executor.add_node(harness)
    world = Process(
        world_executable(), {}, {}, tmp_path / "world.log")
    controller = Process(
        controller_executable(),
        {"enable_navigation_slew": False},
        {"/cmd_vel": "/cbf/test_command"},
        tmp_path / "controller.log",
    )
    try:
        broadcaster = StaticTransformBroadcaster(harness)
        transforms = static_transforms(harness)
        broadcaster.sendTransform(transforms)

        pose_pub = harness.create_publisher(Odometry, "/Odometry", 10)
        velocity_pub = harness.create_publisher(TwistStamped, "/estimated_velocity", 10)
        scan_pub = harness.create_publisher(CbfScan3D, "/cbf/scan_xyz", 10)
        policy_pub = harness.create_publisher(TwistStamped, "/policy_vel", 10)
        snapshots = []
        commands = []
        diagnostics = []
        harness.create_subscription(CbfControlSnapshot, "/cbf/snapshot", snapshots.append, 100)
        harness.create_subscription(TwistStamped, "/cbf/test_command", commands.append, 100)
        harness.create_subscription(DiagnosticArray, "/cbf/status", diagnostics.append, 100)

        origin = harness.get_clock().now().nanoseconds
        history = []
        sequence = 0
        last_scan = 0
        fixed = np.array([2.0, 1.0, 0.7])

        def spin(seconds):
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                assert world.process.poll() is None, world.log_text()
                assert controller.process.poll() is None, controller.log_text()
                rclpy.spin_once(harness, timeout_sec=0.005)

        def cycle(publish_state=True, publish_scan=True):
            nonlocal sequence, last_scan
            now = harness.get_clock().now().nanoseconds
            stamp = now - 20_000_000
            elapsed = (stamp - origin) * 1e-9
            yaw = 0.3 * elapsed
            c, s = math.cos(yaw), math.sin(yaw)
            rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            position = np.array([0.2 * elapsed, 0.1 * elapsed, 0.0])
            if publish_state:
                odometry = Odometry()
                odometry.header.frame_id = "camera_init"
                odometry.child_frame_id = "body"
                odometry.header.stamp = Time(nanoseconds=stamp).to_msg()
                odometry.pose.pose.position.x = float(position[0])
                odometry.pose.pose.position.y = float(position[1])
                odometry.pose.pose.position.z = float(position[2])
                odometry.pose.pose.orientation.z = math.sin(yaw / 2)
                odometry.pose.pose.orientation.w = math.cos(yaw / 2)
                pose_pub.publish(odometry)
                history.append((stamp, position, np.array([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)])))
                velocity = TwistStamped()
                velocity.header = odometry.header
                velocity.header.frame_id = "base_link"
                body_velocity = rotation.T @ np.array([0.2, 0.1, 0.0])
                velocity.twist.linear.x = float(body_velocity[0])
                velocity.twist.linear.y = float(body_velocity[1])
                velocity.twist.linear.z = float(body_velocity[2])
                velocity_pub.publish(velocity)
                if publish_scan and now - last_scan > 160_000_000:
                    scan = CbfScan3D()
                    scan.header = velocity.header
                    scan.scan_start = Time(nanoseconds=stamp - 130_000_000).to_msg()
                    scan.sequence = sequence
                    sequence += 1
                    body_point = rotation.T @ (fixed - position) - np.array([0.03, 0.0, -0.04])
                    scan.points_xyz_m[:3] = body_point.tolist()
                    scan.hits[0] = 1
                    scan.capture_points_xyz_m[:3] = body_point.tolist()
                    scan.ray_states[0] = 2
                    scan_pub.publish(scan)
                    last_scan = now
            policy = TwistStamped()
            policy.header.stamp = Time(nanoseconds=now).to_msg()
            policy.header.frame_id = "base_link"
            policy.twist.linear.x = 0.4
            policy_pub.publish(policy)
            spin(0.02)

        for _ in range(150):
            cycle()
        valid = [snapshot for snapshot in snapshots if snapshot.valid]
        assert len(valid) > 20
        for snapshot in valid:
            position, rotation, _ = pose_at(history, stamp_ns(snapshot.header.stamp))
            expected_xy = (position + rotation @ np.array([0.03, 0.0, -0.04]) + [0.7, -0.2, 0.1])[:2]
            np.testing.assert_allclose(snapshot.robot_xy_m, expected_xy, atol=1e-5)
            np.testing.assert_allclose(snapshot.scan.points_xy_m[:2], [2.7, 0.8], atol=1e-5)
            np.testing.assert_allclose(snapshot.scan.capture_points_xy_m[:2], [2.7, 0.8], atol=1e-5)
            assert snapshot.scan.ray_states[0] == 2
            np.testing.assert_allclose(snapshot.velocity_xy_mps, [0.2, 0.1], atol=1e-5)
        assert any(
            stamp_ns(snapshot.header.stamp) - stamp_ns(snapshot.scan.scan_start) > 200_000_000
            for snapshot in valid)
        assert any(abs(command.twist.linear.x) > 0.1 for command in commands)

        # Publish-on-change: with no fresh state the evaluated snapshot cannot
        # change, so the node must stop re-publishing within the state timeout.
        before = len(snapshots)
        spin(0.15)
        assert len(snapshots) - before <= 3, "unchanged snapshots were re-published"

        # Releveling must not move the frozen CBF reference.
        transforms[0].transform.translation.x = 10.0
        broadcaster.sendTransform(transforms)
        for _ in range(10):
            cycle()
        np.testing.assert_allclose(
            [snapshot for snapshot in snapshots if snapshot.valid][-1].scan.points_xy_m[:2],
            [2.7, 0.8], atol=1e-5)

        # Missing state produces explicit invalid snapshots, then fallback.
        for _ in range(12):
            cycle(False, False)
        assert any(not snapshot.valid and snapshot.reason == "state_stale" for snapshot in snapshots[-20:])

        old_session = valid[-1].session_id
        client = harness.create_client(Trigger, "/cbf/reset_world")
        assert client.wait_for_service(timeout_sec=1)
        future = client.call_async(Trigger.Request())
        while not future.done():
            rclpy.spin_once(harness, timeout_sec=0.01)
        assert future.result().success
        for _ in range(25):
            cycle()
        fresh = [
            snapshot for snapshot in snapshots
            if snapshot.valid and snapshot.session_id != old_session
        ]
        assert fresh
        np.testing.assert_allclose(fresh[-1].scan.points_xy_m[:2], [12.0, 0.8], atol=1e-5)

        rows = [{value.key: value.value for value in array.status[0].values}
                for array in diagnostics if array.status]
        assert rows
        assert any(row.get("fallback_reason") == "healthy" for row in rows)
    finally:
        world.close()
        controller.close()
        executor.shutdown()
        harness.destroy_node()
        rclpy.shutdown()


def test_publish_every_tick_when_disabled(tmp_path):
    """publish_on_change:=false restores the Python node's 100 Hz output."""
    assert int(os.environ.get("ROS_DOMAIN_ID", "0")) != 0, "Use an isolated ROS domain"
    rclpy.init()
    harness = Node("cbf_world_cpp_rate_harness")
    executor = SingleThreadedExecutor()
    executor.add_node(harness)
    world = Process(
        world_executable(), {"publish_on_change": False},
        {"/cbf/snapshot": "/cbf/raw_snapshot"}, tmp_path / "world_raw.log")
    try:
        stamps = []
        harness.create_subscription(CbfControlSnapshot, "/cbf/raw_snapshot",
                                    lambda message: stamps.append(message.header.stamp), 100)
        start = time.monotonic()
        while time.monotonic() - start < 0.5:
            assert world.process.poll() is None, world.log_text()
            rclpy.spin_once(harness, timeout_sec=0.005)
        # No TF/state is published: every tick is an invalid snapshot.
        assert len(stamps) > 25, f"only {len(stamps)} snapshots in 0.5 s"
    finally:
        world.close()
        executor.shutdown()
        harness.destroy_node()
        rclpy.shutdown()


def test_float32_map_cloud_preserves_rear_obstacle_coordinates(tmp_path):
    """Exercise the wire decoder, rather than passing doubles to merge_map_rear."""
    assert int(os.environ.get("ROS_DOMAIN_ID", "0")) != 0
    rclpy.init()
    harness = Node("cbf_world_cpp_map_harness")
    world = Process(world_executable(), {"map_rear_obstacles": True}, {},
                    tmp_path / "world_map.log")
    try:
        broadcaster = StaticTransformBroadcaster(harness)
        broadcaster.sendTransform(static_transforms(harness))
        pose_pub = harness.create_publisher(Odometry, "/Odometry", 10)
        velocity_pub = harness.create_publisher(TwistStamped, "/estimated_velocity", 10)
        scan_pub = harness.create_publisher(CbfScan3D, "/cbf/scan_xyz", 10)
        map_pub = harness.create_publisher(PointCloud2, "/cbf/map_rear_obstacles", 10)
        snapshots = []
        harness.create_subscription(CbfControlSnapshot, "/cbf/snapshot", snapshots.append, 100)
        end = time.monotonic() + 2.0
        sequence = 0
        while time.monotonic() < end:
            assert world.process.poll() is None, world.log_text()
            stamp = harness.get_clock().now().to_msg()
            pose = Odometry()
            pose.header.stamp = stamp
            pose.header.frame_id = "camera_init"
            pose.child_frame_id = "body"
            pose.pose.pose.orientation.w = 1.0
            pose_pub.publish(pose)
            velocity = TwistStamped()
            velocity.header.stamp = stamp
            velocity.header.frame_id = "base_link"
            velocity_pub.publish(velocity)
            scan = CbfScan3D()
            scan.header = velocity.header
            scan.scan_start = stamp
            scan.sequence = sequence
            sequence += 1
            scan_pub.publish(scan)
            cloud = PointCloud2()
            cloud.header.stamp = stamp
            cloud.header.frame_id = "camera_init_correct"
            cloud.height, cloud.width = 1, 1
            cloud.point_step = cloud.row_step = 12
            cloud.fields = [PointField(name=name, offset=4 * index,
                                       datatype=PointField.FLOAT32, count=1)
                            for index, name in enumerate(("x", "y", "z"))]
            cloud.data = np.array([[-1.25, 0.5, 0.75]], dtype="<f4").tobytes()
            map_pub.publish(cloud)
            deadline = time.monotonic() + 0.02
            while time.monotonic() < deadline:
                rclpy.spin_once(harness, timeout_sec=0.005)
        valid = [snapshot for snapshot in snapshots if snapshot.valid]
        assert valid, world.log_text()
        scan = valid[-1].scan
        hits = np.asarray(scan.static_hits, dtype=bool)
        assert hits.sum() == 1, "mapped rear obstacle was dropped"
        np.testing.assert_allclose(
            np.asarray(scan.static_points_xy_m).reshape(-1, 2)[hits],
            [[-1.25, 0.5]], atol=1e-7)
    finally:
        world.close()
        harness.destroy_node()
        rclpy.shutdown()
