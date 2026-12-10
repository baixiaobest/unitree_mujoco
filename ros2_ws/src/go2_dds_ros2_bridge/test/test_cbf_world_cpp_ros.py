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
from visualization_msgs.msg import Marker
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
from go2_dds_ros2_bridge_msgs.msg import (CbfScan3D, CbfControlSnapshot, CbfRayScan, CbfMemorySnapshot,
                                         CbfMemoryTraceBatch, CbfSolveTraceBatch)
from rclpy.qos import qos_profile_sensor_data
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


def temporal_executable():
    return str(Path(get_package_prefix("go2_dds_ros2_bridge")) / "lib/go2_dds_ros2_bridge/temporal_lidar_cpp")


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


def test_cpp_memory_observation_survives_passing_and_reaches_qp_trace(tmp_path):
    assert int(os.environ.get("ROS_DOMAIN_ID", "0")) != 0, "Use an isolated ROS domain"
    rclpy.init()
    harness = Node("cbf_memory_pipeline_test")
    world = Process(world_executable(), {"obstacle_memory_enabled": True}, {}, tmp_path / "memory_world.log")
    controller = Process(controller_executable(), {"obstacle_memory_enabled": True, "trace_enabled": True},
                         {"/cmd_vel": "/cbf/test_command"}, tmp_path / "memory_controller.log")
    try:
        broadcaster = StaticTransformBroadcaster(harness)
        broadcaster.sendTransform(static_transforms(harness))
        pose_pub = harness.create_publisher(Odometry, "/Odometry", 10)
        velocity_pub = harness.create_publisher(TwistStamped, "/estimated_velocity", 10)
        ray_pub = harness.create_publisher(CbfRayScan, "/cbf/scan_rays", qos_profile_sensor_data)
        policy_pub = harness.create_publisher(TwistStamped, "/policy_vel", 10)
        snapshots, traces, markers = [], [], []
        harness.create_subscription(CbfMemorySnapshot, "/cbf/memory_snapshot", snapshots.append, qos_profile_sensor_data)
        harness.create_subscription(CbfMemoryTraceBatch, "/cbf/memory_trace", traces.append, qos_profile_sensor_data)
        harness.create_subscription(Marker, "/cbf/debug_memory", markers.append, qos_profile_sensor_data)
        start = time.monotonic()
        sequence = 0
        last_scan = 0.
        while time.monotonic() - start < 4.0:
            elapsed = time.monotonic() - start
            now = harness.get_clock().now().nanoseconds
            stamp = Time(nanoseconds=now - 20_000_000).to_msg()
            x = 0.0 if elapsed < 1.8 else 1.2
            odom = Odometry()
            odom.header.frame_id, odom.child_frame_id, odom.header.stamp = "camera_init", "body", stamp
            odom.pose.pose.position.x = x
            odom.pose.pose.orientation.w = 1.
            pose_pub.publish(odom)
            velocity = TwistStamped()
            velocity.header.frame_id, velocity.header.stamp = "base_link", stamp
            velocity_pub.publish(velocity)
            policy = TwistStamped()
            policy.header.frame_id = "base_link"
            policy.header.stamp = Time(nanoseconds=now).to_msg()
            policy.twist.linear.x = 0.1
            policy_pub.publish(policy)
            if elapsed - last_scan > 0.12:
                msg = CbfRayScan()
                msg.capture_fov_deg = 180.0
                msg.scan.header = velocity.header
                msg.scan.scan_start = Time(nanoseconds=now - 50_000_000).to_msg()
                msg.scan.sequence = sequence
                sequence += 1
                if x == 0.0:
                    # One physical return agrees with an accepted front-bin hit.
                    msg.scan.hits[64] = 1
                    msg.scan.points_xyz_m[192:195] = [0.5, 0.0, 0.2]
                    msg.origins_xyz = [0.0, 0.0, 0.3]
                    msg.endpoints_xyz = [0.5, 0.0, 0.2]
                ray_pub.publish(msg)
                last_scan = elapsed
            rclpy.spin_once(harness, timeout_sec=0.01)
            assert world.process.poll() is None, world.log_text()
            assert controller.process.poll() is None, controller.log_text()
        assert any(msg.state.valid and msg.x for msg in snapshots), world.log_text()
        occupied = [marker for marker in markers if marker.points]
        assert occupied, world.log_text()
        assert all(marker.header.frame_id == "cbf_world" and marker.type == Marker.CUBE_LIST for marker in occupied)
        assert abs(occupied[0].scale.x - 0.1) < 1e-6
        assert len(markers) >= 10
        records = [record for batch in traces for record in batch.records]
        assert any(any(record.selected) for record in records), controller.log_text()
        assert any(len(record.x) > 0 for record in records)
    finally:
        controller.close()
        world.close()
        harness.destroy_node()
        rclpy.shutdown()


def test_cpp_memory_is_cleared_by_three_physical_ray_scans(tmp_path):
    assert int(os.environ.get("ROS_DOMAIN_ID", "0")) != 0, "Use an isolated ROS domain"
    rclpy.init()
    harness = Node("cbf_memory_clearing_test")
    world = Process(world_executable(), {"obstacle_memory_enabled": True}, {}, tmp_path / "clear_world.log")
    try:
        broadcaster = StaticTransformBroadcaster(harness)
        broadcaster.sendTransform(static_transforms(harness))
        pose_pub = harness.create_publisher(Odometry, "/Odometry", 10)
        velocity_pub = harness.create_publisher(TwistStamped, "/estimated_velocity", 10)
        ray_pub = harness.create_publisher(CbfRayScan, "/cbf/scan_rays", qos_profile_sensor_data)
        snapshots = []
        harness.create_subscription(CbfMemorySnapshot, "/cbf/memory_snapshot", snapshots.append, qos_profile_sensor_data)
        start = time.monotonic()
        sequence, last_scan = 0, 0.
        while time.monotonic() - start < 3.5:
            elapsed = time.monotonic() - start
            now = harness.get_clock().now().nanoseconds
            stamp = Time(nanoseconds=now - 20_000_000).to_msg()
            odom = Odometry()
            odom.header.frame_id, odom.child_frame_id, odom.header.stamp = "camera_init", "body", stamp
            odom.pose.pose.orientation.w = 1.
            pose_pub.publish(odom)
            velocity = TwistStamped()
            velocity.header.frame_id, velocity.header.stamp = "base_link", stamp
            velocity_pub.publish(velocity)
            if elapsed - last_scan > 0.12:
                msg = CbfRayScan()
                msg.capture_fov_deg = 180.0
                msg.scan.header = velocity.header
                msg.scan.scan_start = Time(nanoseconds=now - 50_000_000).to_msg()
                msg.scan.sequence = sequence
                sequence += 1
                msg.origins_xyz = [0.0, 0.0, 0.3]
                if elapsed < 1.7:
                    msg.scan.hits[64] = 1
                    msg.scan.points_xyz_m[192:195] = [0.5, 0.0, 0.2]
                    msg.endpoints_xyz = [0.5, 0.0, 0.2]
                else:
                    msg.endpoints_xyz = [2.0, 0.0, -0.1]
                ray_pub.publish(msg)
                last_scan = elapsed
            rclpy.spin_once(harness, timeout_sec=0.01)
            assert world.process.poll() is None, world.log_text()
        assert any(msg.state.valid and msg.x for msg in snapshots), world.log_text()
        assert any(msg.state.valid and not msg.x and msg.cleared >= 1 for msg in snapshots), world.log_text()
    finally:
        world.close()
        harness.destroy_node()
        rclpy.shutdown()


@pytest.mark.parametrize('limit', [1, 16])
def test_cpp_controller_adds_memory_to_all_64_existing_points(tmp_path, limit):
    assert int(os.environ.get("ROS_DOMAIN_ID", "0")) != 0, "Use an isolated ROS domain"
    rclpy.init()
    harness = Node("cbf_memory_capacity_test")
    controller = Process(controller_executable(), {"obstacle_memory_enabled": True, "trace_enabled": True,
                                                   "memory_max_constraints": limit},
                         {"/cmd_vel": "/cbf/test_command"}, tmp_path / "capacity_controller.log")
    try:
        policy_pub = harness.create_publisher(TwistStamped, "/policy_vel", 10)
        memory_pub = harness.create_publisher(CbfMemorySnapshot, "/cbf/memory_snapshot", qos_profile_sensor_data)
        solves, memories = [], []
        harness.create_subscription(CbfSolveTraceBatch, "/cbf/solve_trace", solves.append, qos_profile_sensor_data)
        harness.create_subscription(CbfMemoryTraceBatch, "/cbf/memory_trace", memories.append, qos_profile_sensor_data)
        start = time.monotonic()
        # The 16-point case runs through a complete 256-record ring wrap.
        duration = 6.5 if limit == 16 else 2.0
        while time.monotonic() - start < duration:
            now = harness.get_clock().now().nanoseconds
            stamp = Time(nanoseconds=now - 10_000_000).to_msg()
            msg = CbfMemorySnapshot()
            msg.max_age_s = 3.0
            msg.cell_size_m = 0.1
            state = msg.state
            state.valid = True
            state.session_id = state.scan.session_id = 'test-session'
            state.header.frame_id = state.scan.header.frame_id = 'cbf_world'
            state.header.stamp = state.scan.header.stamp = stamp
            state.scan.scan_start = Time(nanoseconds=now - 50_000_000).to_msg()
            for i in range(64):
                angle = -1.3 + 2.6 * i / 63
                state.scan.hits[i] = 1
                state.scan.points_xy_m[2*i:2*i+2] = [1.5 * math.cos(angle), 1.5 * math.sin(angle)]
            for i in range(16):
                angle = math.pi / 2 + math.pi * (i + .5) / 16
                msg.x.append(1.5 * math.cos(angle))
                msg.y.append(1.5 * math.sin(angle))
                msg.z.append(.2)
                msg.observed_at.append((now - 20_000_000) * 1e-9)
            memory_pub.publish(msg)
            policy = TwistStamped()
            policy.header.frame_id = 'base_link'
            policy.header.stamp = Time(nanoseconds=now).to_msg()
            policy_pub.publish(policy)
            rclpy.spin_once(harness, timeout_sec=0.01)
            assert controller.process.poll() is None, controller.log_text()
        solve_records = [record for batch in solves for record in batch.records]
        memory_records = [record for batch in memories for record in batch.records]
        by_cycle = {(r.sequence, r.stamp.sec, r.stamp.nanosec): r for r in memory_records}
        pairs = [(record, by_cycle.get((record.sequence, record.stamp.sec, record.stamp.nanosec)))
                 for record in solve_records]
        assert any(len(solve.selected_x) == 64 + limit and memory is not None and sum(memory.selected) == limit
                   and len(memory.x) == 16 and memory.cell_size_m == 0.1
                   for solve, memory in pairs), controller.log_text()
        if limit == 16:
            assert any(solve.sequence >= 256 and len(solve.selected_x) == 80 and memory is not None and
                       sum(memory.selected) == 16 for solve, memory in pairs), controller.log_text()
    finally:
        controller.close()
        harness.destroy_node()
        rclpy.shutdown()


def test_trace_runs_without_memory_trace_when_memory_is_disabled(tmp_path):
    assert int(os.environ.get("ROS_DOMAIN_ID", "0")) != 0, "Use an isolated ROS domain"
    rclpy.init()
    harness = Node("cbf_trace_without_memory_test")
    controller = Process(controller_executable(), {"obstacle_memory_enabled": False, "trace_enabled": True},
                         {"/cmd_vel": "/cbf/test_command"}, tmp_path / "trace_controller.log")
    try:
        solves = []
        harness.create_subscription(CbfSolveTraceBatch, "/cbf/solve_trace", solves.append, qos_profile_sensor_data)
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and not any(batch.records for batch in solves):
            rclpy.spin_once(harness, timeout_sec=.02)
            assert controller.process.poll() is None, controller.log_text()
        assert any(batch.records for batch in solves), controller.log_text()
        assert not harness.get_publishers_info_by_topic('/cbf/memory_trace')
    finally:
        controller.close()
        harness.destroy_node()
        rclpy.shutdown()


def test_memory_cell_duplicate_inflates_existing_static_constraint(tmp_path):
    assert int(os.environ.get("ROS_DOMAIN_ID", "0")) != 0, "Use an isolated ROS domain"
    rclpy.init()
    harness = Node("cbf_memory_duplicate_test")
    controller = Process(controller_executable(), {"obstacle_memory_enabled": True, "trace_enabled": True},
                         {"/cmd_vel": "/cbf/test_command"}, tmp_path / "duplicate_controller.log")
    try:
        policy_pub = harness.create_publisher(TwistStamped, "/policy_vel", 10)
        memory_pub = harness.create_publisher(CbfMemorySnapshot, "/cbf/memory_snapshot", qos_profile_sensor_data)
        solves, memories = [], []
        harness.create_subscription(CbfSolveTraceBatch, "/cbf/solve_trace", solves.append, qos_profile_sensor_data)
        harness.create_subscription(CbfMemoryTraceBatch, "/cbf/memory_trace", memories.append, qos_profile_sensor_data)
        start = time.monotonic()
        while time.monotonic() - start < 2.0:
            now = harness.get_clock().now().nanoseconds
            stamp = Time(nanoseconds=now - 10_000_000).to_msg()
            msg = CbfMemorySnapshot()
            msg.max_age_s, msg.cell_size_m = 3.0, .1
            state = msg.state
            state.valid = True
            state.session_id = state.scan.session_id = 'duplicate-session'
            state.header.frame_id = state.scan.header.frame_id = 'cbf_world'
            state.header.stamp = state.scan.header.stamp = stamp
            state.scan.scan_start = Time(nanoseconds=now - 50_000_000).to_msg()
            state.scan.static_hits[0] = 1
            state.scan.static_points_xy_m[0:2] = [-1.02, .02]
            msg.x, msg.y, msg.z = [-1.03], [.03], [.2]
            msg.observed_at = [(now - 20_000_000) * 1e-9]
            memory_pub.publish(msg)
            policy = TwistStamped()
            policy.header.frame_id = 'base_link'
            policy.header.stamp = Time(nanoseconds=now).to_msg()
            policy_pub.publish(policy)
            rclpy.spin_once(harness, timeout_sec=.01)
            assert controller.process.poll() is None, controller.log_text()
        memory_records = [record for batch in memories for record in batch.records]
        solve_records = {(r.sequence, r.stamp.sec, r.stamp.nanosec): r for batch in solves for r in batch.records}
        matching = [(r, solve_records.get((r.sequence, r.stamp.sec, r.stamp.nanosec))) for r in memory_records]
        covered = [(memory, solve) for memory, solve in matching
                   if list(memory.represented_by_existing) == [True] and list(memory.selected) == [False] and
                   solve is not None and len(solve.selected_x) == 1]
        assert covered, controller.log_text()
        solve = covered[-1][1]
        expected_b = solve.gamma1 * solve.gamma2 * (1.02**2 + .02**2 - (solve.margin + math.sqrt(2)*.1)**2)
        assert solve.row_b[0] == pytest.approx(expected_b, abs=1e-6)
    finally:
        controller.close()
        harness.destroy_node()
        rclpy.shutdown()


def test_memory_pipeline_from_cloud_to_qp_trace(tmp_path):
    assert int(os.environ.get("ROS_DOMAIN_ID", "0")) != 0, "Use an isolated ROS domain"
    rclpy.init()
    harness = Node("cbf_memory_full_pipeline")
    world = Process(world_executable(), {"obstacle_memory_enabled": True}, {}, tmp_path / "full_world.log")
    controller = Process(controller_executable(), {"obstacle_memory_enabled": True, "trace_enabled": True},
                         {"/cmd_vel": "/cbf/test_command"}, tmp_path / "full_controller.log")
    temporal = Process(temporal_executable(), {"obstacle_memory_enabled": True, "debug_enabled": False},
                       {}, tmp_path / "full_temporal.log")
    try:
        static = StaticTransformBroadcaster(harness)
        transforms = static_transforms(harness)
        lidar_tf = TransformStamped()
        lidar_tf.header.frame_id, lidar_tf.child_frame_id = 'base_link', 'utlidar_lidar'
        lidar_tf.transform.rotation.w = 1.
        static.sendTransform(transforms + [lidar_tf])
        dynamic = TransformBroadcaster(harness)
        pose_pub = harness.create_publisher(Odometry, '/Odometry', 10)
        velocity_pub = harness.create_publisher(TwistStamped, '/estimated_velocity', 10)
        cloud_pub = harness.create_publisher(PointCloud2, '/utlidar/time_corrected/cloud', 10)
        policy_pub = harness.create_publisher(TwistStamped, '/policy_vel', 10)
        traces = []
        harness.create_subscription(CbfMemoryTraceBatch, '/cbf/memory_trace', traces.append, qos_profile_sensor_data)
        start, last_cloud = time.monotonic(), 0.
        while time.monotonic() - start < 5.0:
            elapsed = time.monotonic() - start
            now = harness.get_clock().now().nanoseconds
            stamp = Time(nanoseconds=now - 20_000_000).to_msg()
            x = 0. if elapsed < 2.6 else 1.2
            odom = Odometry()
            odom.header.frame_id, odom.child_frame_id, odom.header.stamp = 'camera_init', 'body', stamp
            odom.pose.pose.position.x = x
            odom.pose.pose.orientation.w = 1.
            pose_pub.publish(odom)
            transform = TransformStamped()
            transform.header, transform.child_frame_id = odom.header, 'body'
            transform.transform.translation.x = x
            transform.transform.rotation.w = 1.
            dynamic.sendTransform(transform)
            velocity = TwistStamped()
            velocity.header.frame_id, velocity.header.stamp = 'base_link', stamp
            velocity_pub.publish(velocity)
            policy = TwistStamped()
            policy.header.frame_id = 'base_link'
            policy.header.stamp = Time(nanoseconds=now).to_msg()
            policy_pub.publish(policy)
            if elapsed > 0.7 and elapsed - last_cloud > 0.15:
                for offset in (0, 65_000_000):
                    points = np.zeros((64, 4), dtype='<f4')
                    points[:, 0] = 0.5 if x == 0. else 4.0
                    points[:, 2] = 0.2
                    points[:, 3] = np.linspace(0., .06, len(points))
                    cloud = PointCloud2()
                    cloud.header.frame_id = 'utlidar_lidar'
                    cloud.header.stamp = Time(nanoseconds=now - 220_000_000 + offset).to_msg()
                    cloud.width, cloud.height, cloud.point_step = len(points), 1, 16
                    cloud.row_step = cloud.width * cloud.point_step
                    cloud.fields = [PointField(name=name, offset=i*4, datatype=PointField.FLOAT32, count=1)
                                    for i, name in enumerate(('x', 'y', 'z', 'time'))]
                    cloud.data = points.tobytes()
                    cloud_pub.publish(cloud)
                last_cloud = elapsed
            rclpy.spin_once(harness, timeout_sec=.01)
            for process in (world, controller, temporal):
                assert process.process.poll() is None, process.log_text()
        records = [record for batch in traces for record in batch.records]
        assert any(len(record.x) for record in records), temporal.log_text() + world.log_text()
        assert any(any(record.selected) for record in records), controller.log_text()
    finally:
        temporal.close()
        controller.close()
        world.close()
        harness.destroy_node()
        rclpy.shutdown()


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
