"""Native cbf_map_obstacles node; no robot/DDS SDK needed."""
from pathlib import Path
import os
import subprocess
import time

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from visualization_msgs.msg import MarkerArray
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
from ament_index_python.packages import get_package_prefix

LIDAR_XY = (0.3183, 0.00482)


def map_executable():
    executable = os.environ.get("CBF_MAP_EXECUTABLE")
    if executable:
        return executable
    return str(Path(get_package_prefix("go2_cbf_control")) /
               "lib/go2_cbf_control/cbf_map_obstacles_cpp")


def write_map(path, floor_extent=3.0, height=0.0):
    """Flat floor plus a three-point obstacle cluster 1.8 m behind the robot."""
    axis = np.arange(-floor_extent, floor_extent + 1e-9, 0.1)
    floor = np.array([[x, y, height] for x in axis for y in axis])
    obstacle = np.array([[-1.50, 0.30, 0.50], [-1.54, 0.32, 0.52], [-1.47, 0.28, 0.48]])
    points = np.vstack((floor, obstacle))
    header = ("VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
              "WIDTH {}\nHEIGHT 1\nPOINTS {}\nDATA ascii\n").format(len(points), len(points))
    body = "\n".join("{} {} {}".format(*sample) for sample in points)
    path.write_text(header + body + "\n")
    return obstacle


class Process:
    def __init__(self, executable, parameters, log_path):
        if not Path(executable).exists():
            pytest.skip("native executable not built: {}".format(executable))
        self.log = open(log_path, "w")
        arguments = [executable, "--ros-args"]
        for key, value in parameters.items():
            if isinstance(value, bool):
                value = "true" if value else "false"
            arguments.extend(["-p", "{}:={}".format(key, value)])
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


def cloud_points(message):
    count = len(message.data) // 12
    if count == 0:
        return np.zeros((0, 3))
    return np.frombuffer(message.data, dtype='<f4').reshape(-1, 3)[:, :3].astype(np.float64)


class Harness:
    def __init__(self):
        self.node = Node("cbf_map_cpp_harness")
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.broadcaster = TransformBroadcaster(self.node)
        self.static_broadcaster = StaticTransformBroadcaster(self.node)
        self.odom_pub = self.node.create_publisher(Odometry, "/Odometry", 10)
        self.icp_pub = self.node.create_publisher(PoseWithCovarianceStamped, "/icp_result", 10)
        self.reset_pub = self.node.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        self.rear = []
        self.filtered = []
        self.rejected = []
        self.floor = []
        self.node.create_subscription(PointCloud2, "/cbf/map_rear_obstacles", self.rear.append, 50)
        self.node.create_subscription(PointCloud2, "/cbf/map_filtered_obstacles",
                                      self.filtered.append, 50)
        self.node.create_subscription(PointCloud2, "/cbf/map_rejected_obstacles",
                                      self.rejected.append, 50)
        transform = TransformStamped()
        transform.header.frame_id = "map"
        transform.child_frame_id = "body"
        transform.header.stamp = self.node.get_clock().now().to_msg()
        transform.transform.rotation.w = 1.0
        self.static_broadcaster.sendTransform(transform)

    def subscribe_floor(self):
        self.node.create_subscription(MarkerArray, "/cbf/map_floor", self.floor.append, 50)

    def send_icp(self, position=(0.0, 0.0, 0.0)):
        message = PoseWithCovarianceStamped()
        message.header.frame_id = "map"
        message.header.stamp = self.node.get_clock().now().to_msg()
        message.pose.pose.position.x = position[0]
        message.pose.pose.position.y = position[1]
        message.pose.pose.position.z = position[2]
        message.pose.pose.orientation.w = 1.0
        self.icp_pub.publish(message)

    def send_pose(self, yaw=0.0, position=(0.0, 0.0, 0.0)):
        stamp = self.node.get_clock().now().to_msg()
        transform = TransformStamped()
        transform.header.frame_id = "map"
        transform.child_frame_id = "base_link"
        transform.header.stamp = stamp
        transform.transform.translation.x = position[0]
        transform.transform.translation.y = position[1]
        transform.transform.translation.z = position[2]
        transform.transform.rotation.z = float(np.sin(0.5 * yaw))
        transform.transform.rotation.w = float(np.cos(0.5 * yaw))
        self.broadcaster.sendTransform(transform)

        odometry = Odometry()
        odometry.header.frame_id = "camera_init"
        odometry.child_frame_id = "body"
        odometry.header.stamp = stamp
        odometry.pose.pose.position.x = position[0]
        odometry.pose.pose.position.y = position[1]
        odometry.pose.pose.position.z = position[2]
        odometry.pose.pose.orientation.z = float(np.sin(0.5 * yaw))
        odometry.pose.pose.orientation.w = float(np.cos(0.5 * yaw))
        self.odom_pub.publish(odometry)

    def spin(self, seconds, publish_pose=None):
        deadline = time.time() + seconds
        while time.time() < deadline:
            if publish_pose is not None:
                self.send_pose(*publish_pose)
            self.executor.spin_once(timeout_sec=0.02)

    def close(self):
        self.node.destroy_node()


@pytest.fixture
def harness():
    assert int(os.environ.get("ROS_DOMAIN_ID", "0")) != 0, "Use an isolated ROS domain"
    rclpy.init()
    runner = Harness()
    try:
        yield runner
    finally:
        runner.close()
        rclpy.shutdown()


def align(harness, attempts=5):
    """Re-send the ICP result until the node has definitely seen it."""
    for _ in range(attempts):
        harness.send_icp()
        harness.spin(0.1)


def start_node(tmp_path, **parameters):
    override = {
        "map_obstacle_range_m": 3.0,
        "map_voxel_m": 0.1,
        "min_obstacle_height_m": 0.15,
        "max_obstacle_height_m": 1.4,
        "support_radius_m": 0.2,
        "min_support_points": 3,
        "max_pose_age_s": 0.2,
    }
    override.update(parameters)
    return Process(map_executable(), override, tmp_path / "map_node.log")


def test_pipeline_publishes_rear_obstacles(harness, tmp_path):
    map_path = tmp_path / "map.pcd"
    obstacle = write_map(map_path)
    node = start_node(tmp_path, map_path=str(map_path))
    try:
        # Nothing may be published before the ICP result arrives.
        harness.spin(0.6)
        assert not harness.rear, "clouds published before alignment"

        align(harness)
        harness.spin(0.5, publish_pose=(0.0, (0.0, 0.0, 0.0)))
        assert harness.rear, "no rear cloud after alignment: " + node.log_text()[-1500:]

        # The ICP reset publishes one empty cloud; the ticks that follow carry
        # the binned obstacle set.
        latest = harness.rear[-1]
        assert latest.header.frame_id == "map"
        assert latest.point_step == 12
        assert [field.name for field in latest.fields] == ["x", "y", "z"]
        points = max((cloud_points(message) for message in harness.rear[-4:]), key=len)
        assert 0 < len(points) <= 64
        # Every binned obstacle must sit behind the LiDAR and inside the range.
        for sample in points:
            assert sample[0] - LIDAR_XY[0] < 0.0
            assert np.linalg.norm(sample[:2] - np.array(LIDAR_XY)) <= 3.0 + 1e-6
        nearest = min(np.linalg.norm(obstacle - sample, axis=1).min() for sample in points)
        assert nearest < 0.1

        assert harness.filtered and harness.rejected
        assert len(cloud_points(harness.filtered[-1])) >= len(points)

        # The floor MarkerArray is the expensive part (545 points) and has no
        # consumer in this stack, so it must stay silent until someone asks.
        assert not harness.floor, "floor marker published without subscribers"
        harness.subscribe_floor()
        harness.spin(0.4, publish_pose=(0.0, (0.0, 0.0, 0.0)))
        assert harness.floor, "floor marker missing once subscribed"
        markers = harness.floor[-1].markers
        assert len(markers) == 2
        assert markers[0].type == 5 and len(markers[0].points) == 36
        assert markers[1].type == 8 and 0 < len(markers[1].points) <= 1000
    finally:
        node.close()


def test_stationary_robot_still_refreshes_the_stamp(harness, tmp_path):
    map_path = tmp_path / "map.pcd"
    write_map(map_path)
    node = start_node(tmp_path, map_path=str(map_path))
    try:
        align(harness)
        harness.spin(0.5, publish_pose=(0.0, (0.0, 0.0, 0.0)))
        assert harness.rear, node.log_text()[-1500:]
        baseline = len(harness.rear)
        start = time.time()
        harness.spin(1.0, publish_pose=(0.0, (0.0, 0.0, 0.0)))
        published = len(harness.rear) - baseline
        # cbf_world_state drops map obstacles older than 200 ms, so a stationary
        # robot must keep the stamp fresh at roughly the 10 Hz tick rate.
        assert published >= 7, (published, node.log_text()[-800:])

        contents = {cloud_points(message).tobytes() for message in harness.rear[-5:]}
        assert len(contents) == 1, "stationary ticks should reuse the cached result"
        assert len({message.header.stamp.nanosec for message in harness.rear[-5:]}) >= 2, \
            "header stamps must advance"
    finally:
        node.close()


def test_stale_pose_clears_the_output(harness, tmp_path):
    map_path = tmp_path / "map.pcd"
    write_map(map_path)
    node = start_node(tmp_path, map_path=str(map_path))
    try:
        align(harness)
        harness.spin(0.5, publish_pose=(0.0, (0.0, 0.0, 0.0)))
        assert harness.rear, node.log_text()[-1500:]
        # Stop publishing odometry: the pose ages out after max_pose_age_s.
        harness.spin(0.6)
        empty = [message for message in harness.rear[-3:] if cloud_points(message).shape[0] == 0]
        assert empty, "stale pose must produce an empty cloud"
    finally:
        node.close()


def test_initialpose_reset_clears_caches(harness, tmp_path):
    map_path = tmp_path / "map.pcd"
    write_map(map_path)
    node = start_node(tmp_path, map_path=str(map_path))
    try:
        align(harness)
        harness.spin(0.5, publish_pose=(0.0, (0.0, 0.0, 0.0)))
        assert harness.rear, node.log_text()[-1500:]
        reset = PoseWithCovarianceStamped()
        reset.header.frame_id = "map"
        reset.pose.pose.orientation.w = 1.0
        harness.reset_pub.publish(reset)
        harness.spin(0.3)
        assert cloud_points(harness.rear[-1]).shape[0] == 0
        # A fresh ICP result is required before publishing resumes.
        before = len(harness.rear)
        harness.spin(0.4, publish_pose=(0.0, (0.0, 0.0, 0.0)))
        assert len(harness.rear) == before, "node resumed publishing without a new ICP result"
    finally:
        node.close()
