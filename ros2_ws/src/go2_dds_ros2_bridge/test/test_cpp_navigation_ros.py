"""Exercise the native navigation process using synthetic ROS inputs and a tiny policy."""
import os
import math
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped, TwistStamped
from sensor_msgs.msg import Imu
from std_msgs.msg import Bool
from rosgraph_msgs.msg import Clock
from tf2_ros import TransformBroadcaster
from rclpy.qos import QoSProfile, ReliabilityPolicy
from go2_dds_ros2_bridge_msgs.msg import TemporalLidarObservation


@pytest.fixture
def rig(tmp_path, request):
    paused_clock = getattr(request, "param", False)
    binary = os.environ.get('GO2_NAVIGATION_CPP')
    assert binary and Path(binary).is_file(), 'GO2_NAVIGATION_CPP must point to the built node'
    model = tmp_path / 'policy.pt'
    # A deterministic policy makes its observation inputs visible in its output.
    make_model = '''
import torch, sys
class Policy(torch.nn.Module):
    def forward(self, x):
        return torch.stack((x[:,0]*0.1+x[:,4]*0.01+x[:,7]*0.001+x[:,14]*0.01+x[:,526]*0.001,
                            x[:,1]*0.1, x[:,3]*0.1), dim=1)
torch.jit.trace(Policy().eval(), torch.zeros((1,1038))).save(sys.argv[1])
'''
    subprocess.run([sys.executable, '-c', make_model, str(model)], check=True)
    env = os.environ.copy()
    env.pop('GO2_NAVIGATION_MODEL_PATH', None)
    rclpy.init()
    node = rclpy.create_node('navigation_cpp_test')
    log = open(tmp_path / 'node.log', 'w+')
    proc = subprocess.Popen([binary, '--ros-args', '-p', 'policy_path:='+str(model),
                             '-p', 'device:=cpu', '-p', 'torch_threads:=1',
                             '-p', 'command_mode:=cbf', '-p', 'max_tf_age_sec:=0.25',
                             '-p', 'temporal_lidar_timeout_sec:=0.3',
                             '-p', 'use_sim_time:='+str(paused_clock).lower()],
                            env=env, stdout=log, stderr=subprocess.STDOUT)
    class Rig:
        def __init__(self):
            self.clock = node.create_publisher(Clock, "/clock", 10)
            self.values = []
            self.regions = []
            self.goal = node.create_publisher(PoseStamped, '/goal_pose', 10)
            self.vel = node.create_publisher(TwistStamped, '/estimated_velocity', 10)
            self.imu = node.create_publisher(Imu, '/imu/data_fastlio', 10)
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.lidar = node.create_publisher(TemporalLidarObservation, '/temporal_lidar/observation', qos)
            self.out = node.create_subscription(TwistStamped, '/policy_vel', self.values.append, 10)
            self.region = node.create_subscription(Bool, '/navigation/in_goal_region', self.regions.append, 10)
            self.tf = TransformBroadcaster(node)
        def spin(self, seconds, send=None):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    log.flush()
                    pytest.fail('navigation exited: ' + Path(log.name).read_text())
                if send:
                    send()
                rclpy.spin_once(node, timeout_sec=0.02)

        def send(self, x=2.0, y=0.0, lidar=True, transform=True, goal=True,
                 yaw=0.0, distance=0.5):
            if paused_clock:
                clock = Clock()
                clock.clock.sec = 10
                self.clock.publish(clock)
            stamp = clock.clock if paused_clock else node.get_clock().now().to_msg()

            if goal:
                goal_message = PoseStamped()
                goal_message.pose.position.x = x
                goal_message.pose.position.y = y
                goal_message.pose.orientation.w = 1.0
                self.goal.publish(goal_message)

            velocity = TwistStamped()
            velocity.twist.linear.x = 0.5
            self.vel.publish(velocity)
            imu_message = Imu()
            imu_message.angular_velocity.x = 0.25
            self.imu.publish(imu_message)

            if lidar:
                scan = TemporalLidarObservation()
                scan.scan_stamp = stamp
                scan.normalized_scan_age = 0.2
                scan.distances = [distance] * 512
                scan.validity = [1] * 512
                self.lidar.publish(scan)

            if transform:
                pose = TransformStamped()
                pose.header.stamp = stamp
                pose.header.frame_id = 'camera_init_correct'
                pose.child_frame_id = 'base_link'
                pose.transform.rotation.z = math.sin(yaw / 2)
                pose.transform.rotation.w = math.cos(yaw / 2)
                self.tf.sendTransform(pose)

    value = Rig()
    try:
        if paused_clock:
            value.spin(2.0, lambda: value.send())
        else:
            deadline = time.monotonic() + 20.0
            while not value.values and time.monotonic() < deadline:
                value.spin(0.2, lambda: value.send())
            if not value.values:
                log.flush()
                pytest.fail('navigation produced no output: ' + Path(log.name).read_text())
        yield value
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log.close()
        node.destroy_node()
        rclpy.shutdown()


def test_observation_output_and_goal_region(rig):
    rig.spin(0.6, lambda: rig.send(x=2.0, y=0.5))
    out = rig.values[-1].twist
    # pose x=.2, base velocity=.005, gyro=.00025, distance=.005, validity=.001
    assert out.linear.x == pytest.approx(.21125, abs=2e-5)
    assert out.linear.y == pytest.approx(.05, abs=2e-5)
    assert out.angular.z == pytest.approx(0.0, abs=1e-6)
    assert not rig.regions[-1].data


def test_stale_lidar_stops_command(rig):
    rig.spin(0.9, lambda: rig.send(lidar=False))
    out = rig.values[-1].twist
    assert (out.linear.x, out.linear.y, out.angular.z) == (0., 0., 0.)


def test_stale_transform_stops_cbf_command(rig):
    rig.spin(0.9, lambda: rig.send(transform=False))
    out = rig.values[-1].twist
    assert (out.linear.x, out.linear.y, out.angular.z) == (0., 0., 0.)


def test_goal_reached_and_new_goal(rig):
    rig.spin(0.5, lambda: rig.send(x=0.05))
    assert rig.regions[-1].data
    assert rig.values[-1].twist.linear.x == 0.0
    rig.spin(0.5, lambda: rig.send(x=2.0))
    assert rig.values[-1].twist.linear.x > 0.1
    assert not rig.regions[-1].data


def test_pose_rotation_and_lidar_clipping(rig):
    rig.spin(0.6, lambda: rig.send(x=2.0, yaw=math.pi/2, distance=3.0))
    out = rig.values[-1].twist
    # A 90-degree body yaw moves the world-frame goal onto the negative Y axis.
    assert out.linear.x == pytest.approx(.01625, abs=2e-5)
    assert out.linear.y == pytest.approx(-.2, abs=2e-5)
    assert out.angular.z == pytest.approx(-math.pi/20, abs=2e-5)


def test_planar_speed_limit(rig):
    rig.spin(0.6, lambda: rig.send(x=30.0, y=30.0))
    out = rig.values[-1].twist
    assert math.hypot(out.linear.x, out.linear.y) == pytest.approx(1.5, abs=2e-5)


@pytest.mark.parametrize("rig", [True], indirect=True)
def test_paused_ros_clock_does_not_run_policy(rig):
    # A fixed /clock must also pause policy inference and command publication.
    rig.values.clear()
    rig.spin(0.5, lambda: rig.send())
    assert not rig.values, "Navigation continued publishing while ROS time was paused"
