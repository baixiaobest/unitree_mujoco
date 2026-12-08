#!/usr/bin/env python3
"""Exercise the C++ bridge with synthetic DDS LowState and ROS learned motion.

Run in a fresh process with ROS_DOMAIN_ID=172, RMW_IMPLEMENTATION=rmw_cyclonedds_cpp.
Requires the existing Python Unitree SDK and ROS Python messages. No motor commands.
"""
import argparse
import math
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', help='Path to the C++ imu_bridge executable')
    parser.add_argument('--config', required=True, type=Path, help='imu_bridge_fastlio.yaml')
    args = parser.parse_args()
    if os.environ.get('ROS_DOMAIN_ID') != '172':
        raise SystemExit('Set ROS_DOMAIN_ID=172 to isolate this test')
    import rclpy
    from sensor_msgs.msg import Imu, JointState
    from geometry_msgs.msg import TwistStamped
    from nav_msgs.msg import Odometry
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_
    from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowState_
    from go2_dds_ros2_bridge_msgs.msg import LearnedMotion
    import yaml

    ChannelFactoryInitialize(171, 'lo')
    low_writer = ChannelPublisher('rt/lowstate', LowState_)
    low_writer.Init()
    rclpy.init()
    node = rclpy.create_node('synthetic_bridge_check')
    motion_writer = node.create_publisher(LearnedMotion, '/go2/learned_motion', 10)
    received = {k: [] for k in ('imu', 'raw', 'monitor', 'joints', 'velocity', 'odom')}
    subscriptions = []
    for key, topic, kind in [('imu', '/test/imu', Imu), ('raw', '/test/raw', Imu),
                             ('monitor', '/test/monitor', Imu), ('joints', '/test/joints', JointState),
                             ('velocity', '/estimated_velocity', TwistStamped), ('odom', '/odom', Odometry)]:
        subscriptions.append(node.create_subscription(kind, topic, lambda m, k=key: received[k].append(m), 1000))
    command = [args.executable, '--dds-domain-id', '171', '--dds-interface', 'lo',
               '--ros-topic', '/test/imu', '--raw-ros-topic', '/test/raw', '--frame-id', 'body',
               '--monitor-imu-topic', '/test/monitor', '--monitor-imu-rate', '20',
               '--joint-states-topic', '/test/joints', '--config-file', str(args.config)]
    with tempfile.TemporaryFile(mode='w+') as log:
        worker = subprocess.Popen(command, stdout=log, stderr=log)
        try:
            start = time.monotonic()
            sequence = 0
            # Allow discovery and continuously exercise both input ordering cases.
            while time.monotonic()-start < 5:
                assert worker.poll() is None, 'Bridge exited early'
                msg = unitree_go_msg_dds__LowState_()
                msg.tick = 1000 + sequence*2
                msg.imu_state.quaternion = [2.0, 0.0, 0.0, 0.0]
                msg.imu_state.gyroscope = [0.1, 0.2, 0.3]
                msg.imu_state.accelerometer = [1.0, 2.0, 9.8]
                for motor in msg.motor_state:
                    motor.q, motor.dq, motor.tau_est = 0.5, 0.2, 0.1
                motion = LearnedMotion(tick=msg.tick, sequence=sequence, linear_x=1., angular_velocity_source=1)
                if sequence % 2 == 0:
                    motion_writer.publish(motion)
                low_writer.Write(msg)
                if sequence % 2:
                    motion_writer.publish(motion)
                rclpy.spin_once(node, timeout_sec=0)
                time.sleep(.002)
                sequence += 1
            until = time.monotonic()+.5
            while time.monotonic()<until:
                rclpy.spin_once(node, timeout_sec=.01)
            for key, messages in received.items():
                assert len(messages)>5, f'{key}: only {len(messages)} messages'
            assert len(received['monitor']) < len(received['imu'])/2
            assert len(received['joints']) < len(received['imu'])/2
            config = yaml.safe_load(args.config.read_text())
            cal = config['calibration']
            sample = received['imu'][-1]
            raw = received['raw'][-1]
            assert sample.header.frame_id == raw.header.frame_id == 'body'
            assert sample.orientation.w == 1.0
            assert math.isclose(raw.angular_velocity.x, .1, abs_tol=1e-6)
            expected = (.1-cal['gyroscope']['bias_rad_s'][0])*cal['gyroscope']['scale'][0]
            assert math.isclose(sample.angular_velocity.x, expected, abs_tol=1e-6)
            expected_acc = (9.8-cal['accelerometer']['bias_m_s2'][2])*cal['accelerometer']['scale'][2]
            assert math.isclose(sample.linear_acceleration.z, expected_acc, abs_tol=1e-5)
            assert math.isclose(sample.angular_velocity_covariance[0], config['variances']['angular_velocity']*cal['gyroscope']['scale'][0]**2, abs_tol=1e-10)
            assert received['joints'][-1].name[7] == 'RR_thigh_joint'
            assert list(received['joints'][-1].position) == [0.5]*12
            assert received['velocity'][-1].twist.linear.x == 1.
            assert received['odom'][-1].pose.pose.position.x > 0
            stamps = [m.header.stamp.sec*10**9+m.header.stamp.nanosec for m in received['imu']]
            assert stamps == sorted(stamps)
            print('Synthetic DDS LowState + ROS learned motion passed:', {k: len(v) for k, v in received.items()})
        finally:
            worker.send_signal(signal.SIGINT)
            try:
                worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
            log.seek(0)
            print(log.read())
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
