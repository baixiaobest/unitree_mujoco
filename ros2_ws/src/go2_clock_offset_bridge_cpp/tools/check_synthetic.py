#!/usr/bin/env python3
"""Synthetic LiDAR DDS -> ROS parity/subscriber checks. No motor commands.

Run in a fresh process with ROS_DOMAIN_ID=174 and RMW_IMPLEMENTATION=rmw_cyclonedds_cpp.
Raw DDS uses domain 173, loopback. Unset CYCLONEDDS_URI for this isolated test.
"""
import argparse
import math
import os
import signal
import struct
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable')
    args = parser.parse_args()
    if os.environ.get('ROS_DOMAIN_ID') != '174':
        raise SystemExit('Set ROS_DOMAIN_ID=174 to isolate this test')
    import rclpy
    from sensor_msgs.msg import PointCloud2, PointField
    from std_msgs.msg import Float64
    from rcl_interfaces.srv import SetParameters
    from rcl_interfaces.msg import Parameter, ParameterValue, ParameterType
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_, PointField_
    from unitree_sdk2py.idl.std_msgs.msg.dds_ import Header_
    from unitree_sdk2py.idl.builtin_interfaces.msg.dds_ import Time_
    from go2_dds_ros2_bridge.nodes.clock_offset_bridge_node import Go2ClockOffsetBridge
    from go2_dds_ros2_bridge.tf_utils import DEFAULT_LIDAR_TF_RPY_DEG

    ChannelFactoryInitialize(173, 'lo')
    writer = ChannelPublisher('rt/test_cloud', PointCloud2_)
    writer.Init()
    rclpy.init()
    node = rclpy.create_node('synthetic_clock_bridge_check')
    clouds, debug, offsets = [], [], []
    offset_sub = node.create_subscription(Float64, '/test/offset', offsets.append, 10)
    fields = [PointField_(name, offset, 7, 1) for name, offset in [('x', 0), ('y', 4), ('z', 8), ('t', 12), ('intensity', 16)]]
    payload = (struct.pack('<5f', 0, 0, 0, 0, 1)+struct.pack('<5f', 5, 0, 0, .02, 2)+b'PADBYTES'
               +struct.pack('<5f', float('nan'), 0, 0, .04, 3)+struct.pack('<5f', 0, 0, 0, .065, 4)+b'PADBYTES')
    msg = PointCloud2_(Header_(Time_(1, 0), 'utlidar_lidar'), 2, 2, fields, False, 20, 48, payload, False)
    # Existing Python implementation is the reference away from float32 boundaries.
    reference = SimpleNamespace(_tf_lock=threading.Lock(), _lidar_tf_rpy_deg=DEFAULT_LIDAR_TF_RPY_DEG)
    reference._compute_front_leg_mask = lambda p: Go2ClockOffsetBridge._compute_front_leg_mask(reference, p)
    ros_fields = [PointField(name=f.name, offset=f.offset, datatype=f.datatype, count=f.count) for f in fields]
    expected, width, removed = Go2ClockOffsetBridge._filter_front_leg_points(reference, fields=ros_fields, is_bigendian=False, point_step=20, row_step=48, width=2, height=2, data=payload)
    assert removed == 2
    command = [args.executable, '--dds-domain-id', '173', '--dds-interface', 'lo', '--dds-topic', 'rt/test_cloud',
               '--ros-topic', '/test/offset', '--output-topic', '/test/corrected', '--unfiltered-output-topic', '/test/debug', '--no-publish-tf']
    with tempfile.TemporaryFile(mode='w+') as log:
        worker = subprocess.Popen(command, stdout=log, stderr=log)
        sequence = 0

        def stream(seconds):
            nonlocal sequence
            end = time.monotonic()+seconds
            while time.monotonic() < end:
                assert worker.poll() is None, 'Bridge exited early'
                ns = 1_000_000_000 + sequence*65_000_000
                msg.header.stamp = Time_(ns//10**9, ns % 10**9)
                writer.Write(msg)
                sequence += 1
                until = time.monotonic()+.065
                while time.monotonic() < until:
                    rclpy.spin_once(node, timeout_sec=.002)
        try:
            stream(2)
            assert len(offsets) > 2, 'Offset estimation must continue without cloud subscribers'
            corrected_sub = node.create_subscription(PointCloud2, '/test/corrected', clouds.append, 10)
            debug_sub = node.create_subscription(PointCloud2, '/test/debug', debug.append, 10)
            stream(3)
            assert len(clouds) > 5 and len(debug) > 5
            for cloud in clouds:
                assert cloud.header.frame_id == 'utlidar_lidar'
                assert cloud.width == width and cloud.height == 1
                assert bytes(cloud.data) == expected
                assert cloud.row_step == width*20
            for cloud in debug:
                assert bytes(cloud.data) == payload
                assert cloud.height == 2 and cloud.width == 2 and cloud.row_step == 48
            last_offset_count = len(offsets)
            node.destroy_subscription(corrected_sub)
            node.destroy_subscription(debug_sub)
            stream(1)
            assert len(offsets) > last_offset_count
            clouds.clear()
            corrected_sub = node.create_subscription(PointCloud2, '/test/corrected', clouds.append, 10)
            stream(2)
            assert len(clouds) > 5, 'Cloud delivery must resume after rediscovery'
            client = node.create_client(SetParameters, '/go2_clock_offset_bridge/set_parameters')
            assert client.wait_for_service(timeout_sec=3)
            request = SetParameters.Request()
            request.parameters = [Parameter(name=name, value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=0.))
                                  for name in ('lidar_roll_deg', 'lidar_pitch_deg', 'lidar_yaw_deg')]
            future = client.call_async(request)
            stream(.5)
            assert future.done() and all(r.successful for r in future.result().results)
            reference._lidar_tf_rpy_deg = (0., 0., 0.)
            expected_zero, _, _ = Go2ClockOffsetBridge._filter_front_leg_points(reference, fields=ros_fields, is_bigendian=False, point_step=20, row_step=48, width=2, height=2, data=payload)
            clouds.clear()
            stream(.5)
            assert clouds and bytes(clouds[-1].data) == expected_zero
            invalid = SetParameters.Request()
            invalid.parameters = [Parameter(name='lidar_roll_deg', value=ParameterValue(type=ParameterType.PARAMETER_STRING, string_value='invalid'))]
            future = client.call_async(invalid)
            stream(.5)
            assert future.done() and not future.result().results[0].successful
            # Filtering errors preserve the input cloud layout and bytes.
            msg.fields = [f for f in fields if f.name != 'x']
            clouds.clear()
            stream(.5)
            assert clouds and clouds[-1].height == 2 and bytes(clouds[-1].data) == payload
            print('PASS: Python byte parity, padding, nonfinite points, debug output, offset-only operation, reconnection, rotation updates, invalid parameter rejection, malformed-layout fallback')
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
