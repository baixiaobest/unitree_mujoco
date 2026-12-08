"""Frame correction consumes the controller's ROS posture without SDK imports."""
import time
import rclpy
from std_msgs.msg import UInt8
from go2_dds_ros2_bridge.nodes.fast_lio_frame_correction_node import (
    CorrectionConfig, FastLioFrameCorrectionNode,
)


def test_posture_subscription_and_startup_correction():
    # This node uses the default context, matching its executable entry point.
    rclpy.init()
    config = CorrectionConfig(
        posture_topic='/test/posture', imu_topic='/test/imu',
        parent_frame='corrected', child_frame='camera_init', body_frame='body',
        trigger_state=4, republish_hz=10., process_hz=10.,
        gravity_sample_window_sec=1., max_imu_age_sec=1., lookup_timeout_sec=.01,
        min_gravity_samples=20, standing_height_m=.4)
    node = FastLioFrameCorrectionNode(config)
    sender = rclpy.create_node('posture_test_sender')
    publisher = sender.create_publisher(UInt8, config.posture_topic, 10)
    try:
        assert node._startup_trigger_time_ns is not None
        def send(value):
            until = time.monotonic() + 3
            while time.monotonic() < until:
                publisher.publish(UInt8(data=value))
                rclpy.spin_once(node, timeout_sec=.02)
                if node._current_posture_state == value:
                    return
            raise AssertionError('ROS posture not received')
        send(4)
        assert node._pending_trigger_time_ns is not None
        first = node._pending_trigger_time_ns
        send(4)
        assert node._pending_trigger_time_ns == first
        send(1)
        assert node._pending_trigger_time_ns is None
    finally:
        sender.destroy_node()
        node.destroy_node()
        rclpy.shutdown()
