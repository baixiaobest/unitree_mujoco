from unittest.mock import Mock

from go2_dds_ros2_bridge.nodes.imu_bridge_node import DdsImuBridge


def test_monitor_imu_rate_limit_preserves_original_message(monkeypatch):
    bridge = object.__new__(DdsImuBridge)
    bridge._monitor_publisher = Mock()
    bridge._monitor_interval = 0.05
    bridge._last_monitor_publish = None
    now = [100.0]
    monkeypatch.setattr('go2_dds_ros2_bridge.nodes.imu_bridge_node.time.monotonic', lambda: now[0])
    first, second = object(), object()
    bridge._publish_monitor_imu(first)
    now[0] += 0.01
    bridge._publish_monitor_imu(second)
    bridge._monitor_publisher.publish.assert_called_once_with(first)
    now[0] += 0.05
    bridge._publish_monitor_imu(second)
    assert bridge._monitor_publisher.publish.call_args.args == (second,)
    assert bridge._monitor_publisher.publish.call_count == 2


def test_disabled_monitor_publisher():
    bridge = object.__new__(DdsImuBridge)
    bridge._monitor_publisher = None
    bridge._publish_monitor_imu(object())
