"""Caching/debug/profiling checks that do not require a ROS executor."""
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
from rclpy.time import Time
from go2_dds_ros2_bridge.nodes.temporal_lidar_node import TemporalLidarNode, PendingCloud
from go2_dds_ros2_bridge.temporal_lidar_profile import TemporalProfile


def test_decode_once_across_retries():
    node = object.__new__(TemporalLidarNode)
    node._profile = TemporalProfile()
    decoded = SimpleNamespace(points_lidar_m=np.ones((10, 3)))
    node._decode_message = Mock(return_value=decoded)
    pending = PendingCloud(None, Time(nanoseconds=123), 456)
    for _ in range(100):
        assert node._decode_rolling_cloud(pending) is decoded
    node._decode_message.assert_called_once_with(pending)


def test_malformed_cloud_error_is_cached():
    node = object.__new__(TemporalLidarNode)
    node._profile = TemporalProfile()
    node._decode_message = Mock(side_effect=ValueError('bad layout'))
    pending = PendingCloud(None, Time(nanoseconds=123), 456)
    for _ in range(3):
        with pytest.raises(ValueError, match='bad layout'):
            node._decode_rolling_cloud(pending)
    node._decode_message.assert_called_once()


def test_no_debug_subscribers_no_construction():
    node = object.__new__(TemporalLidarNode)
    publisher = Mock(); publisher.get_subscription_count.return_value = 0
    node._debug_frame_publishers = [publisher]*4
    node._debug_all_publisher = publisher
    node._debug_full_360_publisher = publisher
    node._debug_frame_0_with_invalid_publisher = publisher
    node._build_debug_cloud = Mock(side_effect=AssertionError('must not build'))
    node._publish_debug_clouds(stamp=None, world_distances=None, world_validity=None,
                               front_indices=None, current_yaw=0.)
    node._build_debug_cloud.assert_not_called()


def test_profiler_disabled_installs_no_wrapper(monkeypatch):
    monkeypatch.delenv('GO2_TEMPORAL_LIDAR_PROFILE', raising=False)
    profile = TemporalProfile()
    callback = Mock(return_value=7)
    assert profile.wrap('test', callback) is callback
    profile.count('points', 10)
    assert not profile.counters
    assert profile.report() is None


def test_profiler_bounded_samples_and_report(monkeypatch):
    monkeypatch.setenv('GO2_TEMPORAL_LIDAR_PROFILE', '1')
    profile = TemporalProfile()
    callback = profile.wrap('work', lambda: 1)
    for _ in range(3000): callback()
    assert len(profile.samples['work']) == 2048
    profile.count('points', 123)
    profile.last -= 6
    report = profile.report()
    assert 'n=3000' in report and 'points=123' in report and 'p95=' in report
    assert not profile.samples and not profile.counters
