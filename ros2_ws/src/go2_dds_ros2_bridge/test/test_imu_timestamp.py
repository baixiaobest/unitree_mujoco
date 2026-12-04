"""Deterministic clock-map tests; no DDS, ROS node or physical robot required."""
from collections import deque
import math
import random
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from go2_dds_ros2_bridge.nodes import imu_bridge_node as imu


@pytest.fixture
def bridge():
    b = SimpleNamespace(_last_tick_raw=None, _tick_epoch=0, _offset_samples=deque(),
                        _last_offset_sample_ns=None, _last_offset_update_ns=None,
                        _cached_offset_ns=None, _last_stamp_ns=None,
                        _recent_tick_stamps={}, _pending_motion={},
                        _motion_integrator=Mock(), get_logger=Mock(return_value=Mock()))
    b.stamp = lambda tick, receive: imu.DdsImuBridge._stamp_from_tick(b, tick, receive)
    return b


def test_startup_immediate_and_all_samples_timestamped(bridge):
    start = 10_000_000_000
    assert bridge.stamp(100, start) == start
    for i in range(1, 5):
        assert bridge.stamp(100 + 2*i, start + 2_000_000*i) == start + 2_000_000*i
    assert len(bridge._offset_samples) == 1


def test_500hz_input_samples_100hz_and_updates_10hz(bridge, monkeypatch):
    original = imu.low_quantile
    calls = Mock(wraps=original)
    monkeypatch.setattr(imu, 'low_quantile', calls)
    for i in range(500):
        bridge.stamp(i*2, 10_000_000_000 + i*2_000_000)
    assert len(bridge._offset_samples) == 100
    assert calls.call_count == 10


def test_update_boundary_and_cached_offset(bridge):
    start = 10_000_000_000
    bridge.stamp(0, start)
    offset = bridge._cached_offset_ns
    bridge.stamp(10, start+20_000_000)
    assert bridge._cached_offset_ns == offset
    assert bridge._last_offset_update_ns == start
    bridge.stamp(90, start+100_000_000)
    assert bridge._last_offset_update_ns == start+100_000_000


@pytest.mark.parametrize('seed', range(5))
def test_random_stream_matches_independent_sampled_reference(bridge, seed):
    rng = random.Random(seed)
    samples = deque()
    last_sample = last_update = offset = previous = None
    receive = 10_000_000_000
    for i in range(6000):
        receive += rng.randint(500_000, 4_000_000)
        tick = i*2
        if last_sample is None or receive-last_sample >= 10_000_000:
            samples.append((receive, receive-tick*1_000_000))
            last_sample = receive
        while samples[0][0] < receive-5_000_000_000:
            samples.popleft()
        if last_update is None or receive-last_update >= 100_000_000:
            ordered = sorted(v for _,v in samples)
            offset = ordered[math.floor((len(ordered)-1)*.05)]
            last_update = receive
        expected = tick*1_000_000 + offset
        if previous is not None:
            expected = max(previous, expected)
        assert bridge.stamp(tick, receive) == expected
        assert list(bridge._offset_samples) == list(samples)
        previous = expected


def test_window_expiry_after_long_gap(bridge):
    bridge.stamp(0, 10_000_000_000)
    assert bridge.stamp(6000, 16_000_000_000) == 16_000_000_000
    assert len(bridge._offset_samples) == 1


def test_duplicates_and_window_boundary(bridge):
    for i in range(601):
        bridge.stamp(i*10, 10_000_000_000+i*10_000_000)
    assert len(bridge._offset_samples) == 501
    assert len({v for _,v in bridge._offset_samples}) == 1


def test_tick_wrap_preserves_clock_estimate(bridge):
    bridge.stamp(2**32-2, 10_000_000_000)
    assert bridge.stamp(0, 10_002_000_000) == 10_002_000_000
    assert bridge._tick_epoch == 2**32
    bridge._motion_integrator.reset_time_reference.assert_not_called()


def test_robot_restart_forces_immediate_estimate_and_clears_motion(bridge):
    bridge.stamp(1000, 10_000_000_000)
    bridge._recent_tick_stamps[1000] = 1
    bridge._pending_motion[1000] = [1]
    assert bridge.stamp(0, 10_002_000_000) == 10_002_000_000
    assert len(bridge._offset_samples) == 1
    assert bridge._last_offset_update_ns == 10_002_000_000
    assert not bridge._recent_tick_stamps and not bridge._pending_motion
    bridge._motion_integrator.reset_time_reference.assert_called_once()


def test_host_clock_rollback_reanchors_but_stamp_never_decreases(bridge):
    bridge.stamp(0, 10_000_000_000)
    assert bridge.stamp(2, 9_000_000_000) == 10_000_000_000
    assert bridge._last_offset_update_ns == 9_000_000_000
    assert len(bridge._offset_samples) == 1
