"""Synthetic cloud/TF replay through both real ROS nodes; no robot/DDS SDK needed."""
from pathlib import Path
import os
import signal
import subprocess
import time
import numpy as np
import pytest
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import PointCloud2, PointField
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
from go2_dds_ros2_bridge_msgs.msg import CbfScan, CbfScan3D, CbfRayScan, TemporalLidarObservation
from ament_index_python.packages import get_package_prefix


def cloud(stamp, phase=0):
    rng = np.random.default_rng(902+phase)
    angles = rng.uniform(-np.pi, np.pi, 3000)
    ranges = rng.uniform(.2, 22, len(angles))
    points = np.column_stack((ranges*np.cos(angles), ranges*np.sin(angles),
                             rng.uniform(-.4, 2, len(angles)), np.linspace(0, .06, len(angles)))).astype('<f4')
    msg = PointCloud2()
    msg.header.stamp = Time(nanoseconds=stamp).to_msg(); msg.header.frame_id = 'test_lidar'
    msg.width = len(points); msg.height = 1; msg.point_step = 16; msg.row_step = len(points)*16
    msg.fields = [PointField(name=name, offset=i*4, datatype=PointField.FLOAT32, count=1)
                  for i, name in enumerate(('x', 'y', 'z', 'time'))]
    msg.data = points.tobytes()
    return msg


class Replay:
    def __init__(self, tmp_path, subscribe_debug=True, **parameters):
        prefix = Path(get_package_prefix('go2_dds_ros2_bridge'))/'lib/go2_dds_ros2_bridge'
        if not (prefix/'temporal_lidar_cpp').exists():
            pytest.skip('native temporal lidar not built')
        rclpy.init()
        self.node = rclpy.create_node('temporal_replay')
        self.processes = []; self.logs = []; self.subs = []
        self.data = {b: {key: [] for key in ('scan', 'xyz', 'obs', 'debug')} for b in ('python', 'cpp')}
        self.pub = self.node.create_publisher(PointCloud2, '/replay/cloud', 10)
        self.tf = StaticTransformBroadcaster(self.node)
        self.dynamic_tf = TransformBroadcaster(self.node)
        self.parameters = parameters
        for backend, executable in [('python', 'temporal_lidar'), ('cpp', 'temporal_lidar_cpp')]:
            log = open(tmp_path/f'{backend}.log', 'w+'); self.logs.append(log)
            params = dict(input_topic='/replay/cloud', output_topic=f'/{backend}/observation',
                cbf_scan_topic=f'/{backend}/scan', map_frame='test_map', base_frame='test_base',
                debug_topic_prefix=f'/{backend}/debug', debug_enabled=True, **parameters)
            args = [str(prefix/executable), '--ros-args', '-r', f'__ns:=/{backend}',
                    '-r', f'/cbf/scan_xyz:=/{backend}/xyz',
                    '-r', f'/temporal_lidar/cbf_prediction_status:=/{backend}/prediction']
            for key, value in params.items():
                args.extend(['-p', f'{key}:={str(value).lower() if isinstance(value, bool) else value}'])
            self.processes.append(subprocess.Popen(args, stdout=log, stderr=log, env=os.environ.copy()))
            for key, msg_type, topic in [('scan', CbfScan, f'/{backend}/scan'),
                    ('xyz', CbfScan3D, f'/{backend}/xyz'), ('obs', TemporalLidarObservation, f'/{backend}/observation'),
                    ('debug', PointCloud2, f'/{backend}/debug/frame_0_bins_with_invalid')]:
                if key == 'debug' and not subscribe_debug:
                    continue
                self.subs.append(self.node.create_subscription(msg_type, topic,
                    lambda msg, b=backend, k=key: self.data[b][k].append(msg),
                    QoSProfile(depth=100, reliability=ReliabilityPolicy.BEST_EFFORT)))
        try:
            self.spin_until(lambda: self.pub.get_subscription_count() == 2)
            self.spin(.3)
        except BaseException:
            self.close()
            raise

    def spin(self, seconds):
        end = time.monotonic()+seconds
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=.01)

    def spin_until(self, predicate, seconds=8):
        end = time.monotonic()+seconds
        while time.monotonic() < end and not predicate():
            for process in self.processes:
                assert process.poll() is None, self.log_text()
            rclpy.spin_once(self.node, timeout_sec=.01)
        assert predicate(), self.log_text()

    def log_text(self):
        text = ''
        for f in self.logs:
            f.flush(); text += Path(f.name).read_text()
        return text

    def transforms(self, stamp=0, static=True):
        messages = []
        for parent, child in [('test_map', 'test_base'), ('test_base', 'test_lidar')]:
            tf = TransformStamped(); tf.header.frame_id = parent; tf.child_frame_id = child
            tf.header.stamp = Time(nanoseconds=stamp).to_msg(); tf.transform.rotation.w = 1.
            messages.append(tf)
        (self.tf if static else self.dynamic_tf).sendTransform(messages)
        self.spin(.15)

    def close(self):
        for process in self.processes:
            if process.poll() is None: process.send_signal(signal.SIGINT)
        for process in self.processes:
            try: process.wait(timeout=5)
            except subprocess.TimeoutExpired: process.kill(); process.wait()
        self.node.destroy_node(); rclpy.shutdown()
        for log in self.logs: log.close()


@pytest.fixture
def replay(tmp_path):
    value = Replay(tmp_path)
    try: yield value
    finally: value.close()


def test_cpp_memory_emits_deskewed_physical_rays(tmp_path):
    replay = Replay(tmp_path, obstacle_memory_enabled=True)
    try:
        rays = []
        replay.node.create_subscription(CbfRayScan, '/cbf/scan_rays', rays.append,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT))
        transforms = []
        for parent, child in [('test_map', 'test_base'), ('test_base', 'utlidar_lidar')]:
            tf = TransformStamped()
            tf.header.frame_id, tf.child_frame_id = parent, child
            tf.transform.rotation.w = 1.
            transforms.append(tf)
        replay.tf.sendTransform(transforms)
        replay.spin(.4)
        start = replay.node.get_clock().now().nanoseconds - 500_000_000
        first, second = cloud(start), cloud(start + 65_000_000, 1)
        first.header.frame_id = second.header.frame_id = 'utlidar_lidar'
        replay.pub.publish(first)
        replay.pub.publish(second)
        replay.spin_until(lambda: bool(rays))
        result = rays[0]
        assert result.capture_fov_deg == 180.
        assert 0 < len(result.origins_xyz) == len(result.endpoints_xyz) <= 6150
        np.testing.assert_allclose(result.origins_xyz, 0., atol=1e-6)
        assert len(result.endpoints_xyz) % 3 == 0
    finally:
        replay.close()


def test_cpp_memory_does_not_invent_ray_origins_for_other_frames(tmp_path):
    replay = Replay(tmp_path, obstacle_memory_enabled=True)
    try:
        rays = []
        replay.node.create_subscription(CbfRayScan, '/cbf/scan_rays', rays.append,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT))
        replay.transforms()
        start = replay.node.get_clock().now().nanoseconds - 500_000_000
        replay.pub.publish(cloud(start))
        replay.pub.publish(cloud(start + 65_000_000, 1))
        replay.spin_until(lambda: bool(rays))
        assert len(rays[0].endpoints_xyz) > 0
        assert np.isfinite(rays[0].endpoints_xyz).all()
        assert np.isnan(rays[0].origins_xyz).all()
    finally:
        replay.close()


def compare_scans(replay):
    expected = len(replay.data['cpp']['scan'])
    replay.spin_until(lambda: all(len(replay.data[b][k]) == expected
                                 for b in replay.data for k in ('scan', 'xyz')))
    for key in ('scan', 'xyz'):
        a, b = replay.data['python'][key], replay.data['cpp'][key]
        assert len(a) == len(b)
        for left, right in zip(a, b):
            assert left.header == right.header
            assert left.scan_start == right.scan_start
            assert left.sequence == right.sequence
            for field in left.get_fields_and_field_types():
                if field not in ('header', 'scan_start', 'sequence'):
                    np.testing.assert_allclose(getattr(left, field), getattr(right, field), atol=1e-6)


def test_replay_delayed_tf_history_and_debug(replay):
    start = replay.node.get_clock().now().nanoseconds-500_000_000
    replay.pub.publish(cloud(start)); replay.pub.publish(cloud(start+65_000_000, 1))
    replay.spin(.08)
    assert not replay.data['cpp']['scan']
    replay.transforms()
    replay.spin_until(lambda: all(len(replay.data[b]['scan']) == 1 for b in replay.data))
    # More scans exercise newest-first history and policy projection.
    for i in range(1, 4):
        replay.pub.publish(cloud(start+i*130_000_000, i*2))
        replay.pub.publish(cloud(start+i*130_000_000+65_000_000, i*2+1))
        replay.spin_until(lambda: all(len(replay.data[b]['scan']) == i+1 for b in replay.data))
    replay.spin(.3)
    compare_scans(replay)
    a, b = (replay.data[backend]['obs'][-1] for backend in ('python', 'cpp'))
    assert a.scan_stamp == b.scan_stamp
    np.testing.assert_allclose(a.distances, b.distances, atol=1e-7)
    np.testing.assert_array_equal(a.validity, b.validity)
    for backend in replay.data:
        assert replay.data[backend]['debug']
        debug = replay.data[backend]['debug'][-1]
        assert debug.header.stamp.sec == 0  # latest static pose stamp, not wall time
        assert debug.width == 128
    left, right = (replay.data[b]['debug'][-1] for b in ('python', 'cpp'))
    dt = np.dtype({'names': ['x', 'y', 'z', 'rgb', 'frame'],
                   'formats': ['<f4', '<f4', '<f4', '<u4', 'u1'],
                   'offsets': [0, 4, 8, 12, 16], 'itemsize': 20})
    for name in dt.names:
        np.testing.assert_allclose(np.frombuffer(left.data, dt)[name], np.frombuffer(right.data, dt)[name], atol=1e-6)


def test_gap_timeout_and_recovery(replay):
    start = replay.node.get_clock().now().nanoseconds-500_000_000
    replay.pub.publish(cloud(start)); replay.pub.publish(cloud(start+130_000_000))
    replay.spin(.4)
    assert not replay.data['cpp']['scan']
    # Pair after a gap, but TF still absent: both must drop rather than publish stale geometry.
    replay.pub.publish(cloud(start+195_000_000))
    replay.spin(.4)
    assert not replay.data['cpp']['scan']
    replay.transforms()
    replay.pub.publish(cloud(start+400_000_000)); replay.pub.publish(cloud(start+465_000_000))
    replay.spin_until(lambda: all(len(replay.data[b]['scan']) == 1 for b in replay.data))
    compare_scans(replay)


def test_freeze(tmp_path):
    replay = Replay(tmp_path, freeze_observation=True)
    try:
        replay.transforms()
        start = replay.node.get_clock().now().nanoseconds-500_000_000
        for i in range(4):
            replay.pub.publish(cloud(start+i*130_000_000)); replay.pub.publish(cloud(start+i*130_000_000+65_000_000))
            replay.spin(.15)
        replay.spin_until(lambda: all(len(replay.data[b]['obs']) > 4 for b in replay.data))
        replay.spin(.3)
        before = {b: len(replay.data[b]['scan']) for b in replay.data}
        replay.pub.publish(cloud(start+700_000_000)); replay.pub.publish(cloud(start+765_000_000))
        replay.spin(.3)
        for backend in replay.data:
            assert len(replay.data[backend]['scan']) == before[backend] == 4
            a, b = replay.data[backend]['obs'][-2:]
            np.testing.assert_array_equal(a.distances, b.distances)
            assert b.header.stamp == b.scan_stamp
            assert a.normalized_scan_age == b.normalized_scan_age
    finally: replay.close()


def dynamic_base(replay, stamps):
    for stamp in stamps:
        tf = TransformStamped(); tf.header.frame_id = 'test_map'; tf.child_frame_id = 'test_base'
        tf.header.stamp = Time(nanoseconds=stamp).to_msg(); tf.transform.rotation.w = 1.
        replay.dynamic_tf.sendTransform(tf)
        replay.spin(.03)


def static_lidar(replay):
    transforms = []
    for parent, child in [('test_base', 'test_lidar'), ('test_base', 'body')]:
        tf = TransformStamped(); tf.header.frame_id = parent; tf.child_frame_id = child
        tf.transform.rotation.w = 1.; transforms.append(tf)
    replay.tf.sendTransform(transforms)
    replay.spin(.1)


def test_timestamp_lookback(replay):
    start = replay.node.get_clock().now().nanoseconds-500_000_000
    first, second = cloud(start), cloud(start+65_000_000)
    end = start+65_000_000+round(float(np.float32(.06))*1e9)
    static_lidar(replay)
    dynamic_base(replay, [start-100_000_000, end-40_000])
    replay.pub.publish(first); replay.pub.publish(second)
    replay.spin_until(lambda: all(len(replay.data[b]['scan']) == 1 for b in replay.data))
    compare_scans(replay)


def test_prediction_and_exact_tf_do_not_duplicate(tmp_path):
    from geometry_msgs.msg import TwistStamped
    from sensor_msgs.msg import Imu
    replay = Replay(tmp_path, pose_prediction=True, pose_prediction_max_s=.2)
    try:
        static_lidar(replay)
        start = replay.node.get_clock().now().nanoseconds-500_000_000
        end = start+65_000_000+round(float(np.float32(.06))*1e9)
        dynamic_base(replay, [start-100_000_000, start+100_000_000])
        velocity = replay.node.create_publisher(TwistStamped, '/estimated_velocity', 10)
        gyro = replay.node.create_publisher(Imu, '/imu/data_fastlio', 10)
        replay.spin_until(lambda: velocity.get_subscription_count() == 2 and gyro.get_subscription_count() == 2)
        v = TwistStamped(); v.header.frame_id = 'test_base'; v.header.stamp = Time(nanoseconds=end-5_000_000).to_msg()
        v.twist.linear.x = .1
        w = Imu(); w.header.frame_id = 'body'; w.header.stamp = v.header.stamp; w.angular_velocity.z = .1
        velocity.publish(v); gyro.publish(w); replay.spin(.1)
        replay.pub.publish(cloud(start)); replay.pub.publish(cloud(start+65_000_000))
        replay.spin_until(lambda: all(len(replay.data[b]['scan']) == 1 for b in replay.data))
        compare_scans(replay)
        dynamic_base(replay, [end+1_000_000])
        replay.spin(.3)
        assert all(len(replay.data[b]['scan']) == 1 for b in replay.data)
    finally: replay.close()


def test_memory_rays_do_not_clear_from_predicted_poses(tmp_path):
    from geometry_msgs.msg import TwistStamped
    from sensor_msgs.msg import Imu
    replay = Replay(tmp_path, pose_prediction=True, pose_prediction_max_s=.2, obstacle_memory_enabled=True)
    try:
        rays = []
        replay.node.create_subscription(CbfRayScan, '/cbf/scan_rays', rays.append,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT))
        static_lidar(replay)
        tf = TransformStamped()
        tf.header.frame_id, tf.child_frame_id = 'test_base', 'utlidar_lidar'
        tf.transform.rotation.w = 1.
        replay.tf.sendTransform(tf)
        start = replay.node.get_clock().now().nanoseconds - 500_000_000
        end = start + 65_000_000 + round(float(np.float32(.06)) * 1e9)
        dynamic_base(replay, [start - 100_000_000, start + 100_000_000])
        velocity = replay.node.create_publisher(TwistStamped, '/estimated_velocity', 10)
        gyro = replay.node.create_publisher(Imu, '/imu/data_fastlio', 10)
        replay.spin_until(lambda: velocity.get_subscription_count() == 2 and gyro.get_subscription_count() == 2)
        v = TwistStamped(); v.header.frame_id = 'test_base'; v.header.stamp = Time(nanoseconds=end - 5_000_000).to_msg()
        w = Imu(); w.header.frame_id = 'body'; w.header.stamp = v.header.stamp
        velocity.publish(v); gyro.publish(w); replay.spin(.1)
        first, second = cloud(start), cloud(start + 65_000_000)
        first.header.frame_id = second.header.frame_id = 'utlidar_lidar'
        replay.pub.publish(first); replay.pub.publish(second)
        replay.spin_until(lambda: bool(rays))
        assert len(rays[0].origins_xyz) > 0
        assert np.isnan(rays[0].origins_xyz).all()
        assert np.isfinite(rays[0].endpoints_xyz).all()
    finally:
        replay.close()


def test_prediction_rejects_missing_motion(tmp_path):
    replay = Replay(tmp_path, pose_prediction=True, tf_wait_s=.15)
    try:
        static_lidar(replay)
        start = replay.node.get_clock().now().nanoseconds-500_000_000
        dynamic_base(replay, [start-100_000_000, start+100_000_000])
        replay.pub.publish(cloud(start)); replay.pub.publish(cloud(start+65_000_000))
        replay.spin(.4)
        assert all(not replay.data[b]['scan'] for b in replay.data)
    finally: replay.close()


def test_profile_decode_once_and_unused_debug(tmp_path, monkeypatch):
    monkeypatch.setenv('GO2_TEMPORAL_LIDAR_PROFILE', '1')
    replay = Replay(tmp_path, subscribe_debug=False, tf_wait_s=.5)
    try:
        start = replay.node.get_clock().now().nanoseconds-500_000_000
        replay.pub.publish(cloud(start)); replay.pub.publish(cloud(start+65_000_000))
        replay.spin(.15)
        replay.transforms()
        replay.spin_until(lambda: all(len(replay.data[b]['scan']) == 1 for b in replay.data))
        replay.spin(5.5)
        for backend in replay.data:
            text = (tmp_path/f'{backend}.log').read_text()
            reports = [line for line in text.splitlines() if 'TEMPORAL_LIDAR_PROFILE' in line]
            assert reports and 'decoded_clouds=2' in reports[0], text
            assert 'tf_retries=' in reports[0]
            assert 'debug_clouds=' not in reports[0]
    finally: replay.close()


def test_queue_overflow_keeps_newest_pair(tmp_path):
    replay = Replay(tmp_path, subscribe_debug=False, processing_hz=1., max_pending_clouds=2)
    try:
        replay.transforms()
        start = replay.node.get_clock().now().nanoseconds-500_000_000
        for i in range(6): replay.pub.publish(cloud(start+i*65_000_000, i))
        replay.spin_until(lambda: all(len(replay.data[b]['scan']) == 1 for b in replay.data))
        compare_scans(replay)
        expected = start+5*65_000_000+round(float(np.float32(.06))*1e9)
        for backend in replay.data:
            assert replay.data[backend]['scan'][0].header.stamp == Time(nanoseconds=expected).to_msg()
    finally: replay.close()
