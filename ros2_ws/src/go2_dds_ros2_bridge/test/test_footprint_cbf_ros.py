"""Exercise footprint command generation on an isolated ROS domain only."""
import os
import subprocess
import time

import pytest
rclpy = pytest.importorskip('rclpy')
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from ament_index_python.packages import get_package_prefix
from geometry_msgs.msg import TwistStamped
from diagnostic_msgs.msg import DiagnosticArray
from go2_dds_ros2_bridge_msgs.msg import CbfControlSnapshot, CbfSolveTraceBatch, CbfFootprintTraceBatch


def test_footprint_rejects_missing_yaw_and_publishes_validated_commands(tmp_path):
    assert int(os.environ.get('ROS_DOMAIN_ID', '0')) != 0
    rclpy.init()
    node = Node('footprint_cbf_test_harness')
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    snapshot_pub = node.create_publisher(CbfControlSnapshot, '/cbf/snapshot', 10)
    policy_pub = node.create_publisher(TwistStamped, '/policy_vel', 10)
    commands, diagnostics, traces, footprint_traces = [], [], [], []
    node.create_subscription(TwistStamped, '/cbf/test_command', commands.append, 10)
    node.create_subscription(DiagnosticArray, '/cbf/status', diagnostics.append, 10)
    node.create_subscription(CbfSolveTraceBatch, '/cbf/solve_trace', traces.append, qos_profile_sensor_data)
    node.create_subscription(CbfFootprintTraceBatch, '/cbf/footprint_trace', footprint_traces.append, qos_profile_sensor_data)
    executable = get_package_prefix('go2_cbf_control') + '/lib/go2_cbf_control/cbf_control'
    log = open(tmp_path / 'controller.log', 'w')
    process = subprocess.Popen([executable, '--ros-args', '-r', '/cmd_vel:=/cbf/test_command',
        '-p', 'cbf_formulation:=footprint', '-p', 'trace_enabled:=true',
        '-p', 'd_margin_m:=0.3', '-p', 'footprint_d_margin_m:=0.12',
        '-p', 'scan_timeout_s:=1.0', '-p', 'state_timeout_s:=0.5',
        '-p', 'policy_timeout_s:=0.5', '-p', 'publish_deadline_s:=0.1',
        '-p', 'solver_time_limit_s:=0.05'], stdout=log, stderr=log)

    def cycle(yaw_valid, obstacle):
        now = node.get_clock().now().to_msg()
        snap = CbfControlSnapshot()
        snap.header.frame_id = 'cbf_world'; snap.header.stamp = now
        snap.valid = True; snap.session_id = 'test'; snap.yaw_rate_valid = yaw_valid
        snap.scan.header.frame_id = 'cbf_world'; snap.scan.header.stamp = now
        snap.scan.scan_start = now; snap.scan.session_id = 'test'
        if obstacle:
            snap.scan.hits[64] = 1
            snap.scan.points_xy_m[128] = 1.2
        policy = TwistStamped(); policy.header.frame_id = 'base_link'; policy.header.stamp = now
        policy.twist.linear.x = 0.5
        snapshot_pub.publish(snap); policy_pub.publish(policy)
        executor.spin_once(timeout_sec=0.015)

    def wait_for(predicate, valid, obstacle, timeout=4):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not predicate(): cycle(valid, obstacle)
        assert predicate(), (tmp_path / 'controller.log').read_text()

    try:
        wait_for(lambda: any('yaw_rate_unavailable' in d.status[0].message for d in diagnostics), False, False)
        start = len(footprint_traces)
        def accepted_pairs():
            accepted = {(r.sequence, r.stamp.sec, r.stamp.nanosec)
                        for batch in traces for r in batch.records if r.has_candidate and r.solved}
            return [r for batch in footprint_traces[start:] for r in batch.records
                    if r.formulation == 'footprint' and r.footprint_original_count == 4 and
                    (r.sequence, r.stamp.sec, r.stamp.nanosec) in accepted]
        wait_for(lambda: bool(accepted_pairs()),
                 True, True)
        record = accepted_pairs()[0]
        matching = next(r for batch in traces for r in batch.records
                        if (r.sequence, r.stamp.sec, r.stamp.nanosec) ==
                        (record.sequence, record.stamp.sec, record.stamp.nanosec))
        assert matching.margin == pytest.approx(0.12)
        assert len(record.footprint_margin) == len(record.footprint_slack) == 4
        assert all(m + s >= -1e-3 for m, s in zip(record.footprint_margin, record.footprint_slack))
        assert len(record.footprint_x) == 4
        assert commands
        assert process.poll() is None
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait()
        log.close(); executor.shutdown(); node.destroy_node(); rclpy.shutdown()


@pytest.mark.parametrize('point_count', [1, 4, 8])
def test_footprint_accepts_plan_control_point_counts(tmp_path, point_count):
    """Plan requires a center-point reduction and configurable M, including eight."""
    assert int(os.environ.get('ROS_DOMAIN_ID', '0')) != 0
    executable = get_package_prefix('go2_cbf_control') + '/lib/go2_cbf_control/cbf_control'
    # The child must remain alive without requiring any robot input. All output
    # is remapped and an isolated domain is mandatory even for startup checks.
    args = [executable, '--ros-args', '-r', '/cmd_vel:=/cbf/test_command',
            '-p', 'cbf_formulation:=footprint']
    for name, value in [('footprint_x_m', 0.0), ('footprint_y_m', 0.0),
                        ('footprint_radius_m', 0.27)]:
        args += ['-p', f'{name}:=[' + ', '.join([str(value)] * point_count) + ']']
    with open(tmp_path / 'startup.log', 'w') as log:
        process = subprocess.Popen(args, stdout=log, stderr=log)
        try:
            # wait() returns early on a startup exception; no long sleep on failure.
            try:
                code = process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                code = None
            assert code is None, (tmp_path / 'startup.log').read_text()
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait()
