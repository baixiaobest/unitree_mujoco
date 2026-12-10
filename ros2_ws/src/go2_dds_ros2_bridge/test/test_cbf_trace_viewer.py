import importlib.util
from pathlib import Path
from types import SimpleNamespace

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'analyze_fast_lio_bag.py'
spec = importlib.util.spec_from_file_location('analyze_fast_lio_bag', SCRIPT)
viewer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(viewer)


def record(has_candidate=True):
    return SimpleNamespace(
        stamp=SimpleNamespace(sec=12, nanosec=100), sequence=7, scan_sequence=5, session='world',
        input_valid=True, has_candidate=has_candidate, solved=True, robot_x=0., robot_y=0., yaw=0.,
        selected_x=[1.], selected_y=[0.], selected_static=[False], row_a_x=[-2.], row_a_y=[0.],
        row_b=[1.], slack=[0.2], solution_x=0.7, solution_y=0., margin=0.3,
        candidate_x=[1.], candidate_y=[0.], measured_vx=0., measured_vy=0., policy_x=1., policy_y=0.,
        command_x=0.5, command_y=0., nominal_x=1., nominal_y=0., status='solved', fallback_reason='healthy',
        scan_age=0.1, state_age=0.02, policy_age=float('inf'), solve_time=0.001, control_time=0.002)


def test_trace_residual_and_slack():
    frame = viewer.cbf_frame(record(), 3)
    point = frame['selected'][0]
    assert abs(point['residual'] + 0.4) < 1e-9
    assert abs(point['relaxed'] + 0.2) < 1e-9
    assert point['distance'] == 1.
    assert frame['dropped'] == 3
    assert frame['policy_age'] is None


def test_missing_candidate_is_not_evaluated():
    frame = viewer.cbf_frame(record(False), 0)
    assert frame['solution'] is None
    assert frame['selected'][0]['residual'] is None
    assert frame['selected'][0]['relaxed'] is None


def test_footprint_trace_uses_all_pair_margins_and_yaw_slice():
    trace = record()
    trace.formulation = 'footprint'
    trace.yaw = 0.0
    trace.solution_yaw_accel = 0.5
    trace.footprint_x, trace.footprint_y, trace.footprint_radius = [0.2, -0.2], [0.1, -0.1], [0.27, 0.27]
    trace.footprint_obstacle_index, trace.footprint_point_index = [0, 0], [0, 1]
    trace.footprint_obstacle_memory = [False, False]
    trace.footprint_retained = [True, False]
    trace.footprint_a_x, trace.footprint_a_y, trace.footprint_a_yaw = [-2., -1.], [0., 1.], [2., -1.]
    trace.footprint_b, trace.footprint_slack, trace.footprint_margin = [1., 2.], [0.1, 0.0], [-0.4, 1.0]
    trace.footprint_original_count, trace.footprint_retained_count, trace.footprint_solver_capacity = 2, 1, 8
    frame = viewer.cbf_frame(trace, 0, trace)
    assert len(frame['footprint']) == len(frame['constraints']) == 2
    assert frame['constraints'][0]['b'] == 2.0
    assert frame['selected'][0]['footprint_point'] == 0
    assert frame['selected'][0]['residual'] == -0.4
    assert frame['footprint_counts'] == [2, 1, 8]


def test_missing_footprint_auxiliary_never_displays_circle_constraints():
    trace = record()
    trace.status = 'footprint:solved'
    frame = viewer.cbf_frame(trace, 0)
    assert frame['formulation'] == 'footprint_missing'
    assert frame['constraints'] == []
    assert frame['selected'][0]['residual'] is None


def test_timing_summary_excludes_missing_solves_and_uses_milliseconds():
    frames = [{'solve_time': 0.001, 'control_time': 0.002},
              {'solve_time': 0.003, 'control_time': 0.004},
              {'solve_time': 0.0, 'control_time': 0.001},
              {'solve_time': None, 'control_time': None}]
    timing = viewer.cbf_timing_summary(frames)
    assert timing['solve_ms'] == [1.0, 3.0, None, None]
    assert timing['solve_summary'] == {
        'count': 2, 'mean': 2.0, 'p95': 2.9, 'p99': 2.98, 'max': 3.0}
    assert timing['control_summary']['count'] == 3
    assert timing['control_summary']['max'] == 4.0
    assert viewer.cbf_timing_summary([])['solve_summary']['mean'] is None


def test_optional_timing_matches_sequence_and_exact_stamp():
    trace = record()
    timing = SimpleNamespace(timer_lateness=0.001, publish_duration=0.002,
                             callback_to_publish=0.004, qp_update_time=0.0001)
    frame = viewer.attach_cbf_timing(viewer.cbf_frame(trace, 0), trace, {(7, 12, 100): timing})
    assert frame['timer_lateness'] == 0.001
    assert viewer.cbf_timing_summary([frame])['callback_to_publish_summary']['max'] == 4.0
    missing = viewer.attach_cbf_timing(viewer.cbf_frame(trace, 0), trace, {(7, 12, 101): timing})
    assert missing['timer_lateness'] is None


def test_memory_trace_is_matched_per_cycle_and_labels_selection():
    trace = record()
    memory = SimpleNamespace(cell_size_m=0.1, x=[1., 2.], y=[0., 1.], z=[0.2, 0.4],
                             observed_at=[11., 12.], selected=[False, True], represented_by_existing=[True, False],
                             capacity_hits=3, evictions=2, cleared=1, expired=4, out_of_range=5)
    frame = viewer.attach_cbf_memory(viewer.cbf_frame(trace, 0), trace, {(7, 12, 100): memory})
    assert len(frame['memory']['cells']) == 2
    assert frame['memory']['cells'][1]['selected']
    assert abs(frame['memory']['cells'][0]['age'] - 1.0000001) < 1e-7
    assert frame['memory']['evictions'] == 2
    assert viewer.attach_cbf_memory(viewer.cbf_frame(trace, 0), trace, {})['memory'] is None


def test_memory_trace_roundtrips_through_rosbag(tmp_path):
    import pytest
    rosbag2_py = pytest.importorskip('rosbag2_py')
    from rclpy.serialization import serialize_message
    from go2_dds_ros2_bridge_msgs.msg import CbfSolveTrace, CbfSolveTraceBatch, CbfMemoryTrace, CbfMemoryTraceBatch

    bag = tmp_path / 'memory_bag'
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id='sqlite3'),
                rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr'))
    for topic, kind in [('/cbf/solve_trace', 'CbfSolveTraceBatch'), ('/cbf/memory_trace', 'CbfMemoryTraceBatch')]:
        writer.create_topic(rosbag2_py.TopicMetadata(name=topic, type='go2_dds_ros2_bridge_msgs/msg/' + kind,
                                                     serialization_format='cdr'))
    solve, memory = CbfSolveTrace(), CbfMemoryTrace()
    solve.sequence = memory.sequence = 17
    solve.stamp.sec = memory.stamp.sec = 12
    solve.stamp.nanosec = memory.stamp.nanosec = 100
    memory.cell_size_m = .1
    memory.x, memory.y, memory.z, memory.observed_at = [1.], [2.], [.2], [11.]
    memory.selected, memory.represented_by_existing = [True], [False]
    solve_batch, memory_batch = CbfSolveTraceBatch(), CbfMemoryTraceBatch()
    solve_batch.records, memory_batch.records = [solve], [memory]
    writer.write('/cbf/solve_trace', serialize_message(solve_batch), 12_000_000_100)
    writer.write('/cbf/memory_trace', serialize_message(memory_batch), 12_000_000_100)
    del writer
    records = viewer.read_cbf_trace(bag)
    memories = viewer.read_cbf_auxiliary(bag, '/cbf/memory_trace', 'CbfMemoryTraceBatch')
    frame = viewer.attach_cbf_memory(viewer.cbf_frame(*records[0]), records[0][0], memories)
    assert frame['memory']['cells'][0]['selected']
    assert frame['memory']['cell_size'] == .1


def test_footprint_trace_roundtrips_as_optional_auxiliary(tmp_path):
    import pytest
    rosbag2_py = pytest.importorskip('rosbag2_py')
    from rclpy.serialization import serialize_message
    from go2_dds_ros2_bridge_msgs.msg import CbfFootprintTrace, CbfFootprintTraceBatch

    bag = tmp_path / 'footprint_bag'
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id='sqlite3'),
                rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr'))
    writer.create_topic(rosbag2_py.TopicMetadata(
        name='/cbf/footprint_trace', type='go2_dds_ros2_bridge_msgs/msg/CbfFootprintTraceBatch',
        serialization_format='cdr'))
    trace = CbfFootprintTrace()
    trace.sequence = 7; trace.stamp.sec = 12; trace.stamp.nanosec = 100
    trace.formulation = 'footprint'; trace.footprint_x = [0.22]; trace.footprint_y = [0.14]
    trace.footprint_radius = [0.27]
    batch = CbfFootprintTraceBatch(); batch.records = [trace]
    writer.write('/cbf/footprint_trace', serialize_message(batch), 12_000_000_100)
    del writer
    data = viewer.read_cbf_auxiliary(bag, '/cbf/footprint_trace', 'CbfFootprintTraceBatch')
    frame = viewer.cbf_frame(record(), 0, data[(7, 12, 100)])
    assert frame['formulation'] == 'footprint'
    assert frame['footprint'] == [{'x': 0.22, 'y': 0.14, 'radius': 0.27}]


def test_joint_replay_selects_latest_past_sample_and_rejects_stale():
    samples = [(1.0, {'FR_hip_joint': 0.1}), (1.1, {'FR_hip_joint': 0.2})]
    assert viewer.joint_state_at(samples, 0.9)['positions'] == {}
    sample = viewer.joint_state_at(samples, 1.05)
    assert sample['positions'] == {'FR_hip_joint': 0.1}
    assert sample['fresh']
    assert viewer.joint_state_at(samples, 1.1)['positions'] == {'FR_hip_joint': 0.2}
    stale = viewer.joint_state_at(samples, 1.31)
    assert not stale['fresh']
    assert stale['positions'] == {}
    assert abs(stale['age'] - 0.21) < 1e-9


def test_joint_replay_without_samples():
    assert viewer.joint_state_at([], 100) == {'positions': {}, 'age': None, 'fresh': False}


def test_constraint_boundary_clips_vertical_and_nearly_vertical_lines():
    import subprocess
    import pytest
    import shutil
    if not shutil.which('node'):
        pytest.skip('node is unavailable')
    source = viewer.VIEWER_JS
    function = source[source.index('function cbfBoundary('):source.index('\nasync function cbfDraw(')]
    checks = """
const assert = require('assert');
const vertical = cbfBoundary({a:[1,0],b:0},-2,2,-2,2);
assert(vertical.length === 2 && vertical.every(p => p[0] === 0 && Math.abs(p[1]) === 2));
const near = cbfBoundary({a:[1,1e-10],b:0},-2,2,-2,2);
assert(near.every(p => p.every(v => Math.abs(v) <= 2.000000001)));
assert.strictEqual(cbfBoundary({a:[1,0],b:10},-2,2,-2,2), null);
"""
    subprocess.run(['node', '-e', function + checks], check=True)


def test_timeline_nearest_timestamp_selection():
    import shutil
    import subprocess
    import pytest
    if not shutil.which('node'):
        pytest.skip('node is unavailable')
    source = viewer.VIEWER_JS
    function = source[source.index('function nearestTimeIndex('):source.index('\nfunction syncSeriesHover(')]
    checks = """
const assert = require('assert');
const scans = [1000.0, 1000.1, 1000.2];
assert.strictEqual(nearestTimeIndex(scans, 999.0), 0);
assert.strictEqual(nearestTimeIndex(scans, 1000.08), 1);
assert.strictEqual(nearestTimeIndex(scans, 1001.0), 2);
"""
    subprocess.run(['node', '-e', function + checks], check=True)


def test_robot_heading_rotates_in_world_coordinates():
    import shutil
    import subprocess
    import pytest
    if not shutil.which('node'):
        pytest.skip('node is unavailable')
    source = viewer.VIEWER_JS
    function = source[source.index('function robotHeading('):source.index('\nasync function cbfDraw(')]
    checks = """
const assert = require('assert');
const forward = robotHeading(2, 3, 0);
assert(Math.abs(forward.x[0] - 2.18) < 1e-9 && forward.y[0] === 3);
const left = robotHeading(2, 3, Math.PI / 2);
assert(Math.abs(left.x[0] - 2) < 1e-9 && Math.abs(left.y[0] - 3.18) < 1e-9);
assert.strictEqual(robotHeading(2, 3, NaN).x.length, 0);
"""
    subprocess.run(['node', '-e', function + checks], check=True)
