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
