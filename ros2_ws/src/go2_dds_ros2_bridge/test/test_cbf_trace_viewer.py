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
