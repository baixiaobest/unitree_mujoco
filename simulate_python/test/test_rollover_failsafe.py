"""Exercise real control methods with fake DDS; no robot or model is loaded."""
import math
import threading
from unittest.mock import Mock

import pytest
import torch

from env.go2_hardware_environment import GO2HardwareEnvironment


@pytest.fixture
def env():
    e = GO2HardwareEnvironment.__new__(GO2HardwareEnvironment)
    e.device = 'cpu'
    e.num_joints = 12
    e.rollover_latched = False
    e.robot_initialized = True
    e.is_standing = True
    e.is_laid_down = False
    e._robot_comm = Mock()
    e._robot_comm.low_state_lock = threading.Lock()
    e._robot_comm.get_base_state.return_value = {'quaternion': torch.tensor([1., 0., 0., 0.])}
    e._robot_comm.get_joint_state.return_value = {'positions': torch.zeros(12)}
    e._robot_comm.send_position_commands.return_value = True
    e._posture_motion_step_callback = Mock()
    e._estimated_odometry_publisher = None
    e._is_stationary_for_remote_command = Mock(return_value=True)
    e._set_robot_posture_state = Mock()
    e._maybe_publish_robot_posture_state = Mock()
    for prefix in ('standup', 'laydown'):
        for phase in (1, 2, 3):
            setattr(e, f'{prefix}_duration_{phase}', 1)
    e.compute_standup_position = Mock(return_value=torch.zeros(12))
    e.compute_laydown_position = Mock(return_value=torch.zeros(12))
    return e


def tilt(env, degrees, axis=1, scale=1):
    q = torch.zeros(4, dtype=torch.float64)
    q[0] = math.cos(math.radians(degrees / 2))
    q[axis] = math.sin(math.radians(degrees / 2))
    env._robot_comm.get_base_state.return_value = {'quaternion': q * scale}


@pytest.mark.parametrize('angle,axis,expected', [(0,1,False),(74,1,False),(76,1,True),(-76,1,True),(90,2,True),(180,1,True),(180,3,False)])
def test_tilt_trigger(env, angle, axis, expected):
    tilt(env, angle, axis)
    assert env.enforce_rollover_failsafe() is expected
    assert env._robot_comm.send_position_commands.called is expected


def test_scaled_quaternion_and_persistent_latch(env):
    tilt(env, 90, scale=3)
    assert env.enforce_rollover_failsafe()
    tilt(env, 0)
    assert env.enforce_rollover_failsafe()
    assert not env.robot_initialized
    assert env._robot_comm.send_position_commands.call_count == 2
    for call in env._robot_comm.send_position_commands.call_args_list:
        assert call.args == ([0.] * 12, 12)
        assert call.kwargs == {'kp': 0., 'kd': 1.}


@pytest.mark.parametrize('q', [[0.,0.,0.,0.], [float('nan'),0.,0.,0.], [float('inf'),0.,0.,0.]])
def test_invalid_attitude_enters_damping(env, q):
    env._robot_comm.get_base_state.return_value = {'quaternion': torch.tensor(q)}
    assert env.enforce_rollover_failsafe()


def test_rollover_step_never_calls_policy(env):
    tilt(env, 180)
    env.policy = Mock(side_effect=AssertionError('inference must not run'))
    env._command_manager = Mock()
    assert env.step() is False
    env.policy.assert_not_called()
    env._command_manager.update.assert_not_called()


def test_damping_publish_failure_is_reported(env):
    tilt(env, 180)
    env._robot_comm.send_position_commands.return_value = False
    with pytest.raises(RuntimeError, match='damping command'):
        env.enforce_rollover_failsafe()
    assert env.rollover_latched


def test_stand_handoff_stops_before_policy_send(env):
    import time
    env._robot_comm.last_low_state_monotonic = time.monotonic()
    env._start_stand_handoff(torch.zeros(12))
    time.sleep(0.04)
    env._finish_stand_handoff()
    count = env._robot_comm.send_position_commands.call_count
    assert count > 0
    time.sleep(0.03)
    assert env._robot_comm.send_position_commands.call_count == count
    assert env._stand_handoff is None


def test_stand_handoff_rejects_stale_state(env):
    import time
    env._robot_comm.last_low_state_monotonic = time.monotonic() - 1
    env._start_stand_handoff(torch.zeros(12))
    time.sleep(0.04)
    with pytest.raises(RuntimeError, match="LowState stale"):
        env._finish_stand_handoff()
    env._robot_comm.send_position_commands.assert_not_called()


@pytest.mark.parametrize('command', ['stand_up', 'lay_down'])
def test_posture_allowed_while_latched_then_damping_resumes(env, command):
    tilt(env, 180)
    env.enforce_rollover_failsafe()
    env._robot_comm.send_position_commands.reset_mock()
    assert env.execute_posture_command(command, require_stationary=True, stand_up_hold_time=0)
    motion_calls = env._robot_comm.send_position_commands.call_args_list
    assert len(motion_calls) == 3
    assert all(call.kwargs == {'kp': 40., 'kd': 1.} for call in motion_calls)
    assert env.rollover_latched
    assert env.step() is False
    assert env._robot_comm.send_position_commands.call_args.kwargs == {'kp': 0., 'kd': 1.}


def test_inference_testing_blocks_direct_posture_commands(env):
    env.inference_test = True
    for name in ('stand_up', 'lay_down'):
        assert env.execute_posture_command(name) is False
    env._robot_comm.send_position_commands.assert_not_called()


def test_motor_output_inhibit_prevents_dds_publication():
    from robot_comm.robot_communication import RobotCommunication
    comm = RobotCommunication.__new__(RobotCommunication)
    comm.motor_output_disabled = True
    comm.low_cmd_publisher = Mock()
    comm._clamp_position_commands = Mock(return_value=[0.] * 12)
    comm.crc = Mock()
    comm.crc.Crc.return_value = 123
    assert comm.send_position_commands([0.] * 12, 12)
    comm.low_cmd_publisher.Write.assert_not_called()
    comm.crc.Crc.assert_called_once()
    assert comm.previous_position_commands == [0.] * 12


def test_inference_test_runs_policy_without_motor_output(env):
    env.inference_test = True
    env.robot_initialized = False
    env.init_time = 0
    env.steps = 0
    env._command_manager = Mock()
    env._get_policy_observation = Mock(return_value=torch.zeros(48))
    env._robot_comm.low_state_tick = 1
    env._robot_comm.get_base_state.return_value['gyroscope'] = torch.zeros(3)
    env._estimate_base_velocities = Mock(return_value=(torch.zeros(3), None))
    env.policy = Mock(return_value=torch.zeros(1, 12))
    env.joint_map = Mock()
    env.joint_scale = 1
    env.joints_offset = torch.zeros(12)
    env._process_pending_remote_command = Mock()
    env._publish_controller_command_debug = Mock()
    env._maybe_print_update_rate = Mock()
    env.Kp, env.Kd = 30., .5
    env.enable_logging = False
    env._estimated_odometry_publisher = Mock()
    assert env.step()
    env.policy.assert_called_once()
    env._command_manager.update.assert_called_once()
    env._process_pending_remote_command.assert_not_called()
    env._robot_comm.send_position_commands.assert_called_once()
    assert env._robot_comm.motor_output_disabled is True
    assert env._estimated_odometry_publisher.publish.call_args.kwargs["transmit"] is False
    assert not hasattr(env, 'inference_ms')  # No inference timer when profiling is disabled.


def test_motion_message_prepared_without_transmitting():
    from utils.odometry_publisher import EstimatedOdometryPublisher
    publisher = EstimatedOdometryPublisher.__new__(EstimatedOdometryPublisher)
    publisher.publisher = Mock()
    publisher._sequence = 0
    assert publisher.publish(torch.ones(3), torch.zeros(3), 42, True, transmit=False)
    publisher.publisher.Write.assert_not_called()
    assert publisher._sequence == 1
    assert publisher.publish(torch.ones(3), torch.zeros(3), 43, True)
    publisher.publisher.Write.assert_called_once()
    assert publisher.publisher.Write.call_args.args[0].tick == 43


def test_async_motion_telemetry_keeps_latest_pending_sample():
    import threading
    from utils.odometry_publisher import AsyncEstimatedOdometryPublisher

    entered = threading.Event()
    release = threading.Event()
    delivered = threading.Event()
    ticks = []

    def slow_publish(*args):
        ticks.append(args[2])
        entered.set()
        release.wait(1)
        if len(ticks) == 2:
            delivered.set()

    underlying = Mock()
    underlying.publish.side_effect = slow_publish
    worker = AsyncEstimatedOdometryPublisher(underlying)
    try:
        values = (torch.zeros(3), torch.zeros(3))
        assert worker.publish(*values, 1, False)
        assert entered.wait(1)
        assert worker.publish(*values, 2, False)
        assert worker.publish(*values, 3, False)
        assert worker.publish(*values, 4, False, transmit=False)
        release.set()
        assert delivered.wait(1)
        assert ticks == [1, 3]
    finally:
        release.set()
        worker.close()
    underlying.publisher.Close.assert_called_once()


@pytest.mark.parametrize('disabled', [False, True])
def test_motor_packet_fields_and_crc_are_identical_with_output_inhibited(disabled):
    from robot_comm.robot_communication import RobotCommunication
    comm = RobotCommunication.__new__(RobotCommunication)
    comm.motor_output_disabled = disabled
    targets = [0.1] * 12
    comm._clamp_position_commands = Mock(return_value=targets)
    comm.low_cmd_publisher = Mock()
    comm.crc = Mock()
    comm.crc.Crc.return_value = 123
    assert comm.send_position_commands(targets, 12, kp=30., kd=.5)
    packet = comm.crc.Crc.call_args.args[0]
    assert packet.crc == 123
    for motor in packet.motor_cmd[:12]:
        assert motor.q == pytest.approx(.1)
        assert motor.kp == 30. and motor.kd == .5
        assert motor.dq == 0. and motor.tau == 0.
    assert comm.low_cmd_publisher.Write.call_count == (0 if disabled else 1)


def test_inhibited_motor_packet_errors_are_not_hidden():
    from robot_comm.robot_communication import RobotCommunication
    comm = RobotCommunication.__new__(RobotCommunication)
    comm.motor_output_disabled = True
    comm._clamp_position_commands = Mock(side_effect=ValueError('invalid target'))
    comm.low_cmd_publisher = Mock()
    assert not comm.send_position_commands([float('nan')] * 12, 12)
    comm.low_cmd_publisher.Write.assert_not_called()


@pytest.mark.parametrize('disabled', [False, True])
def test_emergency_overrides_position_and_output_inhibit(disabled):
    from robot_comm.robot_communication import RobotCommunication
    comm = RobotCommunication.__new__(RobotCommunication)
    comm.motor_send_lock = threading.RLock()
    comm.emergency_damping = True
    comm.motor_output_disabled = disabled
    comm._clamp_position_commands = Mock(return_value=[.1] * 12)
    comm.low_cmd_publisher = Mock()
    comm.crc = Mock()
    comm.crc.Crc.return_value = 123
    assert comm.send_position_commands([.1] * 12, 12, kp=40., kd=1.)
    packet = comm.low_cmd_publisher.Write.call_args.args[0]
    assert all(m.kp == 0 and m.kd == 1 and m.q == 0 for m in packet.motor_cmd[:12])
    assert packet.crc == 123
