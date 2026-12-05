"""Controller-side safety checks, without starting a controller or robot."""
import queue
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from go2_locomotion_controller.controller_node import ControllerNode, PostureRequest


def controller(**changes):
    env = SimpleNamespace(rollover_latched=False, is_laid_down=True, is_standing=False,
                          inference_test=False, robot_initialized=False,
                          robot_comm=SimpleNamespace(motor_output_disabled=False),
                          _pending_remote_command='stand_up', execute_posture_command=Mock())
    for key, value in changes.items():
        setattr(env, key, value)
    return SimpleNamespace(_env=env, _inference_test=False, _requests=queue.Queue(),
                           config={'run_mode': 'hardware'}, _state_fresh=lambda: True,
                           _state='running')


def process(c, name):
    r = PostureRequest(name)
    c._requests.put(r)
    ControllerNode._process_request(c)
    assert r.done.is_set()
    return r


@pytest.mark.parametrize('changes', [{'is_standing': True}, {'is_laid_down': False}, {'rollover_latched': True}])
def test_rejects_unsafe_entry(changes):
    c = controller(**changes)
    assert not process(c, 'test_enable').success
    assert not c._inference_test
    assert not c._env.robot_comm.motor_output_disabled


def test_rejects_stale_entry():
    c = controller()
    c._state_fresh = lambda: False
    assert not process(c, 'test_enable').success


def test_test_mode_blocks_posture_and_exits_to_idle():
    c = controller()
    assert process(c, 'test_enable').success
    assert c._env.robot_comm.motor_output_disabled
    assert c._env._pending_remote_command is None
    for name in ('stand_up', 'lay_down'):
        assert not process(c, name).success
    c._env.execute_posture_command.assert_not_called()
    assert process(c, 'test_disable').success
    assert not c._inference_test
    assert not c._env.inference_test
    assert not c._env.robot_comm.motor_output_disabled
    assert not c._env.robot_initialized


def test_moving_laydown_requires_explicit_override():
    c = controller(is_standing=True, is_laid_down=False)
    c._env._is_stationary_for_remote_command = Mock(return_value=False)
    result = process(c, 'lay_down')
    assert not result.success
    assert result.message.startswith('MOVING_CONFIRMATION_REQUIRED:')
    c._env.execute_posture_command.assert_not_called()
    assert process(c, 'lay_down_override').success
    c._env.execute_posture_command.assert_called_once_with('lay_down', require_stationary=False)


def test_override_retains_inference_and_stale_state_guards():
    c = controller()
    c._inference_test = True
    assert not process(c, 'lay_down_override').success
    c._inference_test = False
    c._state_fresh = lambda: False
    assert not process(c, 'lay_down_override').success
    c._env.execute_posture_command.assert_not_called()


def test_emergency_bypasses_posture_queue_and_inference_test():
    import threading
    c = controller()
    c._state = 'stand_up'
    c._inference_test = c._env.inference_test = True
    c._env.num_joints = 12
    c._env.robot_comm.motor_send_lock = threading.RLock()
    c._env.robot_comm.send_position_commands = Mock(return_value=True)
    result = ControllerNode._emergency_damping(c, None, SimpleNamespace())
    assert result.success
    assert c._env.robot_comm.emergency_damping
    assert c._env.rollover_latched
    assert not c._inference_test
    assert not c._env.robot_comm.motor_output_disabled
    assert c._requests.empty()
