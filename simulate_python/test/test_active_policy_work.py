from types import SimpleNamespace
from unittest.mock import Mock
import pytest
import torch
from mdp.observation_manager import ObservationManager, ObservationConfig, ObsItem
from env.go2_hardware_environment import GO2HardwareEnvironment


@pytest.mark.parametrize('mode,expected', [('velocity_control','game_controller_velocity_command'),('position_control','game_controller_pose_2d_command')])
def test_only_selected_command_is_initialized(monkeypatch, mode, expected):
    constructor = Mock()
    monkeypatch.setattr('env.go2_hardware_environment.CommandManager', constructor)
    env = SimpleNamespace(policy_mode=mode,device='cpu')
    GO2HardwareEnvironment._init_command_manager(env)
    cfg = constructor.call_args.args[1]
    assert [name for name,_,_ in cfg.commands] == [expected]


def test_selected_observations_preserve_history_without_evaluating_unused_terms():
    used = Mock(return_value=torch.tensor([1.,2.]))
    unused = Mock(side_effect=AssertionError('unused command must not be evaluated'))
    config = ObservationConfig([ObsItem('used',used,2,use_history=True),ObsItem('unused',unused,1)],
                               layouts={'default':['used']},history_length=3)
    env = SimpleNamespace(robot_comm=object())
    manager = ObservationManager(env,config)
    result = manager.get_observation(use_history=True)
    torch.testing.assert_close(result,torch.tensor([[1.,2.]]*3))
    used.return_value=torch.tensor([3.,4.])
    result=manager.get_observation(use_history=True)
    torch.testing.assert_close(result,torch.tensor([[1.,2.],[1.,2.],[3.,4.]]))
    unused.assert_not_called()


def test_logging_extra_terms_do_not_change_policy_input():
    extra=Mock(return_value=torch.tensor([9.]))
    config=ObservationConfig([ObsItem('used',lambda *args:torch.tensor([1.]),1),ObsItem('extra',extra,1)],layouts={'default':['used']})
    manager=ObservationManager(SimpleNamespace(robot_comm=object()),config)
    torch.testing.assert_close(manager.get_observation(extra_terms=['extra']),torch.tensor([1.]))
    assert manager.get_obs_map()['extra'].item()==9
    extra.assert_called_once()
    with pytest.raises(ValueError,match='Unknown observation'):
        manager.get_observation(extra_terms=['missing'])
