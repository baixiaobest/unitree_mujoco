import threading
import time
from types import SimpleNamespace

import torch

from mdp.commands import GameControllerPolicyHybridVelocityCommand


def test_explicit_mode_rejects_stale_and_clears_navigation_command():
    command = GameControllerPolicyHybridVelocityCommand.__new__(GameControllerPolicyHybridVelocityCommand)
    command._mode = 0
    command._policy_vel_lock = threading.Lock()
    command._policy_vel_last_recv_time = None
    command.cfg = SimpleNamespace(vel_cmd_timeout=0.5)
    command._command = torch.tensor([1.0, 2.0, 3.0])
    command._target_command = command._command.clone()
    command._publish_mode = lambda: None

    assert not command.set_locomotion_mode(2)[0]
    assert not command.set_locomotion_mode(1)[0]
    command._policy_vel_last_recv_time = time.monotonic()
    assert command.set_locomotion_mode(1)[0]
    assert command.set_locomotion_mode(1)[0]
    assert command.set_locomotion_mode(0)[0]
    assert torch.count_nonzero(command._command) == 0
    assert torch.count_nonzero(command._target_command) == 0
