import pytest
import torch
from utils.policy_warmup import warm_up_policy


class Policy:
    def __init__(self):
        self.actions = 0
        self.velocities = 0

    def __call__(self, observation):
        assert observation.shape == (1, 5, 48)
        assert not torch.is_grad_enabled()
        assert observation.count_nonzero() == 0
        self.actions += 1
        return torch.zeros(1, 12)

    def estimate_velocity(self, observation):
        self.velocities += 1
        return torch.zeros(1, 6)


def test_warmup_exercises_both_model_paths():
    policy = Policy()
    assert warm_up_policy(policy, (5, 48), 'cpu', True) >= 0
    assert policy.actions == policy.velocities == 10


def test_position_policy_skips_estimator():
    policy = Policy()
    warm_up_policy(policy, (5, 48), 'cpu')
    assert policy.actions == 10 and policy.velocities == 0


def test_failure_propagates():
    def invalid(_):
        return torch.tensor([float('nan')])
    with pytest.raises(RuntimeError, match='Nonfinite action'):
        warm_up_policy(invalid, (48,), 'cpu')
