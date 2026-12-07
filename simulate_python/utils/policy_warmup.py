"""Exercise policy execution without observations, telemetry or motor output."""
import time

import torch


def warm_up_policy(policy, observation_shape, device, estimate_velocity=False, iterations=10):
    if not observation_shape or any(d <= 0 for d in observation_shape) or iterations <= 0:
        raise ValueError('Warm-up dimensions and iterations must be positive')
    observation = torch.zeros((1, *observation_shape), dtype=torch.float32, device=device)
    started = time.perf_counter()
    with torch.no_grad():
        for _ in range(iterations):
            if estimate_velocity and hasattr(policy, 'estimate_velocity'):
                velocity = policy.estimate_velocity(observation).detach().cpu()
                if not torch.isfinite(velocity).all():
                    raise RuntimeError('Nonfinite velocity estimate during policy warm-up')
            action = policy(observation).detach().cpu()
            if not torch.isfinite(action).all():
                raise RuntimeError('Nonfinite action during policy warm-up')
    # Host transfers complete queued CUDA work before startup is declared ready.
    return time.perf_counter() - started
