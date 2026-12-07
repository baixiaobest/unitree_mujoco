"""C ABI/LibTorch tests. Never initializes robot transport."""
import ctypes
import os
import numpy as np
import pytest
import torch

class FixturePolicy(torch.nn.Module):
    horizon: int
    def __init__(self):
        super().__init__()
        self.horizon = 3
        self.linear = torch.nn.Linear(48, 12)
    def forward(self, x):
        return self.linear(x[:, -1])
    @torch.jit.export
    def estimate_velocity(self, x):
        return x[:, -1, :3] * .2

@pytest.fixture(scope='module')
def native():
    path = os.environ.get('GO2_POLICY_TEST_LIBRARY')
    if not path: pytest.skip('native policy library not built')
    lib = ctypes.CDLL(path)
    ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
    lib.go2_policy_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    lib.go2_policy_create.restype = ctypes.c_void_p
    lib.go2_policy_horizon.argtypes = [ctypes.c_void_p]
    lib.go2_policy_step.argtypes = [ctypes.c_void_p, ptr, ptr, ptr, ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.c_int]
    lib.go2_policy_destroy.argtypes = [ctypes.c_void_p]
    return lib

@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_policy_parity(native, tmp_path, device):
    if device == 'cuda' and not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    torch.manual_seed(6)
    model = os.environ.get('GO2_POLICY_TEST_MODEL')
    if not model:
        model = str(tmp_path/'policy.pt')
        torch.jit.script(FixturePolicy()).save(model)
    reference = torch.jit.load(model, map_location=device).eval()
    error = ctypes.create_string_buffer(2048)
    policy = native.go2_policy_create(model.encode(), device.encode(), error, len(error))
    assert policy, error.value.decode()
    try:
        horizon = native.go2_policy_horizon(policy)
        assert horizon == reference.horizon
        for _ in range(20):
            x = torch.randn(1, horizon, 48)*.2
            out, vel = np.empty(12, np.float32), np.empty(6, np.float32)
            n = ctypes.c_int()
            assert native.go2_policy_step(policy, x.numpy(), out, vel, ctypes.byref(n), error, len(error)), error.value.decode()
            with torch.no_grad():
                np.testing.assert_allclose(out, reference(x.to(device)).cpu().numpy().reshape(-1), atol=1e-5, rtol=1e-4)
                np.testing.assert_allclose(vel[:n.value], reference.estimate_velocity(x.to(device)).cpu().numpy().reshape(-1), atol=1e-5, rtol=1e-4)
        x.fill_(float('nan'))
        assert not native.go2_policy_step(policy, x.numpy(), out, vel, ctypes.byref(n), error, len(error))
        assert b'nonfinite' in error.value
    finally:
        native.go2_policy_destroy(policy)

def test_invalid_model(native):
    error = ctypes.create_string_buffer(2048)
    assert not native.go2_policy_create(b'/does/not/exist.pt', b'cpu', error, len(error))
    assert error.value
