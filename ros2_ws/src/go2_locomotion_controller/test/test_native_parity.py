"""Numerical parity against the existing Python implementation, without DDS."""
import ctypes
import os
from pathlib import Path
import sys
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[4] / 'simulate_python'
sys.path.insert(0, str(ROOT))
from utils.joint_mapping import JointMapping
from utils.math_utils import quat_rotate_inverse

@pytest.fixture(scope='module')
def native():
    path = os.environ.get('GO2_CORE_TEST_LIBRARY')
    if not path:
        pytest.skip('native test library not built')
    lib = ctypes.CDLL(path)
    ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
    lib.native_frame.argtypes = [ptr, ptr]
    lib.native_packet.argtypes = [ptr, ctypes.c_float, ctypes.c_float, ptr]
    lib.native_packet.restype = ctypes.c_uint
    lib.native_trajectory.argtypes = [ptr, ctypes.c_int, ctypes.c_float, ptr]
    return lib

MAPPING = [3, 0, 9, 6, 4, 1, 10, 7, 5, 2, 11, 8]
OFFSET = torch.tensor([.1, -.1, .1, -.1, .8, .8, 1, 1, -1.5, -1.5, -1.5, -1.5])

def test_random_observation_parity(native):
    rng = np.random.default_rng(31)
    for _ in range(500):
        x = rng.normal(size=49).astype(np.float32)
        x[24:28] /= np.linalg.norm(x[24:28])
        q, dq, quat, gyro, accel, action, command = (torch.from_numpy(v.copy()) for v in np.split(x, [12, 24, 28, 31, 34, 46]))
        expected = torch.cat((action, gyro, accel, q[MAPPING] - OFFSET, dq[MAPPING], quat_rotate_inverse(quat[None], torch.tensor([[0., 0., -1.]]))[0], command))
        out = np.empty(48, np.float32)
        native.native_frame(x, out)
        np.testing.assert_allclose(out, expected.numpy(), atol=5e-7, rtol=2e-6)

def test_motor_packet_matches_python_sdk(native):
    from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
    from unitree_sdk2py.utils.crc import CRC
    rng = np.random.default_rng(5)
    lower = np.array([-1.0472, -1.5708, -2.7227]*2 + [-1.0472, -.5236, -2.7227]*2, np.float32)
    upper = np.array([1.0472, 3.4907, -.83776]*2 + [1.0472, 4.5379, -.83776]*2, np.float32)
    for _ in range(100):
        action = rng.normal(size=12).astype(np.float32)*3
        q = np.empty(12, np.float32)
        q[MAPPING] = action*.25 + OFFSET.numpy()
        q = np.clip(q, lower, upper)
        msg = unitree_go_msg_dds__LowCmd_()
        msg.head = [0xfe, 0xef]
        msg.level_flag = 0xff
        for i in range(12):
            m = msg.motor_cmd[i]
            m.mode, m.q, m.kp, m.kd = 1, float(q[i]), 30., .5
        out = np.empty(12, np.float32)
        crc = native.native_packet(action, 30., .5, out)
        np.testing.assert_array_equal(out, q)
        assert crc == CRC().Crc(msg)

def test_posture_trajectory_parity(native):
    # Read the actual existing sequence implementation without constructing hardware.
    import ast
    source = (ROOT / 'env/environment.py').read_text()
    module = ast.parse(source)
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == 'Go2Environment')
    names = {'init_robot_motion_sequences', 'compute_standup_position', 'compute_laydown_position'}
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    cls.bases = []
    ns = {'torch': torch}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), '<existing posture>', 'exec'), ns)
    env = ns['Go2Environment']()
    env.device = 'cpu'
    env.init_robot_motion_sequences()
    start = np.arange(12, dtype=np.float32)*.1
    env.standup_start_pos = env.laydown_start_pos = torch.from_numpy(start)
    class Comm:
        def get_joint_state(self): return {'positions': torch.from_numpy(start)}
    env._robot_comm = Comm()
    for up in (0, 1):
        fn = env.compute_standup_position if up else env.compute_laydown_position
        for progress in np.linspace(0, 1, 301, dtype=np.float32):
            out = np.empty(12, np.float32)
            native.native_trajectory(start, up, float(progress), out)
            np.testing.assert_allclose(out, fn(float(progress)).numpy(), atol=1e-6, rtol=1e-6)
