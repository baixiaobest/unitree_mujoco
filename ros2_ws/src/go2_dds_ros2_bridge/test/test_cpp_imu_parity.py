"""Compare native clock/integration against the existing Python algorithms.

Compiles only the dependency-free C++ core; no DDS or robot required.
"""
from collections import deque
from pathlib import Path
import random
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from go2_dds_ros2_bridge.nodes import imu_bridge_node as imu
from go2_dds_ros2_bridge.learned_motion_integration import LearnedMotionIntegrator


@pytest.fixture(scope='module')
def native(tmp_path_factory):
    compiler = shutil.which('g++')
    if not compiler:
        pytest.skip('g++ required for C++ parity tests')
    package = Path(__file__).resolve().parents[2] / 'go2_imu_bridge_cpp'
    directory = tmp_path_factory.mktemp('native')
    source = directory / 'compare.cpp'
    source.write_text('''
#include "go2_imu_bridge_cpp/core.hpp"
#include <iostream>
#include <iomanip>
int main(){
 go2_imu::TickClock clock;go2_imu::MotionIntegrator motion;
 char mode;std::cout<<std::setprecision(17);
 while(std::cin>>mode){
  if(mode=='t'){uint32_t tick;int64_t receive;std::cin>>tick>>receive;
   std::cout<<clock.stamp(tick,receive)<<"\\n";
  }else if(mode=='m'){
   int64_t stamp;uint64_t seq;go2_imu::Vec v,w;
   std::cin>>stamp>>seq;for(auto& x:v)std::cin>>x;for(auto& x:w)std::cin>>x;
   std::cout<<motion.update(stamp,seq,v,w);
   for(auto x:motion.position)std::cout<<" "<<x;
   for(auto x:motion.orientation)std::cout<<" "<<x;std::cout<<"\\n";
  }
 }
}
''')
    executable = directory / 'compare'
    subprocess.run([compiler, '-std=c++17', '-O2', '-I'+str(package/'include'), str(source), '-o', str(executable)], check=True)
    return executable


@pytest.mark.parametrize('seed', range(5))
def test_timestamp_equivalence(native, seed):
    b = SimpleNamespace(_last_tick_raw=None, _tick_epoch=0, _offset_samples=deque(),
                        _last_offset_sample_ns=None, _last_offset_update_ns=None,
                        _cached_offset_ns=None, _last_stamp_ns=None,
                        _recent_tick_stamps={}, _pending_motion={},
                        _motion_integrator=Mock(), get_logger=Mock(return_value=Mock()))
    rng = random.Random(seed)
    receive = 10_000_000_000
    inputs, expected = [], []
    tick = (1 << 32) - 1000
    for i in range(12000):
        receive += rng.randint(500_000, 4_000_000)
        tick = (tick + 2) % (1 << 32)
        if i == 6000:
            tick = 10  # producer restart
        if i == 9000:
            receive -= 1_000_000_000  # host-clock rollback
        inputs.append(f't {tick} {receive}\n')
        expected.append(imu.DdsImuBridge._stamp_from_tick(b, tick, receive))
    actual = subprocess.run([str(native)], input=''.join(inputs), text=True, capture_output=True, check=True)
    assert list(map(int, actual.stdout.split())) == expected


def test_motion_equivalence(native):
    rng = random.Random(42)
    reference = LearnedMotionIntegrator()
    inputs, expected = [], []
    stamp = 0
    for i in range(2000):
        stamp += rng.choice([20_000_000, 20_000_000, 300_000_000, -10_000_000])
        v = tuple(rng.uniform(-1, 1) for _ in range(3))
        w = tuple(rng.uniform(-2, 2) for _ in range(3))
        inputs.append('m '+ ' '.join(map(str, (stamp, i, *v, *w)))+'\n')
        accepted = reference.update(stamp, i, v, w)
        expected.append((int(accepted), *reference.position, *reference.orientation))
    actual = subprocess.run([str(native)], input=''.join(inputs), text=True, capture_output=True, check=True)
    for line, values in zip(actual.stdout.splitlines(), expected):
        assert tuple(map(float, line.split())) == pytest.approx(values, abs=1e-11)
    assert len(actual.stdout.splitlines()) == len(expected)
