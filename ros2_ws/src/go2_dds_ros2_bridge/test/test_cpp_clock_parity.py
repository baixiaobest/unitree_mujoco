"""Native clock/cloud core compared with the existing Python implementation."""
from collections import deque
from pathlib import Path
import random
import shutil
import struct
import subprocess
import threading
from types import SimpleNamespace

import pytest
from sensor_msgs.msg import PointField
from go2_dds_ros2_bridge.nodes import clock_offset_bridge_node as py
from go2_dds_ros2_bridge.tf_utils import DEFAULT_LIDAR_TF_RPY_DEG


@pytest.fixture(scope='module')
def native(tmp_path_factory):
    if not shutil.which('g++'):
        pytest.skip('g++ required')
    package = Path(__file__).resolve().parents[2]/'go2_clock_offset_bridge_cpp'
    temp = tmp_path_factory.mktemp('clock_native')
    source = temp/'compare.cpp'
    source.write_text('''
#include "go2_clock_offset_bridge_cpp/core.hpp"
#include <iostream>
#include <iomanip>
#include <sstream>
int main(){
 using namespace go2_cloud;std::cout<<std::setprecision(17);char mode;Offset offset;
 while(std::cin>>mode){
  if(mode=='o'){int64_t remote,receive;double duration;std::cin>>remote>>receive>>duration;std::cout<<offset.update(remote,receive,duration)<<"\\n";}
  else {uint32_t w,h,row;bool big;double interval;std::string hex;std::cin>>w>>h>>row>>big>>interval>>hex;
   std::vector<uint8_t> bytes;for(size_t i=0;i<hex.size();i+=2)bytes.push_back(std::stoul(hex.substr(i,2),nullptr,16));
   Layout l;l.update({{"x",0,7,1},{"y",4,7,1},{"z",8,7,1},{"t",12,7,1},{"intensity",16,7,1}},20,big);
   View view(l,bytes,w,h,row);auto duration=scan_duration(view,interval);auto result=filter(view,Transform::from_degrees({-167.502,-8.016,-60.411}));
   std::cout<<(duration?*duration:-1)<<" "<<result.width<<" ";
   for(auto b:result.data)std::cout<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(b);
   std::cout<<std::dec<<"\\n";
  }
 }
}
''')
    executable = temp/'compare'
    subprocess.run(['g++', '-std=c++17', '-O2', '-ffp-contract=off', '-I'+str(package/'include'), str(source), '-o', str(executable)], check=True)
    return executable


def test_offset_quantile_equivalence(native):
    rng = random.Random(42)
    samples = deque()
    receive = 10_000_000_000
    inputs, expected = [], []
    for i in range(3000):
        remote = 1_000_000_000+i*65_000_000
        receive += rng.randint(50_000_000, 80_000_000)
        duration = rng.choice([0., .065, .064, .066])
        samples.append((receive, (receive-remote-round(duration*1e9))*1e-9))
        while samples and samples[0][0] < receive-5_000_000_000:
            samples.popleft()
        value = py.low_quantile(samples, .05)
        expected.append(max(0, remote+round(value*1e9)))
        inputs.append(f'o {remote} {receive} {duration}\n')
    output = subprocess.run([str(native)], input=''.join(inputs), text=True, capture_output=True, check=True)
    assert list(map(int, output.stdout.split())) == expected


@pytest.mark.parametrize('big', [False, True])
def test_random_cloud_byte_and_timing_equivalence(native, big):
    rng = random.Random(17)
    fields = [PointField(name=n, offset=i*4, datatype=7, count=1) for i, n in enumerate(['x','y','z','t','intensity'])]
    reference = SimpleNamespace(_tf_lock=threading.Lock(), _lidar_tf_rpy_deg=DEFAULT_LIDAR_TF_RPY_DEG)
    reference._compute_front_leg_mask = lambda p: py.Go2ClockOffsetBridge._compute_front_leg_mask(reference, p)
    inputs, expected = [], []
    for _ in range(100):
        width, height = rng.randint(2, 50), rng.randint(1, 3)
        padding = rng.randint(0, 8)
        payload = bytearray()
        for row in range(height):
            for column in range(width):
                xyz = [rng.uniform(-2, 2) for _ in range(3)]
                if rng.random() < .03:
                    xyz[0] = float('nan')
                t = (row*width+column)/(width*height-1)*.065
                payload.extend(struct.pack(('>' if big else '<')+'5f', *xyz, t, rng.random()))
            payload.extend(bytes([0xab])*padding)
        row_step = width*20+padding
        msg = SimpleNamespace(fields=fields, point_step=20, is_bigendian=big, width=width, height=height, row_step=row_step, data=payload)
        _, duration = py.point_time_range_sec(msg, .065)
        data, out_width, _ = py.Go2ClockOffsetBridge._filter_front_leg_points(reference, fields=fields, is_bigendian=big, point_step=20, row_step=row_step, width=width, height=height, data=bytes(payload))
        expected.append((duration, out_width, data))
        inputs.append(f'c {width} {height} {row_step} {int(big)} .065 {payload.hex()}\n')
    result = subprocess.run([str(native)], input=''.join(inputs), text=True, capture_output=True, check=True)
    assert len(result.stdout.splitlines()) == len(expected)
    for line, (duration, width, data) in zip(result.stdout.splitlines(), expected):
        parts = line.split()
        assert float(parts[0]) == pytest.approx(duration, abs=1e-12)
        assert int(parts[1]) == width
        assert bytes.fromhex(parts[2]) == data
