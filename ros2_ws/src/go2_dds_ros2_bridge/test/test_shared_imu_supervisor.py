import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
import time

from go2_dds_ros2_bridge.imu_bridge_supervisor import supervise, fingerprint


def test_fast_lio_backend_defaults_to_cpp():
    from launch import LaunchContext
    from go2_dds_ros2_bridge.fast_lio_launch import generate_launch_description

    for mode in ('odometry', 'mapping', 'localization'):
        args = generate_launch_description(mode).entities
        backend = next(arg for arg in args if getattr(arg, 'name', None) == 'backend')
        assert ''.join(part.perform(LaunchContext()) for part in backend.default_value) == 'cpp'


def wait_for(predicate):
    end = time.monotonic() + 6
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(.05)
    assert predicate()


def test_takeover_and_shutdown(tmp_path):
    directory = tmp_path / 'runtime'
    events = tmp_path / 'events'
    # Worker records starts and holds an exclusive test lock: overlap fails loudly.
    code = "import fcntl,os,time; f=open(%r,'a'); fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB); open(%r,'a').write(str(os.getpid())+'\\n'); time.sleep(60)" % (str(tmp_path/'worker'), str(events))
    command = [sys.executable, '-c', code]
    a = mp.Process(target=supervise, args=(command, 'same', directory))
    b = mp.Process(target=supervise, args=(command, 'same', directory))
    processes = [a,b]
    try:
        a.start()
        wait_for(events.exists)
        b.start()
        time.sleep(.5)
        assert len(events.read_text().splitlines()) == 1
        a.terminate(); a.join(7)
        wait_for(lambda: len(events.read_text().splitlines()) == 2)
        # Killing the owner triggers child parent-death protection.
        b.kill(); b.join(3)
        c = mp.Process(target=supervise, args=(command, 'same', directory))
        processes.append(c); c.start()
        wait_for(lambda: len(events.read_text().splitlines()) == 3)
        c.terminate(); c.join(7)
        assert not c.is_alive()
    finally:
        for process in processes:
            if process.pid and process.is_alive():
                process.terminate(); process.join(7)


def test_takeover_uses_new_owners_affinity(tmp_path):
    import pytest
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 2:
        pytest.skip('requires two available CPUs')
    directory = tmp_path / 'runtime'
    events = tmp_path / 'events'
    code = ("import os,time; "
            "open(%r,'a').write(','.join(map(str, sorted(os.sched_getaffinity(0))))+'\\n'); "
            "time.sleep(60)") % str(events)
    identity = fingerprint(['--run-mode', 'hardware'], 'cpp')
    a = mp.Process(target=supervise, args=(['taskset', '-c', str(cpus[0]), sys.executable, '-c', code], identity, directory))
    b = mp.Process(target=supervise, args=(['taskset', '-c', str(cpus[1]), sys.executable, '-c', code], identity, directory))
    try:
        a.start()
        wait_for(events.exists)
        b.start()
        time.sleep(.5)
        assert events.read_text().splitlines() == [str(cpus[0])]
        a.terminate(); a.join(7)
        wait_for(lambda: len(events.read_text().splitlines()) == 2)
        assert events.read_text().splitlines() == [str(cpus[0]), str(cpus[1])]
    finally:
        for process in (a, b):
            if process.pid and process.is_alive():
                process.terminate(); process.join(7)


def test_fingerprint_uses_contents(tmp_path):
    a=tmp_path/'a'; b=tmp_path/'b'
    a.write_text('same'); b.write_text('same')
    assert fingerprint(['--config-file', str(a)]) == fingerprint(['--config-file', str(b)])
    b.write_text('different')
    assert fingerprint(['--config-file', str(a)]) != fingerprint(['--config-file', str(b)])


def test_conflict_and_child_restart(tmp_path):
    directory = tmp_path/'runtime'
    events = tmp_path/'events'
    command = [sys.executable, '-c', "import os,time; open(%r,'a').write(str(os.getpid())+'\\n'); time.sleep(60)" % str(events)]
    a=mp.Process(target=supervise,args=(command,'first',directory))
    b=mp.Process(target=supervise,args=(command,'different',directory))
    try:
        a.start(); wait_for(events.exists)
        b.start(); b.join(3)
        assert b.exitcode != 0
        os.kill(int(events.read_text().strip()), signal.SIGKILL)
        wait_for(lambda: len(events.read_text().splitlines()) == 2)
    finally:
        for p in (a,b):
            if p.pid and p.is_alive():
                p.terminate(); p.join(7)


def test_affinity_validation():
    import pytest
    from go2_dds_ros2_bridge.shared_imu import affinity_prefix
    cpu=min(os.sched_getaffinity(0))
    assert affinity_prefix(str(cpu)) == 'taskset -c '+str(cpu)
    assert affinity_prefix('') is None
    for invalid in ('3-1', '1;exit', str(max(os.sched_getaffinity(0))+1)):
        with pytest.raises(ValueError):
            affinity_prefix(invalid)


def test_backend_is_part_of_shared_identity():
    assert fingerprint([], 'python') != fingerprint([], 'cpp')
    assert fingerprint([]) == fingerprint([], 'python')


def test_unknown_backend_rejected_before_launch():
    import pytest
    from go2_dds_ros2_bridge.shared_imu import shared_imu_node
    with pytest.raises(ValueError, match='backend'):
        shared_imu_node([], 'hardware', backend='invalid')


def test_backend_forwarded_to_supervisor(monkeypatch):
    import ament_index_python.packages
    import launch_ros.actions
    from go2_dds_ros2_bridge.shared_imu import shared_imu_node
    monkeypatch.setattr(ament_index_python.packages, 'get_package_share_directory', lambda _: '/shared')
    monkeypatch.setattr(launch_ros.actions, 'Node', lambda **kw: kw)
    for backend in ('python', 'cpp'):
        node = shared_imu_node(['--dds-domain-id', '1'], 'simulation', backend=backend)
        arguments = node['arguments']
        assert arguments[arguments.index('--backend')+1] == backend
        assert node['executable'] == 'imu_bridge_supervisor'
