#!/usr/bin/env python3
"""Host-local IMU ownership. Does not import ROS or DDS into the supervisor."""
import argparse
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


def fingerprint(arguments, affinity, backend="python"):
    args = list(arguments)
    if '--config-file' in args:
        i = args.index('--config-file') + 1
        args[i] = hashlib.sha256(Path(args[i]).read_bytes()).hexdigest()
    return json.dumps([args, affinity, backend], sort_keys=True)


def supervise(command, identity, directory):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077:
        raise RuntimeError('IMU runtime directory must be private and owned by this user')
    stopped = False
    def stop(*_):
        nonlocal stopped
        stopped = True
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)
    with open(directory / 'guard', 'a+') as guard, open(directory / 'owner', 'a+') as owner:
        active = False
        waiting_logged = False
        while not stopped:
            fcntl.flock(guard, fcntl.LOCK_EX)
            try:
                try:
                    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    active = True
                    owner.seek(0)
                    owner.truncate()
                    owner.write(identity)
                    owner.flush()
                except BlockingIOError:
                    owner.seek(0)
                    if owner.read() != identity:
                        raise RuntimeError('Shared IMU configuration conflict: use matching DDS, topics, calibration, affinity and backend')
            finally:
                fcntl.flock(guard, fcntl.LOCK_UN)
            if active:
                break
            if not waiting_logged:
                print('Shared IMU bridge already active; waiting for ownership', flush=True)
                waiting_logged = True
            time.sleep(.2)
        if not active:
            return
        parent = os.getpid()
        def child_setup():
            # The inherited owner descriptor blocks takeover until the child exits.
            if ctypes.CDLL(None).prctl(1, signal.SIGKILL) != 0:
                os._exit(127)
            if os.getppid() != parent:
                os._exit(127)
        while not stopped:
            print('Shared IMU bridge starting (timestamp and odometry integration reset)', flush=True)
            child = subprocess.Popen(command, pass_fds=(owner.fileno(),), preexec_fn=child_setup,
                                     start_new_session=True)
            try:
                while not stopped and child.poll() is None:
                    time.sleep(.2)
            finally:
                if child.poll() is None:
                    child.send_signal(signal.SIGINT)
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        child.kill()
                child.wait()
            if not stopped:
                print('Shared IMU bridge exited; restarting in one second', flush=True)
                for _ in range(5):
                    if stopped:
                        break
                    time.sleep(.2)


def main():
    # launch_ros appends ROS remappings; they apply to the worker, not this process.
    parser = argparse.ArgumentParser()
    parser.add_argument('--affinity', default='')
    parser.add_argument('--backend', choices=('python', 'cpp'), default='python')
    options, rest = parser.parse_known_args()
    arguments = rest[1:] if rest and rest[0] == '--' else rest
    if '--ros-args' in arguments:
        arguments = arguments[:arguments.index('--ros-args')]
    from ament_index_python.packages import get_package_prefix
    from go2_dds_ros2_bridge.shared_imu import affinity_prefix
    prefix = affinity_prefix(options.affinity)
    package = 'go2_dds_ros2_bridge'
    executable_name = 'imu_bridge_cpp' if options.backend == 'cpp' else 'imu_bridge'
    executable = Path(get_package_prefix(package)) / 'lib' / package / executable_name
    if not executable.is_file():
        raise RuntimeError('IMU backend executable is missing: %s; build %s first' % (executable, package))
    command = ([*prefix.split()] if prefix else []) + [str(executable), *arguments]
    domain = int(os.environ.get('ROS_DOMAIN_ID', '0'))
    directory = Path(tempfile.gettempdir()) / ('go2-imu-%s-%s' % (os.getuid(), domain))
    if options.backend == 'python':
        print('WARNING: Python IMU backend is deprecated; use backend:=cpp. It retains legacy DDS learned-motion input.', flush=True)
    supervise(command, fingerprint(arguments, prefix, options.backend), directory)


if __name__ == '__main__':
    main()
