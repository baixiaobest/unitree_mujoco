"""Common IMU process configuration for locomotion and localization launches."""
import os
import re
from pathlib import Path


def affinity_prefix(value):
    if not value:
        return None
    if not re.fullmatch(r'[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*', value):
        raise ValueError('CPU affinity must be a list such as 0-3 or 0,2-3')
    cpus = set()
    for part in value.split(','):
        bounds = [int(v) for v in part.split('-')]
        if bounds[0] > bounds[-1]:
            raise ValueError('CPU affinity range is reversed')
        cpus.update(range(bounds[0], bounds[-1] + 1))
    if not cpus <= os.sched_getaffinity(0):
        raise ValueError('Requested CPUs are unavailable to this launch')
    return 'taskset -c ' + ','.join(str(cpu) for cpu in sorted(cpus))


def shared_imu_node(runtime_arguments, mode, config='', affinity='', topic='/imu/data_fastlio',
                    monitor_topic='/go2/monitor/imu', monitor_rate='20', backend='python'):
    if backend not in ('python', 'cpp'):
        raise ValueError('backend must be python or cpp')
    from ament_index_python.packages import get_package_share_directory
    from launch_ros.actions import Node
    share = Path(get_package_share_directory('go2_dds_ros2_bridge'))
    config = config or str(share / 'config' / ('imu_bridge.yaml' if mode == 'simulation' else 'imu_bridge_fastlio.yaml'))
    affinity_prefix(affinity)
    return Node(package='go2_dds_ros2_bridge', executable='imu_bridge_supervisor',
                name='go2_imu_supervisor', output='screen', arguments=[
                    '--backend', backend, '--affinity', affinity, '--', *runtime_arguments,
                    '--ros-topic', topic, '--raw-ros-topic', '/imu/data_raw',
                    '--frame-id', 'body', '--config-file', config,
                    '--joint-states-topic', '/joint_states',
                    '--monitor-imu-topic', monitor_topic, '--monitor-imu-rate', str(monitor_rate)])
