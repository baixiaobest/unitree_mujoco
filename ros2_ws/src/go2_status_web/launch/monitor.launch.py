from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import re


def _node(context):
    affinity = LaunchConfiguration("cpu_affinity").perform(context)
    if affinity and not re.fullmatch(r"[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*", affinity):
        raise ValueError("cpu_affinity must be a CPU list such as 0-3 or 0,2-3")
    prefix = f"taskset -c {affinity}" if affinity else None
    # The aggregator does the high-rate fan-in in C++; the Python server only
    # sees one 10 Hz aggregate topic.
    return [
        Node(package="go2_status_web", executable="monitor_aggregator_cpp",
             name="monitor_aggregator", output="screen", prefix=prefix),
        Node(package="go2_status_web", executable="server", output="screen", prefix=prefix),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("cpu_affinity", default_value=""),
        OpaqueFunction(function=_node),
    ])
