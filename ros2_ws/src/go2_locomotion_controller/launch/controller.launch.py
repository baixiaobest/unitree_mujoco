from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
from pathlib import Path
import os
import re


def _affinity_prefix(value):
    if not value:
        return None
    if not re.fullmatch(r"[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*", value):
        raise ValueError("imu_cpu_affinity must be a CPU list such as 0-3 or 0,2-3")
    return f"taskset -c {value}"


MODEL_RELATIVE_PATH = Path("logs/rsl_rl/ObstacleAvoidance/Locomotion/locomotion_velocity_estimator_jit.pt")


def _default_model_path():
    if os.environ.get("GO2_LOCOMOTION_MODEL_PATH"):
        return os.environ["GO2_LOCOMOTION_MODEL_PATH"]
    share = Path(get_package_share_directory("go2_locomotion_controller")).resolve()
    for parent in share.parents:
        model = parent / MODEL_RELATIVE_PATH
        if model.is_file():
            return str(model)
    return str(Path.home() / ".local/share/go2_control/models" / MODEL_RELATIVE_PATH.name)


def _nodes(context):
    value = lambda name: LaunchConfiguration(name).perform(context)
    mode = value("run_mode")
    if mode not in ("hardware", "simulation"):
        raise ValueError("run_mode must be hardware or simulation")
    domain = value("dds_domain_id") or ("1" if mode == "simulation" else "0")
    interface = value("dds_interface") or os.environ.get("GO2_DDS_INTERFACE") or ("wlo1" if mode == "simulation" else "enp108s0")
    device = value("device") or ("cpu" if mode == "simulation" else "cuda")
    scene = value("sim_scene_path") or str(Path(get_package_share_directory("go2_locomotion_controller")) / "mujoco_go2/empty_scene.xml")
    parameters = {
        "run_mode": mode, "model_path": os.environ.get("GO2_LOCOMOTION_MODEL_PATH") or value("model_path") or _default_model_path(),
        "policy_mode": value("policy_mode"),
        "device": device, "rate": float(value("rate")), "kp": float(value("kp")),
        "kd": float(value("kd")), "dds_domain_id": int(domain), "dds_interface": interface,
        "logging": value("logging").lower() in ("true", "1", "yes"),
        "log_dir": value("log_dir"), "cpu_affinity": value("cpu_affinity"),
        "sim_scene_path": scene,
        "input_source": value("input_source"),
    }
    return [
        Node(package="go2_locomotion_controller", executable="controller", name="go2_locomotion_controller",
             output="screen", parameters=[parameters], sigterm_timeout="120", sigkill_timeout="130"),
        Node(package="go2_dds_ros2_bridge", executable="imu_bridge", name="go2_imu_bridge",
             output="screen", prefix=_affinity_prefix(value("imu_cpu_affinity")), arguments=["--run-mode", mode, "--dds-domain-id", domain,
                                          "--dds-interface", interface, "--ros-topic", "/imu/data_raw",
                                          "--joint-states-topic", "/joint_states",
                                          "--monitor-imu-topic", value("monitor_imu_topic"),
                                          "--monitor-imu-rate", value("monitor_imu_rate")]),
    ]


def generate_launch_description():
    args = {
        "run_mode": "hardware", "model_path": "", "policy_mode": "velocity_control",
        "device": "", "rate": "50", "kp": "30", "kd": "0.5",
        "dds_domain_id": "", "dds_interface": "", "logging": "false",
        "log_dir": str(Path.home() / ".local/share/go2_control/logs"),
        "cpu_affinity": "", "imu_cpu_affinity": "", "sim_scene_path": "",
        "input_source": "browser", "monitor_imu_topic": "/go2/monitor/imu", "monitor_imu_rate": "20",
    }
    return LaunchDescription([DeclareLaunchArgument(name, default_value=default)
                              for name, default in args.items()] + [OpaqueFunction(function=_nodes)])
