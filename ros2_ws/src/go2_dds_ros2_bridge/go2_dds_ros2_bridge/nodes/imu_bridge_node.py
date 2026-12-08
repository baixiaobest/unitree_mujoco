#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
import math
import os
from pathlib import Path
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass

import rclpy
from builtin_interfaces.msg import Time
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry

from go2_dds_ros2_bridge.dds_runtime import add_dds_runtime_arguments, resolve_runtime_arguments
from go2_dds_ros2_bridge.learned_motion_integration import LearnedMotionIntegrator

DEFAULT_DDS_IMU_TOPIC = "rt/lowstate"
DEFAULT_ROS_IMU_TOPIC = "/imu/data_raw"
DEFAULT_IMU_FRAME_ID = "imu_link"
DEFAULT_IMU_CONFIG_FILE = "imu_bridge.yaml"
JOINT_STATES_INTERVAL_NS = 33_333_333
# Unitree LowState motor_state indices, verified against the simulation bridge.
GO2_JOINT_NAMES = (
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
)
LOWSTATE_TICK_NS = 1_000_000
LOWSTATE_TICK_WRAPAROUND = 1 << 32
LOWSTATE_TICK_HALF_WRAPAROUND = LOWSTATE_TICK_WRAPAROUND // 2
CLOCK_OFFSET_WINDOW_NS = 5_000_000_000
CLOCK_OFFSET_QUANTILE = 0.05
CLOCK_OFFSET_SAMPLE_INTERVAL_NS = 10_000_000
CLOCK_OFFSET_UPDATE_INTERVAL_NS = 100_000_000
LEARNED_MOTION_DDS_TOPIC = "rt/learned_motion"
IMU_DEFAULT_VARIANCES = {
    "orientation": 0.05,
    "angular_velocity": 0.02,
    "linear_acceleration": 0.1,
}


@dataclass(frozen=True)
class BridgeConfig:
    dds_topic: str
    ros_topic: str
    frame_id: str
    dds_domain_id: int
    dds_interface: str
    orientation_variance: float
    angular_velocity_variance: float
    linear_acceleration_variance: float
    variance_source: str
    raw_ros_topic: str
    accelerometer_bias: tuple[float, float, float] | None
    accelerometer_scale: tuple[float, float, float] | None
    gyroscope_bias: tuple[float, float, float] | None
    gyroscope_scale: tuple[float, float, float] | None
    joint_states_topic: str = ""
    monitor_imu_topic: str = "/go2/monitor/imu"
    monitor_imu_rate: float = 20.0


def _import_yaml_module():
    try:
        import yaml
    except ModuleNotFoundError as error:
        raise SystemExit(
            "The ROS2 bridge runtime cannot import 'yaml'.\n"
            "Install python3-yaml into the same Python interpreter that runs ROS2."
        ) from error
    return yaml


def default_config_file() -> Path | None:
    try:
        from ament_index_python.packages import get_package_share_directory

        installed_config_file = Path(get_package_share_directory("go2_dds_ros2_bridge")) / "config" / DEFAULT_IMU_CONFIG_FILE
        if installed_config_file.is_file():
            return installed_config_file
    except Exception:
        pass

    source_config_file = Path(__file__).resolve().parents[2] / "config" / DEFAULT_IMU_CONFIG_FILE
    if source_config_file.is_file():
        return source_config_file
    return None


def load_imu_variances(config_file: Path | None) -> tuple[dict[str, float], str]:
    variances = dict(IMU_DEFAULT_VARIANCES)
    if config_file is None:
        raise SystemExit(
            "The IMU bridge requires a YAML config file. Pass --config-file or provide config/imu_bridge.yaml in the package."
        )

    yaml = _import_yaml_module()
    file_path = Path(config_file)
    loaded_data = yaml.safe_load(file_path.read_text())
    if loaded_data is None:
        return variances, str(file_path)

    section = loaded_data.get("variances", loaded_data) if isinstance(loaded_data, dict) else loaded_data
    if not isinstance(section, dict):
        raise SystemExit("IMU bridge YAML must contain a mapping of variance names to numeric values.")

    key_aliases = {
        "orientation": "orientation",
        "orientation_variance": "orientation",
        "angular_velocity": "angular_velocity",
        "angular_velocity_variance": "angular_velocity",
        "linear_acceleration": "linear_acceleration",
        "linear_acceleration_variance": "linear_acceleration",
    }
    for key, value in section.items():
        if not isinstance(key, str):
            raise SystemExit("IMU bridge YAML keys must be strings.")
        canonical_key = key_aliases.get(key)
        if canonical_key is None:
            valid_keys = ", ".join(sorted(key_aliases))
            raise SystemExit(f"Unsupported IMU bridge variance key '{key}'. Supported keys: {valid_keys}")
        if not isinstance(value, (int, float)):
            raise SystemExit(f"IMU bridge variance '{key}' must be numeric.")
        numeric_value = float(value)
        if not math.isfinite(numeric_value) or numeric_value < 0.0:
            raise SystemExit(f"IMU bridge variance '{key}' must be finite and non-negative.")
        variances[canonical_key] = numeric_value
    return variances, str(file_path)


def load_imu_calibration(config_file: Path) -> tuple[tuple[float, float, float], ...] | None:
    yaml = _import_yaml_module()
    loaded = yaml.safe_load(Path(config_file).read_text())
    if not isinstance(loaded, dict) or 'calibration' not in loaded:
        return None
    calibration = loaded['calibration']
    if not isinstance(calibration, dict) or calibration.get('frame_id') != 'body':
        raise SystemExit('IMU calibration must specify frame_id: body')

    def vector(section: dict, key: str, *, positive: bool = False) -> tuple[float, float, float]:
        values = section.get(key)
        if not isinstance(values, list) or len(values) != 3 or any(
            not isinstance(value, (int, float)) or isinstance(value, bool)
            or not math.isfinite(value) or (positive and value <= 0)
            for value in values
        ):
            raise SystemExit(f'IMU calibration {key} must contain three finite numbers'
                             + (' greater than zero' if positive else ''))
        return tuple(float(value) for value in values)

    try:
        accelerometer = calibration['accelerometer']
        gyroscope = calibration['gyroscope']
        if not isinstance(accelerometer, dict) or not isinstance(gyroscope, dict):
            raise KeyError('accelerometer or gyroscope')
    except KeyError as error:
        raise SystemExit(f'Incomplete IMU calibration: {error}') from error
    return (vector(accelerometer, 'bias_m_s2'), vector(accelerometer, 'scale', positive=True),
            vector(gyroscope, 'bias_rad_s'), vector(gyroscope, 'scale', positive=True))


def calibrate_vector(values, bias, scale) -> tuple[float, float, float]:
    return tuple((value - offset) * gain for value, offset, gain in zip(values, bias, scale))


def scale_covariance(covariance: list[float], scale) -> list[float]:
    if covariance[0] < 0:
        return list(covariance)
    return [covariance[3 * row + col] * scale[row] * scale[col]
            for row in range(3) for col in range(3)]


def import_raw_dds_dependencies():
    try:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_ as DdsLowState
    except ModuleNotFoundError as error:
        if error.name == "cyclonedds":
            raise SystemExit(
                "The ROS2 bridge runtime cannot import 'cyclonedds'.\n"
                "Install cyclonedds into the same Python interpreter that runs ROS2.\n"
                "For ROS Humble on this machine that is typically /usr/bin/python3 (Python 3.10).\n"
                "The Unitree conda environment has cyclonedds for Python 3.12, which is not import-compatible\n"
                "with the ROS Humble Python runtime."
            ) from error
        raise SystemExit(
            "The ROS2 bridge runtime cannot import unitree_sdk2py.\n"
            "Install unitree_sdk2py into the same Python interpreter that runs ROS2, or extend PYTHONPATH\n"
            "to point at a compatible installation built for the same Python version."
        ) from error

    return ChannelFactoryInitialize, ChannelSubscriber, DdsLowState


def parse_args() -> BridgeConfig:
    parser = argparse.ArgumentParser(
        description="Bridge Unitree raw DDS LowState IMU data to a ROS2 sensor_msgs/Imu topic."
    )
    add_dds_runtime_arguments(parser)
    parser.add_argument(
        "--dds-topic",
        type=str,
        default=DEFAULT_DDS_IMU_TOPIC,
        help="Raw DDS lowstate topic to subscribe to.",
    )
    parser.add_argument(
        "--ros-topic",
        type=str,
        default=DEFAULT_ROS_IMU_TOPIC,
        help="ROS2 IMU topic to publish.",
    )
    parser.add_argument(
        "--joint-states-topic",
        default="",
        help="Publish the 12 Go2 motor joints on this ROS2 topic when set.",
    )
    parser.add_argument("--monitor-imu-topic", default="/go2/monitor/imu", help="Downsampled calibrated IMU topic; empty disables it.")
    parser.add_argument("--monitor-imu-rate", type=float, default=20.0, help="Monitor IMU maximum rate in Hz.")
    parser.add_argument('--raw-ros-topic', default='',
                        help='Optional second ROS2 topic carrying the uncalibrated IMU sample.')
    parser.add_argument(
        "--frame-id",
        type=str,
        default=DEFAULT_IMU_FRAME_ID,
        help="frame_id used for the published IMU message.",
    )
    parser.add_argument(
        "--config-file",
        type=Path,
        default=default_config_file(),
        help="YAML file containing IMU bridge variances.",
    )
    non_ros_args = rclpy.utilities.remove_ros_args(args=sys.argv)[1:]
    args = parser.parse_args(non_ros_args)
    runtime_profile = resolve_runtime_arguments(args)
    configured_variances, variance_source = load_imu_variances(args.config_file)
    calibration = load_imu_calibration(args.config_file)
    if args.raw_ros_topic and args.raw_ros_topic == args.ros_topic:
        raise SystemExit('Raw and calibrated IMU topics must be distinct')
    if not math.isfinite(args.monitor_imu_rate) or args.monitor_imu_rate <= 0:
        raise SystemExit("Monitor IMU rate must be finite and positive")
    if args.monitor_imu_topic and args.monitor_imu_topic in (args.ros_topic, args.raw_ros_topic):
        raise SystemExit("Monitor IMU topic must differ from other IMU topics")
    if calibration is not None and args.frame_id != 'body':
        raise SystemExit('Go2 body IMU calibration requires --frame-id body')

    orientation_variance = configured_variances["orientation"]
    angular_velocity_variance = configured_variances["angular_velocity"]
    linear_acceleration_variance = configured_variances["linear_acceleration"]

    return BridgeConfig(
        dds_topic=args.dds_topic,
        ros_topic=args.ros_topic,
        frame_id=args.frame_id,
        dds_domain_id=runtime_profile.domain_id,
        dds_interface=runtime_profile.interface,
        orientation_variance=max(orientation_variance, 0.0),
        angular_velocity_variance=max(angular_velocity_variance, 0.0),
        linear_acceleration_variance=max(linear_acceleration_variance, 0.0),
        variance_source=variance_source,
        raw_ros_topic=args.raw_ros_topic,
        accelerometer_bias=calibration[0] if calibration else None,
        accelerometer_scale=calibration[1] if calibration else None,
        gyroscope_bias=calibration[2] if calibration else None,
        gyroscope_scale=calibration[3] if calibration else None,
        joint_states_topic=args.joint_states_topic,
        monitor_imu_topic=args.monitor_imu_topic,
        monitor_imu_rate=args.monitor_imu_rate,
    )


def diagonal_covariance(variance: float) -> list[float]:
    covariance = [0.0] * 9
    covariance[0] = variance
    covariance[4] = variance
    covariance[8] = variance
    return covariance


def stamp_from_ns(stamp_ns: int) -> Time:
    stamp = Time()
    stamp.sec = int(stamp_ns // 1_000_000_000)
    stamp.nanosec = int(stamp_ns % 1_000_000_000)
    return stamp


def joint_state_from_lowstate(msg, stamp_ns: int) -> JointState | None:
    motors = getattr(msg, "motor_state", ())
    if len(motors) < len(GO2_JOINT_NAMES):
        return None
    motors = motors[:len(GO2_JOINT_NAMES)]
    positions = [float(motor.q) for motor in motors]
    if not all(math.isfinite(position) for position in positions):
        return None
    result = JointState()
    result.header.stamp = stamp_from_ns(stamp_ns)
    result.name = list(GO2_JOINT_NAMES)
    result.position = positions
    velocities = [float(motor.dq) for motor in motors]
    if all(math.isfinite(velocity) for velocity in velocities):
        result.velocity = velocities
    efforts = [float(motor.tau_est) for motor in motors]
    if all(math.isfinite(effort) for effort in efforts):
        result.effort = efforts
    return result


def low_quantile(values: deque[tuple[int, int]]) -> int:
    ordered = sorted(offset_ns for _, offset_ns in values)
    index = min(int(math.floor((len(ordered) - 1) * CLOCK_OFFSET_QUANTILE)), len(ordered) - 1)
    return ordered[index]


class BridgeProfiler:
    """Aggregate elapsed wall time; caller serializes access with the bridge lock."""
    def __init__(self, logger, interval=5.0):
        self.logger = logger
        self.interval = interval
        self.started = time.perf_counter()
        self.samples = {}

    def record(self, name, elapsed):
        count, total, maximum = self.samples.get(name, (0, 0.0, 0.0))
        self.samples[name] = (count + 1, total + elapsed, max(maximum, elapsed))

    def report(self):
        now = time.perf_counter()
        duration = now - self.started
        if duration < self.interval:
            return
        parts = [f"{name}: {count / duration:.1f}Hz avg={total / count * 1000:.3f}ms max={maximum * 1000:.3f}ms" for name, (count, total, maximum) in sorted(self.samples.items())]
        self.logger.info("IMU_PROFILE window=%.2fs %s" % (duration, " | ".join(parts)))
        self.samples.clear()
        self.started = now


class DdsImuBridge(Node):
    def __init__(self, config: BridgeConfig, channel_subscriber_cls, dds_lowstate_type) -> None:
        super().__init__("go2_imu_bridge")
        self._config = config
        self._profiler = BridgeProfiler(self.get_logger()) if os.environ.get("GO2_IMU_PROFILE") == "1" else None
        self._publisher = self.create_publisher(Imu, self._config.ros_topic, 10)
        self._monitor_publisher = (self.create_publisher(Imu, self._config.monitor_imu_topic, 10)
                                   if self._config.monitor_imu_topic else None)
        self._monitor_interval = 1.0 / self._config.monitor_imu_rate
        self._last_monitor_publish = None
        self._raw_publisher = (self.create_publisher(Imu, self._config.raw_ros_topic, 10)
                               if self._config.raw_ros_topic else None)
        self._joint_publisher = (self.create_publisher(JointState, self._config.joint_states_topic, 10)
                                 if self._config.joint_states_topic else None)
        self._last_joint_stamp_ns: int | None = None
        self._orientation_covariance = diagonal_covariance(self._config.orientation_variance)
        self._angular_velocity_covariance = diagonal_covariance(self._config.angular_velocity_variance)
        self._linear_acceleration_covariance = diagonal_covariance(self._config.linear_acceleration_variance)
        self._last_tick_raw: int | None = None
        self._tick_epoch = 0
        self._offset_samples: deque[tuple[int, int]] = deque()
        self._last_offset_sample_ns = None
        self._last_offset_update_ns = None
        self._cached_offset_ns = None
        self._last_stamp_ns: int | None = None
        self._motion_lock = threading.RLock()
        self._recent_tick_stamps: dict[int, int] = {}
        self._pending_motion: dict[int, list[tuple[object, int]]] = {}
        self._motion_integrator = LearnedMotionIntegrator()
        self._velocity_publisher = self.create_publisher(TwistStamped, "/estimated_velocity", 10)
        self._odom_publisher = self.create_publisher(Odometry, "/odom", 10)

        self._dds_subscriber = channel_subscriber_cls(self._config.dds_topic, dds_lowstate_type)
        self._dds_subscriber.Init(self._dds_lowstate_handler, 10)
        from go2_dds_ros2_bridge.learned_motion_dds import LearnedMotion
        self._motion_subscriber = channel_subscriber_cls(LEARNED_MOTION_DDS_TOPIC, LearnedMotion)
        self._motion_subscriber.Init(self._dds_motion_handler, 10)

        ros_domain_id = os.environ.get("ROS_DOMAIN_ID", "<unset>")
        self.get_logger().info(
            "Bridging raw DDS lowstate '%s' (domain=%d, interface=%s) to ROS2 topic '%s' as frame '%s' (ROS_DOMAIN_ID=%s). "
            "IMU timestamps use the LowState.tick millisecond clock and a rolling low-delay host-clock map. Variances source: %s. Calibration: %s. Raw topic: %s."
            % (
                self._config.dds_topic,
                self._config.dds_domain_id,
                self._config.dds_interface,
                self._config.ros_topic,
                self._config.frame_id,
                ros_domain_id,
                self._config.variance_source,
                'enabled' if self._config.accelerometer_bias is not None else 'disabled',
                self._config.raw_ros_topic or '<disabled>',
            )
        )

    def _dds_lowstate_handler(self, msg) -> None:
        try:
            started = time.perf_counter() if self._profiler else 0.0
            with self._motion_lock:
                acquired = time.perf_counter() if self._profiler else 0.0
                if rclpy.ok():
                    self._handle_lowstate(msg)
                if self._profiler:
                    ended = time.perf_counter()
                    self._profiler.record("lowstate_lock_wait", acquired - started)
                    self._profiler.record("lowstate_total", ended - started)
                    self._profiler.report()
        except Exception:
            if rclpy.ok():
                raise

    def _handle_lowstate(self, msg) -> None:
        receive_time_ns = self.get_clock().now().nanoseconds
        prof_start = time.perf_counter() if self._profiler else 0.0
        stamp_ns = self._stamp_from_tick(int(msg.tick), receive_time_ns)
        if self._profiler:
            self._profiler.record("timestamp", time.perf_counter() - prof_start)
        tick = int(msg.tick) & (LOWSTATE_TICK_WRAPAROUND - 1)
        self._recent_tick_stamps[tick] = stamp_ns
        if len(self._recent_tick_stamps) > 1024:
            self._recent_tick_stamps.pop(next(iter(self._recent_tick_stamps)))
        for pending_msg, _ in self._pending_motion.pop(tick, []):
            self._publish_motion(pending_msg, stamp_ns)
        for old_tick, entries in list(self._pending_motion.items()):
            if receive_time_ns - entries[-1][1] > 200_000_000:
                del self._pending_motion[old_tick]
        if self._joint_publisher is not None and (
            self._last_joint_stamp_ns is None
            or stamp_ns - self._last_joint_stamp_ns >= JOINT_STATES_INTERVAL_NS
            or stamp_ns < self._last_joint_stamp_ns
        ):
            joint_start = time.perf_counter() if self._profiler else 0.0
            joint_state = joint_state_from_lowstate(msg, stamp_ns)
            if joint_state is not None:
                self._joint_publisher.publish(joint_state)
                self._last_joint_stamp_ns = stamp_ns
            if self._profiler:
                self._profiler.record("joint_publish", time.perf_counter() - joint_start)

        convert_start = time.perf_counter() if self._profiler else 0.0
        imu_state = msg.imu_state
        quaternion = [float(value) for value in imu_state.quaternion]
        gyroscope = [float(value) for value in imu_state.gyroscope]
        accelerometer = [float(value) for value in imu_state.accelerometer]

        if not self._is_finite_vector(quaternion) or not self._is_finite_vector(gyroscope) or not self._is_finite_vector(accelerometer):
            return

        normalized_quaternion = self._normalize_quaternion(quaternion)
        if normalized_quaternion is None:
            return

        ros_msg = Imu()
        ros_msg.header.stamp = stamp_from_ns(stamp_ns)
        ros_msg.header.frame_id = self._config.frame_id
        ros_msg.orientation.w = normalized_quaternion[0]
        ros_msg.orientation.x = normalized_quaternion[1]
        ros_msg.orientation.y = normalized_quaternion[2]
        ros_msg.orientation.z = normalized_quaternion[3]
        ros_msg.orientation_covariance = list(self._orientation_covariance)

        ros_msg.angular_velocity.x = gyroscope[0]
        ros_msg.angular_velocity.y = gyroscope[1]
        ros_msg.angular_velocity.z = gyroscope[2]
        ros_msg.angular_velocity_covariance = list(self._angular_velocity_covariance)

        ros_msg.linear_acceleration.x = accelerometer[0]
        ros_msg.linear_acceleration.y = accelerometer[1]
        ros_msg.linear_acceleration.z = accelerometer[2]
        ros_msg.linear_acceleration_covariance = list(self._linear_acceleration_covariance)

        if self._raw_publisher is not None:
            self._raw_publisher.publish(ros_msg)
        if self._config.accelerometer_bias is not None:
            corrected = copy.deepcopy(ros_msg)
            corrected_gyro = calibrate_vector(gyroscope, self._config.gyroscope_bias,
                                              self._config.gyroscope_scale)
            corrected_acc = calibrate_vector(accelerometer, self._config.accelerometer_bias,
                                             self._config.accelerometer_scale)
            corrected.angular_velocity.x, corrected.angular_velocity.y, corrected.angular_velocity.z = corrected_gyro
            corrected.linear_acceleration.x, corrected.linear_acceleration.y, corrected.linear_acceleration.z = corrected_acc
            corrected.angular_velocity_covariance = scale_covariance(
                ros_msg.angular_velocity_covariance, self._config.gyroscope_scale)
            corrected.linear_acceleration_covariance = scale_covariance(
                ros_msg.linear_acceleration_covariance, self._config.accelerometer_scale)
            ros_msg = corrected
        if self._profiler:
            self._profiler.record("imu_convert", time.perf_counter() - convert_start)
            publish_start = time.perf_counter()
        self._publisher.publish(ros_msg)
        if self._profiler:
            self._profiler.record("imu_publish", time.perf_counter() - publish_start)
        self._publish_monitor_imu(ros_msg)

    def _publish_monitor_imu(self, msg) -> None:
        if self._monitor_publisher is None:
            return
        now = time.monotonic()
        if self._last_monitor_publish is None or now - self._last_monitor_publish >= self._monitor_interval:
            self._monitor_publisher.publish(msg)
            self._last_monitor_publish = now

    def _dds_motion_handler(self, msg) -> None:
        try:
            with self._motion_lock:
                if not rclpy.ok():
                    return
                tick = int(msg.tick) & (LOWSTATE_TICK_WRAPAROUND - 1)
                stamp_ns = self._recent_tick_stamps.get(tick)
                if stamp_ns is None:
                    self._pending_motion.setdefault(tick, []).append((msg, self.get_clock().now().nanoseconds))
                    return
                self._publish_motion(msg, stamp_ns)
        except Exception:
            if rclpy.ok():
                raise

    def _publish_motion(self, msg, stamp_ns: int) -> None:
        motion_start = time.perf_counter() if self._profiler else 0.0
        linear = (float(msg.linear_x), float(msg.linear_y), float(msg.linear_z))
        angular = (float(msg.angular_x), float(msg.angular_y), float(msg.angular_z))
        if not self._motion_integrator.update(stamp_ns, int(msg.sequence), linear, angular):
            return
        stamp = stamp_from_ns(stamp_ns)
        velocity = TwistStamped()
        velocity.header.stamp = stamp
        velocity.header.frame_id = "base_link"
        velocity.twist.linear.x, velocity.twist.linear.y, velocity.twist.linear.z = linear
        velocity.twist.angular.x, velocity.twist.angular.y, velocity.twist.angular.z = angular
        self._velocity_publisher.publish(velocity)

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_link"
        odom.pose.pose.position.x, odom.pose.pose.position.y, odom.pose.pose.position.z = self._motion_integrator.position
        q = self._motion_integrator.orientation
        odom.pose.pose.orientation.w, odom.pose.pose.orientation.x, odom.pose.pose.orientation.y, odom.pose.pose.orientation.z = q
        odom.twist.twist.linear.x, odom.twist.twist.linear.y, odom.twist.twist.linear.z = linear
        odom.twist.twist.angular.x, odom.twist.twist.angular.y, odom.twist.twist.angular.z = angular
        self._odom_publisher.publish(odom)
        if self._profiler:
            self._profiler.record("motion_publish", time.perf_counter() - motion_start)

    @staticmethod
    def _is_finite_vector(values: list[float]) -> bool:
        return all(math.isfinite(value) for value in values)

    @staticmethod
    def _normalize_quaternion(values: list[float]) -> tuple[float, float, float, float] | None:
        norm = math.sqrt(sum(value * value for value in values))
        if norm <= 1e-9:
            return None
        return (
            values[0] / norm,
            values[1] / norm,
            values[2] / norm,
            values[3] / norm,
        )

    def _stamp_from_tick(self, tick_raw: int, receive_time_ns: int) -> int:
        """Map the Unitree millisecond tick to host time without callback jitter.

        DDS callback timing is observably bursty, so it must not define sample
        times. The receive time is only used to maintain a slowly moving clock
        offset. LowState.tick wraps as an unsigned 32-bit millisecond counter.
        """
        tick_raw &= LOWSTATE_TICK_WRAPAROUND - 1
        last_tick_raw = self._last_tick_raw
        if last_tick_raw is not None and tick_raw < last_tick_raw:
            if last_tick_raw - tick_raw > LOWSTATE_TICK_HALF_WRAPAROUND:
                self._tick_epoch += LOWSTATE_TICK_WRAPAROUND
            else:
                # A small backward jump indicates a producer restart, not a
                # 49-day counter wrap. Re-anchor the new clock epoch safely.
                self._tick_epoch = 0
                self._offset_samples.clear()
                self._last_offset_sample_ns = None
                self._last_offset_update_ns = None
                self._cached_offset_ns = None
                self._recent_tick_stamps.clear()
                self._pending_motion.clear()
                self._motion_integrator.reset_time_reference()
                self.get_logger().warning("LowState.tick moved backwards; re-anchoring the IMU clock map.")

        self._last_tick_raw = tick_raw
        tick_ns = (self._tick_epoch + tick_raw) * LOWSTATE_TICK_NS
        # A host-clock rollback invalidates the arrival-time estimation window.
        if self._last_offset_sample_ns is not None and receive_time_ns < self._last_offset_sample_ns:
            self._offset_samples.clear()
            self._last_offset_sample_ns = None
            self._last_offset_update_ns = None
            self._cached_offset_ns = None
        if self._last_offset_sample_ns is None or receive_time_ns - self._last_offset_sample_ns >= CLOCK_OFFSET_SAMPLE_INTERVAL_NS:
            self._offset_samples.append((receive_time_ns, receive_time_ns - tick_ns))
            self._last_offset_sample_ns = receive_time_ns
        oldest_allowed_ns = receive_time_ns - CLOCK_OFFSET_WINDOW_NS
        while self._offset_samples and self._offset_samples[0][0] < oldest_allowed_ns:
            self._offset_samples.popleft()
        if self._cached_offset_ns is None or receive_time_ns - self._last_offset_update_ns >= CLOCK_OFFSET_UPDATE_INTERVAL_NS:
            self._cached_offset_ns = low_quantile(self._offset_samples)
            self._last_offset_update_ns = receive_time_ns
        stamp_ns = tick_ns + self._cached_offset_ns
        # Preserve monotonic ROS timestamps even if a source delivers an old
        # sample after a newer one.
        if self._last_stamp_ns is not None and stamp_ns < self._last_stamp_ns:
            stamp_ns = self._last_stamp_ns
        self._last_stamp_ns = stamp_ns
        return stamp_ns

def main() -> None:
    config = parse_args()
    ChannelFactoryInitialize, channel_subscriber_cls, dds_lowstate_type = import_raw_dds_dependencies()
    ChannelFactoryInitialize(config.dds_domain_id, config.dds_interface)
    rclpy.init(args=None)

    node = DdsImuBridge(config, channel_subscriber_cls, dds_lowstate_type)
    node.get_logger().warning("Python IMU backend is deprecated; learned motion retains its legacy raw DDS interface. Use backend:=cpp.")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._dds_subscriber.Close()
        node._motion_subscriber.Close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
