from __future__ import annotations

from env.environment import Go2Environment
from mdp.observation_manager import ObservationManager, ObservationConfig, ObsItem
from mdp.observations import *
from mdp.command_manager import CommandManager, CommandManagerConfig
from mdp.commands import (
    GameControllerPose2dCommand,
    GameControllerPose2dCommandConfig,
    GameControllerVelocityCommand,
    GameControllerVelocityCommandConfig,
    GameControllerPolicyHybridVelocityCommand,
    GameControllerPolicyHybridVelocityCommandConfig,
    WasdKeyboardCommand,
    WasdKeyboardCommandConfig,
)
from time import perf_counter, sleep, time, thread_time
import threading
import torch
import math
from utils.odometry_publisher import EstimatedOdometryPublisher, AsyncEstimatedOdometryPublisher
from utils.velocity_estimates import split_velocity_estimate
from utils.policy_outputs import outputs_to_cpu
from utils.robot_posture import RobotPostureState, TOPIC_ROBOT_POSTURE
from utils.robot_logger import RobotLogger  # Import the logger
from utils.locomotion_mode import TOPIC_CONTROLLER_COMMAND_DEBUG
from utils.status_monitor_commands import TOPIC_STATUS_MONITOR_COMMAND, decode_status_monitor_command
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import (
    geometry_msgs_msg_dds__TwistStamped_ as TwistStamped_default,
    unitree_go_msg_dds__UwbSwitch_ as UwbSwitch_default,
)
from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import TwistStamped_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import UwbSwitch_, WirelessController_

class GO2HardwareEnvironment(Go2Environment):
    POSITION_CONTROL_POLICY_LAYOUT = "position_control_policy"
    VELOCITY_CONTROL_POLICY_LAYOUT = "velocity_control_policy"
    REMOTE_COMMAND_MAX_LINEAR_SPEED = 0.15
    REMOTE_COMMAND_MAX_ANGULAR_SPEED = 0.35
    ROBOT_POSTURE_PUBLISH_PERIOD_SEC = 0.1

    @property
    def last_policy_output(self):
        return self._last_policy_output
    
    def __init__(self, robot_comm, model_path, device="cpu", up_down_test=False, rate=200, kp=25.0, kd=0.5,
                 log_dir="logs", log_frequency=10, enable_logging=True, policy_mode="position_control",
                 runtime_mode="hardware", debug_print=False, browser_gamepad_source=None):
        self.model_device = torch.device(device)
        super().__init__(robot_comm, "cpu", kp=kp, kd=kd)
        self.browser_gamepad_source = browser_gamepad_source

        self.model_path = model_path
        self.up_down_test = up_down_test
        self.rate = rate
        self.policy_mode = policy_mode
        self.runtime_mode = runtime_mode
        self.debug_print = debug_print
        self.inference_test = False
        self.inference_ms = 0.0
        self._stand_handoff = None
        self.rollover_latched = False
        self.robot_initialized = False
        self._rate_window_start_time = time()
        self._rate_window_step_count = 0
        self._validate_policy_mode()
        self.policy_observation_layout = (
            self.VELOCITY_CONTROL_POLICY_LAYOUT
            if self.policy_mode == "velocity_control"
            else self.POSITION_CONTROL_POLICY_LAYOUT
        )
        self.command_observation_name = (
            "velocity_commands" if self.policy_mode == "velocity_control" else "pose_commands"
        )

        self.policy = torch.jit.load(self.model_path, map_location=self.model_device)
        self.policy_history_length = int(self.policy.horizon)
        print(f"Loaded JIT horizon from model: {self.policy_history_length}")

        # Initialize high-level services only
        self._init_unitree_services()

        # Observation manager and other components
        self._init_observation_manager()
        self._init_command_manager()

        self.num_joints = 12
        self.desired_positions = [0.0] * self.num_joints
        self._last_policy_output = torch.zeros(self.num_joints, dtype=torch.float32, device=self.device)
        self._last_estimated_base_lin_vel = None
        self._last_estimated_base_ang_vel = None
        self._pending_remote_command = None
        self._posture_motion_step_callback = None
        self._control_session_initialized = False
        self._robot_posture_state = RobotPostureState.LAID_DOWN
        self._last_robot_posture_publish_time = 0.0
        self._estimated_odometry_publisher = (
            EstimatedOdometryPublisher(device=self.device) if self.policy_mode == "velocity_control" else None
        )

        self.robot_posture_publisher: ChannelPublisher = ChannelPublisher(TOPIC_ROBOT_POSTURE, UwbSwitch_)
        self.robot_posture_publisher.Init()
        self._set_robot_posture_state(
            RobotPostureState.STANDING if self.is_standing else RobotPostureState.LAID_DOWN,
            force_publish=True,
        )

        self.status_monitor_command_subscriber: ChannelSubscriber = ChannelSubscriber(
            TOPIC_STATUS_MONITOR_COMMAND, WirelessController_
        )
        self.status_monitor_command_subscriber.Init(self._status_monitor_command_handler, 10)
        self.controller_command_debug_publisher: ChannelPublisher = ChannelPublisher(
            TOPIC_CONTROLLER_COMMAND_DEBUG, TwistStamped_
        )
        self.controller_command_debug_publisher.Init()

        # Initialize logger if enabled
        self.enable_logging = enable_logging
        if enable_logging:
            self.logger = RobotLogger(
                log_dir=log_dir,
                log_frequency=log_frequency,
                metadata={
                    "policy_mode": self.policy_mode,
                    "runtime_mode": self.runtime_mode,
                    "policy_observation_layout": self.policy_observation_layout,
                    "command_observation_name": self.command_observation_name,
                },
            )
        else:
            self.logger = None

        self.init_time = time()

    def _status_monitor_command_handler(self, msg: WirelessController_) -> None:
        """Handle stand-up / lay-down commands coming from the status monitor over DDS."""
        command_name = decode_status_monitor_command(msg.keys)
        if command_name is not None:
            self._pending_remote_command = command_name

    @property
    def posture_state(self) -> RobotPostureState:
        return self._robot_posture_state

    def _write_robot_posture_state(self) -> None:
        posture_msg = UwbSwitch_default()
        posture_msg.enabled = int(self._robot_posture_state)
        self.robot_posture_publisher.Write(posture_msg)

    def _set_robot_posture_state(self, state: RobotPostureState, force_publish: bool = False) -> None:
        if state != self._robot_posture_state:
            self._robot_posture_state = state
            force_publish = True
        if force_publish:
            self._write_robot_posture_state()
            self._last_robot_posture_publish_time = time()

    def _maybe_publish_robot_posture_state(self) -> None:
        now = time()
        if now - self._last_robot_posture_publish_time >= self.ROBOT_POSTURE_PUBLISH_PERIOD_SEC:
            self._write_robot_posture_state()
            self._last_robot_posture_publish_time = now

    def set_posture_motion_step_callback(self, callback) -> None:
        """Set an optional simulation-step callback used during stand-up and lay-down sequences."""
        self._posture_motion_step_callback = callback

    def _wait_for_robot_state(self, timeout_sec=10.0):
        """Block until the joint-state subscriber has received the first valid state."""
        print("Waiting for robot state...")
        deadline = perf_counter() + timeout_sec
        joint_state = self._robot_comm.get_joint_state()
        while len(joint_state["positions"]) == 0:
            if perf_counter() >= deadline:
                raise TimeoutError("robot LowState did not arrive")
            sleep(0.1)
            joint_state = self._robot_comm.get_joint_state()

    def execute_posture_command(
        self,
        command_name: str,
        require_stationary: bool = False,
        stand_up_hold_time: float | None = None,
    ):
        """Execute a posture command through the shared hardware-environment path."""
        if getattr(self, "inference_test", False):
            return False
        if require_stationary and not self._is_stationary_for_remote_command():
            return False

        if command_name == "stand_up":
            print("Received remote stand-up command" if require_stationary else "Starting stand-up command")
            if not self.is_standing:
                if stand_up_hold_time is None:
                    succeeded = self.hardware_stand_up(sim_step_callback=self._posture_motion_step_callback)
                else:
                    succeeded = self.hardware_stand_up(
                        hold_time=stand_up_hold_time,
                        sim_step_callback=self._posture_motion_step_callback,
                    )
                if not succeeded:
                    return False
            self.robot_initialized = True
            if self._estimated_odometry_publisher is not None:
                self._estimated_odometry_publisher.reset_time_reference()
            return True

        if command_name == "lay_down":
            print("Received remote lay-down command" if require_stationary else "Starting lay-down command")
            if not self.is_laid_down:
                if not self.hardware_lay_down(sim_step_callback=self._posture_motion_step_callback):
                    return False
            self.robot_initialized = False
            if self._estimated_odometry_publisher is not None:
                self._estimated_odometry_publisher.reset_time_reference()
            return True

        raise ValueError(f"Unsupported posture command: {command_name}")

    def initialize_control_session(self):
        """Prepare the environment for policy control using the shared hardware path."""
        if self._control_session_initialized:
            return

        self._wait_for_robot_state()

        if self.command_manager is None:
            raise RuntimeError("Command manager is not initialized.")
        self._command_manager.setup()
        self._control_session_initialized = True
        print("Control session initialized. Use the status monitor to stand up the robot.")

    def _process_pending_remote_command(self):
        """Execute the latest status-monitor command, if any."""
        command_name = self._pending_remote_command
        if command_name is None:
            return

        self._pending_remote_command = None
        self.execute_posture_command(command_name, require_stationary=True)

    def _publish_controller_command_debug(self) -> None:
        """Publish the velocity command that will enter the policy observation.

        This diagnostic DDS topic is read-only: it mirrors the command term
        after controller/policy selection and smoothing, and has no effect on
        robot control.
        """
        if self.policy_mode != "velocity_control" or self.command_manager is None:
            return
        command = self.command_manager.get_command("game_controller_velocity_command")
        msg = TwistStamped_default()
        msg.twist.linear.x = float(command[0].item())
        msg.twist.linear.y = float(command[1].item())
        msg.twist.angular.z = float(command[2].item())
        self.controller_command_debug_publisher.Write(msg)

    def _is_stationary_for_remote_command(self) -> bool:
        """Return whether the robot is stationary enough to safely accept remote posture commands."""
        base_state = self._robot_comm.get_base_state()
        linear_speed = float(torch.linalg.vector_norm(base_state["velocity"]).item())
        angular_speed = float(torch.linalg.vector_norm(base_state["gyroscope"]).item())

        is_stationary = (
            linear_speed <= self.REMOTE_COMMAND_MAX_LINEAR_SPEED
            and angular_speed <= self.REMOTE_COMMAND_MAX_ANGULAR_SPEED
        )
        if not is_stationary:
            print(
                "Ignoring remote posture command because robot is not stationary "
                f"(linear_speed={linear_speed:.3f} m/s, angular_speed={angular_speed:.3f} rad/s)"
            )
        return is_stationary

    def _maybe_print_update_rate(self):
        if not self.debug_print:
            return

        self._rate_window_step_count += 1
        now = time()
        elapsed = now - self._rate_window_start_time
        if elapsed < 1.0:
            return

        actual_rate = self._rate_window_step_count / max(elapsed, 1e-6)
        print(
            f"Actual update rate: {actual_rate:.1f} Hz "
            f"(target: {self.rate:.1f} Hz, samples: {self._rate_window_step_count}, window: {elapsed:.2f} s)"
        )
        self._rate_window_start_time = now
        self._rate_window_step_count = 0

    def _validate_policy_mode(self):
        if self.policy_mode not in {"position_control", "velocity_control"}:
            raise ValueError(
                f"Unsupported policy mode '{self.policy_mode}'. "
                "Expected 'position_control' or 'velocity_control'."
            )
    
    def _init_unitree_services(self):
        """Initialize high-level Unitree SDK services"""
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
        from unitree_sdk2py.go2.sport.sport_client import SportClient
        
        # Initialize sport client
        self.sc = SportClient()
        self.sc.SetTimeout(5.0)
        self.sc.Init()
        
        # Initialize motion switcher client
        self.msc = MotionSwitcherClient()
        self.msc.SetTimeout(5.0)
        self.msc.Init()
        
        # Check and release any active modes
        status, result = self.msc.CheckMode()

        while result['name']:
            print(f"Releasing active mode: {result['name']}")
            self.msc.ReleaseMode()
            status, result = self.msc.CheckMode()
            sleep(1)
        
        print("Robot services initialized and ready for low-level control")
    
    def _init_observation_manager(self):
        """Initialize the observation manager"""
        E2EObservationConfig = ObservationConfig(
            observations=[
                ObsItem("base_lin_vel", base_lin_vel, 3),
                ObsItem("base_ang_vel", base_ang_vel, 3),
                ObsItem("imu_ang_vel", imu_ang_vel, 3, use_history=True),
                ObsItem("imu_lin_acc", imu_lin_acc, 3, use_history=True),
                ObsItem("projected_gravity", projected_gravity, 3, use_history=True),
                ObsItem(
                    "pose_commands",
                    pose_2d_command,
                    4,
                    params={"command_name": "game_controller_pose_2d_command"},
                ),
                ObsItem(
                    "velocity_commands",
                    velocity_command,
                    3,
                    params={"command_name": "game_controller_velocity_command"},
                    use_history=True,
                ),
                ObsItem("joint_pos", joint_positions, 12,
                    params={
                        "jointMap": self.joint_map,
                        "scale": 1.0,
                        "offset": self.joints_offset,
                    },
                    use_history=True,
                ),
                ObsItem("joint_vel", joint_velocities, 12,
                    params={
                        "jointMap": self.joint_map
                    },
                    use_history=True,
                ),
                ObsItem("actions", last_policy_output, 12, use_history=True),
                ObsItem(
                    "count_down",
                    constant_observation,
                    1,
                    params={"value": 2 * torch.ones(1, dtype=torch.float32, device=self.device)},
                ),
                ObsItem(
                    "obstacle_lidar",
                    constant_observation,
                    32,
                    params={"value": 10 * torch.ones(32, dtype=torch.float32, device=self.device)},
                ),
            ],
            layouts={
                self.POSITION_CONTROL_POLICY_LAYOUT: [
                    "base_lin_vel",
                    "base_ang_vel",
                    "projected_gravity",
                    "pose_commands",
                    "joint_pos",
                    "joint_vel",
                    "actions",
                    "count_down",
                    "obstacle_lidar",
                ],
                self.VELOCITY_CONTROL_POLICY_LAYOUT: [
                    "actions",
                    "imu_ang_vel",
                    "imu_lin_acc",
                    "joint_pos",
                    "joint_vel",
                    "projected_gravity",
                    "velocity_commands",
                ],
            },
            history_length=self.policy_history_length,
            default_layout=self.POSITION_CONTROL_POLICY_LAYOUT,
        )
        self._observation_manager = ObservationManager(self, E2EObservationConfig, device=self.device, debug=False)
    
    def _init_command_manager(self):
        """Initialize the command manager"""
        command_cfg = CommandManagerConfig(
            commands=[
                ("game_controller_pose_2d_command",
                GameControllerPose2dCommand,
                GameControllerPose2dCommandConfig(
                    resample_interval=0.05,
                    max_distance=1.0,  # Maximum distance from robot position
                    standing_height=0.3,
                    controller_index=0,  # Use the first controller
                    joystick_deadzone=0.1,  # Deadzone for joystick input
                    x_axis=1,  # Left stick X axis
                    y_axis=0,  # Left stick Y axis
                    mode="global",  # "global" or "local"
                    a_button_index=0,  # Button index for 'A' button
                    visualize=self.policy_mode == "position_control"
                )),
                ("game_controller_velocity_command",
                GameControllerPolicyHybridVelocityCommand,
                GameControllerPolicyHybridVelocityCommandConfig(
                    resample_interval=0.05,
                    max_linear_velocity=1.5,
                    max_angular_velocity=1.5,
                    controller_index=0,
                    joystick_deadzone=0.1,
                    left_x_axis=0,
                    left_y_axis=1,
                    right_x_axis=3,
                    right_y_axis=4,
                    visualize=self.policy_mode == "velocity_control",
                    visualize_height=0.35,
                    visualize_scale=0.5,
                )),

                # ("wasd_controller_pose_2d_command",
                # WasdKeyboardCommand,
                # WasdKeyboardCommandConfig(
                #     resample_interval=0.05,
                #     command_distance=1.0,
                #     command_turn_distance=0.5,
                #     input_hold_time=0.1,
                #     rotate_angle=90,
                #     mode="global",
                #     visualize=True
                # ))
            ]
        )
        active_command = ("game_controller_velocity_command" if self.policy_mode == "velocity_control"
                          else "game_controller_pose_2d_command")
        command_cfg.commands = [item for item in command_cfg.commands if item[0] == active_command]
        self._command_manager = CommandManager(self, command_cfg, device=self.device)

    def _get_policy_observation(self):
        extra_terms = (["base_lin_vel", "base_ang_vel", "imu_ang_vel", "imu_lin_acc",
                        "projected_gravity", "joint_pos", "joint_vel", "actions", "count_down",
                        self.command_observation_name] if self.enable_logging else [])
        if self.policy_mode == "velocity_control":
            return self._observation_manager.get_observation(
                layout_name=self.policy_observation_layout,
                use_history=True,
                history_length=self.policy_history_length,
                extra_terms=extra_terms,
            )
        return self._observation_manager.get_observation(layout_name=self.policy_observation_layout, extra_terms=extra_terms)

    def _estimate_base_velocities(self, obs_batched: torch.Tensor):
        if self.policy_mode != "velocity_control":
            return None, None
        if not hasattr(self.policy, "estimate_velocity"):
            return None, None

        estimated_velocity = self.policy.estimate_velocity(obs_batched).squeeze(0).detach()
        estimated_linear, estimated_angular = split_velocity_estimate(estimated_velocity)
        self._last_estimated_base_lin_vel = estimated_linear
        self._last_estimated_base_ang_vel = estimated_angular
        return estimated_linear, estimated_angular

    def hardware_stand_up(self, hold_time=2.0, sim_step_callback=None):
        """Execute stand-up sequence using RobotCommunication
        
        Args:
            hold_time: Time to hold the final standing position
            sim_step_callback: Optional callback function to update simulation after each step
        """
        if self.is_standing:
            print("Robot is already standing")
            self._set_robot_posture_state(RobotPostureState.STANDING, force_publish=True)
            return True
        
        print("Starting hardware stand-up sequence...")
        self._set_robot_posture_state(RobotPostureState.TRANSITIONING_TO_STAND, force_publish=True)
        
        # Wait for robot communication to be ready
        wait_count = 0
        joint_state = self._robot_comm.get_joint_state()
        while len(joint_state["positions"]) == 0:
            sleep(0.1)
            joint_state = self._robot_comm.get_joint_state()
            wait_count += 1
            if wait_count > 50:  # 5 seconds timeout
                print("Timeout waiting for robot state")
                self._set_robot_posture_state(RobotPostureState.LAID_DOWN, force_publish=True)
                return False
        
        # Store start position for the sequence
        self.standup_start_pos = joint_state["positions"]
        
        # Total number of steps in the sequence
        total_steps = self.standup_duration_1 + self.standup_duration_2 + self.standup_duration_3

        # Execute each step using the inherited compute_standup_position method
        for i in range(total_steps):
            if getattr(self.robot_comm, "emergency_damping", False) is True:
                return False
            progress = i / (total_steps - 1)
            target_pos = self.compute_standup_position(progress)
            
            if not self._robot_comm.send_position_commands(target_pos, self.num_joints, kp=40.0, kd=1.0):
                return False
            self._maybe_publish_robot_posture_state()
            
            # Call simulation step callback if provided
            if sim_step_callback:
                sim_step_callback()
            
            if sim_step_callback is None:
                sleep(0.002)  # ~500Hz hardware control rate

        # Get the final standing position
        final_stand_position = self.compute_standup_position(1.0)

        self.is_standing = True
        self.is_laid_down = False
        self._set_robot_posture_state(RobotPostureState.STAND_HOLDING, force_publish=True)
        
        # Hold the final position for the specified time
        print(f"Holding final stand position for {hold_time} seconds...")
        hold_start_time = time()
        while time() - hold_start_time < hold_time:
            if getattr(self.robot_comm, "emergency_damping", False) is True:
                return False
            if not self._robot_comm.send_position_commands(final_stand_position, self.num_joints, kp=40.0, kd=1.0):
                return False
            self._maybe_publish_robot_posture_state()
            
            # Call simulation step callback if provided
            if sim_step_callback:
                sim_step_callback()
                
            if sim_step_callback is None:
                sleep(0.002)  # Continue at the hardware control rate

        self._set_robot_posture_state(RobotPostureState.STANDING, force_publish=True)
        if getattr(self, "runtime_mode", None) == "hardware" and sim_step_callback is None and not self.rollover_latched:
            self._start_stand_handoff(final_stand_position)
        print("Stand-up sequence complete")
        return True

    def _start_stand_handoff(self, position):
        from time import monotonic
        stop = threading.Event()
        handoff = {"stop": stop, "error": None, "started": monotonic()}
        target = position.detach().clone() if isinstance(position, torch.Tensor) else list(position)
        def hold():
            while not stop.wait(0.01):
                now = monotonic()
                if now - handoff["started"] > 2.0:
                    handoff["error"] = "first policy output timed out"
                    return
                last = self.robot_comm.last_low_state_monotonic
                if last is None or now - last > 0.2:
                    handoff["error"] = "LowState stale during stand handoff"
                    return
                if not self.robot_comm.send_position_commands(target, self.num_joints, kp=40.0, kd=1.0):
                    handoff["error"] = "stand handoff command failed"
                    return
        handoff["thread"] = threading.Thread(target=hold, name="go2_stand_handoff", daemon=True)
        self._stand_handoff = handoff
        handoff["thread"].start()

    def _finish_stand_handoff(self):
        from time import monotonic
        handoff = getattr(self, "_stand_handoff", None)
        if handoff is None:
            return
        handoff["stop"].set()
        handoff["thread"].join()
        self._stand_handoff = None
        if handoff["error"] or monotonic() - handoff["started"] > 2.0:
            raise RuntimeError(handoff["error"] or "first policy output timed out")
        print(f"Stand handoff completed in {(monotonic() - handoff['started']) * 1000:.1f} ms", flush=True)

    def hardware_lay_down(self, sim_step_callback=None):
        """Execute lay-down sequence using RobotCommunication
        
        Args:
            sim_step_callback: Optional callback function to update simulation after each step
        """
        if self.is_laid_down:
            print("Robot is already laid down")
            self._set_robot_posture_state(RobotPostureState.LAID_DOWN, force_publish=True)
            return True
        
        print("Starting hardware lay-down sequence...")
        self._set_robot_posture_state(RobotPostureState.TRANSITIONING_TO_LAY, force_publish=True)
        
        # Get current joint positions
        joint_state = self._robot_comm.get_joint_state()
        self.laydown_start_pos = joint_state["positions"]
        
        # Total number of steps in the sequence
        total_steps = self.laydown_duration_1 + self.laydown_duration_2 + self.laydown_duration_3

        # Execute each step using the inherited compute_laydown_position method
        for i in range(total_steps):
            progress = i / (total_steps - 1)
            if getattr(self.robot_comm, "emergency_damping", False) is True:
                return False
            target_pos = self.compute_laydown_position(progress)
            
            if not self._robot_comm.send_position_commands(target_pos, self.num_joints, kp=40.0, kd=1.0):
                return False
            self._maybe_publish_robot_posture_state()
            
            # Call simulation step callback if provided
            if sim_step_callback:
                sim_step_callback()
                
            if sim_step_callback is None:
                sleep(0.002)  # ~500Hz hardware control rate

        self.is_standing = False
        self.is_laid_down = True
        self._set_robot_posture_state(RobotPostureState.LAID_DOWN, force_publish=True)
        print("Lay-down sequence complete")
        return True

    def enforce_rollover_failsafe(self):
        """Latch at 75 degrees of tilt; restart control only after operator recovery."""
        with self.robot_comm.low_state_lock:
            q = self.robot_comm.get_base_state()["quaternion"].detach().cpu().tolist()
        norm = sum(v * v for v in q)
        upright = (1.0 - 2.0 * (q[1] ** 2 + q[2] ** 2) / norm
                   if math.isfinite(norm) and norm > 1e-12 else float("nan"))
        if not self.rollover_latched and (not math.isfinite(upright) or upright < math.cos(math.radians(75))):
            self.rollover_latched = True
            self.is_standing = False
            self.is_laid_down = False
            self.robot_initialized = False
            print("ROLLOVER FAILSAFE: damping latched; recover robot and restart controller", flush=True)
        if self.rollover_latched:
            handoff = getattr(self, "_stand_handoff", None)
            if handoff is not None:
                handoff["stop"].set()
                handoff["thread"].join()
                self._stand_handoff = None
            if not self.robot_comm.send_position_commands([0.0] * self.num_joints, self.num_joints, kp=0.0, kd=1.0):
                raise RuntimeError("failed to publish rollover damping command")
        return self.rollover_latched

    def step(self):
        profile = getattr(self, "control_profiler", None)
        stage_start = step_start = perf_counter() if profile else 0.0
        stage_cpu = thread_time() if profile else 0.0
        testing = getattr(self, "inference_test", False)
        if testing:
            self.robot_comm.motor_output_disabled = True
        if not testing and self.enforce_rollover_failsafe():
            return False
        self._maybe_publish_robot_posture_state()
        if not testing:
            self._process_pending_remote_command()
        if not self.robot_initialized and not testing:
            return False

        self.elapsed_time = time() - self.init_time
        self.steps += 1

        # Update commands
        if profile:
            profile.record("command_preamble", perf_counter() - stage_start)
        command_start = perf_counter() if profile else 0.0
        self._command_manager.update()
        if profile:
            profile.record("command_manager", perf_counter() - command_start)
        debug_start = perf_counter() if profile else 0.0
        self._publish_controller_command_debug()
        if profile:
            profile.record("command_debug_publish", perf_counter() - debug_start)
        
        if profile:
            now = perf_counter()
            profile.record("command_update", now - stage_start)
            profile.record_execution("command_update", now - stage_start, thread_time() - stage_cpu)
            stage_start = now
            stage_cpu = thread_time()

        # Get observation and run policy
        lock_start = perf_counter() if profile else 0.0
        with self.robot_comm.low_state_lock:
            acquired = perf_counter() if profile else 0.0
            if profile:
                profile.record("obs_lock_wait", acquired - lock_start)
            policy_obs = self._get_policy_observation()
            observation_tick = self.robot_comm.low_state_tick
            observation_gyro = self.robot_comm.get_base_state()["gyroscope"].clone()
        if profile:
            profile.record("obs_locked_work", perf_counter() - acquired)
        upload_start = perf_counter() if profile else 0.0
        obs_batched = policy_obs.unsqueeze(0).to(getattr(self, "model_device", self.device))
        if profile:
            profile.record("obs_upload", perf_counter() - upload_start)
        estimated_base_lin_vel = None
        estimated_base_ang_vel = None
        
        if profile:
            now = perf_counter()
            profile.record("observations", now - stage_start)
            profile.record_execution("observations", now - stage_start, thread_time() - stage_cpu)
            stage_start = now

        inference_start = perf_counter() if profile else 0.0
        inference_cpu = thread_time() if profile else 0.0
        with torch.no_grad():
            estimated_base_lin_vel, estimated_base_ang_vel = self._estimate_base_velocities(obs_batched)
            policy_action = self.policy(obs_batched).squeeze(0)
        
        if profile:
            now = perf_counter()
            profile.record("inference_dispatch", now - stage_start)
            stage_start = now

        # Complete model work with one packed device-to-host transfer. Downstream
        # control, history, safety, logging and telemetry all consume CPU tensors.
        policy_action, estimated_base_lin_vel, estimated_base_ang_vel = outputs_to_cpu(
            policy_action, estimated_base_lin_vel, estimated_base_ang_vel)
        self._last_estimated_base_lin_vel = estimated_base_lin_vel
        self._last_estimated_base_ang_vel = estimated_base_ang_vel

        if profile:
            now = perf_counter()
            profile.record("output_transfer", now - stage_start)
            profile.record("inference_roundtrip", now - inference_start)
            profile.record_execution("inference_roundtrip", now - inference_start, thread_time() - inference_cpu)
            stage_start = now

        # Convert policy output to robot commands
        self.desired_positions = self.joint_map.policy_to_unitree(policy_action, self.joint_scale, self.joints_offset)
        
        if profile:
            now = perf_counter()
            profile.record("action_conversion", now - stage_start)
            stage_start = now

        if testing and profile:
            self.inference_ms = (perf_counter() - inference_start) * 1000.0

        # Send commands to the robot
        completing_handoff = getattr(self, "_stand_handoff", None) is not None
        self._finish_stand_handoff()
        if completing_handoff and not testing and self.enforce_rollover_failsafe():
            return False
        if not self._robot_comm.send_position_commands(self.desired_positions, self.num_joints, kp=self.Kp, kd=self.Kd):
            raise RuntimeError("failed to publish Unitree position command")
        
        if profile:
            now = perf_counter()
            profile.record("motor_packet", now - stage_start)
            stage_start = now

        # Store policy output for observation
        self._last_policy_output = policy_action.detach()

        if self._estimated_odometry_publisher is not None:
            self._estimated_odometry_publisher.publish(
                estimated_linear_velocity=estimated_base_lin_vel,
                angular_velocity=(
                    estimated_base_ang_vel if estimated_base_ang_vel is not None else observation_gyro
                ),
                tick=observation_tick,
                angular_velocity_is_learned=estimated_base_ang_vel is not None,
                transmit=not testing,
            )
        
        if profile:
            now = perf_counter()
            profile.record("motion_telemetry", now - stage_start)
            stage_start = now

        # Log data if enabled
        if self.enable_logging and self.logger:
            base_state = self.robot_comm.get_base_state()
            current_obs = self._observation_manager.get_obs_map()
            
            # Log all relevant data
            self.logger.log(
                # Robot state from direct sensors
                base_position=base_state["position"],
                base_quaternion=base_state["quaternion"],
                
                # Command and policy data
                policy_output=policy_action,
                desired_positions=self.desired_positions,
                
                # Actual policy inputs (observation tensor values)
                obs_base_lin_vel=current_obs["base_lin_vel"],
                estimated_base_lin_vel=estimated_base_lin_vel,
                estimated_base_ang_vel=estimated_base_ang_vel,
                obs_base_ang_vel=current_obs["base_ang_vel"],
                obs_imu_ang_vel=current_obs["imu_ang_vel"],
                obs_imu_lin_acc=current_obs["imu_lin_acc"],
                obs_projected_gravity=current_obs["projected_gravity"],
                obs_command=current_obs[self.command_observation_name],
                obs_joint_positions=current_obs["joint_pos"],
                obs_joint_velocities=current_obs["joint_vel"],
                obs_last_policy_output=current_obs["actions"],
                obs_count_down=current_obs["count_down"],
            )

        if profile:
            now = perf_counter()
            profile.record("logging", now - stage_start)
            stage_start = now

        self._maybe_print_update_rate()
        if profile:
            profile.record("environment_total", perf_counter() - step_start)
        return True
    
    def run(self):
        print("WARNING: Please ensure there are no obstacles around the robot while running this example.")

        try:
            if self.up_down_test:
                print("Starting up-down test...")
                self._wait_for_robot_state()
                self.execute_posture_command("stand_up", stand_up_hold_time=5.0)
                self.execute_posture_command("lay_down")
                print("Up-down test complete. Exiting.")
                return

            self.initialize_control_session()
            
            # Calculate the desired period in seconds
            period = 1.0 / self.rate
            
            # Then run the main control loop
            print(
                f"Running {self.policy_mode} control loop at {self.rate} Hz "
                f"(period: {period*1000:.2f} ms)"
            )
            timing_window_start = perf_counter()
            timing_steps = timing_overruns = timing_late_wakeups = 0
            max_step_ms = max_wakeup_delay_ms = max_start_interval_ms = 0.0
            previous_start = expected_wakeup = None
            while True:
                # Start timing this iteration
                iteration_start = perf_counter()
                if self.debug_print:
                    if previous_start is not None:
                        max_start_interval_ms = max(
                            max_start_interval_ms, (iteration_start - previous_start) * 1000
                        )
                    if expected_wakeup is not None:
                        wakeup_delay_ms = max(0.0, (iteration_start - expected_wakeup) * 1000)
                        max_wakeup_delay_ms = max(max_wakeup_delay_ms, wakeup_delay_ms)
                        timing_late_wakeups += wakeup_delay_ms > 1.0
                    previous_start = iteration_start
                    if iteration_start - timing_window_start >= 1.0:
                        print(
                            f"Control timing: steps={timing_steps}, step_overruns={timing_overruns}, "
                            f"max_step={max_step_ms:.1f} ms, late_wakeups_gt_1ms={timing_late_wakeups}, "
                            f"max_wakeup_delay={max_wakeup_delay_ms:.1f} ms, "
                            f"max_start_interval={max_start_interval_ms:.1f} ms "
                            f"(target={period * 1000:.1f} ms)",
                            flush=True,
                        )
                        timing_window_start = iteration_start
                        timing_steps = timing_overruns = timing_late_wakeups = 0
                        max_step_ms = max_wakeup_delay_ms = max_start_interval_ms = 0.0
                
                # Execute control step
                self.step()
                
                # Calculate how much time has elapsed
                step_end = perf_counter()
                elapsed = step_end - iteration_start
                if self.debug_print:
                    timing_steps += 1
                    timing_overruns += elapsed > period
                    max_step_ms = max(max_step_ms, elapsed * 1000)
                
                # Sleep only for the remaining time to maintain desired rate
                sleep_time = period - elapsed
                if sleep_time > 0:
                    expected_wakeup = step_end + sleep_time
                    sleep(sleep_time)
                else:
                    expected_wakeup = None

        except KeyboardInterrupt:
            print("Stopping and laying down the robot...")
            self.execute_posture_command("lay_down")
            print("Robot laid down safely")
            
        finally:
            # Always clean up resources
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        handoff = getattr(self, "_stand_handoff", None)
        if handoff is not None:
            handoff["stop"].set()
            handoff["thread"].join()
            self._stand_handoff = None
        if self.enable_logging and self.logger:
            self.logger.close()
        self.status_monitor_command_subscriber.Close()
        self.robot_posture_publisher.Close()
        self.controller_command_debug_publisher.Close()
        if self._estimated_odometry_publisher is not None:
            if isinstance(self._estimated_odometry_publisher, AsyncEstimatedOdometryPublisher):
                self._estimated_odometry_publisher.close()
            else:
                self._estimated_odometry_publisher.publisher.Close()
        if self.command_manager is not None:
            for _, command in self.command_manager.command_instances:
                for name in ("_vel_cmd_subscriber", "_mode_publisher"):
                    channel = getattr(command, name, None)
                    if channel is not None:
                        channel.Close()
        self.robot_comm.close()
        print("Resources cleaned up")
