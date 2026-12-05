from typing import Dict, List, Union, Optional
import torch
import threading
import time
import utils.math_utils as math_utils
from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelPublisher
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_ as LowCmd_default
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.utils.crc import CRC  # Add this import
import env.unitree_legged_const as go2  # Add this import

class RobotCommunication:
    """Handles all communication with the robot (state subscription and command publishing)"""
    
    def __init__(self, device: str = "cpu") -> None:
        """Initialize communication channels for robot control
        
        Args:
            device: PyTorch device to store tensors on (default: 'cpu')
        """

        self.device = torch.device(device)
        self.low_state_lock = threading.RLock()
        self.motor_send_lock = threading.RLock()
        self.emergency_damping = False
        self.low_state_tick: int | None = None
        self.last_low_state_monotonic: float | None = None
        
        # Add CRC calculator
        self.crc = CRC()
        
        # Global state storage as torch tensors
        self.robot_joint_state: Dict[str, torch.Tensor] = {
            "positions": torch.zeros(0, dtype=torch.float32, device=self.device),
            "velocities": torch.zeros(0, dtype=torch.float32, device=self.device),
            "torques": torch.zeros(0, dtype=torch.float32, device=self.device)
        }
        
        self.robot_base_state: Dict[str, torch.Tensor] = {
            "position": torch.zeros(3, dtype=torch.float32, device=self.device),
            "velocity": torch.zeros(3, dtype=torch.float32, device=self.device),
            "quaternion": torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=self.device),
            "gyroscope": torch.zeros(3, dtype=torch.float32, device=self.device),
            "accelerometer": torch.zeros(3, dtype=torch.float32, device=self.device)
        }
        
        # Initialize subscribers for robot state
        self.low_state_subscriber: ChannelSubscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.low_state_subscriber.Init(self._low_state_handler, 10)
        
        self.high_state_subscriber: ChannelSubscriber = ChannelSubscriber("rt/sportmodestate", SportModeState_)
        self.high_state_subscriber.Init(self._high_state_handler, 10)
        
        # Initialize command publisher
        self.low_cmd_publisher: ChannelPublisher = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.low_cmd_publisher.Init()

        self.previous_position_commands = None
        self.joint_pos_lower_limits = torch.tensor(
            [
                -1.0472, -1.5708, -2.7227,
                -1.0472, -1.5708, -2.7227,
                -1.0472, -0.5236, -2.7227,
                -1.0472, -0.5236, -2.7227,
            ],
            dtype=torch.float32,
            device=self.device,
        )
        self.joint_pos_upper_limits = torch.tensor(
            [
                1.0472, 3.4907, -0.83776,
                1.0472, 3.4907, -0.83776,
                1.0472, 4.5379, -0.83776,
                1.0472, 4.5379, -0.83776,
            ],
            dtype=torch.float32,
            device=self.device,
        )

    def _clamp_position_commands(self, desired_positions: Union[List[float], torch.Tensor]) -> List[float]:
        """Clamp position commands to the GO2 joint limits in Unitree joint order."""
        desired_positions_tensor = torch.as_tensor(desired_positions, dtype=torch.float32, device=self.device)

        clamped_positions = torch.clamp(
            desired_positions_tensor,
            min=self.joint_pos_lower_limits[: desired_positions_tensor.numel()],
            max=self.joint_pos_upper_limits[: desired_positions_tensor.numel()],
        )
        return clamped_positions.cpu().tolist()
    
    def _low_state_handler(self, msg: LowState_) -> None:
        """Handler for low state messages from the robot
        
        Args:
            msg: Low-level state message from the robot
        """
        with self.low_state_lock:
            self._apply_low_state(msg)

    def _apply_low_state(self, msg: LowState_) -> None:
        # Get joint positions, velocities, and torques
        positions: List[float] = []
        velocities: List[float] = []
        torques: List[float] = []
        
        for motor_state in msg.motor_state:
            positions.append(motor_state.q)
            velocities.append(motor_state.dq)
            torques.append(motor_state.tau_est)
        
        # Update global state with torch tensors
        self.robot_joint_state["positions"] = torch.tensor(
            positions[:12], dtype=torch.float32, device=self.device
        )
        self.robot_joint_state["velocities"] = torch.tensor(
            velocities[:12], dtype=torch.float32, device=self.device
        )
        self.robot_joint_state["torques"] = torch.tensor(
            torques[:12], dtype=torch.float32, device=self.device
        )
        
        # Update IMU data with torch tensors
        self.robot_base_state["quaternion"] = torch.tensor(
            list(msg.imu_state.quaternion), dtype=torch.float32, device=self.device
        )
        self.robot_base_state["gyroscope"] = torch.tensor(
            list(msg.imu_state.gyroscope), dtype=torch.float32, device=self.device
        )
        self.robot_base_state["accelerometer"] = torch.tensor(
            list(msg.imu_state.accelerometer), dtype=torch.float32, device=self.device
        )
        self.low_state_tick = int(msg.tick)
        self.last_low_state_monotonic = time.monotonic()
    
    def _high_state_handler(self, msg: SportModeState_) -> None:
        """Handler for high state messages from the robot
        
        Args:
            msg: High-level state message from the robot
        """
        # Update global base state with torch tensors
        self.robot_base_state["position"] = torch.tensor(
            list(msg.position), dtype=torch.float32, device=self.device
        )
        self.robot_base_state["velocity"] = torch.tensor(
            list(msg.velocity), dtype=torch.float32, device=self.device
        )
    
    def get_joint_state(self) -> Dict[str, torch.Tensor]:
        """Get the current robot joint state from subscribers
        
        Returns:
            Dictionary containing joint positions, velocities, and torques as tensors
        """
        return self.robot_joint_state
    
    def get_base_state(self) -> Dict[str, torch.Tensor]:
        """Get the robot base state from subscribers
        
        Returns:
            Dictionary containing base position, velocity, orientation, and IMU data as tensors
        """
        return self.robot_base_state
    
    def get_euler_angles(self) -> torch.Tensor:
        """Get the Euler angles (roll, pitch, yaw) from the robot's quaternion
        
        Returns:
            Tensor containing Euler angles in radians
        """
        quat = self.robot_base_state["quaternion"]
        roll, pitch, yaw = math_utils.euler_xyz_from_quat(quat.unsqueeze(0))
        roll = roll.squeeze(0)
        pitch = pitch.squeeze(0)
        yaw = yaw.squeeze(0)
        return torch.tensor([roll, pitch, yaw], dtype=torch.float32, device=self.device)
    
    def send_position_commands(
        self, 
        desired_positions: Union[List[float], torch.Tensor], 
        num_joints: int, 
        kp: float = 30.0, 
        kd: float = 2.0
    ) -> bool:
        """Send joint position commands to the robot
        
        Args:
            desired_positions: PyTorch tensor or list of desired joint positions
            num_joints: Number of joints to control
            kp: Position gain (default: 30.0)
            kd: Velocity gain (default: 2.0)
            
        Returns:
            True if command was sent successfully, False otherwise
        """
        try:
            # Create a LowCmd message
            cmd = LowCmd_default()
            
            # Set header and mode - CRITICAL: Same as working example
            cmd.head[0] = 0xFE
            cmd.head[1] = 0xEF
            cmd.level_flag = 0xFF
            cmd.gpio = 0
            
            desired_positions = self._clamp_position_commands(desired_positions)
            
            # Store previous position command
            self.previous_position_commands = desired_positions.copy()

            # Set joint commands - CRITICAL: Use correct mode
            for i in range(min(num_joints, len(cmd.motor_cmd))):
                cmd.motor_cmd[i].mode = 0x01  # PMSM mode (not 0x0A)
                cmd.motor_cmd[i].q = desired_positions[i]
                cmd.motor_cmd[i].kp = kp
                cmd.motor_cmd[i].dq = 0.0
                cmd.motor_cmd[i].kd = kd
                cmd.motor_cmd[i].tau = 0.0
            
            # CRITICAL: Calculate and set CRC
            cmd.crc = self.crc.Crc(cmd)
            
            # Serialize the emergency latch with publication so no position
            # packet can pass it after the emergency service returns.
            from contextlib import nullcontext
            with getattr(self, "motor_send_lock", nullcontext()):
                if getattr(self, "emergency_damping", False):
                    for motor in cmd.motor_cmd[:num_joints]:
                        motor.q = 0.0
                        motor.kp = 0.0
                        motor.kd = 1.0
                    cmd.crc = self.crc.Crc(cmd)
                    self.low_cmd_publisher.Write(cmd)
                    return True
                return self._publish_position_packet(cmd)

        except Exception as e:
            print(f"Failed to send commands: {e}")
            return False

    def _publish_position_packet(self, cmd):
        # Publish the command
        if not getattr(self, "motor_output_disabled", False):
            self.low_cmd_publisher.Write(cmd)
            profiler = getattr(self, "motor_send_profiler", None)
            if profiler is not None:
                sent_at = time.perf_counter()
                previous = getattr(self, "last_motor_send_time", None)
                self.last_motor_send_time = sent_at
                if previous is not None:
                    profiler.record("motor_send_interval", sent_at - previous)
        return True
        
    def get_previous_position_commands(self) -> Optional[torch.Tensor]:
        """Return the previous position command as a tensor."""
        if self.previous_position_commands is None:
            return None
        return torch.tensor(self.previous_position_commands, dtype=torch.float32, device=self.device)

    def close(self) -> None:
        """Stop DDS callbacks before the control process exits."""
        self.low_state_subscriber.Close()
        self.high_state_subscriber.Close()
        self.low_cmd_publisher.Close()
