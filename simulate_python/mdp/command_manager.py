from __future__ import annotations

from env.environment import Environment
from dataclasses import dataclass
import torch
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from utils.mujoco_visualizer import MujocoVisualizer
from mdp.commands import Command, CommandConfig


@dataclass
class CommandManagerConfig:
    commands: list[tuple[str, type[Command], CommandConfig]]

class CommandManager:
    def __init__(self, 
                 env: Environment,
                 manager_cfg: CommandManagerConfig,
                 device: str = "cpu"):
        
        self.env = env
        self.robot_comm = env.robot_comm
        self.device = device
        self.manager_cfg = manager_cfg

        self.command_instances = [(name, cmd_class(env, cmd_cfg, device)) for name, cmd_class, cmd_cfg  in manager_cfg.commands]
        self.prev_resample_time = [0.0] * len(manager_cfg.commands)

        for _, cmd in self.command_instances:
            cmd.resample()  # Initialize each command

    def setup(self):
        for _, cmd in self.command_instances:
            cmd.setup()
    
    def update(self):
        profile = getattr(self.env, "control_profiler", None)
        for i, (name, cmd) in enumerate(self.command_instances):
            if self.env.time_elapsed - self.prev_resample_time[i] > cmd.config.resample_interval:
                started = perf_counter() if profile else 0.0
                cmd.resample()
                if profile:
                    profile.record("cmd_resample/" + name, perf_counter() - started)
                self.prev_resample_time[i] = self.env.time_elapsed

            started = perf_counter() if profile else 0.0
            cmd.update()
            if profile:
                profile.record("cmd_update/" + name, perf_counter() - started)

    def get_command(self, name: str) -> torch.Tensor:
        """Get the command tensor by name"""
        for cmd_name, cmd_instance in self.command_instances:
            if cmd_name == name:
                return cmd_instance.command
        raise ValueError(f"Command '{name}' not found in CommandManager")
    
    def visualize_commands(self, visualizer: MujocoVisualizer):
        """Visualize commands in the environment"""
        for cmd_name, cmd_instance in self.command_instances:
            if hasattr(cmd_instance, 'visualize'):
                cmd_instance.visualize(visualizer)
