import time
import mujoco
import mujoco.viewer
import threading
import numpy as np
import torch
from threading import Thread

from robot_comm.unitree_sdk2py_bridge import UnitreeSdk2Bridge
from utils.mujoco_visualizer import MujocoVisualizer
from config import SIMULATION_CONFIG as sim_config

class HardwareSimulationEnvironment:
    """Mujoco simulation environment that controls the hardware environment in lock-step"""
    
    def __init__(self, simulator_update_time=None, scene_path=None, state_publish_interval=None):
        """
        simulator_update_time: real time between two simulator step function call.
            this is different from step dt used in the simulation, which is simulated time step.
        """

        self.locker = threading.RLock()
        self.scene_path = scene_path or sim_config["ROBOT_SCENE"]
        self.state_publish_interval = state_publish_interval
        
        # Initialize simulation
        self.mj_model, self.mj_data = self.initialize_simulation()
        
        # Setup viewer
        self.viewer = mujoco.viewer.launch_passive(self.mj_model, self.mj_data)
        
        # Initialize robot bridge
        self.unitree_bridge = self.initialize_robot_bridge()
        
        # Visualization
        self.visualizer = MujocoVisualizer(self.viewer._user_scn)
        
        # Track simulation state
        self.running = False
        self.error = None
        self.elapsed_time = 0
        self.steps = 0

        if simulator_update_time is None:
            self.simulator_update_time = self.mj_model.opt.timestep
        else:
            self.simulator_update_time = simulator_update_time
        
        # The hardware environment will be set from the outside
        self._hardware_env = None  # Use a private attribute for encapsulation

    @property
    def hardware_env(self):
        """Getter for the hardware environment"""
        return self._hardware_env

    @hardware_env.setter
    def hardware_env(self, hardware_env):
        """Setter for the hardware environment"""
        print("Setting hardware environment for lock-step simulation")
        self._hardware_env = hardware_env

    def initialize_simulation(self):
        mj_model = mujoco.MjModel.from_xml_path(self.scene_path)
        mj_data = mujoco.MjData(mj_model)
        mj_model.opt.timestep = sim_config["SIMULATE_DT"]

        # Initialize robot in a laid-down position
        initial_joint_angles = np.array([
            0.0, 1.6, -2.8,  # FR_hip, FR_thigh, FR_calf
            0.0, 1.6, -2.8,  # FL_hip, FL_thigh, FL_calf
            0.0, 1.6, -2.8,  # RR_hip, RR_thigh, RR_calf
            0.0, 1.6, -2.8   # RL_hip, RL_thigh, RL_calf
        ], dtype=np.float32)
        
        height = 0.2
        
        # Set joint angles
        mj_data.qpos[7:7+len(initial_joint_angles)] = initial_joint_angles
        
        # Set base height
        mj_data.qpos[2] = height
        
        return mj_model, mj_data

    def initialize_robot_bridge(self):
        unitree = UnitreeSdk2Bridge(self.mj_model, self.mj_data, self.state_publish_interval)
        if sim_config["PRINT_SCENE_INFORMATION"]:
            unitree.PrintSceneInformation()
        return unitree
        
    def simulation_step(self):
        """Execute one lock-step simulation with hardware environment"""
        with self.locker:
            # First, step MuJoCo simulation
            mujoco.mj_step(self.mj_model, self.mj_data)

        # Run the hardware-environment control logic outside the MuJoCo lock so
        # remote stand-up / lay-down sequences can yield intermediate viewer updates.
        if self.hardware_env:
            self.hardware_env.step()  # This will read state from MuJoCo via RobotCommunication
    
    def create_step_callback(self):
        """Create a callback function that steps the simulation safely"""
        next_step_deadline = time.perf_counter()
        def callback():
            nonlocal next_step_deadline
            with self.locker:
                mujoco.mj_step(self.mj_model, self.mj_data)
                # Update the simulation state counter
                self.steps += 1
                self.elapsed_time += self.simulator_update_time
            # Pace the posture trajectory once per physics step, allowing the
            # viewer to render without adding a second fixed sleep.
            next_step_deadline += self.mj_model.opt.timestep
            now = time.perf_counter()
            if now - next_step_deadline > 0.25:
                next_step_deadline = now
            remaining = next_step_deadline - now
            if remaining > 0:
                time.sleep(remaining)
        return callback
        
    def simulation_thread(self):
        try:
            self._simulation_thread_impl()
        except Exception as exc:
            self.error = exc
            print(f"Simulation failed: {exc}")
        finally:
            self.running = False

    def _simulation_thread_impl(self):
        """Main simulation thread"""
        # Wait for the viewer to initialize
        time.sleep(0.2)
        
        self.elapsed_time = 0.0
        self.steps = 0
        
        if self.hardware_env:
            print("Initializing hardware environment...")
            self.hardware_env.set_posture_motion_step_callback(self.create_step_callback())
            self.hardware_env.initialize_control_session()
        print("Starting lock-step simulation...")
        next_step_deadline = time.perf_counter()
        while self.running and self.viewer.is_running():
            # Execute one simulation step (which also steps the hardware environment)
            self.simulation_step()
                
            # Track elapsed time and steps
            self.elapsed_time += self.mj_model.opt.timestep
            self.steps += 1
            
            # Pace against an absolute deadline so brief scheduling delays do
            # not permanently slow simulated time.
            next_step_deadline += self.simulator_update_time
            now = time.perf_counter()
            if now - next_step_deadline > 0.25:
                next_step_deadline = now
            time_until_next_step = next_step_deadline - now
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)
    
    def debug_visualization(self):
        """Render debug visualizations in the viewer"""
        # If the hardware environment has a command manager, visualize commands
        if self.hardware_env and hasattr(self.hardware_env, '_command_manager'):
            self.hardware_env._command_manager.visualize_commands(self.visualizer)
    
    def viewer_thread(self):
        """Thread for updating the viewer"""
        while self.running and self.viewer.is_running():
            with self.locker:
                self.visualizer.clear_buffer()
                # Add visualization of commands
                self.debug_visualization()
                self.visualizer.render()
                self.viewer.sync()
            time.sleep(sim_config["VIEWER_DT"])
    
    def lay_down_robot(self):
        """Execute lay-down sequence with simulation updates"""
        if self.hardware_env and hasattr(self.hardware_env, 'execute_posture_command'):
            print("Executing lay-down sequence with simulation updates...")
            self.hardware_env.set_posture_motion_step_callback(self.create_step_callback())
            self.hardware_env.execute_posture_command("lay_down")
            return True
        return False
    
    def stand_up_robot(self):
        """Execute stand-up sequence with simulation updates"""
        if self.hardware_env and hasattr(self.hardware_env, 'execute_posture_command'):
            print("Executing stand-up sequence with simulation updates...")
            self.hardware_env.set_posture_motion_step_callback(self.create_step_callback())
            self.hardware_env.execute_posture_command("stand_up")
            return True
        return False
    
    def start(self):
        """Start the simulation threads"""
        if not self.hardware_env:
            print("Warning: No hardware environment set, simulation will run independently")
            
        self.running = True
        self.sim_thread = Thread(target=self.simulation_thread)
        self.view_thread = Thread(target=self.viewer_thread)
        self.sim_thread.start()
        self.view_thread.start()
        print("Lock-step simulation started with MuJoCo viewer")
        
    def pause(self):
        """Stop the simulation threads while retaining DDS for posture motion."""
        self.running = False
        if hasattr(self, 'sim_thread') and self.sim_thread.is_alive():
            self.sim_thread.join()
        if hasattr(self, 'view_thread') and self.view_thread.is_alive():
            self.view_thread.join()

    def stop(self):
        """Stop the simulation and release its DDS and viewer resources."""
        self.pause()
        self.unitree_bridge.close()
        self.viewer.close()
        print("Simulation stopped")
