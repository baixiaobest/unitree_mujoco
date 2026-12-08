"""Exercise the real ROS controller with a compile-time fake robot transport."""
import os
from pathlib import Path
import signal
import subprocess
import time
import pytest
import torch

@pytest.fixture
def runtime(tmp_path, request):
    device = getattr(request, 'param', 'cpu')
    if device == 'cuda' and not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    executable = os.environ.get('GO2_FAKE_CONTROLLER')
    if not executable: pytest.skip('native runtime test executable not built')
    import rclpy
    from std_srvs.srv import Trigger
    from diagnostic_msgs.msg import DiagnosticArray
    from std_msgs.msg import UInt8
    from sensor_msgs.msg import Joy
    from geometry_msgs.msg import TwistStamped
    from go2_dds_ros2_bridge_msgs.msg import LearnedMotion
    from test_native_policy import FixturePolicy
    model = tmp_path/'policy.pt'
    if os.environ.get('GO2_RUNTIME_TEST_MODEL'):
        model = Path(os.environ['GO2_RUNTIME_TEST_MODEL'])
    else:
        torch.jit.script(FixturePolicy()).save(str(model))
    state, packets = tmp_path/'state', tmp_path/'packets'
    state.write_text('0 0 0')
    env = dict(os.environ, GO2_FAKE_STATE=str(state), GO2_FAKE_PACKETS=str(packets))
    os.environ['ROS_DOMAIN_ID'] = str(120 + os.getpid()%50)
    env['ROS_DOMAIN_ID'] = os.environ['ROS_DOMAIN_ID']
    # Foxy's Cyclone RMW translates localhost-only to an interface named
    # 'localhost', rejected by SDK-compatible CycloneDDS 0.10. Isolate by
    # ROS domain instead on Foxy; the transport remains compile-time fake.
    local_only = '0' if os.environ.get('ROS_DISTRO') == 'foxy' else '1'
    env['ROS_LOCALHOST_ONLY'] = local_only
    os.environ['ROS_LOCALHOST_ONLY'] = local_only
    context = rclpy.context.Context()
    rclpy.init(context=context)
    node = rclpy.create_node('native_controller_test', context=context)
    executor = rclpy.executors.SingleThreadedExecutor(context=context)
    executor.add_node(node)
    status = []
    sub = node.create_subscription(DiagnosticArray, '/diagnostics', lambda m: status.append(m.status[0]), 10)
    postures = []
    posture_sub = node.create_subscription(UInt8, '/go2/posture', lambda m: postures.append(m.data), 10)
    modes = []
    mode_sub = node.create_subscription(UInt8, '/go2/locomotion_mode', lambda m: modes.append(m.data), 10)
    joy_pub = node.create_publisher(Joy, '/go2/teleop/joy', 10)
    motion = []
    motion_sub = node.create_subscription(LearnedMotion, '/go2/learned_motion',
        lambda m: motion.append((time.monotonic(), m.tick, m.sequence)), 10)
    nav_pub = node.create_publisher(TwistStamped, '/cmd_vel', 1)
    log = open(tmp_path/'controller.log', 'w+')
    proc = subprocess.Popen([executable, '--ros-args', '-p', f'model_path:={model}', '-p', f'device:={device}'], env=env, stdout=log, stderr=log)
    def spin(predicate, timeout=10):
        end = time.monotonic()+timeout
        while time.monotonic()<end and not predicate():
            if proc.poll() is not None:
                log.flush(); log.seek(0)
                raise AssertionError(log.read())
            executor.spin_once(timeout_sec=.03)
        assert predicate(), 'condition timed out'
    def call(name, timeout=15, wait=True):
        client = node.create_client(Trigger, '/go2/'+name)
        assert client.wait_for_service(timeout_sec=5)
        future = client.call_async(Trigger.Request())
        if not wait: return future
        spin(future.done, timeout)
        result = future.result()
        node.destroy_client(client)
        return result
    def set_state(age=0, tipped=0, speed=0):
        new = tmp_path/'next'
        new.write_text(f'{age} {tipped} {speed}')
        new.replace(state)
    def emitted():
        return [tuple(map(float, line.split())) for line in packets.read_text().splitlines()] if packets.exists() else []
    call.posture = lambda: postures[-1] if postures else None
    call.motion = lambda: motion
    def set_mode(mode):
        from go2_dds_ros2_bridge_msgs.srv import SetLocomotionMode
        client = node.create_client(SetLocomotionMode, '/go2/set_locomotion_mode')
        assert client.wait_for_service(timeout_sec=5)
        request = SetLocomotionMode.Request()
        request.mode = mode
        future = client.call_async(request)
        spin(future.done, 5)
        result = future.result()
        node.destroy_client(client)
        return result
    call.set_mode = set_mode
    def send_nav(values=(.5, .2, .1)):
        msg = TwistStamped()
        msg.twist.linear.x, msg.twist.linear.y, msg.twist.angular.z = values
        nav_pub.publish(msg)
        # Allow the separate controller executor to receive the sample.
        time.sleep(.05)
    call.nav = send_nav
    call.modes = modes
    def send_a():
        msg = Joy()
        msg.axes = [0.0] * 4
        msg.buttons = [1] + [0] * 15
        joy_pub.publish(msg)
    call.send_a = send_a
    try:
        spin(lambda: status and status[-1].message == 'running')
        yield call, set_state, emitted, spin, status
    finally:
        proc.send_signal(signal.SIGINT)
        try: proc.wait(timeout=10)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait()
        executor.remove_node(node); executor.shutdown(); node.destroy_node(); context.shutdown(); log.close()

def test_inference_test_suppresses_motors_and_blocks_postures(runtime):
    call, _, emitted, spin, status = runtime
    assert call('inference_test_enable').success
    spin(lambda: status[-1].message == 'inference_test')
    assert not call('stand_up').success
    assert not call('lay_down_override').success
    assert emitted() == []
    assert call.motion() == []
    assert call('inference_test_disable').success
    assert call('lay_down').success

def test_mode_service_rejects_invalid_and_stale_navigation(runtime):
    call, _, emitted, _, _ = runtime
    assert call.set_mode(0).success
    assert not call.set_mode(1).success
    assert not call.set_mode(255).success
    call.nav()
    assert call.set_mode(1).success
    assert call.set_mode(1).success
    assert call.set_mode(0).success
    assert emitted() == []

def test_ros_navigation_requires_explicit_mode_and_expires(runtime):
    call, _, emitted, spin, _ = runtime
    call.nav()
    spin(lambda: call.modes and call.modes[-1] == 0)
    assert call.set_mode(1).success
    assert call.set_mode(0).success
    time.sleep(.6)
    assert not call.set_mode(1).success
    # Rejected values must not refresh the last accepted command.
    call.nav((float('nan'), 0., 0.))
    assert not call.set_mode(1).success
    call.nav((0., float('inf'), 0.))
    assert not call.set_mode(1).success
    assert call.set_mode(0).success
    assert emitted() == []


def test_joy_button_does_not_switch_mode(runtime):
    call, _, emitted, spin, _ = runtime
    assert call('inference_test_enable').success
    call.nav()
    assert call.set_mode(1).success
    spin(lambda: call.modes and call.modes[-1] == 1)
    start = len(call.modes)
    for _ in range(15):
        call.nav()
        call.send_a()
        spin(lambda: len(call.modes) > start, timeout=2)
        start = len(call.modes)
        assert call.modes[-1] == 1
    assert emitted() == []

def test_emergency_overrides_inference_and_latches(runtime):
    call, _, emitted, spin, status = runtime
    assert call('inference_test_enable').success
    assert call('emergency_damping').success
    spin(lambda: emitted() and status[-1].message == 'damping')
    assert all(kp==0 and kd==1 and q==0 for kp,kd,q in emitted())
    assert not call('stand_up').success
    assert not call('inference_test_enable').success

def test_rollover_damping_and_posture_recovery(runtime):
    call, set_state, emitted, spin, status = runtime
    set_state(tipped=1)
    spin(lambda: status[-1].message == 'damping')
    assert emitted() and all(kp==0 and kd==1 for kp,kd,_ in emitted())
    assert not call('inference_test_enable').success
    # Explicit posture recovery remains available after rollover.
    set_state()
    assert call('lay_down').success

def test_stale_state_fault_and_unsafe_test_entry(runtime):
    call, set_state, emitted, spin, status = runtime
    set_state(age=.4)
    assert not call('inference_test_enable').success
    spin(lambda: 'LowState unavailable' in status[-1].message)
    assert call('emergency_damping').success
    assert emitted()[-1][:2] == (0., 1.)

def test_stand_handoff_and_moving_lay_override(runtime):
    call, set_state, emitted, spin, status = runtime
    assert call('stand_up').success
    spin(lambda: any(kp==30 for kp,_,_ in emitted()))
    assert not call('inference_test_enable').success
    assert call('inference_test_disable').success
    count = len(emitted())
    spin(lambda: len(emitted()) > count+2)
    set_state(speed=.4)
    result = call('lay_down')
    assert not result.success and result.message.startswith('MOVING_CONFIRMATION_REQUIRED')
    assert call('lay_down_override').success
    assert any(kp==40 and kd==1 for kp,kd,_ in emitted())


def test_interrupted_stand_does_not_allow_laid_down_inference_test(runtime):
    import threading
    call, set_state, emitted, spin, status = runtime
    interrupt = threading.Timer(.5, lambda: set_state(age=.4))
    interrupt.start()
    try:
        result = call('stand_up')
    finally:
        interrupt.join()
    assert not result.success
    assert any(kp == 40 for kp, _, _ in emitted())
    # Losing telemetry halfway through standing does not establish a laid-down
    # posture. Fresh telemetry alone must not re-enable the motor-free test.
    set_state()
    assert not call('inference_test_enable').success


@pytest.mark.parametrize('runtime', ['cuda'], indirect=True)
def test_cuda_inference_inside_ros_process(runtime):
    call, _, emitted, spin, status = runtime
    assert call('inference_test_enable').success
    spin(lambda: status[-1].message == 'inference_test')
    assert emitted() == []
    assert call.motion() == []
    assert call('inference_test_disable').success


@pytest.mark.parametrize('command', ['stand_up', 'stand_hold', 'lay_down'])
def test_interrupted_posture_requires_explicit_recovery(runtime, command):
    call, set_state, emitted, spin, status = runtime
    if command == 'lay_down':
        assert call('stand_up').success
    actual = 'stand_up' if command == 'stand_hold' else command
    future = call(actual, wait=False)
    spin(lambda: call.posture() == 4 if command == 'stand_hold' else status[-1].message == actual)
    set_state(age=.4)
    spin(future.done)
    assert not future.result().success
    spin(lambda: status[-1].message == 'recovery_required' and call.posture() == 255)
    assert emitted()[-1][:2] == (0., 1.)
    set_state()
    assert not call('inference_test_enable').success
    before = len(emitted())
    assert call('lay_down_override').success
    # Recovery must execute a trajectory, never the previous laid-down shortcut.
    assert len(emitted()) > before+1400
    assert call('inference_test_enable').success
    assert call('inference_test_disable').success


def test_motion_telemetry_keeps_policy_rate_without_status_timer(runtime):
    call, _, emitted, spin, status = runtime
    assert call('stand_up').success
    spin(lambda: len(call.motion()) >= 40)
    values = call.motion()[-35:]
    sequences = [int(v[2]) for v in values]
    assert all(b-a == 1 for a,b in zip(sequences, sequences[1:]))
    # Motor packet count approximates policy cycles in this steady walking window.
    start_sequence = sequences[-1]
    start_motor = len(emitted())
    spin(lambda: len(emitted()) >= start_motor+35)
    spin(lambda: int(call.motion()[-1][2]) >= start_sequence+34)
    assert int(call.motion()[-1][2])-start_sequence >= 34
