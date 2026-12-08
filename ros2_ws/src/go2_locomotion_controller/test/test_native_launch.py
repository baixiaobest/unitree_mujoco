"""Backend selection must not silently start the wrong executable."""
import importlib.util
from pathlib import Path
import sys
import pytest

@pytest.fixture
def launch_module(monkeypatch, tmp_path):
    import launch
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root/'go2_dds_ros2_bridge'))
    path = Path(__file__).resolve().parents[1]/'launch/controller.launch.py'
    spec = importlib.util.spec_from_file_location('native_launch_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'get_package_share_directory', lambda _: str(tmp_path))
    monkeypatch.setattr(module, '_default_model_path', lambda: '/model.pt')
    import ament_index_python.packages
    monkeypatch.setattr(ament_index_python.packages, 'get_package_prefix', lambda _: str(tmp_path))
    monkeypatch.setattr(module, 'shared_imu_node', lambda *args, **kwargs: kwargs)
    context = launch.LaunchContext()
    defaults = {'backend':'python', 'run_mode':'hardware', 'model_path':'/model.pt', 'policy_mode':'velocity_control', 'device':'', 'rate':'50', 'kp':'30', 'kd':'.5', 'dds_domain_id':'', 'dds_interface':'', 'logging':'false', 'log_dir':'/tmp', 'cpu_affinity':'', 'imu_cpu_affinity':'', 'imu_bridge_config':'', 'sim_scene_path':'', 'input_source':'browser', 'monitor_imu_topic':'/go2/monitor/imu', 'monitor_imu_rate':'20'}
    context.launch_configurations.update(defaults)
    return module, context, tmp_path

def test_python_simulation_preserved(launch_module):
    module, context, _ = launch_module
    context.launch_configurations['run_mode']='simulation'
    nodes = module._nodes(context)
    assert nodes[1]['backend']=='python'

def test_locomotion_backend_defaults_to_cpp(launch_module):
    module, context, _ = launch_module
    args = module.generate_launch_description().entities
    backend = next(arg for arg in args if getattr(arg, 'name', None) == 'backend')
    assert ''.join(part.perform(context) for part in backend.default_value) == 'cpp'

@pytest.mark.parametrize('change', [{'run_mode':'simulation'}, {'policy_mode':'position_control'}])
def test_cpp_rejects_unsupported_modes(launch_module,change):
    module, context, _ = launch_module
    context.launch_configurations.update(backend='cpp', **change)
    with pytest.raises(ValueError,match='hardware.*velocity_control'):
        module._nodes(context)

def test_cpp_requires_built_executable(launch_module):
    module, context, _ = launch_module
    context.launch_configurations['backend']='cpp'
    with pytest.raises(ValueError,match='GO2_BUILD_CPP_CONTROLLER'):
        module._nodes(context)

def test_cpp_rejects_local_gamepad(launch_module):
    module, context, _ = launch_module
    context.launch_configurations.update(backend='cpp', input_source='local')
    with pytest.raises(ValueError, match='input_source:=browser'):
        module._nodes(context)

def test_cpp_selects_native_bridge(launch_module):
    module, context, path = launch_module
    executable=path/'lib/go2_locomotion_controller/controller_cpp'
    executable.parent.mkdir(parents=True)
    executable.touch()
    context.launch_configurations['backend']='cpp'
    nodes=module._nodes(context)
    assert nodes[1]['backend']=='cpp'
    assert ''.join(x.perform(context) for x in nodes[0].cmd[0][0].executable) == 'controller_cpp'
