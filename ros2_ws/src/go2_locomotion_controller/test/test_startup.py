"""Native runtime must load before ROS and control workers start."""
from unittest.mock import Mock

import pytest

from go2_locomotion_controller import controller_node


def test_runtime_preloads_before_ros_and_node(monkeypatch):
    events = []
    node = Mock()
    executor = Mock()
    monkeypatch.setattr(controller_node, "_preload_control_runtime", lambda: events.append("runtime"))
    monkeypatch.setattr(controller_node.rclpy, "init", lambda: events.append("ros"))
    monkeypatch.setattr(controller_node.rclpy, "try_shutdown", Mock())

    def make_node():
        events.append("node")
        return node

    monkeypatch.setattr(controller_node, "ControllerNode", make_node)
    monkeypatch.setattr(controller_node, "MultiThreadedExecutor", lambda **kwargs: executor)
    controller_node.main()
    assert events == ["runtime", "ros", "node"]
    executor.spin.assert_called_once()
    node.close.assert_called_once()


def test_import_failure_does_not_start_ros_or_controller(monkeypatch):
    def fail():
        raise ImportError("missing native runtime")

    monkeypatch.setattr(controller_node, "_preload_control_runtime", fail)
    ros_init, node = Mock(), Mock()
    monkeypatch.setattr(controller_node.rclpy, "init", ros_init)
    monkeypatch.setattr(controller_node, "ControllerNode", node)
    with pytest.raises(ImportError, match="missing native runtime"):
        controller_node.main()
    ros_init.assert_not_called()
    node.assert_not_called()
