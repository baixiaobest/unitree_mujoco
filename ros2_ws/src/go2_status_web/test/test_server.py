from pathlib import Path
from types import SimpleNamespace
import threading
import time

import pytest
from fastapi.testclient import TestClient
from builtin_interfaces.msg import Time
from diagnostic_msgs.msg import DiagnosticStatus, KeyValue

from go2_dds_ros2_bridge_msgs.msg import MonitorDiagnostic, MonitorStatus

from go2_status_web.server import create_app
from go2_status_web.ros_adapter import MonitorRosAdapter


def _bare_adapter():
    """Adapter with just enough state for the message/connection helpers."""
    adapter = object.__new__(MonitorRosAdapter)
    adapter._lock = threading.Lock()
    adapter._latest = {}
    adapter._service_ready = {"stand": False, "lay": False}
    adapter._last_aggregate_at = time.time()
    return adapter


def _set_stamp(message, field, seconds):
    stamp = getattr(message, field)
    stamp.sec = int(seconds)
    stamp.nanosec = int(round((seconds - int(seconds)) * 1e9))


def _diagnostic(name, when, **values):
    entry = MonitorDiagnostic()
    entry.status.name = name
    entry.status.level = DiagnosticStatus.OK
    entry.status.values = [KeyValue(key=key, value=value) for key, value in values.items()]
    _set_stamp(entry, "received_at", when)
    return entry


class FakeRosNode:
    def __init__(self):
        self.last = None

    def snapshot(self):
        return {"posture": {"value": 0}, "connection": {"controller": True, "robot": True}}

    def send_gamepad(self, axes, buttons):
        self.last = (axes, buttons)

    def neutral(self):
        self.last = ([0] * 4, [False] * 16)

    async def posture(self, name):
        return {"success": True, "message": name}

    async def set_mode(self, mode):
        self.mode = mode
        return {"success": True, "message": "mode changed"}


def test_authenticated_control_and_neutral_on_disconnect():
    node = FakeRosNode()
    static_dir = Path(__file__).resolve().parents[1] / "web/dist"
    app = create_app("0123456789abcdef", static_dir, SimpleNamespace(node=node))
    with TestClient(app, base_url="https://testserver") as client:
        assert client.get("/api/status").status_code == 401
        assert client.post("/api/login", json={"token": "wrong"}).status_code == 401
        assert client.post("/api/login", json={"token": "0123456789abcdef"}).status_code == 200
        assert client.get("/api/status").json()["posture"]["value"] == 0
        assert client.post("/api/posture/stand").status_code == 403
        assert client.post("/api/posture/stand", headers={"Origin": "https://testserver"}).json()["success"]
        headers = {"Origin": "https://testserver", "Cookie": f"go2_session={client.cookies.get('go2_session')}"}
        with client.websocket_connect("/ws/gamepad", headers=headers) as ws:
            assert ws.receive_json()["accepted"]
            with client.websocket_connect("/ws/gamepad", headers=headers) as second:
                assert second.receive_json()["accepted"] is False
            ws.send_json({"axes": [0.2, 0, 0, 0], "buttons": [True] + [False] * 15})
            ws.send_json({"type": "set_mode", "mode": 1})
            assert ws.receive_json() == {"type": "mode_result", "success": True, "message": "mode changed"}
            assert node.mode == 1
            assert node.last[1][0] is False
        assert node.last == ([0] * 4, [False] * 16)


def test_diagnostic_level_from_aggregate_entry():
    entry = MonitorDiagnostic()
    entry.status.name = "controller"
    entry.status.level = DiagnosticStatus.WARN
    assert MonitorRosAdapter._status(entry)["level"] == 1


def test_connection_requires_fresh_controller_and_robot_state():
    adapter = _bare_adapter()
    adapter._service_ready = {"stand": True, "lay": False}
    now = time.time()
    adapter._latest = {
        "diagnostics": {"received_at": now, "value": [{"name": "go2_locomotion_controller",
                        "level": 0, "message": "running", "values": {"low_state_fresh": "False"},
                        "received_at": now}]},
    }
    assert adapter.snapshot()["connection"]["controller"]
    assert adapter.snapshot()["connection"]["stand_service"]
    assert not adapter.snapshot()["connection"]["lay_service"]
    assert not adapter.snapshot()["connection"]["robot"]
    adapter._latest["diagnostics"]["value"][0]["values"]["low_state_fresh"] = "True"
    assert adapter.snapshot()["connection"]["robot"]
    adapter._latest["diagnostics"]["value"][0]["received_at"] = now - 2
    assert not adapter.snapshot()["connection"]["controller"]


def test_gamepad_rejected_without_ros_controller():
    node = FakeRosNode()
    node.snapshot = lambda: {"connection": {"controller": False, "robot": False}}
    static_dir = Path(__file__).resolve().parents[1] / "web/dist"
    app = create_app("0123456789abcdef", static_dir, SimpleNamespace(node=node))
    with TestClient(app, base_url="https://testserver") as client:
        client.post("/api/login", json={"token": "0123456789abcdef"})
        headers = {"Origin": "https://testserver", "Cookie": f"go2_session={client.cookies.get('go2_session')}"}
        with client.websocket_connect("/ws/status", headers=headers) as status:
            assert not status.receive_json()["connection"]["controller"]
        with client.websocket_connect("/ws/gamepad", headers=headers) as gamepad:
            assert gamepad.receive_json() == {"accepted": False, "reason": "ROS controller unavailable"}


def test_cookie_survives_restart_with_same_token_but_not_rotation():
    static_dir = Path(__file__).resolve().parents[1] / "web/dist"
    runtime = SimpleNamespace(node=FakeRosNode())
    with TestClient(create_app("0123456789abcdef", static_dir, runtime), base_url="https://testserver") as client:
        assert client.post("/api/login", json={"token": "0123456789abcdef"}).status_code == 200
        cookie = client.cookies.get("go2_session")
    with TestClient(create_app("0123456789abcdef", static_dir, runtime), base_url="https://testserver") as client:
        client.cookies.set("go2_session", cookie)
        assert client.get("/api/status").status_code == 200
    with TestClient(create_app("different-operator-token", static_dir, runtime), base_url="https://testserver") as client:
        client.cookies.set("go2_session", cookie)
        assert client.get("/api/status").status_code == 401


def test_robot_model_assets_require_login_and_are_served_from_description():
    static_dir = Path(__file__).resolve().parents[1] / "web/dist"
    app = create_app("0123456789abcdef", static_dir, SimpleNamespace(node=FakeRosNode()))
    with TestClient(app, base_url="https://testserver") as client:
        assert client.get("/model/urdf/go2_description.urdf").status_code == 401
        client.post("/api/login", json={"token": "0123456789abcdef"})
        assert b'<robot' in client.get("/model/urdf/go2_description.urdf").content
        assert client.get("/model/dae/hip.dae").status_code == 200
        assert client.get("/model/dae/unknown.dae").status_code == 404


def test_inference_test_endpoint_requires_auth_and_origin():
    node = FakeRosNode()
    app = create_app("0123456789abcdef", Path(__file__).resolve().parents[1] / "web/dist", SimpleNamespace(node=node))
    with TestClient(app, base_url="https://testserver") as client:
        assert client.post("/api/posture/test_enable").status_code == 401
        client.post("/api/login", json={"token": "0123456789abcdef"})
        assert client.post("/api/posture/test_enable").status_code == 403
        for name in ("test_enable", "test_disable"):
            result = client.post(f"/api/posture/{name}", headers={"Origin": "https://testserver"})
            assert result.json() == {"success": True, "message": name}


def test_aggregate_stores_only_present_keys():
    adapter = _bare_adapter()
    message = MonitorStatus()
    now = time.time()
    _set_stamp(message, "posture_stamp", now)
    message.posture = 1
    _set_stamp(message, "joints_stamp", now)
    message.joints.name = ["FL_hip_joint"]
    message.joints.position = [0.5]
    adapter._on_monitor_status(message)
    assert set(adapter._latest) == {"posture", "joints"}
    assert adapter._latest["posture"]["value"] == 1
    assert adapter._latest["joints"]["value"] == [
        {"name": "FL_hip_joint", "position": 0.5, "velocity": None}]
    assert adapter._latest["joints"]["received_at"] == pytest.approx(now)


def test_aggregate_uses_per_diagnostic_arrival_time():
    adapter = _bare_adapter()
    now = time.time()
    message = MonitorStatus()
    _set_stamp(message, "diagnostics_stamp", now)
    message.diagnostics = [
        _diagnostic("go2_locomotion_controller", now - 2.0, low_state_fresh="True"),
        _diagnostic("navigation", now, control_rate_hz="50"),
    ]
    adapter._on_monitor_status(message)
    snapshot = adapter.snapshot()
    assert snapshot["connection"]["aggregator"]
    # The aggregate itself is fresh, but the controller entry is two seconds old.
    assert not snapshot["connection"]["controller"]
    assert {item["name"] for item in snapshot["diagnostics"]["value"]} == {
        "go2_locomotion_controller", "navigation"}


def test_connection_reports_silent_aggregator():
    adapter = _bare_adapter()
    adapter._last_aggregate_at = time.time() - 5.0
    snapshot = adapter.snapshot()
    assert not snapshot["connection"]["aggregator"]
    assert "aggregator" in snapshot["connection"]["reason"].lower()


def test_gamepad_publishes_and_records_controller_input_locally():
    adapter = _bare_adapter()
    published = []
    adapter._joy_pub = SimpleNamespace(publish=published.append)
    adapter.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: Time()))
    adapter.send_gamepad([0.25, 0.0, 0.0, 0.0], [True] + [False] * 15)
    assert len(published) == 1
    recorded = adapter._latest["controller_input"]["value"]
    assert recorded["axes"] == [0.25, 0.0, 0.0, 0.0]
    assert recorded["buttons"] == [1] + [0] * 15
    adapter.neutral()
    assert adapter._latest["controller_input"]["value"] == {
        "axes": [0.0] * 4, "buttons": [0] * 16}


def test_status_stream_handles_legacy_uvicorn_browser_disconnect():
    import asyncio
    from unittest.mock import AsyncMock
    from websockets.exceptions import ConnectionClosedOK
    node = FakeRosNode()
    app = create_app("0123456789abcdef", Path(__file__).resolve().parents[1] / "web/dist", SimpleNamespace(node=node))
    with TestClient(app, base_url="https://testserver") as client:
        client.post("/api/login", json={"token": "0123456789abcdef"})
        ws = SimpleNamespace(cookies={"go2_session": client.cookies.get("go2_session")},
                             headers={"origin": "https://testserver", "host": "testserver"},
                             accept=AsyncMock(), send_json=AsyncMock(side_effect=ConnectionClosedOK(None, None)),
                             close=AsyncMock())
        endpoint = next(route.endpoint for route in app.routes if route.path == "/ws/status")
        asyncio.run(endpoint(ws))
        ws.send_json.assert_awaited_once()


def test_gamepad_disconnect_during_acceptance_releases_ownership():
    import asyncio
    from unittest.mock import AsyncMock
    from websockets.exceptions import ConnectionClosedOK
    node = FakeRosNode()
    app = create_app("0123456789abcdef", Path(__file__).resolve().parents[1] / "web/dist", SimpleNamespace(node=node))
    with TestClient(app, base_url="https://testserver") as client:
        client.post("/api/login", json={"token": "0123456789abcdef"})
        ws = SimpleNamespace(cookies={"go2_session": client.cookies.get("go2_session")},
                             headers={"origin": "https://testserver", "host": "testserver"},
                             accept=AsyncMock(), send_json=AsyncMock(side_effect=ConnectionClosedOK(None, None)),
                             close=AsyncMock(side_effect=ConnectionClosedOK(None, None)))
        endpoint = next(route.endpoint for route in app.routes if route.path == "/ws/gamepad")
        asyncio.run(endpoint(ws))
        assert node.last == ([0] * 4, [False] * 16)
        asyncio.run(endpoint(ws))
        assert ws.send_json.await_args.args == ({"accepted": True},)
