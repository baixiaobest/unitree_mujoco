from pathlib import Path
from types import SimpleNamespace
import threading
import time

from fastapi.testclient import TestClient
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus

from go2_status_web.server import create_app
from go2_status_web.ros_adapter import MonitorRosAdapter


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


def test_diagnostic_level_from_ros_byte():
    message = DiagnosticArray()
    status = DiagnosticStatus()
    status.name = "controller"
    status.level = DiagnosticStatus.WARN
    message.status = [status]
    assert MonitorRosAdapter._diagnostics(message)[0]["level"] == 1


def test_connection_requires_fresh_controller_and_robot_state():
    adapter = object.__new__(MonitorRosAdapter)
    adapter._lock = threading.Lock()
    adapter._stand = SimpleNamespace(service_is_ready=lambda: True)
    adapter._lay = SimpleNamespace(service_is_ready=lambda: True)
    now = time.time()
    adapter._latest = {
        "diagnostics": {"received_at": now, "value": [{"name": "go2_locomotion_controller",
                        "level": 0, "message": "running", "values": {"low_state_fresh": "False"},
                        "received_at": now}]},
    }
    assert adapter.snapshot()["connection"]["controller"]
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


def test_telemetry_coalesces_before_conversion_and_preserves_arrival_time():
    adapter = object.__new__(MonitorRosAdapter)
    adapter._lock = threading.Lock()
    adapter._latest = {}
    adapter._pending = {}
    converted = []
    def convert(msg):
        converted.append(msg)
        return msg
    callback = adapter._receive_latest('imu', convert)
    for value in range(100):
        callback(value)
    assert converted == []
    arrival = adapter._pending['imu'][2]
    adapter._flush_telemetry()
    assert converted == [99]
    assert adapter._latest['imu'] == {'value': 99, 'received_at': arrival}
    adapter._flush_telemetry()
    assert converted == [99]  # Idle timer never refreshes stale telemetry.


def test_telemetry_preserves_distinct_diagnostic_publishers():
    adapter = object.__new__(MonitorRosAdapter)
    adapter._lock = threading.Lock()
    adapter._latest = {}
    adapter._pending = {}
    callback = adapter._receive_latest('diagnostics', adapter._diagnostics)
    for name in ('controller', 'navigation', 'controller'):
        msg = DiagnosticArray()
        status = DiagnosticStatus()
        status.name = name
        msg.status = [status]
        callback(msg)
    adapter._flush_telemetry()
    assert {v['name'] for v in adapter._latest['diagnostics']['value']} == {'controller', 'navigation'}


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
