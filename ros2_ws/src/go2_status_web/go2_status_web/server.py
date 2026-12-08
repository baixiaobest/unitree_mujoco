#!/usr/bin/env python3
"""TLS web server exposing only ROS status, services, and browser Joy input."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import os
import secrets
import time
from pathlib import Path
from urllib.parse import urlparse

import uvicorn
from websockets.exceptions import ConnectionClosed
from ament_index_python.packages import get_package_share_directory
from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from go2_status_web.ros_adapter import RosRuntime


class LoginRequest(BaseModel):
    token: str


def create_app(operator_token: str, static_dir: Path, runtime: RosRuntime) -> FastAPI:
    app = FastAPI(title="Go2 Status Monitor", docs_url=None, redoc_url=None)
    session_lifetime = 12 * 3600
    signing_key = hashlib.sha256(operator_token.encode()).digest()
    control_owner: WebSocket | None = None
    control_lock = asyncio.Lock()

    def authorized(cookie: str | None) -> bool:
        try:
            expiry, nonce, signature = (cookie or "").split(".")
            if int(expiry) <= time.time() or int(expiry) > time.time() + session_lifetime:
                return False
            expected = hmac.new(signing_key, f"{expiry}.{nonce}".encode(), hashlib.sha256).hexdigest()
            return hmac.compare_digest(signature, expected)
        except (ValueError, AttributeError):
            return False

    def check_origin(headers) -> bool:
        origin = headers.get("origin", "")
        return urlparse(origin).netloc == headers.get("host", "") and urlparse(origin).scheme == "https"

    def require_auth(request: Request):
        if not authorized(request.cookies.get("go2_session")):
            raise HTTPException(status_code=401, detail="login required")

    @app.post("/api/login")
    async def login(body: LoginRequest, response: Response):
        if not hmac.compare_digest(body.token, operator_token):
            raise HTTPException(status_code=401, detail="invalid token")
        expiry = str(int(time.time()) + session_lifetime)
        nonce = secrets.token_hex(16)
        signature = hmac.new(signing_key, f"{expiry}.{nonce}".encode(), hashlib.sha256).hexdigest()
        session = f"{expiry}.{nonce}.{signature}"
        response.set_cookie("go2_session", session, secure=True, httponly=True,
                            samesite="strict", max_age=session_lifetime)
        return {"success": True}

    @app.get("/api/status")
    async def status(request: Request):
        require_auth(request)
        return runtime.node.snapshot()

    @app.post("/api/posture/{name}")
    async def posture(name: str, request: Request):
        require_auth(request)
        if not check_origin(request.headers):
            raise HTTPException(status_code=403, detail="invalid origin")
        if name not in ("emergency", "stand", "lay", "lay_override", "test_enable", "test_disable"):
            raise HTTPException(status_code=404, detail="unknown posture command")
        return await runtime.node.posture(name)

    @app.websocket("/ws/status")
    async def status_stream(ws: WebSocket):
        session = ws.cookies.get("go2_session")
        if not authorized(session) or not check_origin(ws.headers):
            await ws.close(code=1008)
            return
        await ws.accept()
        try:
            while True:
                if not authorized(session):
                    await ws.close(code=1008)
                    break
                await ws.send_json(runtime.node.snapshot())
                await asyncio.sleep(0.1)
        except (WebSocketDisconnect, ConnectionClosed, OSError, RuntimeError):
            pass

    @app.websocket("/ws/gamepad")
    async def gamepad_stream(ws: WebSocket):
        nonlocal control_owner
        session = ws.cookies.get("go2_session")
        if not authorized(session) or not check_origin(ws.headers):
            await ws.close(code=1008)
            return
        await ws.accept()
        if not runtime.node.snapshot().get("connection", {}).get("controller", False):
            await ws.send_json({"accepted": False, "reason": "ROS controller unavailable"})
            await ws.close(code=1008)
            return
        async with control_lock:
            if control_owner is not None:
                await ws.send_json({"accepted": False, "reason": "another operator controls the gamepad"})
                await ws.close(code=1008)
                return
            control_owner = ws
        try:
            await ws.send_json({"accepted": True})
            mode_task = None
            async def set_mode(mode):
                result = await runtime.node.set_mode(mode)
                try:
                    await ws.send_json({"type": "mode_result", **result})
                except (WebSocketDisconnect, ConnectionClosed, RuntimeError, OSError):
                    pass
            while True:
                if not authorized(session):
                    break
                if not runtime.node.snapshot().get("connection", {}).get("controller", False):
                    break
                try:
                    sample = await asyncio.wait_for(ws.receive_json(), timeout=1.0)
                except asyncio.TimeoutError:
                    break
                if not isinstance(sample, dict):
                    break
                if sample.get("type") == "set_mode":
                    mode = sample.get("mode")
                    if type(mode) is not int or mode not in (0, 1) or (mode_task and not mode_task.done()):
                        await ws.send_json({"type": "mode_result", "success": False, "message": "invalid or pending mode request"})
                    else:
                        mode_task = asyncio.create_task(set_mode(mode))
                else:
                    buttons = sample.get("buttons")
                    if isinstance(buttons, list) and buttons:
                        buttons = list(buttons)
                        buttons[0] = False
                    runtime.node.send_gamepad(sample.get("axes"), buttons)
        except (WebSocketDisconnect, ConnectionClosed, OSError, ValueError, TypeError):
            pass
        finally:
            runtime.node.neutral()
            async with control_lock:
                if control_owner is ws:
                    control_owner = None
            try:
                await ws.close()
            except (WebSocketDisconnect, ConnectionClosed, RuntimeError, OSError):
                pass

    app.mount("/assets", StaticFiles(directory=static_dir / "assets", follow_symlink=True), name="assets")

    @app.get("/model/{kind}/{filename}")
    async def robot_model(kind: str, filename: str, request: Request):
        require_auth(request)
        if kind == "urdf" and filename == "go2_description.urdf":
            directory = "urdf"
        elif kind == "dae" and filename in {
            "base.dae", "hip.dae", "thigh.dae", "thigh_mirror.dae",
            "calf.dae", "calf_mirror.dae", "foot.dae",
        }:
            directory = "dae"
        else:
            raise HTTPException(status_code=404, detail="unknown robot model asset")
        path = Path(get_package_share_directory("go2_description")) / directory / filename
        return FileResponse(path, media_type="application/xml" if kind == "urdf" else "model/vnd.collada+xml",
                            headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/")
    async def index():
        return FileResponse(static_dir / "index.html")

    return app


def main():
    operator_token = os.environ.get("GO2_MONITOR_TOKEN", "")
    cert = os.environ.get("GO2_MONITOR_TLS_CERT", "")
    key = os.environ.get("GO2_MONITOR_TLS_KEY", "")
    if len(operator_token) < 8:
        raise SystemExit("GO2_MONITOR_TOKEN must contain at least 8 characters")
    if not Path(cert).is_file() or not Path(key).is_file():
        raise SystemExit("GO2_MONITOR_TLS_CERT and GO2_MONITOR_TLS_KEY must name existing files")
    static_dir = Path(get_package_share_directory("go2_status_web")) / "web"
    if not (static_dir / "index.html").is_file():
        raise SystemExit("Web UI missing; build web/ with npm before colcon build")
    runtime = RosRuntime()
    try:
        uvicorn.run(create_app(operator_token, static_dir, runtime), host=os.environ.get("GO2_MONITOR_HOST", "0.0.0.0"),
                    port=int(os.environ.get("GO2_MONITOR_PORT", "8443")), ssl_certfile=cert, ssl_keyfile=key,
                    access_log=False)
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
