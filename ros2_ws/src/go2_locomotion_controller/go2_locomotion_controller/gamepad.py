"""Thread-safe browser gamepad sample consumed by the existing command classes."""

from __future__ import annotations

import math
import threading
import time


class BrowserGamepadSource:
    TIMEOUT_SEC = 0.25
    RB_BUTTON = 5

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._axes = (0.0, 0.0, 0.0, 0.0)
        self._buttons = (False,) * 16
        self._received_at = 0.0

    def update(self, axes, buttons) -> None:
        if len(axes) != 4 or len(buttons) < 6:
            return
        values = tuple(float(value) for value in axes)
        if any(not math.isfinite(value) or abs(value) > 1.0 for value in values):
            return
        with self._lock:
            self._axes = values
            self._buttons = tuple(bool(value) for value in buttons)
            self._received_at = time.monotonic()

    def clear(self) -> None:
        with self._lock:
            self._axes = (0.0, 0.0, 0.0, 0.0)
            self._buttons = (False,) * 16
            self._received_at = 0.0

    def snapshot(self) -> tuple[tuple[float, ...], tuple[bool, ...], bool]:
        with self._lock:
            fresh = time.monotonic() - self._received_at <= self.TIMEOUT_SEC
            return self._axes, self._buttons, fresh

    def get_axis(self, index: int) -> float:
        axes, buttons, fresh = self.snapshot()
        if not fresh or not buttons[self.RB_BUTTON] or index >= len(axes):
            return 0.0
        return axes[index]

    def manual_enabled(self) -> bool:
        _, buttons, fresh = self.snapshot()
        return fresh and buttons[self.RB_BUTTON]

    def get_button(self, index: int) -> bool:
        _, buttons, fresh = self.snapshot()
        return fresh and index < len(buttons) and buttons[index]
