import time

from go2_locomotion_controller.gamepad import BrowserGamepadSource


def test_browser_gamepad_requires_rb_and_fresh_samples():
    source = BrowserGamepadSource()
    buttons = [False] * 16
    buttons[0] = True
    source.update([0.5, -0.5, 0.25, 0.0], buttons)
    assert source.get_axis(0) == 0.0
    assert source.get_button(0)
    buttons[5] = True
    source.update([0.5, -0.5, 0.25, 0.0], buttons)
    assert source.get_axis(0) == 0.5
    assert source.manual_enabled()
    source._received_at = time.monotonic() - 0.3
    assert source.get_axis(0) == 0.0
    assert not source.get_button(0)
    assert not source.manual_enabled()


def test_bad_gamepad_sample_does_not_refresh_input():
    source = BrowserGamepadSource()
    source.update([float("nan"), 0, 0, 0], [True] * 16)
    assert not source.manual_enabled()
