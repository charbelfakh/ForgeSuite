"""Tests for the debounced live-preview controller."""

from __future__ import annotations

import importlib.util

import pytest


@pytest.fixture(scope="module")
def qapp():
    if importlib.util.find_spec("PySide6") is None:
        pytest.skip("PySide6 not installed")
    import sys

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)
    return app


def _controller(state, *, can_run=True, running=False):
    from PySide6.QtCore import QObject

    from ui.pipeline.live_preview import LivePreviewController

    state.setdefault("runs", 0)
    state.setdefault("stops", 0)
    state["parent"] = QObject()  # keep alive for the controller's lifetime
    return LivePreviewController(
        state["parent"],
        run=lambda: state.__setitem__("runs", state["runs"] + 1),
        is_running=lambda: state.get("running", running),
        stop=lambda: state.__setitem__("stops", state["stops"] + 1),
        can_run=lambda: state.get("can_run", can_run),
    )


def _pump(app, ms: int):
    from PySide6.QtCore import QElapsedTimer

    timer = QElapsedTimer()
    timer.start()
    while timer.elapsed() < ms:
        app.processEvents()


def test_change_triggers_run_when_enabled(qapp):
    state: dict = {}
    ctrl = _controller(state)
    ctrl.notify_changed()
    _pump(qapp, 450)
    assert state["runs"] == 1


def test_disabled_does_not_run(qapp):
    state: dict = {}
    ctrl = _controller(state)
    ctrl.set_enabled(False)
    ctrl.notify_changed()
    _pump(qapp, 450)
    assert state["runs"] == 0


def test_cannot_run_skips(qapp):
    state: dict = {"can_run": False}
    ctrl = _controller(state)
    ctrl.notify_changed()
    _pump(qapp, 450)
    assert state["runs"] == 0


def test_in_flight_run_is_cancelled_then_reruns(qapp):
    state: dict = {"running": True}
    ctrl = _controller(state)
    ctrl.notify_changed()
    _pump(qapp, 450)  # first fire: running → stop + re-arm
    assert state["stops"] >= 1
    assert state["runs"] == 0
    state["running"] = False  # run has wound down
    _pump(qapp, 300)  # retry fires → runs
    assert state["runs"] == 1
