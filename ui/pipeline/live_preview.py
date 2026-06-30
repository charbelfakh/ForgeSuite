"""Debounced live-preview controller for the pipeline canvas.

When enabled, edits to the pipeline (parameter tweaks, wiring, add/remove) trigger
a debounced re-run so the result panel and verdict banner update in near real time.
It reuses the existing async run path entirely — it only decides *when* to run.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QObject, QTimer

_DEBOUNCE_MS = 250
_BUSY_RETRY_MS = 150


class LivePreviewController(QObject):
    """Coalesces rapid edits into a single re-run; cancels any in-flight run first."""

    def __init__(
        self,
        parent: QObject,
        *,
        run: Callable[[], None],
        is_running: Callable[[], bool],
        stop: Callable[[], None],
        can_run: Callable[[], bool],
    ):
        super().__init__(parent)
        self._run = run
        self._is_running = is_running
        self._stop = stop
        self._can_run = can_run
        self._enabled = True
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._fire)

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        if not self._enabled:
            self._timer.stop()
        elif self._can_run():
            self._timer.start(_DEBOUNCE_MS)

    def notify_changed(self) -> None:
        """Call on any pipeline edit; (re)starts the debounce window."""
        if self._enabled and self._can_run():
            self._timer.start(_DEBOUNCE_MS)

    def _fire(self) -> None:
        if not self._enabled or not self._can_run():
            return
        if self._is_running():
            # Cancel the stale run, then retry shortly once it has wound down.
            self._stop()
            self._timer.start(_BUSY_RETRY_MS)
            return
        self._run()
