"""Base ViewModel helpers shared across tabs."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QObject, Qt, QThread


class BaseViewModel(QObject):
    """Common QObject base with QThread worker lifecycle helpers."""

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._worker_thread: QThread | None = None
        self._worker: QObject | None = None

    def running_worker(self) -> QThread | None:
        thread = self._worker_thread
        if thread is not None and thread.isRunning():
            return thread
        return None

    def _run_thread_worker(
        self,
        worker: QObject,
        *,
        run_slot: Callable[[], None],
        progress_slot: Callable | None = None,
        finished_slot: Callable | None = None,
        failed_slot: Callable | None = None,
    ) -> None:
        """Move *worker* onto a QThread, connect signals, and start."""
        if self.running_worker() is not None:
            raise RuntimeError("A worker is already running")

        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(run_slot)

        if progress_slot is not None and hasattr(worker, "progress"):
            worker.progress.connect(  # type: ignore[attr-defined]
                progress_slot,
                Qt.ConnectionType.QueuedConnection,
            )

        if finished_slot is not None and hasattr(worker, "finished"):
            worker.finished.connect(  # type: ignore[attr-defined]
                finished_slot,
                Qt.ConnectionType.QueuedConnection,
            )
            worker.finished.connect(thread.quit)  # type: ignore[attr-defined]

        if failed_slot is not None and hasattr(worker, "failed"):
            worker.failed.connect(  # type: ignore[attr-defined]
                failed_slot,
                Qt.ConnectionType.QueuedConnection,
            )
            worker.failed.connect(thread.quit)  # type: ignore[attr-defined]

        thread.finished.connect(self._cleanup_worker_thread)

        self._worker_thread = thread
        self._worker = worker
        thread.start()

    def _cleanup_worker_thread(self) -> None:
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None
        if self._worker_thread is not None:
            self._worker_thread.deleteLater()
            self._worker_thread = None
