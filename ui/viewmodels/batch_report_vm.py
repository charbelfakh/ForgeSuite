"""ViewModel for batch pipeline inspection + report export.

Owns the background batch worker (per MVVM: VM owns workers, view stays thin).
The batch run, verdict aggregation, and report writing all live in Qt-free
``core`` (``core.pipeline.batch`` + ``core.export`` / ``core.report_pdf``); this
VM only orchestrates threading and surfaces signals.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal

from core.pipeline.batch import list_images_in_folder, write_batch_report
from core.pipeline.graph import PipelineGraph
from ui.workers import PipelineBatchWorker

LOG = logging.getLogger("forgestation")


class BatchReportViewModel(QObject):
    """Discover images, run a pipeline over them, and export a report."""

    progress = Signal(int, int)
    row_ready = Signal(int, object)
    finished = Signal(object)  # BatchRunResult
    failed = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._worker: PipelineBatchWorker | None = None
        self._cancel_event: threading.Event | None = None

    # --- Qt-free orchestration (directly unit-testable) --------------------

    def discover_images(self, folder: str | Path) -> list[str]:
        """Return the image files a batch run would process for *folder*."""
        return list_images_in_folder(folder)

    def export_report(
        self,
        results: Any,
        output_dir: str | Path,
        job_metadata: dict[str, Any],
        *,
        write_pdf: bool = False,
    ) -> dict[str, str]:
        """Write the report folder; returns the artifacts written.

        When *write_pdf* is True but reportlab is unavailable, the CSV/manifest are
        still written and the PDF is skipped (recorded under ``pdf_error``).
        """
        if not write_pdf:
            return write_batch_report(results, output_dir, job_metadata, write_pdf=False)

        try:
            return write_batch_report(results, output_dir, job_metadata, write_pdf=True)
        except Exception as exc:  # reportlab missing or PDF build failure
            from core.report_pdf import PdfExportError

            if not isinstance(exc, PdfExportError):
                raise
            LOG.warning("PDF report skipped: %s", exc)
            artifacts = write_batch_report(results, output_dir, job_metadata, write_pdf=False)
            artifacts["pdf_error"] = str(exc)
            return artifacts

    # --- threaded batch run ------------------------------------------------

    def is_running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def start_batch(self, graph: PipelineGraph, paths: list[str]) -> None:
        if self.is_running():
            raise RuntimeError("A batch run is already in progress")
        self._cancel_event = threading.Event()
        worker = PipelineBatchWorker(graph, paths, self._cancel_event)
        worker.progress.connect(self.progress)
        worker.row_ready.connect(self.row_ready)
        worker.finished_ok.connect(self._on_finished)
        worker.failed.connect(self._on_failed)
        self._worker = worker
        worker.start()

    def cancel_batch(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()

    def _on_finished(self, outcome: object) -> None:
        self._worker = None
        self._cancel_event = None
        self.finished.emit(outcome)

    def _on_failed(self, message: str) -> None:
        self._worker = None
        self._cancel_event = None
        self.failed.emit(message)
