"""Background workers shared by Inspect and Pipeline tabs."""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Optional

from PySide6.QtCore import QThread, Signal

from core import USE_DUMMY, NormRect, run_batch
from core.pipeline.batch import run_pipeline_batch
from core.pipeline.executor import PipelineExecutionResult
from core.pipeline.graph import PipelineGraph
from core.tools.base import LoadedTool, ToolLoadContext
from core.tools.registry import get_tool
from ui.pipeline.runner import execute_with_progress

LOG = logging.getLogger("forgestation")


class ImportWarmupWorker(QThread):
    """Pre-import heavy ML stacks so the first pipeline run does not cold-start."""

    def run(self):
        try:
            import torch

            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
            LOG.info("Warmup: torch ready")
        except ImportError:
            pass
        try:
            from ultralytics import YOLO  # noqa: F401

            LOG.info("Warmup: ultralytics ready")
        except ImportError:
            pass


class ModelLoadWorker(QThread):
    progress = Signal(str)
    succeeded = Signal(object)  # LoadedTool
    failed = Signal(str)

    def __init__(self, tool_name: str, preset: str):
        super().__init__()
        self.tool_name = tool_name
        self.preset = preset

    def run(self):
        try:
            LOG.info("Loading model tool=%s preset=%s", self.tool_name, self.preset)
            self.progress.emit("Loading model weights…")
            try:
                import torch

                torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
            except ImportError:
                pass
            loaded = get_tool(self.tool_name).load(ToolLoadContext.from_preset(self.preset))
            self.succeeded.emit(loaded)
        except Exception as e:
            LOG.error(
                "Model load failed tool=%s preset=%s",
                self.tool_name,
                self.preset,
                exc_info=True,
            )
            self.failed.emit(f"{type(e).__name__}: {e}")


class BatchWorker(QThread):
    progress = Signal(int, int)
    row_ready = Signal(int, object)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        loaded_tool: Optional[LoadedTool],
        paths,
        rois_norm: list[NormRect],
        threshold,
        cancel_event: threading.Event,
    ):
        super().__init__()
        self.loaded_tool = loaded_tool
        self.paths = paths
        self.rois_norm = rois_norm
        self.threshold = threshold
        self.cancel_event = cancel_event

    def run(self):
        try:
            LOG.info(
                "Batch started images=%d rois=%d threshold=%.6f",
                len(self.paths),
                len(self.rois_norm),
                self.threshold,
            )
            outcome = run_batch(
                self.loaded_tool,
                self.paths,
                self.rois_norm,
                self.threshold,
                use_dummy=USE_DUMMY,
                should_cancel=self.cancel_event.is_set,
                on_image=lambda i, result: self.row_ready.emit(i, result),
                on_progress=lambda done, total: self.progress.emit(done, total),
            )
            self.finished_ok.emit(outcome)
        except ValueError as e:
            LOG.error("Batch failed before processing", exc_info=True)
            self.failed.emit(f"{type(e).__name__}: {e}")
        except Exception as e:
            LOG.error("Batch failed", exc_info=True)
            self.failed.emit(f"{type(e).__name__}: {e}")


class PipelineRunWorker(QThread):
    """Long-lived executor thread that keeps per-thread model caches warm."""

    level_started = Signal(list)
    node_finished = Signal(str, object, object)
    node_failed = Signal(str, str)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._job: tuple[
            PipelineGraph,
            dict[str, tuple[str, str]] | None,
            threading.Event,
            int,
        ] | None = None
        self._shutdown = False
        self._busy = False

    def is_busy(self) -> bool:
        with self._lock:
            return self._busy or self._job is not None

    def submit(
        self,
        graph: PipelineGraph,
        tool_reload_specs: dict[str, tuple[str, str]] | None,
        *,
        start_delay_ms: int = 0,
    ) -> threading.Event:
        cancel_event = threading.Event()
        with self._condition:
            if self._shutdown:
                raise RuntimeError("Pipeline executor is shutting down")
            if self._job is not None or self._busy:
                raise RuntimeError("Pipeline executor is busy")
            self._job = (graph, tool_reload_specs, cancel_event, max(0, int(start_delay_ms)))
            self._condition.notify()
        return cancel_event

    def request_cancel(self, cancel_event: threading.Event | None) -> None:
        if cancel_event is not None:
            cancel_event.set()

    def shutdown(self, *, timeout_ms: int = 5000) -> None:
        with self._condition:
            self._shutdown = True
            self._condition.notify()
        self.wait(timeout_ms)

    def run(self):
        LOG.info("Pipeline executor thread started")
        while True:
            with self._condition:
                while self._job is None and not self._shutdown:
                    self._condition.wait()
                if self._shutdown:
                    break
                graph, tool_reload_specs, cancel_event, start_delay_ms = self._job
                self._job = None
                self._busy = True

            try:
                if start_delay_ms > 0:
                    remaining_ms = start_delay_ms
                    while remaining_ms > 0 and not cancel_event.is_set():
                        step_ms = min(remaining_ms, 50)
                        time.sleep(step_ms / 1000.0)
                        remaining_ms -= step_ms
                if cancel_event.is_set():
                    result = PipelineExecutionResult(outputs={}, cancelled=True)
                    self.finished_ok.emit(result)
                    continue
                result = execute_with_progress(
                    graph,
                    on_level_start=lambda node_ids: self.level_started.emit(node_ids),
                    on_node_finished=lambda node_id, outputs: self.node_finished.emit(
                        node_id,
                        outputs,
                        graph.nodes[node_id].last_run_ms,
                    ),
                    on_node_failed=lambda node_id, exc: self.node_failed.emit(
                        node_id, f"{type(exc).__name__}: {exc}"
                    ),
                    tool_reload_specs=tool_reload_specs,
                    should_cancel=cancel_event.is_set,
                )
                if cancel_event.is_set():
                    result.cancelled = True
                self.finished_ok.emit(result)
            except Exception as exc:
                LOG.error("Pipeline run failed", exc_info=True)
                self.failed.emit(f"{type(exc).__name__}: {exc}")
            finally:
                with self._condition:
                    self._busy = False

        LOG.info("Pipeline executor thread stopped")


class PipelineBatchWorker(QThread):
    """Run a pipeline graph over a folder of images on a background thread."""

    progress = Signal(int, int)
    row_ready = Signal(int, object)  # (index, ImageResult)
    finished_ok = Signal(object)  # BatchRunResult
    failed = Signal(str)

    def __init__(
        self,
        graph: PipelineGraph,
        paths,
        cancel_event: threading.Event,
    ):
        super().__init__()
        self.graph = graph
        self.paths = list(paths)
        self.cancel_event = cancel_event

    def run(self):
        try:
            LOG.info("Pipeline batch started images=%d", len(self.paths))
            outcome = run_pipeline_batch(
                self.graph,
                self.paths,
                should_cancel=self.cancel_event.is_set,
                on_image=lambda i, result: self.row_ready.emit(i, result),
                on_progress=lambda done, total: self.progress.emit(done, total),
            )
            self.finished_ok.emit(outcome)
        except Exception as exc:  # noqa: BLE001 — surfaced to the UI as a failure message
            LOG.error("Pipeline batch failed", exc_info=True)
            self.failed.emit(f"{type(exc).__name__}: {exc}")
