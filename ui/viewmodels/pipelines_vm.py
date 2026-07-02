"""ViewModel for the open-pipelines list (multi-pipeline workspace).

Source of truth for *which* pipelines are open, their names, their serialized
canvas documents, and which one is active. The live editing surface stays a
single :class:`~ui.pipeline.canvas.PipelineCanvasScene` in ``PipelineWindow``;
switching pipelines snapshots the live scene into the active entry here and loads
the newly selected entry's document back into the scene.

Qt-free apart from the ``QObject``/``Signal`` machinery inherited from
``BaseViewModel`` (per the ViewModel layering rule: QtCore only).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from PySide6.QtCore import QObject, Signal

from ui.viewmodels.base import BaseViewModel


@dataclass
class PipelineEntry:
    """One open pipeline: a name plus a canvas-shaped document.

    ``document`` matches :meth:`PipelineCanvasScene.to_canvas_dict` — a dict with
    ``"nodes"`` and ``"edges"`` lists. ``path`` is the file it was loaded from /
    last saved to (``None`` for new or example pipelines).
    """

    pid: str
    name: str
    document: dict = field(default_factory=dict)
    path: str | None = None


class PipelinesViewModel(BaseViewModel):
    """Ordered list of open pipelines with a single active selection."""

    #: Emitted with ``list[tuple[pid, name]]`` whenever the list membership or a
    #: name changes, so the panel can rebuild its rows.
    pipelinesChanged = Signal(object)
    #: Emitted with the new active index whenever the active pipeline changes.
    #: The window listens to this to swap the live scene.
    activeChanged = Signal(int)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._entries: list[PipelineEntry] = []
        self._active_index: int = -1

    # ── read-only state ──────────────────────────────────────────────────────
    @property
    def entries(self) -> list[PipelineEntry]:
        return list(self._entries)

    @property
    def count(self) -> int:
        return len(self._entries)

    @property
    def active_index(self) -> int:
        return self._active_index

    @property
    def active_entry(self) -> PipelineEntry | None:
        if 0 <= self._active_index < len(self._entries):
            return self._entries[self._active_index]
        return None

    def next_default_name(self) -> str:
        """Return ``"Pipeline N"`` with the lowest N not currently in use.

        Numbers freed by removing a pipeline are reused, so deleting "Pipeline 2"
        and adding a new one yields "Pipeline 2" again rather than skipping to 3.
        """
        existing = {entry.name for entry in self._entries}
        n = 1
        while f"Pipeline {n}" in existing:
            n += 1
        return f"Pipeline {n}"

    # ── mutations ────────────────────────────────────────────────────────────
    def add_pipeline(
        self,
        name: str | None,
        document: dict | None = None,
        path: str | None = None,
        *,
        activate: bool = True,
    ) -> int:
        """Append a pipeline; return its index. Activates it when asked (or if
        it is the first one)."""
        entry = PipelineEntry(
            pid=uuid.uuid4().hex,
            name=(name or self.next_default_name()),
            document=dict(document or {}),
            path=path,
        )
        self._entries.append(entry)
        index = len(self._entries) - 1
        self._emit_pipelines_changed()
        if activate or self._active_index < 0:
            self._set_active_internal(index, force=True)
        return index

    def remove_pipeline(self, index: int) -> None:
        """Remove the pipeline at *index*. No-op if it is the last remaining one."""
        if not (0 <= index < len(self._entries)) or len(self._entries) <= 1:
            return
        removing_active = index == self._active_index
        active_entry = self.active_entry
        del self._entries[index]
        if removing_active:
            # Reselect a neighbour and force a scene reload for the new active one.
            new_active = min(index, len(self._entries) - 1)
            self._active_index = -1
            self._emit_pipelines_changed()
            self._set_active_internal(new_active, force=True)
        else:
            # The active pipeline is unchanged; just fix its index by identity so
            # no scene reload (and no result clear) happens.
            self._active_index = self._entries.index(active_entry)
            self._emit_pipelines_changed()

    def rename_pipeline(self, index: int, name: str) -> None:
        name = (name or "").strip()
        if not (0 <= index < len(self._entries)) or not name:
            return
        if self._entries[index].name == name:
            return
        self._entries[index].name = name
        self._emit_pipelines_changed()

    def set_active(self, index: int) -> None:
        if 0 <= index < len(self._entries):
            self._set_active_internal(index)

    def update_active_document(self, document: dict) -> None:
        """Snapshot the live scene's document into the active entry."""
        entry = self.active_entry
        if entry is not None:
            entry.document = dict(document or {})

    def set_active_path(self, index: int, path: str | None) -> None:
        if 0 <= index < len(self._entries):
            self._entries[index].path = path

    # ── persistence ──────────────────────────────────────────────────────────
    def to_state(self) -> dict:
        """Serialize the workspace to a JSON-safe dict for QSettings."""
        return {
            "active": self._active_index,
            "pipelines": [
                {"name": entry.name, "document": entry.document, "path": entry.path}
                for entry in self._entries
            ],
        }

    def load_state(self, state: dict) -> None:
        """Replace the workspace from a :meth:`to_state` dict and activate its
        saved selection (emits ``pipelinesChanged`` then ``activeChanged``)."""
        pipelines = (state or {}).get("pipelines") or []
        self._entries = [
            PipelineEntry(
                pid=uuid.uuid4().hex,
                name=str(item.get("name") or "Pipeline"),
                document=dict(item.get("document") or {}),
                path=item.get("path"),
            )
            for item in pipelines
        ]
        self._active_index = -1
        self._emit_pipelines_changed()
        if self._entries:
            active = (state or {}).get("active", 0)
            if not isinstance(active, int) or not (0 <= active < len(self._entries)):
                active = 0
            self._set_active_internal(active, force=True)

    # ── internals ────────────────────────────────────────────────────────────
    def _set_active_internal(self, index: int, *, force: bool = False) -> None:
        if index == self._active_index and not force:
            return
        self._active_index = index
        self.activeChanged.emit(index)

    def _emit_pipelines_changed(self) -> None:
        self.pipelinesChanged.emit([(e.pid, e.name) for e in self._entries])
