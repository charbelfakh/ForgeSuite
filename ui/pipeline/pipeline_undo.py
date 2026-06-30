"""Snapshot-based undo/redo stack for the pipeline canvas.

Each entry is a plain canvas dict (nodes + edges) captured *before* a
mutation.  Undo restores the previous snapshot; redo restores the snapshot
that was current when undo was called.  The stack caps at MAX_DEPTH entries
so memory stays bounded even on large pipelines.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Signal

if TYPE_CHECKING:
    pass

MAX_DEPTH = 50


class PipelineUndoStack(QObject):
    """Manages undo/redo history for the pipeline canvas."""

    can_undo_changed = Signal(bool)
    can_redo_changed = Signal(bool)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._undo: list[dict] = []   # snapshots before each mutation
        self._redo: list[dict] = []   # snapshots discarded by undo
        self._suppressed = False       # prevent re-entrant pushes during load

    # ── Public API ────────────────────────────────────────────────────────────

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def push(self, snapshot: dict) -> None:
        """Record *snapshot* (state before the upcoming mutation)."""
        if self._suppressed:
            return
        self._undo.append(snapshot)
        if len(self._undo) > MAX_DEPTH:
            self._undo.pop(0)
        if self._redo:
            self._redo.clear()
            self.can_redo_changed.emit(False)
        self.can_undo_changed.emit(True)

    def undo(self, current_snapshot: dict) -> dict | None:
        """Return the snapshot to restore, saving *current_snapshot* for redo.

        Returns None if there is nothing to undo.
        """
        if not self._undo:
            return None
        self._redo.append(current_snapshot)
        snapshot = self._undo.pop()
        self.can_undo_changed.emit(bool(self._undo))
        self.can_redo_changed.emit(True)
        return snapshot

    def redo(self, current_snapshot: dict) -> dict | None:
        """Return the snapshot to restore, saving *current_snapshot* for undo.

        Returns None if there is nothing to redo.
        """
        if not self._redo:
            return None
        self._undo.append(current_snapshot)
        snapshot = self._redo.pop()
        self.can_undo_changed.emit(True)
        self.can_redo_changed.emit(bool(self._redo))
        return snapshot

    def clear(self) -> None:
        had_undo = bool(self._undo)
        had_redo = bool(self._redo)
        self._undo.clear()
        self._redo.clear()
        if had_undo:
            self.can_undo_changed.emit(False)
        if had_redo:
            self.can_redo_changed.emit(False)

    def suppressed(self) -> "_SuppressContext":
        """Context manager: pushes inside are silently ignored.

        Use when loading a document so the load itself is not undoable.
        """
        return _SuppressContext(self)


class _SuppressContext:
    def __init__(self, stack: PipelineUndoStack) -> None:
        self._stack = stack

    def __enter__(self) -> "_SuppressContext":
        self._stack._suppressed = True
        return self

    def __exit__(self, *_) -> None:
        self._stack._suppressed = False
