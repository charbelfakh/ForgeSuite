"""In-memory undo stack for viewer ROI edits."""

from __future__ import annotations

from core.viewer_geometry import NormRect, norm_rects_to_tuples, tuples_to_norm_rects


class RoiUndoStack:
    MAX_DEPTH = 20

    def __init__(self):
        self._stack: list[list[tuple[float, float, float, float]]] = []

    def __len__(self) -> int:
        return len(self._stack)

    def clear(self) -> None:
        self._stack.clear()

    def push_snapshot(self, rois: list[NormRect]) -> None:
        self._stack.append(norm_rects_to_tuples(rois))
        if len(self._stack) > self.MAX_DEPTH:
            self._stack.pop(0)

    def undo(self) -> list[NormRect] | None:
        if not self._stack:
            return None
        return tuples_to_norm_rects(self._stack.pop())
