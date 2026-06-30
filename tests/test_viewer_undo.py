"""Unit tests for viewer ROI undo stack."""

from __future__ import annotations

from core.viewer_geometry import NormRect
from core.viewer_undo import RoiUndoStack


def _rect(x: float, y: float, w: float, h: float) -> NormRect:
    return NormRect(x, y, w, h)


def test_undo_stack_push_and_restore_add():
    stack = RoiUndoStack()
    before = [_rect(0.1, 0.1, 0.2, 0.2)]
    stack.push_snapshot(before)
    after = before + [_rect(0.5, 0.5, 0.1, 0.1)]
    restored = stack.undo()
    assert restored == before


def test_undo_stack_restore_delete():
    stack = RoiUndoStack()
    original = [_rect(0.0, 0.0, 0.2, 0.2), _rect(0.3, 0.3, 0.2, 0.2)]
    stack.push_snapshot(original)
    deleted = [original[0]]
    restored = stack.undo()
    assert restored == original
    assert deleted != original


def test_undo_stack_restore_clear():
    stack = RoiUndoStack()
    original = [_rect(0.1, 0.1, 0.2, 0.2), _rect(0.4, 0.4, 0.1, 0.1)]
    stack.push_snapshot(original)
    restored = stack.undo()
    assert restored == original
    assert stack.undo() is None


def test_undo_stack_depth_limit():
    stack = RoiUndoStack()
    for i in range(RoiUndoStack.MAX_DEPTH + 5):
        stack.push_snapshot([_rect(float(i), 0.0, 0.1, 0.1)])
    assert len(stack) == RoiUndoStack.MAX_DEPTH
