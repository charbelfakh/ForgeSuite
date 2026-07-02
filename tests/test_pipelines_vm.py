"""Unit tests for PipelinesViewModel (multi-pipeline workspace, no widgets)."""

from __future__ import annotations

import importlib.util

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("PySide6") is None,
    reason="PySide6 not installed",
)


@pytest.fixture(scope="module")
def qapp():
    import sys

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


class _Spy:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def __call__(self, *args) -> None:
        self.calls.append(args)


def _doc(node_id: str) -> dict:
    return {"nodes": [{"id": node_id, "type": "SourceImageNode", "x": 0, "y": 0, "config": {}}],
            "edges": []}


def _make_vm():
    from ui.viewmodels.pipelines_vm import PipelinesViewModel

    return PipelinesViewModel()


def test_add_activates_and_emits(qapp):
    vm = _make_vm()
    active_spy, list_spy = _Spy(), _Spy()
    vm.activeChanged.connect(active_spy)
    vm.pipelinesChanged.connect(list_spy)

    index = vm.add_pipeline("Pipeline 1", _doc("a"))

    assert index == 0
    assert vm.count == 1
    assert vm.active_index == 0
    assert vm.active_entry.name == "Pipeline 1"
    assert active_spy.calls == [(0,)]
    assert list_spy.calls  # at least one rebuild emitted


def test_next_default_name_skips_existing(qapp):
    vm = _make_vm()
    vm.add_pipeline("Pipeline 1", {})
    vm.add_pipeline("Pipeline 2", {})
    # Counter should jump past the two existing default names.
    assert vm.next_default_name() == "Pipeline 3"


def test_switch_preserves_documents(qapp):
    vm = _make_vm()
    vm.add_pipeline("A", _doc("a"))
    vm.add_pipeline("B", _doc("b"))  # active is now B (index 1)

    # Simulate the window snapshotting the live scene before switching away.
    vm.update_active_document(_doc("b_edited"))
    vm.set_active(0)
    assert vm.active_entry.document == _doc("a")

    vm.set_active(1)
    assert vm.active_entry.document == _doc("b_edited")


def test_set_active_same_index_is_noop(qapp):
    vm = _make_vm()
    vm.add_pipeline("A", {})
    spy = _Spy()
    vm.activeChanged.connect(spy)
    vm.set_active(0)
    assert spy.calls == []  # already active → no re-emit / no scene reload


def test_rename(qapp):
    vm = _make_vm()
    vm.add_pipeline("A", {})
    vm.rename_pipeline(0, "Renamed")
    assert vm.active_entry.name == "Renamed"
    # Blank names are rejected.
    vm.rename_pipeline(0, "   ")
    assert vm.active_entry.name == "Renamed"


def test_remove_keeps_at_least_one(qapp):
    vm = _make_vm()
    vm.add_pipeline("Only", {})
    vm.remove_pipeline(0)
    assert vm.count == 1  # last entry can't be removed


def test_remove_active_reselects_and_emits(qapp):
    vm = _make_vm()
    vm.add_pipeline("A", _doc("a"))
    vm.add_pipeline("B", _doc("b"))
    vm.add_pipeline("C", _doc("c"))  # active = C (index 2)
    spy = _Spy()
    vm.activeChanged.connect(spy)

    vm.remove_pipeline(2)  # remove the active one
    assert vm.count == 2
    assert vm.active_entry.name == "B"  # min(2, len-1) == 1
    assert spy.calls  # a scene reload must be triggered


def test_remove_non_active_keeps_active_identity(qapp):
    vm = _make_vm()
    vm.add_pipeline("A", _doc("a"))
    vm.add_pipeline("B", _doc("b"))  # active = B (index 1)
    spy = _Spy()
    vm.activeChanged.connect(spy)

    vm.remove_pipeline(0)  # remove non-active A
    assert vm.count == 1
    assert vm.active_entry.name == "B"
    assert vm.active_index == 0
    assert spy.calls == []  # active entry unchanged → no scene reload


def test_state_round_trip(qapp):
    vm = _make_vm()
    vm.add_pipeline("A", _doc("a"))
    vm.add_pipeline("B", _doc("b"))
    vm.set_active(0)
    state = vm.to_state()

    restored = _make_vm()
    active_spy = _Spy()
    restored.activeChanged.connect(active_spy)
    restored.load_state(state)

    assert restored.count == 2
    assert restored.active_index == 0
    assert [e.name for e in restored.entries] == ["A", "B"]
    assert restored.entries[0].document == _doc("a")
    assert restored.entries[1].document == _doc("b")
    assert active_spy.calls == [(0,)]  # activates the restored selection


def test_next_default_name_reuses_freed_number(qapp):
    # After deleting "Pipeline 2", a new pipeline should reclaim 2 — not skip to 3.
    vm = _make_vm()
    vm.add_pipeline("Pipeline 1", {})
    vm.add_pipeline("Pipeline 2", {})
    vm.remove_pipeline(1)
    assert vm.next_default_name() == "Pipeline 2"


def test_next_default_name_fills_lowest_gap(qapp):
    vm = _make_vm()
    vm.add_pipeline("Pipeline 1", {})
    vm.add_pipeline("Pipeline 3", {})  # a gap at 2
    assert vm.next_default_name() == "Pipeline 2"
