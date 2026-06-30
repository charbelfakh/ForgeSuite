"""Tests for the PASS/DEFECT result-panel banner state."""

from __future__ import annotations

from core.pipeline.types import PipelineValue
from ui.viewmodels.pipeline_result import verdict_banner_state


def _outputs(*verdicts: bool) -> dict[str, dict[str, PipelineValue]]:
    return {
        f"v{i}": {"verdict": PipelineValue("verdict", v)}
        for i, v in enumerate(verdicts)
    }


def test_no_verdict_hides_banner():
    state = verdict_banner_state({"n": {"image": PipelineValue("image", None)}})
    assert state.visible is False


def test_single_pass():
    state = verdict_banner_state(_outputs(True))
    assert state.visible and state.passed and state.text == "PASS"


def test_single_defect():
    state = verdict_banner_state(_outputs(False))
    assert state.visible and not state.passed and state.text == "DEFECT"


def test_all_must_pass():
    assert verdict_banner_state(_outputs(True, True)).passed is True
    assert verdict_banner_state(_outputs(True, False)).passed is False
