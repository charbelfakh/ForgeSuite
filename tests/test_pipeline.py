"""Tests for the pipeline orchestration engine."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from core import NormRect, crop_norm, verdict_passed
from core.pipeline.executor import execute
from core.pipeline.graph import (
    Edge,
    PipelineCycleError,
    PipelineGraph,
    PipelineGraphError,
)
from core.pipeline.node import (
    CombineNode,
    ConstantThresholdNode,
    CropNode,
    Node,
    RoiRectangleNode,
    ScoreOutputNode,
    SourceImageNode,
    ThresholdVerdictNode,
    ToolInferenceNode,
)
from core.pipeline.types import PipelineTypeError, PipelineValue
from core.tools.base import ToolLoadContext
from core.tools.registry import get_tool


def _solid_bgr(h: int = 64, w: int = 64, value: int = 128) -> np.ndarray:
    return np.full((h, w, 3), value, dtype=np.uint8)


def _varied_bgr(h: int = 64, w: int = 64) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, : w // 2] = 40
    img[:, w // 2 :] = 220
    return img


def _dummy_score(image: np.ndarray) -> float:
    tool = get_tool("Dummy").load(ToolLoadContext.from_preset("default"))
    crop = crop_norm(image, _default_roi())
    assert crop is not None
    score, _ = tool.infer(crop)
    return float(score)


def _default_roi() -> NormRect:
    return NormRect(0.1, 0.1, 0.6, 0.6)


def _add_crop_nodes(graph: PipelineGraph, roi: NormRect, *, crop_id: str = "crop", roi_id: str = "roi") -> None:
    graph.add_node(RoiRectangleNode(roi_id, roi))
    graph.add_node(CropNode(crop_id))


def _wire_crop(graph: PipelineGraph, src_id: str, roi_id: str, crop_id: str) -> None:
    graph.add_edge(Edge(src_id, "image", crop_id, "image"))
    graph.add_edge(Edge(src_id, "image", roi_id, "image"))
    graph.add_edge(Edge(roi_id, "roi", crop_id, "roi"))


class RecordStartNode(Node):
    """Test probe that records node start order and satisfied predecessors."""

    _log: list[tuple[str, tuple[str, ...]]] = []
    _lock = threading.Lock()

    def __init__(self, node_id: str, input_ports: dict[str, str] | None = None):
        super().__init__(
            node_id,
            node_id,
            input_ports or {},
            {"passthrough": "passthrough"},
        )

    @classmethod
    def reset(cls) -> None:
        with cls._lock:
            cls._log.clear()

    @classmethod
    def entries(cls) -> list[tuple[str, tuple[str, ...]]]:
        with cls._lock:
            return list(cls._log)

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        preds = tuple(sorted(inputs.keys()))
        with self._lock:
            self._log.append((self.id, preds))
        token = next(iter(inputs.values())) if inputs else PipelineValue("passthrough", self.id)
        if isinstance(token, list):
            token = token[0]
        return {"passthrough": PipelineValue("passthrough", token.data)}


class FailingNode(Node):
    def __init__(self, node_id: str):
        super().__init__(node_id, node_id, {"image": "image"}, {"image": "image"})

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        raise RuntimeError("boom")


class MinimalNode(Node):
    def __init__(self, node_id: str, inputs: dict[str, str], outputs: dict[str, str]):
        super().__init__(node_id, node_id, inputs, outputs)

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        return {
            name: PipelineValue(kind, f"{self.id}:{name}")
            for name, kind in self.output_ports.items()
        }


def test_sequential_chain_produces_final_score():
    image = _solid_bgr()
    roi = _default_roi()
    tool = get_tool("Dummy").load(ToolLoadContext.from_preset("default"))

    graph = PipelineGraph()
    graph.add_node(SourceImageNode("src", image))
    _add_crop_nodes(graph, roi)
    graph.add_node(ToolInferenceNode("infer", tool))
    graph.add_node(ConstantThresholdNode("thr", 0.5))
    graph.add_node(ThresholdVerdictNode("verdict", threshold=0.5))

    _wire_crop(graph, "src", "roi", "crop")
    graph.add_edge(Edge("crop", "image", "infer", "image"))
    graph.add_edge(Edge("infer", "score", "verdict", "score"))
    graph.add_edge(Edge("thr", "threshold", "verdict", "threshold"))

    result = execute(graph)
    score = result.outputs["infer"]["score"].data
    passed = result.outputs["verdict"]["verdict"].data
    assert isinstance(score, float)
    assert passed is verdict_passed(score, 0.5)
    assert not result.failed_nodes
    assert not result.skipped_nodes
    assert result.total_last_run_ms >= 0
    for node_id in ("src", "roi", "crop", "infer", "thr", "verdict"):
        assert graph.nodes[node_id].last_run_ms is not None
        assert graph.nodes[node_id].last_run_ms >= 0
    assert result.node_run_ms[node_id] == graph.nodes[node_id].last_run_ms
    assert result.total_last_run_ms == sum(
        ms for ms in result.node_run_ms.values() if ms is not None
    )


def test_execute_records_runtime_for_failed_and_skipped_nodes():
    image = _solid_bgr()
    roi = _default_roi()

    graph = PipelineGraph()
    graph.add_node(SourceImageNode("src", image))
    _add_crop_nodes(graph, roi)
    graph.add_node(FailingNode("fail"))
    graph.add_node(ToolInferenceNode("downstream", get_tool("Dummy").load(ToolLoadContext.from_preset("default"))))

    _wire_crop(graph, "src", "roi", "crop")
    graph.add_edge(Edge("crop", "image", "fail", "image"))
    graph.add_edge(Edge("fail", "image", "downstream", "image"))

    result = execute(graph)
    assert graph.nodes["src"].last_run_ms is not None
    assert graph.nodes["crop"].last_run_ms is not None
    assert graph.nodes["fail"].last_run_ms is None
    assert graph.nodes["downstream"].last_run_ms is None
    assert result.node_run_ms["fail"] is None
    assert result.node_run_ms["downstream"] is None
    assert result.total_last_run_ms == (
        graph.nodes["src"].last_run_ms
        + graph.nodes["roi"].last_run_ms
        + graph.nodes["crop"].last_run_ms
    )


@pytest.mark.parametrize(
    "threshold_a, threshold_b, expected_pass",
    [
        (0.99, 0.99, True),
        (0.01, 0.01, False),
        (0.99, 0.01, False),
    ],
)
def test_parallel_branches_combine_verdict(threshold_a, threshold_b, expected_pass):
    image = _varied_bgr()
    score = _dummy_score(image)
    roi = _default_roi()
    tool_a = get_tool("Dummy").load(ToolLoadContext.from_preset("default"))
    tool_b = get_tool("Dummy").load(ToolLoadContext.from_preset("default"))

    graph = PipelineGraph()
    graph.add_node(SourceImageNode("src", image))
    _add_crop_nodes(graph, roi)
    graph.add_node(ToolInferenceNode("infer_a", tool_a))
    graph.add_node(ToolInferenceNode("infer_b", tool_b))
    graph.add_node(ConstantThresholdNode("thr_a", threshold_a))
    graph.add_node(ConstantThresholdNode("thr_b", threshold_b))
    graph.add_node(ThresholdVerdictNode("verdict_a", threshold=threshold_a))
    graph.add_node(ThresholdVerdictNode("verdict_b", threshold=threshold_b))
    graph.add_node(CombineNode("combine", mode="any_defect"))

    _wire_crop(graph, "src", "roi", "crop")
    graph.add_edge(Edge("crop", "image", "infer_a", "image"))
    graph.add_edge(Edge("crop", "image", "infer_b", "image"))
    graph.add_edge(Edge("infer_a", "score", "verdict_a", "score"))
    graph.add_edge(Edge("infer_b", "score", "verdict_b", "score"))
    graph.add_edge(Edge("thr_a", "threshold", "verdict_a", "threshold"))
    graph.add_edge(Edge("thr_b", "threshold", "verdict_b", "threshold"))
    graph.add_edge(Edge("verdict_a", "verdict", "combine", "verdict_a"))
    graph.add_edge(Edge("verdict_b", "verdict", "combine", "verdict_b"))

    result = execute(graph)
    branch_a = result.outputs["verdict_a"]["verdict"].data
    branch_b = result.outputs["verdict_b"]["verdict"].data
    assert branch_a is verdict_passed(score, threshold_a)
    assert branch_b is verdict_passed(score, threshold_b)
    assert result.outputs["combine"]["verdict"].data is (branch_a and branch_b)
    assert result.outputs["combine"]["verdict"].data is expected_pass


class _ConstVerdictNode(Node):
    """Test-only source emitting a fixed verdict on a single output port."""

    def __init__(self, node_id: str, passed: bool):
        super().__init__(node_id, "Const Verdict", {}, {"verdict": "verdict"})
        self._passed = bool(passed)

    def run(self, inputs):
        return {"verdict": PipelineValue("verdict", self._passed)}


@pytest.mark.parametrize(
    "mode, branch_a, branch_b, expected",
    [
        ("all_pass", True, True, True),
        ("all_pass", True, False, False),
        ("all_pass", False, False, False),
        ("any_pass", True, False, True),
        ("any_pass", False, False, False),
        ("any_defect", True, False, False),  # legacy alias → all_pass (AND)
    ],
)
def test_combine_verdict_modes(mode, branch_a, branch_b, expected):
    graph = PipelineGraph()
    graph.add_node(_ConstVerdictNode("va", branch_a))
    graph.add_node(_ConstVerdictNode("vb", branch_b))
    graph.add_node(CombineNode("combine", mode=mode))
    graph.add_edge(Edge("va", "verdict", "combine", "verdict_a"))
    graph.add_edge(Edge("vb", "verdict", "combine", "verdict_b"))

    result = execute(graph)
    assert result.outputs["combine"]["verdict"].data is expected


def test_cycle_detection_raises_before_execution():
    graph = PipelineGraph()
    graph.add_node(MinimalNode("a", {"in": "token"}, {"out": "token"}))
    graph.add_node(MinimalNode("b", {"in": "token"}, {"out": "token"}))
    graph.add_node(MinimalNode("c", {"in": "token"}, {"out": "token"}))
    graph.add_edge(Edge("a", "out", "b", "in"))
    graph.add_edge(Edge("b", "out", "c", "in"))
    graph.add_edge(Edge("c", "out", "a", "in"))

    with pytest.raises(PipelineCycleError):
        graph.compute_levels()


def test_failed_node_skips_dependents():
    image = _solid_bgr()
    roi = _default_roi()

    graph = PipelineGraph()
    graph.add_node(SourceImageNode("src", image))
    _add_crop_nodes(graph, roi)
    graph.add_node(FailingNode("fail"))
    graph.add_node(ToolInferenceNode("downstream", get_tool("Dummy").load(ToolLoadContext.from_preset("default"))))

    _wire_crop(graph, "src", "roi", "crop")
    graph.add_edge(Edge("crop", "image", "fail", "image"))
    graph.add_edge(Edge("fail", "image", "downstream", "image"))

    result = execute(graph)
    assert "fail" in result.failed_nodes
    assert "downstream" in result.skipped_nodes
    assert "crop" in result.outputs
    assert "downstream" not in result.outputs


def test_failure_does_not_affect_independent_sibling_branch():
    image = _varied_bgr()
    score = _dummy_score(image)
    roi = _default_roi()
    threshold = 0.5
    tool = get_tool("Dummy").load(ToolLoadContext.from_preset("default"))

    graph = PipelineGraph()
    graph.add_node(SourceImageNode("src", image))
    _add_crop_nodes(graph, roi)
    graph.add_node(FailingNode("fail"))
    graph.add_node(ToolInferenceNode("infer", tool))
    graph.add_node(ConstantThresholdNode("thr", threshold))
    graph.add_node(ThresholdVerdictNode("verdict", threshold=threshold))
    graph.add_node(ToolInferenceNode("fail_after", get_tool("Dummy").load(ToolLoadContext.from_preset("default"))))

    _wire_crop(graph, "src", "roi", "crop")
    graph.add_edge(Edge("crop", "image", "fail", "image"))
    graph.add_edge(Edge("crop", "image", "infer", "image"))
    graph.add_edge(Edge("infer", "score", "verdict", "score"))
    graph.add_edge(Edge("thr", "threshold", "verdict", "threshold"))
    graph.add_edge(Edge("fail", "image", "fail_after", "image"))

    result = execute(graph)
    expected_verdict = verdict_passed(score, threshold)

    assert "fail" in result.failed_nodes
    assert "fail_after" in result.skipped_nodes
    assert "infer" in result.outputs
    assert "verdict" in result.outputs
    assert "fail_after" not in result.outputs

    leaves = result.leaf_outputs()
    assert "verdict" in leaves
    assert "fail" not in leaves
    assert "fail_after" not in leaves
    assert leaves["verdict"]["verdict"].data is expected_verdict
    assert result.outputs["infer"]["score"].data == score


def test_compute_levels_directly():
    graph = PipelineGraph()
    graph.add_node(MinimalNode("a", {}, {"out": "token"}))
    graph.add_node(MinimalNode("b", {}, {"out": "token"}))
    graph.add_node(MinimalNode("c", {"in": "token"}, {"out": "token"}))
    graph.add_node(MinimalNode("d", {"in": "token"}, {"out": "token"}))
    graph.add_node(MinimalNode("e", {"left": "token", "right": "token"}, {"out": "token"}))
    graph.add_edge(Edge("a", "out", "c", "in"))
    graph.add_edge(Edge("b", "out", "d", "in"))
    graph.add_edge(Edge("c", "out", "e", "left"))
    graph.add_edge(Edge("d", "out", "e", "right"))

    levels = graph.compute_levels()
    assert levels[0] == ["a", "b"]
    assert set(levels[1]) == {"c", "d"}
    assert levels[2] == ["e"]


def test_execution_respects_dependency_levels():
    RecordStartNode.reset()
    graph = PipelineGraph()
    graph.add_node(RecordStartNode("a"))
    graph.add_node(RecordStartNode("b"))
    graph.add_node(RecordStartNode("c", {"upstream": "passthrough"}))
    graph.add_node(RecordStartNode("d", {"upstream": "passthrough"}))
    graph.add_node(RecordStartNode("e", {"left": "passthrough", "right": "passthrough"}))

    graph.add_edge(Edge("a", "passthrough", "c", "upstream"))
    graph.add_edge(Edge("b", "passthrough", "d", "upstream"))
    graph.add_edge(Edge("c", "passthrough", "e", "left"))
    graph.add_edge(Edge("d", "passthrough", "e", "right"))

    execute(graph)
    starts = [node_id for node_id, _ in RecordStartNode.entries()]
    assert starts.index("a") < starts.index("c")
    assert starts.index("b") < starts.index("d")
    assert starts.index("c") < starts.index("e")
    assert starts.index("d") < starts.index("e")


def test_edge_kind_mismatch_rejected():
    graph = PipelineGraph()
    graph.add_node(SourceImageNode("src", _solid_bgr()))
    graph.add_node(ScoreOutputNode("score_out"))
    with pytest.raises(PipelineTypeError):
        graph.add_edge(Edge("src", "image", "score_out", "score"))


def test_duplicate_input_port_rejected():
    graph = PipelineGraph()
    graph.add_node(SourceImageNode("src", _solid_bgr()))
    graph.add_node(CropNode("crop"))
    graph.add_node(RoiRectangleNode("roi", _default_roi()))
    _wire_crop(graph, "src", "roi", "crop")
    graph.add_node(ToolInferenceNode("infer", get_tool("Dummy").load(ToolLoadContext.from_preset("default"))))
    graph.add_edge(Edge("crop", "image", "infer", "image"))
    with pytest.raises(PipelineGraphError):
        graph.add_edge(Edge("crop", "image", "infer", "image"))
