#!/usr/bin/env python3
"""Manual smoke test for the pipeline engine.

Run from the repo root:
    python scripts/smoke_test_pipeline.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import NormRect, verdict_passed
from core.pipeline.executor import execute
from core.pipeline.graph import Edge, PipelineGraph
from core.pipeline.node import (
    CombineNode,
    ConstantThresholdNode,
    CropNode,
    RoiRectangleNode,
    SourceImageNode,
    ThresholdVerdictNode,
    ToolInferenceNode,
)
from core.tools.base import ToolLoadContext
from core.tools.registry import get_tool


def build_graph() -> PipelineGraph:
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    roi = NormRect(0.15, 0.15, 0.55, 0.55)
    threshold_a = 0.99
    threshold_b = 0.01

    tool_a = get_tool("Dummy").load(ToolLoadContext.from_preset("default"))
    tool_b = get_tool("Dummy").load(ToolLoadContext.from_preset("default"))

    graph = PipelineGraph()
    graph.add_node(SourceImageNode("src", image))
    graph.add_node(RoiRectangleNode("roi", roi))
    graph.add_node(CropNode("crop"))
    graph.add_node(ToolInferenceNode("infer_a", tool_a))
    graph.add_node(ToolInferenceNode("infer_b", tool_b))
    graph.add_node(ConstantThresholdNode("thr_a", threshold_a))
    graph.add_node(ConstantThresholdNode("thr_b", threshold_b))
    graph.add_node(ThresholdVerdictNode("verdict_a", threshold=threshold_a))
    graph.add_node(ThresholdVerdictNode("verdict_b", threshold=threshold_b))
    graph.add_node(CombineNode("combine", mode="all_pass"))

    graph.add_edge(Edge("src", "image", "crop", "image"))
    graph.add_edge(Edge("src", "image", "roi", "image"))
    graph.add_edge(Edge("roi", "roi", "crop", "roi"))
    graph.add_edge(Edge("crop", "image", "infer_a", "image"))
    graph.add_edge(Edge("crop", "image", "infer_b", "image"))
    graph.add_edge(Edge("infer_a", "score", "verdict_a", "score"))
    graph.add_edge(Edge("infer_b", "score", "verdict_b", "score"))
    graph.add_edge(Edge("thr_a", "threshold", "verdict_a", "threshold"))
    graph.add_edge(Edge("thr_b", "threshold", "verdict_b", "threshold"))
    graph.add_edge(Edge("verdict_a", "verdict", "combine", "verdict_a"))
    graph.add_edge(Edge("verdict_b", "verdict", "combine", "verdict_b"))
    return graph


def _level_index(levels: list[list[str]], node_id: str) -> int | None:
    for index, level in enumerate(levels):
        if node_id in level:
            return index
    return None


def main() -> int:
    graph = build_graph()
    levels = graph.compute_levels()

    print("=== Topological levels ===")
    for index, level in enumerate(levels):
        print(f"  level {index}: {level}")

    infer_a_level = _level_index(levels, "infer_a")
    infer_b_level = _level_index(levels, "infer_b")
    if infer_a_level is not None and infer_a_level == infer_b_level:
        print(
            f"\ninfer_a and infer_b share level {infer_a_level} "
            "-> proof they were scheduled to run concurrently."
        )

    print("\n=== Executing pipeline ===")
    started = time.perf_counter()
    result = execute(graph)
    elapsed = time.perf_counter() - started
    print(f"execute() took {elapsed:.4f}s")

    print("\n=== Execution result ===")
    print(f"failed_nodes:  {sorted(result.failed_nodes) or '(none)'}")
    print(f"skipped_nodes: {sorted(result.skipped_nodes) or '(none)'}")

    print("\nleaf_outputs():")
    for node_id, ports in sorted(result.leaf_outputs().items()):
        for port_name, value in ports.items():
            print(f"  {node_id}.{port_name}: kind={value.kind!r}, data={value.data!r}")

    combine = result.leaf_outputs().get("combine", {}).get("verdict")
    branch_a = result.outputs.get("verdict_a", {}).get("verdict")
    branch_b = result.outputs.get("verdict_b", {}).get("verdict")
    score = result.outputs.get("infer_a", {}).get("score")
    if combine and branch_a and branch_b and score:
        print("\n=== Sanity check ===")
        print(f"  dummy score: {score.data:.6f}")
        print(f"  verdict_a (thr=0.99): {branch_a.data}")
        print(f"  verdict_b (thr=0.01): {branch_b.data}")
        print(f"  combined (all_pass): {combine.data}")
        expected = branch_a.data and branch_b.data
        print(f"  expected combined: {expected}")
        assert combine.data is expected

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
