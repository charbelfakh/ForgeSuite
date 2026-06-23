"""UI-side pipeline runner with progress callbacks (core executor unchanged)."""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed

from core.pipeline.executor import PipelineExecutionResult, _record_node_timings
from core.pipeline.graph import PipelineGraph
from core.pipeline.node import ToolInferenceNode
from core.pipeline.types import PipelineValue
from ui.pipeline.tool_runtime import tool_for_current_thread


def _collect_inputs(
    graph: PipelineGraph,
    node_id: str,
    outputs: dict[str, dict[str, PipelineValue]],
) -> dict[str, PipelineValue | list[PipelineValue]]:
    node = graph.nodes[node_id]
    collected: dict[str, list[PipelineValue]] = {}
    for edge in graph.incoming_edges(node_id):
        source_outputs = outputs.get(edge.from_node)
        if source_outputs is None or edge.from_port not in source_outputs:
            raise RuntimeError(
                f"Missing upstream output {edge.from_node}.{edge.from_port} "
                f"for node {node_id!r}"
            )
        collected.setdefault(edge.to_port, []).append(source_outputs[edge.from_port])
    resolved: dict[str, PipelineValue | list[PipelineValue]] = {}
    for port_name, values in collected.items():
        resolved[port_name] = values[0] if len(values) == 1 else values
    return resolved


def _mark_downstream_skipped(
    graph: PipelineGraph,
    start_node_id: str,
    skipped: set[str],
    failed: set[str],
) -> None:
    stack = list(graph.successor_ids(start_node_id))
    while stack:
        node_id = stack.pop()
        if node_id in skipped or node_id in failed:
            continue
        skipped.add(node_id)
        stack.extend(graph.successor_ids(node_id))


def _should_skip_node(
    graph: PipelineGraph,
    node_id: str,
    failed: set[str],
    skipped: set[str],
) -> bool:
    for pred in graph.predecessor_ids(node_id):
        if pred in failed or pred in skipped:
            return True
    return False


def execute_with_progress(
    graph: PipelineGraph,
    *,
    on_level_start: Callable[[list[str]], None] | None = None,
    on_node_finished: Callable[[str, dict[str, PipelineValue]], None] | None = None,
    on_node_failed: Callable[[str, Exception], None] | None = None,
    source_values: dict[str, dict[str, PipelineValue]] | None = None,
    max_workers: int | None = None,
    tool_reload_specs: dict[str, tuple[str, str]] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> PipelineExecutionResult:
    """Mirror core.pipeline.executor.execute with UI progress hooks."""
    if tool_reload_specs and max_workers is None:
        max_workers = 1
    graph.detect_cycle()
    levels = graph.compute_levels()
    result = PipelineExecutionResult()
    result._producer_nodes = {edge.from_node for edge in graph.edges}

    for node in graph.nodes.values():
        node.last_run_ms = None

    if source_values:
        for node_id, port_values in source_values.items():
            result.outputs.setdefault(node_id, {}).update(port_values)

    for level_idx, level in enumerate(levels):
        if should_cancel and should_cancel():
            result.cancelled = True
            for remaining_level in levels[level_idx:]:
                for node_id in remaining_level:
                    if (
                        node_id not in result.outputs
                        and node_id not in result.failed_nodes
                        and node_id not in result.skipped_nodes
                    ):
                        result.skipped_nodes.add(node_id)
                        graph.nodes[node_id].last_run_ms = None
            break

        pending: list[str] = []
        for node_id in level:
            if _should_skip_node(graph, node_id, result.failed_nodes, result.skipped_nodes):
                result.skipped_nodes.add(node_id)
                graph.nodes[node_id].last_run_ms = None
            else:
                pending.append(node_id)

        if not pending:
            continue

        if on_level_start is not None:
            on_level_start(list(pending))

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(
                    _run_node,
                    graph,
                    node_id,
                    result.outputs,
                    tool_reload_specs,
                ): node_id
                for node_id in pending
            }
            for future in as_completed(futures):
                node_id = futures[future]
                try:
                    node_outputs = future.result()
                except Exception as exc:
                    graph.nodes[node_id].last_run_ms = None
                    result.failed_nodes.add(node_id)
                    result.errors[node_id] = exc
                    _mark_downstream_skipped(
                        graph, node_id, result.skipped_nodes, result.failed_nodes
                    )
                    if on_node_failed is not None:
                        on_node_failed(node_id, exc)
                else:
                    result.outputs[node_id] = node_outputs
                    if on_node_finished is not None:
                        on_node_finished(node_id, node_outputs)

        if should_cancel and should_cancel():
            result.cancelled = True
            for remaining_level in levels[level_idx + 1 :]:
                for node_id in remaining_level:
                    if (
                        node_id not in result.outputs
                        and node_id not in result.failed_nodes
                        and node_id not in result.skipped_nodes
                    ):
                        result.skipped_nodes.add(node_id)
                        graph.nodes[node_id].last_run_ms = None
            break

    _record_node_timings(graph, result)
    return result


def _run_node(
    graph: PipelineGraph,
    node_id: str,
    outputs: dict[str, dict[str, PipelineValue]],
    tool_reload_specs: dict[str, tuple[str, str]] | None = None,
) -> dict[str, PipelineValue]:
    node = graph.nodes[node_id]
    if tool_reload_specs and node_id in tool_reload_specs and isinstance(node, ToolInferenceNode):
        tool_name, preset = tool_reload_specs[node_id]
        node.loaded_tool = tool_for_current_thread(tool_name, preset)
    inputs = _collect_inputs(graph, node_id, outputs) if node.input_ports else {}
    started = time.perf_counter()
    try:
        node_outputs = node.run(inputs)
    except Exception:
        node.last_run_ms = None
        raise
    node.last_run_ms = (time.perf_counter() - started) * 1000.0
    return node_outputs
