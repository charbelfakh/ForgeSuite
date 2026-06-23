"""Pipeline graph execution engine."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

from core.pipeline.graph import PipelineGraph
from core.pipeline.node import Node
from core.pipeline.types import PipelineValue


class PipelineNodeError(RuntimeError):
    """Raised when a node fails during execution."""

    def __init__(self, node_id: str, original: Exception):
        self.node_id = node_id
        self.original = original
        super().__init__(f"Node {node_id!r} failed: {original}")


@dataclass
class PipelineExecutionResult:
    """Result of executing a pipeline graph."""

    outputs: dict[str, dict[str, PipelineValue]] = field(default_factory=dict)
    failed_nodes: set[str] = field(default_factory=set)
    skipped_nodes: set[str] = field(default_factory=set)
    errors: dict[str, Exception] = field(default_factory=dict)
    cancelled: bool = False
    total_last_run_ms: float = 0.0
    node_run_ms: dict[str, float | None] = field(default_factory=dict)
    _producer_nodes: set[str] = field(default_factory=set, repr=False)

    def leaf_outputs(self) -> dict[str, dict[str, PipelineValue]]:
        """Return outputs for nodes with no outgoing edges."""
        leaves = [
            node_id
            for node_id in self.outputs
            if node_id not in self._producer_nodes
        ]
        return {node_id: self.outputs[node_id] for node_id in leaves}


def _collect_inputs(
    graph: PipelineGraph,
    node: Node,
    outputs: dict[str, dict[str, PipelineValue]],
) -> dict[str, PipelineValue | list[PipelineValue]]:
    collected: dict[str, list[PipelineValue]] = {}
    for edge in graph.incoming_edges(node.id):
        source_outputs = outputs.get(edge.from_node)
        if source_outputs is None or edge.from_port not in source_outputs:
            raise RuntimeError(
                f"Missing upstream output {edge.from_node}.{edge.from_port} "
                f"for node {node.id!r}"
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


def _run_node(
    graph: PipelineGraph,
    node_id: str,
    outputs: dict[str, dict[str, PipelineValue]],
) -> dict[str, PipelineValue]:
    node = graph.nodes[node_id]
    inputs = _collect_inputs(graph, node, outputs) if node.input_ports else {}
    started = time.perf_counter()
    try:
        node_outputs = node.run(inputs)
    except Exception:
        node.last_run_ms = None
        raise
    node.last_run_ms = (time.perf_counter() - started) * 1000.0
    return node_outputs


def _record_node_timings(graph: PipelineGraph, result: PipelineExecutionResult) -> None:
    result.node_run_ms = {node_id: node.last_run_ms for node_id, node in graph.nodes.items()}
    result.total_last_run_ms = sum(
        ms for ms in result.node_run_ms.values() if ms is not None
    )


def execute(
    graph: PipelineGraph,
    *,
    source_values: dict[str, dict[str, PipelineValue]] | None = None,
    max_workers: int | None = None,
) -> PipelineExecutionResult:
    """Execute a pipeline graph level-by-level with intra-level parallelism.

    Failure policy (safer default):
    - If a node raises, it is recorded in ``failed_nodes`` / ``errors``.
    - All transitive downstream dependents are marked ``skipped_nodes`` and are
      not executed, preventing partial/wrong inputs from propagating.
    - Independent branches continue; ``execute()`` returns a result object rather
      than raising, so callers can inspect partial outputs and failure sets.
    """
    graph.detect_cycle()
    levels = graph.compute_levels()
    result = PipelineExecutionResult()
    result._producer_nodes = {edge.from_node for edge in graph.edges}

    for node in graph.nodes.values():
        node.last_run_ms = None

    if source_values:
        for node_id, port_values in source_values.items():
            result.outputs.setdefault(node_id, {}).update(port_values)

    for level in levels:
        pending: list[str] = []
        for node_id in level:
            if _should_skip_node(graph, node_id, result.failed_nodes, result.skipped_nodes):
                result.skipped_nodes.add(node_id)
                graph.nodes[node_id].last_run_ms = None
            else:
                pending.append(node_id)

        if not pending:
            continue

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(_run_node, graph, node_id, result.outputs): node_id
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
                else:
                    result.outputs[node_id] = node_outputs

    _record_node_timings(graph, result)
    return result
