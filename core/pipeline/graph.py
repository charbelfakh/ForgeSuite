"""Pipeline graph structure, validation, and topological levels."""

from __future__ import annotations

from dataclasses import dataclass

from core.pipeline.node import Node
from core.pipeline.types import ANY_KIND, PipelineTypeError, validate_value_kind


class PipelineCycleError(ValueError):
    """Raised when the pipeline graph contains a directed cycle."""


class PipelineGraphError(ValueError):
    """Raised for invalid graph wiring or references."""


@dataclass(frozen=True)
class Edge:
    from_node: str
    from_port: str
    to_node: str
    to_port: str


class PipelineGraph:
    def __init__(self):
        self.nodes: dict[str, Node] = {}
        self.edges: list[Edge] = []

    def add_node(self, node: Node) -> None:
        if node.id in self.nodes:
            raise PipelineGraphError(f"Duplicate node id: {node.id!r}")
        self.nodes[node.id] = node

    def add_edge(self, edge: Edge) -> None:
        if edge.from_node not in self.nodes:
            raise PipelineGraphError(f"Unknown from_node: {edge.from_node!r}")
        if edge.to_node not in self.nodes:
            raise PipelineGraphError(f"Unknown to_node: {edge.to_node!r}")
        from_node = self.nodes[edge.from_node]
        to_node = self.nodes[edge.to_node]
        if edge.from_port not in from_node.output_ports:
            raise PipelineGraphError(
                f"Node {edge.from_node!r} has no output port {edge.from_port!r}"
            )
        if edge.to_port not in to_node.input_ports:
            raise PipelineGraphError(
                f"Node {edge.to_node!r} has no input port {edge.to_port!r}"
            )
        output_kind = from_node.output_ports[edge.from_port]
        input_kind = to_node.input_ports[edge.to_port]
        # An "any" port on either side is a wildcard (e.g. Display Output).
        if output_kind != input_kind and ANY_KIND not in (output_kind, input_kind):
            raise PipelineTypeError(
                f"Edge {edge.from_node}.{edge.from_port} -> {edge.to_node}.{edge.to_port} "
                f"kind mismatch: {output_kind!r} -> {input_kind!r}"
            )
        for existing in self.edges:
            if existing.to_node == edge.to_node and existing.to_port == edge.to_port:
                from core.pipeline.specs import input_port_occupied_error

                raise PipelineGraphError(
                    input_port_occupied_error(
                        edge.to_node,
                        edge.to_port,
                        to_node_type=to_node.name,
                    )
                )
        self.edges.append(edge)

    def incoming_edges(self, node_id: str) -> list[Edge]:
        return [edge for edge in self.edges if edge.to_node == node_id]

    def outgoing_edges(self, node_id: str) -> list[Edge]:
        return [edge for edge in self.edges if edge.from_node == node_id]

    def predecessor_ids(self, node_id: str) -> set[str]:
        return {edge.from_node for edge in self.incoming_edges(node_id)}

    def successor_ids(self, node_id: str) -> set[str]:
        return {edge.to_node for edge in self.outgoing_edges(node_id)}

    def detect_cycle(self) -> None:
        """Raise PipelineCycleError if the graph contains a cycle."""
        indegree = {node_id: 0 for node_id in self.nodes}
        for edge in self.edges:
            indegree[edge.to_node] += 1

        ready = [node_id for node_id, degree in indegree.items() if degree == 0]
        visited = 0
        queue = list(ready)
        while queue:
            node_id = queue.pop()
            visited += 1
            for edge in self.outgoing_edges(node_id):
                indegree[edge.to_node] -= 1
                if indegree[edge.to_node] == 0:
                    queue.append(edge.to_node)
        if visited != len(self.nodes):
            raise PipelineCycleError("Pipeline graph contains a cycle")

    def compute_levels(self) -> list[list[str]]:
        """Return topological levels for parallel execution."""
        self.detect_cycle()
        remaining_indegree = {node_id: 0 for node_id in self.nodes}
        for edge in self.edges:
            remaining_indegree[edge.to_node] += 1

        levels: list[list[str]] = []
        current = sorted(
            node_id for node_id, degree in remaining_indegree.items() if degree == 0
        )
        while current:
            levels.append(current)
            next_level: list[str] = []
            for node_id in current:
                for edge in self.outgoing_edges(node_id):
                    remaining_indegree[edge.to_node] -= 1
                    if remaining_indegree[edge.to_node] == 0:
                        next_level.append(edge.to_node)
            current = sorted(next_level)
        return levels
