"""Pipeline graph helpers for partial runs and image resolution."""

from __future__ import annotations

from core.pipeline.serialization import PipelineDocument, SerializedEdge


def ancestor_node_ids(edges: list[SerializedEdge], target_id: str) -> set[str]:
    """Return the target node and all transitive upstream dependencies."""
    predecessors: dict[str, set[str]] = {}
    for edge in edges:
        predecessors.setdefault(edge.to_node, set()).add(edge.from_node)

    allowed = {target_id}
    stack = list(predecessors.get(target_id, ()))
    while stack:
        node_id = stack.pop()
        if node_id in allowed:
            continue
        allowed.add(node_id)
        stack.extend(predecessors.get(node_id, ()))
    return allowed


def filter_document_to_ancestors(doc: PipelineDocument, target_id: str) -> PipelineDocument:
    """Keep only nodes and edges required to execute up to target_id."""
    allowed = ancestor_node_ids(doc.edges, target_id)
    nodes = [node for node in doc.nodes if node.id in allowed]
    edges = [
        edge
        for edge in doc.edges
        if edge.from_node in allowed and edge.to_node in allowed
    ]
    return PipelineDocument(version=doc.version, nodes=nodes, edges=edges)
