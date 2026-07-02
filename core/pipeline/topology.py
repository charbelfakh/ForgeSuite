"""Graph topology helpers for pipeline documents (Qt-free)."""

from __future__ import annotations

import numpy as np

from core.pipeline.serialization import SerializedEdge, SerializedNode
from core.pipeline.specs import get_node_spec
from core.roi import (
    ROI_COMBINE_NODE,
    combine_roi_configs,
    crop_from_roi_config,
    is_roi_node_type,
    is_roi_source_node_type,
    normalize_roi_config,
)


def upstream_node_ids(edges: list[SerializedEdge], start_id: str) -> list[str]:
    """Return *start_id* followed by upstream nodes, nearest first."""
    predecessors: dict[str, list[str]] = {}
    for edge in edges:
        predecessors.setdefault(edge.to_node, []).append(edge.from_node)

    order = [start_id]
    seen = {start_id}
    queue = list(predecessors.get(start_id, ()))
    while queue:
        node_id = queue.pop(0)
        if node_id in seen:
            continue
        seen.add(node_id)
        order.append(node_id)
        queue.extend(predecessors.get(node_id, ()))
    return order


def terminal_node_ids(
    nodes: list[SerializedNode], edges: list[SerializedEdge]
) -> list[str]:
    """Return ids of *end* nodes — those with no outgoing edge — in document order.

    Matches the executor's leaf definition (a node that produces no edge). These
    are the pipeline's end modules whose results drive the result panel.
    """
    producers = {edge.from_node for edge in edges}
    return [node.id for node in nodes if node.id not in producers]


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


def resolve_wired_roi_config(
    nodes_by_id: dict[str, SerializedNode],
    edges: list[SerializedEdge],
    node_id: str,
    *,
    _visited: set[str] | None = None,
) -> dict:
    """Resolve the ROI config produced by a wired ROI source node."""
    if _visited is None:
        _visited = set()
    if node_id in _visited:
        raise ValueError(f"Cycle detected while resolving ROI from node {node_id!r}")
    _visited.add(node_id)

    node = nodes_by_id.get(node_id)
    if node is None:
        raise ValueError(f"Unknown node: {node_id!r}")

    if is_roi_node_type(node.type):
        return normalize_roi_config(node.config)

    if node.type == ROI_COMBINE_NODE:
        roi_a_edge = next(
            (edge for edge in edges if edge.to_node == node_id and edge.to_port == "roi_a"),
            None,
        )
        roi_b_edge = next(
            (edge for edge in edges if edge.to_node == node_id and edge.to_port == "roi_b"),
            None,
        )
        if roi_a_edge is None or roi_b_edge is None:
            raise ValueError(
                f"ROI Combine node {node_id!r} needs both roi_a and roi_b inputs wired."
            )
        roi_a = resolve_wired_roi_config(
            nodes_by_id, edges, roi_a_edge.from_node, _visited=_visited
        )
        roi_b = resolve_wired_roi_config(
            nodes_by_id, edges, roi_b_edge.from_node, _visited=_visited
        )
        mode = str(node.config.get("mode", "intersection"))
        return combine_roi_configs(roi_a, roi_b, mode=mode)

    raise ValueError(
        f"Cannot resolve ROI from node {node_id!r} ({node.type})."
    )


def _resolve_image_from_node(
    nodes_by_id: dict[str, SerializedNode],
    edges: list[SerializedEdge],
    node_id: str,
    source_images: dict[str, np.ndarray],
) -> np.ndarray:
    node = nodes_by_id.get(node_id)
    if node is None:
        raise ValueError(f"Unknown node: {node_id!r}")

    if node.type == "SourceImageNode":
        image = source_images.get(node_id)
        if image is None or not isinstance(image, np.ndarray):
            raise ValueError(
                f"Could not resolve image from Source Image node {node_id!r}."
            )
        return image

    if node.type == "CropNode":
        image_edge = next(
            (edge for edge in edges if edge.to_node == node_id and edge.to_port == "image"),
            None,
        )
        roi_edge = next(
            (edge for edge in edges if edge.to_node == node_id and edge.to_port == "roi"),
            None,
        )
        if image_edge is None:
            raise ValueError(f"Crop node {node_id!r} has no wired image input.")
        if roi_edge is None:
            raise ValueError(f"Crop node {node_id!r} has no wired ROI input.")
        parent = _resolve_image_from_node(
            nodes_by_id, edges, image_edge.from_node, source_images
        )
        roi_node = nodes_by_id.get(roi_edge.from_node)
        if roi_node is None or not is_roi_source_node_type(roi_node.type):
            raise ValueError(f"Crop node {node_id!r} ROI input must come from an ROI module.")
        roi_config = resolve_wired_roi_config(nodes_by_id, edges, roi_edge.from_node)
        return crop_from_roi_config(parent, roi_config)

    # Any image→image node (Fixture, Blur, Morphology, Threshold, Contrast, …)
    # resolves to the image wired into its own ``image`` input. This lets pickers
    # (caliper/colour zone) see a base image through transform nodes; the actual
    # transform is reflected once the pipeline has run (see run-output preference).
    try:
        spec = get_node_spec(node.type)
    except KeyError:
        spec = {"inputs": {}, "outputs": {}}
    if "image" in spec.get("inputs", {}) and "image" in spec.get("outputs", {}):
        image_edge = next(
            (edge for edge in edges if edge.to_node == node_id and edge.to_port == "image"),
            None,
        )
        if image_edge is None:
            raise ValueError(f"{node.type} {node_id!r} has no wired image input.")
        return _resolve_image_from_node(
            nodes_by_id, edges, image_edge.from_node, source_images
        )

    raise ValueError(
        f"Cannot resolve image from upstream node {node_id!r} ({node.type})."
    )


def resolve_roi_picker_image(
    nodes: list[SerializedNode],
    edges: list[SerializedEdge],
    roi_node_id: str,
    source_images: dict[str, np.ndarray],
) -> np.ndarray:
    """Resolve the source image wired to an ROI node's image input."""
    nodes_by_id = {node.id: node for node in nodes}
    roi_node = nodes_by_id.get(roi_node_id)
    if roi_node is None or not is_roi_node_type(roi_node.type):
        raise ValueError(f"Unknown ROI node: {roi_node_id!r}")

    image_edge = next(
        (edge for edge in edges if edge.to_node == roi_node_id and edge.to_port == "image"),
        None,
    )
    if image_edge is None:
        raise ValueError("Connect an image source to the ROI image input first.")
    return _resolve_image_from_node(
        nodes_by_id, edges, image_edge.from_node, source_images
    )


def resolve_caliper_picker_image(
    nodes: list[SerializedNode],
    edges: list[SerializedEdge],
    caliper_node_id: str,
    source_images: dict[str, np.ndarray],
) -> np.ndarray:
    """Resolve the BGR image wired to a caliper node's image input."""
    nodes_by_id = {node.id: node for node in nodes}
    caliper = nodes_by_id.get(caliper_node_id)
    if caliper is None or caliper.type not in {
        "CaliperDistanceNode",
        "CaliperPositionNode",
        "CaliperAngleNode",
        "ColorThresholdNode",
        "ColorPresenceNode",
    }:
        raise ValueError(f"Unknown picker node: {caliper_node_id!r}")

    wired = next(
        (edge for edge in edges if edge.to_node == caliper_node_id and edge.to_port == "image"),
        None,
    )
    if wired is None:
        raise ValueError(
            f"Connect an image source to caliper node {caliper_node_id!r} first."
        )
    return _resolve_image_from_node(
        nodes_by_id, edges, wired.from_node, source_images
    )
