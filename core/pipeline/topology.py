"""Graph topology helpers for pipeline documents (Qt-free)."""

from __future__ import annotations

import numpy as np

from core.pipeline.serialization import SerializedEdge, SerializedNode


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


def resolve_crop_source_image(
    nodes: list[SerializedNode],
    edges: list[SerializedEdge],
    crop_node_id: str,
    source_images: dict[str, np.ndarray],
) -> np.ndarray:
    """Resolve the BGR image wired to a Crop ROI node's image input."""
    nodes_by_id = {node.id: node for node in nodes}
    crop_node = nodes_by_id.get(crop_node_id)
    if crop_node is None or crop_node.type != "CropRoiNode":
        raise ValueError(f"Unknown Crop ROI node: {crop_node_id!r}")

    image_edge = next(
        (edge for edge in edges if edge.to_node == crop_node_id and edge.to_port == "image"),
        None,
    )
    if image_edge is None:
        raise ValueError("Connect a Source Image node to the Crop ROI image input first.")

    source_node = nodes_by_id.get(image_edge.from_node)
    if source_node is None or source_node.type != "SourceImageNode":
        raise ValueError("Crop ROI image input must connect to a Source Image node.")

    image = source_images.get(source_node.id)
    if image is None or not isinstance(image, np.ndarray):
        raise ValueError(
            f"Could not resolve image from Source Image node {source_node.id!r}."
        )
    return image


def _resolve_image_from_node(
    nodes_by_id: dict[str, SerializedNode],
    edges: list[SerializedEdge],
    node_id: str,
    source_images: dict[str, np.ndarray],
) -> np.ndarray:
    from core import NormRect, crop_norm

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

    if node.type == "CropRoiNode":
        image_edge = next(
            (edge for edge in edges if edge.to_node == node_id and edge.to_port == "image"),
            None,
        )
        if image_edge is None:
            raise ValueError(f"Crop ROI node {node_id!r} has no wired image input.")
        parent = _resolve_image_from_node(
            nodes_by_id, edges, image_edge.from_node, source_images
        )
        roi = NormRect(
            float(node.config.get("x", 0.1)),
            float(node.config.get("y", 0.1)),
            float(node.config.get("width", 0.6)),
            float(node.config.get("height", 0.6)),
        )
        return crop_norm(parent, roi)

    raise ValueError(
        f"Cannot resolve picker image from upstream node {node_id!r} ({node.type})."
    )


def resolve_caliper_picker_image(
    nodes: list[SerializedNode],
    edges: list[SerializedEdge],
    caliper_node_id: str,
    source_images: dict[str, np.ndarray],
) -> np.ndarray:
    """Resolve the BGR image wired to a caliper node's image or roi_image input."""
    nodes_by_id = {node.id: node for node in nodes}
    caliper = nodes_by_id.get(caliper_node_id)
    if caliper is None or caliper.type not in {
        "CaliperDistanceNode",
        "CaliperPositionNode",
        "CaliperAngleNode",
    }:
        raise ValueError(f"Unknown caliper node: {caliper_node_id!r}")

    for port_name in ("roi_image", "image"):
        wired = next(
            (edge for edge in edges if edge.to_node == caliper_node_id and edge.to_port == port_name),
            None,
        )
        if wired is None:
            continue
        return _resolve_image_from_node(
            nodes_by_id, edges, wired.from_node, source_images
        )

    raise ValueError(
        f"Connect an image or ROI crop to caliper node {caliper_node_id!r} first."
    )
