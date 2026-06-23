"""Pipeline value types and validation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PipelineValue:
    """Loose runtime-tagged value passed between pipeline nodes."""

    kind: str
    data: Any


class PipelineTypeError(TypeError):
    """Raised when a wired value kind does not match a port expectation."""


def validate_value_kind(
    value: PipelineValue,
    expected_kind: str,
    *,
    node_id: str,
    port_name: str,
) -> None:
    if value.kind != expected_kind:
        raise PipelineTypeError(
            f"Node {node_id!r} port {port_name!r} expects kind {expected_kind!r}, "
            f"got {value.kind!r}"
        )


def validate_node_inputs(
    inputs: dict[str, PipelineValue | list[PipelineValue]],
    input_ports: dict[str, str],
    *,
    node_id: str,
) -> None:
    """Validate wired inputs against a node's declared input port kinds."""
    for port_name, expected_kind in input_ports.items():
        if port_name not in inputs:
            raise PipelineTypeError(
                f"Node {node_id!r} missing required input port {port_name!r}"
            )
        value = inputs[port_name]
        if isinstance(value, list):
            for index, item in enumerate(value):
                validate_value_kind(
                    item,
                    expected_kind,
                    node_id=node_id,
                    port_name=f"{port_name}[{index}]",
                )
        else:
            validate_value_kind(
                value,
                expected_kind,
                node_id=node_id,
                port_name=port_name,
            )
