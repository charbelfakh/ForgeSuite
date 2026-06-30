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


# Wildcard port kind: an "any" port accepts (or emits) a value of any kind.
# Used by generic display/tap nodes that don't care about the payload type.
ANY_KIND = "any"


def validate_value_kind(
    value: PipelineValue,
    expected_kind: str,
    *,
    node_id: str,
    port_name: str,
) -> None:
    if expected_kind == ANY_KIND:
        return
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
    optional_ports: set[str] | None = None,
) -> None:
    """Validate wired inputs against a node's declared input port kinds.

    Ports listed in ``optional_ports`` may be left unwired; when absent they are
    skipped, but if present their kind is still validated.
    """
    optional = optional_ports or set()
    for port_name, expected_kind in input_ports.items():
        if port_name not in inputs:
            if port_name in optional:
                continue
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
