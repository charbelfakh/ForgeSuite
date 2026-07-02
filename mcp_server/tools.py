"""Pure pipeline tool functions for the MCP server (no MCP-SDK dependency).

Each function takes JSON-friendly arguments and returns a JSON-friendly ``dict``.
All failures are surfaced as structured data, never raised:

- A successful call returns ``{"ok": True, ...}``.
- A failed call returns ``{"ok": False, "error": {"type": ..., "message": ...}}``.

``validate_pipeline`` is a special case: a structurally malformed request returns
``ok=False``, but a well-formed document that simply fails graph validation returns
``ok=True`` with ``valid=False`` and human-readable ``errors`` (the call ran fine —
the *pipeline* is what's invalid).

This module imports from ``core`` only, so it stays Qt-free and runnable without
the optional ``mcp`` package installed (the unit tests call these functions directly).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from core.pipeline.batch import extract_pipeline_verdict
from core.pipeline.executor import execute
from core.pipeline.graph import (
    PipelineCycleError,
    PipelineGraphError,
)
from core.pipeline.serialization import (
    build_runtime_graph,
    build_spec_graph,
    default_node_config,
    document_from_dict,
    document_to_dict,
)
from core.pipeline.specs import NODE_SPECS
from core.pipeline.types import PipelineTypeError, PipelineValue

# Exceptions that mean "the pipeline document is invalid" rather than "the request
# was malformed". These map to ``valid=False`` in validate_pipeline and to a
# structured tool error elsewhere.
_PIPELINE_ERRORS = (PipelineGraphError, PipelineTypeError, PipelineCycleError)

# A tiny placeholder image lets us build/validate a graph (SourceImageNode needs a
# concrete array) without requiring a real image file on disk.
_PLACEHOLDER_IMAGE = np.zeros((1, 1, 3), dtype=np.uint8)


def _error(exc: BaseException) -> dict[str, Any]:
    """Structured representation of an exception for a tool error payload."""
    return {"ok": False, "error": {"type": type(exc).__name__, "message": str(exc)}}


# Pipeline value kinds whose payload serializes directly to JSON.
_BOOL_KINDS = {"verdict"}
_FLOAT_KINDS = {"score", "value", "threshold"}
_INT_KINDS = {"count"}
_STR_KINDS = {"label"}


def _short_repr(data: Any) -> str:
    if isinstance(data, np.ndarray):
        return f"ndarray(shape={data.shape}, dtype={data.dtype})"
    if isinstance(data, list):
        return f"list(len={len(data)})"
    return type(data).__name__


def _serialize_value(value: PipelineValue) -> dict[str, Any]:
    """JSON-safe view of a single pipeline port value.

    Scalar payloads (verdict/score/count/label/text) are emitted as ``value``;
    rich payloads (images, heatmaps, measurements, poses, blob lists) are reported
    by ``kind`` with ``value: null`` plus a short ``repr`` so the client can see the
    port produced something without us dumping arrays into the channel.
    """
    kind = getattr(value, "kind", None)
    data = getattr(value, "data", None)
    if kind in _BOOL_KINDS:
        return {"kind": kind, "value": bool(data)}
    if kind in _FLOAT_KINDS:
        try:
            number = float(data)
        except (TypeError, ValueError):
            return {"kind": kind, "value": None, "repr": _short_repr(data)}
        if not math.isfinite(number):
            # JSON has no NaN/Infinity; report it as a labelled non-value.
            return {"kind": kind, "value": None, "repr": repr(number)}
        return {"kind": kind, "value": number}
    if kind in _INT_KINDS:
        try:
            return {"kind": kind, "value": int(data)}
        except (TypeError, ValueError):
            return {"kind": kind, "value": None, "repr": _short_repr(data)}
    if kind in _STR_KINDS:
        return {"kind": kind, "value": str(data)}
    if kind == "text_list":
        try:
            return {
                "kind": kind,
                "value": [str(getattr(item, "text", item)) for item in (data or [])],
            }
        except TypeError:
            return {"kind": kind, "value": None, "repr": _short_repr(data)}
    return {"kind": kind, "value": None, "repr": _short_repr(data)}


def _serialize_outputs(
    outputs: dict[str, dict[str, PipelineValue]],
) -> dict[str, dict[str, Any]]:
    return {
        node_id: {port: _serialize_value(value) for port, value in ports.items()}
        for node_id, ports in outputs.items()
    }


def list_node_types() -> dict[str, Any]:
    """Enumerate every node type the client can place, with ports + default config."""
    try:
        node_types = []
        for node_type, spec in NODE_SPECS.items():
            node_types.append(
                {
                    "type": node_type,
                    "title": spec.get("title", node_type),
                    "description": spec.get("description", ""),
                    "inputs": dict(spec.get("inputs", {})),
                    "outputs": dict(spec.get("outputs", {})),
                    "default_config": default_node_config(node_type),
                }
            )
        return {"ok": True, "node_types": node_types}
    except Exception as exc:  # noqa: BLE001 - surface any failure as structured error
        return _error(exc)


def validate_pipeline(document: dict[str, Any]) -> dict[str, Any]:
    """Validate a pipeline document at two levels.

    Returns ``{ok, valid, structurally_valid, errors, levels}``:

    - ``structurally_valid`` — node types, wiring, port kinds, and acyclicity
      check out (from ``NODE_SPECS`` alone, no resources loaded). Such a document
      can be placed on the canvas even if some nodes still need configuration.
    - ``valid`` — additionally *runnable*: every node's runtime resources
      (templates, presets, model weights) load. ``valid=False`` with
      ``structurally_valid=True`` means the document is applyable but a node
      needs configuring before a run.
    - ``ok=False`` means the request itself was malformed.
    """
    if not isinstance(document, dict):
        return {
            "ok": False,
            "error": {"type": "TypeError", "message": "document must be an object"},
        }
    try:
        doc = document_from_dict(document)
    except Exception as exc:  # noqa: BLE001 - malformed document → request error
        return _error(exc)

    try:
        levels = build_spec_graph(doc).compute_levels()
    except _PIPELINE_ERRORS as exc:
        return {
            "ok": True,
            "valid": False,
            "structurally_valid": False,
            "errors": [str(exc)],
            "levels": [],
        }

    try:
        graph = build_runtime_graph(doc, source_image=_PLACEHOLDER_IMAGE)
        graph.compute_levels()
    except Exception as exc:  # noqa: BLE001 - e.g. tool/preset/template load failure
        return {
            "ok": True,
            "valid": False,
            "structurally_valid": True,
            "errors": [str(exc)],
            "levels": levels,
        }
    return {
        "ok": True,
        "valid": True,
        "structurally_valid": True,
        "errors": [],
        "levels": levels,
    }


def run_pipeline(document: dict[str, Any], image_path: str) -> dict[str, Any]:
    """Build the runtime graph against *image_path* and execute it level-by-level.

    Returns a verdict / score aggregate plus per-node serialized outputs, timings,
    and any node failures (executed via :func:`core.pipeline.executor.execute`).
    """
    if not isinstance(document, dict):
        return {
            "ok": False,
            "error": {"type": "TypeError", "message": "document must be an object"},
        }
    try:
        import cv2

        bgr = cv2.imread(str(image_path))
        if bgr is None:
            raise OSError(f"Could not read image: {image_path}")
        doc = document_from_dict(document)
        graph = build_runtime_graph(doc, source_image=bgr)
        graph.detect_cycle()
        levels = graph.compute_levels()
        result = execute(graph)
    except Exception as exc:  # noqa: BLE001 - build/run failures → structured error
        return _error(exc)

    passed, worst_score, had_verdict = extract_pipeline_verdict(result.outputs)
    if result.failed_nodes:
        # A node error means the image could not be fully inspected → treat as defect,
        # mirroring core.pipeline.batch.run_pipeline_over_image.
        passed = False
    if had_verdict:
        verdict = "PASS" if passed else "DEFECT"
    else:
        verdict = None

    failed = {
        node_id: {
            "type": type(exc).__name__,
            "message": str(exc),
        }
        for node_id, exc in result.errors.items()
    }
    return {
        "ok": True,
        "verdict": verdict,
        "passed": bool(passed),
        "had_verdict": bool(had_verdict),
        "score": float(worst_score),
        "levels": levels,
        "outputs": _serialize_outputs(result.outputs),
        "failed_nodes": failed,
        "skipped_nodes": sorted(result.skipped_nodes),
        "timing_ms": {
            "total": result.total_last_run_ms,
            "per_node": dict(result.node_run_ms),
        },
    }


def load_pipeline(path: str) -> dict[str, Any]:
    """Read a pipeline JSON file and return its (migration-normalized) document."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        doc = document_from_dict(raw)
        return {"ok": True, "document": document_to_dict(doc)}
    except Exception as exc:  # noqa: BLE001
        return _error(exc)


def save_pipeline(path: str, document: dict[str, Any]) -> dict[str, Any]:
    """Normalize *document* and write it to *path* as pretty-printed JSON."""
    if not isinstance(document, dict):
        return {
            "ok": False,
            "error": {"type": "TypeError", "message": "document must be an object"},
        }
    try:
        doc = document_from_dict(document)
        payload = document_to_dict(doc)
        Path(path).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return {"ok": True, "path": str(path)}
    except Exception as exc:  # noqa: BLE001
        return _error(exc)


def list_presets() -> dict[str, Any]:
    """Trained model presets, grouped by module.

    Node types ``ToolInferenceNode`` (anomaly), ``ObjectDetectNode`` and
    ``ImageClassifyNode`` need a preset id in their config to run; this is how the
    client discovers the valid ids.
    """
    try:
        from core.models.presets import (
            ANOMALY_DETECTION_MODULE,
            OBJECT_DETECTION_MODULE,
            list_presets_for_module,
        )

        return {
            "ok": True,
            "presets": {
                ANOMALY_DETECTION_MODULE: list_presets_for_module(
                    ANOMALY_DETECTION_MODULE
                ),
                OBJECT_DETECTION_MODULE: list_presets_for_module(
                    OBJECT_DETECTION_MODULE
                ),
            },
        }
    except Exception as exc:  # noqa: BLE001
        return _error(exc)


def list_examples() -> dict[str, Any]:
    """List the bundled example pipelines (the one-click Examples gallery).

    Each entry is ``{id, name, description, available}``. ``available`` is False when
    the example references local models/data (gitignored weights, source images) not
    present on this machine, so the caller can avoid loading a demo that can't run
    here. The ``id`` is what ``load_example`` takes.
    """
    try:
        from core.examples import example_available, examples

        return {
            "ok": True,
            "examples": [
                {
                    "id": ex.example_id,
                    "name": ex.name,
                    "description": ex.description,
                    "available": example_available(ex),
                }
                for ex in examples()
            ],
        }
    except Exception as exc:  # noqa: BLE001
        return _error(exc)
