"""Read ForgeVision threshold files produced during training (Qt-free).

Anomaly training writes a calibrated cutoff to a per-model ``thresholds.json``
(next to the weights, or under an ``eval/`` sibling). These helpers parse that
value so it can be lifted onto the trained ``ModelRecord``. The record — stored
in ``models/manifest.json`` — is the runtime source of truth for a model's
threshold; there is no global runtime thresholds file.
"""

from __future__ import annotations

import json
from pathlib import Path


def parse_threshold(data: dict, category: str, method_name: str) -> float | None:
    """Parse threshold from ForgeVision thresholds.json schema."""
    from core.models.modules import (
        forgevision_method,
        normalize_method_id,
        normalize_module_id,
    )

    module_id = normalize_module_id(category)
    method_id = normalize_method_id(module_id, method_name)
    fv_method = forgevision_method(module_id, method_id)

    keys: list[str] = []
    for cat, meth in (
        (category, method_name),
        (module_id, method_id),
        (module_id, fv_method),
    ):
        keys.append(f"{cat}::{meth}")
        keys.append(f"{cat}_{meth}")
    if module_id == "anomaly_detection":
        keys.append(f"bottle::{fv_method}")
        keys.append(f"bottle_{fv_method}")

    seen: set[str] = set()
    for key in keys:
        if key in seen:
            continue
        seen.add(key)
        if key not in data:
            continue
        value = data[key]
        return float(value["threshold"]) if isinstance(value, dict) else float(value)

    nested = data.get(category) or data.get(module_id)
    if isinstance(nested, dict):
        for meth in (method_name, method_id, fv_method):
            if meth in nested:
                value = nested[meth]
                return float(value["threshold"]) if isinstance(value, dict) else float(value)
    return None


def load_threshold_from_files(
    candidates: list[Path], category: str, method_name: str
) -> float | None:
    for path in candidates:
        try:
            if not path.exists():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            threshold = parse_threshold(data, category, method_name)
            if threshold is not None:
                return threshold
        except (OSError, json.JSONDecodeError, ValueError, KeyError):
            continue
    return None
