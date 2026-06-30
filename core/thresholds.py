"""Read/write helpers for ForgeVision thresholds.json (Qt-free)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def parse_threshold(data: dict, category: str, method_name: str) -> float | None:
    """Parse threshold from ForgeVision thresholds.json schema."""
    from core.models.modules import forgevision_method, normalize_method_id, normalize_module_id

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


def load_thresholds(path: Path) -> dict[str, Any]:
    """Load thresholds.json; missing or empty file returns an empty dict."""
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return {}
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected thresholds.json object at {path!r}")
    return data


def save_thresholds(path: Path, data: dict[str, Any]) -> None:
    """Write thresholds.json, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def set_threshold_value(
    data: dict[str, Any],
    category: str,
    method: str,
    threshold: float,
) -> dict[str, Any]:
    """Return a copy of *data* with the canonical category::method threshold set."""
    updated = dict(data)
    updated[f"{category}::{method}"] = {"threshold": float(threshold)}
    return updated


def write_active_threshold(
    path: Path,
    category: str,
    method: str,
    threshold: float,
) -> None:
    """Load thresholds.json, set the active threshold for *category::method*, and save."""
    data = load_thresholds(path)
    save_thresholds(path, set_threshold_value(data, category, method, threshold))
