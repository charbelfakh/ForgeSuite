"""Map trained model records to ForgeVision tool presets (Qt-free)."""

from __future__ import annotations

from core.models.locations import manifest_path, thresholds_path
from core.models.modules import DEFAULT_MODULE, normalize_module_id
from core.models.records import ModelRecord
from core.models.store import ModelStore

ANOMALY_DETECTION_MODULE = DEFAULT_MODULE
OBJECT_DETECTION_MODULE = "object_detection"


def default_store() -> ModelStore:
    return ModelStore(manifest_path(), thresholds_path())


def format_model_preset(record: ModelRecord) -> str:
    """Stable preset id stored in pipeline node config."""
    return f"{record.name}|{record.id}"


def preset_display_name(preset: str, *, store: ModelStore | None = None) -> str:
    """User-facing label for a preset id."""
    record = resolve_record_for_preset(preset, store=store)
    if record is not None:
        return record.name
    if "|" in preset:
        return preset.rsplit("|", 1)[0]
    return preset


def tool_inference_label(tool: str, preset: str, *, store: ModelStore | None = None) -> str:
    """Short label for a ToolInferenceNode summary (no internal preset ids)."""
    if tool in ("AnomalyDetection", "ForgeVision") and preset:
        return preset_display_name(preset, store=store)
    if preset:
        return f"{tool} / {preset}"
    return tool or "?"


def preset_record_id(preset: str) -> str | None:
    if "|" not in preset:
        return None
    return preset.rsplit("|", 1)[1]


def resolve_record_for_preset(
    preset: str,
    *,
    store: ModelStore | None = None,
) -> ModelRecord | None:
    """
    Resolve a pipeline preset to a trained model record.

    New presets use ``{name}|{record_id}``. Legacy ``category::method`` presets
    map to the active record for that key when present.
    """
    registry = store or default_store()
    record_id = preset_record_id(preset)
    if record_id is not None:
        return registry.get(record_id)
    if "::" in preset:
        category, method = preset.split("::", 1)
        from core.models.modules import normalize_method_id, normalize_module_id

        module_id = normalize_module_id(category)
        method_id = normalize_method_id(module_id, method)
        return registry.active_for_key(module_id, method_id)
    return None


def list_presets_for_module(module_id: str, *, store: ModelStore | None = None) -> list[str]:
    """Presets for one trainable module — manifest rows matching that category only."""
    category = normalize_module_id(module_id)
    registry = store or default_store()
    return [
        format_model_preset(record)
        for record in registry.list_models()
        if record.category == category
    ]


def preset_matches_module(
    preset: str,
    module_id: str,
    *,
    store: ModelStore | None = None,
) -> bool:
    """True when *preset* resolves to a manifest row for *module_id*."""
    record = resolve_record_for_preset(preset, store=store)
    if record is None:
        return False
    return record.category == normalize_module_id(module_id)


def list_model_presets(*, store: ModelStore | None = None) -> list[str]:
    """Presets for anomaly-detection tool — anomaly_detection manifest rows only."""
    return list_presets_for_module(ANOMALY_DETECTION_MODULE, store=store)


def list_detection_model_presets(*, store: ModelStore | None = None) -> list[str]:
    """Presets for object-detection models in the manifest."""
    return list_presets_for_module(OBJECT_DETECTION_MODULE, store=store)


def active_detection_preset(*, store: ModelStore | None = None) -> str | None:
    """Preset id for the active object_detection::yolo model, if any."""
    registry = store or default_store()
    active = registry.active_for_key("object_detection", "yolo")
    if active is None:
        return None
    return format_model_preset(active)
