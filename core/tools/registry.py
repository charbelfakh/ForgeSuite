"""In-code tool registry."""

from __future__ import annotations

from core.tools.base import ToolAdapter, LoadedTool, ToolLoadContext
from core.tools.blob_analysis_tool import BlobAnalysisTool
from core.tools.caliper_tool import CaliperTool
from core.tools.dummy_tool import DummyTool
from core.tools.forgevision_tool import ForgeVisionTool
from core.tools.object_detection_tool import ObjectDetectionTool
from core.tools.template_matching_tool import TemplateMatchingTool

ANOMALY_DETECTION_TOOL = "AnomalyDetection"
BLOB_ANALYSIS_TOOL = "BlobAnalysis"
CALIPER_TOOL = "Caliper"
TEMPLATE_MATCHING_TOOL = "TemplateMatching"
OBJECT_DETECTION_TOOL = "ObjectDetection"
TOOL_ALIASES: dict[str, str] = {
    "ForgeVision": ANOMALY_DETECTION_TOOL,
}

AVAILABLE_TOOLS: dict[str, ToolAdapter] = {
    ANOMALY_DETECTION_TOOL: ForgeVisionTool(),
    BLOB_ANALYSIS_TOOL: BlobAnalysisTool(),
    CALIPER_TOOL: CaliperTool(),
    TEMPLATE_MATCHING_TOOL: TemplateMatchingTool(),
    OBJECT_DETECTION_TOOL: ObjectDetectionTool(),
    "Dummy": DummyTool(),
}


def resolve_tool_name(name: str) -> str:
    return TOOL_ALIASES.get(name, name)


def get_tool(name: str) -> ToolAdapter:
    name = resolve_tool_name(name)
    try:
        return AVAILABLE_TOOLS[name]
    except KeyError as exc:
        raise KeyError(f"Unknown tool: {name!r}") from exc


def load_tool(name: str, ctx: ToolLoadContext) -> LoadedTool:
    """Load a tool through the unified :class:`ToolLoadContext` entry point."""
    return get_tool(name).load(ctx)


def normalize_tool_inference_config(config: dict) -> None:
    """
    Migrate ToolInferenceNode config to AnomalyDetection + a manifest model preset.

    Drops legacy Dummy/ForgeVision tool names and invalid presets like ``default``.
    """
    if str(config.get("tool", "")) == "Dummy":
        return

    config["tool"] = ANOMALY_DETECTION_TOOL

    from core.models.presets import (
        ANOMALY_DETECTION_MODULE,
        list_model_presets,
        preset_matches_module,
        resolve_record_for_preset,
    )

    preset = str(config.get("preset", ""))
    if preset in ("default", "") or not preset_matches_module(preset, ANOMALY_DETECTION_MODULE):
        presets = list_model_presets()
        config["preset"] = presets[0] if presets else ""


def normalize_object_detection_config(config: dict) -> None:
    """
    Migrate ObjectDetectNode config to ObjectDetection + a manifest model preset.

    When preset is missing or invalid, use the active object_detection::yolo
    record first, then any trained detection model in the manifest.
    """
    config["tool"] = OBJECT_DETECTION_TOOL

    from core.models.presets import (
        OBJECT_DETECTION_MODULE,
        active_detection_preset,
        list_detection_model_presets,
        preset_matches_module,
    )

    preset = str(config.get("preset", ""))
    if preset not in ("", "default") and preset_matches_module(preset, OBJECT_DETECTION_MODULE):
        return

    active = active_detection_preset()
    if active:
        config["preset"] = active
        return

    presets = list_detection_model_presets()
    config["preset"] = presets[0] if presets else ""
