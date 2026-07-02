"""Tests for the Qt-free help content registry (coverage + link integrity)."""

from __future__ import annotations

from core import help_content as hc
from core.models.modules import MODULES
from core.pipeline.specs import NODE_SPECS
from ui.pipeline.canvas import PALETTE_SECTIONS  # taxonomy source of truth


def test_every_module_has_a_help_page():
    for node_type in NODE_SPECS:
        topic = hc.module_topic(node_type)
        assert topic is not None, f"missing help for module {node_type}"
        assert topic.title and topic.summary and topic.body_html


def test_every_category_has_a_help_page():
    for title, _node_types in PALETTE_SECTIONS:
        topic = hc.category_topic(title)
        assert topic is not None, f"missing help for category {title}"
        assert topic.title and topic.body_html


def test_every_model_has_a_help_page():
    for module_id in MODULES:
        topic = hc.model_topic(module_id)
        assert topic is not None, f"missing help for model {module_id}"
        assert topic.title and topic.body_html


def test_overview_and_getting_started_exist():
    for tid in ("overview", "getting-started", "forgeassist"):
        topic = hc.topic(tid)
        assert topic is not None and topic.body_html


def test_forgeassist_guide_is_in_outline():
    titles = [node.title for node in hc.help_outline()]
    assert any("ForgeAssist" in title for title in titles)


def test_all_related_ids_resolve():
    for topic_id in hc.all_topic_ids():
        topic = hc.topic(topic_id)
        for related in topic.related:
            assert hc.topic(related) is not None, f"{topic_id} -> bad related {related}"


def test_topic_id_round_trips():
    assert hc.module_topic_id("BlurNode") == "module:BlurNode"
    assert hc.category_topic_id("Preprocessing") == "category:Preprocessing"
    assert hc.model_topic_id("anomaly_detection") == "model:anomaly_detection"
    assert hc.topic("module:BlurNode").topic_id == "module:BlurNode"


def test_unknown_topic_returns_none():
    assert hc.topic("module:DoesNotExist") is None
    assert hc.module_topic("Nope") is None


def test_outline_is_well_formed():
    outline = hc.help_outline()
    titles = [node.title for node in outline]
    assert "Overview" in titles
    assert "Module Categories" in titles
    assert "Models" in titles

    # Every navigable outline leaf points at a real topic; group headers do not.
    def check(node):
        is_group = node.topic_id.startswith("group:")
        if not is_group:
            assert hc.topic(node.topic_id) is not None, node.topic_id
        for child in node.children:
            check(child)

    for node in outline:
        check(node)


def test_module_body_includes_ports_from_spec():
    body = hc.module_topic("FixtureNode").body_html
    # Inputs/outputs are rendered from the live spec, so port names appear.
    assert "image" in body and "pose" in body


def test_available_example_renders_open_link():
    # BlurNode's example is self-contained (committed asset), so it's always
    # available and the live-rendered section must offer a clickable link.
    assert hc.module_topic("BlurNode").example_id == "blur"
    section = hc.render_example_section("blur")
    assert "<h3>Example</h3>" in section
    assert 'href="forgeexample:blur"' in section


def test_render_example_section_unknown_id_is_empty():
    assert hc.render_example_section("does_not_exist") == ""


def test_example_ids_reference_real_examples():
    # Every authored module example must resolve to a registered example pipeline.
    from core.examples import example_by_id

    for node_type, help_ in hc._MODULE_HELP.items():
        if help_.example:
            assert example_by_id(help_.example) is not None, (
                f"{node_type} references unknown example {help_.example!r}"
            )


# Modules deliberately without a standalone Help example: outputs, verdicts,
# constants and helper ROI/source nodes that only make sense *inside* a larger
# demo (they appear within other examples rather than having one of their own).
# A new module must either gain an example or be added here on purpose, so the
# example coverage set can't drift silently.
_MODULES_WITHOUT_EXAMPLE = {
    "BlobOverlayOutputNode",
    "CalibrateMeasurementNode",
    "CalibrationConstantNode",
    "CaliperMeasurementOutputNode",
    "CombineNode",
    "ConstantThresholdNode",
    "CountVerdictNode",
    "DisplayOutputNode",
    "HeatmapOutputNode",
    "PoseOutputNode",
    "RoiCircleNode",
    "RoiFreehandNode",
    "RoiRectangleNode",
    "ScoreOutputNode",
    "SourceImageNode",
    "TextMatchVerdictNode",
    "TextOutputNode",
    "TextReadNode",
    "ThresholdVerdictNode",
    "ToleranceVerdictNode",
}


def test_module_example_coverage_is_explicit():
    missing = {
        node_type
        for node_type in NODE_SPECS
        if not (
            (help_ := hc._MODULE_HELP.get(node_type)) is not None and help_.example
        )
    }
    assert missing == _MODULES_WITHOUT_EXAMPLE, (
        "module example coverage drifted; add an example or update "
        f"_MODULES_WITHOUT_EXAMPLE. Unexpected: {missing ^ _MODULES_WITHOUT_EXAMPLE}"
    )
