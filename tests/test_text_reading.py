"""Tests for OCR/barcode text reading core + nodes (engine-free paths)."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from core.text_reading import (
    DummyTextEngine,
    TextResult,
    any_engine_available,
    pyzbar_available,
    read_text,
    tesseract_available,
    text_matches,
)
from core.pipeline.node import TextMatchVerdictNode, TextOutputNode, TextReadNode
from core.pipeline.serialization import (
    PIPELINE_VERSION,
    PipelineDocument,
    SerializedNode,
    default_node_config,
    document_from_dict,
    document_to_dict,
    node_config_from_runtime,
)
from core.pipeline.specs import PALETTE_NODE_TYPES, get_node_spec, validate_node_connection
from core.pipeline.types import PipelineValue


def _results(*texts: str, kind: str = "ocr") -> list[TextResult]:
    return [TextResult(text=t, kind=kind) for t in texts]


# --- regex matching --------------------------------------------------------

def test_read_barcodes_filters_and_tags_by_symbol_type(monkeypatch):
    """_read_barcodes splits QR from linear codes and tags result.kind accordingly."""
    import sys
    import types

    class _Sym:
        def __init__(self, data, sym_type):
            self.data = data.encode()
            self.type = sym_type
            self.rect = None

    fake = types.SimpleNamespace(
        decode=lambda _bgr: [_Sym("QR-1", "QRCODE"), _Sym("BAR-1", "CODE128")]
    )
    monkeypatch.setitem(sys.modules, "pyzbar", types.SimpleNamespace(pyzbar=fake))
    monkeypatch.setitem(sys.modules, "pyzbar.pyzbar", fake)

    from core.text_reading import _read_barcodes

    img = np.zeros((10, 10, 3), dtype=np.uint8)
    all_codes = _read_barcodes(img, include="all")
    assert {r.kind for r in all_codes} == {"qrcode", "barcode"}
    assert [r.text for r in _read_barcodes(img, include="qr")] == ["QR-1"]
    assert [r.text for r in _read_barcodes(img, include="linear")] == ["BAR-1"]


def test_text_matches_any():
    results = _results("ABC-123", "noise")
    assert text_matches(results, r"^ABC-\d+$", match_mode="any") is True
    assert text_matches(results, r"^ZZZ", match_mode="any") is False


def test_text_matches_all():
    assert text_matches(_results("A1", "A2"), r"^A\d$", match_mode="all") is True
    assert text_matches(_results("A1", "B2"), r"^A\d$", match_mode="all") is False
    # 'all' requires at least one result.
    assert text_matches([], r".", match_mode="all") is False


def test_text_matches_none():
    assert text_matches(_results("good"), r"FAIL", match_mode="none") is True
    assert text_matches(_results("FAIL-1"), r"FAIL", match_mode="none") is False


def test_text_matches_empty_pattern_matches_any_present():
    assert text_matches(_results("anything"), "", match_mode="any") is True
    assert text_matches([], "", match_mode="any") is False


def test_text_matches_rejects_bad_mode():
    with pytest.raises(ValueError):
        text_matches(_results("x"), ".", match_mode="bogus")


# --- engine dispatch -------------------------------------------------------

def test_engine_availability_flags_are_bool():
    assert isinstance(pyzbar_available(), bool)
    assert isinstance(tesseract_available(), bool)
    assert isinstance(any_engine_available(), bool)


def test_dummy_engine_finds_nothing():
    img = np.zeros((20, 20, 3), dtype=np.uint8)
    assert DummyTextEngine().read(img, mode="auto") == []


def test_read_text_uses_injected_engine():
    class FakeEngine:
        def read(self, bgr, *, mode):
            return [TextResult(text=f"X-{mode}", kind="barcode")]

    img = np.zeros((10, 10, 3), dtype=np.uint8)
    out = read_text(img, mode="barcode", engine=FakeEngine())
    assert [r.text for r in out] == ["X-barcode"]


@pytest.mark.skipif(
    not any_engine_available(),
    reason="no OCR/barcode backend installed (pyzbar/pytesseract)",
)
def test_read_text_live_engine_runs():  # pragma: no cover - exercised only when a backend exists
    img = np.zeros((40, 120, 3), dtype=np.uint8)
    # Should not raise with a real backend; content not asserted (blank image).
    assert isinstance(read_text(img, mode="auto"), list)


# --- nodes -----------------------------------------------------------------

def test_text_read_node_with_injected_reader():
    def reader(bgr, *, mode):
        return _results("LOT-42", kind="barcode")

    node = TextReadNode("tr", mode="barcode", reader=reader)
    out = node.run({"image": PipelineValue("image", np.zeros((4, 4, 3), dtype=np.uint8))})
    assert out["count"].data == 1
    assert out["text_list"].data[0].text == "LOT-42"
    assert out["text_list"].kind == "text_list"


def test_text_read_node_rejects_bad_mode():
    with pytest.raises(ValueError):
        TextReadNode("tr", mode="nope")


def test_text_match_verdict_node():
    node = TextMatchVerdictNode("tv", pattern=r"^OK", match_mode="any")
    passed = node.run({"text_list": PipelineValue("text_list", _results("OK-1", "bad"))})
    failed = node.run({"text_list": PipelineValue("text_list", _results("bad"))})
    assert passed["verdict"].data is True
    assert failed["verdict"].data is False


def test_text_output_node_passthrough():
    node = TextOutputNode("to")
    payload = _results("hello")
    out = node.run({"text_list": PipelineValue("text_list", payload)})
    assert out["text_list"].data is payload


# --- specs / palette / serialization --------------------------------------

def test_text_nodes_in_palette_and_specs():
    # The three dedicated read modules plus the verdict/output nodes are in the palette.
    for node_type in (
        "BarcodeReadNode", "QrCodeReadNode", "OcrReadNode",
        "TextMatchVerdictNode", "TextOutputNode",
    ):
        assert node_type in PALETTE_NODE_TYPES
        get_node_spec(node_type)
    assert get_node_spec("BarcodeReadNode")["outputs"] == {"text_list": "text_list", "count": "count"}
    # Legacy combined node keeps a spec for loading older pipelines, but is not in the palette.
    assert "TextReadNode" not in PALETTE_NODE_TYPES
    get_node_spec("TextReadNode")


def test_dedicated_read_modules_build_with_fixed_mode():
    from core.pipeline.serialization import SerializedNode, build_runtime_node

    for node_type, mode in (
        ("BarcodeReadNode", "barcode"),
        ("QrCodeReadNode", "qrcode"),
        ("OcrReadNode", "ocr"),
    ):
        runtime = build_runtime_node(SerializedNode("n", node_type, 0.0, 0.0, {}))
        assert runtime.mode == mode


def test_text_node_connections_validate():
    validate_node_connection("TextReadNode", "text_list", "TextMatchVerdictNode", "text_list")
    validate_node_connection("TextReadNode", "text_list", "TextOutputNode", "text_list")
    validate_node_connection("TextReadNode", "count", "CountVerdictNode", "count")


def test_text_default_configs():
    assert default_node_config("TextReadNode") == {"mode": "auto"}
    assert default_node_config("TextMatchVerdictNode") == {"pattern": "", "match_mode": "any"}


def test_text_nodes_serialization_round_trip():
    doc = PipelineDocument(
        version=PIPELINE_VERSION,
        nodes=[
            SerializedNode("tr", "TextReadNode", 0.0, 0.0, {"mode": "barcode"}),
            SerializedNode("tv", "TextMatchVerdictNode", 0.0, 0.0,
                           {"pattern": r"^A\d+", "match_mode": "all"}),
            SerializedNode("to", "TextOutputNode", 0.0, 0.0, {}),
        ],
        edges=[],
    )
    restored = document_from_dict(document_to_dict(doc))
    by_id = {n.id: n for n in restored.nodes}
    assert by_id["tr"].config["mode"] == "barcode"
    assert by_id["tv"].config["pattern"] == r"^A\d+"
    assert by_id["tv"].config["match_mode"] == "all"


def test_text_runtime_config_extraction():
    assert node_config_from_runtime(TextReadNode("tr", mode="ocr")) == {"mode": "ocr"}
    assert node_config_from_runtime(
        TextMatchVerdictNode("tv", pattern="x", match_mode="none")
    ) == {"pattern": "x", "match_mode": "none"}


# --- result panel display --------------------------------------------------

def test_format_text_results():
    from core.text_reading import format_text_results

    assert format_text_results([]) == "No text / codes found"
    out = format_text_results([TextResult("AB", "barcode"), TextResult("cd", "ocr")])
    assert out == "[barcode] AB\n[ocr] cd"


def test_draw_text_overlay_shape_and_box():
    from core.text_reading import draw_text_overlay

    img = np.zeros((100, 200, 3), dtype=np.uint8)
    results = [TextResult("X1", "barcode", bbox_norm=(0.1, 0.2, 0.3, 0.2))]
    out = draw_text_overlay(img, results)
    assert out.shape == img.shape
    # A bounding box was drawn → not all black.
    assert out.sum() > 0


def test_draw_text_overlay_handles_ocr_without_bbox():
    from core.text_reading import draw_text_overlay

    img = np.zeros((60, 120, 3), dtype=np.uint8)
    out = draw_text_overlay(img, [TextResult("hello", "ocr")])
    assert out.shape == img.shape


def _serialized(node_type, config=None):
    from core.pipeline.serialization import SerializedNode

    return SerializedNode("n", node_type, 0.0, 0.0, config or {})


def test_resolve_result_shows_text_overlay_image():
    from core.pipeline.serialization import SerializedEdge, SerializedNode
    from ui.viewmodels.pipeline_result import resolve_result_for_node

    img = np.full((40, 80, 3), 128, dtype=np.uint8)
    nodes = [
        SerializedNode("src", "SourceImageNode", 0.0, 0.0, {}),
        SerializedNode("tr", "TextReadNode", 0.0, 0.0, {"mode": "barcode"}),
    ]
    edges = [SerializedEdge("src", "image", "tr", "image")]
    node_outputs = {
        "src": {"image": PipelineValue("image", img)},
        "tr": {
            "text_list": PipelineValue(
                "text_list", [TextResult("PART-1", "barcode", bbox_norm=(0.1, 0.1, 0.4, 0.3))]
            ),
            "count": PipelineValue("count", 1),
        },
    }
    view = resolve_result_for_node("tr", nodes=nodes, edges=edges, node_outputs=node_outputs)
    assert view is not None
    assert view.kind == "text_overlay"
    assert view.image is not None and view.image.shape == img.shape
    assert "PART-1" in (view.text or "")
    assert "text 1" in view.title


def test_resolve_result_text_only_without_image():
    from core.pipeline.serialization import SerializedNode
    from ui.viewmodels.pipeline_result import resolve_result_for_node

    nodes = [SerializedNode("tr", "TextReadNode", 0.0, 0.0, {"mode": "ocr"})]
    node_outputs = {
        "tr": {
            "text_list": PipelineValue("text_list", [TextResult("SERIAL-9", "ocr")]),
            "count": PipelineValue("count", 1),
        }
    }
    view = resolve_result_for_node("tr", nodes=nodes, edges=[], node_outputs=node_outputs)
    assert view is not None
    assert view.kind == "text"
    assert "SERIAL-9" in view.text


def test_resolve_full_run_finds_text_output_node():
    from core.pipeline.serialization import SerializedEdge, SerializedNode
    from ui.viewmodels.pipeline_result import resolve_result_for_full_run

    img = np.full((30, 60, 3), 100, dtype=np.uint8)
    nodes = [
        SerializedNode("src", "SourceImageNode", 0.0, 0.0, {}),
        SerializedNode("tr", "TextReadNode", 0.0, 0.0, {"mode": "barcode"}),
        SerializedNode("to", "TextOutputNode", 0.0, 0.0, {}),
    ]
    edges = [
        SerializedEdge("src", "image", "tr", "image"),
        SerializedEdge("tr", "text_list", "to", "text_list"),
    ]
    node_outputs = {
        "src": {"image": PipelineValue("image", img)},
        "tr": {
            "text_list": PipelineValue("text_list", [TextResult("Z9", "barcode", bbox_norm=(0.2, 0.2, 0.2, 0.2))]),
            "count": PipelineValue("count", 1),
        },
        "to": {
            "text_list": PipelineValue("text_list", [TextResult("Z9", "barcode", bbox_norm=(0.2, 0.2, 0.2, 0.2))]),
        },
    }
    view = resolve_result_for_full_run(nodes=nodes, edges=edges, node_outputs=node_outputs)
    assert view is not None
    assert view.kind == "text_overlay"
    assert "Z9" in (view.text or "")
