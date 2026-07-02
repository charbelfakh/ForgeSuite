"""Qt-free tests for the MCP server tool functions (mcp_server.tools).

These call the pure tool functions directly, so they run without the optional
``mcp`` SDK installed.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core.pipeline.specs import NODE_SPECS
from mcp_server import tools


def _good_count_document() -> dict:
    """Source -> Blob Detect -> Count Verdict (a structurally valid pipeline)."""
    return {
        "version": 1,
        "nodes": [
            {"id": "src", "type": "SourceImageNode", "x": 0.0, "y": 0.0, "config": {}},
            {"id": "blob", "type": "BlobDetectNode", "x": 1.0, "y": 0.0,
             "config": {"threshold_mode": "binary", "threshold_value": 127.0}},
            {"id": "verdict", "type": "CountVerdictNode", "x": 2.0, "y": 0.0,
             "config": {"expected": 1, "mode": "min", "max_expected": 1}},
        ],
        "edges": [
            {"from_node": "src", "from_port": "image", "to_node": "blob", "to_port": "image"},
            {"from_node": "blob", "from_port": "count", "to_node": "verdict", "to_port": "count"},
        ],
    }


def _write_blob_image(path: Path) -> None:
    """Black image with a single bright square → exactly one blob over threshold."""
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[20:40, 20:40] = 255
    assert cv2.imwrite(str(path), img)


def test_list_node_types_shape():
    result = tools.list_node_types()
    assert result["ok"] is True
    by_type = {entry["type"]: entry for entry in result["node_types"]}
    # Every spec'd node type is present with the documented fields.
    assert set(by_type) == set(NODE_SPECS)
    for node_type, spec in NODE_SPECS.items():
        entry = by_type[node_type]
        assert entry["title"] == spec["title"]
        assert entry["inputs"] == spec["inputs"]
        assert entry["outputs"] == spec["outputs"]
        assert isinstance(entry["description"], str)
        assert isinstance(entry["default_config"], dict)


def test_list_examples_shape():
    from core.examples import examples

    result = tools.list_examples()
    assert result["ok"] is True
    by_id = {entry["id"]: entry for entry in result["examples"]}
    # Every registered example is present with the documented fields.
    assert set(by_id) == {ex.example_id for ex in examples()}
    for entry in result["examples"]:
        assert isinstance(entry["name"], str)
        assert isinstance(entry["description"], str)
        assert isinstance(entry["available"], bool)


def test_validate_pipeline_good():
    result = tools.validate_pipeline(_good_count_document())
    assert result["ok"] is True
    assert result["valid"] is True
    assert result["structurally_valid"] is True
    assert result["errors"] == []
    # src runs first, verdict last.
    assert result["levels"][0] == ["src"]
    assert result["levels"][-1] == ["verdict"]


def test_validate_pipeline_wired_wrong():
    # Feed an image output straight into a score input → kind mismatch.
    document = {
        "version": 1,
        "nodes": [
            {"id": "src", "type": "SourceImageNode", "x": 0.0, "y": 0.0, "config": {}},
            {"id": "out", "type": "ScoreOutputNode", "x": 1.0, "y": 0.0, "config": {}},
        ],
        "edges": [
            {"from_node": "src", "from_port": "image", "to_node": "out", "to_port": "score"},
        ],
    }
    result = tools.validate_pipeline(document)
    assert result["ok"] is True
    assert result["valid"] is False
    assert result["structurally_valid"] is False
    assert result["errors"]
    assert "image" in result["errors"][0] and "score" in result["errors"][0]


def test_validate_pipeline_unconfigured_node_is_structurally_valid():
    # A TemplateMatchNode with no template: wiring is fine but the runtime
    # resource is missing → applyable (structurally_valid) yet not runnable.
    document = {
        "version": 1,
        "nodes": [
            {"id": "src", "type": "SourceImageNode", "x": 0.0, "y": 0.0, "config": {}},
            {"id": "tm", "type": "TemplateMatchNode", "x": 1.0, "y": 0.0, "config": {}},
        ],
        "edges": [
            {"from_node": "src", "from_port": "image", "to_node": "tm", "to_port": "image"},
        ],
    }
    result = tools.validate_pipeline(document)
    assert result["ok"] is True
    assert result["structurally_valid"] is True
    assert result["valid"] is False
    assert result["errors"]  # the missing-template message
    # Structural levels are still reported so the client can lay the graph out.
    assert result["levels"] == [["src"], ["tm"]]


def test_run_pipeline_produces_verdict(tmp_path: Path):
    image_path = tmp_path / "part.png"
    _write_blob_image(image_path)

    result = tools.run_pipeline(_good_count_document(), str(image_path))
    assert result["ok"] is True
    assert result["had_verdict"] is True
    assert result["verdict"] == "PASS"
    assert result["passed"] is True
    assert not result["failed_nodes"]
    # The verdict node's serialized output is a JSON-safe bool.
    assert result["outputs"]["verdict"]["verdict"]["value"] is True


def test_run_pipeline_bad_image_path():
    result = tools.run_pipeline(_good_count_document(), "does_not_exist.png")
    assert result["ok"] is False
    assert result["error"]["type"]


def test_save_load_round_trip(tmp_path: Path):
    document = _good_count_document()
    path = tmp_path / "pipeline.json"

    saved = tools.save_pipeline(str(path), document)
    assert saved["ok"] is True
    assert Path(saved["path"]).exists()

    loaded = tools.load_pipeline(str(path))
    assert loaded["ok"] is True
    doc = loaded["document"]
    assert {node["id"] for node in doc["nodes"]} == {"src", "blob", "verdict"}
    assert len(doc["edges"]) == 2
