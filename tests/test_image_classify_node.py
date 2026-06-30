"""Tests for the Image Classify pipeline node and its wiring."""

from __future__ import annotations

import numpy as np

from core.pipeline.node import ImageClassifyNode
from core.pipeline.specs import (
    PALETTE_NODE_TYPES,
    get_node_spec,
    validate_node_connection,
)
from core.pipeline.serialization import (
    PIPELINE_VERSION,
    PipelineDocument,
    SerializedNode,
    default_node_config,
    document_from_dict,
    document_to_dict,
)
from core.pipeline.types import PipelineValue


class _FakeClassifier:
    def classify(self, bgr):
        return ("defect", 0.88)


def test_image_classify_node_outputs_score_and_label():
    node = ImageClassifyNode("clf", classifier=_FakeClassifier())
    out = node.run({"image": PipelineValue("image", np.zeros((8, 8, 3), dtype=np.uint8))})
    assert out["score"].kind == "score"
    assert out["score"].data == 0.88
    assert out["label"].kind == "label"
    assert out["label"].data == "defect"


def test_image_classify_in_palette_and_specs():
    assert "ImageClassifyNode" in PALETTE_NODE_TYPES
    spec = get_node_spec("ImageClassifyNode")
    assert spec["inputs"] == {"image": "image"}
    assert spec["outputs"] == {"score": "score", "label": "label"}
    assert default_node_config("ImageClassifyNode") == {"tool": "ObjectDetection", "preset": ""}


def test_image_classify_score_connects_to_threshold_verdict():
    # The confidence score can drive a Threshold Verdict.
    validate_node_connection("ImageClassifyNode", "score", "ThresholdVerdictNode", "score")
    # The label can feed a wildcard Display Output.
    validate_node_connection("ImageClassifyNode", "label", "DisplayOutputNode", "value")


def test_image_classify_serialization_round_trip():
    doc = PipelineDocument(
        version=PIPELINE_VERSION,
        nodes=[SerializedNode("clf", "ImageClassifyNode", 0.0, 0.0,
                              {"tool": "ObjectDetection", "preset": "MyClsModel"})],
        edges=[],
    )
    restored = document_from_dict(document_to_dict(doc))
    assert restored.nodes[0].config["preset"] == "MyClsModel"
