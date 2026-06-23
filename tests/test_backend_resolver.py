"""Tests for unified backend resolution in core.models.modules."""

from __future__ import annotations

import pytest

from core.models.modules import (
    DEFAULT_MODULE,
    BackendMethod,
    detection_backend_method,
    forgevision_method,
    resolve_backend,
)


def test_resolve_backend_anomaly_detection_patchwork():
    backend = resolve_backend(DEFAULT_MODULE, "patchwork")
    assert backend == BackendMethod(backend_id="forgevision", backend_method="patchcore")


def test_resolve_backend_anomaly_detection_autoencoder():
    backend = resolve_backend(DEFAULT_MODULE, "autoencoder")
    assert backend == BackendMethod(backend_id="forgevision", backend_method="autoencoder")


def test_resolve_backend_object_detection_yolo():
    backend = resolve_backend("object_detection", "yolo")
    assert backend == BackendMethod(backend_id="yolo", backend_method="yolo")


def test_resolve_backend_rejects_non_trainable_blob():
    with pytest.raises(ValueError, match="trainable=False"):
        resolve_backend("blob_analysis", "default")


def test_resolve_backend_rejects_non_trainable_template():
    with pytest.raises(ValueError, match="trainable=False"):
        resolve_backend("template_matching", "default")


def test_resolve_backend_accepts_legacy_patchcore_alias():
    backend = resolve_backend(DEFAULT_MODULE, "patchcore")
    assert backend.backend_method == "patchcore"


def test_forgevision_method_characterization_matches_resolve_backend():
    for method_id, expected in (("patchwork", "patchcore"), ("autoencoder", "autoencoder")):
        assert forgevision_method(DEFAULT_MODULE, method_id) == expected
        assert (
            forgevision_method(DEFAULT_MODULE, method_id)
            == resolve_backend(DEFAULT_MODULE, method_id).backend_method
        )


def test_detection_backend_method_characterization_matches_resolve_backend():
    assert detection_backend_method("object_detection", "yolo") == "yolo"
    assert (
        detection_backend_method("object_detection", "yolo")
        == resolve_backend("object_detection", "yolo").backend_method
    )


def test_forgevision_method_still_rejects_object_detection():
    with pytest.raises(ValueError, match="anomaly_detection"):
        forgevision_method("object_detection", "yolo")


def test_detection_backend_method_still_rejects_anomaly_detection():
    with pytest.raises(ValueError, match="object_detection"):
        detection_backend_method(DEFAULT_MODULE, "patchwork")
