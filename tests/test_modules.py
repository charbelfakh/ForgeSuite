"""Tests for application module registry."""

from __future__ import annotations

from core.models.modules import (
    DEFAULT_MODULE,
    forgevision_method,
    is_trainable,
    list_trainable_module_ids,
    methods_for_module,
    module_label,
    normalize_record_fields,
)


def test_anomaly_detection_module_methods():
    assert methods_for_module(DEFAULT_MODULE) == ["patchwork", "autoencoder"]
    assert module_label(DEFAULT_MODULE) == "Anomaly Detection"


def test_patchwork_maps_to_patchcore():
    assert forgevision_method(DEFAULT_MODULE, "patchwork") == "patchcore"
    assert forgevision_method(DEFAULT_MODULE, "autoencoder") == "autoencoder"


def test_legacy_category_migrates_to_anomaly_detection():
    module_id, method_id = normalize_record_fields(category="bottle", method="patchcore")
    assert module_id == DEFAULT_MODULE
    assert method_id == "patchwork"


def test_trainable_modules_include_object_detection():
    trainable = list_trainable_module_ids()
    assert "anomaly_detection" in trainable
    assert "object_detection" in trainable
    assert "blob_analysis" not in trainable
    assert is_trainable("blob_analysis") is False
