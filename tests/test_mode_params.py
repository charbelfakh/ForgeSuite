"""Tests for backend-driven mode-dependent parameter visibility."""

from __future__ import annotations

from core.pipeline.serialization import default_node_config
from core.pipeline.specs import (
    NODE_MODE_CHOICES,
    NODE_MODE_PARAMS,
    hidden_params_for_mode,
    mode_choices,
    mode_field_for,
)


def test_mode_choices_match_mode_params():
    # The dialog's mode selector vocabulary must stay aligned with the
    # backend visibility map: same node types, same mode values.
    assert set(NODE_MODE_CHOICES) == set(NODE_MODE_PARAMS)
    for node_type, (_field, modes) in NODE_MODE_PARAMS.items():
        choice_values = {value for _label, value in mode_choices(node_type)}
        assert choice_values == set(modes), node_type


def test_mode_field_lookup():
    assert mode_field_for("ContrastNode") == "mode"
    assert mode_field_for("ThresholdImageNode") == "method"
    assert mode_field_for("CountVerdictNode") == "mode"
    assert mode_field_for("BlurNode") is None  # no modes → no field


def test_contrast_hidden_params_per_mode():
    assert hidden_params_for_mode("ContrastNode", "linear") == {"gamma", "clip_limit"}
    assert hidden_params_for_mode("ContrastNode", "gamma") == {"alpha", "beta", "clip_limit"}
    assert hidden_params_for_mode("ContrastNode", "clahe") == {"alpha", "beta", "gamma"}


def test_threshold_hidden_params_per_mode():
    assert hidden_params_for_mode("ThresholdImageNode", "binary") == {"block_size", "c"}
    assert hidden_params_for_mode("ThresholdImageNode", "otsu") == {"thresh", "block_size", "c"}
    assert hidden_params_for_mode("ThresholdImageNode", "adaptive") == {"thresh"}


def test_count_verdict_hidden_params_per_mode():
    assert hidden_params_for_mode("CountVerdictNode", "min") == {"max_expected"}
    assert hidden_params_for_mode("CountVerdictNode", "range") == set()


def test_unknown_node_or_mode_hides_nothing():
    assert hidden_params_for_mode("BlurNode", "gaussian") == set()
    # An unknown mode hides every mode-controlled param (nothing matches).
    assert hidden_params_for_mode("ContrastNode", "???") == {"alpha", "beta", "gamma", "clip_limit"}


def test_mode_params_reference_real_config_keys():
    # Every parameter named in the visibility map must be a real config key on the node.
    for node_type, (field, modes) in NODE_MODE_PARAMS.items():
        config = default_node_config(node_type)
        assert field in config, f"{node_type}: mode field {field!r} not in default config"
        for params in modes.values():
            for param in params:
                assert param in config, f"{node_type}: param {param!r} not in default config"
