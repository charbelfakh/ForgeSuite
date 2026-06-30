"""ForgeVision tool adapter."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from core.thresholds import load_threshold_from_files, parse_threshold
from core.tools.base import ToolLoadContext

METHODS = ["patchwork", "autoencoder"]

log = logging.getLogger(__name__)


def parse_preset(preset: str) -> tuple[str, str]:
    """Split a category::method key (legacy or derived from a model record)."""
    from core.models.presets import resolve_record_for_preset

    record = resolve_record_for_preset(preset)
    if record is not None:
        return record.category, record.method
    if "::" in preset:
        category, method = preset.split("::", 1)
        from core.models.modules import normalize_method_id, normalize_module_id

        module_id = normalize_module_id(category)
        method_id = normalize_method_id(module_id, method)
        return module_id, method_id
    raise ValueError(f"Unknown preset format: {preset!r}")


def _to_numpy(x) -> np.ndarray:
    try:
        import torch

        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(x)


class ForgeVisionAdapter:
    def __init__(self):
        self._method = None
        self._cfg = None
        self.image_size = 256

    @property
    def is_loaded(self) -> bool:
        return self._method is not None

    def load(
        self,
        category: str,
        method_name: str,
        *,
        weights_path: Path | str | None = None,
        threshold: float | None = None,
    ):
        from forgevision.config import RunConfig
        from forgevision.core.factory import create_method

        cfg = RunConfig(category=category, method=method_name)
        method = create_method(cfg)
        if weights_path is not None:
            model_path = Path(weights_path)
        else:
            model_path = cfg.models_dir / f"{category}_{method_name}.pth"
        method.load(model_path)

        self._cfg = cfg
        self._method = method
        self.image_size = getattr(cfg, "image_size", 256)
        if threshold is None:
            threshold = self._autoload_threshold(cfg, category, method_name)
        return model_path, threshold

    def infer(self, roi_bgr: np.ndarray):
        import torch

        rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        size = int(self.image_size)
        resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
        arr = resized.astype(np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            image_scores, anomaly_maps = self._method.score(tensor)
        score = float(_to_numpy(image_scores).reshape(-1)[0])
        amap = _to_numpy(anomaly_maps).squeeze()
        return score, amap

    @staticmethod
    def _autoload_threshold(cfg, category, method_name):
        try:
            models_dir = cfg.models_dir
            candidates = [
                models_dir.parent / "eval" / "thresholds.json",
                models_dir / "thresholds.json",
            ]
        except Exception as exc:
            log.debug("Could not resolve models_dir for threshold autoload: %s", exc)
            return None
        return load_threshold_from_files(candidates, category, method_name)


@dataclass
class ForgeVisionLoadedTool:
    image_size: int
    default_threshold: float | None
    _adapter: ForgeVisionAdapter

    def infer(self, roi_bgr: np.ndarray) -> tuple[float, np.ndarray]:
        return self._adapter.infer(roi_bgr)


class ForgeVisionTool:
    name = "AnomalyDetection"

    def list_presets(self) -> list[str]:
        from core.models.presets import list_model_presets

        return list_model_presets()

    def load(self, ctx: ToolLoadContext) -> ForgeVisionLoadedTool:
        if not ctx.preset:
            raise ValueError(
                "AnomalyDetection requires ToolLoadContext.preset (manifest model id)."
            )
        preset = ctx.preset
        from core.models.presets import resolve_record_for_preset

        record = resolve_record_for_preset(preset)
        if record is None:
            raise FileNotFoundError(
                f"No trained model for preset {preset!r}. "
                "Train a model in the Models tab first."
            )
        from core.models.presets import ANOMALY_DETECTION_MODULE

        if record.category != ANOMALY_DETECTION_MODULE:
            raise ValueError(
                f"Preset {preset!r} is not an anomaly-detection model "
                f"(category={record.category!r})."
            )
        weights_path = Path(record.weights_path)
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"Weights file missing for model {record.name!r}: {weights_path}"
            )

        adapter = ForgeVisionAdapter()
        # Load on CPU by default so CUDA init does not block the Qt UI thread/process.
        prev_device = os.environ.get("FORGEVISION_DEVICE")
        if not prev_device:
            os.environ["FORGEVISION_DEVICE"] = "cpu"
        try:
            from core.models.modules import resolve_backend

            backend = resolve_backend(record.category, record.method)
            if backend.backend_id != "forgevision":
                raise ValueError(
                    f"ForgeVisionTool cannot load backend {backend.backend_id!r} "
                    f"for module {record.category!r}"
                )
            model_path, threshold = adapter.load(
                record.category,
                backend.backend_method,
                weights_path=weights_path,
                threshold=record.threshold,
            )
        finally:
            if prev_device is None:
                os.environ.pop("FORGEVISION_DEVICE", None)
            else:
                os.environ["FORGEVISION_DEVICE"] = prev_device
        log.info(
            "Loaded model record=%s preset=%s weights=%s threshold=%s",
            record.id,
            preset,
            model_path,
            threshold,
        )
        if threshold is None:
            log.warning(
                "No threshold on model %s; set threshold manually", record.name)
        return ForgeVisionLoadedTool(
            image_size=adapter.image_size,
            default_threshold=threshold,
            _adapter=adapter,
        )
