"""
ForgeVision-backed training — all PyTorch / ForgeVision imports stay in this module.

Implements the core.models.trainer.Trainer protocol for patchcore and autoencoder.
"""

from __future__ import annotations

import importlib.util
import os
import time
import uuid
from collections.abc import Callable
from pathlib import Path

import numpy as np

from core.models.records import TrainConfig, TrainResult


def forgevision_available() -> bool:
    """True when forgevision and torch are importable."""
    return (
        importlib.util.find_spec("forgevision") is not None
        and importlib.util.find_spec("torch") is not None
    )


def suggest_threshold_from_scores(
    scores: list[float],
    method: str,
    *,
    percentile: float = 99.5,
    k_std: float = 3.0,
    fallback: float = 0.5,
) -> float:
    """
    Derive a decision threshold from in-distribution training scores.

    patchcore: high percentile of image scores (max smoothed map by default).
    autoencoder: mean + k * std of reconstruction-based image scores.
    """
    if not scores:
        return fallback
    if method == "patchcore":
        if len(scores) == 1:
            return float(scores[0])
        return float(np.percentile(scores, percentile))
    if len(scores) >= 2:
        return float(np.mean(scores) + k_std * np.std(scores))
    return float(scores[0])


class _ImagePathDataset:
    """Minimal dataset over arbitrary image paths (ForgeVision batch tuple shape)."""

    def __init__(self, image_paths: list[str], transform, image_size: int) -> None:
        self._paths = image_paths
        self._transform = transform
        self._image_size = image_size

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, idx: int):
        import torch
        from PIL import Image

        path = Path(self._paths[idx])
        image = Image.open(path).convert("RGB")
        image = self._transform(image)
        mask = torch.zeros(1, self._image_size, self._image_size, dtype=torch.float32)
        meta = {
            "image_path": str(path),
            "mask_path": "",
            "label": 0,
            "defect_type": "good",
            "split": "train",
        }
        return image, mask, meta


def _build_train_loader(
    image_paths: list[str],
    image_size: int,
    batch_size: int,
    *,
    augment: bool,
):
    from torch.utils.data import DataLoader

    from forgevision.core.dataset import EvalTransform, TrainTransform

    transform = TrainTransform(image_size) if augment else EvalTransform(image_size)
    dataset = _ImagePathDataset(image_paths, transform, image_size)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=augment,
        num_workers=0,
    )


def _fit_patchcore_with_progress(method, train_loader, progress: Callable[[int, str], None]) -> None:
    import torch
    import torch.nn.functional as F

    from forgevision.methods.patchcore.coreset import greedy_coreset_indices
    from forgevision.methods.patchcore.nn_search import nearest_neighbour_distances

    cfg = method.cfg
    total_images = len(train_loader.dataset)
    progress(0, f"Extracting features from 0/{total_images} images")

    all_patches: list[torch.Tensor] = []
    processed = 0
    for images, _masks, _meta in train_loader:
        images = images.to(method.device, non_blocking=True)
        patches = method._extract_patch_features(images)
        all_patches.append(patches)
        processed += images.size(0)
        pct = min(85, 5 + int(80 * processed / max(total_images, 1)))
        progress(pct, f"Extracted features from {processed}/{total_images} images")

    progress(88, "Building coreset memory bank")
    features = torch.cat(all_patches, dim=0)
    n_total = features.shape[0]
    n_coreset = max(1, int(n_total * cfg.coreset_ratio))
    indices = greedy_coreset_indices(features, n_coreset, seed=cfg.seed)
    method.memory_bank = features[indices].contiguous()

    try:
        method.memory_bank = method.memory_bank.to(method.device)
        _ = nearest_neighbour_distances(
            method.memory_bank[: min(64, len(method.memory_bank))],
            method.memory_bank,
            query_chunk=64,
            memory_chunk=256,
            use_gpu=True,
        )
    except torch.cuda.OutOfMemoryError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        method.memory_bank = method.memory_bank.cpu()

    progress(95, f"Memory bank ready ({method.memory_bank.shape[0]:,} patches)")


def _fit_autoencoder_with_progress(method, train_loader, progress: Callable[[int, str], None]) -> None:
    import torch
    import torch.nn as nn
    from torch.amp import GradScaler, autocast

    cfg = method.cfg
    optimizer = torch.optim.Adam(method.model.parameters(), lr=cfg.learning_rate)
    criterion = nn.MSELoss()
    use_amp = cfg.use_amp and method.device.type == "cuda"
    scaler = GradScaler(method.device.type, enabled=use_amp)

    method.epoch_losses = []
    epochs = cfg.epochs
    for epoch in range(1, epochs + 1):
        method.model.train()
        running_loss = 0.0
        num_batches = 0

        for images, _masks, _meta in train_loader:
            images = images.to(method.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with autocast(method.device.type, enabled=use_amp):
                recon = method.model(images)
                loss = criterion(recon, images)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            num_batches += 1

        avg_loss = running_loss / max(num_batches, 1)
        method.epoch_losses.append(avg_loss)
        pct = min(90, int(90 * epoch / max(epochs, 1)))
        progress(pct, f"epoch {epoch}/{epochs} loss={avg_loss:.6f}")


def _score_training_images(method, train_loader) -> list[float]:
    import torch

    scores: list[float] = []
    with torch.no_grad():
        for images, _masks, _meta in train_loader:
            batch_scores, _maps = method.score(images.to(method.device, non_blocking=True))
            scores.extend(batch_scores.cpu().tolist())
    return scores


class ForgeVisionTrainer:
    """Train PatchCore / autoencoder models via ForgeVision."""

    def __init__(self, output_root: Path | str = "models", *, device: str | None = "cpu"):
        self._output_root = Path(output_root)
        self._device_override = device

    def train(
        self,
        config: TrainConfig,
        progress: Callable[[int, str], None],
    ) -> TrainResult:
        if not forgevision_available():
            raise ImportError(
                "ForgeVision training requires forgevision and torch; "
                "install with: pip install -e ../forgevision"
            )
        from core.models.modules import normalize_record_fields, resolve_backend

        module_id, method_id = normalize_record_fields(
            category=config.category,
            method=config.method,
        )
        backend = resolve_backend(module_id, method_id)
        if backend.backend_method not in ("patchcore", "autoencoder"):
            raise ValueError(f"Unsupported method: {config.method!r}")
        fv_method = backend.backend_method
        if not config.image_paths:
            raise ValueError("TrainConfig.image_paths must not be empty")

        image_paths = [str(Path(p)) for p in config.image_paths]
        for path in image_paths:
            if not Path(path).is_file():
                raise FileNotFoundError(f"Training image not found: {path}")

        from forgevision.config import RunConfig, checkpoint_path
        from forgevision.core.factory import create_method
        from forgevision.core.utils import set_seed

        model_id = str(config.params.get("model_id") or uuid.uuid4())
        out_dir = self._output_root / model_id
        out_dir.mkdir(parents=True, exist_ok=True)

        image_size = int(config.params.get("image_size", 256))
        batch_size = int(config.params.get("batch_size", 8))
        epochs = int(config.params.get("epochs", 50))
        seed = int(config.params.get("seed", 42))
        percentile = float(config.params.get("threshold_percentile", 99.5))

        prev_device = os.environ.get("FORGEVISION_DEVICE")
        if self._device_override:
            os.environ["FORGEVISION_DEVICE"] = self._device_override
        elif not prev_device:
            os.environ["FORGEVISION_DEVICE"] = "cpu"

        started = time.perf_counter()
        try:
            set_seed(seed)
            run_cfg = RunConfig(
                method=fv_method,
                category=module_id,
                image_size=image_size,
                batch_size=batch_size,
                epochs=epochs,
                learning_rate=float(config.params.get("learning_rate", 1e-3)),
                coreset_ratio=float(config.params.get("coreset_ratio", 0.01)),
                models_dir=out_dir,
                num_workers=0,
                seed=seed,
                use_amp=bool(config.params.get("use_amp", False)),
            )

            augment = fv_method == "autoencoder"
            train_loader = _build_train_loader(
                image_paths,
                image_size,
                batch_size,
                augment=augment,
            )
            eval_loader = _build_train_loader(
                image_paths,
                image_size,
                batch_size,
                augment=False,
            )

            method = create_method(run_cfg)
            if fv_method == "patchcore":
                _fit_patchcore_with_progress(method, train_loader, progress)
            else:
                _fit_autoencoder_with_progress(method, train_loader, progress)

            weights_path = checkpoint_path(module_id, fv_method, out_dir)
            method.save(weights_path)

            progress(96, "Scoring training images for threshold")
            scores = _score_training_images(method, eval_loader)
            suggested_threshold = suggest_threshold_from_scores(
                scores,
                fv_method,
                percentile=percentile,
            )
            progress(100, "Training complete")

            metrics: dict = {
                "trainer": "forgevision",
                "method": method_id,
                "category": module_id,
                "n_calibration_scores": len(scores),
            }
            if fv_method == "autoencoder" and method.epoch_losses:
                metrics["final_loss"] = method.epoch_losses[-1]

            return TrainResult(
                weights_path=str(weights_path),
                suggested_threshold=suggested_threshold,
                num_images=len(image_paths),
                metrics=metrics,
                duration_s=time.perf_counter() - started,
            )
        finally:
            if self._device_override:
                if prev_device is None:
                    os.environ.pop("FORGEVISION_DEVICE", None)
                else:
                    os.environ["FORGEVISION_DEVICE"] = prev_device
            elif prev_device is None:
                os.environ.pop("FORGEVISION_DEVICE", None)
