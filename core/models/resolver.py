"""Resolve active model weights and threshold for inference (Qt-free)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from core.models.locations import manifest_path, models_root, thresholds_path
from core.models.store import ModelStore
from core.thresholds import load_threshold_from_files

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ActiveModelResolution:
    """Weights file and optional threshold chosen for one category::method key."""

    weights_path: Path
    threshold: float | None
    record_id: str | None = None
    source: str = "legacy"  # "manifest" | "legacy"
    classes: tuple[str, ...] = ()


def _resolve_weights_path(path: Path, *, manifest_dir: Path) -> Path:
    if path.is_file():
        return path
    if not path.is_absolute():
        candidate = (manifest_dir / path).resolve()
        if candidate.is_file():
            return candidate
        # Frozen-build fallbacks: next to the exe, then inside the PyInstaller
        # bundle (weights shipped via the spec's models/ datas). Lets a relative
        # manifest weights_path resolve in dist/ForgeStation even when the manifest
        # dir itself is read-only or absent.
        from core.models.locations import weights_search_base_dirs

        for base in weights_search_base_dirs():
            bundled_candidate = (base / path).resolve()
            if bundled_candidate.is_file():
                return bundled_candidate
    return path


def _legacy_weights_path(category: str, method: str, *, base_dir: Path | None = None) -> Path:
    from core.models.modules import forgevision_method, normalize_method_id, normalize_module_id

    raw_category = category.strip()
    raw_method = method.strip()
    module_id = normalize_module_id(raw_category)
    method_id = normalize_method_id(module_id, raw_method)
    fv_method = forgevision_method(module_id, method_id)

    local_root = models_root(base_dir)
    candidates: list[Path] = []
    if raw_category != module_id or raw_method != method_id:
        candidates.append(local_root / f"{raw_category}_{raw_method}.pth")
        candidates.append(local_root / f"{raw_category}_{fv_method}.pth")
    candidates.extend(
        [
            local_root / f"{module_id}_{method_id}.pth",
            local_root / f"{module_id}_{fv_method}.pth",
        ]
    )
    if module_id == "anomaly_detection":
        candidates.append(local_root / f"bottle_{fv_method}.pth")

    for path in candidates:
        if path.is_file():
            return path

    try:
        from forgevision.config import RunConfig

        cfg = RunConfig(category=module_id, method=fv_method)
        for name in {p.name for p in candidates}:
            fv_path = cfg.models_dir / name
            if fv_path.is_file():
                return fv_path
        return cfg.models_dir / f"{module_id}_{fv_method}.pth"
    except ImportError:
        return candidates[0]


def _legacy_threshold(
    store: ModelStore,
    category: str,
    method: str,
    *,
    weights_path: Path,
    base_dir: Path | None = None,
) -> float | None:
    value = store.active_threshold(category, method)
    if value is not None:
        return value
    candidates = [
        thresholds_path(base_dir),
        weights_path.parent / "thresholds.json",
        weights_path.parent.parent / "eval" / "thresholds.json",
    ]
    return load_threshold_from_files(candidates, category, method)


def resolve_active_model(
    category: str,
    method: str,
    *,
    manifest: Path | None = None,
    thresholds: Path | None = None,
    base_dir: Path | None = None,
) -> ActiveModelResolution:
    """
    Choose weights and threshold for ForgeVision inference.

    Priority:
      1. Active ``ModelRecord`` in the manifest whose weights file exists.
      2. Legacy ForgeVision checkpoint path under ``RunConfig.models_dir`` (or
         ``models/{category}_{method}.pth`` when forgevision is not installed).

    Threshold priority when using the manifest record: the record's threshold.
    Legacy fallback: thresholds.json (via ``ModelStore`` / ForgeVision paths).
    """
    manifest_file = manifest or manifest_path(base_dir)
    thresholds_file = thresholds or thresholds_path(base_dir)
    store = ModelStore(manifest_file, thresholds_file)
    manifest_dir = manifest_file.parent

    active = store.active_for_key(category, method)
    if active is not None:
        weights = _resolve_weights_path(Path(active.weights_path), manifest_dir=manifest_dir)
        if weights.is_file():
            return ActiveModelResolution(
                weights_path=weights,
                threshold=active.threshold,
                record_id=active.id,
                source="manifest",
                classes=tuple(active.classes),
            )
        log.warning(
            "Active model %s weights missing at %s — falling back to legacy path",
            active.id,
            weights,
        )

    legacy_weights = _legacy_weights_path(category, method, base_dir=base_dir)
    return ActiveModelResolution(
        weights_path=legacy_weights,
        threshold=_legacy_threshold(
            store,
            category,
            method,
            weights_path=legacy_weights,
            base_dir=base_dir,
        ),
        record_id=None,
        source="legacy",
    )
