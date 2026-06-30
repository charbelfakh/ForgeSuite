"""Persistent store for trained model records (Qt-free)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from core.models.modules import is_trainable, normalize_record_fields
from core.models.records import ModelRecord
from core.thresholds import load_thresholds, write_active_threshold


class ModelStoreError(Exception):
    """Raised when manifest persistence fails."""


def _record_to_dict(record: ModelRecord) -> dict:
    return {
        "id": record.id,
        "name": record.name,
        "method": record.method,
        "category": record.category,
        "created_at": record.created_at.isoformat(),
        "num_train_images": record.num_train_images,
        "threshold": record.threshold,
        "weights_path": record.weights_path,
        "source_data_path": record.source_data_path,
        "params": dict(record.params),
        "metrics": dict(record.metrics),
        "classes": list(record.classes),
        "is_active": record.is_active,
        "task": record.task,
    }


def _migrate_metrics(metrics: dict, *, category: str, method: str) -> dict:
    """Scrub legacy ``category``/``method`` leftovers inside a metrics block.

    Older manifests stored MVTec-era values (e.g. ``category: bottle``,
    ``method: patchcore``) inside the metrics dict. Those keys, when present,
    are realigned with the record's normalized fields so metrics no longer
    contradict the top-level record. Numeric metrics are untouched.
    """
    cleaned = dict(metrics)
    if "category" in cleaned:
        cleaned["category"] = category
    if "method" in cleaned:
        cleaned["method"] = method
    return cleaned


def _record_from_dict(data: dict) -> ModelRecord:
    category, method = normalize_record_fields(
        category=str(data["category"]),
        method=str(data["method"]),
    )
    task = str(data.get("task") or "detect")
    if task not in ("detect", "obb"):
        task = "detect"
    return ModelRecord(
        id=str(data["id"]),
        name=str(data["name"]),
        method=method,
        category=category,
        created_at=datetime.fromisoformat(str(data["created_at"])),
        num_train_images=int(data["num_train_images"]),
        threshold=float(data["threshold"]),
        weights_path=str(data["weights_path"]),
        source_data_path=(
            None if data.get("source_data_path") in (None, "") else str(data["source_data_path"])
        ),
        params=dict(data.get("params") or {}),
        metrics=_migrate_metrics(
            dict(data.get("metrics") or {}), category=category, method=method
        ),
        classes=[str(name) for name in (data.get("classes") or [])],
        is_active=bool(data.get("is_active", False)),
        task=task,
    )


class ModelStore:
    """Reads/writes model records from models/manifest.json."""

    MANIFEST_VERSION = 1

    def __init__(self, manifest_path: Path, thresholds_path: Path):
        self._manifest_path = Path(manifest_path)
        self._thresholds_path = Path(thresholds_path)
        self._records: dict[str, ModelRecord] = {}
        self.reload()

    @property
    def manifest_path(self) -> Path:
        return self._manifest_path

    @property
    def thresholds_path(self) -> Path:
        return self._thresholds_path

    def reload(self) -> None:
        """Load records from disk; missing or empty manifest yields an empty store."""
        self._records.clear()
        if not self._manifest_path.exists():
            return
        text = self._manifest_path.read_text(encoding="utf-8").strip()
        if not text:
            return
        payload = json.loads(text)
        if isinstance(payload, list):
            items = payload
        elif isinstance(payload, dict):
            items = payload.get("models", [])
        else:
            raise ModelStoreError(
                f"Invalid manifest at {self._manifest_path!r}: expected list or object"
            )
        migrated = False
        for item in items:
            raw_category = str(item.get("category", ""))
            raw_method = str(item.get("method", ""))
            if item.get("task") is None:
                migrated = True
            record = _record_from_dict(item)
            if raw_category != record.category or raw_method != record.method:
                migrated = True
            if dict(item.get("metrics") or {}) != record.metrics:
                migrated = True
            self._records[record.id] = record
        if migrated:
            self.save()

    def save(self) -> None:
        payload = {
            "version": self.MANIFEST_VERSION,
            "models": [_record_to_dict(record) for record in self.list_models()],
        }
        self._manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with self._manifest_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")

    def list_models(self) -> list[ModelRecord]:
        return sorted(
            self._records.values(),
            key=lambda record: (record.created_at, record.name),
        )

    def get(self, record_id: str) -> ModelRecord | None:
        return self._records.get(record_id)

    def active_for_key(self, category: str, method: str) -> ModelRecord | None:
        """Return the active model record for *category::method*, if any."""
        key = f"{category}::{method}"
        for record in self._records.values():
            if record.key == key and record.is_active:
                return record
        return None

    def find_by_name(self, name: str, *, exclude_id: str | None = None) -> ModelRecord | None:
        key = name.strip().casefold()
        if not key:
            return None
        for record in self._records.values():
            if exclude_id is not None and record.id == exclude_id:
                continue
            if record.name.strip().casefold() == key:
                return record
        return None

    def add(self, record: ModelRecord) -> ModelRecord:
        if record.id in self._records:
            raise ModelStoreError(f"Model id already exists: {record.id!r}")
        module_id, method_id = normalize_record_fields(
            category=record.category,
            method=record.method,
        )
        record.category = module_id
        record.method = method_id
        if not is_trainable(module_id):
            raise ModelStoreError(f"Module {module_id!r} is not trainable")
        if self.find_by_name(record.name):
            raise ModelStoreError(f"Model name already exists: {record.name!r}")
        self._records[record.id] = record
        self.save()
        return record

    def update(self, record: ModelRecord) -> ModelRecord:
        if record.id not in self._records:
            raise ModelStoreError(f"Unknown model id: {record.id!r}")
        module_id, method_id = normalize_record_fields(
            category=record.category,
            method=record.method,
        )
        record.category = module_id
        record.method = method_id
        duplicate = self.find_by_name(record.name, exclude_id=record.id)
        if duplicate is not None:
            raise ModelStoreError(f"Model name already exists: {record.name!r}")
        self._records[record.id] = record
        self.save()
        return record

    def delete(self, record_id: str) -> None:
        if record_id not in self._records:
            raise ModelStoreError(f"Unknown model id: {record_id!r}")
        del self._records[record_id]
        self.save()

    def set_active(self, record_id: str) -> ModelRecord:
        record = self.get(record_id)
        if record is None:
            raise KeyError(f"Unknown model id: {record_id!r}")

        for other in self._records.values():
            if other.key == record.key and other.id != record.id:
                other.is_active = False

        record.is_active = True
        self.save()
        write_active_threshold(
            self._thresholds_path,
            record.category,
            record.method,
            record.threshold,
        )
        return record

    def active_threshold(self, category: str, method: str) -> float | None:
        """Return the threshold for *category::method* from thresholds.json."""
        from core.thresholds import parse_threshold

        data = load_thresholds(self._thresholds_path)
        value = parse_threshold(data, category, method)
        return float(value) if value is not None else None
