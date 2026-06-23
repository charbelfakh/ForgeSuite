"""Application modules and their training methods (Qt-free)."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_MODULE = "anomaly_detection"

# module_id -> descriptor with label, trainable flag, and method -> backend mapping
MODULES: dict[str, dict] = {
    "anomaly_detection": {
        "label": "Anomaly Detection",
        "trainable": True,
        "methods": {
            "patchwork": {
                "backend_id": "forgevision",
                "backend_method": "patchcore",
            },
            "autoencoder": {
                "backend_id": "forgevision",
                "backend_method": "autoencoder",
            },
        },
    },
    "blob_analysis": {
        "label": "Blob Analysis",
        "trainable": False,
        "methods": {
            "default": None,
        },
    },
    "template_matching": {
        "label": "Template Matching",
        "trainable": False,
        "methods": {
            "default": None,
        },
    },
    "object_detection": {
        "label": "Object Detection",
        "trainable": True,
        "methods": {
            "yolo": {
                "backend_id": "yolo",
                "backend_method": "yolo",
            },
        },
    },
}

_LEGACY_MODULE_VALUES = {
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
    "anomaly detection",
    "Anomaly Detection",
}

_METHOD_ALIASES = {
    "patchcore": "patchwork",
}


@dataclass(frozen=True)
class BackendMethod:
    """Resolved training/inference backend for one module method."""

    backend_id: str
    backend_method: str


def list_module_ids() -> list[str]:
    return list(MODULES.keys())


def list_trainable_module_ids() -> list[str]:
    return [module_id for module_id in MODULES if is_trainable(module_id)]


def is_trainable(module_id: str) -> bool:
    module_id = normalize_module_id(module_id)
    return bool(MODULES.get(module_id, {}).get("trainable", True))


def module_label(module_id: str) -> str:
    module_id = normalize_module_id(module_id)
    return str(MODULES.get(module_id, {}).get("label", module_id))


def methods_for_module(module_id: str) -> list[str]:
    methods = MODULES.get(module_id, {}).get("methods", {})
    return list(methods.keys())


def method_label(method_id: str, *, module_id: str | None = None) -> str:
    mod = normalize_module_id(module_id or DEFAULT_MODULE)
    mid = normalize_method_id(mod, method_id)
    return mid.replace("_", " ").title()


def _method_backend_method(entry: object) -> str | None:
    if entry is None:
        return None
    if isinstance(entry, dict):
        value = entry.get("backend_method")
        return str(value) if value is not None else None
    return str(entry)


def normalize_module_id(value: str) -> str:
    raw = value.strip()
    if raw in MODULES:
        return raw
    lowered = raw.lower().replace("_", " ")
    for module_id in MODULES:
        if module_id.replace("_", " ") == lowered:
            return module_id
    if raw in _LEGACY_MODULE_VALUES or raw.lower() in {v.lower() for v in _LEGACY_MODULE_VALUES}:
        return DEFAULT_MODULE
    return raw if raw in MODULES else DEFAULT_MODULE


def normalize_method_id(module_id: str, method: str) -> str:
    raw = method.strip()
    alias = _METHOD_ALIASES.get(raw, raw)
    available = methods_for_module(module_id)
    if alias in available:
        return alias
    if raw in available:
        return raw
    for ui_id, entry in MODULES.get(module_id, {}).get("methods", {}).items():
        backend_method = _method_backend_method(entry)
        if backend_method is not None and raw == backend_method:
            return ui_id
    return available[0] if available else raw


def resolve_backend(module_id: str, method_id: str) -> BackendMethod:
    """Return the backend id and backend-specific method for a trainable module method."""
    module_id = normalize_module_id(module_id)
    if not is_trainable(module_id):
        raise ValueError(
            f"Module {module_id!r} has no backend methods (trainable=False)"
        )
    method_id = normalize_method_id(module_id, method_id)
    methods = MODULES.get(module_id, {}).get("methods", {})
    entry = methods.get(method_id)
    if not isinstance(entry, dict):
        raise ValueError(
            f"Unknown method {method_id!r} for module {module_id!r}. "
            f"Choose from: {list(methods.keys())}"
        )
    backend_id = entry.get("backend_id")
    backend_method = entry.get("backend_method")
    if not backend_id or not backend_method:
        raise ValueError(
            f"Unknown method {method_id!r} for module {module_id!r}. "
            f"Choose from: {list(methods.keys())}"
        )
    return BackendMethod(
        backend_id=str(backend_id),
        backend_method=str(backend_method),
    )


def forgevision_method(module_id: str, method_id: str) -> str:
    module_id = normalize_module_id(module_id)
    if not is_trainable(module_id):
        raise ValueError(
            f"Module {module_id!r} has no ForgeVision methods (trainable=False)"
        )
    if module_id != "anomaly_detection":
        raise ValueError(
            f"forgevision_method applies only to anomaly_detection, not {module_id!r}"
        )
    return resolve_backend(module_id, method_id).backend_method


def detection_backend_method(module_id: str, method_id: str) -> str:
    """Map UI method ids to object-detection backend ids (not ForgeVision)."""
    module_id = normalize_module_id(module_id)
    if module_id != "object_detection":
        raise ValueError(
            f"detection_backend_method applies only to object_detection, not {module_id!r}"
        )
    return resolve_backend(module_id, method_id).backend_method


def normalize_record_fields(*, category: str, method: str) -> tuple[str, str]:
    """Return (module_id, method_id) with legacy values migrated."""
    module_id = normalize_module_id(category)
    method_id = normalize_method_id(module_id, method)
    return module_id, method_id
