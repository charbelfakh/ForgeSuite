"""Resolve Source Image node config to a BGR numpy array (Qt-free)."""

from __future__ import annotations

import glob
import os

import cv2
import numpy as np

from core.asset_paths import resolve_asset_path

SOURCE_MODES = ("file", "folder")


def read_image_bgr(path: str) -> np.ndarray | None:
    """Read an image file as 3-channel BGR, flattening any alpha onto white.

    Plain ``cv2.imread`` uses ``IMREAD_COLOR``, which discards the alpha channel
    without compositing — a transparent-background PNG (common for barcodes /
    labels / logos) then renders its transparent pixels as whatever raw RGB sits
    underneath (frequently black), which can hide black barcode bars entirely.
    We composite over white so transparent regions become a clean white
    background. Returns ``None`` when the file cannot be decoded.
    """
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        return None
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        bgr = image[:, :, :3].astype(np.float32)
        alpha = (image[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
        white = np.full_like(bgr, 255.0)
        composited = bgr * alpha + white * (1.0 - alpha)
        return np.clip(composited, 0, 255).astype(np.uint8)
    if image.shape[2] == 3:
        return image
    # Unexpected channel count — coerce to 3-channel BGR best-effort.
    return cv2.cvtColor(image[:, :, :1], cv2.COLOR_GRAY2BGR)


def resolve_source_mode(config: dict) -> str:
    """Return normalized source mode: ``file`` or ``folder``."""
    mode = config.get("source_mode")
    if mode in (None, "", "viewer"):
        mode = "file"
    mode = str(mode)
    if mode == "folder":
        return "folder"
    if mode != "file":
        raise ValueError(f"Unknown source_mode: {mode!r}")
    folder = str(config.get("folder", "")).strip()
    image_path = str(config.get("image_path", "")).strip()
    if folder and not image_path and folder_image_count(folder) > 0:
        return "folder"
    return "file"


def list_folder_images(folder: str) -> list[str]:
    if not folder or not os.path.isdir(folder):
        return []
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
    paths: list[str] = []
    for ext in exts:
        paths += glob.glob(os.path.join(folder, ext))
        paths += glob.glob(os.path.join(folder, ext.upper()))
    return sorted(set(paths))


def load_source_from_config(config: dict) -> np.ndarray:
    """Load image bytes for a SourceImageNode config dict."""
    mode = resolve_source_mode(config)

    if mode == "file":
        # Bundled example pipelines store repo-relative paths; anchor them to the
        # repo/bundle root. A user's absolute paths pass through unchanged.
        path = resolve_asset_path(config.get("image_path", ""))
        if not path or not os.path.isfile(path):
            raise ValueError(f"Image file not found: {path!r}")
        bgr = read_image_bgr(path)
        if bgr is None:
            raise ValueError(f"Could not read image: {path!r}")
        return bgr

    folder = config.get("folder", "")
    paths = list_folder_images(folder)
    if not paths:
        raise ValueError(f"No images found in folder: {folder!r}")
    index = int(config.get("index", 0)) % len(paths)
    path = paths[index]
    bgr = read_image_bgr(path)
    if bgr is None:
        raise ValueError(f"Could not read image: {path!r}")
    return bgr


def source_summary(config: dict) -> str:
    mode = resolve_source_mode(config)
    if mode == "file":
        path = config.get("image_path", "")
        return f"file: {os.path.basename(path) if path else '(none)'}"
    folder = config.get("folder", "")
    name = os.path.basename(folder) if folder else "(none)"
    count = folder_image_count(folder)
    index = int(config.get("index", 0))
    if count:
        index = index % count
        return f"folder: {name} [{index + 1}/{count}]"
    return f"folder: {name}"


def folder_image_count(folder: str) -> int:
    return len(list_folder_images(folder))


def advance_folder_source_index(config: dict) -> bool:
    """Advance folder index by one (wrap). Returns True when index changed."""
    if resolve_source_mode(config) != "folder":
        return False
    paths = list_folder_images(str(config.get("folder", "")))
    if len(paths) <= 1:
        return False
    current = int(config.get("index", 0)) % len(paths)
    config["index"] = (current + 1) % len(paths)
    return True


def auto_run_image_indices(config: dict) -> list[int]:
    """
    Return source-image indices to execute for an auto-run session.

    Single-file sources run once. Folder sources run every image index in order.
    """
    mode = resolve_source_mode(config)
    if mode == "file":
        return [0]
    folder = str(config.get("folder", ""))
    count = folder_image_count(folder)
    if count == 0:
        raise ValueError(f"No images found in folder: {folder!r}")
    return list(range(count))
