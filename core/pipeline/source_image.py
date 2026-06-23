"""Resolve Source Image node config to a BGR numpy array (Qt-free)."""

from __future__ import annotations

import glob
import os

import cv2
import numpy as np

SOURCE_MODES = ("file", "folder")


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
    mode = config.get("source_mode", "file")
    if mode == "viewer":
        mode = "file"
    if mode not in SOURCE_MODES:
        raise ValueError(f"Unknown source_mode: {mode!r}")

    if mode == "file":
        path = config.get("image_path", "")
        if not path or not os.path.isfile(path):
            raise ValueError(f"Image file not found: {path!r}")
        bgr = cv2.imread(path)
        if bgr is None:
            raise ValueError(f"Could not read image: {path!r}")
        return bgr

    folder = config.get("folder", "")
    paths = list_folder_images(folder)
    if not paths:
        raise ValueError(f"No images found in folder: {folder!r}")
    index = int(config.get("index", 0)) % len(paths)
    path = paths[index]
    bgr = cv2.imread(path)
    if bgr is None:
        raise ValueError(f"Could not read image: {path!r}")
    return bgr


def source_summary(config: dict) -> str:
    mode = config.get("source_mode", "file")
    if mode == "viewer":
        mode = "file"
    if mode == "file":
        path = config.get("image_path", "")
        return f"file: {os.path.basename(path) if path else '(none)'}"
    folder = config.get("folder", "")
    name = os.path.basename(folder) if folder else "(none)"
    count = len(list_folder_images(folder)) if folder else 0
    index = int(config.get("index", 0))
    if count:
        index = index % count
        return f"folder: {name} [{index + 1}/{count}]"
    return f"folder: {name}"
