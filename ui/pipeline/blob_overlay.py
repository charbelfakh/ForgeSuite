"""Blob overlay helpers for the pipeline result panel."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from core.blob_analysis import BlobInfo


def infer_background_size(blobs: Sequence[BlobInfo], *, min_size: int = 200) -> tuple[int, int]:
    """Choose a background aspect ratio from blob extents, or square when empty."""
    if not blobs:
        return (min_size, min_size)
    max_x = max(blob.bbox_norm[0] + blob.bbox_norm[2] for blob in blobs)
    max_y = max(blob.bbox_norm[1] + blob.bbox_norm[3] for blob in blobs)
    width = max(int(round(max_x * 1000)), min_size)
    height = max(int(round(max_y * 1000)), min_size)
    return (width, height)


def neutral_background_for_blobs(
    blobs: Sequence[BlobInfo],
    *,
    min_size: int = 200,
) -> np.ndarray:
    """Dark neutral BGR canvas sized to blob layout when no source image is available."""
    width, height = infer_background_size(blobs, min_size=min_size)
    return np.full((height, width, 3), 48, dtype=np.uint8)
