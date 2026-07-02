"""Dialog for picking caliper inspection zones on a connected source image."""

from __future__ import annotations

from typing import Callable

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtWidgets import QDialog, QLabel, QPushButton, QVBoxLayout

from core import NormRect
from core.caliper_zones import scan_band_from_config, scan_band_to_norm_rect
from ui.image_viewer import ImageViewer


def open_caliper_zone_picker(
    image: np.ndarray,
    *,
    node_type: str,
    config: dict[str, object],
    region: str,
    on_apply: Callable[[NormRect], None],
    parent=None,
) -> QDialog:
    height, width = image.shape[:2]
    if region == "region2":
        band = scan_band_from_config(config, prefix="r2_")
        title = "Pick inspection zone — region 2"
    else:
        band = scan_band_from_config(config)
        title = "Pick inspection zone"

    initial = scan_band_to_norm_rect(band, width, height)
    initial_rect = QRectF(initial.x, initial.y, initial.width, initial.height)

    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    dialog.setModal(False)
    dialog.setAttribute(Qt.WA_DeleteOnClose)
    dialog.resize(640, 520)

    layout = QVBoxLayout(dialog)
    layout.addWidget(
        QLabel(
            "Drag a rectangle over the area to inspect for edges. "
            "The scan runs across the long side of the rectangle."
        )
    )

    viewer = ImageViewer()
    viewer.set_image(image)
    viewer.set_rois([initial_rect])
    layout.addWidget(viewer, stretch=1)

    def apply_roi(roi: NormRect) -> None:
        on_apply(roi)
        dialog.close()

    pick_btn = QPushButton("Draw inspection zone…")
    pick_btn.clicked.connect(lambda: viewer.start_roi_pick(apply_roi))
    layout.addWidget(pick_btn)

    close_btn = QPushButton("Close")
    close_btn.clicked.connect(dialog.close)
    layout.addWidget(close_btn)

    viewer.start_roi_pick(apply_roi)
    return dialog
