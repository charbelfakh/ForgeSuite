"""Dialog for sampling an HSV color band from a connected source image (eyedropper)."""

from __future__ import annotations

from typing import Callable

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QLabel, QPushButton, QVBoxLayout

from core import NormRect
from core.color_tools import hsv_band_from_region
from ui.image_viewer import ImageViewer


def open_color_picker(
    image: np.ndarray,
    *,
    on_apply: Callable[[dict], None],
    parent=None,
) -> QDialog:
    """Drag a rectangle over a representative color patch → derive an HSV band."""
    dialog = QDialog(parent)
    dialog.setWindowTitle("Pick color band")
    dialog.setModal(False)
    dialog.setAttribute(Qt.WA_DeleteOnClose)
    dialog.resize(640, 540)

    layout = QVBoxLayout(dialog)
    layout.addWidget(
        QLabel(
            "Drag a rectangle over a patch of the target color. The HSV band is "
            "sampled from that region (with margins) and written to the node."
        )
    )

    viewer = ImageViewer()
    viewer.set_image(image)
    layout.addWidget(viewer, stretch=1)

    def apply_region(roi: NormRect) -> None:
        band = hsv_band_from_region(image, (roi.x, roi.y, roi.width, roi.height))
        on_apply(band)
        dialog.close()

    pick_btn = QPushButton("Sample color region…")
    pick_btn.clicked.connect(lambda: viewer.start_roi_pick(apply_region))
    layout.addWidget(pick_btn)

    close_btn = QPushButton("Close")
    close_btn.clicked.connect(dialog.close)
    layout.addWidget(close_btn)

    viewer.start_roi_pick(apply_region)
    return dialog
