"""Dialog for picking a normalized ROI on a resolved source image."""

from __future__ import annotations

from typing import Callable

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QLabel, QPushButton, QVBoxLayout

from core import NormRect
from ui.image_viewer import ImageViewer


def open_roi_picker(
    image: np.ndarray,
    *,
    initial: NormRect | None = None,
    on_apply: Callable[[NormRect], None],
    parent=None,
) -> QDialog:
    dialog = QDialog(parent)
    dialog.setWindowTitle("Pick crop ROI")
    dialog.setModal(False)
    dialog.setAttribute(Qt.WA_DeleteOnClose)
    dialog.resize(640, 520)

    layout = QVBoxLayout(dialog)
    layout.addWidget(QLabel("Drag a rectangle on the connected source image."))

    viewer = ImageViewer()
    viewer.set_image(image)
    layout.addWidget(viewer, stretch=1)

    def apply_roi(roi: NormRect):
        on_apply(roi)
        dialog.close()

    pick_btn = QPushButton("Draw ROI…")
    pick_btn.clicked.connect(lambda: viewer.start_roi_pick(apply_roi))
    layout.addWidget(pick_btn)

    close_btn = QPushButton("Close")
    close_btn.clicked.connect(dialog.close)
    layout.addWidget(close_btn)

    if initial is not None:
        viewer.start_roi_pick(apply_roi)

    return dialog
