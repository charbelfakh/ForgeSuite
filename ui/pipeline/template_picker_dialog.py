"""Dialog for cropping a template pattern from a source image via free-hand ROI."""

from __future__ import annotations

from typing import Callable

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from ui.freehand_viewer import FreehandViewer


def open_template_pattern_picker(
    image: np.ndarray,
    *,
    initial_norm: list[tuple[float, float]] | None = None,
    on_apply: Callable[[list[tuple[float, float]]], None],
    parent=None,
) -> QDialog:
    """Let the user draw a free-hand lasso on *image* to define the template pattern."""
    dialog = QDialog(parent)
    dialog.setWindowTitle("Select template pattern")
    dialog.setModal(False)
    dialog.setAttribute(Qt.WA_DeleteOnClose)
    dialog.resize(640, 520)

    layout = QVBoxLayout(dialog)
    layout.addWidget(
        QLabel(
            "Draw around the pattern with the mouse (release to finish). "
            "Hold Space and drag to pan; scroll to zoom. Esc cancels the current stroke."
        )
    )

    viewer = FreehandViewer()
    viewer.set_image(image)
    layout.addWidget(viewer, stretch=1)

    def apply_polygon(points: list[tuple[float, float]]) -> None:
        on_apply(points)
        dialog.close()

    button_row = QHBoxLayout()
    pick_btn = QPushButton("Draw free-hand pattern…")
    pick_btn.clicked.connect(
        lambda: viewer.start_freehand_pick(apply_polygon, initial_norm=initial_norm)
    )
    clear_btn = QPushButton("Clear")
    clear_btn.clicked.connect(viewer.clear_overlay)
    button_row.addWidget(pick_btn)
    button_row.addWidget(clear_btn)
    layout.addLayout(button_row)

    close_btn = QPushButton("Close")
    close_btn.clicked.connect(dialog.close)
    layout.addWidget(close_btn)

    viewer.start_freehand_pick(apply_polygon, initial_norm=initial_norm)

    return dialog
