"""Dialog for picking a region of interest on a resolved source image."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from core.roi import normalize_roi_config, roi_summary
from ui.roi_shape_viewer import RoiShapeViewer


def _coord_text(config: dict[str, Any], image: np.ndarray) -> str:
    cfg = normalize_roi_config(config)
    h, w = image.shape[:2]
    roi_type = cfg["roi_type"]
    if roi_type == "circle":
        cx = int(round(cfg["center_x"] * w))
        cy = int(round(cfg["center_y"] * h))
        r_px = int(round(cfg["radius"] * min(w, h)))
        rot = cfg["rotation_deg"]
        rot_line = f"  rotation={rot:.1f}°" if abs(rot) > 0.05 else ""
        keep_line = f"  keep={cfg['keep_mode']}" if cfg["keep_mode"] == "outer" else ""
        return (
            f"Origin: ({cx}, {cy}) px  "
            f"radius={r_px} px{rot_line}{keep_line}  "
            f"[norm ({cfg['center_x']:.3f}, {cfg['center_y']:.3f}) r={cfg['radius']:.3f}]"
        )
    if roi_type == "freehand":
        keep_line = f"  keep={cfg['keep_mode']}" if cfg["keep_mode"] == "outer" else ""
        return f"{roi_summary(cfg)}{keep_line} — drag to draw a closed path"
    cx = int(round(cfg["center_x"] * w))
    cy = int(round(cfg["center_y"] * h))
    rw = int(round(cfg["width"] * w))
    rh = int(round(cfg["height"] * h))
    rot = cfg["rotation_deg"]
    rot_line = f"  rotation={rot:.1f}°" if abs(rot) > 0.05 else ""
    keep_line = f"  keep={cfg['keep_mode']}" if cfg["keep_mode"] == "outer" else ""
    return (
        f"Origin: ({cx}, {cy}) px  "
        f"size={rw}×{rh} px{rot_line}{keep_line}  "
        f"[norm ({cfg['center_x']:.3f}, {cfg['center_y']:.3f}) "
        f"{cfg['width']:.3f}×{cfg['height']:.3f}]"
    )


def open_roi_picker(
    image: np.ndarray,
    *,
    initial_config: dict[str, Any] | None = None,
    fixed_roi_type: str | None = None,
    on_apply: Callable[[dict[str, Any]], None],
    parent=None,
) -> QDialog:
    dialog = QDialog(parent)
    dialog.setWindowTitle("Pick ROI")
    dialog.setModal(False)
    dialog.setAttribute(Qt.WA_DeleteOnClose)
    dialog.resize(720, 580)

    layout = QVBoxLayout(dialog)
    layout.addWidget(
        QLabel(
            "Drag to define the ROI. Drag corners or the radius handle to resize in real time; "
            "drag inside to move; drag ⟳ to rotate rectangles. Changes apply when you release. "
            "Hold Space and drag to pan; scroll to zoom."
        )
    )

    viewer = RoiShapeViewer()
    viewer.set_image(image)
    if initial_config is not None:
        viewer.set_roi_config(initial_config)
    elif fixed_roi_type is not None:
        viewer.set_roi_config(normalize_roi_config({"roi_type": fixed_roi_type}))
    layout.addWidget(viewer, stretch=1)

    coord_label = QLabel(_coord_text(viewer.roi_config(), image))
    coord_label.setWordWrap(True)
    layout.addWidget(coord_label)
    viewer.roi_changed.connect(lambda config: coord_label.setText(_coord_text(config, image)))
    viewer.roi_committed.connect(on_apply)

    button_row = QHBoxLayout()
    redraw_btn = QPushButton("Redraw")
    close_btn = QPushButton("Close")

    def redraw() -> None:
        roi_type = fixed_roi_type or viewer.roi_type()
        viewer.set_roi_config(normalize_roi_config({"roi_type": roi_type}))

    redraw_btn.clicked.connect(redraw)
    close_btn.clicked.connect(dialog.close)
    button_row.addWidget(redraw_btn)
    button_row.addStretch(1)
    button_row.addWidget(close_btn)
    layout.addLayout(button_row)

    return dialog
