"""Property dialogs for pipeline nodes (auto-save on change)."""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QListWidget,
    QListWidgetItem,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from PySide6.QtGui import QPixmap

from core import USE_DUMMY
from core.template_matching import (
    apply_template_polygon_to_config,
    resolve_template_bgr,
    template_polygon_from_config,
)
from ui.pipeline.template_picker_dialog import open_template_pattern_picker
from core.tools.base import ToolLoadContext
from core.tools.registry import (
    ANOMALY_DETECTION_TOOL,
    OBJECT_DETECTION_TOOL,
    get_tool,
    normalize_tool_inference_config,
    normalize_object_detection_config,
)
from core.models.presets import (
    list_detection_model_presets,
    preset_display_name,
    resolve_record_for_preset,
)
from core.object_detection import DEFAULT_CONFIDENCE_THRESHOLD
from ui.pipeline.source_image import list_folder_images


class _AutoSaveDialog(QDialog):
    """Base dialog that applies changes immediately."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(False)
        self.setAttribute(Qt.WA_DeleteOnClose)


def _threshold_spin(value: float) -> QDoubleSpinBox:
    spin = QDoubleSpinBox()
    spin.setDecimals(6)
    spin.setRange(-1e6, 1e6)
    spin.setValue(value)
    return spin


def open_node_properties(
    node,
    *,
    on_load_tool: Callable[[str, str, str], None],
    on_pick_roi: Callable[[str], None],
    on_pick_caliper_zone: Callable[[str, str], None] | None = None,
    parent=None,
) -> QDialog:
    node_type = node.node_type
    title = f"{node._spec['title']} — {node.node_id}"
    dialog = _AutoSaveDialog(title, parent)
    layout = QVBoxLayout(dialog)
    form = QFormLayout()
    layout.addLayout(form)

    def save():
        node.refresh_summary()
        node.config_changed.emit()
        node.update()

    if node_type == "SourceImageNode":
        mode_combo = QComboBox()
        mode_combo.addItem("Image file", "file")
        mode_combo.addItem("Image folder", "folder")
        current_mode = node.config.get("source_mode", "file")
        if current_mode == "viewer":
            current_mode = "file"
        mode_idx = mode_combo.findData(current_mode)
        mode_combo.setCurrentIndex(mode_idx if mode_idx >= 0 else 0)
        form.addRow("Source:", mode_combo)

        stack = QStackedWidget()
        layout.addWidget(stack)

        file_page = QWidget()
        file_form = QFormLayout(file_page)
        file_label = QLabel(node.config.get("image_path") or "(none)")
        file_label.setWordWrap(True)
        browse_file = QPushButton("Browse image…")

        def pick_file():
            path, _ = QFileDialog.getOpenFileName(
                dialog,
                "Choose image",
                node.config.get("image_path") or "",
                "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)",
            )
            if path:
                node.config["image_path"] = path
                file_label.setText(path)
                save()

        browse_file.clicked.connect(pick_file)
        file_form.addRow("File:", file_label)
        file_form.addRow("", browse_file)
        stack.addWidget(file_page)

        folder_page = QWidget()
        folder_form = QFormLayout(folder_page)
        folder_label = QLabel(node.config.get("folder") or "(none)")
        folder_label.setWordWrap(True)
        index_spin = QSpinBox()
        index_spin.setMinimum(0)
        index_spin.setMaximum(9999)
        index_spin.setValue(int(node.config.get("index", 0)))
        browse_folder = QPushButton("Browse folder…")

        def refresh_folder_index_max():
            paths = list_folder_images(node.config.get("folder", ""))
            index_spin.setMaximum(max(0, len(paths) - 1))
            if paths and index_spin.value() >= len(paths):
                index_spin.setValue(0)

        def pick_folder():
            path = QFileDialog.getExistingDirectory(
                dialog, "Choose image folder", node.config.get("folder") or "")
            if path:
                node.config["folder"] = path
                node.config["index"] = 0
                folder_label.setText(path)
                refresh_folder_index_max()
                index_spin.setValue(0)
                save()

        browse_folder.clicked.connect(pick_folder)
        index_spin.valueChanged.connect(
            lambda v: (node.config.__setitem__("index", int(v)), save())
        )
        folder_form.addRow("Folder:", folder_label)
        folder_form.addRow("Index:", index_spin)
        folder_form.addRow("", browse_folder)
        refresh_folder_index_max()
        stack.addWidget(folder_page)

        def sync_mode():
            mode = mode_combo.currentData()
            node.config["source_mode"] = mode
            stack.setCurrentIndex({"file": 0, "folder": 1}.get(mode, 0))
            save()

        mode_combo.currentIndexChanged.connect(lambda _i: sync_mode())
        sync_mode()

    elif node_type == "ToolInferenceNode":
        if not USE_DUMMY:
            normalize_tool_inference_config(node.config)
        else:
            node.config.setdefault("tool", "Dummy")
            node.config.setdefault("preset", "default")

        preset_combo = QComboBox()

        def refresh_presets():
            preset_combo.blockSignals(True)
            preset_combo.clear()
            from core.models.presets import preset_display_name

            tool_name = str(node.config.get("tool", ANOMALY_DETECTION_TOOL))
            for preset_id in get_tool(tool_name).list_presets():
                preset_combo.addItem(preset_display_name(preset_id), preset_id)

            current = str(node.config.get("preset", ""))
            idx = preset_combo.findData(current)
            if idx < 0 and preset_combo.count() > 0:
                idx = 0
                node.config["preset"] = preset_combo.itemData(0)
                node.loaded_tool = None
                node.set_load_state("not_loaded")
            if idx >= 0:
                preset_combo.setCurrentIndex(idx)
            preset_combo.blockSignals(False)

        refresh_presets()
        if node.config.get("preset"):
            save()

        status = QLabel(node._status_text())

        def on_preset_change(_index: int):
            preset = preset_combo.currentData()
            if not preset:
                return
            node.config["preset"] = preset
            if not USE_DUMMY:
                node.config["tool"] = ANOMALY_DETECTION_TOOL
            node.loaded_tool = None
            node.set_load_state("not_loaded")
            save()
            status.setText(node._status_text())

        preset_combo.currentIndexChanged.connect(on_preset_change)
        form.addRow("Model:", preset_combo)

        load_btn = QPushButton("Load model")

        def load_model():
            if USE_DUMMY:
                tool = "Dummy"
                preset = "default"
            else:
                tool = ANOMALY_DETECTION_TOOL
                preset = preset_combo.currentData()
                if not preset:
                    return
            node.config["tool"] = tool
            node.config["preset"] = preset
            save()
            on_load_tool(node.node_id, tool, preset)

        load_btn.clicked.connect(load_model)
        form.addRow("", load_btn)
        form.addRow("Status:", status)

        def sync_load_ui():
            loading = node.load_state == "loading"
            load_btn.setEnabled(not loading)
            load_btn.setText("Loading…" if loading else "Load model")
            status.setText(node._status_text())

        node.load_state_changed.connect(lambda _state: sync_load_ui())
        sync_load_ui()

        if USE_DUMMY:
            node.set_loaded_tool(get_tool("Dummy").load(ToolLoadContext.from_preset("default")))
            status.setText(node._status_text())

    elif node_type in {"ThresholdVerdictNode", "ConstantThresholdNode"}:
        spin = _threshold_spin(float(node.config.get("threshold", 0.5)))
        spin.valueChanged.connect(
            lambda v: (node.config.__setitem__("threshold", float(v)), save())
        )
        form.addRow("Threshold:", spin)

    elif node_type == "ToleranceVerdictNode":
        nominal_spin = _threshold_spin(float(node.config.get("nominal", 0.0)))
        tol_spin = _threshold_spin(float(node.config.get("tolerance", 1.0)))
        tol_spin.setMinimum(0.0)
        nominal_spin.valueChanged.connect(
            lambda v: (node.config.__setitem__("nominal", float(v)), save())
        )
        tol_spin.valueChanged.connect(
            lambda v: (node.config.__setitem__("tolerance", float(v)), save())
        )
        form.addRow("Nominal:", nominal_spin)
        form.addRow("Tolerance (±):", tol_spin)

    elif node_type == "CropRoiNode":
        for key, label in (("x", "X"), ("y", "Y"), ("width", "Width"), ("height", "Height")):
            box = QDoubleSpinBox()
            box.setDecimals(4)
            box.setRange(0.0, 1.0)
            box.setSingleStep(0.05)
            box.setValue(float(node.config.get(key, 0.1)))
            box.valueChanged.connect(
                lambda v, k=key: (node.config.__setitem__(k, float(v)), save())
            )
            form.addRow(f"{label}:", box)

        pick_btn = QPushButton("Pick on connected image…")
        pick_btn.clicked.connect(lambda: on_pick_roi(node.node_id))
        form.addRow("", pick_btn)

    elif node_type == "CombineNode":
        combo = QComboBox()
        combo.addItems(["any_defect", "all_pass"])
        combo.setCurrentText(node.config.get("mode", "any_defect"))
        combo.currentTextChanged.connect(
            lambda text: (node.config.__setitem__("mode", text), save())
        )
        form.addRow("Mode:", combo)

    elif node_type == "BlobDetectNode":
        mode_combo = QComboBox()
        mode_combo.addItem("Binary", "binary")
        mode_combo.addItem("Otsu", "otsu")
        current_mode = str(node.config.get("threshold_mode", "binary"))
        mode_index = mode_combo.findData(current_mode)
        mode_combo.setCurrentIndex(mode_index if mode_index >= 0 else 0)

        threshold_spin = QSpinBox()
        threshold_spin.setRange(0, 255)
        threshold_spin.setValue(int(node.config.get("threshold_value", 127)))

        connectivity_combo = QComboBox()
        connectivity_combo.addItem("4", 4)
        connectivity_combo.addItem("8", 8)
        conn = int(node.config.get("connectivity", 8))
        conn_index = connectivity_combo.findData(conn)
        connectivity_combo.setCurrentIndex(conn_index if conn_index >= 0 else 1)

        min_area = QSpinBox()
        min_area.setRange(0, 50_000_000)
        min_area.setValue(int(node.config.get("min_area", 1)))
        max_area = QSpinBox()
        max_area.setRange(0, 50_000_000)
        max_area.setValue(int(node.config.get("max_area", 10_000_000)))

        def sync_threshold_enabled():
            threshold_spin.setEnabled(mode_combo.currentData() == "binary")

        mode_combo.currentIndexChanged.connect(
            lambda _i: (
                node.config.__setitem__("threshold_mode", str(mode_combo.currentData())),
                sync_threshold_enabled(),
                save(),
            )
        )
        threshold_spin.valueChanged.connect(
            lambda v: (node.config.__setitem__("threshold_value", int(v)), save())
        )
        connectivity_combo.currentIndexChanged.connect(
            lambda _i: (
                node.config.__setitem__("connectivity", int(connectivity_combo.currentData())),
                save(),
            )
        )
        min_area.valueChanged.connect(
            lambda v: (node.config.__setitem__("min_area", int(v)), save())
        )
        max_area.valueChanged.connect(
            lambda v: (node.config.__setitem__("max_area", int(v)), save())
        )

        form.addRow("Threshold mode:", mode_combo)
        form.addRow("Threshold value:", threshold_spin)
        form.addRow("Connectivity:", connectivity_combo)
        form.addRow("Min area:", min_area)
        form.addRow("Max area:", max_area)
        sync_threshold_enabled()

    elif node_type == "BlobFilterNode":
        min_area = QSpinBox()
        min_area.setRange(0, 50_000_000)
        min_area.setValue(int(node.config.get("min_area", 0)))
        max_area = QSpinBox()
        max_area.setRange(0, 50_000_000)
        max_area.setValue(int(node.config.get("max_area", 10_000_000)))

        min_circ = QDoubleSpinBox()
        min_circ.setDecimals(4)
        min_circ.setRange(0.0, 1.0)
        min_circ.setSingleStep(0.05)
        min_circ.setValue(float(node.config.get("min_circularity", 0.0)))
        max_circ = QDoubleSpinBox()
        max_circ.setDecimals(4)
        max_circ.setRange(0.0, 1.0)
        max_circ.setSingleStep(0.05)
        max_circ.setValue(float(node.config.get("max_circularity", 1.0)))

        min_area.valueChanged.connect(
            lambda v: (node.config.__setitem__("min_area", int(v)), save())
        )
        max_area.valueChanged.connect(
            lambda v: (node.config.__setitem__("max_area", int(v)), save())
        )
        min_circ.valueChanged.connect(
            lambda v: (node.config.__setitem__("min_circularity", float(v)), save())
        )
        max_circ.valueChanged.connect(
            lambda v: (node.config.__setitem__("max_circularity", float(v)), save())
        )

        form.addRow("Min area:", min_area)
        form.addRow("Max area:", max_area)
        form.addRow("Min circularity:", min_circ)
        form.addRow("Max circularity:", max_circ)

    elif node_type == "CaliperDistanceNode":
        def _norm_spin(value: float) -> QDoubleSpinBox:
            spin = QDoubleSpinBox()
            spin.setDecimals(4)
            spin.setRange(0.0, 1.0)
            spin.setSingleStep(0.01)
            spin.setValue(float(value))
            return spin

        x1 = _norm_spin(float(node.config.get("x1", 0.1)))
        y1 = _norm_spin(float(node.config.get("y1", 0.5)))
        x2 = _norm_spin(float(node.config.get("x2", 0.9)))
        y2 = _norm_spin(float(node.config.get("y2", 0.5)))
        band_width = QSpinBox()
        band_width.setRange(1, 100)
        band_width.setValue(int(node.config.get("band_width", 3)))

        edge_select = QComboBox()
        for value in ("outer", "inner", "first_pair", "strongest_two"):
            edge_select.addItem(value, value)
        select_idx = edge_select.findData(str(node.config.get("edge_select", "outer")))
        edge_select.setCurrentIndex(select_idx if select_idx >= 0 else 0)

        polarity = QComboBox()
        for value in ("any", "rising", "falling"):
            polarity.addItem(value, value)
        pol_idx = polarity.findData(str(node.config.get("polarity", "any")))
        polarity.setCurrentIndex(pol_idx if pol_idx >= 0 else 0)

        min_strength = QDoubleSpinBox()
        min_strength.setDecimals(3)
        min_strength.setRange(0.0, 100000.0)
        min_strength.setSingleStep(1.0)
        min_strength.setValue(float(node.config.get("min_strength", 10.0)))

        x1.valueChanged.connect(lambda v: (node.config.__setitem__("x1", float(v)), save()))
        y1.valueChanged.connect(lambda v: (node.config.__setitem__("y1", float(v)), save()))
        x2.valueChanged.connect(lambda v: (node.config.__setitem__("x2", float(v)), save()))
        y2.valueChanged.connect(lambda v: (node.config.__setitem__("y2", float(v)), save()))
        band_width.valueChanged.connect(
            lambda v: (node.config.__setitem__("band_width", int(v)), save())
        )
        edge_select.currentIndexChanged.connect(
            lambda _i: (node.config.__setitem__("edge_select", str(edge_select.currentData())), save())
        )
        polarity.currentIndexChanged.connect(
            lambda _i: (node.config.__setitem__("polarity", str(polarity.currentData())), save())
        )
        min_strength.valueChanged.connect(
            lambda v: (node.config.__setitem__("min_strength", float(v)), save())
        )

        form.addRow("X1:", x1)
        form.addRow("Y1:", y1)
        form.addRow("X2:", x2)
        form.addRow("Y2:", y2)
        form.addRow("Band width (px):", band_width)
        form.addRow("Edge select:", edge_select)
        form.addRow("Polarity:", polarity)
        form.addRow("Min strength:", min_strength)

        if on_pick_caliper_zone is not None:
            pick_btn = QPushButton("Pick inspection zone on image…")
            pick_btn.clicked.connect(lambda: on_pick_caliper_zone(node.node_id, "scan"))
            form.addRow("", pick_btn)

    elif node_type == "CaliperAngleNode":
        def _norm_spin(value: float) -> QDoubleSpinBox:
            spin = QDoubleSpinBox()
            spin.setDecimals(4)
            spin.setRange(0.0, 1.0)
            spin.setSingleStep(0.01)
            spin.setValue(float(value))
            return spin

        x1 = _norm_spin(float(node.config.get("x1", 0.1)))
        y1 = _norm_spin(float(node.config.get("y1", 0.2)))
        x2 = _norm_spin(float(node.config.get("x2", 0.9)))
        y2 = _norm_spin(float(node.config.get("y2", 0.2)))

        mode = QComboBox()
        for value in ("two_line", "reference"):
            mode.addItem(value, value)
        mode_idx = mode.findData(str(node.config.get("mode", "two_line")))
        mode.setCurrentIndex(mode_idx if mode_idx >= 0 else 0)

        r2_x1 = _norm_spin(float(node.config.get("r2_x1", 0.2)))
        r2_y1 = _norm_spin(float(node.config.get("r2_y1", 0.8)))
        r2_x2 = _norm_spin(float(node.config.get("r2_x2", 0.8)))
        r2_y2 = _norm_spin(float(node.config.get("r2_y2", 0.2)))

        reference_angle = QDoubleSpinBox()
        reference_angle.setDecimals(2)
        reference_angle.setRange(-180.0, 180.0)
        reference_angle.setSingleStep(1.0)
        reference_angle.setValue(float(node.config.get("reference_angle_deg", 0.0)))

        angle_convention = QComboBox()
        for value in ("acute", "directed"):
            angle_convention.addItem(value, value)
        conv_idx = angle_convention.findData(str(node.config.get("angle_convention", "acute")))
        angle_convention.setCurrentIndex(conv_idx if conv_idx >= 0 else 0)

        band_width = QSpinBox()
        band_width.setRange(1, 100)
        band_width.setValue(int(node.config.get("band_width", 7)))

        min_edge_points = QSpinBox()
        min_edge_points.setRange(3, 10000)
        min_edge_points.setValue(int(node.config.get("min_edge_points", 20)))

        r2_x1_label = QLabel("R2 X1:")
        r2_y1_label = QLabel("R2 Y1:")
        r2_x2_label = QLabel("R2 X2:")
        r2_y2_label = QLabel("R2 Y2:")
        reference_label = QLabel("Reference angle (deg):")

        def refresh_mode_fields() -> None:
            is_reference = str(mode.currentData()) == "reference"
            for widget in (r2_x1, r2_y1, r2_x2, r2_y2, r2_x1_label, r2_y1_label, r2_x2_label, r2_y2_label):
                widget.setVisible(not is_reference)
            reference_angle.setVisible(is_reference)
            reference_label.setVisible(is_reference)

        x1.valueChanged.connect(lambda v: (node.config.__setitem__("x1", float(v)), save()))
        y1.valueChanged.connect(lambda v: (node.config.__setitem__("y1", float(v)), save()))
        x2.valueChanged.connect(lambda v: (node.config.__setitem__("x2", float(v)), save()))
        y2.valueChanged.connect(lambda v: (node.config.__setitem__("y2", float(v)), save()))
        mode.currentIndexChanged.connect(
            lambda _i: (
                node.config.__setitem__("mode", str(mode.currentData())),
                refresh_mode_fields(),
                save(),
            )
        )
        r2_x1.valueChanged.connect(lambda v: (node.config.__setitem__("r2_x1", float(v)), save()))
        r2_y1.valueChanged.connect(lambda v: (node.config.__setitem__("r2_y1", float(v)), save()))
        r2_x2.valueChanged.connect(lambda v: (node.config.__setitem__("r2_x2", float(v)), save()))
        r2_y2.valueChanged.connect(lambda v: (node.config.__setitem__("r2_y2", float(v)), save()))
        reference_angle.valueChanged.connect(
            lambda v: (node.config.__setitem__("reference_angle_deg", float(v)), save())
        )
        angle_convention.currentIndexChanged.connect(
            lambda _i: (
                node.config.__setitem__("angle_convention", str(angle_convention.currentData())),
                save(),
            )
        )
        band_width.valueChanged.connect(
            lambda v: (node.config.__setitem__("band_width", int(v)), save())
        )
        min_edge_points.valueChanged.connect(
            lambda v: (node.config.__setitem__("min_edge_points", int(v)), save())
        )

        form.addRow("Region 1 X1:", x1)
        form.addRow("Region 1 Y1:", y1)
        form.addRow("Region 1 X2:", x2)
        form.addRow("Region 1 Y2:", y2)
        form.addRow("Mode:", mode)
        form.addRow(r2_x1_label, r2_x1)
        form.addRow(r2_y1_label, r2_y1)
        form.addRow(r2_x2_label, r2_x2)
        form.addRow(r2_y2_label, r2_y2)
        form.addRow(reference_label, reference_angle)
        form.addRow("Angle convention:", angle_convention)
        form.addRow("Band width (px):", band_width)
        form.addRow("Min edge points:", min_edge_points)
        refresh_mode_fields()

        if on_pick_caliper_zone is not None:
            pick_r1 = QPushButton("Pick region 1 on image…")
            pick_r1.clicked.connect(lambda: on_pick_caliper_zone(node.node_id, "scan"))
            form.addRow("", pick_r1)
            pick_r2 = QPushButton("Pick region 2 on image…")
            pick_r2.clicked.connect(lambda: on_pick_caliper_zone(node.node_id, "region2"))
            form.addRow("", pick_r2)

    elif node_type == "CaliperPositionNode":
        def _norm_spin(value: float) -> QDoubleSpinBox:
            spin = QDoubleSpinBox()
            spin.setDecimals(4)
            spin.setRange(0.0, 1.0)
            spin.setSingleStep(0.01)
            spin.setValue(float(value))
            return spin

        x1 = _norm_spin(float(node.config.get("x1", 0.1)))
        y1 = _norm_spin(float(node.config.get("y1", 0.5)))
        x2 = _norm_spin(float(node.config.get("x2", 0.9)))
        y2 = _norm_spin(float(node.config.get("y2", 0.5)))
        band_width = QSpinBox()
        band_width.setRange(1, 100)
        band_width.setValue(int(node.config.get("band_width", 3)))

        edge_select = QComboBox()
        for value in ("first", "last", "strongest"):
            edge_select.addItem(value, value)
        select_idx = edge_select.findData(str(node.config.get("edge_select", "first")))
        edge_select.setCurrentIndex(select_idx if select_idx >= 0 else 0)

        polarity = QComboBox()
        for value in ("any", "rising", "falling"):
            polarity.addItem(value, value)
        pol_idx = polarity.findData(str(node.config.get("polarity", "any")))
        polarity.setCurrentIndex(pol_idx if pol_idx >= 0 else 0)

        min_strength = QDoubleSpinBox()
        min_strength.setDecimals(3)
        min_strength.setRange(0.0, 100000.0)
        min_strength.setSingleStep(1.0)
        min_strength.setValue(float(node.config.get("min_strength", 10.0)))

        x1.valueChanged.connect(lambda v: (node.config.__setitem__("x1", float(v)), save()))
        y1.valueChanged.connect(lambda v: (node.config.__setitem__("y1", float(v)), save()))
        x2.valueChanged.connect(lambda v: (node.config.__setitem__("x2", float(v)), save()))
        y2.valueChanged.connect(lambda v: (node.config.__setitem__("y2", float(v)), save()))
        band_width.valueChanged.connect(
            lambda v: (node.config.__setitem__("band_width", int(v)), save())
        )
        edge_select.currentIndexChanged.connect(
            lambda _i: (node.config.__setitem__("edge_select", str(edge_select.currentData())), save())
        )
        polarity.currentIndexChanged.connect(
            lambda _i: (node.config.__setitem__("polarity", str(polarity.currentData())), save())
        )
        min_strength.valueChanged.connect(
            lambda v: (node.config.__setitem__("min_strength", float(v)), save())
        )

        form.addRow("X1:", x1)
        form.addRow("Y1:", y1)
        form.addRow("X2:", x2)
        form.addRow("Y2:", y2)
        form.addRow("Band width (px):", band_width)
        form.addRow("Edge select:", edge_select)
        form.addRow("Polarity:", polarity)
        form.addRow("Min strength:", min_strength)

        if on_pick_caliper_zone is not None:
            pick_btn = QPushButton("Pick inspection zone on image…")
            pick_btn.clicked.connect(lambda: on_pick_caliper_zone(node.node_id, "scan"))
            form.addRow("", pick_btn)

    elif node_type == "TemplateMatchNode":
        import cv2

        from ui.widgets import bgr_to_qimage

        thumb = QLabel()
        thumb.setFixedSize(96, 96)
        thumb.setAlignment(Qt.AlignCenter)
        thumb.setStyleSheet("border: 1px solid #3a4455; background: #1a2030;")

        def refresh_thumbnail() -> None:
            try:
                bgr = resolve_template_bgr(node.config)
            except ValueError:
                thumb.setPixmap(QPixmap())
                thumb.setText("No template")
                return
            thumb.setText("")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            scale = min(92 / max(w, 1), 92 / max(h, 1))
            resized = cv2.resize(
                rgb,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
            qimg = bgr_to_qimage(cv2.cvtColor(resized, cv2.COLOR_RGB2BGR))
            thumb.setPixmap(QPixmap.fromImage(qimg))

        path_label = QLabel(node.config.get("template_path") or "(embedded only)")
        path_label.setWordWrap(True)
        browse_template = QPushButton("Choose source image…")
        reselect_pattern = QPushButton("Re-select pattern…")

        def _apply_pattern_polygon(
            source_path: str,
            source_bgr: np.ndarray,
            points_norm: list[tuple[float, float]],
        ) -> None:
            try:
                embedded = apply_template_polygon_to_config(
                    node.config,
                    source_bgr=source_bgr,
                    points_norm=points_norm,
                    source_path=source_path,
                )
            except ValueError as exc:
                QMessageBox.warning(dialog, "Template pattern", str(exc))
                return
            node.config.update(embedded)
            path_label.setText(source_path)
            refresh_thumbnail()
            save()

        def _open_pattern_picker(
            source_path: str,
            source_bgr: np.ndarray,
            *,
            initial_norm: list[tuple[float, float]] | None = None,
        ) -> None:
            def on_polygon(points_norm: list[tuple[float, float]]) -> None:
                _apply_pattern_polygon(source_path, source_bgr, points_norm)

            open_template_pattern_picker(
                source_bgr,
                initial_norm=initial_norm,
                on_apply=on_polygon,
                parent=dialog,
            ).show()

        def pick_template() -> None:
            path, _ = QFileDialog.getOpenFileName(
                dialog,
                "Choose source image for template",
                node.config.get("template_path") or "",
                "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)",
            )
            if not path:
                return
            bgr = cv2.imread(path, cv2.IMREAD_COLOR)
            if bgr is None:
                QMessageBox.warning(dialog, "Template pattern", f"Could not read image:\n{path}")
                return
            _open_pattern_picker(path, bgr)

        def reselect_template_pattern() -> None:
            path = str(node.config.get("template_path", "")).strip()
            if not path:
                QMessageBox.information(
                    dialog,
                    "Template pattern",
                    "Choose a source image first.",
                )
                return
            bgr = cv2.imread(path, cv2.IMREAD_COLOR)
            if bgr is None:
                QMessageBox.warning(
                    dialog,
                    "Template pattern",
                    f"Could not read source image:\n{path}",
                )
                return
            _open_pattern_picker(path, bgr, initial_norm=template_polygon_from_config(node.config))

        browse_template.clicked.connect(pick_template)
        reselect_pattern.clicked.connect(reselect_template_pattern)
        form.addRow("Source image:", path_label)
        form.addRow("Pattern preview:", thumb)
        form.addRow("", browse_template)
        form.addRow("", reselect_pattern)

        detector_combo = QComboBox()
        for label, detector_id in (("ORB", "orb"),):
            detector_combo.addItem(label, detector_id)
        current_detector = str(node.config.get("detector", "orb"))
        detector_index = detector_combo.findData(current_detector)
        detector_combo.setCurrentIndex(detector_index if detector_index >= 0 else 0)

        ratio_spin = QDoubleSpinBox()
        ratio_spin.setDecimals(3)
        ratio_spin.setRange(0.01, 1.0)
        ratio_spin.setSingleStep(0.05)
        ratio_spin.setValue(float(node.config.get("ratio_threshold", 0.75)))

        min_inliers = QSpinBox()
        min_inliers.setRange(1, 500)
        min_inliers.setValue(int(node.config.get("min_inliers", 4)))

        max_matches = QSpinBox()
        max_matches.setRange(1, 100)
        max_matches.setValue(int(node.config.get("max_matches", 10)))

        detector_combo.currentIndexChanged.connect(
            lambda _i: (
                node.config.__setitem__("detector", str(detector_combo.currentData())),
                save(),
            )
        )
        ratio_spin.valueChanged.connect(
            lambda v: (node.config.__setitem__("ratio_threshold", float(v)), save())
        )
        min_inliers.valueChanged.connect(
            lambda v: (node.config.__setitem__("min_inliers", int(v)), save())
        )
        max_matches.valueChanged.connect(
            lambda v: (node.config.__setitem__("max_matches", int(v)), save())
        )

        form.addRow("Detector:", detector_combo)
        form.addRow("Ratio threshold:", ratio_spin)
        form.addRow("Min inliers:", min_inliers)
        form.addRow("Max matches:", max_matches)
        refresh_thumbnail()

    elif node_type == "ObjectDetectNode":
        if not str(node.config.get("preset", "")).strip():
            normalize_object_detection_config(node.config)
        preset_combo = QComboBox()
        presets = list_detection_model_presets()
        current_preset = str(node.config.get("preset", ""))
        if presets:
            for preset in presets:
                preset_combo.addItem(preset_display_name(preset), preset)
            if current_preset and preset_combo.findData(current_preset) < 0:
                preset_combo.addItem(preset_display_name(current_preset), current_preset)
            preset_index = preset_combo.findData(current_preset)
            if preset_index >= 0:
                preset_combo.setCurrentIndex(preset_index)
        else:
            preset_combo.addItem("(no Object Detection models)", "")
            preset_combo.setEnabled(False)
            od_hint = QLabel(
                "Train a model in the Models tab with Module set to "
                "“Object Detection” (not Anomaly Detection)."
            )
            od_hint.setWordWrap(True)
            form.addRow("", od_hint)

        confidence_spin = QDoubleSpinBox()
        confidence_spin.setDecimals(3)
        confidence_spin.setRange(0.0, 1.0)
        confidence_spin.setSingleStep(0.05)
        confidence_spin.setValue(float(node.config.get("confidence", DEFAULT_CONFIDENCE_THRESHOLD)))

        max_detections = QSpinBox()
        max_detections.setRange(1, 500)
        max_detections.setValue(int(node.config.get("max_detections", 100)))

        class_list = QListWidget()
        class_list.setMaximumHeight(140)

        def _classes_for_preset(preset: str) -> list[str]:
            record = resolve_record_for_preset(preset)
            if record is None:
                return []
            if record.classes:
                return [str(name) for name in record.classes]
            metrics_classes = record.metrics.get("classes")
            if isinstance(metrics_classes, list):
                return [str(name) for name in metrics_classes]
            params_classes = record.params.get("classes")
            if isinstance(params_classes, list):
                return [str(name) for name in params_classes]
            return []

        def _refresh_class_allowlist() -> None:
            preset = str(preset_combo.currentData() or "")
            classes = _classes_for_preset(preset)
            allowlist = {int(value) for value in (node.config.get("class_allowlist") or [])}
            class_list.clear()
            if not classes:
                item = QListWidgetItem("(train a model with classes first)")
                item.setFlags(Qt.NoItemFlags)
                class_list.addItem(item)
                return
            for class_id, class_name in enumerate(classes):
                item = QListWidgetItem(class_name)
                item.setData(Qt.UserRole, class_id)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                if not allowlist or class_id in allowlist:
                    item.setCheckState(Qt.Checked)
                else:
                    item.setCheckState(Qt.Unchecked)
                class_list.addItem(item)

        def _collect_allowlist() -> list[int]:
            selected: list[int] = []
            for row in range(class_list.count()):
                item = class_list.item(row)
                if item is None or not (item.flags() & Qt.ItemIsUserCheckable):
                    continue
                if item.checkState() == Qt.Checked:
                    selected.append(int(item.data(Qt.UserRole)))
            return selected

        def _save_allowlist() -> None:
            classes = _classes_for_preset(str(preset_combo.currentData() or ""))
            selected = _collect_allowlist()
            if not classes or len(selected) == len(classes):
                node.config["class_allowlist"] = []
            else:
                node.config["class_allowlist"] = selected
            save()

        def _on_preset_changed(_index: int) -> None:
            node.config["tool"] = OBJECT_DETECTION_TOOL
            node.config["preset"] = str(preset_combo.currentData() or "")
            _refresh_class_allowlist()
            save()

        preset_combo.currentIndexChanged.connect(_on_preset_changed)
        confidence_spin.valueChanged.connect(
            lambda value: (node.config.__setitem__("confidence", float(value)), save())
        )
        max_detections.valueChanged.connect(
            lambda value: (node.config.__setitem__("max_detections", int(value)), save())
        )
        class_list.itemChanged.connect(lambda _item: _save_allowlist())

        form.addRow("Model:", preset_combo)
        form.addRow("Confidence:", confidence_spin)
        form.addRow("Max detections:", max_detections)
        form.addRow("Class allowlist:", class_list)
        _refresh_class_allowlist()

    else:
        layout.addWidget(QLabel("No configurable properties for this node."))

    close_btn = QPushButton("Close")
    close_btn.clicked.connect(dialog.close)
    layout.addWidget(close_btn)
    return dialog
