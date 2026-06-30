"""Pipeline canvas graphics: nodes, ports, edges, scene, and view."""

from __future__ import annotations

import copy
import re
from typing import Optional

from PySide6.QtCore import Qt, QPointF, QRectF, QMimeData, Signal, QTimer, QSize
from PySide6.QtGui import (
    QBrush, QColor, QDrag, QFont, QPainter, QPainterPath, QPainterPathStroker,
    QPen, QPolygonF,
)
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsObject,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QVBoxLayout,
    QWidget,
)

from core import USE_DUMMY, NormRect
from core.roi import ROI_COMBINE_NODE, is_roi_node_type, roi_summary
from core.pipeline.serialization import SerializedEdge, SerializedNode, default_node_config
from core.pipeline.specs import (
    NODE_SPECS,
    default_node_id_prefix,
    get_node_spec,
    input_port_occupied_error,
    validate_node_connection,
)
from core.pipeline.types import ANY_KIND
from core.tools.base import LoadedTool

MIME_NODE_TYPE = "application/x-forgestation-node-type"

_NODE_ID_MAX_LEN = 64
_NODE_ID_PATTERN = re.compile(r"^[a-zA-Z][a-zA-Z0-9_-]*$")


def normalize_node_id_candidate(value: str) -> str:
    return value.strip()


def validate_node_id_candidate(
    name: str,
    *,
    existing_ids: set[str],
    exclude_id: str | None = None,
) -> str | None:
    """Return an error message, or None when *name* is a valid unique node id."""
    candidate = normalize_node_id_candidate(name)
    if not candidate:
        return "Name cannot be empty."
    if len(candidate) > _NODE_ID_MAX_LEN:
        return f"Name must be at most {_NODE_ID_MAX_LEN} characters."
    if not _NODE_ID_PATTERN.match(candidate):
        return (
            "Name must start with a letter and use only letters, numbers, "
            "underscores, or hyphens."
        )
    taken = {
        node_id.casefold()
        for node_id in existing_ids
        if exclude_id is None or node_id != exclude_id
    }
    if candidate.casefold() in taken:
        return f"Name {candidate!r} is already used by another node."
    return None

PALETTE_SECTIONS: list[tuple[str, list[str]]] = [
    (
        "General",
        [
            "SourceImageNode",
            "CropNode",
            "ConstantThresholdNode",
        ],
    ),
    (
        "Preprocessing",
        [
            "BlurNode",
            "MorphologyNode",
            "ThresholdImageNode",
            "ContrastNode",
        ],
    ),
    (
        "Color",
        [
            "ColorThresholdNode",
            "ColorPresenceNode",
        ],
    ),
    (
        "ROI",
        [
            "RoiRectangleNode",
            "RoiCircleNode",
            "RoiFreehandNode",
            "RoiCombineNode",
        ],
    ),
    (
        "Fixture",
        [
            "FixtureNode",
        ],
    ),
    (
        "Anomaly Detection",
        [
            "ToolInferenceNode",
        ],
    ),
    (
        "Verdicts",
        [
            "ThresholdVerdictNode",
            "CountVerdictNode",
            "MathNode",
            "CombineNode",
        ],
    ),
    (
        "Outputs",
        [
            "DisplayOutputNode",
            "ScoreOutputNode",
            "HeatmapOutputNode",
            "BlobOverlayOutputNode",
            "CaliperMeasurementOutputNode",
            "PoseOutputNode",
        ],
    ),
    (
        "Edge Measurement",
        [
            "CaliperDistanceNode",
            "CaliperAngleNode",
            "CaliperPositionNode",
            "CalibrationConstantNode",
            "CalibrateMeasurementNode",
            "ToleranceVerdictNode",
        ],
    ),
    (
        "Geometry",
        [
            "CircleFitNode",
        ],
    ),
    (
        "Blob Analysis",
        [
            "BlobDetectNode",
            "BlobFilterNode",
        ],
    ),
    (
        "Template Matching",
        [
            "TemplateMatchNode",
        ],
    ),
    (
        "Object Detection",
        [
            "ObjectDetectNode",
            "ImageClassifyNode",
        ],
    ),
    (
        "Text / OCR",
        [
            "BarcodeReadNode",
            "QrCodeReadNode",
            "OcrReadNode",
            "TextMatchVerdictNode",
            "TextOutputNode",
        ],
    ),
]

OUTPUT_SINK_NODE_TYPES = frozenset(
    {
        "DisplayOutputNode",
        "ScoreOutputNode",
        "HeatmapOutputNode",
        "BlobOverlayOutputNode",
        "CaliperMeasurementOutputNode",
        "PoseOutputNode",
    }
)

from core.help_content import category_topic, module_topic
from ui.help_hover import HelpHoverController
from ui.theme import (
    CANVAS_BG,
    EDGE_COLOR,
    EDGE_DRAG_COLOR,
    ERROR,
    NODE_BODY,
    NODE_BORDER_DONE,
    NODE_BORDER_FAILED,
    NODE_BORDER_IDLE,
    NODE_BORDER_RUNNING,
    NODE_BORDER_SELECTED,
    NODE_BORDER_SKIPPED,
    NODE_PLAY,
    NODE_PORT_LABEL,
    NODE_SUMMARY,
    NODE_TITLE_BG,
    NODE_TITLE_TEXT,
    TEXT_MUTED,
    TEXT_SECONDARY,
    kind_color,
)

NODE_WIDTH = 210
TITLE_HEIGHT = 24
BODY_HEIGHT = 36
BODY_PAD = 8
PORT_RADIUS = 5
PORT_LABEL_WIDTH = 90
PORT_ROW_SPACING = 18
PLAY_BTN_W = 36
PLAY_BTN_H = 22
TIMING_LABEL_W = 54
TIMING_GAP = 4
EDGE_HIT_WIDTH = 12.0

PALETTE_ROW_HEIGHT = 34

from ui.icons import node_icon, palette_section_icon
from ui.pipeline.pipeline_undo import PipelineUndoStack


class PortGraphicsItem(QGraphicsEllipseItem):
    def __init__(
        self,
        parent_node: "NodeGraphicsItem",
        port_name: str,
        kind: str,
        *,
        is_input: bool,
        y_offset: float,
    ):
        super().__init__(-PORT_RADIUS, -PORT_RADIUS, PORT_RADIUS * 2, PORT_RADIUS * 2, parent_node)
        self.parent_node = parent_node
        self.port_name = port_name
        self.kind = kind
        self.is_input = is_input
        self.setBrush(QBrush(kind_color(kind)))
        self.setPen(QPen(Qt.black, 1))
        self.setZValue(2)
        x = -PORT_RADIUS if is_input else NODE_WIDTH - PORT_RADIUS
        self.setPos(x, y_offset)


class EdgeGraphicsItem(QGraphicsPathItem):
    def __init__(
        self,
        scene: "PipelineCanvasScene",
        from_node: "NodeGraphicsItem",
        from_port: str,
        to_node: "NodeGraphicsItem",
        to_port: str,
    ):
        super().__init__()
        self.canvas_scene = scene
        self.from_node = from_node
        self.from_port = from_port
        self.to_node = to_node
        self.to_port = to_port
        self.setPen(QPen(EDGE_COLOR, 2))
        self.setZValue(-1)
        self.setFlags(QGraphicsItem.ItemIsSelectable)
        self.setAcceptHoverEvents(True)
        from_node.positionChanged.connect(self.update_path)
        to_node.positionChanged.connect(self.update_path)
        self.update_path()

    def shape(self) -> QPainterPath:
        path = self.path()
        if path.isEmpty():
            return path
        stroker = QPainterPathStroker()
        stroker.setWidth(EDGE_HIT_WIDTH)
        stroker.setCapStyle(Qt.RoundCap)
        return stroker.createStroke(path)

    def update_path(self):
        start = self.from_node.port_scene_pos(self.from_port, is_input=False)
        end = self.to_node.port_scene_pos(self.to_port, is_input=True)
        path = QPainterPath(start)
        dx = max(40.0, abs(end.x() - start.x()) * 0.5)
        path.cubicTo(QPointF(start.x() + dx, start.y()), QPointF(end.x() - dx, end.y()), end)
        self.prepareGeometryChange()
        self.setPath(path)

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self.setPen(
                QPen(NODE_BORDER_SELECTED, 3)
                if self.isSelected()
                else QPen(EDGE_COLOR, 2)
            )
        return super().itemChange(change, value)

    def contextMenuEvent(self, event):
        menu = QMenu()
        delete_action = menu.addAction("Delete connection")
        if menu.exec(event.screenPos()) == delete_action:
            self.canvas_scene.remove_edge_item(self)


class NodeGraphicsItem(QGraphicsObject):
    positionChanged = Signal()
    config_changed = Signal()
    properties_requested = Signal()
    run_requested = Signal()
    run_stop_requested = Signal()
    load_state_changed = Signal(str)

    def __init__(self, node_id: str, node_type: str, config: dict | None = None):
        super().__init__()
        self.node_id = node_id
        self.node_type = node_type
        self.config = {**default_node_config(node_type), **(config or {})}
        if node_type == "ToolInferenceNode" and not USE_DUMMY:
            from core.tools.registry import normalize_tool_inference_config

            normalize_tool_inference_config(self.config)
        if node_type == "ObjectDetectNode":
            from core.tools.registry import normalize_object_detection_config

            normalize_object_detection_config(self.config)
        self.run_state = "idle"
        # The model (loaded tool) is owned by the ViewModel; the window loads it
        # into this presentation item via set_loaded_tool() once a node is wired.
        self.loaded_tool: Optional[LoadedTool] = None
        if node_type == "ToolInferenceNode" and not USE_DUMMY:
            preset = str(self.config.get("preset", "")).strip()
            self.load_state = "loaded" if preset else "not_loaded"
        else:
            self.load_state = "loaded"
        self._spec = get_node_spec(node_type)
        self._input_ports: dict[str, PortGraphicsItem] = {}
        self._output_ports: dict[str, PortGraphicsItem] = {}
        self._summary = ""
        self.last_run_ms: float | None = None
        self.setFlags(
            QGraphicsItem.ItemIsMovable
            | QGraphicsItem.ItemIsSelectable
            | QGraphicsItem.ItemSendsGeometryChanges
        )
        self._build_ports()
        self._recompute_size()
        self.refresh_summary()

    def _is_output_sink(self) -> bool:
        return self.node_type in OUTPUT_SINK_NODE_TYPES

    def _port_start_y(self) -> float:
        return TITLE_HEIGHT + BODY_HEIGHT + 10

    def _layout_port_rows(self) -> tuple[list[tuple[str, str, float]], list[tuple[str, str, float]], int]:
        """
        Assign vertical positions for input/output ports.

        When either side has more than one port, outputs are placed below the
        input block so rows are not read as false left/right pairs.
        """
        inputs = list(self._spec["inputs"].items())
        outputs = (
            []
            if self._is_output_sink()
            else list(self._spec["outputs"].items())
        )
        start_y = self._port_start_y()
        spacing = PORT_ROW_SPACING

        split_zones = bool(inputs and outputs) and (len(inputs) > 1 or len(outputs) > 1)
        input_rows: list[tuple[str, str, float]] = []
        output_rows: list[tuple[str, str, float]] = []

        if split_zones:
            for index, (name, kind) in enumerate(inputs):
                input_rows.append((name, kind, start_y + index * spacing))
            output_base = start_y + len(inputs) * spacing
            for index, (name, kind) in enumerate(outputs):
                output_rows.append((name, kind, output_base + index * spacing))
            total_rows = len(inputs) + len(outputs)
        else:
            row_count = max(len(inputs), len(outputs), 1)
            for index, (name, kind) in enumerate(inputs):
                input_rows.append((name, kind, start_y + index * spacing))
            for index, (name, kind) in enumerate(outputs):
                output_rows.append((name, kind, start_y + index * spacing))
            total_rows = row_count

        return input_rows, output_rows, total_rows

    def _build_ports(self):
        input_rows, output_rows, _total_rows = self._layout_port_rows()
        for name, kind, y_offset in input_rows:
            self._input_ports[name] = PortGraphicsItem(
                self, name, kind, is_input=True, y_offset=y_offset)
        for name, kind, y_offset in output_rows:
            self._output_ports[name] = PortGraphicsItem(
                self, name, kind, is_input=False, y_offset=y_offset)

    def refresh_summary(self):
        c = self.config
        if self.node_type == "ToolInferenceNode":
            from core.models.presets import tool_inference_label

            label = tool_inference_label(
                str(c.get("tool", "?")),
                str(c.get("preset", "")),
            )
            if not str(c.get("preset", "")).strip():
                self._summary = f"{label}\nno model"
            elif self.load_state == "loading":
                self._summary = f"{label}\nloading…"
            elif self.load_state == "failed":
                self._summary = f"{label}\nload failed"
            else:
                self._summary = label
        elif self.node_type in {"ThresholdVerdictNode", "ConstantThresholdNode"}:
            self._summary = f"threshold = {float(c.get('threshold', 0.5)):.4f}"
        elif self.node_type == "CropNode":
            self._summary = "image + roi → cropped image"
        elif is_roi_node_type(self.node_type):
            self._summary = roi_summary(c)
        elif self.node_type == ROI_COMBINE_NODE:
            self._summary = f"mode = {str(c.get('mode', 'intersection'))}"
        elif self.node_type == "CombineNode":
            self._summary = f"mode = {c.get('mode', 'all_pass')}"
        elif self.node_type == "SourceImageNode":
            from ui.pipeline.source_image import source_summary

            self._summary = source_summary(self.config)
        elif self.node_type == "ScoreOutputNode":
            if self.run_state == "done" and hasattr(self, "_last_score"):
                self._summary = f"score = {self._last_score:.6f}"
            else:
                self._summary = "wire score in → tap/display"
        elif self.node_type == "HeatmapOutputNode":
            self._summary = "wire heatmap in → tap/display"
        elif self.node_type == "BlobOverlayOutputNode":
            self._summary = "wire blob_list in → tap/display"
        elif self.node_type == "CaliperMeasurementOutputNode":
            self._summary = "wire measurement in → tap/display"
        elif self.node_type == "PoseOutputNode":
            if self.run_state == "done" and hasattr(self, "_last_pose_summary"):
                self._summary = self._last_pose_summary
            else:
                self._summary = "wire pose in → logs to output"
        elif self.node_type == "CaliperDistanceNode":
            self._summary = (
                f"line ({float(c.get('x1', 0.1)):.2f},{float(c.get('y1', 0.5)):.2f}) → "
                f"({float(c.get('x2', 0.9)):.2f},{float(c.get('y2', 0.5)):.2f})\n"
                f"{str(c.get('edge_select', 'outer'))} / {str(c.get('polarity', 'any'))}"
            )
        elif self.node_type == "CaliperAngleNode":
            mode = str(c.get("mode", "two_line"))
            self._summary = (
                f"r1 ({float(c.get('x1', 0.1)):.2f},{float(c.get('y1', 0.2)):.2f}) → "
                f"({float(c.get('x2', 0.9)):.2f},{float(c.get('y2', 0.2)):.2f})\n"
                f"{mode} / {str(c.get('angle_convention', 'acute'))}"
            )
        elif self.node_type == "CaliperPositionNode":
            self._summary = (
                f"line ({float(c.get('x1', 0.1)):.2f},{float(c.get('y1', 0.5)):.2f}) → "
                f"({float(c.get('x2', 0.9)):.2f},{float(c.get('y2', 0.5)):.2f})\n"
                f"{str(c.get('edge_select', 'first'))} / {str(c.get('polarity', 'any'))}"
            )
        elif self.node_type == "ToleranceVerdictNode":
            self._summary = (
                f"nominal={float(c.get('nominal', 0.0)):.3f}\n"
                f"tol=±{float(c.get('tolerance', 1.0)):.3f}"
            )
        elif self.node_type == "CountVerdictNode":
            mode = str(c.get("mode", "min"))
            expected = int(c.get("expected", 1))
            if mode == "range":
                self._summary = f"count in {expected}..{int(c.get('max_expected', 1))}"
            elif mode == "exact":
                self._summary = f"count == {expected}"
            else:
                self._summary = f"count ≥ {expected}"
        elif self.node_type == "CalibrationConstantNode":
            self._summary = f"{float(c.get('mm_per_px', 1.0)):.4f} mm/px"
        elif self.node_type == "BlurNode":
            self._summary = f"{str(c.get('method', 'gaussian'))}  k={int(c.get('ksize', 3))}"
        elif self.node_type == "MorphologyNode":
            self._summary = f"{str(c.get('op', 'open'))}  k={int(c.get('ksize', 3))} x{int(c.get('iterations', 1))}"
        elif self.node_type == "ThresholdImageNode":
            m = str(c.get("method", "binary"))
            self._summary = f"{m}" if m in ("otsu", "adaptive") else f"{m}  t={float(c.get('thresh', 127.0)):.0f}"
        elif self.node_type == "ContrastNode":
            self._summary = f"mode = {str(c.get('mode', 'linear'))}"
        elif self.node_type in ("ColorThresholdNode", "ColorPresenceNode"):
            self._summary = (
                f"H {int(c.get('h_low', 0))}-{int(c.get('h_high', 179))}  "
                f"S {int(c.get('s_low', 0))}-{int(c.get('s_high', 255))}"
            )
        elif self.node_type == "CircleFitNode":
            self._summary = f"Hough  r {c.get('min_radius_frac', 0.05):.2f}-{c.get('max_radius_frac', 0.5):.2f}"
        elif self.node_type == "MathNode":
            self._summary = f"a {str(c.get('op', 'add'))} b"
        elif self.node_type == "FixtureNode":
            self._summary = (
                f"ref ({float(c.get('ref_x', 0.5)):.2f},{float(c.get('ref_y', 0.5)):.2f})  "
                f"{float(c.get('ref_angle_deg', 0.0)):.0f}°"
            )
        elif self.node_type == "TextReadNode":
            self._summary = f"mode = {str(c.get('mode', 'auto'))}"
        elif self.node_type == "TextMatchVerdictNode":
            pattern = str(c.get("pattern", "")) or "(any text)"
            self._summary = f"{str(c.get('match_mode', 'any'))} ~ /{pattern}/"
        elif self.node_type == "BlobDetectNode":
            mode = str(c.get("threshold_mode", "binary"))
            thr = float(c.get("threshold_value", 127.0))
            self._summary = (
                f"{mode} thr={thr:.0f}\n"
                f"conn={int(c.get('connectivity', 8))}  "
                f"area {int(c.get('min_area', 1))}-{int(c.get('max_area', 10_000_000))}"
            )
        elif self.node_type == "BlobFilterNode":
            if self.run_state == "done" and hasattr(self, "_last_count"):
                self._summary = f"blobs = {self._last_count}"
            else:
                self._summary = (
                    f"area {int(c.get('min_area', 0))}-{int(c.get('max_area', 10_000_000))}\n"
                    f"circ {float(c.get('min_circularity', 0.0)):.2f}-"
                    f"{float(c.get('max_circularity', 1.0)):.2f}"
                )
        elif self.node_type == "TemplateMatchNode":
            if self.run_state == "done" and hasattr(self, "_last_count"):
                self._summary = f"matches = {self._last_count}"
            else:
                has_template = bool(str(c.get("template_image_b64", "")).strip()) or bool(
                    str(c.get("template_path", "")).strip()
                )
                template_hint = "template set" if has_template else "no template"
                self._summary = (
                    f"{str(c.get('detector', 'orb')).upper()}  "
                    f"ratio={float(c.get('ratio_threshold', 0.75)):.2f}\n"
                    f"inliers≥{int(c.get('min_inliers', 4))}  "
                    f"max={int(c.get('max_matches', 10))}  {template_hint}"
                )
        elif self.node_type == "ObjectDetectNode":
            if self.run_state == "done" and hasattr(self, "_last_count"):
                self._summary = f"detections = {self._last_count}"
            else:
                from core.models.presets import preset_display_name

                preset = str(c.get("preset", ""))
                model_name = preset_display_name(preset) if preset else "no model"
                self._summary = (
                    f"{model_name}\n"
                    f"conf≥{float(c.get('confidence', 0.25)):.2f}  "
                    f"max={int(c.get('max_detections', 100))}"
                )
        else:
            self._summary = "double-click to configure"
        self.update()

    def _status_text(self) -> str:
        return {
            "not_loaded": "not loaded",
            "loading": "loading…",
            "loaded": "loaded",
            "failed": "load failed",
        }.get(self.load_state, self.load_state)

    def set_load_state(self, state: str):
        if self.load_state == state:
            return
        self.load_state = state
        self.load_state_changed.emit(state)
        if self.node_type == "ToolInferenceNode":
            self.refresh_summary()

    def set_loaded_tool(self, loaded: LoadedTool | None, *, failed: bool = False):
        self.loaded_tool = loaded
        self.set_load_state("failed" if failed else ("loaded" if loaded else "not_loaded"))

    def apply_roi_config(self, roi_config: dict):
        from core.roi import normalize_roi_config

        self.config.clear()
        self.config.update(normalize_roi_config(roi_config))
        self.config_changed.emit()
        self.refresh_summary()

    def apply_caliper_scan_band(
        self,
        band: dict[str, float | int],
        *,
        region: str = "scan",
    ) -> None:
        if region == "region2":
            self.config.update(
                {
                    "r2_x1": float(band["x1"]),
                    "r2_y1": float(band["y1"]),
                    "r2_x2": float(band["x2"]),
                    "r2_y2": float(band["y2"]),
                    "band_width": int(band["band_width"]),
                }
            )
        else:
            self.config.update(
                {
                    "x1": float(band["x1"]),
                    "y1": float(band["y1"]),
                    "x2": float(band["x2"]),
                    "y2": float(band["y2"]),
                    "band_width": int(band["band_width"]),
                }
            )
        self.config_changed.emit()
        self.refresh_summary()

    def _play_button_rect(self) -> QRectF:
        return QRectF(NODE_WIDTH - PLAY_BTN_W - 4, 3, PLAY_BTN_W, PLAY_BTN_H)

    def _recompute_size(self):
        _input_rows, _output_rows, port_rows = self._layout_port_rows()
        total_h = TITLE_HEIGHT + BODY_HEIGHT + port_rows * PORT_ROW_SPACING + BODY_PAD
        self._rect = QRectF(0, 0, NODE_WIDTH, total_h)

    def boundingRect(self) -> QRectF:
        return self._rect

    def port_scene_pos(self, port_name: str, *, is_input: bool | None = None) -> QPointF:
        if is_input is True:
            port = self._input_ports.get(port_name)
        elif is_input is False:
            port = self._output_ports.get(port_name)
        else:
            port = self._output_ports.get(port_name) or self._input_ports.get(port_name)
        if port is None:
            return self.scenePos()
        return self.mapToScene(port.pos())

    def port_at(self, scene_pos: QPointF, *, inputs_only: bool = False, outputs_only: bool = False):
        ports: list[PortGraphicsItem] = []
        if not outputs_only:
            ports.extend(self._input_ports.values())
        if not inputs_only:
            ports.extend(self._output_ports.values())
        for port in ports:
            center = self.mapToScene(port.pos())
            if (center - scene_pos).manhattanLength() <= PORT_RADIUS * 3:
                return port
        return None

    def set_run_state(self, state: str):
        self.run_state = state
        self.update()

    def set_last_run_ms(self, last_run_ms: float | None) -> None:
        self.last_run_ms = last_run_ms
        self.update()

    def _timing_label_text(self) -> str | None:
        if self.run_state == "idle" and self.last_run_ms is None:
            return None
        if self.last_run_ms is None:
            return "—"
        return f"{self.last_run_ms:.1f} ms"

    def _title_text_right_margin(self) -> float:
        if self._timing_label_text() is None:
            return PLAY_BTN_W + 8
        return PLAY_BTN_W + 8 + TIMING_LABEL_W + TIMING_GAP

    def _status_text(self) -> str:
        """Short load/error status shown on the card (not configuration detail)."""
        c = self.config
        if self.node_type in {"ToolInferenceNode", "ObjectDetectNode", "ImageClassifyNode"}:
            if not str(c.get("preset", "")).strip():
                return "no model"
            if self.load_state == "loading":
                return "loading…"
            if self.load_state == "failed":
                return "load failed"
        return ""

    def paint(self, painter: QPainter, option, widget=None):
        rect = self._rect
        border = {
            "idle": NODE_BORDER_IDLE,
            "running": NODE_BORDER_RUNNING,
            "done": NODE_BORDER_DONE,
            "failed": NODE_BORDER_FAILED,
            "skipped": NODE_BORDER_SKIPPED,
        }.get(self.run_state, NODE_BORDER_IDLE)
        width = 3 if self.run_state != "idle" else 1
        if self.isSelected():
            border = NODE_BORDER_SELECTED
            width = 2

        painter.setPen(QPen(border, width))
        painter.setBrush(QBrush(NODE_BODY))
        painter.drawRoundedRect(rect, 8, 8)

        title_rect = QRectF(0, 0, NODE_WIDTH, TITLE_HEIGHT)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(NODE_TITLE_BG))
        painter.drawRoundedRect(title_rect, 8, 8)
        painter.setPen(QPen(NODE_TITLE_TEXT))
        painter.drawText(
            title_rect.adjusted(8, 0, -self._title_text_right_margin(), 0),
            Qt.AlignVCenter,
            self._spec["title"],
        )

        timing_text = self._timing_label_text()
        play_rect = self._play_button_rect()
        if timing_text is not None:
            painter.setPen(QPen(NODE_PORT_LABEL))
            timing_font = painter.font()
            timing_font.setPointSize(7)
            painter.setFont(timing_font)
            painter.drawText(
                QRectF(
                    play_rect.left() - TIMING_GAP - TIMING_LABEL_W,
                    0,
                    TIMING_LABEL_W,
                    TITLE_HEIGHT,
                ),
                Qt.AlignRight | Qt.AlignVCenter,
                timing_text,
            )

        is_running = self.run_state == "running"
        btn_bg = QColor(ERROR) if is_running else NODE_PLAY
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(btn_bg))
        painter.drawRoundedRect(play_rect, 4, 4)
        icon_font = painter.font()
        icon_font.setBold(True)
        icon_font.setPointSize(8 if is_running else 10)
        painter.setFont(icon_font)
        painter.setPen(QPen(Qt.white))
        painter.drawText(play_rect, Qt.AlignCenter, "■" if is_running else "▶")

        painter.setPen(QPen(NODE_PORT_LABEL))
        id_font = painter.font()
        id_font.setPointSize(7)
        painter.setFont(id_font)
        painter.drawText(
            QRectF(8, TITLE_HEIGHT + 2, NODE_WIDTH - 16, 12),
            Qt.AlignLeft,
            self.node_id,
        )

        # Cards show only the name (title + id). Configuration parameters live in
        # the properties dialog; we surface just a short load/error status here.
        status = self._status_text()
        if status:
            painter.setPen(QPen(NODE_SUMMARY))
            font = painter.font()
            font.setPointSize(8)
            painter.setFont(font)
            painter.drawText(
                QRectF(8, TITLE_HEIGHT + 14, NODE_WIDTH - 16, BODY_HEIGHT - 12),
                Qt.AlignLeft | Qt.TextWordWrap,
                status,
            )

        painter.setPen(QPen(NODE_PORT_LABEL))
        port_font = painter.font()
        port_font.setPointSize(7)
        painter.setFont(port_font)
        for name, port in self._input_ports.items():
            label = name
            if self._is_output_sink():
                label = f"← {name}"
            painter.drawText(
                QRectF(8, port.pos().y() - 8, PORT_LABEL_WIDTH, 16),
                Qt.AlignVCenter,
                label,
            )
        for name, port in self._output_ports.items():
            label = name
            if name in self._input_ports:
                label = f"{name} →"
            painter.drawText(
                QRectF(NODE_WIDTH - PORT_LABEL_WIDTH - 8, port.pos().y() - 8, PORT_LABEL_WIDTH, 16),
                Qt.AlignRight | Qt.AlignVCenter,
                label,
            )

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            self.positionChanged.emit()
        return super().itemChange(change, value)

    def mousePressEvent(self, event):
        scene = self.scene()
        if event.button() == Qt.LeftButton and self._play_button_rect().contains(event.pos()):
            if self.run_state == "running":
                self.run_stop_requested.emit()
            else:
                self.run_requested.emit()
            event.accept()
            return
        if event.button() == Qt.LeftButton and isinstance(scene, PipelineCanvasScene):
            scene.notify_node_drag_start()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if event.button() == Qt.LeftButton:
            scene = self.scene()
            if isinstance(scene, PipelineCanvasScene):
                scene.notify_node_drag_end()

    def mouseDoubleClickEvent(self, event):
        self.properties_requested.emit()
        event.accept()

    def contextMenuEvent(self, event):
        menu = QMenu()
        run_action = menu.addAction("Run to here")
        props = menu.addAction("Properties…")
        help_action = menu.addAction("Help")
        delete_action = menu.addAction("Delete")
        chosen = menu.exec(event.screenPos())
        if chosen == run_action:
            self.run_requested.emit()
        elif chosen == props:
            self.properties_requested.emit()
        elif chosen == help_action:
            scene = self.scene()
            if isinstance(scene, PipelineCanvasScene):
                scene.help_requested.emit(f"module:{self.node_type}")
        elif chosen == delete_action:
            scene = self.scene()
            if isinstance(scene, PipelineCanvasScene):
                scene.remove_node_item(self)


class PipelineCanvasScene(QGraphicsScene):
    document_changed = Signal()
    connection_rejected = Signal(str)
    node_added = Signal(object)
    node_renamed = Signal(str, str)
    help_requested = Signal(str)

    def __init__(self):
        super().__init__()
        self.setSceneRect(-2000, -2000, 4000, 4000)
        self._nodes: dict[str, NodeGraphicsItem] = {}
        self._edges: list[EdgeGraphicsItem] = []
        self._temp_edge: Optional[QGraphicsPathItem] = None
        self._drag_from: Optional[tuple[NodeGraphicsItem, str, bool]] = None
        self._reject_flash_node: Optional[NodeGraphicsItem] = None
        self._clipboard: dict | None = None
        self._paste_count = 0
        self.undo_stack = PipelineUndoStack(self)
        self._move_snapshot: dict | None = None  # snapshot captured at drag start

    # ── Undo / Redo ───────────────────────────────────────────────────────────

    def push_undo_snapshot(self) -> None:
        """Capture current canvas state into the undo stack."""
        self.undo_stack.push(self.to_canvas_dict())

    def undo(self) -> None:
        snapshot = self.undo_stack.undo(self.to_canvas_dict())
        if snapshot is not None:
            with self.undo_stack.suppressed():
                self.load_canvas_dict(snapshot)

    def redo(self) -> None:
        snapshot = self.undo_stack.redo(self.to_canvas_dict())
        if snapshot is not None:
            with self.undo_stack.suppressed():
                self.load_canvas_dict(snapshot)

    # ── Node drag move capture ─────────────────────────────────────────────

    def notify_node_drag_start(self) -> None:
        """Called by NodeGraphicsItem when a drag begins — snapshot once."""
        if self._move_snapshot is None:
            self._move_snapshot = self.to_canvas_dict()

    def notify_node_drag_end(self) -> None:
        """Called by NodeGraphicsItem when a drag ends — push snapshot if position changed."""
        if self._move_snapshot is not None:
            self.undo_stack.push(self._move_snapshot)
            self._move_snapshot = None

    # ── Node creation / deletion ───────────────────────────────────────────

    def create_node(
        self,
        node_type: str,
        pos: QPointF,
        *,
        node_id: str | None = None,
        config: dict | None = None,
    ) -> NodeGraphicsItem:
        self.push_undo_snapshot()
        if node_id is None:
            node_id = self._next_free_node_id(default_node_id_prefix(node_type))
        else:
            error = validate_node_id_candidate(
                node_id,
                existing_ids=set(self._nodes.keys()),
            )
            if error:
                raise ValueError(error)
        item = NodeGraphicsItem(node_id, node_type, config)
        item.setPos(pos)
        self.addItem(item)
        self._nodes[node_id] = item
        item.config_changed.connect(self.document_changed.emit)
        self.document_changed.emit()
        self.node_added.emit(item)
        return item

    def _next_free_node_id(self, prefix: str) -> str:
        """Lowest ``prefix_N`` (N >= 1) not currently in use.

        Indices are reclaimed when nodes are deleted, so dropping a module after
        deleting its predecessor reuses the same name (e.g. always ``crop_1`` when
        no other crop exists) instead of monotonically climbing. Generation looks
        only at live nodes, so it never collides with undo/redo snapshots (those
        restore explicit IDs and bypass this path).
        """
        n = 1
        while f"{prefix}_{n}" in self._nodes:
            n += 1
        return f"{prefix}_{n}"

    def add_node_from_document(self, node: SerializedNode) -> NodeGraphicsItem:
        return self.create_node(
            node.type, QPointF(node.x, node.y), node_id=node.id, config=node.config)

    def node_items(self) -> list[NodeGraphicsItem]:
        return list(self._nodes.values())

    def get_node(self, node_id: str) -> Optional[NodeGraphicsItem]:
        return self._nodes.get(node_id)

    def rename_node(self, node: NodeGraphicsItem, new_id: str) -> None:
        self.push_undo_snapshot()
        old_id = node.node_id
        candidate = normalize_node_id_candidate(new_id)
        if candidate == old_id:
            return
        error = validate_node_id_candidate(
            candidate,
            existing_ids=set(self._nodes.keys()),
            exclude_id=old_id,
        )
        if error:
            raise ValueError(error)
        del self._nodes[old_id]
        node.node_id = candidate
        self._nodes[candidate] = node
        node.update()
        self.document_changed.emit()
        self.node_renamed.emit(old_id, candidate)

    def remove_node_item(self, node: NodeGraphicsItem):
        self.push_undo_snapshot()
        for edge in list(self._edges):
            if edge.from_node is node or edge.to_node is node:
                self.remove_edge_item(edge)
        self._nodes.pop(node.node_id, None)
        self.removeItem(node)
        self.document_changed.emit()

    def remove_edge_item(self, edge: EdgeGraphicsItem):
        self.push_undo_snapshot()
        if edge in self._edges:
            self._edges.remove(edge)
        self.removeItem(edge)
        self.document_changed.emit()

    def connect_ports(
        self,
        from_node: NodeGraphicsItem,
        from_port: str,
        to_node: NodeGraphicsItem,
        to_port: str,
    ) -> bool:
        if from_node is to_node:
            return False
        for edge in self._edges:
            if (
                edge.from_node is from_node
                and edge.from_port == from_port
                and edge.to_node is to_node
                and edge.to_port == to_port
            ):
                return False
        for edge in self._edges:
            if edge.to_node is to_node and edge.to_port == to_port:
                message = input_port_occupied_error(
                    to_node.node_id,
                    to_port,
                    to_node_type=to_node._spec.get("title", to_node.node_type),
                )
                self.connection_rejected.emit(message)
                self._flash_reject(to_node)
                return False
        try:
            validate_node_connection(
                from_node.node_type, from_port, to_node.node_type, to_port)
        except Exception as exc:
            self.connection_rejected.emit(str(exc))
            self._flash_reject(to_node)
            return False
        self.push_undo_snapshot()
        edge = EdgeGraphicsItem(self, from_node, from_port, to_node, to_port)
        self.addItem(edge)
        self._edges.append(edge)
        self.document_changed.emit()
        return True

    def _flash_reject(self, node: NodeGraphicsItem):
        node.set_run_state("failed")
        self._reject_flash_node = node
        QTimer.singleShot(400, self._clear_reject_flash)

    def _clear_reject_flash(self):
        if self._reject_flash_node is not None:
            if self._reject_flash_node.run_state == "failed":
                self._reject_flash_node.set_run_state("idle")
            self._reject_flash_node = None

    def start_connection_drag(
        self,
        from_node: NodeGraphicsItem,
        from_port: str,
        *,
        is_input: bool,
    ):
        self._drag_from = (from_node, from_port, is_input)
        self._temp_edge = QGraphicsPathItem()
        self._temp_edge.setPen(QPen(EDGE_DRAG_COLOR, 2, Qt.DashLine))
        self.addItem(self._temp_edge)

    def update_connection_drag(self, scene_pos: QPointF):
        if self._drag_from is None or self._temp_edge is None:
            return
        start = self._drag_from[0].port_scene_pos(
            self._drag_from[1], is_input=self._drag_from[2])
        path = QPainterPath(start)
        path.lineTo(scene_pos)
        self._temp_edge.setPath(path)

    def finish_connection_drag(self, scene_pos: QPointF) -> bool:
        if self._drag_from is None:
            return False
        anchor_node, anchor_port, anchor_is_input = self._drag_from
        self.cancel_connection_drag()
        for node in self._nodes.values():
            if anchor_is_input:
                port = node.port_at(scene_pos, outputs_only=True)
                if port is not None and not port.is_input:
                    return self.connect_ports(
                        node, port.port_name, anchor_node, anchor_port)
            else:
                # Pick the nearest input port that matches the dragged output's
                # kind and is still free — so e.g. dropping a pose wire onto a
                # node whose image/pose ports overlap targets pose, not image.
                source_kind = anchor_node._spec["outputs"].get(anchor_port, ANY_KIND)
                port_name = self._best_input_port_at(node, scene_pos, source_kind)
                if port_name is not None:
                    return self.connect_ports(
                        anchor_node, anchor_port, node, port_name)
        return False

    def _best_input_port_at(
        self, node: "NodeGraphicsItem", scene_pos: QPointF, source_kind: str
    ) -> str | None:
        """Nearest input port within hit range, preferring a compatible & free one."""
        candidates: list[tuple[float, str, str]] = []
        for name, port in node._input_ports.items():
            center = node.mapToScene(port.pos())
            dist = (center - scene_pos).manhattanLength()
            if dist <= PORT_RADIUS * 3:
                candidates.append((dist, name, node._spec["inputs"][name]))
        if not candidates:
            return None
        candidates.sort(key=lambda c: c[0])

        def compatible(kind: str) -> bool:
            return source_kind == ANY_KIND or kind == ANY_KIND or kind == source_kind

        def occupied(name: str) -> bool:
            return any(
                e.to_node is node and e.to_port == name for e in self._edges
            )

        for _dist, name, kind in candidates:
            if compatible(kind) and not occupied(name):
                return name
        for _dist, name, kind in candidates:
            if compatible(kind):
                return name
        return candidates[0][1]

    def cancel_connection_drag(self):
        self._drag_from = None
        if self._temp_edge is not None:
            self.removeItem(self._temp_edge)
            self._temp_edge = None

    def copy_selected(self):
        selected_nodes = [
            i for i in self.selectedItems() if isinstance(i, NodeGraphicsItem)]
        if not selected_nodes:
            return
        node_ids = {n.node_id for n in selected_nodes}
        self._clipboard = {
            "nodes": [
                {
                    "id": n.node_id,
                    "type": n.node_type,
                    "x": n.pos().x(),
                    "y": n.pos().y(),
                    "config": copy.deepcopy(n.config),
                }
                for n in selected_nodes
            ],
            "edges": [
                {
                    "from_node": e.from_node.node_id,
                    "from_port": e.from_port,
                    "to_node": e.to_node.node_id,
                    "to_port": e.to_port,
                }
                for e in self._edges
                if e.from_node.node_id in node_ids and e.to_node.node_id in node_ids
            ],
        }
        self._paste_count = 0

    def paste_clipboard(self):
        if not self._clipboard:
            return
        self.push_undo_snapshot()
        self._paste_count += 1
        offset = QPointF(40 * self._paste_count, 40 * self._paste_count)
        id_map: dict[str, str] = {}

        with self.undo_stack.suppressed():
            for node_data in self._clipboard["nodes"]:
                item = self.create_node(
                    node_data["type"],
                    QPointF(node_data["x"], node_data["y"]) + offset,
                    config=node_data["config"],
                )
                id_map[node_data["id"]] = item.node_id

            for edge_data in self._clipboard.get("edges", []):
                from_id = id_map.get(edge_data["from_node"])
                to_id = id_map.get(edge_data["to_node"])
                from_node = self._nodes.get(from_id) if from_id else None
                to_node = self._nodes.get(to_id) if to_id else None
                if from_node and to_node:
                    self.connect_ports(
                        from_node, edge_data["from_port"], to_node, edge_data["to_port"])

    def to_document(self) -> tuple[list[SerializedNode], list[SerializedEdge]]:
        nodes = [
            SerializedNode(
                id=item.node_id,
                type=item.node_type,
                x=item.pos().x(),
                y=item.pos().y(),
                config=dict(item.config),
            )
            for item in self._nodes.values()
        ]
        edges = [
            SerializedEdge(
                from_node=edge.from_node.node_id,
                from_port=edge.from_port,
                to_node=edge.to_node.node_id,
                to_port=edge.to_port,
            )
            for edge in self._edges
        ]
        return nodes, edges

    def to_canvas_dict(self) -> dict:
        nodes, edges = self.to_document()
        return {
            "nodes": [
                {
                    "id": n.id,
                    "type": n.type,
                    "x": n.x,
                    "y": n.y,
                    "config": n.config,
                }
                for n in nodes
            ],
            "edges": [
                {
                    "from_node": e.from_node,
                    "from_port": e.from_port,
                    "to_node": e.to_node,
                    "to_port": e.to_port,
                }
                for e in edges
            ],
        }

    @staticmethod
    def _normalize_node_config(node_type: str, config: dict) -> dict:
        normalized = dict(config)
        if node_type == "SourceImageNode":
            from core.pipeline.source_image import resolve_source_mode

            normalized["source_mode"] = resolve_source_mode(normalized)
        return normalized

    def load_canvas_dict(self, data: dict, *, clear_history: bool = False):
        if clear_history:
            self.undo_stack.clear()
        with self.undo_stack.suppressed():
            self._load_canvas_dict_inner(data)

    def _load_canvas_dict_inner(self, data: dict) -> None:
        self.clear()
        self._nodes.clear()
        self._edges.clear()

        for item in data.get("nodes", []):
            config = self._normalize_node_config(
                str(item["type"]), dict(item.get("config") or {})
            )
            self.add_node_from_document(
                SerializedNode(
                    id=str(item["id"]),
                    type=str(item["type"]),
                    x=float(item.get("x", 0)),
                    y=float(item.get("y", 0)),
                    config=config,
                )
            )

        id_map = {n.node_id: n for n in self._nodes.values()}
        for item in data.get("edges", []):
            from_node = id_map.get(str(item["from_node"]))
            to_node = id_map.get(str(item["to_node"]))
            if from_node and to_node:
                self.connect_ports(
                    from_node,
                    str(item["from_port"]),
                    to_node,
                    str(item["to_port"]),
                )
        self.document_changed.emit()

    def load_document(self, nodes: list[SerializedNode], edges: list[SerializedEdge]):
        self.load_canvas_dict(
            {
                "nodes": [
                    {"id": n.id, "type": n.type, "x": n.x, "y": n.y, "config": n.config}
                    for n in nodes
                ],
                "edges": [
                    {
                        "from_node": e.from_node,
                        "from_port": e.from_port,
                        "to_node": e.to_node,
                        "to_port": e.to_port,
                    }
                    for e in edges
                ],
                "modules": [],
            }
        )

    def delete_selected(self):
        selected = list(self.selectedItems())
        if not selected:
            return
        self.push_undo_snapshot()
        with self.undo_stack.suppressed():
            for item in selected:
                if isinstance(item, NodeGraphicsItem):
                    self.remove_node_item(item)
                elif isinstance(item, EdgeGraphicsItem):
                    self.remove_edge_item(item)

    def reset_run_states(self):
        for node in self._nodes.values():
            node.set_run_state("idle")
            node.set_last_run_ms(None)

    def ancestor_node_ids(self, target_id: str) -> set[str]:
        predecessors: dict[str, set[str]] = {}
        for edge in self._edges:
            predecessors.setdefault(edge.to_node.node_id, set()).add(edge.from_node.node_id)

        allowed = {target_id}
        stack = list(predecessors.get(target_id, ()))
        while stack:
            node_id = stack.pop()
            if node_id in allowed:
                continue
            allowed.add(node_id)
            stack.extend(predecessors.get(node_id, ()))
        return allowed

    def upstream_node_ids(self, start_id: str) -> list[str]:
        """Return start_id followed by upstream nodes, nearest first."""
        predecessors: dict[str, list[str]] = {}
        for edge in self._edges:
            predecessors.setdefault(edge.to_node.node_id, []).append(edge.from_node.node_id)

        order = [start_id]
        seen = {start_id}
        queue = list(predecessors.get(start_id, ()))
        while queue:
            node_id = queue.pop(0)
            if node_id in seen:
                continue
            seen.add(node_id)
            order.append(node_id)
            queue.extend(predecessors.get(node_id, ()))
        return order

    def resolve_roi_picker_image(
        self,
        roi_node_id: str,
        source_images: dict[str, "np.ndarray"],
    ) -> "np.ndarray":
        import numpy as np

        from core.pipeline.serialization import SerializedEdge, SerializedNode
        from core.pipeline.topology import resolve_roi_picker_image

        node = self.get_node(roi_node_id)
        if node is None or not is_roi_node_type(node.node_type):
            raise ValueError(f"Unknown ROI node: {roi_node_id!r}")

        nodes = [
            SerializedNode(item.node_id, item.node_type, item.pos().x(), item.pos().y(), dict(item.config))
            for item in self.node_items()
        ]
        edges = [
            SerializedEdge(
                edge.from_node.node_id,
                edge.from_port,
                edge.to_node.node_id,
                edge.to_port,
            )
            for edge in self._edges
        ]
        return resolve_roi_picker_image(nodes, edges, roi_node_id, source_images)


_CANVAS_GRID_STEP = 32
_CANVAS_EMPTY_HINT = "Drag a module here to start"


class PipelineCanvasView(QGraphicsView):
    def __init__(self, scene: PipelineCanvasScene):
        super().__init__(scene)
        self._scene = scene
        self.setRenderHint(QPainter.Antialiasing)
        self.setDragMode(QGraphicsView.RubberBandDrag)
        self.setAcceptDrops(True)
        self.setBackgroundBrush(QBrush(CANVAS_BG))
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self._scene.document_changed.connect(self.viewport().update)
        self._initial_scroll_done = False

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._initial_scroll_done:
            self._initial_scroll_done = True
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().minimum())
            self.verticalScrollBar().setValue(self.verticalScrollBar().minimum())

    def fit_to_content(self, *, max_scale: float = 1.0) -> None:
        """Frame all nodes, anchored top-left so the pipeline's start is in view.

        Used after loading a pipeline/example. The graph reads left-to-right from
        the Source node, so we pin the top-left corner to the viewport origin
        rather than centring it.
        """
        rect = self._scene.itemsBoundingRect()
        if rect.isNull() or rect.isEmpty():
            return
        margin = 48.0
        rect = rect.adjusted(-margin, -margin, margin, margin)
        self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
        # Never magnify a small graph past 1:1.
        scale = self.transform().m11()
        if scale > max_scale:
            self.scale(max_scale / scale, max_scale / scale)
        # Nudge scrollbars so the content's top-left sits at the viewport origin.
        top_left = self.mapFromScene(rect.topLeft())
        self.horizontalScrollBar().setValue(
            self.horizontalScrollBar().value() + top_left.x()
        )
        self.verticalScrollBar().setValue(
            self.verticalScrollBar().value() + top_left.y()
        )

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        super().drawBackground(painter, rect)
        self._paint_canvas_grid(painter, rect)
        if not self._scene._nodes:
            self._paint_empty_placeholder(painter, rect)

    def _paint_canvas_grid(self, painter: QPainter, rect: QRectF) -> None:
        step = _CANVAS_GRID_STEP
        left = int(rect.left()) - (int(rect.left()) % step)
        top = int(rect.top()) - (int(rect.top()) % step)
        dot = QColor(58, 68, 84, 72)
        painter.setPen(QPen(dot, 1))
        x = float(left)
        while x <= rect.right():
            y = float(top)
            while y <= rect.bottom():
                painter.drawPoint(int(x), int(y))
                y += step
            x += step

    def _paint_empty_placeholder(self, painter: QPainter, rect: QRectF) -> None:
        painter.save()
        cx = rect.center().x()
        cy = rect.center().y()

        # Arrow pointing left toward the palette
        icon_color = QColor(TEXT_MUTED)
        icon_color.setAlpha(120)
        pen = QPen(icon_color, 2.0)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        aw = 28.0
        ax = cx - 14.0
        ay = cy - 38.0
        painter.drawLine(QPointF(ax + aw, ay), QPointF(ax, ay))
        painter.setPen(Qt.NoPen)
        painter.setBrush(icon_color)
        painter.drawPolygon(QPolygonF([
            QPointF(ax, ay),
            QPointF(ax + 10, ay - 6),
            QPointF(ax + 10, ay + 6),
        ]))

        # Primary label
        font = painter.font()
        font.setPointSize(12)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        label_color = QColor(TEXT_SECONDARY)
        label_color.setAlpha(160)
        painter.setPen(QPen(label_color))
        label_rect = QRectF(cx - 200, cy - 20, 400, 32)
        painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, _CANVAS_EMPTY_HINT)

        # Sub-label
        font.setPointSize(9)
        font.setWeight(QFont.Weight.Normal)
        painter.setFont(font)
        sub_color = QColor(TEXT_MUTED)
        sub_color.setAlpha(120)
        painter.setPen(QPen(sub_color))
        sub_rect = QRectF(cx - 200, cy + 14, 400, 22)
        painter.drawText(sub_rect, Qt.AlignmentFlag.AlignCenter, "or press Ctrl+V to paste")

        painter.restore()

    def dragEnterEvent(self, event):
        if event.mimeData().hasFormat(MIME_NODE_TYPE):
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        if event.mimeData().hasFormat(MIME_NODE_TYPE):
            event.acceptProposedAction()

    def dropEvent(self, event):
        pos = self.mapToScene(event.position().toPoint())
        if event.mimeData().hasFormat(MIME_NODE_TYPE):
            node_type = bytes(event.mimeData().data(MIME_NODE_TYPE)).decode("utf-8")
            self._scene.create_node(node_type, pos)
            event.acceptProposedAction()

    def _edge_at_view_pos(self, view_pos) -> EdgeGraphicsItem | None:
        scene_pos = self.mapToScene(view_pos)
        for item in self._scene.items(scene_pos):
            if isinstance(item, EdgeGraphicsItem):
                return item
        return None

    def mousePressEvent(self, event):
        item = self.itemAt(event.position().toPoint())
        while item is not None:
            if isinstance(item, PortGraphicsItem):
                self._scene.start_connection_drag(
                    item.parent_node, item.port_name, is_input=item.is_input)
                event.accept()
                return
            item = item.parentItem() if hasattr(item, "parentItem") else None

        if event.button() == Qt.LeftButton and self._scene._drag_from is None:
            edge = self._edge_at_view_pos(event.position().toPoint())
            if edge is not None:
                if not (event.modifiers() & Qt.ControlModifier):
                    self._scene.clearSelection()
                edge.setSelected(True)
                event.accept()
                return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._scene._drag_from is not None:
            self._scene.update_connection_drag(self.mapToScene(event.position().toPoint()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._scene._drag_from is not None and event.button() == Qt.LeftButton:
            self._scene.finish_connection_drag(self.mapToScene(event.position().toPoint()))
            event.accept()
            return
        super().mouseReleaseEvent(event)


class NodePalette(QWidget):
    help_requested = Signal(str)

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._search = QLineEdit()
        self._search.setPlaceholderText("Search Modules")
        self._search.setObjectName("PaletteSearch")
        self._search.setClearButtonEnabled(True)
        layout.addWidget(self._search)

        self.modules_list = _PaletteList(PALETTE_SECTIONS, MIME_NODE_TYPE)
        self.modules_list.setObjectName("modulesList")
        layout.addWidget(self.modules_list, stretch=1)

        self._search.textChanged.connect(self.modules_list.apply_filter)

        # Floating help card on hover over a module row or a category header.
        self._help_hover = HelpHoverController(self)
        self._help_hover.connect_help(self.help_requested.emit)
        self.modules_list.itemEntered.connect(self._on_item_hovered)
        self.modules_list.viewport_left.connect(self._help_hover.request_hide)
        self.modules_list.drag_started.connect(self._help_hover.hide_now)

    def _on_item_hovered(self, item: QListWidgetItem) -> None:
        key = item.data(Qt.UserRole)
        if key == _PaletteList._SECTION_MARKER:
            title = item.data(Qt.UserRole + 1)
            topic = category_topic(title) if isinstance(title, str) else None
        elif isinstance(key, str):
            topic = module_topic(key)
        else:
            topic = None
        if topic is not None:
            # Anchor the card to the row's right edge so it floats over the
            # pipeline view next to the item, never covering the palette list.
            rect = self.modules_list.visualItemRect(item)
            anchor = self.modules_list.viewport().mapToGlobal(rect.topRight())
            self._help_hover.request_show(
                topic.topic_id, topic.title, topic.summary, anchor
            )


class _PaletteList(QListWidget):
    _SECTION_MARKER = "__section__"

    viewport_left = Signal()
    drag_started = Signal()

    def __init__(self, sections: list[tuple[str, list[str]]], mime_type: str):
        super().__init__()
        self.setObjectName("modulesList")
        self._mime_type = mime_type
        self._expanded: dict[str, bool] = {title: False for title, _ in sections}
        self._module_items_by_section: dict[str, list[QListWidgetItem]] = {}
        self.setDragEnabled(True)
        self.setMouseTracking(True)
        self.setSpacing(2)
        self.itemClicked.connect(self._on_item_clicked)
        row_size = QSize(0, PALETTE_ROW_HEIGHT)

        for section_title, node_types in sections:
            header = QListWidgetItem(self._section_label(section_title))
            header.setData(Qt.UserRole, self._SECTION_MARKER)
            header.setData(Qt.UserRole + 1, section_title)
            header.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            # No tooltip: the floating help hover card shows this info instead.
            header.setSizeHint(row_size)
            section_icon = palette_section_icon(section_title)
            if section_icon is not None:
                header.setIcon(section_icon)
            font = header.font()
            font.setBold(True)
            header.setFont(font)
            self.addItem(header)

            module_items: list[QListWidgetItem] = []
            for key in node_types:
                item = QListWidgetItem(f"  {NODE_SPECS[key]['title']}")
                item.setData(Qt.UserRole, key)
                # No tooltip: the floating help hover card shows this info instead.
                item.setSizeHint(row_size)
                icon = node_icon(key)
                if icon is not None:
                    item.setIcon(icon)
                self.addItem(item)
                item.setHidden(True)
                module_items.append(item)
            self._module_items_by_section[section_title] = module_items

        for section_title, _node_types in sections:
            self._set_section_expanded(section_title, False)

    def _section_label(self, section_title: str) -> str:
        expanded = self._expanded[section_title]
        arrow = "▾" if expanded else "▸"
        return f"{arrow}  {section_title}"

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        if item.data(Qt.UserRole) != self._SECTION_MARKER:
            return
        section_title = item.data(Qt.UserRole + 1)
        if not isinstance(section_title, str):
            return
        self._set_section_expanded(section_title, not self._expanded[section_title])

    def _set_section_expanded(self, section_title: str, expanded: bool) -> None:
        self._expanded[section_title] = expanded
        for row in range(self.count()):
            list_item = self.item(row)
            if list_item is None:
                continue
            if (
                list_item.data(Qt.UserRole) == self._SECTION_MARKER
                and list_item.data(Qt.UserRole + 1) == section_title
            ):
                list_item.setText(self._section_label(section_title))
                break
        for module_item in self._module_items_by_section.get(section_title, ()):
            module_item.setHidden(not expanded)

    def apply_filter(self, text: str) -> None:
        query = text.strip().lower()
        if not query:
            # Restore normal expand/collapse view.
            for row in range(self.count()):
                item = self.item(row)
                if item is None:
                    continue
                if item.data(Qt.UserRole) == self._SECTION_MARKER:
                    item.setHidden(False)
                else:
                    section = self._section_for_item(item)
                    item.setHidden(not self._expanded.get(section, False))
        else:
            # Show all matching modules flat; hide sections and non-matching modules.
            for row in range(self.count()):
                item = self.item(row)
                if item is None:
                    continue
                if item.data(Qt.UserRole) == self._SECTION_MARKER:
                    # Hide section headers during search.
                    item.setHidden(True)
                else:
                    title = item.text().strip().lower()
                    item.setHidden(query not in title)

    def _section_for_item(self, item: QListWidgetItem) -> str:
        for section_title, items in self._module_items_by_section.items():
            if item in items:
                return section_title
        return ""

    def leaveEvent(self, event):
        self.viewport_left.emit()
        super().leaveEvent(event)

    def startDrag(self, supportedActions):
        item = self.currentItem()
        if item is None:
            return
        payload = item.data(Qt.UserRole)
        if payload is None or payload == self._SECTION_MARKER:
            return
        self.drag_started.emit()
        mime = QMimeData()
        mime.setData(self._mime_type, str(payload).encode("utf-8"))
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.CopyAction)
