"""ForgeStation global color palette and Qt stylesheet."""

from __future__ import annotations

from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

# ── Base palette ─────────────────────────────────────────────────────────────
BG_DARK = "#161a22"
BG_MAIN = "#1c2230"
BG_PANEL = "#242b38"
BG_ELEVATED = "#2d3544"
BG_INPUT = "#1a2030"

TEXT_PRIMARY = "#e8ecf2"
TEXT_SECONDARY = "#9aa5b5"
TEXT_MUTED = "#6b7788"

BORDER = "#3a4455"
BORDER_FOCUS = "#4a90d9"

ACCENT = "#e8913a"
ACCENT_HOVER = "#f0a04e"
ACCENT_PRESSED = "#c97a28"
ACCENT_BLUE = "#4a90d9"
ACCENT_BLUE_HOVER = "#5ba0e8"

SUCCESS = "#3ecf7a"
WARNING = "#f0b429"
ERROR = "#f05a4f"

# ── Pipeline canvas (QColor for QPainter) ────────────────────────────────────
CANVAS_BG = QColor(28, 34, 48)

KIND_COLORS: dict[str, QColor] = {
    "image": QColor(74, 144, 217),
    "roi_image": QColor(155, 110, 220),
    "norm_rect": QColor(62, 185, 120),
    "score": QColor(232, 145, 58),
    "heatmap": QColor(210, 110, 190),
    "threshold": QColor(130, 138, 152),
    "verdict": QColor(62, 207, 122),
    "blob_list": QColor(168, 120, 220),
    "count": QColor(120, 200, 210),
    "match_list": QColor(210, 168, 88),
    "pose": QColor(232, 120, 160),
    "detection_list": QColor(210, 132, 72),
}

NODE_BODY = QColor(45, 53, 68)
NODE_TITLE_BG = QColor(30, 58, 90)
NODE_TITLE_TEXT = QColor(240, 244, 250)
NODE_SUMMARY = QColor(184, 192, 204)
NODE_PORT_LABEL = QColor(154, 164, 178)
NODE_PLAY = QColor(232, 145, 58)

NODE_BORDER_IDLE = QColor(58, 68, 84)
NODE_BORDER_RUNNING = QColor(240, 180, 41)
NODE_BORDER_DONE = QColor(62, 207, 122)
NODE_BORDER_FAILED = QColor(240, 90, 79)
NODE_BORDER_SKIPPED = QColor(106, 116, 132)
NODE_BORDER_SELECTED = QColor(74, 144, 217)

EDGE_COLOR = QColor(90, 102, 122)
EDGE_DRAG_COLOR = QColor(120, 132, 152)

# ── Image viewer ─────────────────────────────────────────────────────────────
VIEWER_BG = QColor(22, 26, 34)
VIEWER_PLACEHOLDER = QColor(154, 164, 178)
VIEWER_ROI = QColor(62, 207, 122)
VIEWER_ROI_SELECTED = QColor(74, 144, 217)
VIEWER_DRAG = QColor(232, 145, 58)
VIEWER_ZOOM_TEXT = QColor(184, 192, 204)


def kind_color(kind: str) -> QColor:
    return KIND_COLORS.get(kind, QColor(130, 138, 152))


def _stylesheet() -> str:
    return f"""
QMainWindow, QWidget {{
    background-color: {BG_MAIN};
    color: {TEXT_PRIMARY};
    font-family: "Segoe UI", "SF Pro Text", sans-serif;
    font-size: 10pt;
}}

QTabWidget::pane {{
    border: 1px solid {BORDER};
    background: {BG_MAIN};
    border-radius: 4px;
    top: -1px;
}}

QTabBar::tab {{
    background: {BG_PANEL};
    color: {TEXT_SECONDARY};
    border: 1px solid {BORDER};
    border-bottom: none;
    padding: 8px 20px;
    margin-right: 2px;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
}}

QTabBar::tab:selected {{
    background: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    border-bottom: 2px solid {ACCENT};
}}

QTabBar::tab:hover:!selected {{
    background: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
}}

QStatusBar {{
    background: {BG_DARK};
    color: {TEXT_SECONDARY};
    border-top: 1px solid {BORDER};
}}

QPushButton {{
    background-color: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 6px 14px;
    min-height: 22px;
}}

QPushButton:hover {{
    background-color: {BG_PANEL};
    border-color: {ACCENT_BLUE};
}}

QPushButton:pressed {{
    background-color: {BG_INPUT};
}}

QPushButton:disabled {{
    color: {TEXT_MUTED};
    background-color: {BG_PANEL};
}}

QToolButton {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 4px 8px;
    color: {TEXT_PRIMARY};
}}

QToolButton:hover {{
    background: {BG_ELEVATED};
    border-color: {BORDER};
}}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: {BG_INPUT};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 4px 8px;
    selection-background-color: {ACCENT_BLUE};
}}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border-color: {BORDER_FOCUS};
}}

QComboBox::drop-down {{
    border: none;
    width: 22px;
}}

QComboBox QAbstractItemView {{
    background: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER};
    selection-background-color: {ACCENT_BLUE};
}}

QTableView, QTableWidget {{
    background-color: {BG_PANEL};
    alternate-background-color: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    gridline-color: {BORDER};
    border: 1px solid {BORDER};
    border-radius: 4px;
    selection-background-color: {ACCENT_BLUE};
    selection-color: white;
}}

QHeaderView::section {{
    background-color: {BG_DARK};
    color: {TEXT_SECONDARY};
    border: none;
    border-right: 1px solid {BORDER};
    border-bottom: 1px solid {BORDER};
    padding: 6px 8px;
    font-weight: 600;
}}

QListWidget {{
    background-color: {BG_PANEL};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER};
    border-radius: 4px;
    outline: none;
}}

QListWidget::item {{
    padding: 6px 10px;
    border-radius: 3px;
}}

QListWidget::item:selected {{
    background-color: {ACCENT_BLUE};
    color: white;
}}

QListWidget::item:hover:!selected {{
    background-color: {BG_ELEVATED};
}}

QPlainTextEdit {{
    background-color: {BG_INPUT};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 4px;
    selection-background-color: {ACCENT_BLUE};
}}

QSplitter::handle {{
    background: {BORDER};
}}

QProgressBar {{
    background: {BG_INPUT};
    border: 1px solid {BORDER};
    border-radius: 4px;
    text-align: center;
    color: {TEXT_PRIMARY};
}}

QProgressBar::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 {ACCENT}, stop:1 {ACCENT_HOVER});
    border-radius: 3px;
}}

QGroupBox {{
    color: {TEXT_SECONDARY};
    border: 1px solid {BORDER};
    border-radius: 4px;
    margin-top: 10px;
    padding-top: 8px;
    font-weight: 600;
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}}

QScrollBar:vertical {{
    background: {BG_PANEL};
    width: 10px;
    margin: 0;
}}

QScrollBar::handle:vertical {{
    background: {BORDER};
    border-radius: 4px;
    min-height: 24px;
}}

QScrollBar::handle:vertical:hover {{
    background: {TEXT_MUTED};
}}

QScrollBar:horizontal {{
    background: {BG_PANEL};
    height: 10px;
}}

QScrollBar::handle:horizontal {{
    background: {BORDER};
    border-radius: 4px;
    min-width: 24px;
}}

QMenu {{
    background: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER};
    padding: 4px;
}}

QMenu::item:selected {{
    background: {ACCENT_BLUE};
}}

QDialog {{
    background: {BG_MAIN};
}}

QDialogButtonBox QPushButton[text="OK"],
QDialogButtonBox QPushButton[text="&OK"] {{
    background-color: {ACCENT};
    border-color: {ACCENT_PRESSED};
    color: white;
    font-weight: 600;
}}

QDialogButtonBox QPushButton[text="OK"]:hover,
QDialogButtonBox QPushButton[text="&OK"]:hover {{
    background-color: {ACCENT_HOVER};
}}

QLabel#ResultLabel {{
    background-color: {BG_DARK};
    color: {TEXT_SECONDARY};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 8px;
}}

QLabel#PaletteHeading {{
    color: {TEXT_SECONDARY};
    font-weight: 600;
    font-size: 9pt;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    padding: 4px 2px;
}}

QWidget#outputPanel {{
    background-color: {BG_DARK};
    border-top: 1px solid {BORDER};
}}

QTabWidget#outputTabs::pane {{
    border: none;
    border-top: 1px solid {BORDER};
    background: {BG_INPUT};
    top: 0px;
    margin: 0;
    padding: 0;
}}

QTabWidget#outputTabs > QTabBar {{
    background: {BG_DARK};
}}

QTabWidget#outputTabs > QTabBar::tab {{
    background: {BG_DARK};
    color: {TEXT_SECONDARY};
    border: none;
    border-right: 1px solid {BORDER};
    border-bottom: 1px solid {BORDER};
    padding: 6px 18px;
    margin: 0;
    min-height: 28px;
    font-size: 9pt;
}}

QTabWidget#outputTabs > QTabBar::tab:selected {{
    background: {BG_INPUT};
    color: {TEXT_PRIMARY};
    border-bottom: 2px solid {ACCENT};
}}

QTabWidget#outputTabs > QTabBar::tab:hover:!selected {{
    background: {BG_PANEL};
    color: {TEXT_PRIMARY};
}}

QWidget#outputTabActions {{
    background: {BG_DARK};
    border-bottom: 1px solid {BORDER};
}}

QFrame#outputActionSeparator {{
    color: {BORDER};
    max-width: 1px;
    margin: 6px 8px 6px 4px;
}}

QToolButton#outputClearButton {{
    background: transparent;
    color: {TEXT_SECONDARY};
    border: none;
    border-radius: 3px;
    padding: 5px 12px;
    margin: 2px 6px 2px 0;
    font-size: 9pt;
}}

QToolButton#outputClearButton:hover:enabled {{
    background: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
}}

QToolButton#outputClearButton:pressed:enabled {{
    background: {BG_PANEL};
}}

QToolButton#outputClearButton:disabled {{
    color: {TEXT_MUTED};
}}

QPlainTextEdit#outputEditor {{
    background-color: {BG_INPUT};
    color: {TEXT_PRIMARY};
    border: none;
    padding: 8px 10px;
    selection-background-color: {ACCENT_BLUE};
}}
"""


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    app.setStyleSheet(_stylesheet())
