"""ForgeStation global color palette and Qt stylesheet."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

# Small UI glyphs generated on first theme apply and referenced by the stylesheet.
# Forward slashes so the paths are valid inside Qt stylesheet url() on Windows.
_ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
CHECK_ICON_PATH = (_ASSETS_DIR / "check.png").as_posix()
SPIN_UP_ICON_PATH = (_ASSETS_DIR / "spin_up.png").as_posix()
SPIN_DOWN_ICON_PATH = (_ASSETS_DIR / "spin_down.png").as_posix()
TREE_ARROW_RIGHT_PATH = (_ASSETS_DIR / "tree_arrow_right.png").as_posix()
TREE_ARROW_DOWN_PATH = (_ASSETS_DIR / "tree_arrow_down.png").as_posix()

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

# ── Layout ───────────────────────────────────────────────────────────────────
LAYOUT_GUTTER = 12
TOOLBAR_BTN_HEIGHT = 30
TOOLBAR_V_MARGIN = 4

# ── Pipeline canvas (QColor for QPainter) ────────────────────────────────────
CANVAS_BG = QColor(28, 34, 48)

KIND_COLORS: dict[str, QColor] = {
    "image": QColor(74, 144, 217),
    "roi_image": QColor(155, 110, 220),
    "norm_rect": QColor(62, 185, 120),
    "roi": QColor(62, 185, 120),
    "score": QColor(232, 145, 58),
    "heatmap": QColor(210, 110, 190),
    "threshold": QColor(130, 138, 152),
    "verdict": QColor(62, 207, 122),
    "blob_list": QColor(168, 120, 220),
    "count": QColor(120, 200, 210),
    "match_list": QColor(210, 168, 88),
    "pose": QColor(232, 120, 160),
    "detection_list": QColor(210, 132, 72),
    "calibration": QColor(120, 180, 150),
    "text_list": QColor(200, 200, 120),
    "label": QColor(120, 200, 168),  # classification class label
    "any": QColor(150, 158, 172),  # wildcard port (Display Output) — neutral grey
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

QToolTip {{
    background-color: {BG_PANEL};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 6px 10px;
    font-size: 9pt;
}}

QCheckBox {{
    spacing: 8px;
    color: {TEXT_PRIMARY};
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border: 1px solid {BORDER};
    border-radius: 4px;
    background: {BG_INPUT};
}}
QCheckBox::indicator:hover {{
    border-color: {ACCENT_BLUE};
}}
QCheckBox::indicator:checked {{
    background: {ACCENT_BLUE};
    border: 1px solid {ACCENT_BLUE};
    image: url("{CHECK_ICON_PATH}");
}}
QCheckBox::indicator:checked:hover {{
    background: {ACCENT_BLUE_HOVER};
    border-color: {ACCENT_BLUE_HOVER};
}}
QCheckBox::indicator:disabled {{
    border-color: {BORDER};
    background: {BG_DARK};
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
/* Reserve room on the right for the up/down buttons so the editable text and its
   selection highlight never run underneath the arrows. */
QSpinBox, QDoubleSpinBox {{
    padding-right: 24px;
}}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border-color: {BORDER_FOCUS};
}}

QComboBox::drop-down {{
    border: none;
    width: 22px;
}}

/* ── Spin box up/down buttons (visible on the dark theme) ────────────────── */
QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 18px;
    border-left: 1px solid {BORDER};
    border-top-right-radius: 6px;
    background: {BG_ELEVATED};
}}
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 18px;
    border-left: 1px solid {BORDER};
    border-bottom-right-radius: 6px;
    background: {BG_ELEVATED};
}}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
    background: {ACCENT_BLUE};
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: url("{SPIN_UP_ICON_PATH}");
    width: 10px;
    height: 10px;
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: url("{SPIN_DOWN_ICON_PATH}");
    width: 10px;
    height: 10px;
}}
QSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:disabled,
QSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:disabled {{
    image: none;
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

QListWidget#modulesList {{
    background-color: transparent;
    border: none;
    border-radius: 0;
    outline: none;
    padding: 4px 4px;
}}

QListWidget#modulesList::item {{
    min-height: 30px;
    padding: 4px 8px;
    border-radius: 5px;
    margin: 1px 0;
}}

QListWidget#modulesList::item:selected {{
    background-color: rgba(74, 144, 217, 0.15);
    color: {TEXT_PRIMARY};
    border-left: 2px solid {ACCENT_BLUE};
    padding-left: 6px;
}}

QListWidget#modulesList::item:hover:!selected {{
    background-color: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
}}

/* Section header rows — slightly elevated background */
QListWidget#modulesList::item[bold="true"] {{
    background-color: {BG_PANEL};
    color: {TEXT_SECONDARY};
    border-radius: 4px;
    margin-top: 3px;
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
    background: transparent;
    width: 10px;
    margin: 0;
}}

QScrollBar::groove:vertical {{
    background: transparent;
}}

QScrollBar::handle:vertical {{
    background: {TEXT_MUTED};
    border-radius: 5px;
    min-height: 24px;
    margin: 2px 1px;
}}

QScrollBar::handle:vertical:hover {{
    background: {ACCENT};
}}

QScrollBar::add-line:vertical,
QScrollBar::sub-line:vertical {{
    height: 0;
    width: 0;
    background: none;
    border: none;
}}

QScrollBar::add-page:vertical,
QScrollBar::sub-page:vertical {{
    background: none;
}}

QScrollBar:horizontal {{
    background: transparent;
    height: 10px;
    margin: 0;
}}

QScrollBar::groove:horizontal {{
    background: transparent;
}}

QScrollBar::handle:horizontal {{
    background: {TEXT_MUTED};
    border-radius: 5px;
    min-width: 24px;
    margin: 1px 2px;
}}

QScrollBar::handle:horizontal:hover {{
    background: {ACCENT};
}}

QScrollBar::add-line:horizontal,
QScrollBar::sub-line:horizontal {{
    width: 0;
    height: 0;
    background: none;
    border: none;
}}

QScrollBar::add-page:horizontal,
QScrollBar::sub-page:horizontal {{
    background: none;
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

QLabel#ResultLabel[emptyState="true"] {{
    color: {TEXT_MUTED};
    font-size: 11pt;
    font-weight: 400;
    border: none;
    background-color: transparent;
}}

QLabel#PaletteHeading {{
    color: {TEXT_SECONDARY};
    font-weight: 700;
    font-size: 8pt;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    padding: 12px 0 8px 0;
    border-bottom: 1px solid {BORDER};
    margin-bottom: 4px;
}}

QLineEdit#PaletteSearch {{
    background: {BG_INPUT};
    border: 1px solid {BORDER};
    border-radius: 6px;
    color: {TEXT_PRIMARY};
    font-size: 9pt;
    padding: 6px 10px;
    margin: 6px 8px;
    min-height: 26px;
    max-height: 26px;
}}
QLineEdit#PaletteSearch:focus {{
    border-color: {BORDER_FOCUS};
    background: {BG_INPUT};
}}
QLineEdit#PaletteSearch::placeholder {{
    color: {TEXT_MUTED};
}}

/* ── Help tab ───────────────────────────────────────────────────────────── */
QTreeWidget#helpTree {{
    background: {BG_DARK};
    border: 1px solid {BORDER};
    border-radius: 6px;
    color: {TEXT_PRIMARY};
    outline: none;
    padding: 4px;
    selection-background-color: {BG_ELEVATED};
    selection-color: {TEXT_PRIMARY};
}}
QTreeWidget#helpTree::item {{
    padding: 4px 6px 4px 2px;
    border-radius: 4px;
    min-height: 20px;
}}
QTreeWidget#helpTree::item:selected {{
    background: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
}}
QTreeWidget#helpTree::item:selected:hover {{
    background: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
}}
QTreeWidget#helpTree::item:hover {{
    background: {BG_ELEVATED};
}}
QTreeWidget#helpTree::branch {{
    background: transparent;
}}
QTreeWidget#helpTree::branch:selected {{
    background: {BG_ELEVATED};
}}
QTreeWidget#helpTree::branch:has-children:!has-siblings:closed,
QTreeWidget#helpTree::branch:closed:has-children:has-siblings {{
    image: url("{TREE_ARROW_RIGHT_PATH}");
}}
QTreeWidget#helpTree::branch:open:has-children:!has-siblings,
QTreeWidget#helpTree::branch:open:has-children:has-siblings {{
    image: url("{TREE_ARROW_DOWN_PATH}");
}}
QTextBrowser#helpContent {{
    background: {BG_MAIN};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 10px 14px;
}}
QLabel#nodeHelpLink {{
    color: {ACCENT_BLUE};
    font-size: 9pt;
    padding: 2px 0 6px 0;
}}

/* ── Live preview toggle ────────────────────────────────────────────────── */
QToolButton#pipelineLiveButton {{
    background: {BG_PANEL};
    border: 1px solid {BORDER};
    border-radius: 6px;
    color: {TEXT_MUTED};
    font-weight: 600;
    padding: 0 10px;
    min-height: 28px;
}}
QToolButton#pipelineLiveButton:hover {{
    border-color: {ACCENT_BLUE};
}}
QToolButton#pipelineLiveButton:checked {{
    color: {SUCCESS};
    border-color: {SUCCESS};
    background: rgba(62, 207, 122, 0.12);
}}

/* ── Verdict banner (result panel) ──────────────────────────────────────── */
QLabel#verdictBanner {{
    font-size: 16pt;
    font-weight: 800;
    letter-spacing: 1px;
    border-radius: 6px;
    padding: 8px 0;
    color: {TEXT_PRIMARY};
}}
QLabel#verdictBanner[verdict="pass"] {{
    background: rgba(62, 207, 122, 0.18);
    border: 1px solid {SUCCESS};
    color: {SUCCESS};
}}
QLabel#verdictBanner[verdict="defect"] {{
    background: rgba(240, 90, 79, 0.18);
    border: 1px solid {ERROR};
    color: {ERROR};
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
    border-bottom: 1px solid {BORDER};
}}

QTabWidget#outputTabs > QTabBar::tab {{
    background: {BG_DARK};
    color: {TEXT_MUTED};
    border: none;
    border-right: 1px solid {BORDER};
    border-bottom: 2px solid transparent;
    padding: 6px 12px;
    margin: 0;
    min-height: 28px;
    font-size: 8pt;
    font-weight: 600;
    letter-spacing: 0.4px;
}}

QTabWidget#outputTabs > QTabBar::tab:selected {{
    background: {BG_INPUT};
    color: {TEXT_PRIMARY};
    border-bottom: 2px solid {ACCENT};
}}

QTabWidget#outputTabs > QTabBar::tab:hover:!selected {{
    background: {BG_PANEL};
    color: {TEXT_MUTED};
}}

QWidget#outputTabActions {{
    background: {BG_DARK};
    border-bottom: 1px solid {BORDER};
    border-left: 1px solid {BORDER};
    min-height: 28px;
}}

QToolButton#outputCopyButton,
QToolButton#outputClearButton {{
    background: transparent;
    color: {TEXT_SECONDARY};
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 4px 10px;
    margin: 0;
    min-height: 20px;
    font-size: 8pt;
}}

QToolButton#outputCopyButton:hover:enabled,
QToolButton#outputClearButton:hover:enabled {{
    background: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    border-color: {BORDER};
}}

QToolButton#outputCopyButton:pressed:enabled,
QToolButton#outputClearButton:pressed:enabled {{
    background: {BG_PANEL};
}}

QToolButton#outputCopyButton:disabled,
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

QWidget#pipelineToolbar {{
    background-color: {BG_DARK};
    border-bottom: 1px solid {BORDER};
    min-height: 46px;
    max-height: 46px;
}}

QWidget#pipelineFileGroup QPushButton {{
    min-width: 92px;
    min-height: {TOOLBAR_BTN_HEIGHT}px;
    max-height: {TOOLBAR_BTN_HEIGHT}px;
    font-size: 9pt;
    font-weight: 500;
    padding: 2px 14px;
    background-color: {BG_PANEL};
    border: 1px solid {BORDER};
    border-radius: 6px;
    color: {TEXT_PRIMARY};
}}

QWidget#pipelineFileGroup QPushButton:hover {{
    background-color: {BG_ELEVATED};
    border-color: {ACCENT_BLUE};
    color: white;
}}

QWidget#pipelineFileGroup QPushButton:pressed {{
    background-color: {BG_INPUT};
    border-color: {ACCENT_BLUE};
}}

QToolButton#pipelineExamplesButton {{
    min-height: {TOOLBAR_BTN_HEIGHT}px;
    max-height: {TOOLBAR_BTN_HEIGHT}px;
    font-size: 9pt;
    font-weight: 500;
    padding: 2px 12px;
    background-color: {BG_PANEL};
    border: 1px solid {BORDER};
    border-radius: 6px;
    color: {TEXT_PRIMARY};
}}
QToolButton#pipelineExamplesButton:hover {{
    background-color: {BG_ELEVATED};
    border-color: {ACCENT_BLUE};
    color: white;
}}
QToolButton#pipelineExamplesButton::menu-indicator {{
    image: none;
    width: 0;
}}

QWidget#pipelineRunGroup {{
    background: transparent;
}}

QLabel#pipelineDelayLabel {{
    color: {TEXT_SECONDARY};
    font-size: 9pt;
    padding: 0;
    margin: 0;
    min-height: {TOOLBAR_BTN_HEIGHT}px;
    max-height: {TOOLBAR_BTN_HEIGHT}px;
    background-color: {BG_DARK};
}}

QWidget#pipelineDelayGroup {{
    background: transparent;
}}

QSpinBox#pipelineRunDelaySpin {{
    min-width: 56px;
    max-width: 90px;
    min-height: {TOOLBAR_BTN_HEIGHT}px;
    max-height: {TOOLBAR_BTN_HEIGHT}px;
    padding: 0 16px 0 6px;
    font-size: 9pt;
    color: {TEXT_PRIMARY};
    background-color: {BG_ELEVATED};
    border: 1px solid {BORDER};
    border-radius: 6px;
}}

QSpinBox#pipelineRunDelaySpin:focus {{
    border-color: {BORDER_FOCUS};
    background-color: {BG_ELEVATED};
}}

QSpinBox#pipelineRunDelaySpin QLineEdit#pipelineRunDelayEdit {{
    background: transparent;
    color: {TEXT_PRIMARY};
    border: none;
    padding: 0;
    margin: 0;
    selection-background-color: {ACCENT_BLUE};
}}

QSpinBox#pipelineRunDelaySpin::up-button,
QSpinBox#pipelineRunDelaySpin::down-button {{
    width: 12px;
    border: none;
    background: transparent;
}}

QSpinBox#pipelineRunDelaySpin::up-button:hover,
QSpinBox#pipelineRunDelaySpin::down-button:hover {{
    background: {BG_PANEL};
}}

QFrame#pipelineToolbarSeparator {{
    color: {BORDER};
    max-width: 1px;
    margin: 4px 8px;
}}

QToolButton#pipelineUndoButton,
QToolButton#pipelineRedoButton {{
    border-radius: 6px;
    padding: 4px;
    min-width: {TOOLBAR_BTN_HEIGHT}px;
    min-height: {TOOLBAR_BTN_HEIGHT}px;
    max-height: {TOOLBAR_BTN_HEIGHT}px;
    background-color: transparent;
    border: 1px solid transparent;
}}

QToolButton#pipelineUndoButton:enabled,
QToolButton#pipelineRedoButton:enabled {{
    background-color: {BG_PANEL};
    border-color: {BORDER};
}}

QToolButton#pipelineUndoButton:hover:enabled,
QToolButton#pipelineRedoButton:hover:enabled {{
    background-color: {BG_ELEVATED};
    border-color: {ACCENT_BLUE};
}}

QToolButton#pipelineUndoButton:pressed:enabled,
QToolButton#pipelineRedoButton:pressed:enabled {{
    background-color: {BG_INPUT};
}}

QToolButton#pipelineUndoButton:disabled,
QToolButton#pipelineRedoButton:disabled {{
    background-color: transparent;
    border-color: transparent;
    opacity: 0.4;
}}

QToolButton#pipelineRunButton,
QToolButton#pipelineAutoRunButton {{
    border-radius: 6px;
    padding: 4px;
    min-width: {TOOLBAR_BTN_HEIGHT}px;
    min-height: {TOOLBAR_BTN_HEIGHT}px;
    max-height: {TOOLBAR_BTN_HEIGHT}px;
}}

QToolButton#pipelineRunButton {{
    background-color: {ACCENT};
    border: 1px solid {ACCENT_PRESSED};
}}

QToolButton#pipelineRunButton:hover:enabled {{
    background-color: {ACCENT_HOVER};
    border-color: {ACCENT_HOVER};
}}

QToolButton#pipelineAutoRunButton {{
    background-color: {BG_PANEL};
    border: 1px solid {BORDER};
}}

QToolButton#pipelineAutoRunButton:hover:enabled {{
    background-color: {BG_ELEVATED};
    border-color: {ACCENT_BLUE};
}}

QToolButton#pipelineRunButton[stopMode="true"],
QToolButton#pipelineAutoRunButton[stopMode="true"] {{
    background-color: rgba(240, 90, 79, 0.14);
    border-color: {ERROR};
}}

QToolButton#pipelineRunButton[stopMode="true"]:hover:enabled,
QToolButton#pipelineAutoRunButton[stopMode="true"]:hover:enabled {{
    background-color: rgba(240, 90, 79, 0.24);
}}

QWidget#palettePanel {{
    background-color: {BG_DARK};
    border-right: 1px solid {BORDER};
    border-top: 1px solid {BORDER};
    min-width: 200px;
}}

QWidget#resultPanel {{
    background-color: {BG_DARK};
    border-left: 1px solid {BORDER};
    border-top: 1px solid {BORDER};
    min-width: 220px;
}}

QWidget#canvasColumn {{
    background-color: {BG_MAIN};
    border-top: 1px solid {BORDER};
}}

QSplitter::handle:horizontal {{
    background: {BORDER};
    width: 1px;
    margin: 0;
}}

QSplitter::handle:vertical {{
    background: {BORDER};
    height: 1px;
    margin: 0;
}}

QProgressBar#pipelineProgress {{
    background: {BG_INPUT};
    border: 1px solid {BORDER};
    border-radius: 4px;
    text-align: center;
    color: {TEXT_PRIMARY};
    max-height: 8px;
    min-height: 8px;
}}

QProgressBar#pipelineProgress::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 {ACCENT}, stop:1 {ACCENT_HOVER});
    border-radius: 3px;
}}
"""


def _draw_glyph_icon(path: Path, points, *, color: str, size: int = 28, width: float = 3.0) -> None:
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QPainter, QPen, QPixmap

    path.parent.mkdir(parents=True, exist_ok=True)
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color), width)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.drawPolyline([QPointF(size * x, size * y) for x, y in points])
    painter.end()
    pixmap.save(str(path))


def _ensure_ui_icons() -> None:
    """Render small glyphs used by the stylesheet (checkbox tick, spinbox arrows)."""
    if not Path(CHECK_ICON_PATH).is_file():
        _draw_glyph_icon(
            Path(CHECK_ICON_PATH),
            [(0.24, 0.52), (0.42, 0.70), (0.76, 0.30)],
            color="#ffffff",
        )
    # Up / down chevrons for spinbox buttons.
    if not Path(SPIN_UP_ICON_PATH).is_file():
        _draw_glyph_icon(
            Path(SPIN_UP_ICON_PATH),
            [(0.26, 0.62), (0.50, 0.38), (0.74, 0.62)],
            color=TEXT_PRIMARY, width=2.6,
        )
    if not Path(SPIN_DOWN_ICON_PATH).is_file():
        _draw_glyph_icon(
            Path(SPIN_DOWN_ICON_PATH),
            [(0.26, 0.38), (0.50, 0.62), (0.74, 0.38)],
            color=TEXT_PRIMARY, width=2.6,
        )
    # Tree branch expand / collapse arrows.
    if not Path(TREE_ARROW_RIGHT_PATH).is_file():
        _draw_glyph_icon(
            Path(TREE_ARROW_RIGHT_PATH),
            [(0.30, 0.22), (0.68, 0.50), (0.30, 0.78)],
            color=TEXT_SECONDARY, size=16, width=2.0,
        )
    if not Path(TREE_ARROW_DOWN_PATH).is_file():
        _draw_glyph_icon(
            Path(TREE_ARROW_DOWN_PATH),
            [(0.22, 0.30), (0.50, 0.68), (0.78, 0.30)],
            color=TEXT_SECONDARY, size=16, width=2.0,
        )


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    _ensure_ui_icons()
    app.setStyleSheet(_stylesheet())
