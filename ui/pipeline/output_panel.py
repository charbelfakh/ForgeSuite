"""Tabbed output panel for pipeline errors, warnings, logs, and output."""

from __future__ import annotations

import logging
import re
from datetime import datetime

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QPlainTextEdit,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ui.pipeline.collapsible_panel import _ArrowButton
from ui.theme import ERROR, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, WARNING

_TAB_ERRORS = 0
_TAB_WARNINGS = 1
_TAB_LOGS = 2
_TAB_OUTPUT = 3
_TAB_DEBUG = 4
_TAB_NAMES = ("Errors", "Warnings", "Logs", "Output", "Debug")
_LOG_SOURCE = "[forgestation]"
_TAB_LEVELS = ("ERROR", "WARNING", "INFO", "OUTPUT", "DEBUG")

_LOG_LINE_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(?:,\d{3})?\s+"
    r"(INFO|WARNING|ERROR|DEBUG|CRITICAL|OUTPUT)\s+(\[[^\]]+\])\s+(.*)$",
    re.IGNORECASE,
)

_LOG_TIMESTAMP_MS_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d{3}(\s+)",
)

_COLOR_DIM = QColor(TEXT_MUTED)
_COLOR_INFO = QColor(TEXT_SECONDARY)
_COLOR_WARNING = QColor(WARNING)
_COLOR_ERROR = QColor(ERROR)
_COLOR_BODY = QColor(TEXT_PRIMARY)


class _OutputEditor(QPlainTextEdit):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("outputEditor")
        self.setReadOnly(True)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        font = QFont("Cascadia Mono")
        if not font.exactMatch():
            font = QFont("Consolas")
        if not font.exactMatch():
            font = QFont("Courier New")
        font.setPointSize(9)
        self.setFont(font)
        self.setPlaceholderText("No messages yet.")


class PipelineOutputPanel(QWidget):
    """Errors, warnings, logs, and output tabs below the pipeline canvas."""

    _append_error = Signal(str)
    _append_warning = Signal(str)
    _append_log = Signal(str)
    _append_output = Signal(str)
    _append_debug = Signal(str)

    #: Emitted when the user clicks the in-row collapse toggle.
    collapse_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("outputPanel")
        self._counts = [0, 0, 0, 0, 0]
        self._editors: list[_OutputEditor] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._tabs = QTabWidget()
        self._tabs.setObjectName("outputTabs")
        self._tabs.setDocumentMode(True)
        for name in _TAB_NAMES:
            editor = _OutputEditor()
            self._editors.append(editor)
            self._tabs.addTab(editor, name.upper())

        tab_bar = self._tabs.tabBar()
        tab_bar.setElideMode(Qt.TextElideMode.ElideNone)
        tab_bar.setExpanding(False)
        tab_bar.setUsesScrollButtons(True)

        actions = QWidget()
        actions.setObjectName("outputTabActions")
        actions.setMinimumHeight(28)
        actions_layout = QHBoxLayout(actions)
        actions_layout.setContentsMargins(6, 4, 8, 4)
        actions_layout.setSpacing(6)
        actions_layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        self._btn_copy = QToolButton()
        self._btn_copy.setObjectName("outputCopyButton")
        self._btn_copy.setText("Copy")
        self._btn_copy.setToolTip("Copy all text from the active tab")
        self._btn_copy.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_copy.setEnabled(False)

        self._btn_clear = QToolButton()
        self._btn_clear.setObjectName("outputClearButton")
        self._btn_clear.setText("Clear")
        self._btn_clear.setToolTip("Clear messages in the active tab")
        self._btn_clear.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_clear.setEnabled(False)

        self._btn_collapse = _ArrowButton()
        self._btn_collapse.setObjectName("outputCollapseButton")
        self._btn_collapse.setArrowType(Qt.DownArrow)
        self._btn_collapse.setAutoRaise(True)
        self._btn_collapse.setFixedSize(QSize(22, 22))
        self._btn_collapse.setToolTip("Collapse panel")
        self._btn_collapse.setCursor(Qt.CursorShape.PointingHandCursor)

        actions_layout.addWidget(self._btn_copy)
        actions_layout.addWidget(self._btn_clear)
        actions_layout.addWidget(self._btn_collapse)

        self._tabs.setCornerWidget(actions, Qt.Corner.TopRightCorner)
        layout.addWidget(self._tabs, stretch=1)

        self._btn_copy.clicked.connect(self._copy_active_tab)
        self._btn_clear.clicked.connect(self._clear_active_tab)
        self._btn_collapse.clicked.connect(self.collapse_requested)
        self._tabs.currentChanged.connect(lambda _index: self._refresh_action_buttons())
        self._append_error.connect(self._do_append_error)
        self._append_warning.connect(self._do_append_warning)
        self._append_log.connect(self._do_append_log)
        self._append_output.connect(self._do_append_output)
        self._append_debug.connect(self._do_append_debug)

        self.setMinimumHeight(120)

    def append_error(self, message: str) -> None:
        text = message.strip()
        if text:
            self._append_error.emit(text)

    def append_warning(self, message: str) -> None:
        text = message.strip()
        if text:
            self._append_warning.emit(text)

    def append_log(self, message: str) -> None:
        text = message.strip()
        if text:
            self._append_log.emit(text)

    def append_output(self, message: str) -> None:
        text = message.strip()
        if text:
            self._append_output.emit(text)

    def append_debug(self, message: str) -> None:
        text = message.rstrip()
        if text:
            self._append_debug.emit(text)

    def attach_log_handler(
        self,
        logger_name: str = "forgestation",
        *,
        level: int = logging.INFO,
    ) -> logging.Handler:
        """Route Python logging records into the panel tabs (thread-safe)."""
        handler = _PanelLogHandler(self)
        handler.setLevel(level)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)s [%(name)s] %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logging.getLogger(logger_name).addHandler(handler)
        return handler

    def _copy_active_tab(self) -> None:
        index = self._tabs.currentIndex()
        if index < 0:
            return
        QApplication.clipboard().setText(self._editors[index].toPlainText())

    def _clear_active_tab(self) -> None:
        index = self._tabs.currentIndex()
        if index < 0:
            return
        self._editors[index].clear()
        self._editors[index].setPlaceholderText("No messages yet.")
        self._counts[index] = 0
        self._refresh_tab_titles()
        self._refresh_action_buttons()

    def _refresh_action_buttons(self) -> None:
        index = self._tabs.currentIndex()
        if index < 0:
            self._btn_copy.setEnabled(False)
            self._btn_clear.setEnabled(False)
            return
        has_text = bool(self._editors[index].toPlainText())
        self._btn_copy.setEnabled(has_text)
        self._btn_clear.setEnabled(has_text)

    def _do_append_error(self, message: str) -> None:
        self._append_to_tab(_TAB_ERRORS, message, focus=True)

    def _do_append_warning(self, message: str) -> None:
        self._append_to_tab(_TAB_WARNINGS, message, focus=True)

    def _do_append_log(self, message: str) -> None:
        self._append_to_tab(_TAB_LOGS, message, focus=False)

    def _do_append_output(self, message: str) -> None:
        self._append_to_tab(_TAB_OUTPUT, message, focus=True)

    def _do_append_debug(self, message: str) -> None:
        self._append_to_tab(_TAB_DEBUG, message, focus=True)

    def _append_to_tab(self, index: int, message: str, *, focus: bool) -> None:
        editor = self._editors[index]
        editor.setPlaceholderText("")
        prepared = self._prepare_tab_message(message, index)
        self._insert_styled_message(editor, prepared, index)
        self._counts[index] += 1
        self._refresh_tab_titles()
        self._refresh_action_buttons()
        if focus:
            self._tabs.setCurrentIndex(index)

    def _insert_styled_message(
        self,
        editor: _OutputEditor,
        message: str,
        tab_index: int,
    ) -> None:
        cursor = editor.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if editor.document().blockCount() > 1 or editor.toPlainText():
            cursor.insertText("\n")

        level = self._infer_line_level(message, tab_index)
        for text, role in self._line_segments(message, level):
            fmt = QTextCharFormat()
            color = {
                "dim": _COLOR_DIM,
                "info": _COLOR_INFO,
                "warning": _COLOR_WARNING,
                "error": _COLOR_ERROR,
                "body": _COLOR_BODY,
            }.get(role, _COLOR_BODY)
            fmt.setForeground(color)
            cursor.insertText(text, fmt)

        editor.setTextCursor(cursor)
        editor.ensureCursorVisible()
        scroll_bar = editor.verticalScrollBar()
        if scroll_bar is not None:
            scroll_bar.setValue(scroll_bar.maximum())

    @staticmethod
    def _strip_timestamp_ms(message: str) -> str:
        return _LOG_TIMESTAMP_MS_RE.sub(r"\1\2", message)

    @classmethod
    def _prepare_tab_message(cls, message: str, tab_index: int) -> str:
        normalized = cls._strip_timestamp_ms(message.strip())
        if _LOG_LINE_RE.match(normalized):
            return normalized
        level = _TAB_LEVELS[tab_index]
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return f"{timestamp} {level} {_LOG_SOURCE} {normalized}"

    @staticmethod
    def _infer_line_level(message: str, tab_index: int) -> str:
        if tab_index == _TAB_ERRORS:
            return "error"
        if tab_index == _TAB_WARNINGS:
            return "warning"
        upper = message.upper()
        padded = f" {upper} "
        if " ERROR " in padded or upper.startswith("ERROR "):
            return "error"
        if " WARNING " in padded or upper.startswith("WARNING "):
            return "warning"
        return "info"

    @staticmethod
    def _line_segments(message: str, level: str) -> list[tuple[str, str]]:
        match = _LOG_LINE_RE.match(message)
        if match:
            timestamp, level_word, source, body = match.groups()
            level_role = level_word.lower()
            if level_role == "output":
                level_role = "info"
            elif level_role not in {"error", "warning", "info"}:
                level_role = "info"
            body_role = level if level in {"error", "warning"} else "body"
            return [
                (f"{timestamp} ", "dim"),
                (f"{level_word} ", level_role),
                (f"{source} ", "dim"),
                (body, body_role),
            ]

        if level == "error":
            return [(message, "error")]
        if level == "warning":
            return [(message, "warning")]
        return [(message, "body")]

    @staticmethod
    def _tab_title(base_name: str, count: int) -> str:
        title = base_name.upper()
        if count <= 0:
            return title
        return f"{title} ({count})"

    def _refresh_tab_titles(self) -> None:
        for index, base_name in enumerate(_TAB_NAMES):
            self._tabs.setTabText(index, self._tab_title(base_name, self._counts[index]))


class _PanelLogHandler(logging.Handler):
    def __init__(self, panel: PipelineOutputPanel):
        super().__init__()
        self._panel = panel

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = self.format(record)
            if record.levelno >= logging.ERROR:
                self._panel.append_error(message)
            elif record.levelno >= logging.WARNING:
                self._panel.append_warning(message)
            else:
                self._panel.append_log(message)
        except Exception:
            self.handleError(record)
