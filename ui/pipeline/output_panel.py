"""Tabbed output panel for pipeline errors, warnings, logs, and output."""

from __future__ import annotations

import logging

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QTextCursor
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QPlainTextEdit,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

_TAB_ERRORS = 0
_TAB_WARNINGS = 1
_TAB_LOGS = 2
_TAB_OUTPUT = 3
_TAB_NAMES = ("Errors", "Warnings", "Logs", "Output")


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

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("outputPanel")
        self._counts = [0, 0, 0, 0]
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
            self._tabs.addTab(editor, name)

        actions = QWidget()
        actions.setObjectName("outputTabActions")
        actions_layout = QHBoxLayout(actions)
        actions_layout.setContentsMargins(0, 0, 0, 0)
        actions_layout.setSpacing(0)

        separator = QFrame()
        separator.setObjectName("outputActionSeparator")
        separator.setFrameShape(QFrame.Shape.VLine)
        separator.setFrameShadow(QFrame.Shadow.Plain)
        actions_layout.addWidget(separator)

        self._btn_clear = QToolButton()
        self._btn_clear.setObjectName("outputClearButton")
        self._btn_clear.setText("Clear")
        self._btn_clear.setToolTip("Clear messages in the active tab")
        self._btn_clear.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_clear.setEnabled(False)
        actions_layout.addWidget(self._btn_clear)

        self._tabs.setCornerWidget(actions, Qt.Corner.TopRightCorner)
        layout.addWidget(self._tabs, stretch=1)

        self._btn_clear.clicked.connect(self._clear_active_tab)
        self._tabs.currentChanged.connect(lambda _index: self._refresh_clear_enabled())
        self._append_error.connect(self._do_append_error)
        self._append_warning.connect(self._do_append_warning)
        self._append_log.connect(self._do_append_log)
        self._append_output.connect(self._do_append_output)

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

    def attach_log_handler(
        self,
        logger_name: str = "forgestation",
        *,
        level: int = logging.INFO,
    ) -> logging.Handler:
        """Route Python logging records into the panel tabs (thread-safe)."""
        handler = _PanelLogHandler(self)
        handler.setLevel(level)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s"))
        logging.getLogger(logger_name).addHandler(handler)
        return handler

    def _clear_active_tab(self) -> None:
        index = self._tabs.currentIndex()
        if index < 0:
            return
        self._editors[index].clear()
        self._editors[index].setPlaceholderText("No messages yet.")
        self._counts[index] = 0
        self._refresh_tab_titles()
        self._refresh_clear_enabled()

    def _refresh_clear_enabled(self) -> None:
        index = self._tabs.currentIndex()
        if index < 0:
            self._btn_clear.setEnabled(False)
            return
        self._btn_clear.setEnabled(bool(self._editors[index].toPlainText()))

    def _do_append_error(self, message: str) -> None:
        self._append_to_tab(_TAB_ERRORS, message, focus=True)

    def _do_append_warning(self, message: str) -> None:
        self._append_to_tab(_TAB_WARNINGS, message, focus=True)

    def _do_append_log(self, message: str) -> None:
        self._append_to_tab(_TAB_LOGS, message, focus=False)

    def _do_append_output(self, message: str) -> None:
        self._append_to_tab(_TAB_OUTPUT, message, focus=True)

    def _append_to_tab(self, index: int, message: str, *, focus: bool) -> None:
        editor = self._editors[index]
        editor.setPlaceholderText("")
        cursor = editor.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if editor.document().blockCount() > 1 or editor.toPlainText():
            cursor.insertText("\n")
        cursor.insertText(message)
        editor.setTextCursor(cursor)
        editor.ensureCursorVisible()
        self._counts[index] += 1
        self._refresh_tab_titles()
        self._refresh_clear_enabled()
        if focus:
            self._tabs.setCurrentIndex(index)

    def _refresh_tab_titles(self) -> None:
        for index, base_name in enumerate(_TAB_NAMES):
            count = self._counts[index]
            title = f"{base_name} ({count})" if count else base_name
            self._tabs.setTabText(index, title)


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
