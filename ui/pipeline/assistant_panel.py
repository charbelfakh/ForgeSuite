"""Docked Claude assistant panel (View — PySide6 widgets only).

UI only: it renders the transcript, takes input, and forwards to the injected
:class:`AssistantViewModel` via constructor injection + Qt signals. No business
logic, no model/tool construction here.
"""

from __future__ import annotations

import logging
import webbrowser

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPalette, QTextCursor
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ui.theme import (
    ACCENT,
    ACCENT_BLUE,
    ACCENT_BLUE_HOVER,
    BORDER,
    TEXT_MUTED,
    TEXT_PRIMARY,
)

# Transcript speaker colors: user in blue, ForgeAssist in the brand accent so the
# two are easy to tell apart at a glance.
_USER_COLOR = ACCENT_BLUE
_ASSISTANT_COLOR = ACCENT
from ui.viewmodels.assistant_vm import AssistantViewModel

LOG = logging.getLogger("forgestation")

# Reserved strip at the bottom of the prompt box for the overlaid action button.
_INPUT_BUTTON_STRIP = 44

# Dropdown selection: a very light blue band with dark text (see
# _ComboPopupDelegate for why this can't be done in the stylesheet).
_COMBO_SEL_BG = QColor("#dcebfb")
_COMBO_SEL_TEXT = QColor("#161a22")


class _ComboPopupDelegate(QStyledItemDelegate):
    """Recolor a combo dropdown's selected/hovered row.

    The global theme (`QComboBox QAbstractItemView` in ui/theme.py) paints combo
    popups with a bright ACCENT_BLUE selection band, and in this Qt build that
    rule can't be overridden for the popup by a widget/view stylesheet or the
    view palette — the popup is a separate top-level window whose QSS is matched
    by type-path only, so object-name/id-scoped rules never win. Adjusting the
    per-item style option is the one mechanism that both works and stays scoped
    to the combos this delegate is installed on: the selected row becomes a pale
    blue with dark text instead of drowning the label in saturated blue.
    """

    def initStyleOption(self, option, index):  # noqa: N802 - Qt override
        super().initStyleOption(option, index)
        if option.state & QStyle.StateFlag.State_Selected:
            option.palette.setColor(QPalette.ColorRole.Highlight, _COMBO_SEL_BG)
            option.palette.setColor(
                QPalette.ColorRole.HighlightedText, _COMBO_SEL_TEXT
            )


class _PromptEdit(QPlainTextEdit):
    """Prompt box that hosts an overlaid action button, ChatGPT/Cursor style.

    Pure View widget: it keeps a child overlay pinned to the bottom-right and
    emits :attr:`submitted` on Enter (Shift+Enter inserts a newline).
    """

    submitted = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._overlay: QWidget | None = None
        # Keep typed text clear of the button strip.
        self.setViewportMargins(0, 0, 0, _INPUT_BUTTON_STRIP)
        # The scrollbar appears once text overflows; re-pin the button when it
        # does so it never ends up tucked under the bar.
        self.verticalScrollBar().rangeChanged.connect(lambda *_: self._reposition())

    def set_overlay(self, widget: QWidget) -> None:
        self._overlay = widget
        widget.raise_()
        self._reposition()

    def reposition_overlay(self) -> None:
        self._reposition()

    def _reposition(self) -> None:
        if self._overlay is None:
            return
        self._overlay.adjustSize()
        margin = 8
        # Keep clear of the vertical scrollbar so the button never sits under it.
        bar = self.verticalScrollBar()
        bar_width = bar.width() if bar.isVisible() else 0
        self._overlay.move(
            self.width() - self._overlay.width() - margin - bar_width,
            self.height() - self._overlay.height() - margin,
        )

    def resizeEvent(self, event):  # noqa: N802 - Qt override
        super().resizeEvent(event)
        self._reposition()

    def keyPressEvent(self, event):  # noqa: N802 - Qt override
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and not (
            event.modifiers() & Qt.ShiftModifier
        ):
            self.submitted.emit()
            return
        super().keyPressEvent(event)


class AssistantPanel(QWidget):
    """Chat panel that drives the pipeline canvas through an AssistantViewModel."""

    # Emitted when the user clicks the dock/undock toggle; the host window owns
    # the actual reparenting (View-level window management).
    dockToggleRequested = Signal()

    def __init__(
        self,
        *,
        view_model: AssistantViewModel,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("assistantPanel")
        self.setMinimumWidth(300)
        self._vm = view_model
        self._assistant_open = False
        self._busy = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        # Dock/undock toggle. The panel owns its dock state (see set_floating),
        # but the host relocates this button into the collapsible panel header,
        # next to the fold arrow — see PipelineWindow. Not added to a layout here.
        self.dock_button = QPushButton("⧉ Undock")
        self._btn_dock = self.dock_button
        self._btn_dock.setObjectName("assistantDock")
        self._btn_dock.setCursor(Qt.PointingHandCursor)
        self._btn_dock.setFlat(True)
        self._btn_dock.setToolTip("Pop the assistant out into its own window")
        self._btn_dock.setStyleSheet(
            f"QPushButton#assistantDock {{ color: {TEXT_MUTED}; border: none;"
            " background: transparent; font-size: 11px; padding: 2px 4px; }"
            f"QPushButton#assistantDock:hover {{ color: {TEXT_PRIMARY}; }}"
        )
        self._btn_dock.clicked.connect(self.dockToggleRequested)

        self._transcript = QTextEdit()
        self._transcript.setReadOnly(True)
        self._transcript.setObjectName("assistantTranscript")
        layout.addWidget(self._transcript, stretch=1)

        self._input = _PromptEdit()
        self._input.setObjectName("assistantInput")
        self._input.setPlaceholderText(
            "Ask ForgeAssist to build, validate, run, or edit the pipeline…"
        )
        self._input.setFixedHeight(96)
        layout.addWidget(self._input)

        # Send / Stop live inside the prompt box (pinned bottom-right), so only
        # one is shown at a time depending on whether a turn is in flight.
        self._input_buttons = QWidget(self._input)
        ib = QHBoxLayout(self._input_buttons)
        ib.setContentsMargins(0, 0, 0, 0)
        ib.setSpacing(6)
        self._btn_send = QPushButton("Send")
        self._btn_send.setDefault(True)
        self._btn_send.setObjectName("assistantSend")
        self._btn_send.setCursor(Qt.PointingHandCursor)
        self._btn_send.setStyleSheet(
            "QPushButton#assistantSend {"
            f" background:{ACCENT_BLUE}; color:#ffffff; border:none;"
            " border-radius:13px; padding:5px 16px; font-weight:600; }"
            f"QPushButton#assistantSend:hover {{ background:{ACCENT_BLUE_HOVER}; }}"
        )
        self._btn_stop = QPushButton("Stop")
        self._btn_stop.setObjectName("assistantStop")
        self._btn_stop.setCursor(Qt.PointingHandCursor)
        self._btn_stop.setVisible(False)
        self._btn_stop.setStyleSheet(
            "QPushButton#assistantStop {"
            f" background:transparent; color:{TEXT_PRIMARY}; border:1px solid {BORDER};"
            " border-radius:13px; padding:5px 16px; font-weight:600; }"
            "QPushButton#assistantStop:hover { background:#c0392b; border-color:#c0392b;"
            " color:#ffffff; }"
        )
        ib.addWidget(self._btn_stop)
        ib.addWidget(self._btn_send)
        self._input.set_overlay(self._input_buttons)

        # Session settings row (Mode/Model/Effort, shown only once connected)
        # with the login/disconnect button on its own row below — a single row
        # needs ~500px and collapses the combos to slivers at docked widths.
        # Claude-style: the current selection reads inline, borderless, with no
        # standing label — the popup itself names each choice on selection.
        creds = QHBoxLayout()
        creds.setSpacing(2)
        login_row = QHBoxLayout()
        login_row.setSpacing(6)
        self._model_combo = QComboBox()
        self._model_combo.setObjectName("assistantModel")
        self._model_combo.setToolTip("Model the assistant uses for the next message")
        # Hidden until a credential resolves; populated on connectedChanged.
        self._model_combo.setVisible(False)
        self._model_combo.currentIndexChanged.connect(self._on_model_changed)
        self._effort_combo = QComboBox()
        self._effort_combo.setObjectName("assistantEffort")
        self._effort_combo.setToolTip(
            "Reasoning effort for the next message (ignored by models that don't support it)"
        )
        self._effort_combo.setVisible(False)
        self._effort_combo.currentIndexChanged.connect(self._on_effort_changed)
        self._mode_combo = QComboBox()
        self._mode_combo.setObjectName("assistantMode")
        self._mode_combo.setToolTip(
            "Permission mode: how ForgeAssist's canvas edits and runs are gated"
        )
        self._mode_combo.setVisible(False)
        self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        self._btn_login = QPushButton("Log in with Claude")
        # Flat, chip-like combos: no border or fill, muted text, only the value
        # showing. Overrides the bordered global QComboBox theme for these three.
        # Only the closed combo face is styled here — the dropdown list is drawn
        # by an item delegate that reads the view's QPalette, not ::item CSS, so
        # its colors are set on the view below (setStyleSheet on the popup is
        # ignored for the selection highlight).
        flat_combo_css = (
            "QComboBox { background: transparent; border: none; color: %s;"
            " padding: 2px 4px; font-size: 11px; }"
            "QComboBox:hover { color: %s; }"
            "QComboBox::drop-down { border: none; width: 14px; }"
        ) % (TEXT_MUTED, TEXT_PRIMARY)
        # One shared delegate recolors all three dropdowns' selection band.
        self._combo_delegate = _ComboPopupDelegate(self)
        for combo in (self._mode_combo, self._model_combo, self._effort_combo):
            combo.setStyleSheet(flat_combo_css)
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToContents
            )
            combo.setCursor(Qt.PointingHandCursor)
            self._style_combo_popup(combo)
        creds.addWidget(self._mode_combo)
        creds.addWidget(self._model_combo)
        creds.addWidget(self._effort_combo)
        creds.addStretch()
        layout.addLayout(creds)
        login_row.addStretch()
        login_row.addWidget(self._btn_login)
        layout.addLayout(login_row)

        self._input.submitted.connect(self._on_send)
        self._btn_send.clicked.connect(self._on_send)
        self._btn_stop.clicked.connect(self._vm.stop)
        self._connected = False
        self._btn_login.clicked.connect(self._on_login_button)
        self._vm.connectedChanged.connect(self._on_connected_changed)

        self._vm.messageAdded.connect(self._on_message_added)
        self._vm.assistantDelta.connect(self._on_assistant_delta)
        self._vm.thinkingDelta.connect(self._on_thinking_delta)
        self._vm.toolActivity.connect(self._on_tool_activity)
        self._vm.turnComplete.connect(self._on_turn_complete)
        self._vm.usageUpdated.connect(self._on_usage)
        self._vm.busyChanged.connect(self._on_busy_changed)
        self._vm.errorOccurred.connect(self._on_error)
        self._vm.canvasEdited.connect(self._on_canvas_edited)
        self._vm.confirmationRequested.connect(self._on_confirmation_requested)
        self._vm.budgetPrompt.connect(self._on_budget_prompt)

        self._vm.refresh_status()

    def set_floating(self, floating: bool) -> None:
        """Reflect dock state on the toggle button."""
        if floating:
            self._btn_dock.setText("⧈ Dock")
            self._btn_dock.setToolTip("Dock the assistant back into the window")
        else:
            self._btn_dock.setText("⧉ Undock")
            self._btn_dock.setToolTip("Pop the assistant out into its own window")

    # ── input ────────────────────────────────────────────────────────────────
    def _on_send(self) -> None:
        if self._busy:
            return
        text = self._input.toPlainText().strip()
        if not text:
            return
        self._input.clear()
        self._vm.send(text)

    def _on_login_button(self) -> None:
        # The single credential button toggles: when connected it disconnects;
        # when offline it offers a choice between an API key and OAuth login.
        if self._connected:
            self._vm.logout()
            self._append_line("Disconnected.", TEXT_MUTED)
            return
        self._prompt_auth_choice()

    def _prompt_auth_choice(self) -> None:
        # Two-option chooser: API key (left) or "Log in with Claude" (right),
        # with Cancel on its own row below. The per-option logic is unchanged —
        # this only routes to it.
        choice = self._choose(
            "Connect to Claude",
            "How would you like to connect ForgeAssist?",
            [("api", "Use API key"), ("oauth", "Log in with Claude")],
        )
        if choice == "api":
            self._on_api_key()
        elif choice == "oauth":
            self._on_login()

    def _choose(self, title: str, prompt: str, options: list[tuple[str, str]]) -> str | None:
        """Modal chooser: one button per (value, label) option side by side, with
        Cancel on its own row below. Returns the chosen value or None."""
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        layout = QVBoxLayout(dialog)
        layout.setSpacing(12)
        layout.addWidget(QLabel(prompt))

        row = QHBoxLayout()
        row.setSpacing(8)
        picked: dict[str, str | None] = {"value": None}
        for value, label in options:
            btn = QPushButton(label)
            btn.clicked.connect(
                lambda _=False, v=value: (picked.update(value=v), dialog.accept())
            )
            row.addWidget(btn)
        layout.addLayout(row)

        cancel_row = QHBoxLayout()
        cancel_row.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_row.addWidget(cancel_btn)
        cancel_row.addStretch()
        layout.addLayout(cancel_row)
        cancel_btn.clicked.connect(dialog.reject)

        dialog.exec()
        return picked["value"]

    def _on_api_key(self) -> None:
        providers = self._vm.api_key_providers()
        provider = self._choose(
            "Choose provider",
            "Which provider's API key are you using?",
            [(pid, label) for pid, label in providers],
        )
        if not provider:
            return
        label = dict(providers)[provider]
        key, ok = QInputDialog.getText(
            self,
            f"{label} API key",
            f"Paste your {label} API key:",
            QLineEdit.Password,
        )
        if not ok or not key.strip():
            return
        if self._vm.set_api_key(key.strip(), provider):
            self._append_line(f"Connected with {label} API key.", TEXT_MUTED)

    def _on_login(self) -> None:
        # OAuth ("Login with Claude") is Anthropic-only; make it the active provider.
        self._vm.select_provider("anthropic")
        # Self-contained OAuth (no CLI): open the browser, then have the user
        # paste back the code Anthropic shows them.
        flow = self._vm.begin_login()
        if not webbrowser.open(flow.authorize_url):
            self._append_line(
                "Could not open a browser. Visit this URL to sign in:", TEXT_MUTED
            )
            self._append_line(flow.authorize_url, TEXT_MUTED)
        code, ok = QInputDialog.getText(
            self,
            "Log in with Claude",
            "Paste the authorization code from your browser:",
        )
        if not ok or not code.strip():
            return
        self._vm.complete_login(flow, code.strip())
        self._vm.refresh_status()

    def _on_connected_changed(self, connected: bool) -> None:
        # Flip the login button into a green "Connected" indicator once a
        # credential resolves; revert to the actionable login prompt otherwise.
        self._connected = connected
        # The model picker only makes sense once a provider is connected; populate
        # it for the active provider and reveal it, or hide it when offline.
        self._populate_models(connected)
        self._populate_efforts(connected)
        self._populate_modes(connected)
        self._model_combo.setVisible(connected)
        self._effort_combo.setVisible(connected)
        self._mode_combo.setVisible(connected)
        if connected:
            self._btn_login.setText("● Connected")
            self._btn_login.setEnabled(True)
            self._btn_login.setToolTip(
                "Click to disconnect — forgets the stored credential for the active provider"
            )
            self._btn_login.setStyleSheet(
                "QPushButton { color: #2ecc71; font-weight: bold; }"
                "QPushButton:hover { color: #c0392b; }"
            )
        else:
            self._btn_login.setText("Log in with Claude")
            self._btn_login.setEnabled(True)
            self._btn_login.setToolTip("")
            self._btn_login.setStyleSheet("")

    # ── combo popup styling ──────────────────────────────────────────────────
    def _style_combo_popup(self, combo: QComboBox) -> None:
        """Give the dropdown a readable selection highlight and roomy rows.

        The pale-blue selection band is applied by ``_combo_delegate`` (see
        :class:`_ComboPopupDelegate` for why a stylesheet can't do it); here we
        just install that delegate and pad the item rows a little.
        """
        combo.setItemDelegate(self._combo_delegate)
        combo.view().setStyleSheet(
            "QAbstractItemView::item { min-height: 22px; padding: 3px 10px; }"
        )

    # ── model picker ─────────────────────────────────────────────────────────
    def _populate_models(self, connected: bool) -> None:
        """Fill the combo with the active provider's models and select the stored
        one. No-op (cleared) when offline. Signals are blocked so repopulating
        doesn't fire a spurious model change back into the ViewModel."""
        self._model_combo.blockSignals(True)
        self._model_combo.clear()
        if connected:
            current = self._vm.current_model()
            for model_id, label in self._vm.available_models():
                self._model_combo.addItem(label, model_id)
            index = self._model_combo.findData(current)
            if index >= 0:
                self._model_combo.setCurrentIndex(index)
        self._model_combo.blockSignals(False)

    def _on_model_changed(self, index: int) -> None:
        model_id = self._model_combo.itemData(index)
        if model_id:
            self._vm.set_model(model_id)

    def _populate_efforts(self, connected: bool) -> None:
        """Fill the effort combo and select the stored level. Signals blocked so
        repopulating doesn't fire a spurious change back into the ViewModel."""
        self._effort_combo.blockSignals(True)
        self._effort_combo.clear()
        if connected:
            current = self._vm.current_effort()
            for effort_id, label in self._vm.available_efforts():
                self._effort_combo.addItem(label, effort_id)
            index = self._effort_combo.findData(current)
            if index >= 0:
                self._effort_combo.setCurrentIndex(index)
        self._effort_combo.blockSignals(False)

    def _on_effort_changed(self, index: int) -> None:
        effort_id = self._effort_combo.itemData(index)
        if effort_id:
            self._vm.set_effort(effort_id)

    def _populate_modes(self, connected: bool) -> None:
        """Fill the permission-mode combo and select the stored mode. Signals
        blocked so repopulating doesn't echo a change back into the ViewModel."""
        self._mode_combo.blockSignals(True)
        self._mode_combo.clear()
        if connected:
            current = self._vm.current_mode()
            for mode_id, label in self._vm.available_modes():
                self._mode_combo.addItem(label, mode_id)
            index = self._mode_combo.findData(current)
            if index >= 0:
                self._mode_combo.setCurrentIndex(index)
        self._mode_combo.blockSignals(False)

    def _on_mode_changed(self, index: int) -> None:
        mode_id = self._mode_combo.itemData(index)
        if mode_id:
            self._vm.set_mode(mode_id)

    # ── guardrail prompts ────────────────────────────────────────────────────
    def _on_canvas_edited(self) -> None:
        self._append_line(
            "ForgeAssist replaced the canvas — press Ctrl+Z to undo.", TEXT_MUTED
        )

    def _on_confirmation_requested(self, req: object) -> None:
        # Modal yes/no for a gated tool. The worker thread is blocked on req.result
        # until we answer, so always put a boolean back (default No on close).
        answer = QMessageBox.question(
            self,
            "ForgeAssist",
            getattr(req, "summary", "Allow this action?"),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        req.result.put(answer == QMessageBox.Yes)

    def _on_budget_prompt(self, session_total: int, ceiling: int) -> None:
        answer = QMessageBox.question(
            self,
            "ForgeAssist — token budget",
            f"This session has used {session_total:,} tokens (budget {ceiling:,}).\n\n"
            "Continue and keep spending on this conversation?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer == QMessageBox.Yes:
            self._vm.approve_budget()
        else:
            self._append_line(
                "Paused at the token budget. Send again or reset to continue.", TEXT_MUTED
            )

    # ── transcript rendering ─────────────────────────────────────────────────
    def _append_line(self, text: str, color: str | None = None) -> None:
        self._assistant_open = False
        if color:
            self._transcript.append(f'<span style="color:{color}">{text}</span>')
        else:
            self._transcript.append(text)
        self._scroll_to_end()

    def _on_message_added(self, role: str, text: str) -> None:
        if role == "user":
            self._assistant_open = False
            self._transcript.append(
                f'<b style="color:{_USER_COLOR}">You:</b> '
                f'<span style="color:{_USER_COLOR}">{_escape(text)}</span>'
            )
            self._scroll_to_end()

    def _on_assistant_delta(self, text: str) -> None:
        if not self._assistant_open:
            self._transcript.append(
                f'<b style="color:{_ASSISTANT_COLOR}">ForgeAssist:</b> '
            )
            self._assistant_open = True
        self._insert_at_end(text)

    def _on_thinking_delta(self, text: str) -> None:
        # Render thinking inline, muted; keep it lightweight.
        self._insert_at_end(text, color=TEXT_MUTED)

    def _on_tool_activity(self, name: str, status: str) -> None:
        glyph = {"start": "⚙", "ok": "✓", "error": "✗"}.get(status, "·")
        self._append_line(f'<span style="color:{TEXT_MUTED}">{glyph} {name}</span>')

    def _on_turn_complete(self) -> None:
        self._assistant_open = False

    def _on_usage(self, turn_in: int, turn_out: int, session_in: int, session_out: int) -> None:
        # Muted token-count footer after each turn: this turn + running session total.
        self._append_line(
            f"Tokens — this turn: {turn_in:,} in / {turn_out:,} out"
            f"  ·  session: {session_in:,} in / {session_out:,} out",
            TEXT_MUTED,
        )

    def _on_error(self, message: str) -> None:
        self._append_line(message, "#c0392b")

    def _on_busy_changed(self, busy: bool) -> None:
        self._busy = busy
        # Swap the in-box button between Send and Stop; the prompt stays editable
        # so the user can queue their next message while a turn runs.
        self._btn_send.setVisible(not busy)
        self._btn_stop.setVisible(busy)
        self._input.setReadOnly(busy)
        self._input.reposition_overlay()

    # ── helpers ──────────────────────────────────────────────────────────────
    def _insert_at_end(self, text: str, color: str | None = None) -> None:
        cursor = self._transcript.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self._transcript.setTextCursor(cursor)
        if color:
            self._transcript.insertHtml(f'<span style="color:{color}">{_escape(text)}</span>')
        else:
            self._transcript.insertPlainText(text)
        self._scroll_to_end()

    def _scroll_to_end(self) -> None:
        bar = self._transcript.verticalScrollBar()
        bar.setValue(bar.maximum())


def _escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br>")
    )
