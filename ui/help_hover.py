"""Floating help hover card and a controller to drive it.

A :class:`HelpHoverCard` is a small frameless popup showing a title, a one-line
summary, and a pressable "View full help →" link. :class:`HelpHoverController`
attaches to a host widget (a list, a table, the canvas) and manages the show/hide
timing so the card appears on hover and stays visible long enough to click the
link. The card re-emits ``help_requested(topic_id)``.
"""

from __future__ import annotations

from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from ui.theme import ACCENT_BLUE, BG_PANEL, BORDER, TEXT_PRIMARY, TEXT_SECONDARY

_SHOW_DELAY_MS = 350
_HIDE_DELAY_MS = 250


class HelpHoverCard(QFrame):
    """Frameless popup: title + summary + 'View full help →' link."""

    help_requested = Signal(str)
    hover_changed = Signal(bool)  # True on enter, False on leave

    def __init__(self) -> None:
        super().__init__(None, Qt.ToolTip | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setObjectName("helpHoverCard")
        self.setMaximumWidth(320)
        self._topic_id = ""

        self.setStyleSheet(
            f"#helpHoverCard {{ background: {BG_PANEL}; border: 1px solid {BORDER};"
            f" border-radius: 6px; }}"
            # Child labels must not paint the global window background — keep them
            # transparent so the whole card reads as one uniform panel.
            f" #helpHoverCard QLabel {{ background: transparent; border: none; }}"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(4)

        self._title = QLabel()
        self._title.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 700;")
        self._summary = QLabel()
        self._summary.setWordWrap(True)
        self._summary.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        self._link = QLabel(f'<a href="#" style="color:{ACCENT_BLUE};">Help →</a>')
        self._link.setOpenExternalLinks(False)
        self._link.setTextInteractionFlags(Qt.TextBrowserInteraction)
        self._link.linkActivated.connect(self._on_link)

        layout.addWidget(self._title)
        layout.addWidget(self._summary)
        layout.addWidget(self._link)

    def set_content(self, topic_id: str, title: str, summary: str) -> None:
        self._topic_id = topic_id
        self._title.setText(title)
        self._summary.setText(summary)
        # Force the layout to compute its final size *before* the window is shown,
        # so we size/move to the real geometry in one step (avoids Windows nudging
        # the height and logging a setGeometry warning).
        layout = self.layout()
        if layout is not None:
            layout.activate()
        self.resize(self.sizeHint())

    def _on_link(self, _href: str) -> None:
        if self._topic_id:
            self.help_requested.emit(self._topic_id)
        self.hide()

    def enterEvent(self, event) -> None:
        self.hover_changed.emit(True)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self.hover_changed.emit(False)
        super().leaveEvent(event)


class HelpHoverController:
    """Owns one shared card and schedules show/hide for a host widget."""

    def __init__(self, owner: QWidget) -> None:
        self._owner = owner
        self._card = HelpHoverCard()
        self._card.help_requested.connect(self._forward_help)
        self._card.hover_changed.connect(self._on_card_hover)
        self._pending: tuple[str, str, str, QPoint] | None = None
        self._on_help = None  # set via connect_help

        self._show_timer = QTimer(owner)
        self._show_timer.setSingleShot(True)
        self._show_timer.timeout.connect(self._do_show)
        self._hide_timer = QTimer(owner)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self._do_hide)

    def connect_help(self, slot) -> None:
        """Register the callback invoked with the topic id when the link is clicked."""
        self._on_help = slot

    # ── Public hover hooks ───────────────────────────────────────────────────
    def request_show(self, topic_id: str, title: str, summary: str, global_pos: QPoint) -> None:
        self._pending = (topic_id, title, summary, global_pos)
        self._hide_timer.stop()
        self._show_timer.start(_SHOW_DELAY_MS)

    def request_hide(self) -> None:
        self._show_timer.stop()
        self._hide_timer.start(_HIDE_DELAY_MS)

    def hide_now(self) -> None:
        self._show_timer.stop()
        self._hide_timer.stop()
        self._card.hide()

    # ── Internals ────────────────────────────────────────────────────────────
    def _do_show(self) -> None:
        if self._pending is None:
            return
        topic_id, title, summary, global_pos = self._pending
        self._card.set_content(topic_id, title, summary)
        self._card.move(self._clamp(global_pos))
        self._card.show()

    def _do_hide(self) -> None:
        # Keep open while the cursor is over the card itself (to click the link).
        if self._card.underMouse():
            return
        self._card.hide()

    def _on_card_hover(self, entered: bool) -> None:
        if entered:
            self._hide_timer.stop()
        else:
            self.request_hide()

    def _forward_help(self, topic_id: str) -> None:
        if self._on_help is not None:
            self._on_help(topic_id)

    def _clamp(self, global_pos: QPoint) -> QPoint:
        pos = QPoint(global_pos.x() + 16, global_pos.y() + 12)
        screen = QGuiApplication.screenAt(global_pos) or QGuiApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            size = self._card.sizeHint()
            if pos.x() + size.width() > geo.right():
                pos.setX(geo.right() - size.width())
            if pos.y() + size.height() > geo.bottom():
                pos.setY(global_pos.y() - size.height() - 12)
        return pos
