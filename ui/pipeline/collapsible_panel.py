"""Reusable panel whose header folds the body down to a thin strip.

Pure View widget: no business logic. A :class:`CollapsiblePanel` is meant to be
added directly to a :class:`QSplitter`; folding pins the widget to a narrow strip
that shows the panel name plus the fold toggle, and restores the prior splitter
sizes when expanded again. The whole collapsed strip is clickable to expand.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QSize, Qt, Signal
from PySide6.QtGui import QPainter, QPolygonF
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

_MAX = 16777215  # Qt's QWIDGETSIZE_MAX

# collapse_to -> (expanded arrow, collapsed arrow, orientation)
_ARROWS = {
    "left": (Qt.LeftArrow, Qt.RightArrow, Qt.Horizontal),
    "right": (Qt.RightArrow, Qt.LeftArrow, Qt.Horizontal),
    "down": (Qt.DownArrow, Qt.UpArrow, Qt.Vertical),
    "up": (Qt.UpArrow, Qt.DownArrow, Qt.Vertical),
}


class _ArrowButton(QToolButton):
    """A QToolButton that paints a chunky arrow scaled to the button.

    Qt's built-in :meth:`setArrowType` draws a tiny style-defined glyph that
    ignores the button size; we draw the arrow ourselves so it stays legible.
    """

    def setArrowType(self, arrow) -> None:  # noqa: N802 - Qt override
        self._arrow = arrow
        self.update()

    def paintEvent(self, event):  # noqa: N802 - Qt override
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(self.palette().color(self.foregroundRole()))
        rect = self.rect()
        cx, cy = rect.center().x() + 0.5, rect.center().y() + 0.5
        # Half-extent of the arrow's bounding box.
        h = min(rect.width(), rect.height()) * 0.30
        arrow = getattr(self, "_arrow", Qt.RightArrow)
        if arrow == Qt.LeftArrow:
            pts = [(cx + h * 0.6, cy - h), (cx + h * 0.6, cy + h), (cx - h * 0.6, cy)]
        elif arrow == Qt.RightArrow:
            pts = [(cx - h * 0.6, cy - h), (cx - h * 0.6, cy + h), (cx + h * 0.6, cy)]
        elif arrow == Qt.UpArrow:
            pts = [(cx - h, cy + h * 0.6), (cx + h, cy + h * 0.6), (cx, cy - h * 0.6)]
        else:  # DownArrow
            pts = [(cx - h, cy - h * 0.6), (cx + h, cy - h * 0.6), (cx, cy + h * 0.6)]
        painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in pts]))


class _VerticalLabel(QLabel):
    """A QLabel that paints its text rotated 90° clockwise (reads top-to-bottom).

    Used for the narrow collapsed strips of side panels, where a horizontal title
    won't fit. The whole title is rotated as one line — first character at the top,
    letters lying on their right side — rather than stacked one glyph per line. The
    ``sizeHint`` overrides swap width/height so the layout reserves a narrow, tall
    slot that matches the rotated text.
    """

    def paintEvent(self, event):  # noqa: N802 - Qt override
        painter = QPainter(self)
        painter.setPen(self.palette().color(self.foregroundRole()))
        fm = painter.fontMetrics()
        text = self.text()
        # Rotate 90° clockwise about the widget centre, then draw the title with
        # its baseline placed so the glyphs straddle the origin. Centring on the
        # centre (rather than aligning within a rotated rect, which Qt mis-places
        # for a strip this thin) keeps the text inside the strip on both axes.
        painter.translate(self.width() / 2, self.height() / 2)
        painter.rotate(90)
        painter.drawText(
            -(fm.horizontalAdvance(text) // 2),
            (fm.ascent() - fm.descent()) // 2,
            text,
        )

    def sizeHint(self) -> QSize:
        s = super().sizeHint()
        return QSize(s.height(), s.width())

    def minimumSizeHint(self) -> QSize:
        s = super().minimumSizeHint()
        return QSize(s.height(), s.width())


class CollapsiblePanel(QWidget):
    """A titled panel with a fold toggle in its header.

    Add widgets to :attr:`content_layout`; everything there is hidden when the
    panel is folded. Use :meth:`set_title` to update the header text.
    """

    toggled = Signal(bool)  # emitted with the new expanded state

    def __init__(
        self,
        title: str,
        *,
        collapse_to: str = "right",
        strip: int = 34,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._expanded = True
        self._header_hidden = False
        self._saved_sizes: list[int] | None = None
        self._saved_extent = 0
        self._saved_min = 0
        self._strip = strip
        expanded_arrow, collapsed_arrow, orientation = _ARROWS[collapse_to]
        self._arrow_expanded = expanded_arrow
        self._arrow_collapsed = collapsed_arrow
        self._orientation = orientation
        self._horizontal = orientation == Qt.Horizontal

        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(6)

        # --- Expanded header ------------------------------------------------
        # The header carries the divider line on its own bottom edge (see
        # QWidget#panelHeader in the theme) so the rule spans the full width
        # beneath any trailing action widgets instead of stopping short where
        # they begin. WA_StyledBackground lets a plain QWidget paint that border.
        self._header = QWidget()
        self._header.setObjectName("panelHeader")
        self._header.setAttribute(Qt.WA_StyledBackground, True)
        header_layout = QHBoxLayout(self._header)
        self._header_layout = header_layout
        # Vertical breathing room lives in the layout margins, not the title's
        # own padding: this keeps the title and toggle inside a centred content
        # band that stops short of the header's bottom edge, so neither child
        # paints over the divider and it runs the full width (see the title +
        # #panelHeader theme rules). Both are AlignVCenter so the label text
        # sits on the same line as the arrow glyph.
        header_layout.setContentsMargins(0, 6, 0, 6)
        header_layout.setSpacing(4)

        self.toggle_button = self._make_toggle(expanded_arrow)
        self._title = QLabel(title)
        self._title.setObjectName("PaletteHeading")

        # Put the toggle on the side the panel folds toward.
        if collapse_to in ("right", "down"):
            header_layout.addWidget(self._title, 1, Qt.AlignVCenter)
            header_layout.addWidget(self.toggle_button, 0, Qt.AlignVCenter)
        else:
            header_layout.addWidget(self.toggle_button, 0, Qt.AlignVCenter)
            header_layout.addWidget(self._title, 1, Qt.AlignVCenter)
        outer.addWidget(self._header)

        # --- Body -----------------------------------------------------------
        self._body = QWidget()
        self.content_layout = QVBoxLayout(self._body)
        self.content_layout.setContentsMargins(0, 0, 0, 0)
        self.content_layout.setSpacing(6)
        outer.addWidget(self._body, 1)

        # --- Collapsed strip (name + toggle), clickable to expand -----------
        self._strip_widget = QWidget()
        self._strip_widget.setObjectName("panelCollapsedStrip")
        self._strip_widget.setCursor(Qt.PointingHandCursor)
        self._strip_widget.setToolTip("Expand panel")
        self._strip_toggle = self._make_toggle(collapsed_arrow)
        # A horizontal panel folds to a narrow vertical strip, so its title is
        # rotated 90° clockwise to read top-to-bottom; a vertical panel folds to a
        # full-width strip, so its title stays inline.
        self._strip_title = (
            _VerticalLabel(title) if self._horizontal else QLabel(title)
        )
        self._strip_title.setObjectName("PanelStripTitle")
        self._strip_title.setAlignment(Qt.AlignCenter)

        # Keep the toggle on the same side it occupies in the expanded header so
        # the arrow doesn't jump across the panel when folding/unfolding.
        toggle_last = collapse_to in ("right", "down")
        if self._horizontal:
            strip_layout = QVBoxLayout(self._strip_widget)
            align = Qt.AlignHCenter
        else:
            strip_layout = QHBoxLayout(self._strip_widget)
            align = Qt.AlignVCenter
        if toggle_last:
            strip_layout.addWidget(self._strip_title, 1, align)
            strip_layout.addWidget(self._strip_toggle, 0, align)
        else:
            strip_layout.addWidget(self._strip_toggle, 0, align)
            strip_layout.addWidget(self._strip_title, 1, align)
        strip_layout.setContentsMargins(0, 0, 0, 0)
        strip_layout.setSpacing(4)
        # Clicking anywhere on the strip expands the panel.
        self._strip_widget.mousePressEvent = lambda _e: self.set_expanded(True)
        outer.addWidget(self._strip_widget, 1)
        self._strip_widget.setVisible(False)

    def _make_toggle(self, arrow) -> QToolButton:
        btn = _ArrowButton()
        btn.setObjectName("panelFoldButton")
        btn.setArrowType(arrow)
        btn.setAutoRaise(True)
        btn.setFixedSize(QSize(22, 22))
        btn.setToolTip("Collapse panel")
        btn.clicked.connect(self.toggle)
        return btn

    def add_header_widget(self, widget: QWidget) -> None:
        """Place a widget in the expanded header, just before the fold toggle."""
        index = self._header_layout.indexOf(self.toggle_button)
        if index < 0:
            index = self._header_layout.count()
        self._header_layout.insertWidget(index, widget, 0, Qt.AlignVCenter)

    def add_header_trailing_widget(self, widget: QWidget) -> None:
        """Append a widget to the far (trailing) end of the expanded header row.

        Because the title is added with stretch, a trailing widget is pushed to
        the opposite edge of the header — handy for a right-aligned action row.
        """
        self._header_layout.addWidget(widget, 0, Qt.AlignVCenter)

    def set_header_content_margins(self, left: int, top: int, right: int, bottom: int) -> None:
        """Override the expanded header's inner margins.

        The panel's top border and outer top margin add empty space above the
        header that has no match below its divider, which floats a tall trailing
        action row low in the band. Callers can bias the top/bottom margins to
        re-centre the header content between the panel's top rule and the divider
        (keep top + bottom constant to leave the header height unchanged).
        """
        self._header_layout.setContentsMargins(left, top, right, bottom)

    def hide_header(self) -> None:
        """Hide the expanded header strip (title + fold toggle).

        For panels that host their own collapse control inside the body, the
        header is redundant. The body then starts flush at the top; the
        collapsed strip still provides a way to expand again.
        """
        self._header_hidden = True
        self._header.setVisible(False)
        m = self.layout().contentsMargins()
        self.layout().setContentsMargins(m.left(), 0, m.right(), m.bottom())

    def set_title(self, text: str) -> None:
        self._title.setText(text)
        self._strip_title.setText(text)

    @property
    def expanded(self) -> bool:
        return self._expanded

    def toggle(self) -> None:
        self.set_expanded(not self._expanded)

    def set_expanded(self, expanded: bool) -> None:
        if expanded == self._expanded:
            return
        self._expanded = expanded
        parent = self.parent()
        splitter = parent if isinstance(parent, QSplitter) else None
        horizontal = self._horizontal

        if not expanded:
            if splitter is not None:
                self._saved_sizes = splitter.sizes()
                self._saved_min = self.minimumWidth() if horizontal else self.minimumHeight()
            self._saved_extent = self.width() if horizontal else self.height()
            self._header.setVisible(False)
            self._body.setVisible(False)
            self._strip_widget.setVisible(True)
            if horizontal:
                self.setMaximumWidth(self._strip)
                self.setMinimumWidth(self._strip)
            else:
                self.setMaximumHeight(self._strip)
                self.setMinimumHeight(self._strip)
            self._force_strip(splitter, horizontal)
        else:
            self._strip_widget.setVisible(False)
            self._header.setVisible(not self._header_hidden)
            self._body.setVisible(True)
            if horizontal:
                self.setMinimumWidth(self._saved_min)
                self.setMaximumWidth(_MAX)
            else:
                self.setMinimumHeight(self._saved_min)
                self.setMaximumHeight(_MAX)
            if splitter is not None and self._saved_sizes is not None:
                splitter.setSizes(self._saved_sizes)
        self.toggled.emit(expanded)

    def _force_strip(self, splitter: QSplitter | None, horizontal: bool) -> None:
        """Push the freed space onto a neighbour so the splitter actually moves."""
        if splitter is None:
            return
        index = splitter.indexOf(self)
        if index < 0:
            return
        sizes = splitter.sizes()
        freed = sizes[index] - self._strip
        sizes[index] = self._strip
        # Hand the reclaimed extent to the largest other pane.
        others = [i for i in range(len(sizes)) if i != index]
        if others and freed > 0:
            target = max(others, key=lambda i: sizes[i])
            sizes[target] += freed
        splitter.setSizes(sizes)
