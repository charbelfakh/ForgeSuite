"""Help tab — a navigable, in-app guide to ForgeStation.

Left: a search box + outline tree (Overview, Getting Started, Module Categories,
Models). Right: a QTextBrowser rendering the selected topic. In-page links use a
``forgehelp:<topic_id>`` scheme so authored cross-links and the hover cards all
navigate through one path (:meth:`HelpTab.navigate_to`).
"""

from __future__ import annotations

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtWidgets import (
    QLineEdit,
    QSplitter,
    QTextBrowser,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.help_content import (
    HelpOutlineNode,
    help_outline,
    render_example_section,
    topic,
)
from ui.theme import ACCENT_BLUE, TEXT_PRIMARY, TEXT_SECONDARY

_TOPIC_ROLE = Qt.UserRole

_HELP_SCHEME = "forgehelp"
_EXAMPLE_SCHEME = "forgeexample"

_CONTENT_CSS = f"""
body {{ color: {TEXT_PRIMARY}; font-size: 13px; line-height: 1.5; }}
h2 {{ color: {TEXT_PRIMARY}; font-size: 19px; margin-bottom: 4px; }}
h3 {{ color: {ACCENT_BLUE}; font-size: 14px; margin-top: 14px; margin-bottom: 2px; }}
p, li {{ color: {TEXT_PRIMARY}; }}
a {{ color: {ACCENT_BLUE}; text-decoration: none; }}
code {{ color: {TEXT_SECONDARY}; }}
"""


class HelpTab(QWidget):
    """Two-pane help browser. Use :meth:`navigate_to` for cross-tab navigation."""

    # Bubbles an example_id (core.examples) up so the main window can load it into
    # the Pipeline tab; emitted when an in-page "Open this example" link is clicked.
    example_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._items_by_topic: dict[str, QTreeWidgetItem] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        splitter = QSplitter(Qt.Horizontal)
        layout.addWidget(splitter, stretch=1)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)

        self._search = QLineEdit()
        self._search.setObjectName("PaletteSearch")
        self._search.setPlaceholderText("Search Help")
        self._search.setClearButtonEnabled(True)
        self._search.textChanged.connect(self._apply_filter)
        left_layout.addWidget(self._search)

        self._tree = QTreeWidget()
        self._tree.setObjectName("helpTree")
        self._tree.setHeaderHidden(True)
        self._tree.itemClicked.connect(self._on_item_clicked)
        left_layout.addWidget(self._tree, stretch=1)
        splitter.addWidget(left)

        self._content = QTextBrowser()
        self._content.setObjectName("helpContent")
        self._content.setOpenLinks(False)
        self._content.setOpenExternalLinks(False)
        self._content.document().setDefaultStyleSheet(_CONTENT_CSS)
        self._content.anchorClicked.connect(self._on_anchor_clicked)
        splitter.addWidget(self._content)

        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([260, 620])

        self._build_tree()
        self.navigate_to("overview")

    # ── Tree construction ────────────────────────────────────────────────────
    def _build_tree(self) -> None:
        for node in help_outline():
            self._tree.addTopLevelItem(self._make_item(node))
        self._tree.expandToDepth(0)

    def _make_item(self, node: HelpOutlineNode) -> QTreeWidgetItem:
        item = QTreeWidgetItem([node.title])
        # Group headers (group:*) have no topic page; store None so clicks no-op.
        navigable = topic(node.topic_id) is not None
        item.setData(0, _TOPIC_ROLE, node.topic_id if navigable else None)
        if navigable:
            self._items_by_topic[node.topic_id] = item
        for child in node.children:
            item.addChild(self._make_item(child))
        return item

    # ── Navigation ───────────────────────────────────────────────────────────
    def navigate_to(self, topic_id: str) -> None:
        """Select *topic_id* in the tree and render its content."""
        help_topic = topic(topic_id)
        if help_topic is None:
            return
        html = help_topic.body_html
        if help_topic.example_id:
            # Rendered live so a model trained this session enables its link now.
            html += render_example_section(help_topic.example_id)
        self._content.setHtml(html)
        item = self._items_by_topic.get(topic_id)
        if item is not None:
            self._tree.setCurrentItem(item)
            self._tree.scrollToItem(item)

    def _on_item_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        topic_id = item.data(0, _TOPIC_ROLE)
        if isinstance(topic_id, str):
            self.navigate_to(topic_id)
        else:
            item.setExpanded(not item.isExpanded())

    def _on_anchor_clicked(self, url: QUrl) -> None:
        # In-page links use custom schemes carrying a payload after the scheme:
        #   forgehelp:module:BlurNode -> navigate to topic "module:BlurNode"
        #   forgeexample:blur         -> ask the host to load example "blur"
        handler = self._LINK_HANDLERS.get(url.scheme())
        if handler is None:
            return
        payload = url.toString()[len(url.scheme()) + 1:]
        handler(self, payload)

    # scheme -> (self, payload) handler. Add a row to support a new link scheme.
    _LINK_HANDLERS = {
        _HELP_SCHEME: lambda self, payload: self.navigate_to(payload),
        _EXAMPLE_SCHEME: lambda self, payload: self.example_requested.emit(payload),
    }

    # ── Search filter ────────────────────────────────────────────────────────
    def _apply_filter(self, text: str) -> None:
        query = text.strip().lower()
        for i in range(self._tree.topLevelItemCount()):
            self._filter_item(self._tree.topLevelItem(i), query)

    def _filter_item(self, item: QTreeWidgetItem, query: str) -> bool:
        """Show *item* when it or any descendant matches; return its visibility."""
        self_match = query in item.text(0).lower()
        child_match = False
        for i in range(item.childCount()):
            child_match = self._filter_item(item.child(i), query) or child_match
        visible = self_match or child_match or not query
        item.setHidden(not visible)
        if query and child_match:
            item.setExpanded(True)
        return visible
