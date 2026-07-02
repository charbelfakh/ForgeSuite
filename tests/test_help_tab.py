"""UI smoke tests for the Help tab, hover card, and cross-tab navigation."""

from __future__ import annotations

import importlib.util

import pytest


@pytest.fixture(scope="module")
def qapp():
    if importlib.util.find_spec("PySide6") is None:
        pytest.skip("PySide6 not installed")
    import sys

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


def test_help_tab_builds_and_navigates(qapp):
    from ui.help_tab import HelpTab

    tab = HelpTab()
    # Default lands on the overview.
    assert "ForgeStation" in tab._content.toPlainText()
    tab.navigate_to("module:BlurNode")
    assert "Blur" in tab._content.toPlainText()
    tab.navigate_to("category:Preprocessing")
    assert "Preprocessing" in tab._content.toPlainText()
    tab.navigate_to("model:anomaly_detection")
    assert "Anomaly" in tab._content.toPlainText()


def test_help_tab_unknown_topic_is_noop(qapp):
    from ui.help_tab import HelpTab

    tab = HelpTab()
    tab.navigate_to("module:Nope")  # must not raise


def test_help_tab_search_filters_tree(qapp):
    from ui.help_tab import HelpTab

    tab = HelpTab()
    tab._search.setText("Blur")
    # The Blur module item stays visible after filtering.
    item = tab._items_by_topic["module:BlurNode"]
    assert not item.isHidden()


def test_hover_card_emits_help_requested(qapp):
    from PySide6.QtWidgets import QWidget

    from ui.help_hover import HelpHoverController

    host = QWidget()
    controller = HelpHoverController(host)
    received: list[str] = []
    controller.connect_help(received.append)
    controller._card.set_content("module:BlurNode", "Blur", "Smooth the image")
    controller._card._on_link("#")
    assert received == ["module:BlurNode"]


def test_main_window_has_help_tab_and_show_help(qapp):
    from ui.main_window import MainWindow

    window = MainWindow()
    # Only File / Pipeline / Models are visible tabs now; Help stays a page in
    # the stack but its tab button is hidden (reached via the File menu).
    visible_labels = [
        window._tabs.tabText(i)
        for i in range(window._tabs.count())
        if window._tabs.isTabVisible(i)
    ]
    assert visible_labels == ["File", "Pipeline", "Models"]
    assert not window._tabs.isTabVisible(window._help_tab_index)

    window.show_help("module:CropNode")
    assert window._tabs.currentWidget() is window.help
    assert "Crop" in window.help._content.toPlainText()

    # The File-menu "Help" action shows the Help page without changing topic.
    window._tabs.setCurrentWidget(window.pipeline)
    window.show_help_home()
    assert window._tabs.currentWidget() is window.help
    assert "Crop" in window.help._content.toPlainText()


def test_file_tab_pops_menu_without_switching_page(qapp):
    from ui.main_window import MainWindow

    window = MainWindow()
    window._tabs.setCurrentWidget(window.models)
    assert window._tabs.currentWidget() is window.models

    # Activating the "File" tab must not leave the empty placeholder page shown;
    # it reverts to the previous tab and drops the Save/Load/Undo/Redo popup.
    window._tabs.setCurrentIndex(window._file_tab_index)
    assert window._tabs.currentWidget() is window.models
    assert window.pipeline._file_menu.isVisible()

    # The Save/Load/Undo/Redo/Help actions live inside that dropdown menu.
    assert set(window.pipeline._file_menu.actions()) >= {
        window.pipeline.act_save,
        window.pipeline.act_load,
        window.pipeline.act_undo,
        window.pipeline.act_redo,
        window.pipeline.act_help,
    }
    window.pipeline._file_menu.hide()


def test_examples_menu_is_a_file_submenu(qapp):
    from ui.main_window import MainWindow

    window = MainWindow()
    # Examples moved from its own shell tab into the File menu as a populated
    # submenu; the curated-examples menu is nested under a File-menu action.
    assert window.pipeline._examples_menu.actions()
    submenus = [
        action.menu()
        for action in window.pipeline._file_menu.actions()
        if action.menu() is not None
    ]
    assert window.pipeline._examples_menu in submenus


def test_palette_emits_help_requested(qapp):
    from PySide6.QtCore import Qt

    from ui.pipeline.canvas import NodePalette

    palette = NodePalette()
    received: list[str] = []
    palette.help_requested.connect(received.append)
    # Simulate hovering the Blur module row: find its item and trigger the handler.
    blur_item = next(
        palette.modules_list.item(i)
        for i in range(palette.modules_list.count())
        if palette.modules_list.item(i).data(Qt.UserRole) == "BlurNode"
    )
    palette._on_item_hovered(blur_item)
    palette._help_hover._do_show()
    palette._help_hover._card._on_link("#")
    assert received == ["module:BlurNode"]
