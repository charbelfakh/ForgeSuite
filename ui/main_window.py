"""ForgeStation main window (thin view over MainWindowViewModel)."""

from __future__ import annotations

from PySide6.QtGui import QCloseEvent, QShowEvent
from PySide6.QtWidgets import QMainWindow, QTabWidget, QWidget

from ui.app_settings import AppSettings
from ui.assets import app_window_icon
from ui.help_tab import HelpTab
from ui.models_tab import ModelsTab
from ui.pipeline.pipeline_window import PipelineWindow
from ui.viewmodels.main_window_vm import MainWindowViewModel


class MainWindow(QMainWindow):
    def __init__(self, *, view_model: MainWindowViewModel | None = None):
        super().__init__()
        self._vm = view_model or MainWindowViewModel(parent=self)
        self.resize(1400, 900)
        self._app_settings = AppSettings()

        self.setWindowIcon(app_window_icon())

        self._tabs = QTabWidget()
        tabs = self._tabs
        self.pipeline = PipelineWindow(
            status_callback=self.statusBar().showMessage,
            view_model=self._vm.pipeline,
            app_settings=self._app_settings,
        )
        self.models = ModelsTab(view_model=self._vm.models)
        self.help = HelpTab()
        # "File" (far left) is a menu launcher, not a page: activating it pops the
        # File popup (New/Save/Load, Undo/Redo, Examples, Help, About) and reverts
        # to the previously active tab (see _on_tab_changed / _open_file_menu). It
        # still needs a placeholder page so QTabWidget has something to hold, but
        # that page never shows.
        self._file_menu_page = QWidget()
        self._file_tab_index = tabs.addTab(self._file_menu_page, "File")
        tabs.addTab(self.pipeline, "Pipeline")
        tabs.addTab(self.models, "Models")
        # Examples and Help used to be their own shell tabs; both now live in the
        # File menu. Help stays a page in the stack (so it still renders in the
        # central area when opened) but its tab button is hidden; it is reached via
        # the File-menu "Help" action (show_help / show_help_home). Examples is a
        # submenu built inside the File menu (pipeline_window._build_file_menu).
        self._help_tab_index = tabs.addTab(self.help, "Help")
        tabs.setTabVisible(self._help_tab_index, False)
        # File now sits at index 0, so the tab widget would default to that
        # launcher — start on Pipeline instead.
        tabs.setCurrentWidget(self.pipeline)
        # Launcher tabs → the popup opener each one triggers.
        self._menu_tabs = {
            self._file_tab_index: self._open_file_menu,
        }
        self._last_real_tab_index = tabs.currentIndex()
        tabs.currentChanged.connect(self._on_tab_changed)
        self.pipeline.help_requested.connect(self.show_help)
        self.pipeline.help_home_requested.connect(self.show_help_home)
        self.models.help_requested.connect(self.show_help)
        self.help.example_requested.connect(self.show_example)
        self.setCentralWidget(tabs)
        self._vm.statusMessageChanged.connect(self.statusBar().showMessage)
        self.setWindowTitle(self._vm.window_title)
        self.statusBar().showMessage(self._vm.initial_status_message())
        self._vm.set_current_tab(tabs.currentIndex())
        self._app_settings.restore_window(self, 1400, 900)

    @property
    def view_model(self) -> MainWindowViewModel:
        return self._vm

    def _on_tab_changed(self, index: int) -> None:
        """Route tab activation; launcher tabs pop a menu instead of showing a page."""
        opener = self._menu_tabs.get(index)
        if opener is not None:
            # Revert before repainting (same event loop turn = no page flash),
            # then drop the launcher's popup under its tab.
            self._tabs.setCurrentIndex(self._last_real_tab_index)
            opener()
            return
        self._last_real_tab_index = index
        self._vm.set_current_tab(index)

    def _anchor_below_tab(self, tab_index: int):
        """Global point just below the left edge of *tab_index* for popups."""
        bar = self._tabs.tabBar()
        return bar.mapToGlobal(bar.tabRect(tab_index).bottomLeft())

    def _open_file_menu(self) -> None:
        """Anchor the pipeline's file popup just below the 'File' tab."""
        self.pipeline.open_file_menu(self._anchor_below_tab(self._file_tab_index))

    def show_help(self, topic_id: str) -> None:
        """Switch to the Help page and navigate to *topic_id*."""
        self.help.navigate_to(topic_id)
        self._tabs.setCurrentWidget(self.help)

    def show_help_home(self) -> None:
        """Show the Help page (from the File menu) without changing the topic."""
        self._tabs.setCurrentWidget(self.help)

    def show_example(self, example_id: str) -> None:
        """Switch to the Pipeline tab and load the curated example *example_id*."""
        if self.pipeline.load_example(example_id):
            self._tabs.setCurrentWidget(self.pipeline)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._vm.begin_background_warmup()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.pipeline.save_workspace()
        self._app_settings.save_window(self)
        self._app_settings.settings.sync()
        self._vm.drain_workers()
        self._vm.on_application_closing()
        event.accept()
