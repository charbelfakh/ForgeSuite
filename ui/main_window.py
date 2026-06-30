"""ForgeStation main window (thin view over MainWindowViewModel)."""

from __future__ import annotations

from PySide6.QtGui import QCloseEvent, QShowEvent
from PySide6.QtWidgets import QMainWindow, QTabWidget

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
        tabs.addTab(self.pipeline, "Pipeline")
        tabs.addTab(self.models, "Models")
        tabs.addTab(self.help, "Help")
        tabs.currentChanged.connect(self._vm.set_current_tab)
        self.pipeline.help_requested.connect(self.show_help)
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

    def show_help(self, topic_id: str) -> None:
        """Switch to the Help tab and navigate to *topic_id*."""
        self.help.navigate_to(topic_id)
        self._tabs.setCurrentWidget(self.help)

    def show_example(self, example_id: str) -> None:
        """Switch to the Pipeline tab and load the curated example *example_id*."""
        if self.pipeline.load_example(example_id):
            self._tabs.setCurrentWidget(self.pipeline)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._vm.begin_background_warmup()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._app_settings.save_window(self)
        self._app_settings.settings.sync()
        self._vm.drain_workers()
        self._vm.on_application_closing()
        event.accept()
