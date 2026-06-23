"""ForgeStation main window (thin view over MainWindowViewModel)."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtGui import QIcon, QShowEvent
from PySide6.QtWidgets import QMainWindow, QTabWidget

from app_settings import AppSettings
from logging_setup import app_base_dir
from ui.models_tab import ModelsTab
from ui.pipeline.pipeline_window import PipelineWindow
from ui.viewmodels.main_window_vm import MainWindowViewModel


def asset_path(name: str) -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "assets" / name
    return app_base_dir() / "assets" / name


class MainWindow(QMainWindow):
    def __init__(self, *, view_model: MainWindowViewModel | None = None):
        super().__init__()
        self._vm = view_model or MainWindowViewModel(parent=self)
        self.resize(1400, 900)
        self._app_settings = AppSettings()

        icon_path = asset_path("forgestation.png")
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        tabs = QTabWidget()
        self.pipeline = PipelineWindow(
            status_callback=self.statusBar().showMessage,
            view_model=self._vm.pipeline,
        )
        self.models = ModelsTab(view_model=self._vm.models)
        tabs.addTab(self.pipeline, "Pipeline")
        tabs.addTab(self.models, "Models")
        tabs.currentChanged.connect(self._vm.set_current_tab)
        self.setCentralWidget(tabs)
        self._vm.statusMessageChanged.connect(self.statusBar().showMessage)
        self.setWindowTitle(self._vm.window_title)
        self.statusBar().showMessage(self._vm.initial_status_message())
        self._vm.set_current_tab(tabs.currentIndex())
        self._app_settings.restore_window(self, 1400, 900)

    @property
    def view_model(self) -> MainWindowViewModel:
        return self._vm

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._vm.begin_background_warmup()

    def closeEvent(self, event):
        self._app_settings.save_window(self)
        self._app_settings.settings.sync()
        self._vm.drain_workers()
        self._vm.on_application_closing()
        event.accept()
