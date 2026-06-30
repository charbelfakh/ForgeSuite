"""
Models tab — trained-model registry with background training.

Qt concepts used here:
  * QAbstractTableModel + QTableView — the model/view split: ModelTableModel holds
    ModelRecord rows; the view renders cells without storing row data itself.
  * ModelsTabViewModel — business state, ModelStore access, and QThread workers.
  * QDialog / QFileDialog — modal train/retrain forms and folder picking.
"""

from __future__ import annotations

import uuid
from typing import Callable, Optional

from PySide6.QtCore import QAbstractTableModel, QEvent, QModelIndex, Qt, Signal
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from core.models.modules import DEFAULT_MODULE
from core.models.records import TrainConfig
from core.models.store import ModelStoreError
from core.models.locations import app_base_dir
from ui.help_hover import HelpHoverController
from ui.viewmodels.models_tab_vm import ModelsTabViewModel

COLUMNS = (
    "Name",
    "Module",
    "Method",
    "Task",
    "Trained",
    "# Images",
    "Classes",
    "mAP50",
    "Threshold",
    "Active",
)


class ModelTableModel(QAbstractTableModel):
    """Table model whose rows are ModelRecord instances (not cell strings)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._records: list = []
        self._parent_vm = None

    def set_records(self, records: list) -> None:
        self.beginResetModel()
        self._records = list(records)
        self.endResetModel()

    def record_at(self, row: int):
        if 0 <= row < len(self._records):
            return self._records[row]
        return None

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self._records)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(COLUMNS)

    def data(self, index: QModelIndex, role: int = Qt.DisplayRole):
        if not index.isValid():
            return None
        if role == Qt.TextAlignmentRole:
            if index.column() in (5, 6, 7, 8):
                return int(Qt.AlignRight | Qt.AlignVCenter)
            return int(Qt.AlignLeft | Qt.AlignVCenter)

        record = self._records[index.row()]
        column = index.column()

        if role == Qt.ToolTipRole and column == 6 and record.classes:
            return ", ".join(record.classes)

        if role not in (Qt.DisplayRole,):
            return None

        if column == 0:
            return record.name
        if column == 1:
            if self._parent_vm is None:
                return record.category
            return self._parent_vm.module_display_name(record.category)
        if column == 2:
            if self._parent_vm is None:
                return record.method
            return self._parent_vm.method_display_name(record.method, module_id=record.category)
        if column == 3:
            task = str(getattr(record, "task", "") or record.params.get("task") or "detect")
            return {
                "obb": "OBB", "segment": "Segment", "classify": "Classify",
            }.get(task, "Detect")
        if column == 4:
            return record.created_at.strftime("%Y-%m-%d %H:%M")
        if column == 5:
            return str(record.num_train_images)
        if column == 6:
            if record.classes:
                return str(len(record.classes))
            return ""
        if column == 7:
            map50 = record.metrics.get("mAP50")
            if map50 is None:
                return ""
            return f"{float(map50):.4f}"
        if column == 8:
            return f"{record.threshold:.6f}"
        if column == 9:
            return "Yes" if record.is_active else ""
        return None

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal and 0 <= section < len(COLUMNS):
            return COLUMNS[section]
        return None

    def bind_view_model(self, view_model: ModelsTabViewModel) -> None:
        self._parent_vm = view_model


class _AnomalyDetectionTrainPage(QWidget):
    """Stacked train-dialog page for anomaly detection."""

    def __init__(
        self,
        *,
        view_model: ModelsTabViewModel,
        initial_folder: str = "",
        initial_epochs: int = 50,
        retrain_mode: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self._view_model = view_model
        self._folder_path = initial_folder

        layout = QFormLayout(self)
        folder_row = QHBoxLayout()
        self.folder_label = QLabel(initial_folder or "(none selected)")
        self.folder_label.setWordWrap(True)
        folder_row.addWidget(self.folder_label, stretch=1)
        pick_btn = QPushButton("Choose folder…")
        pick_btn.clicked.connect(self._pick_folder)
        folder_row.addWidget(pick_btn)
        layout.addRow("Training images", folder_row)

        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 10_000)
        self.epochs_spin.setValue(initial_epochs)
        layout.addRow("Epochs (autoencoder)", self.epochs_spin)

        if retrain_mode:
            self.pick_new_data = QCheckBox("Pick a new training-image folder")
            self.pick_new_data.setChecked(False)
            layout.addRow("", self.pick_new_data)
        else:
            self.pick_new_data = None

    def set_epochs_enabled(self, enabled: bool) -> None:
        self.epochs_spin.setEnabled(enabled)

    def _pick_folder(self) -> None:
        start = self._folder_path or str(app_base_dir())
        folder = QFileDialog.getExistingDirectory(self, "Training images", start)
        if folder:
            self._folder_path = folder
            self.folder_label.setText(folder)

    def source_data_path(self) -> str:
        return self._folder_path

    def validate_and_build_params(
        self,
        *,
        method_id: str,
        record_id: str | None,
    ) -> tuple[list[str], dict]:
        if not self._folder_path:
            raise ValueError("Training folder is required.")
        image_paths = self._view_model.collect_training_images(self._folder_path)
        params: dict = {}
        if record_id:
            params["model_id"] = record_id
        if method_id == "autoencoder":
            params["epochs"] = self.epochs_spin.value()
        return image_paths, params


class _ObjectDetectionTrainPage(QWidget):
    """Stacked train-dialog page for YOLO object detection."""

    _IMG_SIZES = (320, 640, 1280)
    _DETECT_VARIANTS = (
        ("YOLOv8 nano", "yolov8n"),
        ("YOLOv8 small", "yolov8s"),
        ("YOLOv8 medium", "yolov8m"),
        ("YOLO11 nano", "yolo11n"),
        ("YOLO11 small", "yolo11s"),
        ("YOLO11 medium", "yolo11m"),
    )
    _OBB_VARIANTS = (
        ("YOLO11 OBB nano", "yolo11n-obb"),
        ("YOLO11 OBB small", "yolo11s-obb"),
        ("YOLO11 OBB medium", "yolo11m-obb"),
    )
    _SEG_VARIANTS = (
        ("YOLO11 Seg nano", "yolo11n-seg"),
        ("YOLO11 Seg small", "yolo11s-seg"),
        ("YOLO11 Seg medium", "yolo11m-seg"),
    )
    _CLS_VARIANTS = (
        ("YOLO11 Cls nano", "yolo11n-cls"),
        ("YOLO11 Cls small", "yolo11s-cls"),
        ("YOLO11 Cls medium", "yolo11m-cls"),
    )
    _VALID_TASKS = ("detect", "obb", "segment", "classify")

    def __init__(
        self,
        *,
        initial_folder: str = "",
        initial_classes: list[str] | None = None,
        initial_epochs: int = 50,
        initial_img_size: int = 640,
        initial_model_variant: str = "yolov8n",
        initial_task: str = "detect",
        retrain_mode: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self._folder_path = initial_folder

        layout = QFormLayout(self)
        folder_row = QHBoxLayout()
        self.folder_label = QLabel(initial_folder or "(none selected)")
        self.folder_label.setWordWrap(True)
        folder_row.addWidget(self.folder_label, stretch=1)
        pick_btn = QPushButton("Choose dataset folder…")
        pick_btn.clicked.connect(self._pick_folder)
        folder_row.addWidget(pick_btn)
        layout.addRow("Dataset folder", folder_row)
        dataset_hint = QLabel(
            "YOLO dataset root with labeled images (images/train + labels/train). "
            "data.yaml is created automatically at training time when missing. "
            "MVTec AD folders (train/good) are for Anomaly Detection only."
        )
        dataset_hint.setWordWrap(True)
        layout.addRow("", dataset_hint)

        self.classes_edit = QLineEdit(
            ", ".join(initial_classes or [])
        )
        self.classes_edit.setPlaceholderText("e.g. screw, nut, washer")
        layout.addRow("Classes", self.classes_edit)

        self.task_combo = QComboBox()
        self.task_combo.addItem("Detect (axis-aligned)", "detect")
        self.task_combo.addItem("OBB (oriented, axis angle)", "obb")
        self.task_combo.addItem("Segment (instance masks)", "segment")
        self.task_combo.addItem("Classify (whole image)", "classify")
        task_index = self.task_combo.findData(
            initial_task if initial_task in self._VALID_TASKS else "detect"
        )
        self.task_combo.setCurrentIndex(task_index if task_index >= 0 else 0)
        self.task_combo.currentIndexChanged.connect(self._on_task_changed)
        layout.addRow("Task", self.task_combo)
        self.task_hint = QLabel()
        self.task_hint.setWordWrap(True)
        layout.addRow("", self.task_hint)
        self._update_task_hint()

        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 10_000)
        self.epochs_spin.setValue(initial_epochs)
        layout.addRow("Epochs", self.epochs_spin)

        self.img_size_combo = QComboBox()
        for size in self._IMG_SIZES:
            self.img_size_combo.addItem(str(size), size)
        size_index = self.img_size_combo.findData(initial_img_size)
        self.img_size_combo.setCurrentIndex(size_index if size_index >= 0 else 1)
        layout.addRow("Image size", self.img_size_combo)

        self.model_variant_combo = QComboBox()
        self._populate_model_variants(initial_model_variant)
        layout.addRow("Model variant", self.model_variant_combo)

        if retrain_mode:
            self.pick_new_data = QCheckBox("Pick a new dataset folder")
            self.pick_new_data.setChecked(False)
            layout.addRow("", self.pick_new_data)
        else:
            self.pick_new_data = None

    def _current_task(self) -> str:
        return str(self.task_combo.currentData() or "detect")

    def _variant_options(self) -> tuple[tuple[str, str], ...]:
        return {
            "obb": self._OBB_VARIANTS,
            "segment": self._SEG_VARIANTS,
            "classify": self._CLS_VARIANTS,
        }.get(self._current_task(), self._DETECT_VARIANTS)

    def _populate_model_variants(self, preferred_variant: str = "") -> None:
        current = preferred_variant or str(self.model_variant_combo.currentData() or "")
        self.model_variant_combo.blockSignals(True)
        self.model_variant_combo.clear()
        for label, variant in self._variant_options():
            self.model_variant_combo.addItem(label, variant)
        variant_index = self.model_variant_combo.findData(current)
        if variant_index < 0:
            variant_index = 0
        self.model_variant_combo.setCurrentIndex(variant_index)
        self.model_variant_combo.blockSignals(False)

    def _update_task_hint(self) -> None:
        task = self._current_task()
        hints = {
            "obb": "OBB outputs oriented boxes with axis angles. "
                   "Labels must be YOLO-OBB format (9 values per line).",
            "segment": "Segment outputs pixel masks drawn on the result image. "
                       "Dataset uses Ultralytics segmentation polygon labels.",
            "classify": "Classify predicts one class for the whole image (good/bad, etc.). "
                        "Dataset is an ImageFolder: train/ and val/ each with one "
                        "subfolder per class. 'Classes' below is ignored — folder names win.",
            "detect": "Detect outputs axis-aligned boxes only — the angle column stays "
                      "empty (—°). Switch Task above for OBB / Segment / Classify.",
        }
        self.task_hint.setText(hints.get(task, hints["detect"]))

    def _on_task_changed(self) -> None:
        self._update_task_hint()
        self._populate_model_variants()

    def _pick_folder(self) -> None:
        start = self._folder_path or str(app_base_dir())
        folder = QFileDialog.getExistingDirectory(self, "YOLO dataset folder", start)
        if folder:
            self._folder_path = folder
            self.folder_label.setText(folder)

    def source_data_path(self) -> str:
        return self._folder_path

    def validate_and_build_params(
        self,
        *,
        record_id: str | None,
    ) -> tuple[list[str], dict]:
        from core.tools.yolo_trainer import validate_yolo_dataset_path

        if not self._folder_path:
            raise ValueError("Dataset folder is required.")
        classes = [part.strip() for part in self.classes_edit.text().split(",") if part.strip()]
        if not classes:
            raise ValueError("At least one class name is required.")
        try:
            validate_yolo_dataset_path(
                self._folder_path,
                classes=classes,
                task=self._current_task(),
            )
        except FileNotFoundError as exc:
            raise ValueError(str(exc)) from exc
        params: dict = {
            "dataset_path": self._folder_path,
            "classes": classes,
            "epochs": self.epochs_spin.value(),
            "img_size": int(self.img_size_combo.currentData()),
            "model_variant": str(self.model_variant_combo.currentData()),
            "task": self._current_task(),
        }
        if record_id:
            params["model_id"] = record_id
        return [], params


class TrainModelDialog(QDialog):
    """Collect Train New / Retrain parameters from the user."""

    def __init__(
        self,
        *,
        view_model: ModelsTabViewModel,
        parent=None,
        exclude_record_id: str | None = None,
        initial_name: str = "",
        initial_module: str = DEFAULT_MODULE,
        initial_method: str = "patchwork",
        initial_folder: str = "",
        initial_epochs: int = 50,
        initial_classes: list[str] | None = None,
        initial_img_size: int = 640,
        initial_model_variant: str = "yolov8n",
        initial_task: str = "detect",
        title: str = "Train Model",
        retrain_mode: bool = False,
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.resize(520, 420)
        self._view_model = view_model
        self._exclude_record_id = exclude_record_id
        self._retrain_mode = retrain_mode

        initial_module = view_model.normalize_module(initial_module)
        initial_method = view_model.normalize_method(initial_module, initial_method)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.name_edit = QLineEdit(initial_name)
        form.addRow("Name", self.name_edit)

        self.module_combo = QComboBox()
        self._module_ids: list[str] = []
        for module_id in view_model.list_trainable_modules():
            self._module_ids.append(module_id)
            self.module_combo.addItem(view_model.module_display_name(module_id), module_id)
        module_index = self.module_combo.findData(initial_module)
        if module_index >= 0:
            self.module_combo.setCurrentIndex(module_index)
        form.addRow("Module", self.module_combo)

        self.method_combo = QComboBox()
        form.addRow("Method", self.method_combo)

        self._module_pages: dict[str, QWidget] = {}
        self.stack = QStackedWidget()
        for module_id in self._module_ids:
            if module_id == "anomaly_detection":
                page = _AnomalyDetectionTrainPage(
                    view_model=view_model,
                    initial_folder=initial_folder,
                    initial_epochs=initial_epochs,
                    retrain_mode=retrain_mode,
                )
            elif module_id == "object_detection":
                page = _ObjectDetectionTrainPage(
                    initial_folder=initial_folder,
                    initial_classes=initial_classes,
                    initial_epochs=initial_epochs,
                    initial_img_size=initial_img_size,
                    initial_model_variant=initial_model_variant,
                    initial_task=initial_task,
                    retrain_mode=retrain_mode,
                )
            else:
                page = QWidget()
            self.stack.addWidget(page)
            self._module_pages[module_id] = page
        form.addRow("Training settings", self.stack)

        layout.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.module_combo.currentIndexChanged.connect(self._on_module_changed)
        self.method_combo.currentIndexChanged.connect(
            lambda _i: self._sync_method_dependent_fields()
        )
        self._refresh_methods()
        method_index = self.method_combo.findData(initial_method)
        if method_index >= 0:
            self.method_combo.setCurrentIndex(method_index)
        self._on_module_changed()

    def _current_module_id(self) -> str:
        return str(self.module_combo.currentData() or "")

    def _current_page(self) -> QWidget:
        return self._module_pages[self._current_module_id()]

    def _on_module_changed(self) -> None:
        self._refresh_methods()
        module_id = self._current_module_id()
        if module_id in self._module_ids:
            self.stack.setCurrentIndex(self._module_ids.index(module_id))
        self._sync_method_dependent_fields()

    def _refresh_methods(self) -> None:
        module_id = self.module_combo.currentData()
        if not module_id:
            return
        current = self.method_combo.currentData()
        self.method_combo.blockSignals(True)
        self.method_combo.clear()
        for method_id in self._view_model.methods_for_module(str(module_id)):
            self.method_combo.addItem(
                self._view_model.method_display_name(method_id, module_id=str(module_id)),
                method_id,
            )
        idx = self.method_combo.findData(current)
        if idx >= 0:
            self.method_combo.setCurrentIndex(idx)
        self.method_combo.blockSignals(False)

    def _sync_method_dependent_fields(self) -> None:
        page = self._current_page()
        if isinstance(page, _AnomalyDetectionTrainPage):
            page.set_epochs_enabled(str(self.method_combo.currentData() or "") == "autoencoder")

    def _accept_if_valid(self) -> None:
        try:
            self.build_config()
        except (ValueError, ModelStoreError) as exc:
            QMessageBox.warning(self, "Train Model", str(exc))
            return
        self.accept()

    def build_config(self, *, record_id: str | None = None) -> TrainConfig:
        name = self.name_edit.text().strip()
        if not name:
            raise ValueError("Model name is required.")

        module_id = self._current_module_id()
        method_id = str(self.method_combo.currentData() or "")
        if not module_id:
            raise ValueError("Module is required.")
        if not method_id:
            raise ValueError("Method is required.")

        duplicate = self._view_model.find_record_by_name(name, exclude_id=self._exclude_record_id)
        if duplicate is not None:
            raise ModelStoreError(f"Model name already exists: {name!r}")

        page = self._current_page()
        if isinstance(page, _AnomalyDetectionTrainPage):
            image_paths, params = page.validate_and_build_params(
                method_id=method_id,
                record_id=record_id,
            )
        elif isinstance(page, _ObjectDetectionTrainPage):
            image_paths, params = page.validate_and_build_params(record_id=record_id)
        else:
            raise ValueError(f"Unsupported training module: {module_id!r}")

        return TrainConfig(
            name=name,
            method=method_id,
            category=module_id,
            image_paths=image_paths,
            params=params,
        )

    def source_data_path(self) -> str:
        page = self._current_page()
        if hasattr(page, "source_data_path"):
            return str(page.source_data_path())
        return ""


class ModelsTab(QWidget):
    help_requested = Signal(str)

    def __init__(
        self,
        *,
        status_callback: Callable[[str], None] | None = None,
        on_registry_changed: Callable[[], None] | None = None,
        view_model: ModelsTabViewModel | None = None,
        models_root_path=None,
        parent=None,
    ):
        super().__init__(parent)
        self._view_model = view_model or ModelsTabViewModel(
            models_root_path=models_root_path,
            parent=self,
        )

        root = QVBoxLayout(self)

        toolbar = QHBoxLayout()
        self.btn_train = QPushButton("Train New…")
        self.btn_retrain = QPushButton("Retrain")
        self.btn_active = QPushButton("Set Active")
        self.btn_delete = QPushButton("Delete")
        for btn in (self.btn_train, self.btn_retrain, self.btn_active, self.btn_delete):
            toolbar.addWidget(btn)
        self.lbl_training = QLabel("")
        self.lbl_training.setVisible(False)
        toolbar.addWidget(self.lbl_training, stretch=1)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setVisible(False)
        toolbar.addWidget(self.progress_bar)
        root.addLayout(toolbar)

        self.table = QTableView()
        self.table_model = ModelTableModel(self)
        self.table_model.bind_view_model(self._view_model)
        self.table.setModel(self.table_model)
        self.table.setSelectionBehavior(QTableView.SelectRows)
        self.table.setSelectionMode(QTableView.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setAlternatingRowColors(True)
        self.table.setMouseTracking(True)
        self.table.entered.connect(self._on_row_hovered)
        self.table.viewport().installEventFilter(self)
        root.addWidget(self.table, stretch=1)

        # Floating help card on hover over a model row.
        self._help_hover = HelpHoverController(self)
        self._help_hover.connect_help(self.help_requested.emit)

        self.btn_train.clicked.connect(self._on_train_new)
        self.btn_retrain.clicked.connect(self._on_retrain)
        self.btn_active.clicked.connect(self._on_set_active)
        self.btn_delete.clicked.connect(self._on_delete)
        self.table.selectionModel().selectionChanged.connect(self._on_table_selection_changed)

        self._view_model.modelsChanged.connect(self._on_models_changed)
        self._view_model.actionsEnabledChanged.connect(self._on_actions_enabled_changed)
        self._view_model.trainingStarted.connect(self._on_training_started)
        self._view_model.trainingProgress.connect(self.progress_bar.setValue)
        self._view_model.trainingMessage.connect(self._on_training_message)
        self._view_model.trainingFinished.connect(self._on_training_finished)
        self._view_model.errorOccurred.connect(self._on_error)
        self._view_model.setActivePromptRequested.connect(self._on_set_active_prompt)
        if status_callback is not None:
            self._view_model.statusMessage.connect(status_callback)
        if on_registry_changed is not None:
            self._view_model.registryChanged.connect(on_registry_changed)

        self._on_models_changed()
        self._on_actions_enabled_changed(self._view_model.actions_enabled)

    def _on_row_hovered(self, index) -> None:
        record = self.table_model.record_at(index.row())
        if record is None:
            return
        from core.help_content import model_topic
        from core.models.modules import normalize_module_id

        topic = model_topic(normalize_module_id(record.category))
        if topic is not None:
            self._help_hover.request_show(
                topic.topic_id, topic.title, topic.summary, QCursor.pos()
            )

    def eventFilter(self, obj, event):
        if obj is self.table.viewport() and event.type() == QEvent.Leave:
            self._help_hover.request_hide()
        return super().eventFilter(obj, event)

    @property
    def view_model(self) -> ModelsTabViewModel:
        return self._view_model

    def running_worker(self):
        return self._view_model.running_worker()

    def _on_models_changed(self) -> None:
        self.table_model.set_records(self._view_model.models)

    def _on_table_selection_changed(self) -> None:
        record = self._selected_record()
        self._view_model.select(record.id if record is not None else "")

    def _selected_record(self):
        indexes = self.table.selectionModel().selectedRows()
        if not indexes:
            return None
        return self.table_model.record_at(indexes[0].row())

    def _on_actions_enabled_changed(self, enabled: bool) -> None:
        for btn in (self.btn_train, self.btn_retrain, self.btn_active, self.btn_delete):
            btn.setEnabled(enabled)

    def _on_training_started(self) -> None:
        self.lbl_training.setVisible(True)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)

    def _on_training_message(self, message: str) -> None:
        self.lbl_training.setText(message)
        self.lbl_training.setVisible(bool(message))

    def _on_training_finished(self, success: bool, message: str) -> None:
        self.lbl_training.clear()
        self.lbl_training.setVisible(False)
        self.progress_bar.setVisible(False)
        if not success:
            QMessageBox.critical(self, "Training Failed", message)

    def _on_error(self, message: str) -> None:
        QMessageBox.warning(self, "Models", message)

    def _on_train_new(self) -> None:
        dialog = TrainModelDialog(parent=self, view_model=self._view_model)
        if dialog.exec() != QDialog.Accepted:
            return
        try:
            record_id = str(uuid.uuid4())
            config = dialog.build_config(record_id=record_id)
        except (ValueError, FileNotFoundError) as exc:
            QMessageBox.warning(self, "Train Model", str(exc))
            return
        self._view_model.train_new(config, source_path=dialog.source_data_path())

    def _on_retrain(self) -> None:
        record = self._selected_record()
        if record is None:
            QMessageBox.information(self, "Retrain", "Select a model row first.")
            return
        if self._view_model.is_training:
            QMessageBox.information(self, "Retrain", "Training is already in progress.")
            return

        initial_epochs = int(record.params.get("epochs", 50))
        dialog = TrainModelDialog(
            parent=self,
            view_model=self._view_model,
            exclude_record_id=record.id,
            initial_name=record.name,
            initial_module=record.category,
            initial_method=record.method,
            initial_folder=record.source_data_path or "",
            initial_epochs=initial_epochs,
            initial_classes=list(record.classes),
            initial_img_size=int(record.params.get("img_size", 640)),
            initial_model_variant=str(record.params.get("model_variant", "yolov8n")),
            initial_task=str(getattr(record, "task", "") or record.params.get("task") or "detect"),
            title=f"Retrain — {record.name}",
            retrain_mode=True,
        )
        if dialog.exec() != QDialog.Accepted:
            return
        try:
            config = dialog.build_config(record_id=record.id)
            source_path = dialog.source_data_path()
        except (ValueError, FileNotFoundError) as exc:
            QMessageBox.warning(self, "Retrain", str(exc))
            return

        self._view_model.retrain(record.id, config, source_path=source_path)

    def _on_set_active(self) -> None:
        record = self._selected_record()
        if record is None:
            QMessageBox.information(self, "Set Active", "Select a model row first.")
            return
        self._view_model.set_active(record.id)

    def _on_set_active_prompt(self, record_id: str, record_name: str, record_key: str) -> None:
        answer = QMessageBox.question(
            self,
            "Set active?",
            f"Training finished for “{record_name}”.\nSet it as the active model for {record_key}?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if answer == QMessageBox.Yes:
            self._view_model.set_active(record_id)

    def _on_delete(self) -> None:
        record = self._selected_record()
        if record is None:
            QMessageBox.information(self, "Delete", "Select a model row first.")
            return
        answer = QMessageBox.question(
            self,
            "Delete Model",
            f"Delete “{record.name}” ({record.key})?\nWeights file is not removed from disk.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        self._view_model.delete(record.id)
