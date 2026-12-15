"""Sudoku Vision desktop main window."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QThread, Qt, QUrl
from PyQt6.QtGui import QDesktopServices, QDragEnterEvent, QDropEvent, QPixmap
from PyQt6.QtWidgets import (
    QComboBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.config import (
    BoardConfig,
    CNNRecognitionConfig,
    PathConfig,
    PipelineConfig,
    TemplateMatchingConfig,
)
from sudoku.manual_correction import ManualCorrectionSession
from sudoku.solver import SudokuSolver
from ui.widgets.image_viewer import ImageViewer
from ui.widgets.sudoku_board import SudokuBoardWidget
from ui.workers import PipelineWorker


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class MainWindow(QMainWindow):
    """First usable GUI around the verified command-line recognition pipeline."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Sudoku Vision")
        self.resize(1480, 900)
        self.setAcceptDrops(True)
        self._input_path: Path | None = None
        self._run_dir: Path | None = None
        self._recognition: dict[str, Any] | None = None
        self._correction: dict[str, Any] | None = None
        self._manual_session: ManualCorrectionSession | None = None
        self._solution: dict[str, Any] | None = None
        self._selected_cell: tuple[int, int] | None = None
        self._quality_warnings: list[str] = []
        self._active_task_id: str | None = None
        self._tasks: dict[str, tuple[QThread, PipelineWorker]] = {}
        self._stage_paths: dict[str, Path] = {}
        self._build_ui()
        self._set_idle_state()

    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_control_panel())
        splitter.addWidget(self._build_image_panel())
        splitter.addWidget(self._build_result_panel())
        splitter.setSizes([250, 720, 470])
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)

        self.log_output = QTextEdit()
        self.log_output.setReadOnly(True)
        self.log_output.setMaximumHeight(170)
        log_dock = QDockWidget("运行日志与诊断", self)
        log_dock.setObjectName("logDock")
        log_dock.setWidget(self.log_output)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, log_dock)

        self.status_label = QLabel("等待导入图片")
        self.progress = QProgressBar()
        self.progress.setFixedWidth(220)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.statusBar().addWidget(self.status_label, 1)
        self.statusBar().addPermanentWidget(self.progress)

    def _build_control_panel(self) -> QWidget:
        panel = QFrame()
        panel.setMinimumWidth(230)
        panel.setMaximumWidth(310)
        layout = QVBoxLayout(panel)

        title = QLabel("Sudoku Vision")
        title.setObjectName("appTitle")
        subtitle = QLabel("数独图像识别原型")
        subtitle.setObjectName("appSubtitle")
        layout.addWidget(title)
        layout.addWidget(subtitle)

        file_group = QGroupBox("输入图片")
        file_layout = QVBoxLayout(file_group)
        self.file_label = QLabel("尚未选择图片")
        self.file_label.setWordWrap(True)
        self.file_info = QLabel("支持 JPG / JPEG / PNG / BMP / WEBP")
        self.file_info.setObjectName("mutedLabel")
        self.import_button = QPushButton("导入图片")
        self.import_button.clicked.connect(self._choose_image)
        file_layout.addWidget(self.file_label)
        file_layout.addWidget(self.file_info)
        file_layout.addWidget(self.import_button)
        layout.addWidget(file_group)

        settings_group = QGroupBox("识别设置")
        settings_layout = QFormLayout(settings_group)
        self.recognizer_combo = QComboBox()
        self.recognizer_combo.addItem("模板匹配", "template")
        self.recognizer_combo.addItem("轻量 CNN", "cnn")
        self.recognizer_combo.addItem("模板 + CNN 整盘路由", "hybrid")
        self.recognizer_combo.addItem("模板 + CNN 逐格融合", "fusion")
        self.recognizer_combo.currentIndexChanged.connect(self._update_mode_controls)
        self.device_combo = QComboBox()
        self.device_combo.addItem("自动", "auto")
        self.device_combo.addItem("CPU", "cpu")
        self.device_combo.addItem("CUDA", "cuda")
        self.output_size_spin = QSpinBox()
        self.output_size_spin.setRange(450, 1600)
        self.output_size_spin.setSingleStep(50)
        self.output_size_spin.setValue(900)
        settings_layout.addRow("识别器", self.recognizer_combo)
        settings_layout.addRow("CNN 设备", self.device_combo)
        settings_layout.addRow("校正尺寸", self.output_size_spin)
        layout.addWidget(settings_group)

        self.start_button = QPushButton("开始识别")
        self.start_button.setObjectName("primaryButton")
        self.start_button.clicked.connect(self._start_recognition)
        self.cancel_button = QPushButton("取消当前任务")
        self.cancel_button.clicked.connect(self._cancel_current_task)
        self.open_output_button = QPushButton("打开输出目录")
        self.open_output_button.clicked.connect(self._open_output_directory)
        self.export_button = QPushButton("导出识别 JSON")
        self.export_button.clicked.connect(self._export_recognition)
        layout.addWidget(self.start_button)
        layout.addWidget(self.cancel_button)
        layout.addWidget(self.open_output_button)
        layout.addWidget(self.export_button)

        future_group = QGroupBox("后续阶段")
        future_layout = QVBoxLayout(future_group)
        self.correction_button = QPushButton("查看约束纠错")
        self.solution_button = QPushButton("求解当前盘面")
        self.correction_button.clicked.connect(self._show_correction_summary)
        self.solution_button.clicked.connect(self._solve_current_board)
        self.correction_button.setEnabled(False)
        self.solution_button.setEnabled(False)
        self.correction_button.setToolTip("查看冲突检测、自动纠错和不确定性信息")
        self.solution_button.setToolTip("求解自动纠错及人工修改后的当前盘面")
        future_layout.addWidget(self.correction_button)
        future_layout.addWidget(self.solution_button)
        layout.addWidget(future_group)
        layout.addStretch(1)
        return panel

    def _build_image_panel(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        header = QHBoxLayout()
        header.addWidget(QLabel("图像与中间结果"))
        self.fit_button = QPushButton("适应窗口")
        self.fit_button.clicked.connect(self._fit_current_image)
        header.addStretch(1)
        header.addWidget(self.fit_button)
        layout.addLayout(header)

        self.image_tabs = QTabWidget()
        self.original_viewer = ImageViewer()
        self.rectified_viewer = ImageViewer()
        self.recognition_viewer = ImageViewer()
        self.stage_viewer = ImageViewer()
        self.image_tabs.addTab(self.original_viewer, "原图")
        self.image_tabs.addTab(self.rectified_viewer, "校正棋盘")
        self.image_tabs.addTab(self.recognition_viewer, "识别图")
        stage_page = QWidget()
        stage_layout = QVBoxLayout(stage_page)
        self.stage_combo = QComboBox()
        self.stage_combo.currentTextChanged.connect(self._show_stage)
        stage_layout.addWidget(self.stage_combo)
        stage_layout.addWidget(self.stage_viewer, 1)
        self.image_tabs.addTab(stage_page, "处理过程")
        layout.addWidget(self.image_tabs, 1)
        return container

    def _build_result_panel(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        panel = QWidget()
        layout = QVBoxLayout(panel)
        result_header = QHBoxLayout()
        result_header.addWidget(QLabel("9×9 识别盘面"))
        self.result_summary = QLabel("尚无结果")
        self.result_summary.setObjectName("mutedLabel")
        result_header.addStretch(1)
        result_header.addWidget(self.result_summary)
        layout.addLayout(result_header)

        self.board_widget = SudokuBoardWidget()
        self.board_widget.cell_selected.connect(self._show_cell_detail)
        layout.addWidget(self.board_widget)

        detail_group = QGroupBox("单元格详情")
        detail_layout = QVBoxLayout(detail_group)
        self.cell_title = QLabel("单击棋盘格查看详情")
        self.cell_detail = QLabel("状态、Top-3候选和拒识原因会显示在这里。")
        self.cell_detail.setWordWrap(True)
        detail_layout.addWidget(self.cell_title)
        detail_layout.addWidget(self.cell_detail)
        manual_row = QHBoxLayout()
        self.manual_value_combo = QComboBox()
        self.manual_value_combo.addItem("采用自动结果", None)
        self.manual_value_combo.addItem("清空该格", 0)
        for digit in range(1, 10):
            self.manual_value_combo.addItem(str(digit), digit)
        self.apply_manual_button = QPushButton("应用手动纠错")
        self.apply_manual_button.clicked.connect(self._apply_manual_edit)
        manual_row.addWidget(self.manual_value_combo, 1)
        manual_row.addWidget(self.apply_manual_button)
        detail_layout.addLayout(manual_row)
        manual_actions = QHBoxLayout()
        self.reset_manual_cell_button = QPushButton("恢复本格")
        self.reset_manual_cell_button.clicked.connect(self._reset_manual_cell)
        self.clear_manual_button = QPushButton("清除全部手动修改")
        self.clear_manual_button.clicked.connect(self._clear_manual_edits)
        manual_actions.addWidget(self.reset_manual_cell_button)
        manual_actions.addWidget(self.clear_manual_button)
        detail_layout.addLayout(manual_actions)
        manual_hint = QLabel(
            "黄色为仍待复核的暂定候选；蓝色为约束纠错或约束唯一确认；"
            "紫色为人工修改；红色表示修改后仍有行、列或宫冲突。"
        )
        manual_hint.setObjectName("mutedLabel")
        manual_hint.setWordWrap(True)
        detail_layout.addWidget(manual_hint)
        thumbs = QHBoxLayout()
        raw_frame, self.raw_thumb = self._make_thumbnail("原始格")
        cleaned_frame, self.cleaned_thumb = self._make_thumbnail("清理后")
        normalized_frame, self.normalized_thumb = self._make_thumbnail("归一化")
        for frame in (raw_frame, cleaned_frame, normalized_frame):
            thumbs.addWidget(frame)
        detail_layout.addLayout(thumbs)
        layout.addWidget(detail_group)
        layout.addStretch(1)
        scroll.setWidget(panel)
        return scroll

    def _make_thumbnail(self, caption: str) -> tuple[QWidget, QLabel]:
        frame = QWidget()
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(2, 2, 2, 2)
        label = QLabel()
        label.setFixedSize(104, 104)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setStyleSheet("background:#222; border:1px solid #555;")
        layout.addWidget(label)
        title = QLabel(caption)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)
        return frame, label

    def _set_idle_state(self) -> None:
        self.start_button.setEnabled(self._input_path is not None)
        self.cancel_button.setEnabled(False)
        self.open_output_button.setEnabled(self._run_dir is not None)
        self.export_button.setEnabled(self._recognition is not None)
        self.correction_button.setEnabled(self._correction is not None)
        self.solution_button.setEnabled(self._manual_session is not None)
        self._update_manual_controls()
        self._update_mode_controls()

    def _update_manual_controls(self) -> None:
        can_edit = self._manual_session is not None and self._selected_cell is not None
        self.manual_value_combo.setEnabled(can_edit)
        self.apply_manual_button.setEnabled(can_edit)
        self.reset_manual_cell_button.setEnabled(can_edit)
        self.clear_manual_button.setEnabled(
            self._manual_session is not None and bool(self._manual_session.edits)
        )

    def _update_mode_controls(self) -> None:
        is_cnn = self.recognizer_combo.currentData() in {"cnn", "hybrid", "fusion"}
        self.device_combo.setEnabled(is_cnn and self._active_task_id is None)

    def _choose_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择数独图片",
            str(PROJECT_ROOT / "dataset" / "sudoku_photos"),
            "图片 (*.jpg *.jpeg *.png *.bmp *.webp)",
        )
        if path:
            self._load_input(Path(path))

    def _load_input(self, path: Path) -> None:
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS or not path.is_file():
            QMessageBox.warning(self, "无法导入", "请选择有效的数独图片文件。")
            return
        self._cancel_current_task(silent=True)
        self._input_path = path.resolve()
        self._run_dir = None
        self._recognition = None
        self._correction = None
        self._manual_session = None
        self._solution = None
        self._selected_cell = None
        self._quality_warnings = []
        self.board_widget.clear_board()
        self.original_viewer.set_image(self._input_path)
        self.rectified_viewer.clear_image()
        self.recognition_viewer.clear_image()
        self.stage_viewer.clear_image()
        self.stage_combo.clear()
        self.file_label.setText(self._input_path.name)
        pixmap = QPixmap(str(self._input_path))
        self.file_info.setText(f"{pixmap.width()} × {pixmap.height()} px\n{self._input_path.parent}")
        self.result_summary.setText("等待识别")
        self.status_label.setText("图片已导入，可以开始识别")
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self._append_log(f"已导入：{self._input_path}")
        self._set_idle_state()

    def _build_config(self) -> PipelineConfig:
        return PipelineConfig(
            paths=PathConfig(output_root=PROJECT_ROOT / "outputs" / "gui"),
            board=BoardConfig(output_size=self.output_size_spin.value()),
            template_matching=TemplateMatchingConfig(
                template_root=PROJECT_ROOT / "templates" / "printed"
            ),
            cnn_recognition=CNNRecognitionConfig(
                model_path=PROJECT_ROOT / "models" / "printed_digit_cnn_dual_v4.pt",
                device=str(self.device_combo.currentData()),
            ),
        )

    def _start_recognition(self) -> None:
        if self._input_path is None or self._active_task_id is not None:
            return
        mode = str(self.recognizer_combo.currentData())
        model_path = PROJECT_ROOT / "models" / "printed_digit_cnn_dual_v4.pt"
        if mode in {"cnn", "hybrid", "fusion"} and not model_path.is_file():
            QMessageBox.critical(
                self,
                "模型缺失",
                "找不到 models/printed_digit_cnn_dual_v4.pt",
            )
            return
        task_id = uuid.uuid4().hex
        thread = QThread(self)
        worker = PipelineWorker(task_id, self._input_path, self._build_config(), mode)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.completed.connect(self._on_pipeline_completed)
        worker.failed.connect(self._on_pipeline_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(lambda task=task_id: self._tasks.pop(task, None))
        self._tasks[task_id] = (thread, worker)
        self._active_task_id = task_id
        self.start_button.setEnabled(False)
        self.import_button.setEnabled(True)
        self.cancel_button.setEnabled(True)
        self.recognizer_combo.setEnabled(False)
        self.device_combo.setEnabled(False)
        self.output_size_spin.setEnabled(False)
        self.progress.setRange(0, 0)
        self.status_label.setText("后台识别中…")
        self._append_log(f"开始任务 {task_id[:8]}，识别器：{mode}")
        thread.start()

    def _cancel_current_task(self, silent: bool = False) -> None:
        task_id = self._active_task_id
        if task_id is None:
            return
        task = self._tasks.get(task_id)
        if task:
            task[1].cancel()
            task[0].requestInterruption()
        self._active_task_id = None
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.status_label.setText("任务已取消；当前底层步骤可能仍在收尾")
        if not silent:
            self._append_log(f"已取消任务 {task_id[:8]}，其结果不会覆盖当前界面")
        self.recognizer_combo.setEnabled(True)
        self.output_size_spin.setEnabled(True)
        self._set_idle_state()

    def _on_pipeline_completed(self, task_id: str, run_dir: str) -> None:
        if task_id != self._active_task_id:
            return
        self._active_task_id = None
        self._run_dir = Path(run_dir)
        self.progress.setRange(0, 100)
        self.progress.setValue(100)
        self.status_label.setText("识别完成")
        self.recognizer_combo.setEnabled(True)
        self.output_size_spin.setEnabled(True)
        self._load_run_result(self._run_dir)
        self._append_log(f"识别完成：{self._run_dir}")
        self._set_idle_state()

    def _on_pipeline_failed(self, task_id: str, message: str, traceback_text: str) -> None:
        if task_id != self._active_task_id:
            return
        self._active_task_id = None
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.status_label.setText("识别失败，请查看诊断日志")
        self.recognizer_combo.setEnabled(True)
        self.output_size_spin.setEnabled(True)
        self._append_log(f"识别失败：{message}\n{traceback_text}")
        QMessageBox.critical(self, "识别失败", message)
        self._set_idle_state()

    def _load_run_result(self, run_dir: Path) -> None:
        recognition_path = run_dir / "recognition.json"
        if not recognition_path.is_file():
            raise FileNotFoundError(f"识别结果不存在：{recognition_path}")
        self._recognition = json.loads(recognition_path.read_text(encoding="utf-8"))
        manifest_path = run_dir / "manifest.json"
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.is_file()
            else {}
        )
        self.open_output_button.setEnabled(True)
        self.export_button.setEnabled(True)
        self.board_widget.set_recognition(self._recognition)
        correction_path = run_dir / "correction.json"
        self._correction = (
            json.loads(correction_path.read_text(encoding="utf-8"))
            if correction_path.is_file()
            else None
        )
        if self._correction is not None:
            self.board_widget.set_correction(self._correction)
            self.correction_button.setEnabled(True)
        self._manual_session = ManualCorrectionSession(
            self._recognition,
            self._correction,
        )
        self.solution_button.setEnabled(True)
        manual_path = run_dir / "manual_correction.json"
        if manual_path.is_file():
            self._manual_session.restore(
                json.loads(manual_path.read_text(encoding="utf-8"))
            )
        self.board_widget.set_manual_correction(self._manual_session.to_dict())
        solution_path = run_dir / "solution.json"
        self._solution = None
        if solution_path.is_file():
            saved_solution = json.loads(solution_path.read_text(encoding="utf-8"))
            if saved_solution.get("input_matrix") == self._manual_session.matrix:
                self._solution = saved_solution
                self.board_widget.set_solution(saved_solution)
        self._quality_warnings = manifest.get("quality_assessment", {}).get("warnings", [])
        self._refresh_result_summary()
        if self._correction is not None:
            self._append_log(
                f"约束纠错：{self._correction.get('message', self._correction.get('status'))}"
            )
        for warning in self._quality_warnings:
            self._append_log(f"质量警告：{warning}")
        rectified = run_dir / "08_rectified_color.png"
        if rectified.is_file():
            self.rectified_viewer.set_image(rectified)
        maps = sorted(run_dir.glob("22_*_recognition_map.png"))
        if maps:
            self.recognition_viewer.set_image(maps[0])
        self._populate_stage_images(run_dir)
        self.image_tabs.setCurrentIndex(2)
        self._update_manual_controls()

    def _refresh_result_summary(self) -> None:
        if self._recognition is None:
            return
        recognized = int(self._recognition.get("recognized_count", 0))
        unknown = int(self._recognition.get("unknown_count", 0))
        blank = int(self._recognition.get("blank_count", 0))
        parts = [f"数字 {recognized}", f"未知 {unknown}", f"空白 {blank}"]
        tentative_digits = int(self._recognition.get("tentative_digit_count", 0))
        tentative_blanks = int(self._recognition.get("tentative_blank_count", 0))
        if tentative_digits or tentative_blanks:
            parts.append(
                f"黄色暂定：数字 {tentative_digits} / 空白 {tentative_blanks}"
            )
        if self._correction is not None:
            status = self._correction.get("status")
            tentative_accepted = int(
                self._correction.get("tentative_correction", {}).get(
                    "accepted_count", 0
                )
            )
            parts.append(
                {
                    "corrected": f"自动纠错 {len(self._correction.get('changes', []))} 格",
                    "unchanged": "无约束冲突",
                    "ambiguous": "自动纠错存在歧义",
                    "unresolved": "自动冲突未解决",
                }.get(status, str(status))
            )
            if tentative_accepted:
                parts.append(f"约束确认黄色 {tentative_accepted} 格")
        if self._manual_session is not None and self._manual_session.edits:
            validation = self._manual_session.validation
            parts.append(
                f"手动 {len(self._manual_session.edits)} 格"
                + ("" if validation.valid else f"（冲突 {len(validation.conflicts)}）")
            )
        if self._solution is not None:
            parts.append(
                {
                    "unique": "唯一解",
                    "solution_found": "已找到解（未检查唯一性）",
                    "multiple": "多解（显示其中一组）",
                    "no_solution": "无解",
                    "invalid": "盘面冲突",
                }.get(self._solution.get("status"), str(self._solution.get("status")))
            )
        if self._quality_warnings:
            parts.append("图像模糊，建议复核")
        self.result_summary.setText(" / ".join(parts))

    def _populate_stage_images(self, run_dir: Path) -> None:
        stages = [
            ("棋盘候选", "06_board_candidates.png"),
            ("角点定位", "07_detected_corners.png"),
            ("校正灰度", "09_rectified_gray.png"),
            ("校正二值", "10_rectified_binary.png"),
            ("网格叠加", "15_grid_overlay.png"),
            ("81格总览", "16_cells_montage.png"),
            ("去除网格线", "17_grid_removed_binary.png"),
            ("去线对比", "18_grid_removal_comparison.png"),
            ("清理后单元格", "19_cleaned_cells_montage.png"),
            ("归一化单元格", "20_normalized_cells_montage.png"),
            ("灰度数字单元格", "20a_grayscale_cells_montage.png"),
            ("单元格状态", "21_cell_state_map.png"),
            ("约束纠错", "23_constraint_correction_map.png"),
        ]
        self._stage_paths = {
            label: run_dir / filename
            for label, filename in stages
            if (run_dir / filename).is_file()
        }
        for path in sorted(
            (run_dir / "diagnostics").glob("candidate_*_grid_overlay.png")
        )[:8]:
            rank = path.stem.split("_")[1]
            self._stage_paths[f"候选 {rank} 网格验证"] = path
        self.stage_combo.blockSignals(True)
        self.stage_combo.clear()
        self.stage_combo.addItems(self._stage_paths.keys())
        self.stage_combo.blockSignals(False)
        if self.stage_combo.count():
            self._show_stage(self.stage_combo.currentText())

    def _show_stage(self, label: str) -> None:
        path = self._stage_paths.get(label)
        if path:
            self.stage_viewer.set_image(path)

    def _show_cell_detail(self, row: int, col: int) -> None:
        if self._recognition is None:
            return
        self._selected_cell = (row, col)
        cell = self.board_widget.cell_payload(row, col) or {
            "row": row,
            "col": col,
            "state": "blank",
            "recognition_mode": self._recognition.get("mode"),
        }
        self.cell_title.setText(f"第 {row + 1} 行，第 {col + 1} 列")
        candidates = cell.get("candidates", [])
        candidate_text = "，".join(
            f"{item['digit']} ({float(item['confidence']):.3f})"
            for item in candidates
        ) or "无候选"
        diagnostics = cell.get("diagnostics", {})
        extra = ""
        if "margin" in diagnostics:
            extra = f"\n候选分差：{float(diagnostics['margin']):.4f}"
        if cell.get("recognition_mode") == "printed_cell_fusion":
            template_info = diagnostics.get("template", {})
            cnn_info = diagnostics.get("cnn", {})
            extra += (
                f"\n融合决策：{diagnostics.get('decision', 'unknown')}"
                f"\n模板 Top-1：{template_info.get('top_digit', '无')}；"
                f"CNN Top-1：{cnn_info.get('top_digit', '无')}"
                f"\n融合分差：{float(diagnostics.get('fusion_margin', 0.0)):.4f}"
            )
        if cell.get("state") == "unknown":
            suggested = int(cell.get("suggested_digit") or 0)
            suggestion_text = str(suggested) if suggested else "空白"
            source_text = (
                "最大候选"
                if cell.get("suggestion_source") == "largest_candidate"
                else "无候选回退"
            )
            extra += f"\n黄色暂定值：{suggestion_text}（{source_text}，未写入正式矩阵）"
        correction = cell.get("correction")
        if correction:
            if correction.get("change_type") == "tentative_constraint_acceptance":
                extra += (
                    f"\n约束确认：{correction['corrected_digit']}"
                    f"（黄色候选第 {correction['candidate_rank']} 名；"
                    "其余候选冲突或导致无解）"
                )
            else:
                extra += (
                    f"\n约束纠错：{correction['original_digit']} → "
                    f"{correction['corrected_digit']}"
                    f"（候选第 {correction['candidate_rank']} 名）"
                )
        elif cell.get("constraint_conflict"):
            extra += "\n约束状态：该格涉及尚未自动解决的重复冲突"
        manual = cell.get("manual_correction")
        if manual:
            value_text = str(manual["manual_value"]) if manual["manual_value"] else "空白"
            extra += f"\n人工纠错：{manual['base_value'] or '空白'} → {value_text}"
        if cell.get("solver_digit") is not None:
            extra += f"\n求解器填入：{cell['solver_digit']}（非图像识别结果）"
        self.cell_detail.setText(
            f"状态：{cell.get('state')}\n"
            f"识别模式：{cell.get('recognition_mode')}\n"
            f"Top-3：{candidate_text}{extra}"
        )
        self.manual_value_combo.setCurrentIndex(0)
        if manual:
            index = self.manual_value_combo.findData(int(manual["manual_value"]))
            if index >= 0:
                self.manual_value_combo.setCurrentIndex(index)
        self._update_manual_controls()
        if self._run_dir is None:
            return
        name = f"r{row:02d}_c{col:02d}.png"
        self._set_thumbnail(self.raw_thumb, self._run_dir / "cells" / "raw" / name)
        self._set_thumbnail(self.cleaned_thumb, self._run_dir / "cells" / "cleaned" / name)
        self._set_thumbnail(self.normalized_thumb, self._run_dir / "cells" / "normalized" / name)

    def _apply_manual_edit(self) -> None:
        if self._manual_session is None or self._selected_cell is None:
            return
        row, col = self._selected_cell
        value = self.manual_value_combo.currentData()
        if value is None:
            self._manual_session.reset_cell(row, col)
        else:
            self._manual_session.set_cell(row, col, int(value))
        self._save_manual_correction()
        self._show_cell_detail(row, col)

    def _reset_manual_cell(self) -> None:
        if self._manual_session is None or self._selected_cell is None:
            return
        row, col = self._selected_cell
        self._manual_session.reset_cell(row, col)
        self._save_manual_correction()
        self._show_cell_detail(row, col)

    def _clear_manual_edits(self) -> None:
        if self._manual_session is None or not self._manual_session.edits:
            return
        answer = QMessageBox.question(
            self,
            "清除手动修改",
            "确定恢复全部自动识别/自动纠错结果吗？",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._manual_session.clear()
        self._save_manual_correction()
        if self._selected_cell is not None:
            self._show_cell_detail(*self._selected_cell)

    def _save_manual_correction(self) -> None:
        if self._manual_session is None or self._run_dir is None:
            return
        payload = self._manual_session.to_dict()
        self._solution = None
        manual_path = self._run_dir / "manual_correction.json"
        manual_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.board_widget.set_manual_correction(payload)
        self._refresh_result_summary()
        self._update_manual_controls()
        conflict_count = int(payload["validation"].get("conflict_count", 0))
        self.status_label.setText(
            f"手动纠错已保存：{len(payload['edits'])} 格，约束冲突 {conflict_count} 项"
        )
        self._append_log(
            f"手动纠错已保存：{manual_path}（{len(payload['edits'])} 格，"
            f"冲突 {conflict_count} 项）"
        )

    def _solve_current_board(self) -> None:
        if self._manual_session is None or self._run_dir is None:
            return
        result = SudokuSolver().solve(self._manual_session.matrix, max_solutions=2)
        self._solution = result
        solution_path = self._run_dir / "solution.json"
        solution_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.board_widget.set_solution(result)
        self._refresh_result_summary()
        status_text = {
            "unique": "唯一解",
            "solution_found": "已找到解（未检查唯一性）",
            "multiple": "至少两个解，已显示其中一组",
            "no_solution": "无解",
            "invalid": "当前盘面存在冲突",
        }.get(result["status"], result["status"])
        self.status_label.setText(f"求解完成：{status_text}")
        self._append_log(
            f"数独求解：{result['message']}；节点 {result['search_nodes']}；"
            f"耗时 {float(result['elapsed_ms']):.2f} ms"
        )
        solution_note = (
            "棋盘已显示其中一组有效解；它不是唯一答案。\n\n"
            if result["status"] == "multiple" else "\n"
        )
        QMessageBox.information(
            self,
            "数独求解结果",
            f"{result['message']}\n{solution_note}"
            f"给定数字：{result['given_count']}\n"
            f"搜索节点：{result['search_nodes']}\n"
            f"约束传播填入：{result['propagated_assignments']}\n"
            f"耗时：{float(result['elapsed_ms']):.2f} ms\n\n"
            "青绿色数字为求解器填入，不属于图像识别结果。",
        )

    def _show_correction_summary(self) -> None:
        if self._correction is None:
            return
        result = self._correction
        conflicts = result.get("validation_before", {}).get("conflicts", [])
        changes = result.get("changes", [])
        tentative = result.get("tentative_correction", {})
        tentative_changes = [
            change
            for change in changes
            if change.get("change_type") == "tentative_constraint_acceptance"
        ]
        conflict_changes = [
            change
            for change in changes
            if change.get("change_type") != "tentative_constraint_acceptance"
        ]
        lines = [
            str(result.get("message", "")),
            f"纠错前冲突：{len(conflicts)} 项",
            f"冲突数字纠错：{len(conflict_changes)} 格",
            f"黄色候选约束确认：{len(tentative_changes)} 格",
            f"黄色候选仍待复核：{len(tentative.get('remaining_cells', []))} 格",
        ]
        if changes:
            lines.append("")
            lines.append("变更记录：")
            for change in changes:
                lines.append(
                    f"第 {int(change['row']) + 1} 行第 {int(change['col']) + 1} 列："
                    + (
                        f"约束确认黄色候选 {change['corrected_digit']}，"
                        if change.get("change_type")
                        == "tentative_constraint_acceptance"
                        else f"{change['original_digit']} → {change['corrected_digit']}，"
                    )
                    + f"候选排名 {change['candidate_rank']}"
                )
        proposed = result.get("proposed_changes", [])
        if proposed:
            lines.extend(["", "检测到可行方案，但因分数接近而未自动采用。"])
        search = result.get("search", {})
        lines.extend(
            [
                "",
                f"搜索节点：{search.get('explored_nodes', 0)}",
                f"合法候选盘面：{search.get('valid_assignments', 0)}",
                f"黄色候选可解性检查：{tentative.get('solver_checks', 0)} 次",
                "说明：只确认带图像候选的黄色格；真正空白格不会被当作识别数字填写。",
            ]
        )
        QMessageBox.information(self, "约束纠错结果", "\n".join(lines))

    @staticmethod
    def _set_thumbnail(label: QLabel, path: Path) -> None:
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            label.clear()
            return
        label.setPixmap(
            pixmap.scaled(
                label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def _fit_current_image(self) -> None:
        index = self.image_tabs.currentIndex()
        viewers = {
            0: self.original_viewer,
            1: self.rectified_viewer,
            2: self.recognition_viewer,
            3: self.stage_viewer,
        }
        viewer = viewers.get(index)
        if viewer:
            viewer.fit_image()

    def _open_output_directory(self) -> None:
        if self._run_dir:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._run_dir)))

    def _export_recognition(self) -> None:
        if self._run_dir is None or self._recognition is None:
            return
        destination, _ = QFileDialog.getSaveFileName(
            self,
            "导出识别结果",
            str(PROJECT_ROOT / "recognition.json"),
            "JSON (*.json)",
        )
        if destination:
            shutil.copy2(self._run_dir / "recognition.json", destination)
            self._append_log(f"已导出：{destination}")

    def _append_log(self, message: str) -> None:
        self.log_output.append(message)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802 - Qt API
        urls = event.mimeData().urls()
        if urls and Path(urls[0].toLocalFile()).suffix.lower() in SUPPORTED_EXTENSIONS:
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802 - Qt API
        urls = event.mimeData().urls()
        if urls:
            self._load_input(Path(urls[0].toLocalFile()))
            event.acceptProposedAction()
