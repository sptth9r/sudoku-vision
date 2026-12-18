"""用于耗时图像处理任务的后台工作线程。"""

from __future__ import annotations

import traceback
from pathlib import Path

from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

from core.config import PipelineConfig
from main import process_image


class PipelineWorker(QObject):
    """在界面线程之外运行现有处理管线。"""

    completed = pyqtSignal(str, str)
    failed = pyqtSignal(str, str, str)
    finished = pyqtSignal()

    def __init__(
        self,
        task_id: str,
        input_path: Path,
        config: PipelineConfig,
        recognition_mode: str,
    ) -> None:
        super().__init__()
        self.task_id = task_id
        self.input_path = input_path
        self.config = config
        self.recognition_mode = recognition_mode
        self._canceled = False

    def cancel(self) -> None:
        self._canceled = True

    @pyqtSlot()
    def run(self) -> None:
        try:
            if self._canceled:
                return
            run_dir = process_image(
                self.input_path,
                self.config,
                run_recognition=True,
                recognition_mode=self.recognition_mode,
            )
            if not self._canceled:
                self.completed.emit(self.task_id, str(run_dir))
        except Exception as exc:  # 界面必须展示算法诊断信息。
            if not self._canceled:
                self.failed.emit(self.task_id, str(exc), traceback.format_exc())
        finally:
            self.finished.emit()
