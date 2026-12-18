"""保存每次管线运行中可复现的中间产物。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from image_processing.image_io import write_image


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^\w.-]+", "_", value, flags=re.UNICODE).strip("._")
    return cleaned or "input"


@dataclass
class ArtifactStore:
    """管理一次处理任务的输出目录和清单。"""

    run_dir: Path
    manifest: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(cls, output_root: Path, input_stem: str) -> "ArtifactStore":
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_dir = output_root / _safe_name(input_stem) / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        store = cls(run_dir=run_dir, manifest={"run_id": run_id})
        store._write_manifest()
        return store

    def save_image(self, name: str, image: np.ndarray) -> Path:
        path = self.run_dir / name
        write_image(path, image)
        return path

    def save_json(self, name: str, value: Any) -> Path:
        """在本次运行目录中保存 UTF-8 编码的 JSON 附属文件。"""
        path = self.run_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(value, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path

    def update_manifest(self, **values: Any) -> None:
        self.manifest.update(values)
        self._write_manifest()

    def _write_manifest(self) -> None:
        path = self.run_dir / "manifest.json"
        path.write_text(
            json.dumps(self.manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

