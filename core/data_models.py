"""图像处理模块共用的数据结构约定。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


ImageArray = NDArray[np.uint8]
PointArray = NDArray[np.float32]


@dataclass
class BoardDetection:
    """在输入图像中定位数独棋盘的结果。"""

    corners: PointArray | None
    confidence: float
    detected: bool
    diagnostics: dict[str, Any] = field(default_factory=dict)
    # 排序后的候选保存在内存中，供下游全分辨率
    # 网格验证使用，并单独写入诊断信息。
    candidate_corners: list[PointArray] = field(default_factory=list, repr=False)


@dataclass
class GridGeometry:
    """检测到的十条水平及十条垂直网格边界位置。"""

    horizontal_lines: NDArray[np.int32]
    vertical_lines: NDArray[np.int32]
    confidence: float
    detected: bool
    diagnostics: dict[str, Any] = field(default_factory=dict)
    horizontal_mask: ImageArray | None = field(default=None, repr=False)
    vertical_mask: ImageArray | None = field(default=None, repr=False)


@dataclass
class CellImage:
    """单元格裁剪图及其稳定的行列标识。"""

    row: int
    col: int
    image: ImageArray
    is_blank_candidate: bool = False
    raw_image: ImageArray | None = None
    bounds: tuple[int, int, int, int] | None = None
    inner_bounds: tuple[int, int, int, int] | None = None


@dataclass
class CellAnalysis:
    """用于判定空白、数字候选或未知状态的识别前证据。"""

    row: int
    col: int
    state: str
    is_blank: bool
    blank_confidence: float
    foreground_ratio: float
    largest_component_ratio: float
    component_count: int
    cleaned_image: ImageArray
    normalized_image: ImageArray | None
    normalized_gray_image: ImageArray | None
    digit_bbox: tuple[int, int, int, int] | None
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RecognitionCandidate:
    """一个印刷体数字假设及其未经校准的相似度分数。"""

    digit: int
    confidence: float
    template_name: str


@dataclass
class CellRecognition:
    """与数独约束推理分离保存的识别结果。"""

    row: int
    col: int
    is_blank: bool
    state: str
    candidates: list[RecognitionCandidate]
    predicted_digit: int | None
    recognition_mode: str
    image_index: str
    diagnostics: dict[str, Any] = field(default_factory=dict)

