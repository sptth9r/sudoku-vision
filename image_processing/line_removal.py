"""去除检测到的数独网格线，同时保留局部数字笔画。"""

from __future__ import annotations

import cv2
import numpy as np


def remove_grid_lines(
    binary_image: np.ndarray,
    line_mask: np.ndarray,
    preserve_strokes: bool = True,
) -> np.ndarray:
    """仅抑制显式长线掩膜覆盖的像素。

    两个输入都采用黑底白前景。相减后可选用
    轻微闭运算连接笔画中的单像素断点。
    """
    if not isinstance(binary_image, np.ndarray) or binary_image.size == 0:
        raise ValueError("binary_image 不能为空")
    if binary_image.ndim != 2 or binary_image.dtype != np.uint8:
        raise ValueError("binary_image 必须是二维 uint8 图像")
    if line_mask.shape != binary_image.shape or line_mask.dtype != np.uint8:
        raise ValueError("line_mask 必须与 binary_image 同形状且为 uint8")

    mask = np.where(line_mask > 0, 255, 0).astype(np.uint8)
    cleaned = cv2.bitwise_and(binary_image, cv2.bitwise_not(mask))
    if preserve_strokes:
        cleaned = cv2.morphologyEx(
            cleaned,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )
    return cleaned


def build_removal_comparison(
    before: np.ndarray,
    line_mask: np.ndarray,
    after: np.ndarray,
) -> np.ndarray:
    """生成带标记的处理前、掩膜和处理后对比图。"""
    if before.shape != line_mask.shape or before.shape != after.shape:
        raise ValueError("对比图的三个输入必须同形状")
    panels: list[np.ndarray] = []
    for label, image in (("BEFORE", before), ("GRID MASK", line_mask), ("AFTER", after)):
        panel = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(panel, (0, 0), (150, 28), (255, 255, 255), -1)
        cv2.putText(panel, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
        panels.append(panel)
    return np.hstack(panels)
