"""Remove detected Sudoku grid lines while preserving local digit strokes."""

from __future__ import annotations

import cv2
import numpy as np


def remove_grid_lines(
    binary_image: np.ndarray,
    line_mask: np.ndarray,
    preserve_strokes: bool = True,
) -> np.ndarray:
    """Suppress only pixels supported by an explicit long-line mask.

    Both inputs use white foreground on black background. A small closing is
    optionally applied after subtraction to bridge one-pixel stroke gaps.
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
    """Create a labeled before/mask/after image for visual verification."""
    if before.shape != line_mask.shape or before.shape != after.shape:
        raise ValueError("对比图的三个输入必须同形状")
    panels: list[np.ndarray] = []
    for label, image in (("BEFORE", before), ("GRID MASK", line_mask), ("AFTER", after)):
        panel = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(panel, (0, 0), (150, 28), (255, 255, 255), -1)
        cv2.putText(panel, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
        panels.append(panel)
    return np.hstack(panels)
