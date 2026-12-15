"""Perspective rectification interface."""

from __future__ import annotations

import numpy as np
import cv2


def order_corners(corners: np.ndarray) -> np.ndarray:
    """Return corners as top-left, top-right, bottom-right, bottom-left."""
    points = np.asarray(corners, dtype=np.float32)
    if points.shape != (4, 2):
        raise ValueError("corners 必须是形状为 (4, 2) 的数组")
    if not np.isfinite(points).all():
        raise ValueError("corners 包含非有限坐标")
    if len(np.unique(points, axis=0)) != 4:
        raise ValueError("四个角点必须互不相同")

    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]
    start = int(np.argmin(ordered.sum(axis=1)))
    ordered = np.roll(ordered, -start, axis=0)

    first_edge = ordered[1] - ordered[0]
    second_edge = ordered[2] - ordered[1]
    cross = float(first_edge[0] * second_edge[1] - first_edge[1] * second_edge[0])
    if cross < 0:
        ordered = ordered[[0, 3, 2, 1]]
    return ordered.astype(np.float32)


def rectify_board(
    image: np.ndarray,
    corners: np.ndarray,
    output_size: int = 900,
) -> np.ndarray:
    """Warp a planar board into a square image using a homography."""
    if not isinstance(image, np.ndarray):
        raise TypeError("image 必须是 NumPy 数组")
    if image.size == 0:
        raise ValueError("不能校正空图像")
    if image.ndim not in (2, 3):
        raise ValueError("image 必须是灰度或多通道图像")
    if output_size <= 1:
        raise ValueError("output_size 必须大于 1")

    _, homography = compute_homography(corners, output_size)
    if image.ndim == 2:
        border_value: int | tuple[int, ...] = 255
    else:
        border_value = tuple(255 for _ in range(image.shape[2]))
    return cv2.warpPerspective(
        image,
        homography,
        (output_size, output_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def compute_homography(
    corners: np.ndarray,
    output_size: int = 900,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate/order corners and compute the board-to-square homography."""
    if output_size <= 1:
        raise ValueError("output_size 必须大于 1")
    ordered = order_corners(corners)
    contour = ordered.reshape((-1, 1, 2))
    if not cv2.isContourConvex(contour):
        raise ValueError("角点不能形成凸四边形")
    area = abs(float(cv2.contourArea(ordered)))
    if area <= 1.0:
        raise ValueError("角点形成的四边形面积过小")
    edge_lengths = np.linalg.norm(np.roll(ordered, -1, axis=0) - ordered, axis=1)
    if float(edge_lengths.min()) <= 1.0:
        raise ValueError("角点之间的边长过小")

    destination = np.array(
        [
            [0, 0],
            [output_size - 1, 0],
            [output_size - 1, output_size - 1],
            [0, output_size - 1],
        ],
        dtype=np.float32,
    )
    homography = cv2.getPerspectiveTransform(ordered, destination)
    if not np.isfinite(homography).all() or abs(float(np.linalg.det(homography))) <= 1e-12:
        raise ValueError("无法从角点计算稳定的单应性矩阵")
    return ordered, homography

