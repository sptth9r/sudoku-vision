"""Reproducible preprocessing for board detection."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np

from core.config import PreprocessingConfig


@dataclass
class PreprocessingResult:
    """Named images retained for inspection and algorithm comparison."""

    gray: np.ndarray
    blurred: np.ndarray
    adaptive_binary: np.ndarray
    otsu_binary: np.ndarray
    intensity_edges: np.ndarray
    binary_edges: np.ndarray
    edges: np.ndarray
    metrics: dict[str, Any] = field(default_factory=dict)


def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError("image 必须是 NumPy 数组")
    if image.size == 0:
        raise ValueError("不能预处理空图像")
    if image.dtype != np.uint8:
        raise ValueError("当前预处理流程要求 uint8 图像")
    if image.ndim == 2:
        return
    if image.ndim == 3 and image.shape[2] in (3, 4):
        return
    raise ValueError("图像必须是灰度、BGR 或 BGRA 格式")


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.copy()
    conversion = cv2.COLOR_BGR2GRAY if image.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
    return cv2.cvtColor(image, conversion)


def _effective_block_size(requested: int, shape: tuple[int, ...]) -> int:
    """Keep adaptive threshold windows valid for unusually small images."""
    smallest_side = min(shape[:2])
    largest_valid = smallest_side if smallest_side % 2 == 1 else smallest_side - 1
    block_size = min(requested, largest_valid)
    if block_size < 3:
        raise ValueError("图像尺寸过小，无法执行自适应阈值")
    return block_size


def preprocess_image(
    image: np.ndarray,
    config: PreprocessingConfig | None = None,
) -> PreprocessingResult:
    """Create grayscale, denoised, binary, and edge representations.

    Binary outputs use white foreground on a black background. This convention
    makes grid contours and later morphology operations explicit and consistent.
    """
    _validate_image(image)
    config = config or PreprocessingConfig()

    gray = _to_gray(image)
    laplacian_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad = float(np.mean(sobel_x * sobel_x + sobel_y * sobel_y))
    if laplacian_variance < config.severe_blur_laplacian_threshold:
        quality_class = "severe_blur"
        selected_kernel = (
            config.severe_blur_kernel_size
            if config.adaptive_blur
            else config.blur_kernel_size
        )
    elif laplacian_variance < config.mild_blur_laplacian_threshold:
        quality_class = "mild_blur"
        selected_kernel = (
            config.mild_blur_kernel_size
            if config.adaptive_blur
            else config.blur_kernel_size
        )
    else:
        quality_class = "sharp"
        selected_kernel = config.blur_kernel_size
    blurred = (
        gray.copy()
        if selected_kernel == 1
        else cv2.GaussianBlur(
            gray,
            (selected_kernel, selected_kernel),
            config.blur_sigma,
        )
    )

    block_size = _effective_block_size(config.adaptive_block_size, gray.shape)
    adaptive_binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        config.adaptive_c,
    )
    otsu_threshold, otsu_binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
    )

    median_intensity = float(np.median(blurred))
    canny_low = int(max(0, (1.0 - config.canny_sigma) * median_intensity))
    canny_high = int(min(255, (1.0 + config.canny_sigma) * median_intensity))
    if canny_high <= canny_low:
        canny_high = min(255, canny_low + 1)
    intensity_edges = cv2.Canny(blurred, canny_low, canny_high)
    binary_edges = cv2.Canny(
        adaptive_binary,
        config.binary_canny_low,
        config.binary_canny_high,
    )
    edges = cv2.bitwise_or(intensity_edges, binary_edges)

    metrics: dict[str, Any] = {
        "parameters": asdict(config),
        "effective_adaptive_block_size": block_size,
        "otsu_threshold": float(otsu_threshold),
        "canny_low": canny_low,
        "canny_high": canny_high,
        "gray_min": int(gray.min()),
        "gray_max": int(gray.max()),
        "gray_mean": float(gray.mean()),
        "laplacian_variance": laplacian_variance,
        "tenengrad": tenengrad,
        "gray_std": float(gray.std()),
        "quality_class": quality_class,
        "selected_blur_kernel_size": selected_kernel,
        "adaptive_foreground_ratio": float(np.count_nonzero(adaptive_binary) / adaptive_binary.size),
        "otsu_foreground_ratio": float(np.count_nonzero(otsu_binary) / otsu_binary.size),
        "intensity_edge_ratio": float(np.count_nonzero(intensity_edges) / intensity_edges.size),
        "binary_edge_ratio": float(np.count_nonzero(binary_edges) / binary_edges.size),
        "combined_edge_ratio": float(np.count_nonzero(edges) / edges.size),
        # Kept for existing manifest consumers.
        "edge_ratio": float(np.count_nonzero(edges) / edges.size),
    }
    return PreprocessingResult(
        gray=gray,
        blurred=blurred,
        adaptive_binary=adaptive_binary,
        otsu_binary=otsu_binary,
        intensity_edges=intensity_edges,
        binary_edges=binary_edges,
        edges=edges,
        metrics=metrics,
    )

