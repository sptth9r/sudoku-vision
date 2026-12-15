"""Tests for deterministic image preprocessing."""

import numpy as np
import pytest

from core.config import PreprocessingConfig
from image_processing.preprocessing import preprocess_image


def _synthetic_board(size: int = 180) -> np.ndarray:
    image = np.full((size, size, 3), 240, dtype=np.uint8)
    for position in np.linspace(0, size - 1, 10, dtype=int):
        image[max(0, position - 1) : position + 2, :] = 20
        image[:, max(0, position - 1) : position + 2] = 20
    return image


def test_preprocessing_preserves_size_and_produces_binary_images() -> None:
    image = _synthetic_board()
    result = preprocess_image(image)

    for stage in (
        result.gray,
        result.blurred,
        result.adaptive_binary,
        result.otsu_binary,
        result.intensity_edges,
        result.binary_edges,
        result.edges,
    ):
        assert stage.shape == image.shape[:2]
        assert stage.dtype == np.uint8

    assert set(np.unique(result.adaptive_binary)).issubset({0, 255})
    assert set(np.unique(result.otsu_binary)).issubset({0, 255})
    assert set(np.unique(result.edges)).issubset({0, 255})
    assert result.metrics["adaptive_foreground_ratio"] > 0
    assert result.metrics["edge_ratio"] > 0


def test_combined_edges_recover_low_contrast_grid_lines() -> None:
    image = np.full((180, 180), 245, dtype=np.uint8)
    for position in range(0, 180, 20):
        image[:, position : position + 1] = 205
        image[position : position + 1, :] = 205

    result = preprocess_image(image)

    # A faint interior line must remain represented in the final edge map.
    assert np.count_nonzero(result.binary_edges[:, 39:42]) > 0
    assert np.count_nonzero(result.edges[:, 39:42]) > 0
    assert np.all(result.edges >= result.intensity_edges)
    assert np.all(result.edges >= result.binary_edges)


def test_grayscale_and_bgra_inputs_are_supported() -> None:
    gray = np.full((40, 40), 128, dtype=np.uint8)
    bgra = np.dstack([gray, gray, gray, np.full_like(gray, 255)])

    assert preprocess_image(gray).gray.shape == (40, 40)
    assert preprocess_image(bgra).gray.shape == (40, 40)


def test_small_image_uses_a_valid_adaptive_window() -> None:
    image = np.full((15, 17), 127, dtype=np.uint8)
    result = preprocess_image(
        image,
        PreprocessingConfig(adaptive_block_size=31),
    )
    assert result.metrics["effective_adaptive_block_size"] == 15


def test_severely_blurred_image_uses_small_gaussian_kernel() -> None:
    image = np.full((120, 120), 150, dtype=np.uint8)
    cv2 = pytest.importorskip("cv2")
    cv2.putText(image, "8", (35, 85), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 140, 4)
    image = cv2.GaussianBlur(image, (17, 17), 5.0)

    result = preprocess_image(
        image,
        PreprocessingConfig(
            severe_blur_laplacian_threshold=100.0,
            mild_blur_laplacian_threshold=200.0,
            severe_blur_kernel_size=3,
        ),
    )

    assert result.metrics["quality_class"] == "severe_blur"
    assert result.metrics["selected_blur_kernel_size"] == 3
    assert not np.array_equal(result.gray, result.blurred)


def test_mild_blur_uses_smaller_kernel() -> None:
    image = _synthetic_board()
    result = preprocess_image(
        image,
        PreprocessingConfig(
            severe_blur_laplacian_threshold=0.0,
            mild_blur_laplacian_threshold=1e9,
            mild_blur_kernel_size=3,
        ),
    )

    assert result.metrics["quality_class"] == "mild_blur"
    assert result.metrics["selected_blur_kernel_size"] == 3


@pytest.mark.parametrize(
    "image",
    [
        np.array([], dtype=np.uint8),
        np.zeros((10, 10), dtype=np.float32),
        np.zeros((10, 10, 2), dtype=np.uint8),
    ],
)
def test_invalid_images_are_rejected(image: np.ndarray) -> None:
    with pytest.raises((ValueError, TypeError)):
        preprocess_image(image)
