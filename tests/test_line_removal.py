"""Tests for explicit Sudoku grid-line suppression."""

import cv2
import numpy as np
import pytest

from image_processing.line_removal import build_removal_comparison, remove_grid_lines


def test_remove_grid_lines_removes_masked_lines_and_keeps_digit() -> None:
    binary = np.zeros((80, 80), dtype=np.uint8)
    mask = np.zeros_like(binary)
    cv2.line(binary, (30, 0), (30, 79), 255, 5)
    cv2.line(mask, (30, 0), (30, 79), 255, 5)
    cv2.putText(binary, "8", (42, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 255, 3)

    cleaned = remove_grid_lines(binary, mask, preserve_strokes=False)

    assert np.count_nonzero(cleaned[:, 27:34]) == 0
    assert np.count_nonzero(cleaned[:, 40:75]) > 0


def test_remove_grid_lines_validates_shape() -> None:
    with pytest.raises(ValueError):
        remove_grid_lines(
            np.zeros((10, 10), dtype=np.uint8),
            np.zeros((8, 8), dtype=np.uint8),
        )


def test_comparison_contains_three_panels() -> None:
    image = np.zeros((20, 30), dtype=np.uint8)
    comparison = build_removal_comparison(image, image, image)
    assert comparison.shape == (20, 90, 3)
