"""Tests for contour geometry and Sudoku-grid validation."""

import cv2
import numpy as np

from image_processing.board_detection import (
    detect_sudoku_board,
    draw_board_candidates,
    draw_hough_lines,
    draw_selected_board,
)
from image_processing.perspective import order_corners


def _board(size: int = 540) -> np.ndarray:
    image = np.full((size, size, 3), 245, dtype=np.uint8)
    positions = np.linspace(4, size - 5, 10, dtype=int)
    for index, position in enumerate(positions):
        thickness = 5 if index % 3 == 0 else 2
        cv2.line(image, (positions[0], position), (positions[-1], position), (20, 20, 20), thickness)
        cv2.line(image, (position, positions[0]), (position, positions[-1]), (20, 20, 20), thickness)
    return image


def test_order_corners_is_stable_for_shuffled_points() -> None:
    points = np.array([[90, 80], [10, 10], [10, 90], [80, 20]], dtype=np.float32)
    ordered = order_corners(points[[2, 0, 3, 1]])
    expected = np.array([[10, 10], [80, 20], [90, 80], [10, 90]], dtype=np.float32)
    assert np.allclose(ordered, expected)


def test_detects_a_complete_synthetic_grid() -> None:
    image = _board()
    detection = detect_sudoku_board(image)

    assert detection.detected
    assert detection.corners is not None
    assert detection.corners.shape == (4, 2)
    assert detection.confidence >= 0.60
    assert detection.diagnostics["selected_scores"]["grid_score"] >= 0.45


def test_detects_a_perspective_grid() -> None:
    board = _board(450)
    canvas_size = 620
    source = np.array([[0, 0], [449, 0], [449, 449], [0, 449]], dtype=np.float32)
    target = np.array([[90, 60], [540, 100], [575, 555], [55, 525]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(source, target)
    canvas = cv2.warpPerspective(board, matrix, (canvas_size, canvas_size), borderValue=(255, 255, 255))

    detection = detect_sudoku_board(canvas)

    assert detection.detected
    assert detection.corners is not None
    mean_error = np.linalg.norm(detection.corners - target, axis=1).mean()
    assert mean_error < 20


def test_rejects_a_blank_rectangle_without_internal_grid() -> None:
    image = np.full((400, 500, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (30, 40), (470, 360), (0, 0, 0), 5)
    detection = detect_sudoku_board(image)
    assert not detection.detected
    assert detection.corners is None
    assert "failure_reason" in detection.diagnostics


def test_debug_overlays_preserve_image_shape() -> None:
    image = _board(360)
    detection = detect_sudoku_board(image)
    assert draw_board_candidates(image, detection).shape == image.shape
    assert draw_hough_lines(image, detection).shape == image.shape
    assert draw_selected_board(image, detection).shape == image.shape


def test_hough_fallback_handles_broken_border_and_clutter() -> None:
    board = _board(450)
    # Break the four outer borders so contour approximation cannot rely on one
    # closed board polygon while retaining long-line evidence.
    board[0:12, 170:280] = 245
    board[-12:, 170:280] = 245
    board[170:280, 0:12] = 245
    board[170:280, -12:] = 245
    canvas = np.full((760, 900, 3), 235, dtype=np.uint8)
    source = np.array([[0, 0], [449, 0], [449, 449], [0, 449]], dtype=np.float32)
    target = np.array([[130, 120], [720, 170], [750, 690], [90, 650]], dtype=np.float32)
    warped = cv2.warpPerspective(board, cv2.getPerspectiveTransform(source, target), (900, 760))
    mask = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) > 0
    canvas[mask] = warped[mask]
    cv2.line(canvas, (0, 50), (899, 80), (30, 30, 30), 5)
    cv2.line(canvas, (0, 730), (899, 710), (30, 30, 30), 5)

    detection = detect_sudoku_board(canvas)

    assert detection.detected
    assert detection.corners is not None
    mean_error = np.linalg.norm(detection.corners - target, axis=1).mean()
    assert mean_error < 35
