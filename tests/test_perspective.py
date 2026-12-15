"""Tests for corner ordering, homography, and perspective rectification."""

import itertools

import cv2
import numpy as np
import pytest

from image_processing.perspective import compute_homography, order_corners, rectify_board


def test_all_corner_permutations_have_the_same_order() -> None:
    expected = np.array(
        [[40, 30], [260, 50], [280, 270], [20, 250]],
        dtype=np.float32,
    )
    for permutation in itertools.permutations(expected.tolist()):
        assert np.allclose(order_corners(np.array(permutation)), expected)


def test_homography_maps_ordered_corners_to_output_square() -> None:
    corners = np.array(
        [[35, 45], [270, 20], [290, 275], [15, 250]],
        dtype=np.float32,
    )
    ordered, homography = compute_homography(corners, output_size=300)
    projected = cv2.perspectiveTransform(ordered.reshape(1, -1, 2), homography).reshape(-1, 2)
    expected = np.array([[0, 0], [299, 0], [299, 299], [0, 299]], dtype=np.float32)
    assert np.allclose(projected, expected, atol=1e-3)


def test_rectification_recovers_a_perspective_image() -> None:
    size = 300
    original = np.full((size, size, 3), 255, dtype=np.uint8)
    for position in np.linspace(0, size - 1, 10, dtype=int):
        cv2.line(original, (0, position), (size - 1, position), (0, 0, 0), 3)
        cv2.line(original, (position, 0), (position, size - 1), (0, 0, 0), 3)
    cv2.circle(original, (35, 35), 14, (0, 0, 255), -1)
    cv2.circle(original, (265, 35), 14, (0, 255, 0), -1)

    source = np.array([[0, 0], [299, 0], [299, 299], [0, 299]], dtype=np.float32)
    target = np.array([[80, 50], [390, 80], [420, 410], [45, 380]], dtype=np.float32)
    canvas = cv2.warpPerspective(
        original,
        cv2.getPerspectiveTransform(source, target),
        (480, 460),
        borderValue=(255, 255, 255),
    )
    recovered = rectify_board(canvas, target, output_size=size)

    assert recovered.shape == original.shape
    mean_error = np.abs(recovered.astype(np.int16) - original.astype(np.int16)).mean()
    assert mean_error < 12
    assert recovered[35, 35, 2] > 200
    assert recovered[35, 265, 1] > 200


@pytest.mark.parametrize(
    "corners",
    [
        np.zeros((3, 2), dtype=np.float32),
        np.zeros((4, 2), dtype=np.float32),
        np.array([[0, 0], [1, 0], [2, 0], [3, 0]], dtype=np.float32),
    ],
)
def test_invalid_corner_sets_are_rejected(corners: np.ndarray) -> None:
    with pytest.raises(ValueError):
        compute_homography(corners)

