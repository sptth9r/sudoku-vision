"""Tests for grid localization and row-major cell extraction."""

import cv2
import numpy as np
import pytest

from core.data_models import GridGeometry
from core.exceptions import GridNotFoundError
from image_processing.cell_extraction import build_cells_montage, extract_cells
from image_processing.grid_detection import detect_grid_lines, draw_grid_overlay


def _grid_image(size: int = 900, positions: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    positions = positions if positions is not None else np.linspace(0, size - 1, 10, dtype=int)
    image = np.full((size, size, 3), 245, dtype=np.uint8)
    for index, position in enumerate(positions):
        thickness = 7 if index % 3 == 0 else 3
        cv2.line(image, (0, int(position)), (size - 1, int(position)), (15, 15, 15), thickness)
        cv2.line(image, (int(position), 0), (int(position), size - 1), (15, 15, 15), thickness)
    cv2.putText(image, "5", (125, 175), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 5)
    return image, positions.astype(np.int32)


def test_detects_ten_boundaries_in_each_direction() -> None:
    image, expected = _grid_image()
    geometry = detect_grid_lines(image)
    assert geometry.detected
    assert geometry.confidence >= 0.60
    assert len(geometry.horizontal_lines) == 10
    assert len(geometry.vertical_lines) == 10
    assert np.allclose(geometry.horizontal_lines, expected, atol=5)
    assert np.allclose(geometry.vertical_lines, expected, atol=5)


def test_detects_a_slightly_nonuniform_grid() -> None:
    expected = np.array([0, 96, 195, 298, 397, 501, 602, 701, 803, 899])
    image, _ = _grid_image(900, expected)
    geometry = detect_grid_lines(image)
    assert geometry.detected
    assert np.allclose(geometry.horizontal_lines, expected, atol=5)


def test_missing_boundary_is_reported_instead_of_filled() -> None:
    image, positions = _grid_image()
    missing = int(positions[4])
    image[missing - 6 : missing + 7, :] = 245
    geometry = detect_grid_lines(image)
    assert not geometry.detected
    assert 4 in geometry.diagnostics["horizontal"]["missing_indices"]


def test_missing_outer_boundary_is_explicitly_inferred_from_periodicity() -> None:
    image, positions = _grid_image()
    last = int(positions[-1])
    image[last - 8 :, :] = 245
    image[:, last - 8 :] = 245
    geometry = detect_grid_lines(image)
    assert geometry.detected
    assert geometry.horizontal_lines[-1] == image.shape[0] - 1
    assert geometry.vertical_lines[-1] == image.shape[1] - 1
    assert geometry.diagnostics["horizontal"]["inferred_indices"] == [9]
    assert geometry.diagnostics["vertical"]["inferred_indices"] == [9]


def test_extracts_81_row_major_cells_with_inner_margins() -> None:
    image, _ = _grid_image()
    geometry = detect_grid_lines(image)
    cells = extract_cells(image, geometry)
    assert len(cells) == 81
    assert [(cell.row, cell.col) for cell in cells[:10]] == [
        (0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (0, 8), (1, 0)
    ]
    for cell in cells:
        assert cell.raw_image is not None
        assert cell.image.shape[0] < cell.raw_image.shape[0]
        assert cell.image.shape[1] < cell.raw_image.shape[1]
    assert build_cells_montage(cells).shape == (900, 900, 3)
    assert draw_grid_overlay(image, geometry).shape == image.shape


def test_abnormally_wide_line_measurement_cannot_collapse_inner_cell() -> None:
    image, positions = _grid_image()
    geometry = GridGeometry(
        horizontal_lines=positions,
        vertical_lines=positions.copy(),
        confidence=1.0,
        detected=True,
        diagnostics={
            "horizontal": {"widths": [80] * 10},
            "vertical": {"widths": [80] * 10},
        },
    )

    cells = extract_cells(image, geometry)

    for cell in cells:
        assert cell.raw_image is not None
        assert cell.image.shape[0] >= cell.raw_image.shape[0] * 0.55
        assert cell.image.shape[1] >= cell.raw_image.shape[1] * 0.55


def test_cell_extraction_rejects_failed_geometry() -> None:
    geometry = GridGeometry(
        horizontal_lines=np.array([], dtype=np.int32),
        vertical_lines=np.array([], dtype=np.int32),
        confidence=0.0,
        detected=False,
        diagnostics={"failure_reason": "test failure"},
    )
    with pytest.raises(GridNotFoundError):
        extract_cells(np.zeros((100, 100), dtype=np.uint8), geometry)
