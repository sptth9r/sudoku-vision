"""Tests for pre-recognition cell-state analysis."""

import cv2
import numpy as np

from core.config import CellProcessingConfig
from recognition.blank_detector import analyze_cell, build_cell_state_map


def test_empty_cell_is_blank() -> None:
    analysis = analyze_cell(np.zeros((80, 80), dtype=np.uint8), 0, 0)
    assert analysis.state == "blank"
    assert analysis.is_blank
    assert analysis.normalized_image is None


def test_white_binary_background_is_normalized_to_blank() -> None:
    analysis = analyze_cell(np.full((80, 80), 255, dtype=np.uint8), 0, 0)
    assert analysis.state == "blank"
    assert np.count_nonzero(analysis.cleaned_image) == 0


def test_black_digit_on_white_binary_background_is_preserved() -> None:
    image = np.full((80, 80), 255, dtype=np.uint8)
    cv2.putText(image, "8", (20, 62), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 0, 5)
    analysis = analyze_cell(image, 0, 0)
    assert analysis.state == "digit_candidate"
    assert analysis.normalized_image is not None


def test_oversized_inset_rectangle_is_not_a_digit() -> None:
    image = np.zeros((80, 80), dtype=np.uint8)
    cv2.rectangle(image, (5, 5), (74, 74), 255, 4)
    analysis = analyze_cell(image, 0, 0)
    assert analysis.state == "blank"
    assert any(
        item.get("removed_reason") == "oversized_cell_region"
        for item in analysis.diagnostics["removed_components"]
    )


def test_large_component_is_digit_candidate_and_normalized() -> None:
    image = np.zeros((80, 80), dtype=np.uint8)
    cv2.putText(image, "5", (22, 62), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 255, 5)
    analysis = analyze_cell(image, 2, 3)
    assert analysis.state == "digit_candidate"
    assert analysis.digit_bbox is not None
    assert analysis.normalized_image is not None
    assert analysis.normalized_image.shape == (64, 64)
    assert analysis.normalized_gray_image is not None
    assert analysis.normalized_gray_image.shape == (64, 64)


def test_long_border_fragment_is_removed() -> None:
    image = np.zeros((80, 80), dtype=np.uint8)
    cv2.line(image, (0, 1), (79, 1), 255, 3)
    analysis = analyze_cell(image, 0, 0)
    assert analysis.state == "blank"
    assert np.count_nonzero(analysis.cleaned_image) == 0


def test_broad_digit_touching_border_is_preserved() -> None:
    image = np.zeros((80, 80), dtype=np.uint8)
    cv2.ellipse(image, (12, 40), (20, 28), 0, 0, 360, 255, 5)
    analysis = analyze_cell(image, 0, 0)
    assert analysis.state == "digit_candidate"
    assert np.count_nonzero(analysis.cleaned_image) > 0


def test_distributed_medium_noise_is_classified_as_texture_blank() -> None:
    image = np.zeros((80, 80), dtype=np.uint8)
    for y in (15, 30, 45, 60):
        for x in (15, 35, 55):
            cv2.circle(image, (x, y), 2, 255, -1)
    analysis = analyze_cell(image, 0, 0)
    assert analysis.state == "blank"
    assert analysis.diagnostics["blank_reason"] == "scattered_texture_without_digit_body"


def test_small_icon_sized_component_is_artifact_not_digit() -> None:
    image = np.zeros((80, 80), dtype=np.uint8)
    cv2.rectangle(image, (8, 8), (20, 24), 255, -1)
    analysis = analyze_cell(image, 0, 0)
    assert analysis.state == "artifact"
    assert analysis.is_blank
    assert analysis.diagnostics["artifact_reason"] == "small_non_digit_component"


def test_low_contrast_blurred_digit_uses_enhanced_binary_variant() -> None:
    image = np.full((80, 80), 165, dtype=np.uint8)
    cv2.putText(image, "8", (20, 62), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 125, 5)
    image = cv2.GaussianBlur(image, (5, 5), 1.2)
    analysis = analyze_cell(image, 0, 0)
    assert analysis.state == "digit_candidate"
    assert analysis.normalized_image is not None
    assert analysis.diagnostics["binary_variant"] in {
        "adaptive",
        "adaptive_no_blur",
        "unsharp_adaptive",
        "clahe_adaptive",
        "clahe_otsu",
        "blackhat_otsu",
    }


def test_interior_horizontal_grid_fragment_is_removed() -> None:
    image = np.zeros((80, 80), dtype=np.uint8)
    cv2.line(image, (12, 39), (68, 39), 255, 3)

    analysis = analyze_cell(image, 0, 0)

    assert analysis.state == "blank"
    assert any(
        item.get("removed_reason") == "interior_horizontal_line"
        for item in analysis.diagnostics["removed_components"]
    )


def test_interior_vertical_grid_fragment_is_removed() -> None:
    image = np.zeros((80, 80), dtype=np.uint8)
    cv2.line(image, (39, 12), (39, 68), 255, 3)

    analysis = analyze_cell(image, 0, 0)

    assert analysis.state == "blank"
    assert any(
        item.get("removed_reason") == "interior_vertical_line"
        for item in analysis.diagnostics["removed_components"]
    )


def test_short_border_slab_is_removed_without_reaching_old_line_threshold() -> None:
    image = np.zeros((80, 80), dtype=np.uint8)
    cv2.rectangle(image, (0, 18), (5, 47), 255, -1)

    analysis = analyze_cell(image, 0, 0)

    assert analysis.state == "blank"
    assert any(
        item.get("removed_reason") == "border_slab_artifact"
        for item in analysis.diagnostics["removed_components"]
    )


def test_sparse_corner_grid_fragment_is_removed() -> None:
    image = np.zeros((80, 80), dtype=np.uint8)
    cv2.line(image, (0, 0), (52, 0), 255, 3)
    cv2.line(image, (0, 0), (0, 52), 255, 3)

    analysis = analyze_cell(image, 0, 0)

    assert analysis.state == "blank"
    assert any(
        item.get("removed_reason") in {
            "elongated_border_line",
            "corner_grid_fragment",
        }
        for item in analysis.diagnostics["removed_components"]
    )


def test_state_map_requires_81_cells() -> None:
    one = analyze_cell(np.zeros((40, 40), dtype=np.uint8), 0, 0)
    try:
        build_cell_state_map([one])
    except ValueError as exc:
        assert "81" in str(exc)
    else:
        raise AssertionError("应拒绝非81格输入")


def test_invalid_component_threshold_order_is_rejected() -> None:
    try:
        CellProcessingConfig(
            min_component_area_ratio=0.02,
            min_digit_area_ratio=0.01,
        )
    except ValueError as exc:
        assert "小于" in str(exc)
    else:
        raise AssertionError("应拒绝倒置的组件阈值")
