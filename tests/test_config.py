"""Tests for validated prototype configuration."""

import pytest

from core.config import (
    BoardConfig,
    CNNRecognitionConfig,
    CellProcessingConfig,
    PipelineConfig,
    PreprocessingConfig,
    TemplateMatchingConfig,
)


def test_default_pipeline_config_is_valid() -> None:
    config = PipelineConfig()
    assert config.board.output_size == 900
    assert config.board.grid_size == 9


@pytest.mark.parametrize("value", [0, 2, 4])
def test_preprocessing_kernel_must_be_odd(value: int) -> None:
    with pytest.raises(ValueError):
        PreprocessingConfig(blur_kernel_size=value)


@pytest.mark.parametrize("name", ["severe_blur_kernel_size", "mild_blur_kernel_size"])
@pytest.mark.parametrize("value", [0, 2, 4])
def test_adaptive_blur_kernels_must_be_positive_and_odd(name: str, value: int) -> None:
    with pytest.raises(ValueError):
        PreprocessingConfig(**{name: value})


def test_blur_thresholds_must_be_ordered() -> None:
    with pytest.raises(ValueError):
        PreprocessingConfig(
            severe_blur_laplacian_threshold=60.0,
            mild_blur_laplacian_threshold=15.0,
        )


def test_only_standard_sudoku_is_supported() -> None:
    with pytest.raises(ValueError):
        BoardConfig(grid_size=16)


def test_grid_crop_safety_ratios_are_consistent() -> None:
    from core.config import GridConfig

    with pytest.raises(ValueError):
        GridConfig(inner_margin_ratio=0.20, max_line_margin_ratio=0.10)
    with pytest.raises(ValueError):
        GridConfig(inner_margin_ratio=0.10, min_inner_size_ratio=0.90)


@pytest.mark.parametrize("value", [-1, 0, 1])
def test_board_output_size_must_support_a_square(value: int) -> None:
    with pytest.raises(ValueError):
        BoardConfig(output_size=value)


@pytest.mark.parametrize("name", ["min_grid_score", "min_confidence"])
def test_board_scores_are_probabilities(name: str) -> None:
    with pytest.raises(ValueError):
        BoardConfig(**{name: 1.1})


@pytest.mark.parametrize("value", [0.0, 1.0, -0.1])
def test_canny_sigma_must_be_a_fraction(value: float) -> None:
    with pytest.raises(ValueError):
        PreprocessingConfig(canny_sigma=value)


@pytest.mark.parametrize(
    ("low", "high"),
    [(100, 100), (150, 50), (-1, 100), (10, 256)],
)
def test_binary_canny_thresholds_must_be_ordered(low: int, high: int) -> None:
    with pytest.raises(ValueError):
        PreprocessingConfig(binary_canny_low=low, binary_canny_high=high)


def test_cell_normalization_size_has_a_practical_minimum() -> None:
    with pytest.raises(ValueError):
        CellProcessingConfig(normalized_size=8)


def test_template_top_k_cannot_exceed_digit_classes() -> None:
    with pytest.raises(ValueError):
        TemplateMatchingConfig(top_k=10)


def test_cnn_device_is_validated() -> None:
    with pytest.raises(ValueError):
        CNNRecognitionConfig(device="tpu")



