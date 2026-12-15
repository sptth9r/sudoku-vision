"""Typed configuration for the Sudoku Vision prototype."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class PathConfig:
    """Filesystem locations used by the command-line prototype."""

    project_root: Path = PROJECT_ROOT
    output_root: Path = PROJECT_ROOT / "outputs"


@dataclass(frozen=True)
class PreprocessingConfig:
    """Parameters for reproducible grayscale preprocessing."""

    blur_kernel_size: int = 5
    blur_sigma: float = 0.0
    adaptive_block_size: int = 31
    adaptive_c: float = 7.0
    canny_sigma: float = 0.33
    binary_canny_low: int = 50
    binary_canny_high: int = 150
    adaptive_blur: bool = True
    severe_blur_laplacian_threshold: float = 15.0
    mild_blur_laplacian_threshold: float = 60.0
    severe_blur_kernel_size: int = 3
    mild_blur_kernel_size: int = 3

    def __post_init__(self) -> None:
        for name in ("blur_kernel_size", "adaptive_block_size"):
            value = getattr(self, name)
            if value < 3 or value % 2 == 0:
                raise ValueError(f"{name} 必须是大于等于 3 的奇数")
        if self.blur_sigma < 0:
            raise ValueError("blur_sigma 不能为负数")
        for name in ("severe_blur_kernel_size", "mild_blur_kernel_size"):
            value = getattr(self, name)
            if value < 1 or value % 2 == 0:
                raise ValueError(f"{name} 必须是正奇数")
        if not (
            0 <= self.severe_blur_laplacian_threshold
            < self.mild_blur_laplacian_threshold
        ):
            raise ValueError("模糊阈值必须满足 0 <= severe < mild")
        if not 0.0 < self.canny_sigma < 1.0:
            raise ValueError("canny_sigma 必须位于 (0, 1)")
        if not 0 <= self.binary_canny_low < self.binary_canny_high <= 255:
            raise ValueError("二值图 Canny 阈值必须满足 0 <= low < high <= 255")


@dataclass(frozen=True)
class BoardConfig:
    """Board detection and rectification defaults."""

    output_size: int = 900
    grid_size: int = 9
    min_board_area_ratio: float = 0.05
    polygon_epsilon_ratio: float = 0.02
    candidate_warp_size: int = 360
    min_grid_score: float = 0.45
    min_confidence: float = 0.60
    min_grid_line_groups: int = 9
    hough_threshold: int = 60
    hough_min_line_length_ratio: float = 0.12
    hough_max_line_gap_ratio: float = 0.025
    hough_cluster_tolerance_ratio: float = 0.016

    def __post_init__(self) -> None:
        if self.output_size <= 1:
            raise ValueError("output_size 必须大于 1")
        if self.grid_size != 9:
            raise ValueError("当前版本只支持标准 9×9 数独")
        if not 0.0 < self.min_board_area_ratio < 1.0:
            raise ValueError("min_board_area_ratio 必须位于 (0, 1)")
        if not 0.005 <= self.polygon_epsilon_ratio <= 0.10:
            raise ValueError("polygon_epsilon_ratio 必须位于 [0.005, 0.10]")
        if self.candidate_warp_size < 180:
            raise ValueError("candidate_warp_size 不能小于 180")
        for name in ("min_grid_score", "min_confidence"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} 必须位于 [0, 1]")
        if not 1 <= self.min_grid_line_groups <= 10:
            raise ValueError("min_grid_line_groups 必须位于 [1, 10]")
        if self.hough_threshold <= 0:
            raise ValueError("hough_threshold 必须为正数")
        for name in (
            "hough_min_line_length_ratio",
            "hough_max_line_gap_ratio",
            "hough_cluster_tolerance_ratio",
        ):
            value = getattr(self, name)
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} 必须位于 (0, 1)")


@dataclass(frozen=True)
class GridConfig:
    """Grid-line detection and cell extraction parameters."""

    grid_size: int = 9
    morphology_kernel_ratio: float = 0.08
    search_window_ratio: float = 0.40
    min_projection_ratio: float = 0.14
    min_confidence: float = 0.60
    max_spacing_cv: float = 0.20
    inner_margin_ratio: float = 0.06
    max_line_margin_ratio: float = 0.15
    min_inner_size_ratio: float = 0.55

    def __post_init__(self) -> None:
        if self.grid_size != 9:
            raise ValueError("当前版本只支持标准 9×9 网格")
        for name in (
            "morphology_kernel_ratio",
            "search_window_ratio",
            "min_projection_ratio",
            "min_confidence",
            "max_spacing_cv",
            "inner_margin_ratio",
            "max_line_margin_ratio",
            "min_inner_size_ratio",
        ):
            value = getattr(self, name)
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} 必须位于 (0, 1)")
        if self.max_line_margin_ratio < self.inner_margin_ratio:
            raise ValueError("max_line_margin_ratio 不能小于 inner_margin_ratio")
        if self.min_inner_size_ratio > 1.0 - 2.0 * self.inner_margin_ratio:
            raise ValueError("min_inner_size_ratio 与固定内边距不兼容")


@dataclass(frozen=True)
class CellProcessingConfig:
    """Grid suppression, component filtering, and blank detection settings."""

    normalized_size: int = 64
    min_component_area_ratio: float = 0.0015
    min_digit_area_ratio: float = 0.012
    min_digit_extent_ratio: float = 0.35
    blank_foreground_ratio: float = 0.012
    texture_blank_min_components: int = 4
    border_touch_ratio: float = 0.65
    border_line_thickness_ratio: float = 0.18
    max_component_extent_ratio: float = 0.82
    digit_padding_ratio: float = 0.12
    artifact_max_area_ratio: float = 0.04
    artifact_max_height_ratio: float = 0.34
    interior_line_extent_ratio: float = 0.55
    interior_line_thickness_ratio: float = 0.10
    corner_artifact_extent_ratio: float = 0.45
    corner_artifact_max_area_ratio: float = 0.10
    border_artifact_min_extent_ratio: float = 0.25
    border_artifact_max_thickness_ratio: float = 0.35
    border_artifact_max_area_ratio: float = 0.06
    blurred_cell_laplacian_threshold: float = 25.0

    def __post_init__(self) -> None:
        if self.normalized_size < 16:
            raise ValueError("normalized_size 不能小于 16")
        for name in (
            "min_component_area_ratio",
            "min_digit_area_ratio",
            "min_digit_extent_ratio",
            "blank_foreground_ratio",
            "border_touch_ratio",
            "border_line_thickness_ratio",
            "max_component_extent_ratio",
            "digit_padding_ratio",
            "artifact_max_area_ratio",
            "artifact_max_height_ratio",
            "interior_line_extent_ratio",
            "interior_line_thickness_ratio",
            "corner_artifact_extent_ratio",
            "corner_artifact_max_area_ratio",
            "border_artifact_min_extent_ratio",
            "border_artifact_max_thickness_ratio",
            "border_artifact_max_area_ratio",
        ):
            value = getattr(self, name)
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} 必须位于 (0, 1)")
        if self.min_component_area_ratio >= self.min_digit_area_ratio:
            raise ValueError("min_component_area_ratio 必须小于 min_digit_area_ratio")
        if self.texture_blank_min_components < 2:
            raise ValueError("texture_blank_min_components 不能小于 2")
        if self.blurred_cell_laplacian_threshold < 0:
            raise ValueError("blurred_cell_laplacian_threshold 不能为负数")


@dataclass(frozen=True)
class TemplateMatchingConfig:
    """Printed-digit template matching and rejection thresholds."""

    template_root: Path = PROJECT_ROOT / "templates" / "printed"
    top_k: int = 3
    min_score: float = 0.48
    min_margin: float = 0.018
    translation_radius: int = 2
    normalized_size: int = 64
    glyph_extent: int = 52

    def __post_init__(self) -> None:
        if not 1 <= self.top_k <= 9:
            raise ValueError("top_k 必须位于 [1, 9]")
        for name in ("min_score", "min_margin"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} 必须位于 [0, 1]")
        if self.translation_radius < 0:
            raise ValueError("translation_radius 不能为负数")
        if self.normalized_size < 16:
            raise ValueError("normalized_size 不能小于 16")
        if not 4 <= self.glyph_extent <= self.normalized_size:
            raise ValueError("glyph_extent 必须位于 [4, normalized_size]")


@dataclass(frozen=True)
class CNNRecognitionConfig:
    """Lightweight printed-digit CNN inference settings."""

    model_path: Path = PROJECT_ROOT / "models" / "printed_digit_cnn_dual_v4.pt"
    input_size: int = 64
    top_k: int = 3
    min_confidence: float = 0.65
    severe_blur_min_confidence: float = 0.60
    min_margin: float = 0.10
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.input_size < 16:
            raise ValueError("CNN input_size 不能小于 16")
        if not 1 <= self.top_k <= 9:
            raise ValueError("CNN top_k 必须位于 [1, 9]")
        for name in (
            "min_confidence",
            "severe_blur_min_confidence",
            "min_margin",
        ):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} 必须位于 [0, 1]")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("CNN device 必须是 auto、cpu 或 cuda")


@dataclass(frozen=True)
class CorrectionConfig:
    """Bounded confidence-aware correction without filling true blank cells."""

    top_k: int = 3
    max_changed_cells: int = 3
    max_auto_change_confidence: float = 0.88
    min_candidate_confidence: float = 0.20
    min_score_gap: float = 0.15
    change_penalty: float = 0.04
    score_epsilon: float = 1e-6
    enable_tentative_constraint_correction: bool = True
    max_tentative_cells: int = 12
    tentative_min_candidate_confidence: float = 0.0

    def __post_init__(self) -> None:
        if not 2 <= self.top_k <= 9:
            raise ValueError("纠错 top_k 必须位于 [2, 9]")
        if not 1 <= self.max_changed_cells <= 8:
            raise ValueError("max_changed_cells 必须位于 [1, 8]")
        if not 1 <= self.max_tentative_cells <= 81:
            raise ValueError("max_tentative_cells 必须位于 [1, 81]")
        for name in (
            "max_auto_change_confidence",
            "min_candidate_confidence",
            "min_score_gap",
            "change_penalty",
            "score_epsilon",
            "tentative_min_candidate_confidence",
        ):
            value = getattr(self, name)
            if value < 0:
                raise ValueError(f"{name} 不能为负数")
        if (
            self.max_auto_change_confidence > 1
            or self.min_candidate_confidence > 1
            or self.tentative_min_candidate_confidence > 1
        ):
            raise ValueError("纠错置信度阈值不能大于1")


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level configuration passed through the future pipeline."""

    paths: PathConfig = field(default_factory=PathConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    board: BoardConfig = field(default_factory=BoardConfig)
    grid: GridConfig = field(default_factory=GridConfig)
    cell_processing: CellProcessingConfig = field(default_factory=CellProcessingConfig)
    template_matching: TemplateMatchingConfig = field(default_factory=TemplateMatchingConfig)
    cnn_recognition: CNNRecognitionConfig = field(default_factory=CNNRecognitionConfig)
    correction: CorrectionConfig = field(default_factory=CorrectionConfig)

