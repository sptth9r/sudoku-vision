"""Detect the ten horizontal and ten vertical Sudoku boundaries."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from core.config import GridConfig, PreprocessingConfig
from core.data_models import GridGeometry
from image_processing.preprocessing import PreprocessingResult, preprocess_image


def _validate_binary(binary: np.ndarray) -> None:
    if not isinstance(binary, np.ndarray) or binary.size == 0:
        raise ValueError("网格检测需要非空二值图")
    if binary.ndim != 2 or binary.dtype != np.uint8:
        raise ValueError("网格检测二值图必须是二维 uint8 数组")


def _line_masks_at_scale(
    binary: np.ndarray,
    ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract long lines while reconnecting one- or two-pixel gaps first."""
    height, width = binary.shape
    horizontal_input = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)),
    )
    vertical_input = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)),
    )
    horizontal_length = max(15, int(round(width * ratio)))
    vertical_length = max(15, int(round(height * ratio)))
    horizontal = cv2.morphologyEx(
        horizontal_input,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_length, 1)),
    )
    vertical = cv2.morphologyEx(
        vertical_input,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, vertical_length)),
    )
    return horizontal, vertical


def _extract_line_masks(
    preprocessing: PreprocessingResult,
    config: GridConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fuse adaptive, Otsu, contrast-enhanced, and edge line evidence."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(
        preprocessing.gray
    )
    enhanced = cv2.adaptiveThreshold(
        cv2.GaussianBlur(clahe, (3, 3), 0),
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        7,
    )
    edge_evidence = cv2.dilate(
        preprocessing.edges,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )
    sources = {
        "adaptive": preprocessing.adaptive_binary,
        "otsu": preprocessing.otsu_binary,
        "clahe_adaptive": enhanced,
        "edges": edge_evidence,
    }
    base = config.morphology_kernel_ratio
    ratios = sorted({max(0.025, base * factor) for factor in (0.50, 0.75, 1.0, 1.5)})
    horizontal = np.zeros_like(preprocessing.adaptive_binary)
    vertical = np.zeros_like(preprocessing.adaptive_binary)
    evidence: dict[str, Any] = {"sources": list(sources), "kernel_ratios": ratios}
    for source_name, binary in sources.items():
        source_horizontal = np.zeros_like(binary)
        source_vertical = np.zeros_like(binary)
        for ratio in ratios:
            current_horizontal, current_vertical = _line_masks_at_scale(binary, ratio)
            source_horizontal = cv2.bitwise_or(source_horizontal, current_horizontal)
            source_vertical = cv2.bitwise_or(source_vertical, current_vertical)
        horizontal = cv2.bitwise_or(horizontal, source_horizontal)
        vertical = cv2.bitwise_or(vertical, source_vertical)
        evidence[source_name] = {
            "horizontal_foreground_ratio": float(
                np.count_nonzero(source_horizontal) / source_horizontal.size
            ),
            "vertical_foreground_ratio": float(
                np.count_nonzero(source_vertical) / source_vertical.size
            ),
        }
    return horizontal, vertical, evidence


def _locate_boundaries(
    mask: np.ndarray,
    horizontal: bool,
    config: GridConfig,
) -> tuple[np.ndarray, list[int], list[float], dict[str, Any]]:
    length = mask.shape[0] if horizontal else mask.shape[1]
    span = mask.shape[1] if horizontal else mask.shape[0]
    projection = (
        np.count_nonzero(mask, axis=1).astype(np.float64)
        if horizontal
        else np.count_nonzero(mask, axis=0).astype(np.float64)
    )
    smoothing_width = max(3, int(round(length / 300)))
    if smoothing_width % 2 == 0:
        smoothing_width += 1
    smoothed = np.convolve(
        projection,
        np.ones(smoothing_width, dtype=np.float64) / smoothing_width,
        mode="same",
    )

    expected = np.linspace(0, length - 1, config.grid_size + 1)
    spacing = (length - 1) / config.grid_size
    half_window = max(3, int(round(spacing * config.search_window_ratio)))
    positions: list[int] = []
    position_indices: list[int] = []
    widths: list[int] = []
    strengths: list[float] = []
    missing: list[int] = []
    windows: list[dict[str, Any]] = []

    for line_index, expected_position in enumerate(expected):
        start = max(0, int(round(expected_position)) - half_window)
        end = min(length, int(round(expected_position)) + half_window + 1)
        local = smoothed[start:end]
        peak_index = start + int(np.argmax(local))
        peak_value = float(smoothed[peak_index])
        strength = peak_value / max(span, 1)
        window_record: dict[str, Any] = {
            "index": line_index,
            "expected": float(expected_position),
            "search_start": start,
            "search_end": end - 1,
            "peak": peak_index,
            "strength": strength,
        }
        if strength < config.min_projection_ratio:
            missing.append(line_index)
            windows.append(window_record)
            continue

        group_threshold = max(
            config.min_projection_ratio * span * 0.75,
            peak_value * 0.50,
        )
        group_start = peak_index
        group_end = peak_index
        while group_start > start and smoothed[group_start - 1] >= group_threshold:
            group_start -= 1
        while group_end + 1 < end and smoothed[group_end + 1] >= group_threshold:
            group_end += 1
        indices = np.arange(group_start, group_end + 1, dtype=np.float64)
        weights = smoothed[group_start : group_end + 1]
        center = int(round(float(np.average(indices, weights=weights))))
        positions.append(center)
        position_indices.append(line_index)
        widths.append(group_end - group_start + 1)
        strengths.append(strength)
        window_record.update(
            {
                "group_start": group_start,
                "group_end": group_end,
                "center": center,
            }
        )
        windows.append(window_record)

    inferred: list[int] = []
    inference_records: list[dict[str, Any]] = []
    endpoint_only_missing = bool(missing) and set(missing).issubset({0, config.grid_size})
    observed_positions = np.asarray(positions, dtype=np.float64)
    observed_indices = np.asarray(position_indices, dtype=np.float64)
    if len(observed_positions) >= 2:
        slope, intercept = np.polyfit(observed_indices, observed_positions, 1)
        residuals = observed_positions - (intercept + slope * observed_indices)
        observed_cv = float(np.std(residuals) / max(abs(slope), 1e-6))
    else:
        slope, intercept = spacing, 0.0
        observed_cv = float("inf")
    if (
        endpoint_only_missing
        and len(positions) >= config.grid_size - 1
        and observed_cv <= config.max_spacing_cv
    ):
        fallback_width = int(round(float(np.median(widths)))) if widths else 1
        fallback_strength = float(min(strengths) * 0.5) if strengths else 0.0
        if 0 in missing:
            positions.insert(0, 0)
            position_indices.insert(0, 0)
            widths.insert(0, fallback_width)
            strengths.insert(0, fallback_strength)
            inferred.append(0)
        if config.grid_size in missing:
            positions.append(length - 1)
            position_indices.append(config.grid_size)
            widths.append(fallback_width)
            strengths.append(fallback_strength)
            inferred.append(config.grid_size)

    # Recover at most one weak internal boundary.  A line is never inferred
    # solely from periodicity: the local window must still contain evidence.
    internal_missing = [index for index in missing if index not in {0, config.grid_size}]
    if (
        len(internal_missing) == 1
        and len(positions) == config.grid_size
        and observed_cv <= config.max_spacing_cv * 0.50
    ):
        missing_index = internal_missing[0]
        record = windows[missing_index]
        weak_strength = float(record["strength"])
        weak_floor = config.min_projection_ratio * 0.30
        if weak_strength >= weak_floor:
            predicted = int(round(intercept + slope * missing_index))
            local_peak = int(record["peak"])
            if abs(local_peak - predicted) <= spacing * 0.25:
                recovered = local_peak
                insertion = int(np.searchsorted(position_indices, missing_index))
                positions.insert(insertion, recovered)
                position_indices.insert(insertion, missing_index)
                widths.insert(insertion, int(round(float(np.median(widths)))) if widths else 1)
                strengths.insert(insertion, weak_strength)
                inferred.append(missing_index)
                inference_records.append(
                    {
                        "index": missing_index,
                        "reason": "periodic_grid_with_local_weak_evidence",
                        "predicted_position": predicted,
                        "recovered_position": recovered,
                        "local_strength": weak_strength,
                        "minimum_weak_strength": weak_floor,
                    }
                )

    details = {
        "expected_positions": expected.tolist(),
        "missing_indices": missing,
        "inferred_indices": inferred,
        "inference_records": inference_records,
        "observed_spacing_cv_before_inference": observed_cv,
        "widths": widths,
        "strengths": strengths,
        "windows": windows,
        "projection_max": float(projection.max(initial=0)),
    }
    return np.asarray(positions, dtype=np.int32), widths, strengths, details


def _direction_quality(
    positions: np.ndarray,
    strengths: list[float],
    length: int,
    config: GridConfig,
) -> tuple[float, float, float]:
    if len(positions) != config.grid_size + 1:
        return 0.0, float("inf"), 0.0
    gaps = np.diff(positions.astype(np.float64))
    if np.any(gaps <= 0):
        return 0.0, float("inf"), 0.0
    spacing_cv = float(np.std(gaps) / np.mean(gaps))
    spacing_score = float(np.clip(1.0 - spacing_cv / config.max_spacing_cv, 0.0, 1.0))
    strength_score = float(np.clip(np.mean(strengths), 0.0, 1.0))
    expected = np.linspace(0, length - 1, config.grid_size + 1)
    mean_alignment_error = float(np.mean(np.abs(positions - expected)))
    alignment_score = float(
        np.clip(1.0 - mean_alignment_error / ((length - 1) / config.grid_size * 0.40), 0.0, 1.0)
    )
    quality = 0.40 * strength_score + 0.35 * spacing_score + 0.25 * alignment_score
    return quality, spacing_cv, mean_alignment_error


def detect_grid_lines(
    board_image: np.ndarray,
    preprocessing: PreprocessingResult | None = None,
    config: GridConfig | None = None,
    preprocessing_config: PreprocessingConfig | None = None,
) -> GridGeometry:
    """Detect local grid coordinates using morphology and projection peaks."""
    config = config or GridConfig()
    preprocessing = preprocessing or preprocess_image(board_image, preprocessing_config)
    binary = preprocessing.adaptive_binary
    _validate_binary(binary)
    horizontal_mask, vertical_mask, evidence = _extract_line_masks(preprocessing, config)
    horizontal_lines, horizontal_widths, horizontal_strengths, horizontal_details = _locate_boundaries(
        horizontal_mask,
        True,
        config,
    )
    vertical_lines, vertical_widths, vertical_strengths, vertical_details = _locate_boundaries(
        vertical_mask,
        False,
        config,
    )

    horizontal_quality, horizontal_cv, horizontal_error = _direction_quality(
        horizontal_lines,
        horizontal_strengths,
        binary.shape[0],
        config,
    )
    vertical_quality, vertical_cv, vertical_error = _direction_quality(
        vertical_lines,
        vertical_strengths,
        binary.shape[1],
        config,
    )
    confidence = (horizontal_quality + vertical_quality) / 2.0
    complete = (
        len(horizontal_lines) == config.grid_size + 1
        and len(vertical_lines) == config.grid_size + 1
    )
    spacing_valid = (
        horizontal_cv <= config.max_spacing_cv
        and vertical_cv <= config.max_spacing_cv
    )
    detected = complete and spacing_valid and confidence >= config.min_confidence
    diagnostics: dict[str, Any] = {
        "horizontal": horizontal_details,
        "vertical": vertical_details,
        "horizontal_quality": horizontal_quality,
        "vertical_quality": vertical_quality,
        "horizontal_spacing_cv": horizontal_cv,
        "vertical_spacing_cv": vertical_cv,
        "horizontal_alignment_error": horizontal_error,
        "vertical_alignment_error": vertical_error,
        "thresholds": {
            "min_projection_ratio": config.min_projection_ratio,
            "min_confidence": config.min_confidence,
            "max_spacing_cv": config.max_spacing_cv,
        },
        "line_evidence": evidence,
    }
    if not detected:
        reasons: list[str] = []
        if not complete:
            reasons.append(
                f"边界数量不足：横向 {len(horizontal_lines)}/10，纵向 {len(vertical_lines)}/10"
            )
        if complete and not spacing_valid:
            reasons.append("网格间距变异过大")
        if confidence < config.min_confidence:
            reasons.append(
                f"网格质量 {confidence:.3f} 低于阈值 {config.min_confidence:.3f}"
            )
        diagnostics["failure_reason"] = "；".join(reasons) or "未知网格检测失败"
    return GridGeometry(
        horizontal_lines=horizontal_lines,
        vertical_lines=vertical_lines,
        confidence=confidence,
        detected=detected,
        diagnostics=diagnostics,
        horizontal_mask=horizontal_mask,
        vertical_mask=vertical_mask,
    )


def draw_grid_overlay(board_image: np.ndarray, geometry: GridGeometry) -> np.ndarray:
    """Draw detected boundaries, intersections, and stable line indices."""
    if board_image.ndim == 2:
        canvas = cv2.cvtColor(board_image, cv2.COLOR_GRAY2BGR)
    elif board_image.shape[2] == 4:
        canvas = cv2.cvtColor(board_image, cv2.COLOR_BGRA2BGR)
    else:
        canvas = board_image.copy()
    height, width = canvas.shape[:2]
    for index, y in enumerate(geometry.horizontal_lines):
        cv2.line(canvas, (0, int(y)), (width - 1, int(y)), (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"H{index}", (4, max(16, int(y) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
    for index, x in enumerate(geometry.vertical_lines):
        cv2.line(canvas, (int(x), 0), (int(x), height - 1), (255, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"V{index}", (min(width - 30, int(x) + 3), 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1, cv2.LINE_AA)
    for y in geometry.horizontal_lines:
        for x in geometry.vertical_lines:
            cv2.circle(canvas, (int(x), int(y)), 3, (0, 255, 0), -1, cv2.LINE_AA)
    return canvas

