"""Contour-based Sudoku board detection with internal-grid validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from core.config import BoardConfig, PreprocessingConfig
from core.data_models import BoardDetection
from image_processing.perspective import order_corners
from image_processing.preprocessing import PreprocessingResult, preprocess_image


@dataclass
class _Candidate:
    corners: np.ndarray
    source: str
    contour_area: float
    scores: dict[str, float]

    @property
    def confidence(self) -> float:
        return self.scores["confidence"]


@dataclass
class _DetectedLine:
    """One normalized infinite line backed by Hough segment evidence."""

    equation: np.ndarray
    position: float
    strength: float
    endpoints: list[tuple[int, int, int, int]]
    orientation: str


def _edge_lengths(corners: np.ndarray) -> np.ndarray:
    shifted = np.roll(corners, -1, axis=0)
    return np.linalg.norm(shifted - corners, axis=1)


def _angle_score(corners: np.ndarray) -> float:
    cosines: list[float] = []
    for index in range(4):
        previous = corners[(index - 1) % 4] - corners[index]
        following = corners[(index + 1) % 4] - corners[index]
        denominator = float(np.linalg.norm(previous) * np.linalg.norm(following))
        if denominator <= 1e-6:
            return 0.0
        cosines.append(abs(float(np.dot(previous, following)) / denominator))
    return float(np.clip(1.0 - np.mean(cosines) / 0.5, 0.0, 1.0))


def _projection_groups(projection: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    active = projection >= threshold
    groups: list[tuple[int, int]] = []
    start: int | None = None
    for index, enabled in enumerate(active):
        if enabled and start is None:
            start = index
        elif not enabled and start is not None:
            groups.append((start, index - 1))
            start = None
    if start is not None:
        groups.append((start, len(active) - 1))
    return groups


def _direction_grid_score(
    mask: np.ndarray,
    horizontal: bool,
) -> tuple[float, int, dict[str, float]]:
    size = mask.shape[1] if horizontal else mask.shape[0]
    kernel_length = max(15, size // 12)
    kernel_shape = (kernel_length, 1) if horizontal else (1, kernel_length)
    line_mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, kernel_shape),
    )
    projection = (
        np.count_nonzero(line_mask, axis=1)
        if horizontal
        else np.count_nonzero(line_mask, axis=0)
    )
    span = mask.shape[1] if horizontal else mask.shape[0]
    groups = _projection_groups(projection, threshold=0.35 * span)
    count_score = max(0.0, 1.0 - abs(len(groups) - 10) / 4.0)
    if not groups:
        return 0.0, 0, {
            "count_score": 0.0,
            "spacing_score": 0.0,
            "coverage_score": 0.0,
            "border_score": 0.0,
            "strength_score": 0.0,
            "spacing_cv": 1.0,
        }
    strengths = [float(projection[start : end + 1].max() / span) for start, end in groups]
    strength_score = float(np.clip(np.mean(sorted(strengths, reverse=True)[:10]), 0.0, 1.0))
    centers = np.asarray([(start + end) / 2.0 for start, end in groups], dtype=np.float64)
    gaps = np.diff(centers)
    spacing_cv = (
        float(np.std(gaps) / np.mean(gaps))
        if len(gaps) and float(np.mean(gaps)) > 1e-6
        else 1.0
    )
    spacing_score = float(np.clip(1.0 - spacing_cv / 0.30, 0.0, 1.0))
    coverage = float((centers[-1] - centers[0]) / max(len(projection) - 1, 1))
    coverage_score = float(np.clip((coverage - 0.75) / 0.20, 0.0, 1.0))
    edge_distance = float(centers[0] + (len(projection) - 1 - centers[-1]))
    border_score = float(np.clip(1.0 - edge_distance / (0.20 * len(projection)), 0.0, 1.0))
    score = (
        0.40 * count_score
        + 0.25 * spacing_score
        + 0.15 * coverage_score
        + 0.10 * border_score
        + 0.10 * strength_score
    )
    return score, len(groups), {
        "count_score": count_score,
        "spacing_score": spacing_score,
        "coverage_score": coverage_score,
        "border_score": border_score,
        "strength_score": strength_score,
        "spacing_cv": spacing_cv,
    }


def _grid_score(
    binary: np.ndarray,
    corners: np.ndarray,
    size: int,
) -> tuple[float, int, int, dict[str, float]]:
    margin = max(3, size // 100)
    destination = np.array(
        [
            [margin, margin],
            [size - 1 - margin, margin],
            [size - 1 - margin, size - 1 - margin],
            [margin, size - 1 - margin],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), destination)
    warped = cv2.warpPerspective(binary, matrix, (size, size))
    horizontal_score, horizontal_count, horizontal_metrics = _direction_grid_score(
        warped, horizontal=True
    )
    vertical_score, vertical_count, vertical_metrics = _direction_grid_score(
        warped, horizontal=False
    )
    metrics = {
        **{f"horizontal_{key}": value for key, value in horizontal_metrics.items()},
        **{f"vertical_{key}": value for key, value in vertical_metrics.items()},
    }
    return (
        (horizontal_score + vertical_score) / 2.0,
        horizontal_count,
        vertical_count,
        metrics,
    )


def _score_candidate(
    corners: np.ndarray,
    contour_area: float,
    image_area: float,
    binary: np.ndarray,
    config: BoardConfig,
) -> dict[str, float]:
    ordered = order_corners(corners)
    area_ratio = float(contour_area / image_area)
    area_score = float(np.clip(area_ratio / 0.50, 0.0, 1.0))

    rectangle = cv2.minAreaRect(ordered)
    rectangle_area = max(float(rectangle[1][0] * rectangle[1][1]), 1.0)
    rectangularity = float(np.clip(contour_area / rectangle_area, 0.0, 1.0))

    lengths = _edge_lengths(ordered)
    horizontal = float((lengths[0] + lengths[2]) / 2.0)
    vertical = float((lengths[1] + lengths[3]) / 2.0)
    squareness = min(horizontal, vertical) / max(horizontal, vertical, 1e-6)
    angles = _angle_score(ordered)
    grid, horizontal_count, vertical_count, grid_metrics = _grid_score(
        binary,
        ordered,
        config.candidate_warp_size,
    )
    confidence = (
        0.15 * area_score
        + 0.15 * rectangularity
        + 0.10 * squareness
        + 0.20 * angles
        + 0.40 * grid
    )
    return {
        "confidence": float(np.clip(confidence, 0.0, 1.0)),
        "area_ratio": area_ratio,
        "area_score": area_score,
        "rectangularity": rectangularity,
        "squareness": float(squareness),
        "angle_score": angles,
        "grid_score": float(grid),
        "horizontal_line_groups": float(horizontal_count),
        "vertical_line_groups": float(vertical_count),
        **grid_metrics,
    }


def _candidate_key(corners: np.ndarray, scale: float) -> tuple[int, ...]:
    ordered = order_corners(corners)
    quantized = np.rint(ordered / max(scale, 1.0)).astype(int)
    return tuple(int(value) for value in quantized.ravel())


def _collect_candidates(
    masks: list[tuple[str, np.ndarray]],
    config: BoardConfig,
) -> list[tuple[np.ndarray, str, float]]:
    height, width = masks[0][1].shape[:2]
    image_area = float(height * width)
    minimum_area = config.min_board_area_ratio * image_area
    collected: list[tuple[np.ndarray, str, float]] = []
    seen: set[tuple[int, ...]] = set()
    deduplication_scale = max(height, width) * 0.01

    for source, mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < minimum_area:
                continue
            perimeter = float(cv2.arcLength(contour, True))
            if perimeter <= 0:
                continue
            approximation = cv2.approxPolyDP(
                contour,
                config.polygon_epsilon_ratio * perimeter,
                True,
            )
            if len(approximation) != 4 or not cv2.isContourConvex(approximation):
                continue
            corners = order_corners(approximation.reshape(4, 2))
            key = _candidate_key(corners, deduplication_scale)
            if key in seen:
                continue
            seen.add(key)
            collected.append((corners, source, area))

    # A tightly cropped board may have its outer contour clipped by the image.
    # The bounds are only accepted later if a strong 10-by-10 grid validates it.
    bounds = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    key = _candidate_key(bounds, deduplication_scale)
    if key not in seen:
        collected.append((bounds, "image_bounds", image_area))
    return collected


def _line_equation(x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
    equation = np.array([y1 - y2, x2 - x1, x1 * y2 - x2 * y1], dtype=np.float64)
    norm = float(np.hypot(equation[0], equation[1]))
    if norm <= 1e-9:
        raise ValueError("退化线段不能形成直线")
    equation /= norm
    return equation


def _fit_cluster_line(
    segments: list[tuple[int, int, int, int]],
    orientation: str,
    x_reference: float,
    y_reference: float,
) -> _DetectedLine:
    points = np.array(
        [(x, y) for segment in segments for x, y in ((segment[0], segment[1]), (segment[2], segment[3]))],
        dtype=np.float32,
    )
    vx, vy, x0, y0 = (float(value) for value in cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01).ravel())
    equation = _line_equation(x0, y0, x0 + vx, y0 + vy)
    if orientation == "horizontal":
        position = -(equation[0] * x_reference + equation[2]) / equation[1]
    else:
        position = -(equation[1] * y_reference + equation[2]) / equation[0]
    strength = sum(float(np.hypot(x2 - x1, y2 - y1)) for x1, y1, x2, y2 in segments)
    return _DetectedLine(equation, float(position), strength, segments, orientation)


def _cluster_hough_segments(
    segments: list[tuple[int, int, int, int]],
    orientation: str,
    tolerance: float,
    x_reference: float,
    y_reference: float,
) -> list[_DetectedLine]:
    positioned: list[tuple[float, tuple[int, int, int, int]]] = []
    for segment in segments:
        x1, y1, x2, y2 = segment
        equation = _line_equation(x1, y1, x2, y2)
        if orientation == "horizontal":
            if abs(equation[1]) <= 1e-6:
                continue
            position = -(equation[0] * x_reference + equation[2]) / equation[1]
        else:
            if abs(equation[0]) <= 1e-6:
                continue
            position = -(equation[1] * y_reference + equation[2]) / equation[0]
        positioned.append((float(position), segment))
    positioned.sort(key=lambda item: item[0])

    groups: list[list[tuple[int, int, int, int]]] = []
    group_positions: list[list[float]] = []
    for position, segment in positioned:
        if not groups or abs(position - float(np.mean(group_positions[-1]))) > tolerance:
            groups.append([segment])
            group_positions.append([position])
        else:
            groups[-1].append(segment)
            group_positions[-1].append(position)
    lines = [
        _fit_cluster_line(group, orientation, x_reference, y_reference)
        for group in groups
    ]
    return sorted(lines, key=lambda line: line.position)


def _boundary_pairs(
    lines: list[_DetectedLine],
    minimum_separation: float,
    minimum_strength: float,
    limit: int = 12,
) -> list[tuple[float, _DetectedLine, _DetectedLine]]:
    # Short accidental alignments (digits, icons and double edges) create extra
    # positional clusters. A true grid boundary normally accumulates evidence
    # spanning most of the board width or height.
    lines = [line for line in lines if line.strength >= minimum_strength]
    pairs: list[tuple[float, _DetectedLine, _DetectedLine]] = []
    maximum_strength = max((line.strength for line in lines), default=1.0)
    for first_index, first in enumerate(lines):
        for second_index in range(first_index + 1, len(lines)):
            second = lines[second_index]
            separation = second.position - first.position
            if separation < minimum_separation:
                continue
            enclosed = lines[first_index : second_index + 1]
            count = len(enclosed)
            if not 9 <= count <= 12:
                continue
            count_score = max(0.0, 1.0 - abs(count - 10) / 5.0)
            positions = np.array([line.position for line in enclosed], dtype=np.float64)
            gaps = np.diff(positions)
            regularity = 0.0
            if len(gaps) and float(np.mean(gaps)) > 1e-6:
                coefficient = float(np.std(gaps) / np.mean(gaps))
                regularity = float(np.clip(1.0 - coefficient / 0.6, 0.0, 1.0))
            boundary_strength = min(1.0, (first.strength + second.strength) / (2.0 * maximum_strength))
            score = 0.50 * count_score + 0.30 * regularity + 0.20 * boundary_strength
            pairs.append((score, first, second))
    pairs.sort(key=lambda item: item[0], reverse=True)
    return pairs[:limit]


def _intersection(first: np.ndarray, second: np.ndarray) -> np.ndarray | None:
    point = np.cross(first, second)
    if abs(float(point[2])) <= 1e-9:
        return None
    return (point[:2] / point[2]).astype(np.float32)


def _collect_hough_candidates(
    edges: np.ndarray,
    config: BoardConfig,
) -> tuple[list[tuple[np.ndarray, str, float]], dict[str, Any]]:
    height, width = edges.shape[:2]
    minimum_dimension = min(height, width)
    raw = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 360.0,
        threshold=config.hough_threshold,
        minLineLength=max(30, int(minimum_dimension * config.hough_min_line_length_ratio)),
        maxLineGap=max(5, int(minimum_dimension * config.hough_max_line_gap_ratio)),
    )
    if raw is None:
        return [], {"raw_segment_count": 0, "horizontal_clusters": 0, "vertical_clusters": 0, "segments": []}

    horizontal_segments: list[tuple[int, int, int, int]] = []
    vertical_segments: list[tuple[int, int, int, int]] = []
    serialized_segments: list[dict[str, Any]] = []
    for values in np.asarray(raw).reshape(-1, 4):
        segment = tuple(int(value) for value in values)
        x1, y1, x2, y2 = segment
        dx, dy = x2 - x1, y2 - y1
        orientation = "horizontal" if abs(dx) >= abs(dy) else "vertical"
        if orientation == "horizontal":
            horizontal_segments.append(segment)
        else:
            vertical_segments.append(segment)
        serialized_segments.append({"points": list(segment), "orientation": orientation})

    tolerance = minimum_dimension * config.hough_cluster_tolerance_ratio
    horizontal_lines = _cluster_hough_segments(
        horizontal_segments,
        "horizontal",
        tolerance,
        width / 2.0,
        height / 2.0,
    )
    vertical_lines = _cluster_hough_segments(
        vertical_segments,
        "vertical",
        tolerance,
        width / 2.0,
        height / 2.0,
    )
    evidence_floor = minimum_dimension * 0.80
    horizontal_pairs = _boundary_pairs(
        horizontal_lines,
        minimum_dimension * 0.25,
        evidence_floor,
    )
    vertical_pairs = _boundary_pairs(
        vertical_lines,
        minimum_dimension * 0.25,
        evidence_floor,
    )

    candidates: list[tuple[np.ndarray, str, float]] = []
    seen: set[tuple[int, ...]] = set()
    margin_x, margin_y = width * 0.15, height * 0.15
    for _, top, bottom in horizontal_pairs:
        for _, left, right in vertical_pairs:
            intersections = [
                _intersection(top.equation, left.equation),
                _intersection(top.equation, right.equation),
                _intersection(bottom.equation, right.equation),
                _intersection(bottom.equation, left.equation),
            ]
            if any(point is None for point in intersections):
                continue
            corners = order_corners(np.array(intersections, dtype=np.float32))
            if (
                np.any(corners[:, 0] < -margin_x)
                or np.any(corners[:, 0] > width - 1 + margin_x)
                or np.any(corners[:, 1] < -margin_y)
                or np.any(corners[:, 1] > height - 1 + margin_y)
            ):
                continue
            area = abs(float(cv2.contourArea(corners)))
            if area < config.min_board_area_ratio * height * width:
                continue
            key = _candidate_key(corners, minimum_dimension * 0.01)
            if key in seen:
                continue
            seen.add(key)
            candidates.append((corners, "hough_lines", area))

    diagnostics = {
        "raw_segment_count": len(serialized_segments),
        "horizontal_clusters": len(horizontal_lines),
        "vertical_clusters": len(vertical_lines),
        "horizontal_boundary_pairs": len(horizontal_pairs),
        "vertical_boundary_pairs": len(vertical_pairs),
        "generated_candidates": len(candidates),
        "horizontal_lines": [
            {"position": line.position, "strength": line.strength}
            for line in horizontal_lines
        ],
        "vertical_lines": [
            {"position": line.position, "strength": line.strength}
            for line in vertical_lines
        ],
        "segments": serialized_segments[:200],
    }
    return candidates, diagnostics


def _serializable_candidate(candidate: _Candidate) -> dict[str, Any]:
    return {
        "source": candidate.source,
        "corners": candidate.corners.round(2).tolist(),
        **{key: float(value) for key, value in candidate.scores.items()},
    }


def _candidate_is_accepted(candidate: _Candidate, config: BoardConfig) -> bool:
    return (
        candidate.scores["grid_score"] >= config.min_grid_score
        and candidate.confidence >= config.min_confidence
        and candidate.scores["horizontal_line_groups"] >= config.min_grid_line_groups
        and candidate.scores["vertical_line_groups"] >= config.min_grid_line_groups
    )


def detect_sudoku_board(
    image: np.ndarray,
    preprocessing: PreprocessingResult | None = None,
    config: BoardConfig | None = None,
    preprocessing_config: PreprocessingConfig | None = None,
) -> BoardDetection:
    """Locate and score the four outer corners of a Sudoku board.

    Geometry alone is insufficient: every accepted quadrilateral must also show
    a Sudoku-like set of horizontal and vertical long-line groups after a small
    provisional warp.
    """
    config = config or BoardConfig()
    preprocessing = preprocessing or preprocess_image(image, preprocessing_config)
    image_area = float(image.shape[0] * image.shape[1])
    raw_candidates = _collect_candidates(
        [
            ("adaptive_binary", preprocessing.adaptive_binary),
            ("combined_edges", preprocessing.edges),
        ],
        config,
    )

    candidates: list[_Candidate] = []

    def score_raw(items: list[tuple[np.ndarray, str, float]]) -> None:
        for corners, source, contour_area in items:
            scores = _score_candidate(
                corners,
                contour_area,
                image_area,
                preprocessing.adaptive_binary,
                config,
            )
            candidates.append(
                _Candidate(
                    corners=order_corners(corners),
                    source=source,
                    contour_area=contour_area,
                    scores=scores,
                )
            )

    score_raw(raw_candidates)
    candidates.sort(key=lambda item: item.confidence, reverse=True)
    accepted = [candidate for candidate in candidates if _candidate_is_accepted(candidate, config)]

    hough_diagnostics: dict[str, Any] | None = None
    # Image bounds are a last-resort proposal, not evidence that the Hough
    # fallback can be skipped.  Otherwise a page containing a smaller Sudoku
    # may be accepted as one oversized board (for example image99).
    should_collect_hough = not accepted or all(
        candidate.source == "image_bounds" for candidate in accepted
    )
    if should_collect_hough:
        hough_candidates, hough_diagnostics = _collect_hough_candidates(preprocessing.edges, config)
        score_raw(hough_candidates)
        raw_candidates.extend(hough_candidates)
        candidates.sort(key=lambda item: item.confidence, reverse=True)
        accepted = [candidate for candidate in candidates if _candidate_is_accepted(candidate, config)]
    diagnostics: dict[str, Any] = {
        "raw_candidate_count": len(raw_candidates),
        "accepted_candidate_count": len(accepted),
        "thresholds": {
            "min_area_ratio": config.min_board_area_ratio,
            "min_grid_score": config.min_grid_score,
            "min_confidence": config.min_confidence,
            "min_grid_line_groups": config.min_grid_line_groups,
        },
        "candidates": [_serializable_candidate(candidate) for candidate in candidates[:20]],
    }
    if hough_diagnostics is not None:
        diagnostics["hough"] = hough_diagnostics
    if not accepted:
        diagnostics["failure_reason"] = "没有候选同时通过几何和内部网格验证"
        return BoardDetection(
            corners=None,
            confidence=0.0,
            detected=False,
            diagnostics=diagnostics,
            candidate_corners=[candidate.corners.copy() for candidate in candidates[:20]],
        )

    selected = accepted[0]
    selection_reason = "highest_confidence"
    confidence_margin = 0.03
    near_best = [
        candidate
        for candidate in accepted
        if candidate.confidence >= accepted[0].confidence - confidence_margin
    ]
    exact_grid = [
        candidate
        for candidate in near_best
        if round(candidate.scores["horizontal_line_groups"]) == 10
        and round(candidate.scores["vertical_line_groups"]) == 10
    ]
    if exact_grid:
        selected = max(
            exact_grid,
            key=lambda candidate: (candidate.scores["area_ratio"], candidate.confidence),
        )
        selection_reason = "largest_near_best_exact_10x10_grid"
    diagnostics["selected_source"] = selected.source
    diagnostics["selection_reason"] = selection_reason
    diagnostics["selection_confidence_margin"] = confidence_margin
    diagnostics["selected_scores"] = {
        key: float(value) for key, value in selected.scores.items()
    }
    return BoardDetection(
        corners=selected.corners.astype(np.float32),
        confidence=selected.confidence,
        detected=True,
        diagnostics=diagnostics,
        candidate_corners=[
            candidate.corners.astype(np.float32).copy()
            for candidate in accepted[:60]
        ],
    )


def draw_board_candidates(image: np.ndarray, detection: BoardDetection) -> np.ndarray:
    """Draw ranked candidates for debugging without mutating the input."""
    if image.ndim == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        canvas = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        canvas = image.copy()
    for rank, candidate in enumerate(detection.diagnostics.get("candidates", [])[:10], start=1):
        corners = np.rint(candidate["corners"]).astype(np.int32).reshape((-1, 1, 2))
        color = (0, max(40, 255 - rank * 18), min(255, rank * 22))
        cv2.polylines(canvas, [corners], True, color, 2, cv2.LINE_AA)
        anchor = tuple(int(value) for value in corners[0, 0])
        cv2.putText(
            canvas,
            f"#{rank} {candidate['confidence']:.2f}",
            anchor,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return canvas


def draw_hough_lines(image: np.ndarray, detection: BoardDetection) -> np.ndarray:
    """Visualize the long-line evidence used by the fallback detector."""
    if image.ndim == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        canvas = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        canvas = image.copy()
    hough = detection.diagnostics.get("hough", {})
    for segment in hough.get("segments", []):
        x1, y1, x2, y2 = (int(value) for value in segment["points"])
        color = (0, 200, 255) if segment["orientation"] == "horizontal" else (255, 100, 0)
        cv2.line(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    return canvas


def draw_selected_board(image: np.ndarray, detection: BoardDetection) -> np.ndarray:
    """Draw the selected ordered corners and their TL/TR/BR/BL identities."""
    if image.ndim == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        canvas = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        canvas = image.copy()
    if not detection.detected or detection.corners is None:
        return canvas
    corners = np.rint(detection.corners).astype(np.int32)
    cv2.polylines(canvas, [corners.reshape((-1, 1, 2))], True, (0, 255, 0), 3, cv2.LINE_AA)
    for label, point in zip(("TL", "TR", "BR", "BL"), corners):
        position = tuple(int(value) for value in point)
        cv2.circle(canvas, position, 7, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            label,
            (position[0] + 8, position[1] + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas

