"""Interpretable multi-template recognition for printed Sudoku digits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from core.config import TemplateMatchingConfig
from core.data_models import (
    CellAnalysis,
    CellRecognition,
    RecognitionCandidate,
)
from core.exceptions import RecognitionError
from image_processing.image_io import read_image


@dataclass(frozen=True)
class _Template:
    digit: int
    name: str
    image: np.ndarray
    distance: np.ndarray
    topology: tuple[int, tuple[float, ...]]


def _describe_topology(image: np.ndarray) -> tuple[int, tuple[float, ...]]:
    """Return significant hole count and normalized vertical hole positions."""
    contours, hierarchy = cv2.findContours(image, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0, ()
    minimum_hole_area = image.size * 0.002
    positions: list[float] = []
    for index, contour in enumerate(contours):
        if hierarchy[0][index][3] < 0 or cv2.contourArea(contour) < minimum_hole_area:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue
        positions.append(float((moments["m01"] / moments["m00"]) / image.shape[0]))
    positions.sort()
    return len(positions), tuple(positions)


def _topology_similarity(
    left: tuple[int, tuple[float, ...]],
    right: tuple[int, tuple[float, ...]],
) -> float:
    left_count, left_positions = left
    right_count, right_positions = right
    count_score = float(np.exp(-1.5 * abs(left_count - right_count)))
    if left_count == right_count and left_count > 0:
        position_delta = float(
            np.mean(np.abs(np.asarray(left_positions) - np.asarray(right_positions)))
        )
        return count_score * float(np.exp(-4.0 * position_delta))
    return count_score


def canonicalize_glyph(
    image: np.ndarray,
    size: int = 64,
    extent: int = 52,
) -> np.ndarray:
    """Crop foreground, preserve aspect ratio, and center it on a square canvas."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("数字图像不能为空")
    if image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        elif image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError("数字图像通道数无效")
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("数字图像必须是二维 uint8 图像")
    binary = np.where(image > 0, 255, 0).astype(np.uint8)
    points = cv2.findNonZero(binary)
    canvas = np.zeros((size, size), dtype=np.uint8)
    if points is None:
        return canvas
    x, y, width, height = cv2.boundingRect(points)
    crop = binary[y : y + height, x : x + width]
    scale = min(extent / width, extent / height)
    target_width = max(1, int(round(width * scale)))
    target_height = max(1, int(round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (target_width, target_height), interpolation=interpolation)
    resized = np.where(resized >= 96, 255, 0).astype(np.uint8)
    x0 = (size - target_width) // 2
    y0 = (size - target_height) // 2
    canvas[y0 : y0 + target_height, x0 : x0 + target_width] = resized
    return canvas


class PrintedTemplateRecognizer:
    """Recognize printed digits with multiple labeled bitmap templates."""

    def __init__(self, config: TemplateMatchingConfig | None = None) -> None:
        self.config = config or TemplateMatchingConfig()
        self.templates = self._load_templates(self.config.template_root)

    def _load_templates(self, root: Path) -> list[_Template]:
        if not root.is_dir():
            raise RecognitionError(f"印刷体模板目录不存在：{root}")
        templates: list[_Template] = []
        missing: list[int] = []
        for digit in range(1, 10):
            digit_dir = root / str(digit)
            paths = sorted(
                path
                for path in digit_dir.glob("*.png")
                if path.is_file()
            ) if digit_dir.is_dir() else []
            if not paths:
                missing.append(digit)
                continue
            for path in paths:
                image = read_image(path)
                canonical = canonicalize_glyph(
                    image,
                    self.config.normalized_size,
                    self.config.glyph_extent,
                )
                templates.append(
                    _Template(
                        digit=digit,
                        name=path.name,
                        image=canonical,
                        distance=cv2.distanceTransform(
                            cv2.bitwise_not(canonical), cv2.DIST_L2, 3
                        ),
                        topology=_describe_topology(canonical),
                    )
                )
        if missing:
            raise RecognitionError(f"模板库缺少数字类别：{missing}")
        return templates

    @staticmethod
    def _shift(image: np.ndarray, dx: int, dy: int) -> np.ndarray:
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(
            image,
            matrix,
            (image.shape[1], image.shape[0]),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    @staticmethod
    def _similarity(
        left: np.ndarray,
        right: np.ndarray,
        left_distance: np.ndarray,
        right_distance: np.ndarray,
        left_topology: tuple[int, tuple[float, ...]],
        right_topology: tuple[int, tuple[float, ...]],
    ) -> float:
        left_fg = left > 0
        right_fg = right > 0
        if not np.any(left_fg) or not np.any(right_fg):
            return 0.0
        union = int(np.count_nonzero(left_fg | right_fg))
        if union == 0:
            return 0.0
        intersection = int(np.count_nonzero(left_fg & right_fg))
        iou = intersection / union
        correlation = float(
            cv2.matchTemplate(
                left.astype(np.float32) / 255.0,
                right.astype(np.float32) / 255.0,
                cv2.TM_CCOEFF_NORMED,
            )[0, 0]
        )
        correlation = float(np.clip((correlation + 1.0) / 2.0, 0.0, 1.0))
        forward = float(np.mean(right_distance[left_fg]))
        backward = float(np.mean(left_distance[right_fg]))
        chamfer = float(np.exp(-((forward + backward) / 2.0) / 3.5))
        topology = _topology_similarity(left_topology, right_topology)
        return float(
            0.3375 * iou
            + 0.1875 * correlation
            + 0.225 * chamfer
            + 0.25 * topology
        )

    def score(self, image: np.ndarray) -> list[RecognitionCandidate]:
        glyph = canonicalize_glyph(
            image,
            self.config.normalized_size,
            self.config.glyph_extent,
        )
        best_by_digit: dict[int, tuple[float, str]] = {}
        radius = self.config.translation_radius
        glyph_topology = _describe_topology(glyph)
        variants: list[tuple[np.ndarray, np.ndarray]] = []
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                shifted = self._shift(glyph, dx, dy) if (dx or dy) else glyph
                variants.append(
                    (
                        shifted,
                        cv2.distanceTransform(
                            cv2.bitwise_not(shifted), cv2.DIST_L2, 3
                        ),
                    )
                )
        for template in self.templates:
            best = 0.0
            for shifted, shifted_distance in variants:
                best = max(
                    best,
                    self._similarity(
                        shifted,
                        template.image,
                        shifted_distance,
                        template.distance,
                        glyph_topology,
                        template.topology,
                    ),
                )
            previous = best_by_digit.get(template.digit)
            if previous is None or best > previous[0]:
                best_by_digit[template.digit] = (best, template.name)
        ranked = sorted(best_by_digit.items(), key=lambda item: item[1][0], reverse=True)
        return [
            RecognitionCandidate(digit=digit, confidence=float(score), template_name=name)
            for digit, (score, name) in ranked[: self.config.top_k]
        ]

    def recognize(
        self,
        image: np.ndarray,
        row: int,
        col: int,
    ) -> CellRecognition:
        candidates = self.score(image)
        top_score = candidates[0].confidence
        second_score = candidates[1].confidence if len(candidates) > 1 else 0.0
        margin = top_score - second_score
        accepted = top_score >= self.config.min_score and margin >= self.config.min_margin
        return CellRecognition(
            row=row,
            col=col,
            is_blank=False,
            state="recognized" if accepted else "unknown",
            candidates=candidates,
            predicted_digit=candidates[0].digit if accepted else None,
            recognition_mode="printed_template",
            image_index=f"r{row:02d}_c{col:02d}",
            diagnostics={
                "top_score": top_score,
                "margin": margin,
                "confidence_type": "uncalibrated_template_similarity",
            },
        )


def _rotate(image: np.ndarray, degrees_clockwise: int) -> np.ndarray:
    turns = (degrees_clockwise // 90) % 4
    return np.rot90(image, k=-turns).copy()


def _rotate_position(row: int, col: int, degrees_clockwise: int) -> tuple[int, int]:
    turns = (degrees_clockwise // 90) % 4
    if turns == 1:
        return col, 8 - row
    if turns == 2:
        return 8 - row, 8 - col
    if turns == 3:
        return 8 - col, row
    return row, col


def recognize_board(
    analyses: list[CellAnalysis],
    recognizer: PrintedTemplateRecognizer,
) -> tuple[list[CellRecognition], int, dict[str, float]]:
    """Select board orientation by aggregate template evidence, then recognize cells."""
    if len(analyses) != 81:
        raise ValueError("整盘识别需要恰好81个单元格")
    digit_cells = [item for item in analyses if item.state == "digit_candidate"]
    orientation_scores: dict[str, float] = {}
    for angle in (0, 90, 180, 270):
        evidence: list[float] = []
        for analysis in digit_cells:
            if analysis.normalized_image is None:
                continue
            if hasattr(recognizer, "score_analysis"):
                candidates = recognizer.score_analysis(analysis, angle)
            else:
                candidates = recognizer.score(
                    _rotate(analysis.normalized_image, angle)
                )
            if candidates:
                margin = candidates[0].confidence - candidates[1].confidence
                evidence.append(candidates[0].confidence + 0.20 * max(0.0, margin))
        orientation_scores[str(angle)] = float(np.mean(evidence)) if evidence else 0.0
    orientation = max((0, 90, 180, 270), key=lambda angle: orientation_scores[str(angle)])

    results: list[CellRecognition] = []
    for analysis in analyses:
        image_index = f"r{analysis.row:02d}_c{analysis.col:02d}"
        if analysis.state in {"blank", "artifact"}:
            results.append(
                CellRecognition(
                    row=analysis.row,
                    col=analysis.col,
                    is_blank=True,
                    state="blank",
                    candidates=[],
                    predicted_digit=None,
                    recognition_mode=(
                        "artifact_filter"
                        if analysis.state == "artifact"
                        else "blank_detector"
                    ),
                    image_index=image_index,
                    diagnostics={
                        "blank_confidence": analysis.blank_confidence,
                        "source_state": analysis.state,
                    },
                )
            )
        elif analysis.state != "digit_candidate" or analysis.normalized_image is None:
            results.append(
                CellRecognition(
                    row=analysis.row,
                    col=analysis.col,
                    is_blank=False,
                    state="unknown",
                    candidates=[],
                    predicted_digit=None,
                    recognition_mode="pre_recognition_rejection",
                    image_index=image_index,
                    diagnostics={"source_state": analysis.state},
                )
            )
        else:
            if hasattr(recognizer, "recognize_analysis"):
                results.append(recognizer.recognize_analysis(analysis, orientation))
            else:
                results.append(
                    recognizer.recognize(
                        _rotate(analysis.normalized_image, orientation),
                        analysis.row,
                        analysis.col,
                    )
                )
    if orientation:
        for item in results:
            source_position = [item.row, item.col]
            item.row, item.col = _rotate_position(item.row, item.col, orientation)
            item.diagnostics["source_position"] = source_position
        results.sort(key=lambda item: (item.row, item.col))
    return results, orientation, orientation_scores


def build_recognition_map(
    recognitions: list[CellRecognition],
    tile_size: int = 80,
) -> np.ndarray:
    """Render recognized digits, blanks, unknowns, and similarity scores."""
    if len(recognitions) != 81:
        raise ValueError("识别图需要恰好81格")
    canvas = np.full((tile_size * 9, tile_size * 9, 3), 255, dtype=np.uint8)
    colors = {"blank": (235, 235, 235), "recognized": (190, 235, 190), "unknown": (120, 200, 255)}
    for item in recognitions:
        x0, y0 = item.col * tile_size, item.row * tile_size
        cv2.rectangle(canvas, (x0, y0), (x0 + tile_size - 1, y0 + tile_size - 1), colors[item.state], -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + tile_size - 1, y0 + tile_size - 1), (60, 60, 60), 1)
        if item.state == "recognized":
            label = str(item.predicted_digit)
        elif item.state == "blank":
            label = "."
        else:
            label = f"{item.candidates[0].digit}?" if item.candidates else ".?"
        cv2.putText(canvas, label, (x0 + 26, y0 + 51), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 2, cv2.LINE_AA)
        if item.candidates:
            cv2.putText(canvas, f"{item.candidates[0].confidence:.2f}", (x0 + 4, y0 + 73), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (60, 60, 60), 1, cv2.LINE_AA)
    return canvas
