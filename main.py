"""Sudoku Vision command-line prototype entry point."""

from __future__ import annotations

import argparse
import logging
import platform
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import __version__ as pillow_version

from core.artifacts import ArtifactStore
from core.config import (
    BoardConfig,
    CNNRecognitionConfig,
    PathConfig,
    PipelineConfig,
    TemplateMatchingConfig,
)
from core.data_models import BoardDetection, CellImage, GridGeometry
from core.exceptions import BoardNotFoundError, GridNotFoundError, SudokuVisionError
from core.logging_config import configure_logging
from image_processing.board_detection import (
    detect_sudoku_board,
    draw_board_candidates,
    draw_hough_lines,
    draw_selected_board,
)
from image_processing.image_io import read_image
from image_processing.cell_extraction import build_cells_montage, extract_cells
from image_processing.grid_detection import detect_grid_lines, draw_grid_overlay
from image_processing.line_removal import build_removal_comparison, remove_grid_lines
from image_processing.perspective import compute_homography, rectify_board
from image_processing.preprocessing import preprocess_image
from recognition.blank_detector import analyze_cell, build_cell_state_map
from recognition.template_matcher import (
    PrintedTemplateRecognizer,
    build_recognition_map,
    recognize_board,
)
from sudoku.corrector import SudokuErrorCorrector
from sudoku.constraints import validate_board
from sudoku.solver import SudokuSolver
from sudoku.visualization import build_correction_map


LOGGER = logging.getLogger(__name__)


def _candidate_key(corners: np.ndarray) -> tuple[int, ...]:
    return tuple(int(value) for value in np.rint(corners).ravel())


def _validate_board_candidates(
    image: np.ndarray,
    detection: BoardDetection,
    config: PipelineConfig,
    store: ArtifactStore,
    limit: int = 18,
):
    """Choose a board using the full-resolution 10x10 grid detector.

    The board detector deliberately generates several plausible quadrilaterals.
    Geometry-only ranking is not final: each leading candidate is rectified and
    must pass the same grid detector used by the remainder of the pipeline.
    """
    pool: list[np.ndarray] = []
    selected_corners = (
        detection.corners.astype(np.float32)
        if detection.corners is not None
        else None
    )
    if selected_corners is not None:
        pool.append(selected_corners)
    ranked_candidates = [
        corners.astype(np.float32) for corners in detection.candidate_corners
    ]
    def outer_envelope(candidates: list[np.ndarray]) -> np.ndarray:
        stacked = np.stack(candidates)
        height, width = image.shape[:2]
        envelope = np.array(
            [
                [stacked[:, 0, 0].min(), stacked[:, 0, 1].min()],
                [stacked[:, 1, 0].max(), stacked[:, 1, 1].min()],
                [stacked[:, 2, 0].max(), stacked[:, 2, 1].max()],
                [stacked[:, 3, 0].min(), stacked[:, 3, 1].max()],
            ],
            dtype=np.float32,
        )
        envelope[:, 0] = np.clip(envelope[:, 0], 0, width - 1)
        envelope[:, 1] = np.clip(envelope[:, 1], 0, height - 1)
        return envelope

    if selected_corners is not None:
        # Try complementary pairs before the much looser global envelope.
        for candidate in ranked_candidates[:16]:
            pool.append(outer_envelope([selected_corners, candidate]))
    if len(ranked_candidates) >= 2:
        # Hough candidates often contain complementary inner-boundary errors:
        # one has the true left edge while another has the true right edge.
        # Validate their conservative outer envelope as an additional proposal.
        pool.append(outer_envelope(ranked_candidates))
    pool.extend(ranked_candidates)
    unique: list[np.ndarray] = []
    seen: set[tuple[int, ...]] = set()
    for corners in pool:
        key = _candidate_key(corners)
        if key in seen:
            continue
        seen.add(key)
        unique.append(corners.astype(np.float32))
        if len(unique) >= limit:
            break

    evaluated: list[dict[str, object]] = []
    cached: list[tuple[np.ndarray, np.ndarray, object, GridGeometry]] = []
    for rank, corners in enumerate(unique, start=1):
        ordered, _ = compute_homography(corners, config.board.output_size)
        rectified = rectify_board(image, ordered, config.board.output_size)
        preprocessing = preprocess_image(rectified, config.preprocessing)
        grid = detect_grid_lines(rectified, preprocessing, config.grid)
        record = {
            "rank": rank,
            "corners": ordered.tolist(),
            "grid_detected": grid.detected,
            "grid_confidence": grid.confidence,
            "horizontal_count": int(len(grid.horizontal_lines)),
            "vertical_count": int(len(grid.vertical_lines)),
            "horizontal_spacing_cv": grid.diagnostics.get("horizontal_spacing_cv"),
            "vertical_spacing_cv": grid.diagnostics.get("vertical_spacing_cv"),
            "failure_reason": grid.diagnostics.get("failure_reason"),
        }
        evaluated.append(record)
        cached.append((ordered, rectified, preprocessing, grid))
        store.save_image(f"diagnostics/candidate_{rank:02d}_rectified.png", rectified)
        store.save_image(
            f"diagnostics/candidate_{rank:02d}_grid_overlay.png",
            draw_grid_overlay(rectified, grid),
        )

    valid_indices = [index for index, item in enumerate(cached) if item[3].detected]
    selected_index: int | None = None
    if valid_indices:
        selected_index = max(
            valid_indices,
            key=lambda index: (
                cached[index][3].confidence,
                -index,
            ),
        )
        ordered, rectified, preprocessing, grid = cached[selected_index]
        detection.corners = ordered
        detection.detected = True
        detection.confidence = float(
            np.clip(0.5 * detection.confidence + 0.5 * grid.confidence, 0.0, 1.0)
        )
        selection_reason = "highest_full_resolution_complete_grid"
    elif cached:
        # Preserve the leading candidate so the ordinary failure artifacts are
        # still produced, but do not pretend that grid validation succeeded.
        ordered, rectified, preprocessing, grid = cached[0]
        detection.corners = ordered
        selection_reason = "no_candidate_passed_full_grid_validation"
    else:
        return detection, None, None, None

    detection.diagnostics["full_grid_validation"] = {
        "tested_count": len(evaluated),
        "selected_rank": selected_index + 1 if selected_index is not None else None,
        "selection_reason": selection_reason,
        "candidates": evaluated,
    }
    store.save_json(
        "candidate_validation.json",
        detection.diagnostics["full_grid_validation"],
    )
    return detection, rectified, preprocessing, grid


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sudoku Vision 图像处理命令行原型",
    )
    parser.add_argument("--input", type=Path, help="待处理的数独图片路径")
    parser.add_argument(
        "--output-root",
        type=Path,
        help="中间结果根目录，默认使用项目 outputs",
    )
    parser.add_argument(
        "--output-size",
        type=int,
        default=900,
        help="透视校正后的正方形边长，默认 900",
    )
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="显示原型阶段所需的运行环境信息",
    )
    parser.add_argument(
        "--template-root",
        type=Path,
        help="印刷体数字模板目录，默认使用 templates/printed",
    )
    parser.add_argument(
        "--recognizer",
        choices=("template", "cnn", "hybrid", "fusion"),
        default="template",
        help="数字识别器：template（默认）、cnn、hybrid（整盘路由）或 fusion（逐格融合）",
    )
    parser.add_argument(
        "--cnn-model",
        type=Path,
        help="CNN 权重路径，默认使用 models/printed_digit_cnn.pt",
    )
    parser.add_argument(
        "--cnn-device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="CNN 推理设备，默认自动选择",
    )
    parser.add_argument(
        "--skip-recognition",
        action="store_true",
        help="仅运行到单元格分析（用于建立或检查模板库）",
    )
    return parser


def print_environment() -> None:
    """Print versions used by the image-processing prototype."""
    print(f"Python: {platform.python_version()}")
    print(f"Executable: {sys.executable}")
    print(f"NumPy: {np.__version__}")
    print(f"OpenCV: {cv2.__version__}")
    print(f"Pillow: {pillow_version}")


def process_image(
    input_path: Path,
    config: PipelineConfig,
    run_recognition: bool = True,
    recognition_mode: str = "template",
) -> Path:
    """Run through perspective rectification while retaining every stage."""
    image = read_image(input_path)
    store = ArtifactStore.create(config.paths.output_root, input_path.stem)
    store.save_image("00_original.png", image)
    preprocessing = preprocess_image(image, config.preprocessing)
    store.save_image("01_gray.png", preprocessing.gray)
    store.save_image("02_blurred.png", preprocessing.blurred)
    store.save_image("03_adaptive_binary.png", preprocessing.adaptive_binary)
    store.save_image("04_otsu_binary.png", preprocessing.otsu_binary)
    store.save_image("05_edges_intensity.png", preprocessing.intensity_edges)
    store.save_image("05_edges_binary.png", preprocessing.binary_edges)
    store.save_image("05_edges.png", preprocessing.edges)
    sharpness = float(preprocessing.metrics["laplacian_variance"])
    quality_class = str(preprocessing.metrics["quality_class"])
    quality_warnings = []
    if quality_class == "severe_blur":
        quality_warnings.append(
            "输入图像严重模糊，数字识别结果可能不可靠；建议重新拍摄或人工复核"
        )
    elif quality_class == "mild_blur":
        quality_warnings.append("输入图像清晰度偏低，建议重点复核低置信度和冲突单元格")
    store.save_json(
        "quality_metrics.json",
        {
            "input": preprocessing.metrics,
            "rectified": None,
            "warnings": quality_warnings,
        },
    )
    detection = detect_sudoku_board(image, preprocessing, config.board)
    detection, validated_rectified, validated_preprocessing, validated_grid = (
        _validate_board_candidates(image, detection, config, store)
    )
    store.save_image("06_hough_lines.png", draw_hough_lines(image, detection))
    store.save_image("06_board_candidates.png", draw_board_candidates(image, detection))
    store.save_image("07_detected_corners.png", draw_selected_board(image, detection))
    board_manifest = {
        "detected": detection.detected,
        "confidence": detection.confidence,
        "corners": detection.corners.tolist() if detection.corners is not None else None,
        "diagnostics": detection.diagnostics,
    }
    initial_status = "board_detected" if detection.detected else "board_detection_failed"
    store.update_manifest(
        input={
            "path": str(input_path.resolve()),
            "shape": list(image.shape),
            "dtype": str(image.dtype),
        },
        preprocessing=preprocessing.metrics,
        quality_assessment={
            "sharpness_laplacian_variance": sharpness,
            "quality_class": quality_class,
            "selected_blur_kernel_size": preprocessing.metrics[
                "selected_blur_kernel_size"
            ],
            "warnings": quality_warnings,
        },
        board_detection=board_manifest,
        status=initial_status,
        next_stage="perspective_rectification" if detection.detected else None,
    )
    if not detection.detected or detection.corners is None:
        reason = detection.diagnostics.get("failure_reason", "未知原因")
        raise BoardNotFoundError(
            f"未检测到可靠数独棋盘：{reason}；诊断结果保存在 {store.run_dir}"
        )

    ordered_corners, homography = compute_homography(
        detection.corners,
        config.board.output_size,
    )
    rectified = (
        validated_rectified
        if validated_rectified is not None
        else rectify_board(image, ordered_corners, config.board.output_size)
    )
    rectified_preprocessing = (
        validated_preprocessing
        if validated_preprocessing is not None
        else preprocess_image(rectified, config.preprocessing)
    )
    store.save_image("08_rectified_color.png", rectified)
    store.save_image("09_rectified_gray.png", rectified_preprocessing.gray)
    store.save_image("10_rectified_binary.png", rectified_preprocessing.adaptive_binary)
    store.save_image("11_rectified_edges.png", rectified_preprocessing.edges)

    destination_corners = np.array(
        [
            [0, 0],
            [config.board.output_size - 1, 0],
            [config.board.output_size - 1, config.board.output_size - 1],
            [0, config.board.output_size - 1],
        ],
        dtype=np.float32,
    )
    projected = cv2.perspectiveTransform(
        ordered_corners.reshape(1, -1, 2),
        homography,
    ).reshape(-1, 2)
    reprojection_error = float(
        np.linalg.norm(projected - destination_corners, axis=1).mean()
    )
    homography_manifest = {
        "input_corners": ordered_corners.tolist(),
        "destination_corners": destination_corners.tolist(),
        "matrix": homography.tolist(),
        "output_size": config.board.output_size,
        "determinant": float(np.linalg.det(homography)),
        "condition_number": float(np.linalg.cond(homography)),
        "corner_reprojection_error": reprojection_error,
    }
    store.save_json("homography.json", homography_manifest)
    store.update_manifest(
        perspective_rectification=homography_manifest,
        rectified_preprocessing=rectified_preprocessing.metrics,
        status="perspective_rectification_complete",
        next_stage="grid_detection",
    )
    store.save_json(
        "quality_metrics.json",
        {
            "input": preprocessing.metrics,
            "rectified": rectified_preprocessing.metrics,
            "warnings": quality_warnings,
        },
    )

    grid = (
        validated_grid
        if validated_grid is not None
        else detect_grid_lines(rectified, rectified_preprocessing, config.grid)
    )
    if grid.horizontal_mask is not None:
        store.save_image("12_horizontal_lines.png", grid.horizontal_mask)
    if grid.vertical_mask is not None:
        store.save_image("13_vertical_lines.png", grid.vertical_mask)
    if grid.horizontal_mask is not None and grid.vertical_mask is not None:
        store.save_image(
            "14_grid_mask.png",
            cv2.bitwise_or(grid.horizontal_mask, grid.vertical_mask),
        )
    store.save_image("15_grid_overlay.png", draw_grid_overlay(rectified, grid))
    grid_manifest = {
        "detected": grid.detected,
        "confidence": grid.confidence,
        "horizontal_lines": grid.horizontal_lines.tolist(),
        "vertical_lines": grid.vertical_lines.tolist(),
        "diagnostics": grid.diagnostics,
    }
    store.update_manifest(
        grid_detection=grid_manifest,
        status="grid_detected" if grid.detected else "grid_detection_failed",
        next_stage="cell_extraction" if grid.detected else None,
    )
    if not grid.detected:
        reason = grid.diagnostics.get("failure_reason", "未知原因")
        raise GridNotFoundError(
            f"未检测到可靠10×10网格：{reason}；诊断结果保存在 {store.run_dir}"
        )

    cells = extract_cells(rectified, grid, config.grid)
    for cell in cells:
        name = f"r{cell.row:02d}_c{cell.col:02d}.png"
        if cell.raw_image is not None:
            store.save_image(f"cells/raw/{name}", cell.raw_image)
        store.save_image(f"cells/inner/{name}", cell.image)
    store.save_image("16_cells_montage.png", build_cells_montage(cells))
    cell_manifest = [
        {
            "row": cell.row,
            "col": cell.col,
            "bounds": list(cell.bounds) if cell.bounds else None,
            "inner_bounds": list(cell.inner_bounds) if cell.inner_bounds else None,
            "raw_shape": list(cell.raw_image.shape) if cell.raw_image is not None else None,
            "inner_shape": list(cell.image.shape),
        }
        for cell in cells
    ]
    store.update_manifest(
        cell_extraction={"count": len(cells), "cells": cell_manifest},
        status="cell_extraction_complete",
        next_stage="grid_line_removal",
    )

    if grid.horizontal_mask is None or grid.vertical_mask is None:
        raise GridNotFoundError("网格检测未提供可用于网格线去除的掩膜")
    grid_mask = cv2.bitwise_or(grid.horizontal_mask, grid.vertical_mask)
    grid_removed = remove_grid_lines(
        rectified_preprocessing.adaptive_binary,
        grid_mask,
    )
    store.save_image("17_grid_removed_binary.png", grid_removed)
    store.save_image(
        "18_grid_removal_comparison.png",
        build_removal_comparison(
            rectified_preprocessing.adaptive_binary,
            grid_mask,
            grid_removed,
        ),
    )

    local_analysis_cells = extract_cells(rectified_preprocessing.gray, grid, config.grid)
    local_analyses = [
        analyze_cell(
            cell.image,
            cell.row,
            cell.col,
            config.cell_processing,
            gray_reference=cell.image,
        )
        for cell in local_analysis_cells
    ]
    analyses = local_analyses
    analysis_source = "local_adaptive_threshold_on_inner_grayscale_cells"
    recognition_variants: dict[str, dict[str, object]] = {}
    recognitions = None
    orientation = 0
    orientation_scores: dict[str, float] = {}
    if run_recognition:
        masked_analysis_cells = extract_cells(grid_removed, grid, config.grid)
        masked_analyses = [
            analyze_cell(
                cell.image,
                cell.row,
                cell.col,
                config.cell_processing,
                gray_reference=gray_cell.image,
            )
            for cell, gray_cell in zip(masked_analysis_cells, local_analysis_cells)
        ]
        if recognition_mode == "template":
            recognizers = {
                "template": PrintedTemplateRecognizer(config.template_matching)
            }
        elif recognition_mode == "cnn":
            from recognition.cnn_recognizer import CNNPrintedDigitRecognizer

            cnn_config = (
                replace(
                    config.cnn_recognition,
                    min_confidence=min(
                        config.cnn_recognition.min_confidence,
                        config.cnn_recognition.severe_blur_min_confidence,
                    ),
                )
                if quality_class == "severe_blur"
                else config.cnn_recognition
            )
            recognizers = {
                "cnn": CNNPrintedDigitRecognizer(cnn_config)
            }
        elif recognition_mode in {"hybrid", "fusion"}:
            from recognition.cnn_recognizer import CNNPrintedDigitRecognizer

            cnn_config = (
                replace(
                    config.cnn_recognition,
                    min_confidence=min(
                        config.cnn_recognition.min_confidence,
                        config.cnn_recognition.severe_blur_min_confidence,
                    ),
                )
                if quality_class == "severe_blur"
                else config.cnn_recognition
            )
            recognizers = {
                "template": PrintedTemplateRecognizer(config.template_matching),
                "cnn": CNNPrintedDigitRecognizer(cnn_config),
            }
        else:
            raise ValueError(f"不支持的识别器：{recognition_mode}")
        candidates = {
            "local_inner_threshold": local_analyses,
            "global_grid_mask": masked_analyses,
        }
        evaluated: dict[
            str,
            tuple[list, int, dict[str, float], list, str, str],
        ] = {}
        for source_name, source_analyses in candidates.items():
            for recognizer_name, recognizer in recognizers.items():
                source_recognitions, source_orientation, source_scores = recognize_board(
                    source_analyses,
                    recognizer,
                )
                recognized_count = sum(
                    item.state == "recognized" for item in source_recognitions
                )
                blank_count = sum(item.state == "blank" for item in source_recognitions)
                unknown_count = 81 - recognized_count - blank_count
                top_score_sum = sum(
                    item.candidates[0].confidence
                    for item in source_recognitions
                    if item.state == "recognized" and item.candidates
                )
                source_matrix = [[0 for _ in range(9)] for _ in range(9)]
                for item in source_recognitions:
                    if not item.is_blank and item.predicted_digit is not None:
                        source_matrix[item.row][item.col] = int(item.predicted_digit)
                validation = validate_board(source_matrix)
                conflict_count = len(validation.conflicts)
                preview_cells = [
                    {
                        "row": item.row,
                        "col": item.col,
                        "predicted_digit": item.predicted_digit,
                        "candidates": [
                            {
                                "digit": candidate.digit,
                                "confidence": candidate.confidence,
                            }
                            for candidate in item.candidates
                        ],
                    }
                    for item in source_recognitions
                ]
                correction_preview = SudokuErrorCorrector(config.correction).correct(
                    {
                        "mode": f"preview_{recognizer_name}",
                        "matrix": source_matrix,
                        "cells": preview_cells,
                    }
                )
                corrected_conflict_count = int(
                    correction_preview["validation_after"]["conflict_count"]
                )
                preview_change_count = len(correction_preview.get("changes", []))
                severe_cnn_bonus = (
                    1.0
                    if quality_class == "severe_blur" and recognizer_name == "cnn"
                    else 0.0
                )
                selection_score = (
                    recognized_count
                    - 2.5 * corrected_conflict_count
                    - 0.25 * preview_change_count
                    + severe_cnn_bonus
                )
                variant_name = (
                    source_name
                    if len(recognizers) == 1
                    else f"{source_name}:{recognizer_name}"
                )
                recognition_variants[variant_name] = {
                    "recognizer": recognizer_name,
                    "analysis_source": source_name,
                    "recognized_count": recognized_count,
                    "blank_count": blank_count,
                    "unknown_count": unknown_count,
                    "constraint_conflict_count": conflict_count,
                    "post_correction_conflict_count": corrected_conflict_count,
                    "correction_preview_status": correction_preview["status"],
                    "correction_preview_change_count": preview_change_count,
                    "selection_score": selection_score,
                    "selected_clockwise_rotation": source_orientation,
                    "orientation_scores": source_scores,
                    "accepted_score_sum": top_score_sum,
                }
                evaluated[variant_name] = (
                    source_recognitions,
                    source_orientation,
                    source_scores,
                    source_analyses,
                    source_name,
                    recognizer_name,
                )
            if recognition_mode == "fusion":
                from recognition.fusion_recognizer import fuse_recognition_boards

                template_key = f"{source_name}:template"
                cnn_key = f"{source_name}:cnn"
                template_result = evaluated[template_key]
                cnn_result = evaluated[cnn_key]
                fused_recognitions = fuse_recognition_boards(
                    template_result[0],
                    cnn_result[0],
                    quality_class=quality_class,
                )
                template_orientation = int(template_result[1])
                cnn_orientation = int(cnn_result[1])
                fused_orientation = (
                    template_orientation
                    if template_orientation == cnn_orientation
                    or quality_class != "severe_blur"
                    else cnn_orientation
                )
                fused_scores = {
                    f"template_{angle}": float(score)
                    for angle, score in template_result[2].items()
                }
                fused_scores.update(
                    {
                        f"cnn_{angle}": float(score)
                        for angle, score in cnn_result[2].items()
                    }
                )
                recognized_count = sum(
                    item.state == "recognized" for item in fused_recognitions
                )
                blank_count = sum(
                    item.state == "blank" for item in fused_recognitions
                )
                unknown_count = 81 - recognized_count - blank_count
                top_score_sum = sum(
                    item.candidates[0].confidence
                    for item in fused_recognitions
                    if item.state == "recognized" and item.candidates
                )
                source_matrix = [[0 for _ in range(9)] for _ in range(9)]
                for item in fused_recognitions:
                    if not item.is_blank and item.predicted_digit is not None:
                        source_matrix[item.row][item.col] = int(item.predicted_digit)
                validation = validate_board(source_matrix)
                preview_cells = [
                    {
                        "row": item.row,
                        "col": item.col,
                        "state": item.state,
                        "predicted_digit": item.predicted_digit,
                        "suggested_digit": (
                            item.candidates[0].digit
                            if item.state == "unknown" and item.candidates
                            else None
                        ),
                        "candidates": [
                            {
                                "digit": candidate.digit,
                                "confidence": candidate.confidence,
                            }
                            for candidate in item.candidates
                        ],
                    }
                    for item in fused_recognitions
                ]
                correction_preview = SudokuErrorCorrector(config.correction).correct(
                    {
                        "mode": "preview_fusion",
                        "matrix": source_matrix,
                        "cells": preview_cells,
                    }
                )
                corrected_conflict_count = int(
                    correction_preview["validation_after"]["conflict_count"]
                )
                preview_change_count = len(correction_preview.get("changes", []))
                selection_score = (
                    recognized_count
                    - 2.5 * corrected_conflict_count
                    - 0.25 * preview_change_count
                )
                fusion_name = f"{source_name}:fusion"
                recognition_variants[fusion_name] = {
                    "recognizer": "fusion",
                    "analysis_source": source_name,
                    "recognized_count": recognized_count,
                    "blank_count": blank_count,
                    "unknown_count": unknown_count,
                    "constraint_conflict_count": len(validation.conflicts),
                    "post_correction_conflict_count": corrected_conflict_count,
                    "correction_preview_status": correction_preview["status"],
                    "correction_preview_change_count": preview_change_count,
                    "selection_score": selection_score,
                    "selected_clockwise_rotation": fused_orientation,
                    "orientation_scores": fused_scores,
                    "accepted_score_sum": top_score_sum,
                    "branch_variants": [template_key, cnn_key],
                }
                evaluated[fusion_name] = (
                    fused_recognitions,
                    fused_orientation,
                    fused_scores,
                    source_analyses,
                    source_name,
                    "fusion",
                )
            store.save_image(
                f"diagnostics/{source_name}_state_map.png",
                build_cell_state_map(source_analyses),
            )
        eligible_variants = (
            [
                name
                for name, details in recognition_variants.items()
                if details["recognizer"] == "fusion"
            ]
            if recognition_mode == "fusion"
            else list(recognition_variants)
        )
        selected_variant = max(
            eligible_variants,
            key=lambda name: (
                recognition_variants[name]["selection_score"],
                -recognition_variants[name]["post_correction_conflict_count"],
                recognition_variants[name]["recognized_count"],
                recognition_variants[name]["accepted_score_sum"],
            ),
        )
        (
            recognitions,
            orientation,
            orientation_scores,
            analyses,
            analysis_source,
            selected_recognizer,
        ) = evaluated[selected_variant]
    else:
        selected_variant = None
        selected_recognizer = None
    cleaned_cells: list[CellImage] = []
    grayscale_cells: list[CellImage] = []
    normalized_cells: list[CellImage] = []
    for analysis in analyses:
        name = f"r{analysis.row:02d}_c{analysis.col:02d}.png"
        store.save_image(f"cells/cleaned/{name}", analysis.cleaned_image)
        normalized = analysis.normalized_image
        if normalized is None:
            normalized = np.zeros(
                (config.cell_processing.normalized_size,) * 2,
                dtype=np.uint8,
            )
        store.save_image(f"cells/normalized/{name}", normalized)
        normalized_gray = analysis.normalized_gray_image
        if normalized_gray is None:
            normalized_gray = np.zeros_like(normalized)
        store.save_image(f"cells/grayscale/{name}", normalized_gray)
        cleaned_cells.append(
            CellImage(row=analysis.row, col=analysis.col, image=analysis.cleaned_image)
        )
        normalized_cells.append(
            CellImage(row=analysis.row, col=analysis.col, image=normalized)
        )
        grayscale_cells.append(
            CellImage(row=analysis.row, col=analysis.col, image=normalized_gray)
        )

    store.save_image("19_cleaned_cells_montage.png", build_cells_montage(cleaned_cells))
    store.save_image(
        "20_normalized_cells_montage.png",
        build_cells_montage(normalized_cells),
    )
    store.save_image(
        "20a_grayscale_cells_montage.png",
        build_cells_montage(grayscale_cells),
    )
    store.save_image("21_cell_state_map.png", build_cell_state_map(analyses))
    state_counts = {
        state: sum(analysis.state == state for analysis in analyses)
        for state in ("blank", "digit_candidate", "artifact", "unknown")
    }
    analysis_manifest = [
        {
            "row": analysis.row,
            "col": analysis.col,
            "state": analysis.state,
            "is_blank": analysis.is_blank,
            "blank_confidence": analysis.blank_confidence,
            "foreground_ratio": analysis.foreground_ratio,
            "largest_component_ratio": analysis.largest_component_ratio,
            "component_count": analysis.component_count,
            "digit_bbox": list(analysis.digit_bbox) if analysis.digit_bbox else None,
            "diagnostics": analysis.diagnostics,
        }
        for analysis in analyses
    ]
    store.update_manifest(
        grid_line_removal={
            "method": "explicit_long_line_mask_subtraction",
            "preserve_strokes": True,
            "foreground_before": int(np.count_nonzero(rectified_preprocessing.adaptive_binary)),
            "foreground_after": int(np.count_nonzero(grid_removed)),
            "cell_analysis_source": analysis_source,
            "selected_recognition_variant": selected_variant,
            "selected_recognizer": selected_recognizer,
            "cell_analysis_variants": recognition_variants,
        },
        cell_analysis={
            "count": len(analyses),
            "state_counts": state_counts,
            "states": analysis_manifest,
            "note": "digit_candidate 仅表示存在数字形状，不是 OCR 识别结果",
        },
        status="cell_analysis_complete",
        next_stage="digit_recognition",
    )
    if not run_recognition:
        return store.run_dir

    assert recognitions is not None
    store.save_image(
        f"22_{recognition_mode}_recognition_map.png",
        build_recognition_map(recognitions),
    )
    recognition_cells = []
    for item in recognitions:
        suggested_digit: int | None = None
        suggestion_source: str | None = None
        if item.state == "unknown":
            if item.candidates:
                suggested_digit = int(item.candidates[0].digit)
                suggestion_source = "largest_candidate"
            else:
                suggested_digit = 0
                suggestion_source = "no_candidate_blank"
        recognition_cells.append(
            {
                "row": item.row,
                "col": item.col,
                "is_blank": item.is_blank,
                "state": item.state,
                "predicted_digit": item.predicted_digit,
                "suggested_digit": suggested_digit,
                "suggestion_source": suggestion_source,
                "recognition_mode": item.recognition_mode,
                "image_index": item.image_index,
                "candidates": [
                    {
                        "digit": candidate.digit,
                        "confidence": candidate.confidence,
                        "template_name": candidate.template_name,
                    }
                    for candidate in item.candidates
                ],
                "diagnostics": item.diagnostics,
            }
        )
    matrix = [[None for _ in range(9)] for _ in range(9)]
    for item in recognitions:
        matrix[item.row][item.col] = 0 if item.is_blank else item.predicted_digit
    tentative_matrix = [
        [0 if value is None else int(value) for value in row]
        for row in matrix
    ]
    for cell in recognition_cells:
        if cell["state"] == "unknown":
            tentative_matrix[int(cell["row"])][int(cell["col"])] = int(
                cell["suggested_digit"] or 0
            )
    mode_name = {
        "template": "printed_template",
        "cnn": "printed_cnn",
        "hybrid": "printed_hybrid_router",
        "fusion": "printed_cell_fusion",
    }[recognition_mode]
    confidence_type = {
        "template": "uncalibrated_template_similarity",
        "cnn": "temperature_scaled_softmax",
        "hybrid": f"selected_{selected_recognizer}",
        "fusion": "branch_normalized_weighted_evidence",
    }[recognition_mode]
    recognition_manifest = {
        "mode": mode_name,
        "recognizer_assets": {
            **(
                {"template_root": str(config.template_matching.template_root.resolve())}
                if recognition_mode in {"template", "hybrid", "fusion"}
                else {}
            ),
            **(
                {"model_path": str(config.cnn_recognition.model_path.resolve())}
                if recognition_mode in {"cnn", "hybrid", "fusion"}
                else {}
            ),
        },
        "hybrid_selection": (
            {
                "selected_variant": selected_variant,
                "selected_recognizer": selected_recognizer,
                "variants": recognition_variants,
            }
            if recognition_mode == "hybrid"
            else None
        ),
        "fusion_selection": (
            {
                "selected_variant": selected_variant,
                "selected_recognizer": selected_recognizer,
                "variants": recognition_variants,
            }
            if recognition_mode == "fusion"
            else None
        ),
        "confidence_type": confidence_type,
        "selected_clockwise_rotation": orientation,
        "orientation_scores": orientation_scores,
        "recognized_count": sum(item.state == "recognized" for item in recognitions),
        "blank_count": sum(item.state == "blank" for item in recognitions),
        "unknown_count": sum(item.state == "unknown" for item in recognitions),
        "matrix": matrix,
        "tentative_matrix": tentative_matrix,
        "tentative_count": sum(
            cell["state"] == "unknown" for cell in recognition_cells
        ),
        "tentative_digit_count": sum(
            cell["state"] == "unknown" and int(cell["suggested_digit"] or 0) > 0
            for cell in recognition_cells
        ),
        "tentative_blank_count": sum(
            cell["state"] == "unknown" and int(cell["suggested_digit"] or 0) == 0
            for cell in recognition_cells
        ),
        "tentative_note": (
            "黄色暂定值不直接进入正式识别矩阵；仅在约束筛选唯一确定时"
            "写入纠错后矩阵并交给求解器"
        ),
        "cells": recognition_cells,
    }
    store.save_json("recognition.json", recognition_manifest)
    correction = SudokuErrorCorrector(config.correction).correct(recognition_manifest)
    store.save_json("correction.json", correction)
    store.save_image("23_constraint_correction_map.png", build_correction_map(correction))
    solution = SudokuSolver().solve(correction["corrected_matrix"])
    store.save_json("solution.json", solution)
    store.update_manifest(
        digit_recognition=recognition_manifest,
        constraint_correction=correction,
        sudoku_solution=solution,
        status="sudoku_solution_complete",
        next_stage=None,
    )
    return store.run_dir


def _build_config(args: argparse.Namespace) -> PipelineConfig:
    paths = PathConfig(
        output_root=(args.output_root.resolve() if args.output_root else PathConfig().output_root),
    )
    return PipelineConfig(
        paths=paths,
        board=BoardConfig(output_size=args.output_size),
        template_matching=TemplateMatchingConfig(
            template_root=(
                args.template_root.resolve()
                if args.template_root
                else TemplateMatchingConfig().template_root
            ),
        ),
        cnn_recognition=CNNRecognitionConfig(
            model_path=(
                args.cnn_model.resolve()
                if args.cnn_model
                else CNNRecognitionConfig().model_path
            ),
            device=args.cnn_device,
        ),
    )


def main() -> int:
    args = build_parser().parse_args()
    configure_logging()

    if args.check_env:
        print_environment()

    if args.input is not None:
        try:
            config = _build_config(args)
            run_dir = process_image(
                args.input,
                config,
                run_recognition=not args.skip_recognition,
                recognition_mode=args.recognizer,
            )
        except SudokuVisionError as exc:
            LOGGER.error("%s", exc)
            return 2
        except ValueError as exc:
            LOGGER.error("参数或几何数据无效：%s", exc)
            return 2
        print(f"图像处理原型完成，中间结果目录：{run_dir}")

    if not args.check_env and args.input is None:
        build_parser().print_help()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

