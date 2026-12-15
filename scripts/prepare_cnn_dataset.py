"""Extract leakage-safe printed-digit crops from the official Sudoku V2 data."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import PipelineConfig
from core.data_models import GridGeometry
from image_processing.board_detection import detect_sudoku_board
from image_processing.cell_extraction import extract_cells
from image_processing.grid_detection import detect_grid_lines
from image_processing.image_io import read_image, write_image
from image_processing.line_removal import remove_grid_lines
from image_processing.perspective import rectify_board
from image_processing.preprocessing import preprocess_image
from recognition.blank_detector import analyze_cell
from recognition.template_matcher import canonicalize_glyph


DEFAULT_HOLDOUTS = {
    "image1",
    "image84",
    "image155",
    "image174",
    "image186",
    "image195",
    "image1001",
    "image1036",
    "image1077",
    "image1078",
}


def parse_dat(path: Path) -> np.ndarray:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) < 11:
        raise ValueError(f"DAT 文件行数不足：{path}")
    rows = [[int(value) for value in line.split()] for line in lines[-9:]]
    labels = np.asarray(rows, dtype=np.int64)
    if labels.shape != (9, 9) or np.any((labels < 0) | (labels > 9)):
        raise ValueError(f"DAT 标签必须是0-9的9×9矩阵：{path}")
    return labels


def load_outlines(path: Path) -> dict[str, np.ndarray]:
    outlines: dict[str, np.ndarray] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            stem = Path(row["filepath"]).stem
            outlines[stem] = np.asarray(
                [
                    [float(row[f"p{index}_x"]), float(row[f"p{index}_y"])]
                    for index in range(1, 5)
                ],
                dtype=np.float32,
            )
    return outlines


def _uniform_grid(size: int) -> GridGeometry:
    positions = np.rint(np.linspace(0, size - 1, 10)).astype(np.int32)
    zeros = np.zeros((size, size), dtype=np.uint8)
    axis_diagnostics = {"widths": [1] * 10, "fallback": "uniform_from_outline"}
    return GridGeometry(
        horizontal_lines=positions,
        vertical_lines=positions.copy(),
        confidence=0.0,
        detected=True,
        diagnostics={"horizontal": axis_diagnostics, "vertical": axis_diagnostics},
        horizontal_mask=zeros.copy(),
        vertical_mask=zeros.copy(),
    )


def extract_variants(
    image_path: Path,
    config: PipelineConfig,
    outline: np.ndarray | None = None,
) -> tuple[dict[str, list], dict[str, float | bool]]:
    image = read_image(image_path)
    if outline is None:
        preprocessing = preprocess_image(image, config.preprocessing)
        board = detect_sudoku_board(image, preprocessing, config.board)
        if not board.detected or board.corners is None:
            raise RuntimeError(f"棋盘检测失败：{board.diagnostics.get('failure_reason', 'unknown')}")
        corners = board.corners
        board_confidence = float(board.confidence)
    else:
        corners = outline
        board_confidence = 1.0
    rectified = rectify_board(image, corners, config.board.output_size)
    rectified_preprocessing = preprocess_image(rectified, config.preprocessing)
    if outline is not None:
        grid = _uniform_grid(config.board.output_size)
        grid_fallback = True
    else:
        grid = detect_grid_lines(rectified, rectified_preprocessing, config.grid)
        grid_fallback = False
        if not grid.detected or grid.horizontal_mask is None or grid.vertical_mask is None:
            raise RuntimeError(f"网格检测失败：{grid.diagnostics.get('failure_reason', 'unknown')}")
    grid_mask = cv2.bitwise_or(grid.horizontal_mask, grid.vertical_mask)
    grid_removed = remove_grid_lines(rectified_preprocessing.adaptive_binary, grid_mask)
    gray_cells = extract_cells(rectified_preprocessing.gray, grid, config.grid)
    masked_cells = extract_cells(grid_removed, grid, config.grid)
    variants: dict[str, list] = {
        "local_inner_threshold": [
            analyze_cell(
                cell.image,
                cell.row,
                cell.col,
                config.cell_processing,
                gray_reference=cell.image,
            )
            for cell in gray_cells
        ],
        "global_grid_mask": [
            analyze_cell(
                cell.image,
                cell.row,
                cell.col,
                config.cell_processing,
                gray_reference=gray_cell.image,
            )
            for cell, gray_cell in zip(masked_cells, gray_cells)
        ],
    }
    return variants, {
        "board_confidence": board_confidence,
        "grid_confidence": float(grid.confidence),
        "used_outline": outline is not None,
        "used_uniform_grid_fallback": grid_fallback,
    }


def select_alignment(
    labels: np.ndarray,
    variants: dict[str, list],
) -> tuple[str, np.ndarray, int, dict[str, float]]:
    """Align labels to the fixed inference-like local-cell source.

    Earlier revisions selected whichever preprocessing source best matched the
    ground-truth occupancy.  That made validation optimistic and trained the
    CNN on a different source distribution from difficult real inference.
    Label rotation is retained only to handle the few physically rotated
    boards; the crop source itself is never chosen using labels.
    """
    scores: dict[str, float] = {}
    source_name = "local_inner_threshold"
    analyses = variants[source_name]
    observed = np.asarray(
        [analysis.state == "digit_candidate" for analysis in analyses],
        dtype=bool,
    ).reshape(9, 9)
    best: tuple[float, np.ndarray, int] | None = None
    for quarter_turns_ccw in range(4):
        oriented = np.rot90(labels, k=quarter_turns_ccw).copy()
        expected = oriented > 0
        tp = int(np.count_nonzero(observed & expected))
        fp = int(np.count_nonzero(observed & ~expected))
        fn = int(np.count_nonzero(~observed & expected))
        tn = int(np.count_nonzero(~observed & ~expected))
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        accuracy = (tp + tn) / 81.0
        score = 0.75 * f1 + 0.25 * accuracy
        key = f"{source_name}:rot{quarter_turns_ccw * 90}ccw"
        scores[key] = score
        candidate = (score, oriented, quarter_turns_ccw)
        if best is None or candidate[0] > best[0]:
            best = candidate
    assert best is not None
    return source_name, best[1], best[2], scores


def build_split_plan(
    train_dir: Path,
    test_dir: Path,
    validation_ratio: float,
    seed: int,
) -> dict[str, list[Path]]:
    train_images = sorted(train_dir.glob("*.jpg"))
    held_out = [path for path in train_images if path.stem in DEFAULT_HOLDOUTS]
    candidates = [path for path in train_images if path.stem not in DEFAULT_HOLDOUTS]
    rng = random.Random(seed)
    rng.shuffle(candidates)
    validation_count = max(1, int(round(len(candidates) * validation_ratio)))
    return {
        "train": candidates[validation_count:],
        "val": candidates[:validation_count],
        "test": sorted(test_dir.glob("*.jpg")) + held_out,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-ratio", type=float, default=0.20)
    parser.add_argument("--outlines", type=Path, help="官方 outlines_sorted.csv 路径")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="每个划分最多处理的图片数（调试用）")
    parser.add_argument(
        "--dual-channel",
        action="store_true",
        help="同时导出严格对齐的 grayscale/binary 通道",
    )
    args = parser.parse_args()
    if not 0.05 <= args.validation_ratio <= 0.40:
        raise ValueError("validation-ratio 必须位于 [0.05, 0.40]")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"输出目录非空，为避免混合旧数据已停止：{args.output}")

    train_dir = args.source_root / "v2_train"
    test_dir = args.source_root / "v2_test"
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError("source-root 下必须包含 v2_train 和 v2_test")
    plan = build_split_plan(train_dir, test_dir, args.validation_ratio, args.seed)
    outlines_path = args.outlines or args.source_root.parent / "outlines_sorted.csv"
    outlines = load_outlines(outlines_path) if outlines_path.is_file() else {}
    config = PipelineConfig()
    manifest: dict[str, object] = {
        "seed": args.seed,
        "validation_ratio": args.validation_ratio,
        "forced_test_holdouts": sorted(DEFAULT_HOLDOUTS),
        "crop_source_policy": "fixed_local_inner_threshold_no_label_based_source_selection",
        "channels": ["grayscale", "binary"] if args.dual_channel else ["binary"],
        "outlines_path": str(outlines_path.resolve()) if outlines else None,
        "outline_count": len(outlines),
        "config": {
            "board": asdict(config.board),
            "grid": asdict(config.grid),
            "cell_processing": asdict(config.cell_processing),
        },
        "splits": {},
        "failures": [],
    }

    for split_name, image_paths in plan.items():
        if args.limit is not None:
            image_paths = image_paths[: args.limit]
        split_records: list[dict[str, object]] = []
        saved = 0
        for index, image_path in enumerate(image_paths, start=1):
            dat_path = image_path.with_suffix(".dat")
            print(f"[{split_name} {index}/{len(image_paths)}] {image_path.name}", flush=True)
            try:
                labels = parse_dat(dat_path)
                variants, quality = extract_variants(
                    image_path,
                    config,
                    outlines.get(image_path.stem),
                )
                source_name, oriented_labels, rotation, alignment_scores = select_alignment(
                    labels,
                    variants,
                )
                analyses = variants[source_name]
                image_saved = 0
                for analysis in analyses:
                    digit = int(oriented_labels[analysis.row, analysis.col])
                    if digit == 0:
                        continue
                    glyph = canonicalize_glyph(
                        analysis.cleaned_image,
                        config.cell_processing.normalized_size,
                        config.cell_processing.normalized_size - 12,
                    )
                    if np.count_nonzero(glyph) == 0:
                        continue
                    filename = (
                        f"{image_path.stem}_r{analysis.row:02d}_c{analysis.col:02d}.png"
                    )
                    if args.dual_channel:
                        if (
                            analysis.normalized_gray_image is None
                            or analysis.normalized_image is None
                        ):
                            continue
                        write_image(
                            args.output / split_name / str(digit) / "gray" / filename,
                            analysis.normalized_gray_image,
                        )
                        write_image(
                            args.output / split_name / str(digit) / "binary" / filename,
                            analysis.normalized_image,
                        )
                    else:
                        write_image(
                            args.output / split_name / str(digit) / filename,
                            glyph,
                        )
                    saved += 1
                    image_saved += 1
                split_records.append(
                    {
                        "image": image_path.name,
                        "source_split": image_path.parent.name,
                        "analysis_source": source_name,
                        "label_rotation_ccw": rotation * 90,
                        "saved_digits": image_saved,
                        **quality,
                        "alignment_scores": alignment_scores,
                    }
                )
            except Exception as exc:
                manifest["failures"].append(
                    {"split": split_name, "image": image_path.name, "error": str(exc)}
                )
        manifest["splits"][split_name] = {
            "source_images": len(image_paths),
            "saved_digits": saved,
            "records": split_records,
        }

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "splits": {
            name: {
                "source_images": values["source_images"],
                "saved_digits": values["saved_digits"],
            }
            for name, values in manifest["splits"].items()
        },
        "failures": len(manifest["failures"]),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
