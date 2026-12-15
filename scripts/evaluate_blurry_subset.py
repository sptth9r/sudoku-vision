"""Build a fixed stage-by-stage report for low-numbered Sudoku Dataset images.

The evaluator never chooses crops or rotations from ground-truth labels.  It
joins the original image/``.dat`` pair with the latest saved pipeline run and
reports failures separately for board detection, grid detection, and OCR.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_PATTERN = re.compile(r"^image(\d+)$", re.IGNORECASE)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def _image_index(path: Path) -> int | None:
    match = IMAGE_PATTERN.match(path.stem)
    return int(match.group(1)) if match else None


def _dataset_images(root: Path, max_index: int) -> list[Path]:
    selected: dict[int, Path] = {}
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        index = _image_index(path)
        if index is None or index > max_index:
            continue
        current = selected.get(index)
        if current is None or str(path).lower() < str(current).lower():
            selected[index] = path
    return [selected[index] for index in sorted(selected)]


def _latest_runs(root: Path, max_index: int) -> dict[int, Path]:
    selected: dict[int, tuple[float, Path]] = {}
    if not root.is_dir():
        return {}
    for manifest_path in root.rglob("manifest.json"):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            input_path = Path(manifest["input"]["path"])
        except (OSError, KeyError, TypeError, json.JSONDecodeError):
            continue
        index = _image_index(input_path)
        if index is None or index > max_index:
            continue
        modified = manifest_path.stat().st_mtime
        if index not in selected or modified > selected[index][0]:
            selected[index] = (modified, manifest_path.parent)
    return {index: item[1] for index, item in selected.items()}


def _digit_truth(image_path: Path) -> list[list[int]] | None:
    dat_path = image_path.with_suffix(".dat")
    if not dat_path.is_file():
        return None
    lines = dat_path.read_text(encoding="utf-8", errors="replace").splitlines()[2:11]
    if len(lines) != 9:
        return None
    try:
        matrix = [[int(value) for value in line.split()] for line in lines]
    except ValueError:
        return None
    return matrix if all(len(row) == 9 for row in matrix) else None


def _quality_metrics(image_path: Path) -> dict[str, float | str]:
    try:
        encoded = np.fromfile(image_path, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    except OSError:
        image = None
    if image is None:
        return {
            "laplacian_variance": 0.0,
            "tenengrad": 0.0,
            "gray_std": 0.0,
            "quality_class": "unreadable",
        }
    laplacian = float(cv2.Laplacian(image, cv2.CV_64F).var())
    sobel_x = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(np.mean(sobel_x * sobel_x + sobel_y * sobel_y))
    if laplacian < 15.0:
        quality_class = "severe_blur"
    elif laplacian < 60.0:
        quality_class = "mild_blur"
    else:
        quality_class = "sharp"
    return {
        "laplacian_variance": laplacian,
        "tenengrad": tenengrad,
        "gray_std": float(image.std()),
        "quality_class": quality_class,
    }


def _score_recognition(
    recognition_path: Path,
    truth: list[list[int]] | None,
) -> dict[str, Any] | None:
    if not recognition_path.is_file() or truth is None:
        return None
    try:
        recognition = json.loads(recognition_path.read_text(encoding="utf-8"))
        prediction = recognition["matrix"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        return None
    truth_digits = correct = missed = wrong = false_positive = 0
    for row in range(9):
        for col in range(9):
            expected = int(truth[row][col])
            actual_value = prediction[row][col]
            actual = int(actual_value) if actual_value is not None else 0
            if expected:
                truth_digits += 1
                if actual == expected:
                    correct += 1
                elif actual == 0:
                    missed += 1
                else:
                    wrong += 1
            elif actual:
                false_positive += 1
    exact = all(
        (int(prediction[row][col]) if prediction[row][col] is not None else 0)
        == truth[row][col]
        for row in range(9)
        for col in range(9)
    )
    return {
        "mode": recognition.get("mode"),
        "truth_digits": truth_digits,
        "correct": correct,
        "missed": missed,
        "wrong": wrong,
        "false_positive": false_positive,
        "exact_matrix": exact,
    }


def _evaluate_image(image_path: Path, run_dir: Path | None) -> dict[str, Any]:
    index = _image_index(image_path)
    result: dict[str, Any] = {
        "index": index,
        "image": image_path.stem,
        "source": str(image_path.resolve()),
        "quality": _quality_metrics(image_path),
        "run_available": run_dir is not None,
        "run_dir": str(run_dir.resolve()) if run_dir else None,
        "status": "not_run",
        "board_detected": False,
        "grid_detected": False,
        "recognition": None,
    }
    if run_dir is None:
        return result
    try:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        result["status"] = "invalid_manifest"
        return result
    result["status"] = manifest.get("status", "unknown")
    result["board_detected"] = bool(
        manifest.get("board_detection", {}).get("detected", False)
    )
    result["grid_detected"] = bool(
        manifest.get("grid_detection", {}).get("detected", False)
    )
    result["recognition"] = _score_recognition(
        run_dir / "recognition.json",
        _digit_truth(image_path),
    )
    return result


def _aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    totals: dict[str, Any] = {
        "dataset_images": len(results),
        "runs_available": sum(item["run_available"] for item in results),
        "board_detected": sum(item["board_detected"] for item in results),
        "grid_detected": sum(item["grid_detected"] for item in results),
    }
    recognition_rows = [item for item in results if item["recognition"]]
    totals["recognition_runs"] = len(recognition_rows)
    for name in ("truth_digits", "correct", "missed", "wrong", "false_positive"):
        totals[name] = sum(item["recognition"][name] for item in recognition_rows)
    totals["exact_matrices"] = sum(
        bool(item["recognition"]["exact_matrix"]) for item in recognition_rows
    )
    truth_digits = totals["truth_digits"]
    predicted_digits = totals["correct"] + totals["wrong"] + totals["false_positive"]
    totals["digit_recall"] = totals["correct"] / truth_digits if truth_digits else None
    totals["prediction_precision"] = (
        totals["correct"] / predicted_digits if predicted_digits else None
    )

    bucket_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in results:
        bucket_rows[str(item["quality"]["quality_class"])].append(item)
    totals["quality_buckets"] = {}
    for name, rows in sorted(bucket_rows.items()):
        recognized = [item for item in rows if item["recognition"]]
        truth = sum(item["recognition"]["truth_digits"] for item in recognized)
        correct = sum(item["recognition"]["correct"] for item in recognized)
        totals["quality_buckets"][name] = {
            "images": len(rows),
            "runs_available": sum(item["run_available"] for item in rows),
            "grid_detected": sum(item["grid_detected"] for item in rows),
            "recognition_runs": len(recognized),
            "truth_digits": truth,
            "correct": correct,
            "digit_recall": correct / truth if truth else None,
        }
    return totals


def _write_csv(path: Path, results: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "index", "image", "quality_class", "laplacian_variance", "tenengrad",
        "run_available", "status", "board_detected", "grid_detected", "mode",
        "truth_digits", "correct", "missed", "wrong", "false_positive",
        "exact_matrix", "source", "run_dir",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in results:
            recognition = item["recognition"] or {}
            writer.writerow({
                "index": item["index"],
                "image": item["image"],
                "quality_class": item["quality"]["quality_class"],
                "laplacian_variance": item["quality"]["laplacian_variance"],
                "tenengrad": item["quality"]["tenengrad"],
                "run_available": item["run_available"],
                "status": item["status"],
                "board_detected": item["board_detected"],
                "grid_detected": item["grid_detected"],
                "mode": recognition.get("mode"),
                "truth_digits": recognition.get("truth_digits"),
                "correct": recognition.get("correct"),
                "missed": recognition.get("missed"),
                "wrong": recognition.get("wrong"),
                "false_positive": recognition.get("false_positive"),
                "exact_matrix": recognition.get("exact_matrix"),
                "source": item["source"],
                "run_dir": item["run_dir"],
            })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "external" / "sudoku_dataset" / "datasets",
    )
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--max-index", type=int, default=199)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--csv-output", type=Path)
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="在终端打印逐图结果；默认只打印汇总",
    )
    args = parser.parse_args()

    images = _dataset_images(args.dataset_root, args.max_index)
    runs = _latest_runs(args.runs, args.max_index)
    results = [_evaluate_image(path, runs.get(_image_index(path))) for path in images]
    report = {
        "dataset_root": str(args.dataset_root.resolve()),
        "runs_root": str(args.runs.resolve()),
        "max_index": args.max_index,
        "summary": _aggregate(results),
        "results": results,
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered if args.verbose else json.dumps(report["summary"], ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    if args.csv_output:
        _write_csv(args.csv_output, results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
