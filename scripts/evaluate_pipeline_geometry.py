"""Evaluate saved pipeline runs against Sudoku Dataset outline and digit truth."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_outlines(path: Path) -> dict[str, np.ndarray]:
    outlines: dict[str, np.ndarray] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle):
            if len(row) != 9:
                continue
            try:
                values = [float(value) for value in row[1:]]
            except ValueError:
                # outlines_sorted.csv contains one descriptive header row.
                continue
            name = Path(row[0]).stem
            outlines[name] = np.asarray(values, dtype=np.float32).reshape(4, 2)
    return outlines


def _polygon_iou(first: np.ndarray, second: np.ndarray) -> float:
    first_area = abs(float(cv2.contourArea(first)))
    second_area = abs(float(cv2.contourArea(second)))
    intersection, _ = cv2.intersectConvexConvex(first, second)
    union = first_area + second_area - float(intersection)
    return float(intersection / union) if union > 1e-6 else 0.0


def _digit_truth(path: Path) -> list[list[int]] | None:
    dat_path = path.with_suffix(".dat")
    if not dat_path.is_file():
        return None
    lines = dat_path.read_text(encoding="utf-8", errors="replace").splitlines()[2:11]
    if len(lines) != 9:
        return None
    return [[int(value) for value in line.split()] for line in lines]


def evaluate_run(run_dir: Path, outlines: dict[str, np.ndarray]) -> dict[str, Any]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    input_path = Path(manifest["input"]["path"])
    result: dict[str, Any] = {
        "image": input_path.stem,
        "run_dir": str(run_dir.resolve()),
        "status": manifest.get("status"),
    }
    detected = manifest.get("board_detection", {}).get("corners")
    truth = outlines.get(input_path.stem)
    if detected is not None and truth is not None:
        corners = np.asarray(detected, dtype=np.float32)
        height, width = manifest["input"]["shape"][:2]
        diagonal = float(np.hypot(width, height))
        mean_error = float(np.linalg.norm(corners - truth, axis=1).mean())
        result["geometry"] = {
            "mean_corner_error_px": mean_error,
            "normalized_corner_error": mean_error / max(diagonal, 1.0),
            "polygon_iou": _polygon_iou(corners, truth),
        }
    recognition_path = run_dir / "recognition.json"
    digit_truth = _digit_truth(input_path)
    if recognition_path.is_file() and digit_truth is not None:
        recognition = json.loads(recognition_path.read_text(encoding="utf-8"))
        prediction = recognition["matrix"]
        truth_digits = correct = missed = false_positive = wrong = 0
        for row in range(9):
            for col in range(9):
                expected = int(digit_truth[row][col])
                actual = prediction[row][col]
                actual = int(actual) if actual is not None else 0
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
        result["recognition"] = {
            "truth_digits": truth_digits,
            "correct": correct,
            "missed": missed,
            "wrong": wrong,
            "false_positive": false_positive,
            "exact_matrix": prediction == digit_truth,
        }
    return result


def _latest_runs(root: Path) -> list[Path]:
    runs: list[Path] = []
    for image_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        candidates = sorted(
            path.parent for path in image_dir.rglob("manifest.json")
        )
        if candidates:
            runs.append(candidates[-1])
    return runs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument(
        "--outlines",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "external" / "sudoku_dataset" / "outlines_sorted.csv",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    outlines = _load_outlines(args.outlines)
    report = {
        "runs_root": str(args.runs.resolve()),
        "results": [evaluate_run(run, outlines) for run in _latest_runs(args.runs)],
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
