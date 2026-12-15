"""Evaluate a recognition JSON against image-level held-out labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recognition", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    recognition = json.loads(args.recognition.read_text(encoding="utf-8"))
    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    cells = {(item["row"], item["col"]): item for item in recognition["cells"]}
    total = correct = top3_correct = rejected = 0
    confusion = {str(actual): {str(predicted): 0 for predicted in range(1, 10)} for actual in range(1, 10)}
    errors: list[dict[str, object]] = []
    for position, actual in labels["labels"].items():
        row, col = (int(value) for value in position.split(","))
        item = cells[(row, col)]
        predicted = item["predicted_digit"]
        candidates = [candidate["digit"] for candidate in item["candidates"]]
        total += 1
        correct += int(predicted == actual)
        top3_correct += int(actual in candidates[:3])
        rejected += int(predicted is None)
        if predicted is not None:
            confusion[str(actual)][str(predicted)] += 1
        if predicted != actual:
            errors.append(
                {
                    "row": row,
                    "col": col,
                    "actual": actual,
                    "predicted": predicted,
                    "top3": candidates[:3],
                }
            )
    report = {
        "split": labels["split"],
        "source_image": labels["source_image"],
        "total": total,
        "top1_correct": correct,
        "top1_accuracy": correct / total,
        "top3_correct": top3_correct,
        "top3_accuracy": top3_correct / total,
        "rejected": rejected,
        "coverage": (total - rejected) / total,
        "accepted_accuracy": (
            correct / (total - rejected) if total > rejected else None
        ),
        "confusion_matrix": confusion,
        "errors": errors,
    }
    labeled_positions = {
        tuple(int(value) for value in position.split(","))
        for position in labels["labels"]
    }
    blank_items = [
        item
        for position, item in cells.items()
        if position not in labeled_positions
    ]
    report["blank_total"] = len(blank_items)
    report["blank_correct"] = sum(item["state"] == "blank" for item in blank_items)
    report["blank_unknown"] = sum(item["state"] == "unknown" for item in blank_items)
    report["blank_false_digit"] = sum(
        item["state"] == "recognized" for item in blank_items
    )
    report["digit_false_blank"] = sum(
        cells[tuple(int(value) for value in position.split(","))]["state"] == "blank"
        for position in labels["labels"]
    )
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
