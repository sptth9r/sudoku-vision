"""Evaluate per-cell template/CNN weights by source-image blur class."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import CNNRecognitionConfig, PreprocessingConfig, TemplateMatchingConfig
from core.data_models import CellRecognition
from image_processing.image_io import read_image
from image_processing.preprocessing import preprocess_image
from recognition.cnn_dataset import DualChannelDigitFolderDataset
from recognition.cnn_recognizer import CNNPrintedDigitRecognizer
from recognition.fusion_recognizer import fuse_recognition_boards
from recognition.template_matcher import PrintedTemplateRecognizer


def _source_image(source_root: Path, stem: str) -> Path:
    for split in ("v2_test", "v2_train"):
        path = source_root / split / f"{stem}.jpg"
        if path.is_file():
            return path
    raise FileNotFoundError(f"找不到样本来源图片：{stem}")


def _cnn_cell(
    recognizer: CNNPrintedDigitRecognizer,
    binary,
    gray,
) -> CellRecognition:
    candidates = recognizer.score(binary, gray)
    margin = candidates[0].confidence - candidates[1].confidence
    accepted = (
        candidates[0].confidence >= recognizer.config.min_confidence
        and margin >= recognizer.config.min_margin
    )
    return CellRecognition(
        row=0,
        col=0,
        is_blank=False,
        state="recognized" if accepted else "unknown",
        candidates=candidates,
        predicted_digit=candidates[0].digit if accepted else None,
        recognition_mode="printed_cnn",
        image_index="evaluation",
        diagnostics={"margin": margin},
    )


def _evaluate_group(
    records: list[tuple[int, CellRecognition, CellRecognition]],
    quality_class: str,
    template_weight: float,
) -> dict[str, float | int]:
    correct = 0
    accepted = 0
    accepted_correct = 0
    for start in range(0, len(records), 81):
        chunk = records[start : start + 81]
        template_board: list[CellRecognition] = []
        cnn_board: list[CellRecognition] = []
        for index, (_, template_item, cnn_item) in enumerate(chunk):
            template_board.append(
                replace(template_item, row=index // 9, col=index % 9)
            )
            cnn_board.append(replace(cnn_item, row=index // 9, col=index % 9))
        while len(template_board) < 81:
            index = len(template_board)
            template_board.append(
                replace(template_board[-1], row=index // 9, col=index % 9)
            )
            cnn_board.append(replace(cnn_board[-1], row=index // 9, col=index % 9))
        fused = fuse_recognition_boards(
            template_board,
            cnn_board,
            quality_class=quality_class,
            weight_override=(template_weight, 1.0 - template_weight),
        )
        for (label, _, _), item in zip(chunk, fused):
            top_digit = item.candidates[0].digit
            is_correct = top_digit == label
            correct += int(is_correct)
            if item.state == "recognized":
                accepted += 1
                accepted_correct += int(is_correct)
    count = len(records)
    return {
        "samples": count,
        "template_weight": template_weight,
        "cnn_weight": 1.0 - template_weight,
        "top1_accuracy": correct / count,
        "coverage": accepted / count,
        "accepted_accuracy": accepted_correct / accepted if accepted else 0.0,
        "accepted": accepted,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    dataset = DualChannelDigitFolderDataset(args.data, augment=False)
    template = PrintedTemplateRecognizer(TemplateMatchingConfig())
    cnn = CNNPrintedDigitRecognizer(
        CNNRecognitionConfig(model_path=args.model, device=args.device)
    )
    quality_cache: dict[str, str] = {}
    grouped: dict[str, list[tuple[int, CellRecognition, CellRecognition]]] = {
        "sharp": [],
        "mild_blur": [],
        "severe_blur": [],
    }
    branch_totals = {
        quality: {"template_correct": 0, "cnn_correct": 0, "samples": 0}
        for quality in grouped
    }
    for index, ((gray_path, _, label_index), (gray, binary, _)) in enumerate(
        zip(dataset.samples, dataset.cached_samples),
        start=1,
    ):
        stem = gray_path.name.rsplit("_r", 1)[0]
        if stem not in quality_cache:
            source = _source_image(args.source_root, stem)
            quality_cache[stem] = str(
                preprocess_image(
                    read_image(source),
                    PreprocessingConfig(),
                ).metrics["quality_class"]
            )
        quality = quality_cache[stem]
        label = label_index + 1
        template_item = template.recognize(binary, 0, 0)
        cnn_item = _cnn_cell(cnn, binary, gray)
        grouped[quality].append((label, template_item, cnn_item))
        branch_totals[quality]["samples"] += 1
        branch_totals[quality]["template_correct"] += int(
            template_item.candidates[0].digit == label
        )
        branch_totals[quality]["cnn_correct"] += int(
            cnn_item.candidates[0].digit == label
        )
        if index % 100 == 0:
            print(f"scored {index}/{len(dataset)}", flush=True)

    weights = (0.20, 0.25, 0.30, 0.32, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)
    report = {
        "samples": len(dataset),
        "quality_images": quality_cache,
        "branch_totals": branch_totals,
        "weight_scan": {
            quality: [
                _evaluate_group(records, quality, template_weight)
                for template_weight in weights
            ]
            for quality, records in grouped.items()
            if records
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
