"""Evaluate a trained CNN with Top-K, rejection, and per-class metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from recognition.cnn_dataset import DigitFolderDataset, DualChannelDigitFolderDataset
from recognition.cnn_recognizer import LightweightDigitCNN, select_device


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--min-confidence", type=float, default=0.65)
    parser.add_argument("--min-margin", type=float, default=0.10)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    device = select_device(args.device)
    checkpoint = torch.load(args.model, map_location=device)
    input_channels = int(
        checkpoint.get(
            "input_channels",
            checkpoint.get("metadata", {}).get("input_channels", 1),
        )
    )
    model = LightweightDigitCNN(input_channels=input_channels).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    temperature = float(checkpoint.get("temperature", 1.0))
    dataset_class = (
        DualChannelDigitFolderDataset if input_channels == 2 else DigitFolderDataset
    )
    dataset = dataset_class(args.data, augment=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    logits_parts: list[torch.Tensor] = []
    labels_parts: list[torch.Tensor] = []
    with torch.inference_mode():
        for inputs, labels in loader:
            logits_parts.append(model(inputs.to(device)).cpu())
            labels_parts.append(labels)
    logits = torch.cat(logits_parts) / temperature
    labels = torch.cat(labels_parts)
    probabilities = torch.softmax(logits, dim=1)
    values, indices = probabilities.topk(k=3, dim=1)
    predictions = indices[:, 0]
    margins = values[:, 0] - values[:, 1]
    accepted = (values[:, 0] >= args.min_confidence) & (margins >= args.min_margin)
    correct = predictions == labels
    confusion = torch.zeros((9, 9), dtype=torch.int64)
    for actual, prediction in zip(labels, predictions):
        confusion[actual, prediction] += 1
    per_class: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    for class_index in range(9):
        tp = int(confusion[class_index, class_index].item())
        support = int(confusion[class_index, :].sum().item())
        predicted_count = int(confusion[:, class_index].sum().item())
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_values.append(f1)
        per_class[str(class_index + 1)] = {
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    accepted_count = int(accepted.sum().item())
    report = {
        "model": str(args.model.resolve()),
        "data": str(args.data.resolve()),
        "samples": len(dataset),
        "temperature": temperature,
        "input_channels": input_channels,
        "accuracy": float(correct.float().mean().item()),
        "top3_accuracy": float((indices == labels.unsqueeze(1)).any(dim=1).float().mean().item()),
        "rejection": {
            "min_confidence": args.min_confidence,
            "min_margin": args.min_margin,
            "accepted": accepted_count,
            "rejected": len(dataset) - accepted_count,
            "coverage": accepted_count / len(dataset),
            "accepted_accuracy": (
                float(correct[accepted].float().mean().item()) if accepted_count else None
            ),
        },
        "macro_f1": sum(f1_values) / len(f1_values),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
