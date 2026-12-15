"""Train, calibrate, and evaluate the lightweight printed-digit CNN."""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from recognition.cnn_dataset import DigitFolderDataset, DualChannelDigitFolderDataset
from recognition.cnn_recognizer import LightweightDigitCNN, select_device


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    temperature: float = 1.0,
) -> tuple[dict[str, object], torch.Tensor, torch.Tensor]:
    model.eval()
    logits_parts: list[torch.Tensor] = []
    label_parts: list[torch.Tensor] = []
    with torch.inference_mode():
        for inputs, labels in loader:
            logits_parts.append(model(inputs.to(device)).cpu())
            label_parts.append(labels.cpu())
    logits = torch.cat(logits_parts)
    labels = torch.cat(label_parts)
    probabilities = torch.softmax(logits / temperature, dim=1)
    predicted = probabilities.argmax(dim=1)
    top3 = probabilities.topk(k=3, dim=1).indices
    confusion = torch.zeros((9, 9), dtype=torch.int64)
    for actual, prediction in zip(labels, predicted):
        confusion[actual, prediction] += 1
    metrics: dict[str, object] = {
        "samples": int(labels.numel()),
        "accuracy": float((predicted == labels).float().mean().item()),
        "top3_accuracy": float((top3 == labels.unsqueeze(1)).any(dim=1).float().mean().item()),
        "cross_entropy": float(nn.functional.cross_entropy(logits / temperature, labels).item()),
        "confusion_matrix": confusion.tolist(),
    }
    return metrics, logits, labels


def calibrate_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    best_temperature = 1.0
    best_loss = float("inf")
    for temperature in np.linspace(0.50, 3.00, 101):
        loss = float(nn.functional.cross_entropy(logits / float(temperature), labels).item())
        if loss < best_loss:
            best_loss = loss
            best_temperature = float(temperature)
    return best_temperature


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--input-channels", type=int, choices=(1, 2), default=1)
    parser.add_argument(
        "--initialize-from",
        type=Path,
        help="从已有 CNN 权重初始化；单通道权重可迁移到双通道模型",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs 和 batch-size 必须为正数")

    set_seed(args.seed)
    device = select_device(args.device)
    dataset_class = (
        DualChannelDigitFolderDataset
        if args.input_channels == 2
        else DigitFolderDataset
    )
    datasets = {
        "train": dataset_class(args.data_root / "train", augment=True, seed=args.seed),
        "val": dataset_class(args.data_root / "val", augment=False, seed=args.seed),
        "test": dataset_class(args.data_root / "test", augment=False, seed=args.seed),
    }
    generator = torch.Generator().manual_seed(args.seed)
    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,
            generator=generator,
        ),
        "val": DataLoader(datasets["val"], batch_size=args.batch_size, shuffle=False, num_workers=0),
        "test": DataLoader(datasets["test"], batch_size=args.batch_size, shuffle=False, num_workers=0),
    }
    model = LightweightDigitCNN(input_channels=args.input_channels).to(device)
    if args.initialize_from is not None:
        source_checkpoint = torch.load(args.initialize_from, map_location="cpu")
        source_state = source_checkpoint["model_state"]
        target_state = model.state_dict()
        for name, source_value in source_state.items():
            if name not in target_state:
                continue
            target_value = target_state[name]
            if source_value.shape == target_value.shape:
                target_state[name] = source_value
            elif (
                name == "features.0.weight"
                and source_value.ndim == 4
                and source_value.shape[1] == 1
                and target_value.shape[1] == 2
            ):
                # Preserve the V3 binary filters while giving the new gray
                # channel a smaller, non-zero initialization.
                expanded = torch.zeros_like(target_value)
                expanded[:, 0:1] = source_value * 0.25
                expanded[:, 1:2] = source_value * 0.75
                target_state[name] = expanded
        model.load_state_dict(target_state)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    history: list[dict[str, float]] = []
    best_state = copy.deepcopy(model.state_dict())
    best_accuracy = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        sample_count = 0
        correct = 0
        for inputs, labels in loaders["train"]:
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * labels.size(0)
            sample_count += labels.size(0)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
        validation, _, _ = evaluate(model, loaders["val"], device)
        record = {
            "epoch": float(epoch),
            "train_loss": running_loss / sample_count,
            "train_accuracy": correct / sample_count,
            "val_accuracy": float(validation["accuracy"]),
            "val_top3_accuracy": float(validation["top3_accuracy"]),
        }
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        if record["val_accuracy"] > best_accuracy:
            best_accuracy = record["val_accuracy"]
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    validation_before, val_logits, val_labels = evaluate(model, loaders["val"], device)
    temperature = calibrate_temperature(val_logits, val_labels)
    validation_after, _, _ = evaluate(model, loaders["val"], device, temperature)
    test_metrics, _, _ = evaluate(model, loaders["test"], device, temperature)
    metadata = {
        "architecture": "LightweightDigitCNN",
        "input_size": 64,
        "input_channels": args.input_channels,
        "channel_order": (
            ["grayscale_ink", "binary_foreground"]
            if args.input_channels == 2
            else ["binary_foreground"]
        ),
        "initialized_from": (
            str(args.initialize_from.resolve())
            if args.initialize_from is not None
            else None
        ),
        "seed": args.seed,
        "epochs": args.epochs,
        "device": str(device),
        "dataset_sizes": {name: len(value) for name, value in datasets.items()},
        "validation_before_calibration": validation_before,
        "validation_after_calibration": validation_after,
        "test": test_metrics,
        "history": history,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "model_state": model.state_dict(),
            "class_digits": list(range(1, 10)),
            "input_channels": args.input_channels,
            "temperature": temperature,
            "metadata": metadata,
        },
        args.output,
    )
    metrics_path = args.output.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"model": str(args.output), "temperature": temperature, "test": test_metrics}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
