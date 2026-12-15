"""Rebuild the Chapter 5 training curve from the saved V4 metrics."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT = Path(__file__).resolve().parents[2]
METRICS = PROJECT / "models" / "printed_digit_cnn_dual_v4.metrics.json"
OUTPUT = Path(__file__).with_name("05_cnn_v4_training_curve.png")


def main() -> None:
    record = json.loads(METRICS.read_text(encoding="utf-8"))
    history = record["history"]
    epochs = [int(item["epoch"]) for item in history]
    train = [100 * item["train_accuracy"] for item in history]
    val = [100 * item["val_accuracy"] for item in history]
    best = max(range(len(val)), key=lambda i: val[i])

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.0, 3.7), dpi=180)
    ax.plot(epochs, train, marker="o", linewidth=2, label="Training")
    ax.plot(epochs, val, marker="s", linewidth=2, label="Validation")
    ax.scatter([epochs[best]], [val[best]], s=95, facecolors="none", edgecolors="black", linewidths=1.5, zorder=5)
    ax.annotate("selected checkpoint", (epochs[best], val[best]), xytext=(8, -24), textcoords="offset points")
    ax.set(xlabel="Epoch", ylabel="Digit top-1 accuracy (%)", xticks=epochs, ylim=(88, 99))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT)
    plt.close(fig)


if __name__ == "__main__":
    main()
