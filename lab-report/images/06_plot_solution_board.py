"""Draw the Chapter 6 solved board from saved correction/solution JSON."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle


PROJECT = Path(__file__).resolve().parents[2]
RUN = PROJECT / "outputs" / "gui" / "image176" / "20261106_214655_337622"
OUTPUT = Path(__file__).with_name("06_image176_solution_board.png")


def main() -> None:
    correction = json.loads((RUN / "correction.json").read_text(encoding="utf-8"))
    result = json.loads((RUN / "solution.json").read_text(encoding="utf-8"))
    if result["status"] != "unique" or not result["solutions"]:
        raise ValueError("Expected a saved unique solution")
    givens = result["input_matrix"]
    solution = result["solutions"][result.get("selected_solution_index") or 0]
    changed = {(item["row"], item["col"]) for item in correction["changes"]}

    fig, ax = plt.subplots(figsize=(6.5, 7.0), dpi=180)
    ax.set_xlim(0, 9)
    ax.set_ylim(9, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    for row in range(9):
        for col in range(9):
            if (row, col) in changed:
                background, foreground = "#dcecff", "#1659a5"
            elif givens[row][col]:
                background, foreground = "#e8f6ec", "#17212b"
            else:
                background, foreground = "#e1f5f4", "#087f8c"
            ax.add_patch(Rectangle((col, row), 1, 1, facecolor=background, edgecolor="none"))
            ax.text(col + 0.5, row + 0.53, str(solution[row][col]),
                    ha="center", va="center", color=foreground, fontsize=19,
                    weight="bold" if givens[row][col] else "normal")
    for index in range(10):
        width = 2.5 if index % 3 == 0 else 0.7
        ax.plot([index, index], [0, 9], color="#24282d", linewidth=width)
        ax.plot([0, 9], [index, index], color="#24282d", linewidth=width)
    legend = [
        Patch(facecolor="#e8f6ec", label="Accepted given"),
        Patch(facecolor="#dcecff", label="Constraint correction"),
        Patch(facecolor="#e1f5f4", label="Solver fill"),
    ]
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.015),
              ncol=3, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.04, right=0.96, top=0.99, bottom=0.09)
    fig.savefig(OUTPUT, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
