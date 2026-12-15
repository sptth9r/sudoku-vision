"""Draw chapter 7 interface schematics from the current PyQt6 implementation.

These are explanatory diagrams, not screenshots of a running application.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle


ROOT = Path(__file__).resolve().parent
INK = "#243247"
LINE = "#8da0b6"
PALE = "#f3f6fa"
BLUE = "#dcecff"
TEAL = "#e1f5f4"


def box(ax, x, y, width, height, label, face=PALE, fontsize=10, weight="normal"):
    ax.add_patch(Rectangle((x, y), width, height, linewidth=1.3,
                           edgecolor=LINE, facecolor=face))
    ax.text(x + width / 2, y + height / 2, label, ha="center", va="center",
            color=INK, fontsize=fontsize, fontweight=weight, linespacing=1.5)


def arrow(ax, x1, y1, x2, y2, label=None, offset=(0, 0)):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=14, linewidth=1.5, color=INK))
    if label:
        ax.text((x1 + x2) / 2 + offset[0], (y1 + y2) / 2 + offset[1],
                label, ha="center", va="center", color=INK, fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))


def save(fig, name):
    fig.savefig(str(ROOT / name), dpi=200, bbox_inches="tight",
                facecolor="white", pad_inches=0.12)
    plt.close(fig)


def draw_layout():
    fig, ax = plt.subplots(figsize=(13.2, 7.2))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    box(ax, 0.1, 6.65, 13, 0.45, "Sudoku Vision  |  MainWindow", "#e7eef6", 11, "bold")
    box(ax, 0.1, 1.1, 2.45, 5.4, "", "#f7f9fb")
    box(ax, 2.7, 1.1, 6.25, 5.4, "", "#f7f9fb")
    box(ax, 9.1, 1.1, 4.0, 5.4, "", "#f7f9fb")
    ax.text(1.32, 6.2, "Control panel", ha="center", color=INK, fontsize=11, fontweight="bold")
    ax.text(5.83, 6.2, "Image and stages", ha="center", color=INK, fontsize=11, fontweight="bold")
    ax.text(11.1, 6.2, "Board and cell review", ha="center", color=INK, fontsize=11, fontweight="bold")
    box(ax, 0.28, 4.9, 2.08, 0.95, "Import image\nJPG / PNG / BMP\nWEBP", fontsize=9)
    box(ax, 0.28, 3.55, 2.08, 1.15, "Recognizer mode\nDevice / board size")
    box(ax, 0.28, 2.2, 2.08, 1.15, "Run / cancel\nOutput / JSON export")
    box(ax, 0.28, 1.35, 2.08, 0.65, "Correction / solve")
    box(ax, 2.87, 5.2, 5.9, 0.62,
        "Original  |  Rectified  |  Recognition  |  Processing stages", BLUE, 9)
    box(ax, 2.87, 1.45, 5.9, 3.58, "Zoomable image viewer\n\nWheel zoom  /  drag pan  /  fit to window", "#e9edf1", 12)
    box(ax, 9.28, 4.0, 3.63, 1.83, "9 x 9 board\nRecognized / unknown / edits / solution", TEAL, 10)
    box(ax, 9.28, 2.7, 3.63, 1.12, "Cell state and Top-3\nManual value / restore", "#fff0cf", 10)
    box(ax, 9.28, 1.44, 3.63, 1.07, "Raw  |  Cleaned  |  Normalized\ncell thumbnails", "#e9edf1", 10)
    box(ax, 0.1, 0.39, 13, 0.57, "Bottom dock: run log and diagnostics     |     Status bar: task state and progress", "#e7eef6", 10)
    save(fig, "07_gui_layout_schematic.png")


def draw_task_flow():
    fig, ax = plt.subplots(figsize=(13.4, 7.3))
    ax.set_xlim(0, 13.4)
    ax.set_ylim(0, 7.3)
    ax.axis("off")
    box(ax, 0.3, 5.45, 2.4, 1.05, "Image + GUI settings", BLUE, 11)
    box(ax, 3.35, 5.45, 2.4, 1.05, "MainWindow\ncreate task ID", BLUE, 11)
    box(ax, 6.4, 5.45, 2.4, 1.05, "QThread +\nPipelineWorker", BLUE, 11)
    box(ax, 9.45, 5.45, 3.2, 1.05, "process_image()\nshared CLI pipeline", BLUE, 11)
    arrow(ax, 2.7, 5.98, 3.35, 5.98)
    arrow(ax, 5.75, 5.98, 6.4, 5.98)
    arrow(ax, 8.8, 5.98, 9.45, 5.98)
    box(ax, 9.45, 3.7, 3.2, 1.1, "Run directory\nimages + JSON artifacts", "#e9edf1", 11)
    arrow(ax, 11.05, 5.45, 11.05, 4.8)
    box(ax, 5.0, 3.7, 3.8, 1.1, "Result or error signal\ntask ID checked in GUI", "#e9edf1", 11)
    arrow(ax, 9.45, 4.25, 8.8, 4.25)
    box(ax, 0.3, 3.7, 4.05, 1.1, "Load board, stage images, cell data\nand quality warnings", TEAL, 10.5)
    arrow(ax, 5.0, 4.25, 4.35, 4.25)
    box(ax, 0.3, 1.55, 4.05, 1.2, "Cell review / manual edit\nmanual_correction.json", "#eee2ff", 10.5)
    arrow(ax, 2.32, 3.7, 2.32, 2.75)
    box(ax, 5.0, 1.55, 3.8, 1.2, "Solve current board\nsolution.json", "#e1f5f4", 10.5)
    arrow(ax, 4.35, 2.15, 5.0, 2.15)
    box(ax, 9.45, 1.55, 3.2, 1.2, "Display one solution\nwith source colors", "#e1f5f4", 10.5)
    arrow(ax, 8.8, 2.15, 9.45, 2.15)
    ax.text(6.7, 0.55,
            "Cancel invalidates the active task; an in-progress pipeline step may continue to finish.",
            ha="center", va="center", fontsize=10, color="#7b3d00",
            bbox=dict(facecolor="#fff0cf", edgecolor=LINE, pad=7))
    save(fig, "07_gui_task_flow_schematic.png")


if __name__ == "__main__":
    draw_layout()
    draw_task_flow()
