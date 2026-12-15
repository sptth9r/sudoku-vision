"""Recompute chapter 8 tables and plots from saved evaluation and run JSON.

This script reads existing records only; it does not rerun OCR or select cases
by their labels. Historical runs and test-set weight scans remain exploratory.
"""

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
EXTERNAL = PROJECT / "dataset" / "external" / "sudoku_dataset" / "datasets"
BLUE = "#3168aa"
TEAL = "#168b8f"
ORANGE = "#da8a30"
RED = "#c75b4d"
GRAY = "#718096"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def one_run(root, name):
    matches = sorted((PROJECT / "outputs" / root / name).glob("*/recognition.json"))
    if len(matches) != 1:
        raise ValueError("Expected one saved run for {} / {}: {}".format(root, name, len(matches)))
    return matches[0].parent


def sudoku_truth(name):
    matches = sorted(EXTERNAL.glob("v2_*/{}.dat".format(name)))
    if len(matches) != 1:
        raise ValueError("Missing unique .dat label for {}".format(name))
    rows = matches[0].read_text(encoding="utf-8", errors="replace").splitlines()[2:11]
    board = [[int(value) for value in row.split()] for row in rows]
    if len(board) != 9 or any(len(row) != 9 for row in board):
        raise ValueError("Invalid label board for {}".format(name))
    return board, str(matches[0].relative_to(PROJECT))


def score_matrix(matrix, truth):
    counts = {key: 0 for key in ("truth_digits", "correct", "missed", "wrong", "false_positive")}
    for row in range(9):
        for col in range(9):
            expected = truth[row][col]
            actual = int(matrix[row][col] or 0)
            if expected:
                counts["truth_digits"] += 1
                if actual == expected:
                    counts["correct"] += 1
                elif actual == 0:
                    counts["missed"] += 1
                else:
                    counts["wrong"] += 1
            elif actual:
                counts["false_positive"] += 1
    counts["exact_matrix"] = (
        counts["correct"] == counts["truth_digits"]
        and counts["wrong"] == 0
        and counts["false_positive"] == 0
    )
    return counts


def plot_clear_background(before, after):
    fig, ax = plt.subplots(figsize=(8.8, 4.7))
    x = np.arange(3)
    width = 0.34
    b = [before[name]["blank_false_digit"] for name in ("162957", "163055", "163113")]
    a = [after[name]["blank_false_digit"] for name in ("162957", "163055", "163113")]
    bars1 = ax.bar(x - width / 2, b, width, label="Before background fix", color=RED)
    bars2 = ax.bar(x + width / 2, a, width, label="After background fix", color=TEAL)
    for bars in (bars1, bars2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6,
                    str(int(bar.get_height())), ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(("clear 162957", "clear 163055", "clear 163113"))
    ax.set_ylabel("Blank cells falsely accepted as digits")
    ax.set_ylim(0, 33)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(str(OUT / "08_clear_background_false_digits.png"), dpi=200)
    plt.close(fig)


def plot_blur_breakdown(rows):
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    names = [item["image"] for item in rows]
    correct = np.array([item["recognition"]["correct"] for item in rows])
    missed = np.array([item["recognition"]["missed"] for item in rows])
    wrong = np.array([item["recognition"]["wrong"] for item in rows])
    x = np.arange(len(rows))
    ax.bar(x, correct, label="Correct given", color=TEAL)
    ax.bar(x, missed, bottom=correct, label="Missed given", color=ORANGE)
    ax.bar(x, wrong, bottom=correct + missed, label="Wrong given", color=RED)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Ground-truth given cells")
    ax.set_ylim(0, max(item["recognition"]["truth_digits"] for item in rows) + 7)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="upper center")
    for i, item in enumerate(rows):
        counts = item["recognition"]
        ax.text(i, counts["truth_digits"] + 0.6,
                "{}/{}; FP={}".format(counts["correct"], counts["truth_digits"],
                                        counts["false_positive"]),
                ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(str(OUT / "08_fusion_blur_case_breakdown.png"), dpi=200)
    plt.close(fig)


def plot_reference_geometry(scan):
    branch = scan["branch_totals"]
    selected_weights = {"sharp": 0.6, "mild_blur": 0.3, "severe_blur": 0.4}
    labels = ("sharp", "mild_blur", "severe_blur")
    templates = []
    cnns = []
    fusion = []
    for name in labels:
        total = branch[name]["samples"]
        templates.append(100 * branch[name]["template_correct"] / total)
        cnns.append(100 * branch[name]["cnn_correct"] / total)
        match = [item for item in scan["weight_scan"][name]
                 if abs(item["template_weight"] - selected_weights[name]) < 1e-8]
        if len(match) != 1:
            raise ValueError("Missing chosen weight for {}".format(name))
        fusion.append(100 * match[0]["top1_accuracy"])
    fig, ax = plt.subplots(figsize=(8.8, 4.9))
    x = np.arange(3)
    width = 0.24
    ax.bar(x - width, templates, width, label="Template", color=GRAY)
    ax.bar(x, cnns, width, label="Dual-channel CNN", color=BLUE)
    ax.bar(x + width, fusion, width, label="Cell fusion", color=TEAL)
    ax.set_xticks(x)
    ax.set_xticklabels(("Sharp (n=491)", "Mild blur (n=473)", "Severe blur (n=482)"))
    ax.set_ylim(0, 108)
    ax.set_ylabel("Top-1 among exported digit cells (%)")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="upper center")
    fig.tight_layout()
    fig.savefig(str(OUT / "08_reference_geometry_mode_comparison.png"), dpi=200)
    plt.close(fig)
    return dict(zip(labels, zip(templates, cnns, fusion)))


def main():
    clear_before = {}
    clear_after = {}
    for key in ("162957", "163055", "163113"):
        for folder, target in (
            ("template_clear_no_circles_20261105", clear_before),
            ("template_background_fix_full_20261105", clear_after),
        ):
            matches = list((PROJECT / "outputs" / folder).rglob("printed_template_evaluation.json"))
            matches = [p for p in matches if key in p.parent.parent.name]
            if len(matches) != 1:
                raise ValueError("Missing unique clear evaluation {} {}".format(folder, key))
            report = load(matches[0])
            target[key] = {name: report[name] for name in (
                "total", "top1_correct", "top3_correct", "blank_total",
                "blank_correct", "blank_unknown", "blank_false_digit", "digit_false_blank"
            )}
    plot_clear_background(clear_before, clear_after)

    final_rows = []
    for name in ("image84", "image174", "image176"):
        run_dir = one_run("cell_fusion_weight_final", name)
        truth, label_path = sudoku_truth(name)
        recognition = load(run_dir / "recognition.json")
        correction = load(run_dir / "correction.json")
        solution = load(run_dir / "solution.json")
        final_rows.append({
            "image": name,
            "label_path": label_path,
            "run_dir": str(run_dir.relative_to(PROJECT)),
            "recognition": score_matrix(recognition["matrix"], truth),
            "after_constraint": score_matrix(correction["corrected_matrix"], truth),
            "correction_status": correction["status"],
            "correction_changes": len(correction.get("changes", [])),
            "solution_status": solution["status"],
            "quality_class": load(run_dir / "manifest.json").get(
                "quality_assessment", {}
            ).get("quality_class"),
        })
    plot_blur_breakdown(final_rows)

    recent_gui_rows = []
    for name in (
        "image1009", "image122", "image98", "image44", "image30",
        "image1078", "image1040",
    ):
        manifests = sorted((PROJECT / "outputs" / "gui" / name).glob("*/manifest.json"))
        if not manifests:
            raise ValueError("No GUI run for {}".format(name))
        run_dir = manifests[-1].parent
        truth, label_path = sudoku_truth(name)
        recognition = load(run_dir / "recognition.json")
        correction = load(run_dir / "correction.json")
        solution = load(run_dir / "solution.json")
        manifest = load(run_dir / "manifest.json")
        recent_gui_rows.append({
            "image": name,
            "label_path": label_path,
            "run_dir": str(run_dir.relative_to(PROJECT)),
            "recognition_mode": recognition.get("mode"),
            "quality_class": manifest.get("quality_assessment", {}).get("quality_class"),
            "recognition": score_matrix(recognition["matrix"], truth),
            "after_constraint": score_matrix(correction["corrected_matrix"], truth),
            "correction_status": correction["status"],
            "correction_changes": len(correction.get("changes", [])),
            "solution_status": solution["status"],
        })

    cnn = load(PROJECT / "models" / "printed_digit_cnn_dual_v4.evaluation.json")
    scan = load(PROJECT / "outputs" / "evaluation" / "fusion_v4_weight_scan_consensus.json")
    historical = load(PROJECT / "outputs" / "evaluation" / "blurry_lt200_gui_latest.json")
    historical_modes = Counter(
        (item["recognition"] or {}).get("mode")
        for item in historical["results"] if item["recognition"]
    )
    reference = plot_reference_geometry(scan)
    evidence = {
        "sources": {
            "clear_before": "outputs/template_clear_no_circles_20261105",
            "clear_after": "outputs/template_background_fix_full_20261105",
            "fusion_final": "outputs/cell_fusion_weight_final",
            "single_cell_cnn": "models/printed_digit_cnn_dual_v4.evaluation.json",
            "reference_geometry_scan": "outputs/evaluation/fusion_v4_weight_scan_consensus.json",
            "historical_blurry_snapshot": "outputs/evaluation/blurry_lt200_gui_latest.json",
        },
        "clear_before": clear_before,
        "clear_after": clear_after,
        "final_fusion_runs": final_rows,
        "recent_gui_cases": recent_gui_rows,
        "cnn_single_cell": {key: cnn[key] for key in (
            "samples", "accuracy", "top3_accuracy", "rejection", "macro_f1"
        )},
        "reference_geometry_top1_percent": reference,
        "historical_blurry_snapshot": {
            "max_index": historical["max_index"],
            "summary": historical["summary"],
            "recognition_modes": dict(historical_modes),
        },
    }
    path = OUT / "08_evidence_summary.json"
    path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(evidence, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
