"""Headless smoke tests for the first PyQt6 interface milestone."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json

from PyQt6.QtGui import QColor, QImage
from PyQt6.QtWidgets import QApplication, QMessageBox

from ui.main_window import MainWindow
from ui.widgets.sudoku_board import SudokuBoardWidget


_QT_APP: QApplication | None = None


def _app() -> QApplication:
    global _QT_APP
    existing = QApplication.instance()
    if existing is not None:
        _QT_APP = existing
    elif _QT_APP is None:
        _QT_APP = QApplication([])
    return _QT_APP


def test_board_keeps_recognition_payload() -> None:
    _app()
    board = SudokuBoardWidget()
    payload = {
        "cells": [
            {
                "row": 2,
                "col": 4,
                "state": "recognized",
                "predicted_digit": 7,
                "candidates": [],
            }
        ]
    }
    board.set_recognition(payload)
    assert board.cell_payload(2, 4)["predicted_digit"] == 7
    assert board.cell_payload(0, 0) is None


def test_board_keeps_tentative_unknown_suggestion() -> None:
    _app()
    board = SudokuBoardWidget()
    board.set_recognition(
        {
            "cells": [
                {
                    "row": 3,
                    "col": 6,
                    "state": "unknown",
                    "predicted_digit": None,
                    "suggested_digit": 8,
                    "suggestion_source": "largest_candidate",
                }
            ]
        }
    )

    cell = board.cell_payload(3, 6)
    assert cell["state"] == "unknown"
    assert cell["predicted_digit"] is None
    assert cell["suggested_digit"] == 8


def test_board_exposes_correction_without_overwriting_recognition() -> None:
    _app()
    board = SudokuBoardWidget()
    board.set_recognition(
        {"cells": [{"row": 0, "col": 1, "state": "recognized", "predicted_digit": 5}]}
    )
    board.set_correction(
        {
            "status": "corrected",
            "corrected_matrix": [[0, 4] + [0] * 7] + [[0] * 9 for _ in range(8)],
            "validation_before": {
                "conflicts": [{"cells": [[0, 0], [0, 1]]}]
            },
            "changes": [
                {
                    "row": 0,
                    "col": 1,
                    "original_digit": 5,
                    "corrected_digit": 4,
                    "candidate_rank": 2,
                }
            ],
        }
    )
    cell = board.cell_payload(0, 1)
    assert cell["predicted_digit"] == 5
    assert cell["correction"]["corrected_digit"] == 4


def test_board_exposes_manual_override_and_conflict() -> None:
    _app()
    board = SudokuBoardWidget()
    board.set_recognition(
        {"cells": [{"row": 1, "col": 2, "state": "recognized", "predicted_digit": 3}]}
    )
    board.set_manual_correction(
        {
            "edits": [
                {"row": 1, "col": 2, "base_value": 3, "manual_value": 8}
            ],
            "validation": {
                "conflicts": [{"cells": [[1, 2], [1, 5]]}]
            },
        }
    )
    cell = board.cell_payload(1, 2)
    assert cell["predicted_digit"] == 3
    assert cell["manual_correction"]["manual_value"] == 8
    assert cell["constraint_conflict"]


def test_board_distinguishes_solver_filled_cells() -> None:
    _app()
    board = SudokuBoardWidget()
    board.set_recognition(
        {"cells": [{"row": 0, "col": 0, "state": "recognized", "predicted_digit": 5}]}
    )
    solution = [[(col + row * 3) % 9 + 1 for col in range(9)] for row in range(9)]
    inputs = [[0] * 9 for _ in range(9)]
    inputs[0][0] = 5
    board.set_solution(
        {"status": "unique", "input_matrix": inputs, "solutions": [solution]}
    )
    assert board.cell_payload(0, 0).get("solver_digit") is None
    assert board.cell_payload(0, 1)["solver_digit"] == solution[0][1]


def test_board_shows_selected_solution_for_multiple_answers() -> None:
    _app()
    board = SudokuBoardWidget()
    board.set_recognition({"cells": []})
    first = [[1] * 9 for _ in range(9)]
    second = [[2] * 9 for _ in range(9)]
    inputs = [[0] * 9 for _ in range(9)]
    inputs[0][0] = 5
    board.set_solution({
        "status": "multiple", "input_matrix": inputs,
        "solutions": [first, second], "selected_solution_index": 1,
    })
    assert board.cell_payload(0, 0) is None
    assert board.cell_payload(0, 1)["solver_digit"] == 2
    board.clear_solution()
    assert board.cell_payload(0, 1) is None


def test_main_window_starts_without_an_input() -> None:
    _app()
    window = MainWindow()
    assert not window.start_button.isEnabled()
    assert not window.export_button.isEnabled()
    assert window.recognizer_combo.count() == 4
    assert window.recognizer_combo.findData("fusion") >= 0
    assert window._build_config().cnn_recognition.model_path.name == (
        "printed_digit_cnn_dual_v4.pt"
    )
    assert not window.correction_button.isEnabled()
    window.close()


def test_main_window_loads_input_and_saved_recognition(tmp_path, monkeypatch) -> None:
    _app()
    source = tmp_path / "sudoku.png"
    image = QImage(90, 90, QImage.Format.Format_RGB32)
    image.fill(QColor("white"))
    assert image.save(str(source))

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    payload = {
        "recognized_count": 1,
        "unknown_count": 0,
        "blank_count": 80,
        "cells": [
            {
                "row": 0,
                "col": 0,
                "state": "recognized",
                "predicted_digit": 4,
                "recognition_mode": "printed_template",
                "candidates": [{"digit": 4, "confidence": 0.91}],
                "diagnostics": {"margin": 0.22},
            }
        ],
    }
    (run_dir / "recognition.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    (run_dir / "correction.json").write_text(
        json.dumps(
            {
                "status": "unchanged",
                "message": "识别盘面没有直接约束冲突",
                "corrected_matrix": [[0] * 9 for _ in range(9)],
                "validation_before": {"valid": True, "conflicts": []},
                "changes": [],
                "search": {"explored_nodes": 0, "valid_assignments": 0},
            }
        ),
        encoding="utf-8",
    )

    window = MainWindow()
    window._load_input(source)
    window._run_dir = run_dir
    window._load_run_result(run_dir)

    assert window.start_button.isEnabled()
    assert window.export_button.isEnabled()
    assert window.board_widget.cell_payload(0, 0)["predicted_digit"] == 4
    assert window.correction_button.isEnabled()
    assert window.solution_button.isEnabled()
    assert "无约束冲突" in window.result_summary.text()
    assert "数字 1" in window.result_summary.text()

    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: None)
    window._solve_current_board()
    solved = json.loads((run_dir / "solution.json").read_text(encoding="utf-8"))
    assert solved["status"] == "multiple"
    assert "多解" in window.result_summary.text()
    assert "显示其中一组" in window.result_summary.text()
    assert solved["selected_solution_index"] == 0
    assert window.board_widget.cell_payload(0, 1)["solver_digit"] == solved["solutions"][0][0][1]

    reloaded = MainWindow()
    reloaded._load_input(source)
    reloaded._run_dir = run_dir
    reloaded._load_run_result(run_dir)
    assert reloaded.board_widget.cell_payload(0, 1)["solver_digit"] == solved["solutions"][0][0][1]
    assert "多解（显示其中一组）" in reloaded.result_summary.text()
    reloaded.close()

    window._show_cell_detail(0, 1)
    window.manual_value_combo.setCurrentIndex(window.manual_value_combo.findData(7))
    window._apply_manual_edit()
    manual = json.loads((run_dir / "manual_correction.json").read_text(encoding="utf-8"))
    assert manual["matrix"][0][1] == 7
    assert manual["edits"][0]["manual_value"] == 7
    assert "手动 1 格" in window.result_summary.text()
    window.close()

    restored_window = MainWindow()
    restored_window._load_input(source)
    restored_window._run_dir = run_dir
    restored_window._load_run_result(run_dir)
    restored = restored_window.board_widget.cell_payload(0, 1)
    assert restored["manual_correction"]["manual_value"] == 7
    assert "手动 1 格" in restored_window.result_summary.text()
    restored_window.close()
