"""Tests for bounded Top-K Sudoku recognition correction."""

from core.config import CorrectionConfig
from sudoku.corrector import SudokuErrorCorrector


def _recognition(
    first_candidates: list[tuple[int, float]],
    second_candidates: list[tuple[int, float]],
) -> dict:
    matrix = [[0 for _ in range(9)] for _ in range(9)]
    matrix[0][0] = first_candidates[0][0]
    matrix[0][1] = second_candidates[0][0]
    cells = []
    for col, candidates in enumerate((first_candidates, second_candidates)):
        cells.append(
            {
                "row": 0,
                "col": col,
                "state": "recognized",
                "predicted_digit": candidates[0][0],
                "candidates": [
                    {"digit": digit, "confidence": confidence}
                    for digit, confidence in candidates
                ],
            }
        )
    return {
        "mode": "printed_template",
        "confidence_type": "uncalibrated_template_similarity",
        "matrix": matrix,
        "cells": cells,
    }


def test_corrects_low_confidence_conflicting_cell_from_its_candidates() -> None:
    recognition = _recognition([(5, 0.97), (3, 0.10)], [(5, 0.55), (4, 0.50)])
    result = SudokuErrorCorrector().correct(recognition)
    assert result["status"] == "corrected"
    assert result["corrected_matrix"][0][0] == 5
    assert result["corrected_matrix"][0][1] == 4
    assert result["changes"][0]["original_digit"] == 5
    assert result["changes"][0]["corrected_digit"] == 4
    assert result["validation_after"]["valid"]


def test_does_not_silently_choose_between_close_alternatives() -> None:
    recognition = _recognition([(5, 0.55), (3, 0.50)], [(5, 0.54), (4, 0.49)])
    config = CorrectionConfig(min_score_gap=0.20)
    result = SudokuErrorCorrector(config).correct(recognition)
    assert result["status"] == "ambiguous"
    assert result["changes"] == []
    assert result["corrected_matrix"] == result["original_matrix"]


def test_keeps_high_confidence_conflict_unresolved() -> None:
    recognition = _recognition([(5, 0.96), (3, 0.60)], [(5, 0.94), (4, 0.70)])
    result = SudokuErrorCorrector().correct(recognition)
    assert result["status"] == "unresolved"
    assert result["changes"] == []


def test_non_conflicting_board_is_unchanged() -> None:
    recognition = _recognition([(5, 0.90), (3, 0.20)], [(4, 0.80), (2, 0.30)])
    result = SudokuErrorCorrector().correct(recognition)
    assert result["status"] == "unchanged"
    assert result["validation_before"]["valid"]


def _unknown_recognition(
    matrix: list[list[int]],
    candidates: list[tuple[int, float]],
) -> dict:
    return {
        "mode": "printed_cnn",
        "confidence_type": "softmax_probability",
        "matrix": matrix,
        "cells": [
            {
                "row": 0,
                "col": 0,
                "state": "unknown",
                "predicted_digit": None,
                "suggested_digit": candidates[0][0],
                "candidates": [
                    {"digit": digit, "confidence": confidence}
                    for digit, confidence in candidates
                ],
            }
        ],
    }


def test_confirms_only_tentative_candidate_that_preserves_a_solution() -> None:
    solved = [
        [5, 3, 4, 6, 7, 8, 9, 1, 2],
        [6, 7, 2, 1, 9, 5, 3, 4, 8],
        [1, 9, 8, 3, 4, 2, 5, 6, 7],
        [8, 5, 9, 7, 6, 1, 4, 2, 3],
        [4, 2, 6, 8, 5, 3, 7, 9, 1],
        [7, 1, 3, 9, 2, 4, 8, 5, 6],
        [9, 6, 1, 5, 3, 7, 2, 8, 4],
        [2, 8, 7, 4, 1, 9, 6, 3, 5],
        [3, 4, 5, 2, 8, 6, 1, 7, 9],
    ]
    solved[0][0] = 0
    result = SudokuErrorCorrector().correct(
        _unknown_recognition(solved, [(6, 0.60), (5, 0.35)])
    )
    assert result["status"] == "corrected"
    assert result["corrected_matrix"][0][0] == 5
    assert result["tentative_correction"]["accepted_count"] == 1
    assert result["changes"][0]["change_type"] == "tentative_constraint_acceptance"


def test_keeps_tentative_cell_unknown_when_multiple_candidates_are_viable() -> None:
    matrix = [[0 for _ in range(9)] for _ in range(9)]
    result = SudokuErrorCorrector().correct(
        _unknown_recognition(matrix, [(5, 0.60), (6, 0.35)])
    )
    assert result["status"] == "unchanged"
    assert result["corrected_matrix"][0][0] == 0
    assert result["tentative_correction"]["status"] == "ambiguous"
    assert result["tentative_correction"]["accepted_count"] == 0
