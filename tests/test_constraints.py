"""Tests for explainable Sudoku conflict validation."""

import pytest

from sudoku.constraints import validate_board


def _empty_board() -> list[list[int]]:
    return [[0 for _ in range(9)] for _ in range(9)]


def test_validate_board_reports_row_column_and_box_conflicts() -> None:
    board = _empty_board()
    board[0][0] = 5
    board[0][1] = 5
    board[1][0] = 5
    result = validate_board(board)
    assert not result.valid
    assert {item.unit_type for item in result.conflicts} == {"row", "column", "box"}
    assert (0, 0) in result.conflict_cells


def test_validate_board_accepts_non_conflicting_givens() -> None:
    board = _empty_board()
    board[0][0] = 5
    board[0][1] = 3
    board[1][0] = 6
    assert validate_board(board).valid


def test_validate_board_rejects_invalid_shape_and_digits() -> None:
    with pytest.raises(ValueError):
        validate_board([[0]])
    board = _empty_board()
    board[0][0] = 10
    with pytest.raises(ValueError):
        validate_board(board)
