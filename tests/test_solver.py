"""Tests for Sudoku solving and solution-count status."""

from sudoku.solver import SudokuSolver


PUZZLE = [
    [5, 3, 0, 0, 7, 0, 0, 0, 0],
    [6, 0, 0, 1, 9, 5, 0, 0, 0],
    [0, 9, 8, 0, 0, 0, 0, 6, 0],
    [8, 0, 0, 0, 6, 0, 0, 0, 3],
    [4, 0, 0, 8, 0, 3, 0, 0, 1],
    [7, 0, 0, 0, 2, 0, 0, 0, 6],
    [0, 6, 0, 0, 0, 0, 2, 8, 0],
    [0, 0, 0, 4, 1, 9, 0, 0, 5],
    [0, 0, 0, 0, 8, 0, 0, 7, 9],
]

SOLUTION = [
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


def test_solves_unique_puzzle_without_changing_givens() -> None:
    result = SudokuSolver().solve(PUZZLE)
    assert result["status"] == "unique"
    assert result["solutions"] == [SOLUTION]
    assert result["solution_count_status"] == "1"
    assert result["search_nodes"] >= 1


def test_rejects_directly_conflicting_board() -> None:
    board = [row[:] for row in PUZZLE]
    board[0][2] = 5
    result = SudokuSolver().solve(board)
    assert result["status"] == "invalid"
    assert result["solutions"] == []


def test_reports_multiple_solutions_without_claiming_uniqueness() -> None:
    result = SudokuSolver().solve([[0] * 9 for _ in range(9)])
    assert result["status"] == "multiple"
    assert result["solution_count"] == 2
    assert result["solution_count_status"] == "at_least_2"
    assert result["selected_solution_index"] == 0
    assert len(result["solutions"]) == 2
    assert result["solutions"][0] != result["solutions"][1]


def test_one_solution_search_limit_does_not_claim_uniqueness() -> None:
    result = SudokuSolver().solve(PUZZLE, max_solutions=1)
    assert result["status"] == "solution_found"
    assert result["solution_count_status"] == "at_least_1"


def test_valid_but_inconsistent_givens_have_no_solution() -> None:
    board = [row[:] for row in PUZZLE]
    board[0][2] = 1
    result = SudokuSolver().solve(board)
    assert result["status"] == "no_solution"
