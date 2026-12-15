"""Self-contained Sudoku solver with MRV and constraint propagation."""

from __future__ import annotations

from time import perf_counter
from typing import Iterable

from sudoku.constraints import validate_board


ALL_DIGITS_MASK = sum(1 << digit for digit in range(1, 10))


def _normalize(board: Iterable[Iterable[int | None]]) -> list[list[int]]:
    matrix = [[0 if value is None else int(value) for value in row] for row in board]
    if len(matrix) != 9 or any(len(row) != 9 for row in matrix):
        raise ValueError("数独盘面必须是9×9")
    if any(not 0 <= value <= 9 for row in matrix for value in row):
        raise ValueError("数独格值必须位于0到9")
    return matrix


class SudokuSolver:
    """Find up to ``max_solutions`` while preserving the input givens."""

    def solve(
        self,
        board: Iterable[Iterable[int | None]],
        max_solutions: int = 2,
    ) -> dict:
        if max_solutions < 1:
            raise ValueError("max_solutions不能小于1")
        started = perf_counter()
        matrix = _normalize(board)
        original = [row[:] for row in matrix]
        validation = validate_board(matrix)
        base = {
            "method": "backtracking_mrv_forward_checking_propagation",
            "input_matrix": original,
            "max_solutions": max_solutions,
            "given_count": sum(value != 0 for row in matrix for value in row),
        }
        if not validation.valid:
            return {
                **base,
                "status": "invalid",
                "message": "当前盘面存在行、列或宫重复，不能求解",
                "solution_count": 0,
                "solution_count_status": "0",
                "solutions": [],
                "selected_solution_index": None,
                "search_nodes": 0,
                "propagated_assignments": 0,
                "elapsed_ms": (perf_counter() - started) * 1000,
                "validation": validation.to_dict(),
            }

        row_masks = [0] * 9
        col_masks = [0] * 9
        box_masks = [0] * 9
        for row in range(9):
            for col in range(9):
                value = matrix[row][col]
                if value:
                    bit = 1 << value
                    row_masks[row] |= bit
                    col_masks[col] |= bit
                    box_masks[(row // 3) * 3 + col // 3] |= bit

        solutions: list[list[list[int]]] = []
        search_nodes = 0
        propagated_assignments = 0

        def candidates(row: int, col: int) -> int:
            used = row_masks[row] | col_masks[col] | box_masks[(row // 3) * 3 + col // 3]
            return ALL_DIGITS_MASK & ~used

        def place(row: int, col: int, digit: int) -> None:
            bit = 1 << digit
            matrix[row][col] = digit
            row_masks[row] |= bit
            col_masks[col] |= bit
            box_masks[(row // 3) * 3 + col // 3] |= bit

        def remove(row: int, col: int, digit: int) -> None:
            bit = ~(1 << digit)
            matrix[row][col] = 0
            row_masks[row] &= bit
            col_masks[col] &= bit
            box_masks[(row // 3) * 3 + col // 3] &= bit

        def search() -> None:
            nonlocal search_nodes, propagated_assignments
            if len(solutions) >= max_solutions:
                return
            search_nodes += 1
            propagated: list[tuple[int, int, int]] = []
            while True:
                best: tuple[int, int, int] | None = None
                best_count = 10
                single: tuple[int, int, int] | None = None
                dead_end = False
                empty_found = False
                for row in range(9):
                    for col in range(9):
                        if matrix[row][col]:
                            continue
                        empty_found = True
                        mask = candidates(row, col)
                        count = mask.bit_count()
                        if count == 0:
                            dead_end = True
                            break
                        if count == 1:
                            single = (row, col, mask)
                            break
                        if count < best_count:
                            best_count = count
                            best = (row, col, mask)
                    if dead_end or single is not None:
                        break
                if dead_end:
                    break
                if not empty_found:
                    solutions.append([row[:] for row in matrix])
                    break
                if single is None:
                    if best is None:
                        break
                    row, col, mask = best
                    while mask and len(solutions) < max_solutions:
                        bit = mask & -mask
                        digit = bit.bit_length() - 1
                        place(row, col, digit)
                        search()
                        remove(row, col, digit)
                        mask ^= bit
                    break
                row, col, mask = single
                digit = mask.bit_length() - 1
                place(row, col, digit)
                propagated.append((row, col, digit))
                propagated_assignments += 1

            for row, col, digit in reversed(propagated):
                remove(row, col, digit)

        search()
        count = len(solutions)
        status = (
            "no_solution"
            if count == 0
            else "solution_found"
            if count == 1 and max_solutions == 1
            else "unique"
            if count == 1
            else "multiple"
        )
        messages = {
            "no_solution": "当前给定数字无法形成完整数独解",
            "solution_found": "已找到一个解，但当前搜索上限不足以判断唯一性",
            "unique": "已找到唯一解",
            "multiple": "已找到多个解，当前盘面不能确定唯一答案",
        }
        return {
            **base,
            "status": status,
            "message": messages[status],
            "solution_count": count,
            "solution_count_status": (
                "0"
                if count == 0
                else "at_least_1"
                if status == "solution_found"
                else "1"
                if count == 1
                else "at_least_2"
            ),
            "solutions": solutions,
            "selected_solution_index": 0 if solutions else None,
            "search_nodes": search_nodes,
            "propagated_assignments": propagated_assignments,
            "elapsed_ms": (perf_counter() - started) * 1000,
            "validation": validation.to_dict(),
        }
