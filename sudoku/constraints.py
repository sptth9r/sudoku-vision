"""Explainable row, column, and box constraint validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable


@dataclass(frozen=True)
class ConstraintConflict:
    unit_type: str
    unit_index: int
    digit: int
    cells: tuple[tuple[int, int], ...]

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["cells"] = [list(cell) for cell in self.cells]
        return payload


@dataclass(frozen=True)
class BoardValidation:
    valid: bool
    conflicts: tuple[ConstraintConflict, ...]

    @property
    def conflict_cells(self) -> set[tuple[int, int]]:
        return {cell for conflict in self.conflicts for cell in conflict.cells}

    def to_dict(self) -> dict:
        return {
            "valid": self.valid,
            "conflict_count": len(self.conflicts),
            "conflicts": [conflict.to_dict() for conflict in self.conflicts],
        }


def _normalize_board(board: Iterable[Iterable[int | None]]) -> list[list[int]]:
    matrix = [list(row) for row in board]
    if len(matrix) != 9 or any(len(row) != 9 for row in matrix):
        raise ValueError("数独盘面必须是9×9")
    normalized: list[list[int]] = []
    for row in matrix:
        values: list[int] = []
        for value in row:
            digit = 0 if value is None else int(value)
            if not 0 <= digit <= 9:
                raise ValueError("数独格值必须位于0到9")
            values.append(digit)
        normalized.append(values)
    return normalized


def _unit_conflicts(
    values: list[tuple[int, int, int]],
    unit_type: str,
    unit_index: int,
) -> list[ConstraintConflict]:
    by_digit: dict[int, list[tuple[int, int]]] = {}
    for row, col, digit in values:
        if digit:
            by_digit.setdefault(digit, []).append((row, col))
    return [
        ConstraintConflict(unit_type, unit_index, digit, tuple(cells))
        for digit, cells in sorted(by_digit.items())
        if len(cells) > 1
    ]


def validate_board(board: Iterable[Iterable[int | None]]) -> BoardValidation:
    """Return every duplicate-given conflict without solving empty cells."""
    matrix = _normalize_board(board)
    conflicts: list[ConstraintConflict] = []
    for row in range(9):
        conflicts.extend(
            _unit_conflicts(
                [(row, col, matrix[row][col]) for col in range(9)],
                "row",
                row,
            )
        )
    for col in range(9):
        conflicts.extend(
            _unit_conflicts(
                [(row, col, matrix[row][col]) for row in range(9)],
                "column",
                col,
            )
        )
    for box_row in range(3):
        for box_col in range(3):
            cells = [
                (row, col, matrix[row][col])
                for row in range(box_row * 3, box_row * 3 + 3)
                for col in range(box_col * 3, box_col * 3 + 3)
            ]
            conflicts.extend(
                _unit_conflicts(cells, "box", box_row * 3 + box_col)
            )
    return BoardValidation(valid=not conflicts, conflicts=tuple(conflicts))
