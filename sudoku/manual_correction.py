"""User-authored Sudoku recognition corrections kept separate from automation."""

from __future__ import annotations

from typing import Any

from sudoku.constraints import BoardValidation, validate_board


def _matrix_copy(matrix: list[list[int | None]]) -> list[list[int]]:
    return [[0 if value is None else int(value) for value in row] for row in matrix]


class ManualCorrectionSession:
    """Maintain reversible user edits on top of the automatic result."""

    def __init__(
        self,
        recognition: dict[str, Any],
        correction: dict[str, Any] | None = None,
    ) -> None:
        source = (
            correction.get("corrected_matrix")
            if correction and correction.get("corrected_matrix") is not None
            else recognition.get("matrix")
        )
        if source is None:
            raise ValueError("识别结果缺少9×9矩阵")
        self.base_matrix = _matrix_copy(source)
        validate_board(self.base_matrix)
        self._edits: dict[tuple[int, int], int] = {}

    @property
    def edits(self) -> dict[tuple[int, int], int]:
        return dict(self._edits)

    @property
    def matrix(self) -> list[list[int]]:
        matrix = [row[:] for row in self.base_matrix]
        for (row, col), value in self._edits.items():
            matrix[row][col] = value
        return matrix

    @property
    def validation(self) -> BoardValidation:
        return validate_board(self.matrix)

    def set_cell(self, row: int, col: int, value: int) -> None:
        if not 0 <= row < 9 or not 0 <= col < 9:
            raise ValueError("单元格坐标必须位于0到8")
        if not 0 <= value <= 9:
            raise ValueError("手动值必须位于0到9")
        if value == self.base_matrix[row][col]:
            self._edits.pop((row, col), None)
        else:
            self._edits[(row, col)] = value

    def reset_cell(self, row: int, col: int) -> None:
        self._edits.pop((row, col), None)

    def clear(self) -> None:
        self._edits.clear()

    def restore(self, payload: dict[str, Any]) -> None:
        self.clear()
        for edit in payload.get("edits", []):
            self.set_cell(
                int(edit["row"]),
                int(edit["col"]),
                int(edit["manual_value"]),
            )

    def to_dict(self) -> dict[str, Any]:
        validation = self.validation
        edits = [
            {
                "row": row,
                "col": col,
                "base_value": self.base_matrix[row][col],
                "manual_value": value,
                "reason": "user_override",
            }
            for (row, col), value in sorted(self._edits.items())
        ]
        return {
            "method": "manual_user_override",
            "status": (
                "unchanged"
                if not edits
                else "valid"
                if validation.valid
                else "conflicted"
            ),
            "base_matrix": [row[:] for row in self.base_matrix],
            "matrix": self.matrix,
            "edits": edits,
            "validation": validation.to_dict(),
        }
