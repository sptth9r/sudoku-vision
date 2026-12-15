"""Interactive 9x9 board for recognized Sudoku cells."""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import QPoint, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen
from PyQt6.QtWidgets import QWidget


class SudokuBoardWidget(QWidget):
    """Render blank, recognized, and unknown cells with Sudoku boundaries."""

    cell_selected = pyqtSignal(int, int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._cells: dict[tuple[int, int], dict[str, Any]] = {}
        self._correction_changes: dict[tuple[int, int], dict[str, Any]] = {}
        self._manual_edits: dict[tuple[int, int], dict[str, Any]] = {}
        self._solution_values: dict[tuple[int, int], int] = {}
        self._conflict_cells: set[tuple[int, int]] = set()
        self._corrected_matrix: list[list[int]] | None = None
        self._selected: tuple[int, int] | None = None
        self.setMinimumSize(320, 320)
        self.setToolTip("单击格子查看原图、归一化图和 Top-3 候选")

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(430, 430)

    def clear_board(self) -> None:
        self._cells.clear()
        self._correction_changes.clear()
        self._manual_edits.clear()
        self._solution_values.clear()
        self._conflict_cells.clear()
        self._corrected_matrix = None
        self._selected = None
        self.update()

    def set_recognition(self, payload: dict[str, Any]) -> None:
        self._cells = {
            (int(cell["row"]), int(cell["col"])): cell
            for cell in payload.get("cells", [])
        }
        self._correction_changes.clear()
        self._manual_edits.clear()
        self._solution_values.clear()
        self._conflict_cells.clear()
        self._corrected_matrix = None
        self._selected = None
        self.update()

    def set_manual_correction(self, payload: dict[str, Any]) -> None:
        """Overlay user edits and their current constraint conflicts."""
        self._manual_edits = {
            (int(edit["row"]), int(edit["col"])): edit
            for edit in payload.get("edits", [])
        }
        self._solution_values.clear()
        self._conflict_cells = {
            (int(row), int(col))
            for conflict in payload.get("validation", {}).get("conflicts", [])
            for row, col in conflict.get("cells", [])
        }
        self.update()

    def clear_manual_correction(self) -> None:
        self._manual_edits.clear()
        self._solution_values.clear()
        self._conflict_cells.clear()
        self.update()

    def set_correction(self, payload: dict[str, Any]) -> None:
        """Overlay correction results without mutating recognition payloads."""
        self._correction_changes.clear()
        self._solution_values.clear()
        self._conflict_cells = {
            (int(row), int(col))
            for conflict in payload.get("validation_before", {}).get("conflicts", [])
            for row, col in conflict.get("cells", [])
        }
        self._corrected_matrix = payload.get("corrected_matrix")
        if payload.get("status") == "corrected":
            self._correction_changes = {
                (int(change["row"]), int(change["col"])): change
                for change in payload.get("changes", [])
            }
        self.update()

    def set_solution(self, payload: dict[str, Any]) -> None:
        """Show the selected valid solution while preserving the input givens."""
        self._solution_values.clear()
        solutions = payload.get("solutions") or []
        selected = payload.get("selected_solution_index", 0)
        if (
            payload.get("status") in {"unique", "multiple", "solution_found"}
            and isinstance(selected, int)
            and 0 <= selected < len(solutions)
            and payload.get("input_matrix") is not None
        ):
            solution = solutions[selected]
            inputs = payload["input_matrix"]
            self._solution_values = {
                (row, col): int(solution[row][col])
                for row in range(9)
                for col in range(9)
                if int(inputs[row][col]) == 0
            }
        self.update()

    def clear_solution(self) -> None:
        self._solution_values.clear()
        self.update()

    def cell_payload(self, row: int, col: int) -> dict[str, Any] | None:
        cell = self._cells.get((row, col))
        change = self._correction_changes.get((row, col))
        manual_edit = self._manual_edits.get((row, col))
        solver_digit = self._solution_values.get((row, col))
        if cell is None and change is None and manual_edit is None and solver_digit is None:
            return None
        payload = dict(cell or {})
        if change is not None:
            payload["correction"] = dict(change)
        if manual_edit is not None:
            payload["manual_correction"] = dict(manual_edit)
        if solver_digit is not None:
            payload["solver_digit"] = solver_digit
        if (row, col) in self._conflict_cells:
            payload["constraint_conflict"] = True
        return payload

    def _board_rect(self):
        side = min(self.width(), self.height()) - 12
        left = (self.width() - side) / 2
        top = (self.height() - side) / 2
        return left, top, side

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        left, top, side = self._board_rect()
        cell_size = side / 9
        colors = {
            "blank": QColor("#f4f5f7"),
            "recognized": QColor("#e8f6ec"),
            "unknown": QColor("#fff0cf"),
            "conflict": QColor("#fde2e2"),
            "corrected": QColor("#dcecff"),
            "manual": QColor("#eee2ff"),
            "solution": QColor("#e1f5f4"),
        }
        painter.setFont(QFont("Segoe UI", max(12, int(cell_size * 0.42)), QFont.Weight.DemiBold))
        for row in range(9):
            for col in range(9):
                x = left + col * cell_size
                y = top + row * cell_size
                cell = self._cells.get((row, col))
                state = cell.get("state", "blank") if cell else "blank"
                change = self._correction_changes.get((row, col))
                manual_edit = self._manual_edits.get((row, col))
                solver_digit = self._solution_values.get((row, col))
                if manual_edit is not None and (row, col) in self._conflict_cells:
                    fill_color = colors["conflict"]
                elif manual_edit is not None:
                    fill_color = colors["manual"]
                elif change is not None:
                    fill_color = colors["corrected"]
                elif solver_digit is not None:
                    fill_color = colors["solution"]
                elif (row, col) in self._conflict_cells:
                    fill_color = colors["conflict"]
                else:
                    fill_color = colors.get(state, colors["unknown"])
                painter.fillRect(int(x), int(y), int(cell_size + 1), int(cell_size + 1), fill_color)
                label = ""
                if manual_edit is not None:
                    label = str(manual_edit["manual_value"] or "")
                elif change is not None:
                    label = str(change["corrected_digit"])
                elif solver_digit is not None:
                    label = str(solver_digit)
                elif cell:
                    if state == "recognized":
                        label = str(cell.get("predicted_digit") or "")
                    elif state == "unknown":
                        suggested = int(cell.get("suggested_digit") or 0)
                        label = str(suggested) if suggested else ""
                if manual_edit is not None:
                    painter.setPen(
                        QColor("#a12622")
                        if (row, col) in self._conflict_cells
                        else QColor("#6f2da8")
                    )
                elif change is not None:
                    painter.setPen(QColor("#1659a5"))
                elif solver_digit is not None:
                    painter.setPen(QColor("#087f8c"))
                elif (row, col) in self._conflict_cells:
                    painter.setPen(QColor("#a12622"))
                else:
                    painter.setPen(QColor("#17212b") if state != "unknown" else QColor("#a65b00"))
                painter.drawText(
                    int(x),
                    int(y),
                    int(cell_size),
                    int(cell_size),
                    Qt.AlignmentFlag.AlignCenter,
                    label,
                )
                if self._selected == (row, col):
                    painter.setPen(QPen(QColor("#276ef1"), 3))
                    painter.drawRect(int(x + 2), int(y + 2), int(cell_size - 4), int(cell_size - 4))
        for index in range(10):
            width = 3 if index % 3 == 0 else 1
            painter.setPen(QPen(QColor("#20242a"), width))
            offset = index * cell_size
            painter.drawLine(QPoint(int(left + offset), int(top)), QPoint(int(left + offset), int(top + side)))
            painter.drawLine(QPoint(int(left), int(top + offset)), QPoint(int(left + side), int(top + offset)))

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt API
        if event.button() != Qt.MouseButton.LeftButton:
            return
        left, top, side = self._board_rect()
        point = event.position()
        if not (left <= point.x() < left + side and top <= point.y() < top + side):
            return
        col = min(8, int((point.x() - left) / (side / 9)))
        row = min(8, int((point.y() - top) / (side / 9)))
        self._selected = (row, col)
        self.update()
        self.cell_selected.emit(row, col)
