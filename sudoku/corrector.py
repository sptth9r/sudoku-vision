"""Confidence-aware correction of conflicting recognized Sudoku givens."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from core.config import CorrectionConfig
from sudoku.constraints import BoardValidation, validate_board
from sudoku.solver import SudokuSolver


@dataclass(frozen=True)
class _Option:
    digit: int
    confidence: float
    rank: int


def _copy_matrix(matrix: list[list[int | None]]) -> list[list[int]]:
    return [
        [0 if value is None else int(value) for value in row]
        for row in matrix
    ]


class SudokuErrorCorrector:
    """Change only conflicting, sufficiently uncertain recognized cells."""

    def __init__(self, config: CorrectionConfig | None = None) -> None:
        self.config = config or CorrectionConfig()

    @staticmethod
    def _candidate_options(cell: dict[str, Any]) -> list[_Option]:
        options: list[_Option] = []
        seen: set[int] = set()
        for rank, candidate in enumerate(cell.get("candidates", []), start=1):
            digit = int(candidate["digit"])
            if digit in seen:
                continue
            seen.add(digit)
            options.append(
                _Option(digit, float(candidate.get("confidence", 0.0)), rank)
            )
        predicted = cell.get("predicted_digit")
        if predicted is not None and int(predicted) not in seen:
            options.insert(0, _Option(int(predicted), 0.0, 1))
        return options

    def _correct_recognized_conflicts(
        self,
        recognition: dict[str, Any],
    ) -> dict[str, Any]:
        original = _copy_matrix(recognition["matrix"])
        validation_before = validate_board(original)
        base_result: dict[str, Any] = {
            "method": "top_k_conflict_cells_without_sudoku_solving",
            "recognition_mode": recognition.get("mode"),
            "confidence_type": recognition.get("confidence_type"),
            "original_matrix": original,
            "corrected_matrix": original,
            "validation_before": validation_before.to_dict(),
            "validation_after": validation_before.to_dict(),
            "changes": [],
            "search": {
                "explored_nodes": 0,
                "valid_assignments": 0,
                "max_changed_cells": self.config.max_changed_cells,
            },
        }
        if validation_before.valid:
            return {**base_result, "status": "unchanged", "message": "识别盘面没有直接约束冲突"}

        cells_by_position = {
            (int(cell["row"]), int(cell["col"])): cell
            for cell in recognition.get("cells", [])
        }
        mutable: dict[tuple[int, int], list[_Option]] = {}
        locked_conflict_cells: list[list[int]] = []
        for position in sorted(validation_before.conflict_cells):
            cell = cells_by_position.get(position, {})
            options = self._candidate_options(cell)
            top_confidence = options[0].confidence if options else 1.0
            alternatives = [
                option
                for option in options[1 : self.config.top_k]
                if option.confidence >= self.config.min_candidate_confidence
            ]
            if (
                top_confidence <= self.config.max_auto_change_confidence
                and alternatives
            ):
                mutable[position] = [options[0], *alternatives]
            else:
                locked_conflict_cells.append(list(position))

        if not mutable:
            return {
                **base_result,
                "status": "unresolved",
                "message": "冲突格均为高置信度或没有可用候选，未自动修改",
                "locked_conflict_cells": locked_conflict_cells,
            }

        positions = sorted(mutable)
        solutions: list[tuple[float, list[list[int]], list[dict[str, Any]]]] = []
        explored_nodes = 0

        def search(
            index: int,
            matrix: list[list[int]],
            changes: list[dict[str, Any]],
            score: float,
        ) -> None:
            nonlocal explored_nodes
            explored_nodes += 1
            if len(changes) > self.config.max_changed_cells:
                return
            if index == len(positions):
                validation = validate_board(matrix)
                if validation.valid and changes:
                    solutions.append((score, [row[:] for row in matrix], changes[:]))
                return
            row, col = positions[index]
            original_digit = original[row][col]
            original_option = mutable[(row, col)][0]
            for option in mutable[(row, col)]:
                matrix[row][col] = option.digit
                partial = validate_board(matrix)
                # Conflicts involving cells that are still mutable may disappear
                # later. Conflicts involving only fixed/processed cells cannot.
                remaining = set(positions[index + 1 :])
                if any(
                    not any(cell in remaining for cell in conflict.cells)
                    for conflict in partial.conflicts
                ):
                    matrix[row][col] = original_digit
                    continue
                changed = option.digit != original_digit
                if changed:
                    change = {
                        "row": row,
                        "col": col,
                        "original_digit": original_digit,
                        "corrected_digit": option.digit,
                        "original_confidence": original_option.confidence,
                        "corrected_confidence": option.confidence,
                        "candidate_rank": option.rank,
                        "change_type": "recognized_conflict_correction",
                        "reason": "resolves_row_column_or_box_conflict",
                    }
                    changes.append(change)
                search(
                    index + 1,
                    matrix,
                    changes,
                    score
                    + math.log(max(option.confidence, self.config.score_epsilon))
                    - (self.config.change_penalty if changed else 0.0),
                )
                if changed:
                    changes.pop()
                matrix[row][col] = original_digit

        search(0, [row[:] for row in original], [], 0.0)
        base_result["search"] = {
            "explored_nodes": explored_nodes,
            "valid_assignments": len(solutions),
            "max_changed_cells": self.config.max_changed_cells,
        }
        if not solutions:
            return {
                **base_result,
                "status": "unresolved",
                "message": "Top-K候选范围内没有无冲突盘面，未自动修改",
                "locked_conflict_cells": locked_conflict_cells,
            }

        solutions.sort(key=lambda item: item[0], reverse=True)
        best_score, best_matrix, best_changes = solutions[0]
        score_gap = (
            best_score - solutions[1][0]
            if len(solutions) > 1
            else float("inf")
        )
        base_result["search"].update(
            {
                "best_score": best_score,
                "second_best_score": solutions[1][0] if len(solutions) > 1 else None,
                "score_gap": score_gap if math.isfinite(score_gap) else None,
            }
        )
        if len(solutions) > 1 and score_gap < self.config.min_score_gap:
            return {
                **base_result,
                "status": "ambiguous",
                "message": "存在多个分数接近的合法候选盘面，未自动修改",
                "proposed_changes": best_changes,
                "locked_conflict_cells": locked_conflict_cells,
            }

        validation_after: BoardValidation = validate_board(best_matrix)
        return {
            **base_result,
            "status": "corrected",
            "message": f"已依据Top-K候选纠正{len(best_changes)}个冲突格",
            "corrected_matrix": best_matrix,
            "validation_after": validation_after.to_dict(),
            "changes": best_changes,
            "locked_conflict_cells": locked_conflict_cells,
        }

    def _correct_tentative_unknowns(
        self,
        recognition: dict[str, Any],
        result: dict[str, Any],
    ) -> dict[str, Any]:
        """Accept an unknown digit only when constraints leave one viable Top-K choice."""
        cells = [
            cell
            for cell in recognition.get("cells", [])
            if cell.get("state") == "unknown" and cell.get("candidates")
        ]
        section: dict[str, Any] = {
            "method": "iterative_top_k_constraint_and_solvability_filter",
            "status": "unchanged",
            "input_count": len(cells),
            "evaluated_count": 0,
            "accepted_count": 0,
            "solver_checks": 0,
            "accepted_cells": [],
            "remaining_cells": [],
        }
        result["tentative_correction"] = section
        if not self.config.enable_tentative_constraint_correction or not cells:
            return result
        if result.get("status") not in {"unchanged", "corrected"}:
            section.update(
                {
                    "status": "skipped",
                    "message": "正式识别冲突尚未可靠解决，暂不采纳黄色候选",
                }
            )
            return result
        if len(cells) > self.config.max_tentative_cells:
            section.update(
                {
                    "status": "skipped_too_many",
                    "message": (
                        f"黄色候选共{len(cells)}格，超过安全搜索上限"
                        f"{self.config.max_tentative_cells}格"
                    ),
                }
            )
            return result

        matrix = _copy_matrix(result["corrected_matrix"])
        pending = {
            (int(cell["row"]), int(cell["col"])): cell
            for cell in cells
        }
        solver = SudokuSolver()
        latest_reviews: dict[tuple[int, int], dict[str, Any]] = {}

        while pending:
            uniquely_viable: list[tuple[float, tuple[int, int], _Option, dict[str, Any]]] = []
            latest_reviews = {}
            for position, cell in sorted(pending.items()):
                options = [
                    option
                    for option in self._candidate_options(cell)[: self.config.top_k]
                    if option.confidence
                    >= self.config.tentative_min_candidate_confidence
                ]
                viable: list[_Option] = []
                rejected: list[dict[str, Any]] = []
                row, col = position
                for option in options:
                    trial = [values[:] for values in matrix]
                    trial[row][col] = option.digit
                    if not validate_board(trial).valid:
                        rejected.append(
                            {
                                "digit": option.digit,
                                "candidate_rank": option.rank,
                                "reason": "row_column_or_box_conflict",
                            }
                        )
                        continue
                    solve_result = solver.solve(trial, max_solutions=1)
                    section["solver_checks"] += 1
                    if solve_result["solution_count"] == 0:
                        rejected.append(
                            {
                                "digit": option.digit,
                                "candidate_rank": option.rank,
                                "reason": "no_complete_solution",
                            }
                        )
                        continue
                    viable.append(option)
                review = {
                    "row": row,
                    "col": col,
                    "suggested_digit": int(cell.get("suggested_digit") or 0),
                    "viable_candidates": [
                        {
                            "digit": option.digit,
                            "confidence": option.confidence,
                            "candidate_rank": option.rank,
                        }
                        for option in viable
                    ],
                    "rejected_candidates": rejected,
                }
                latest_reviews[position] = review
                if len(viable) == 1:
                    option = viable[0]
                    uniquely_viable.append(
                        (option.confidence, position, option, review)
                    )

            if not uniquely_viable:
                break

            # Apply one decision and re-evaluate the rest. This prevents two
            # independently valid choices from becoming mutually inconsistent.
            _, position, option, review = max(
                uniquely_viable,
                key=lambda item: (item[0], -item[1][0], -item[1][1]),
            )
            row, col = position
            cell = pending.pop(position)
            suggested = int(cell.get("suggested_digit") or 0)
            matrix[row][col] = option.digit
            change = {
                "row": row,
                "col": col,
                "original_digit": suggested,
                "corrected_digit": option.digit,
                "original_confidence": (
                    float(cell["candidates"][0].get("confidence", 0.0))
                    if cell.get("candidates")
                    else 0.0
                ),
                "corrected_confidence": option.confidence,
                "candidate_rank": option.rank,
                "change_type": "tentative_constraint_acceptance",
                "source_state": "unknown",
                "reason": "only_candidate_preserving_constraints_and_solvability",
            }
            result.setdefault("changes", []).append(change)
            section["accepted_cells"].append({**review, **change})

        # The last pass without a unique choice was evaluated against the final
        # matrix, so its reviews can be reused without repeating solver calls.
        remaining_reviews = [
            latest_reviews[position]
            for position in sorted(pending)
            if position in latest_reviews
        ]

        accepted_count = len(section["accepted_cells"])
        section.update(
            {
                "status": (
                    "corrected"
                    if accepted_count and not pending
                    else "partially_corrected"
                    if accepted_count
                    else "ambiguous"
                ),
                "evaluated_count": len(cells),
                "accepted_count": accepted_count,
                "remaining_cells": remaining_reviews,
                "message": (
                    f"约束唯一确定{accepted_count}个黄色候选，"
                    f"仍有{len(pending)}格保留待复核"
                ),
            }
        )
        if accepted_count:
            result["corrected_matrix"] = matrix
            result["validation_after"] = validate_board(matrix).to_dict()
            result["status"] = "corrected"
            conflict_change_count = sum(
                change.get("change_type") != "tentative_constraint_acceptance"
                for change in result.get("changes", [])
            )
            result["message"] = (
                f"已纠正{conflict_change_count}个冲突格，并由约束确认"
                f"{accepted_count}个黄色候选"
            )
        return result

    def correct(self, recognition: dict[str, Any]) -> dict[str, Any]:
        """Correct conflicting digits, then conservatively confirm unknown candidates."""
        result = self._correct_recognized_conflicts(recognition)
        result["method"] = "top_k_conflict_and_tentative_constraint_correction"
        return self._correct_tentative_unknowns(recognition, result)
