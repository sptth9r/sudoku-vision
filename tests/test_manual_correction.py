"""Tests for reversible user corrections layered over recognition."""

from sudoku.manual_correction import ManualCorrectionSession


def _recognition() -> dict:
    matrix = [[0] * 9 for _ in range(9)]
    matrix[0][0] = 5
    return {"matrix": matrix, "cells": []}


def test_manual_edit_is_separate_and_reversible() -> None:
    session = ManualCorrectionSession(_recognition())
    session.set_cell(0, 0, 4)
    session.set_cell(1, 1, 7)
    assert session.matrix[0][0] == 4
    assert session.matrix[1][1] == 7
    assert session.base_matrix[0][0] == 5
    assert len(session.to_dict()["edits"]) == 2
    session.reset_cell(0, 0)
    assert session.matrix[0][0] == 5


def test_manual_edit_reports_conflicts() -> None:
    session = ManualCorrectionSession(_recognition())
    session.set_cell(0, 1, 5)
    result = session.to_dict()
    assert result["status"] == "conflicted"
    assert not result["validation"]["valid"]


def test_restore_and_clear_manual_edits() -> None:
    session = ManualCorrectionSession(_recognition())
    session.restore({"edits": [{"row": 2, "col": 3, "manual_value": 8}]})
    assert session.matrix[2][3] == 8
    session.clear()
    assert session.to_dict()["status"] == "unchanged"
