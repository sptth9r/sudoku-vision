"""Visual diagnostics for recognition constraint correction."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def build_correction_map(result: dict[str, Any], tile_size: int = 80) -> np.ndarray:
    original = result["original_matrix"]
    corrected = result["corrected_matrix"]
    conflict_cells = {
        tuple(cell)
        for conflict in result["validation_before"]["conflicts"]
        for cell in conflict["cells"]
    }
    changed_cells = {
        (int(change["row"]), int(change["col"]))
        for change in result.get("changes", [])
    }
    remaining_tentative = {
        (int(cell["row"]), int(cell["col"])): cell
        for cell in result.get("tentative_correction", {}).get(
            "remaining_cells", []
        )
    }
    canvas = np.full((tile_size * 9, tile_size * 9, 3), 250, dtype=np.uint8)
    for row in range(9):
        for col in range(9):
            x0, y0 = col * tile_size, row * tile_size
            if (row, col) in changed_cells:
                color = (235, 205, 135)
            elif (row, col) in remaining_tentative:
                color = (207, 240, 255)
            elif (row, col) in conflict_cells:
                color = (145, 175, 245)
            elif original[row][col]:
                color = (205, 235, 205)
            else:
                color = (245, 245, 245)
            cv2.rectangle(
                canvas,
                (x0, y0),
                (x0 + tile_size - 1, y0 + tile_size - 1),
                color,
                -1,
            )
            value = corrected[row][col]
            tentative = remaining_tentative.get((row, col))
            label = str(value) if value else ""
            if not value and tentative and tentative.get("suggested_digit"):
                label = f"{int(tentative['suggested_digit'])}?"
            if label:
                cv2.putText(
                    canvas,
                    label,
                    (x0 + 27, y0 + 53),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.25,
                    (25, 25, 25),
                    2,
                    cv2.LINE_AA,
                )
            if (row, col) in changed_cells:
                change = next(
                    item
                    for item in result.get("changes", [])
                    if int(item["row"]) == row and int(item["col"]) == col
                )
                prefix = (
                    f"{change['original_digit']}?"
                    if change.get("change_type")
                    == "tentative_constraint_acceptance"
                    else str(original[row][col])
                )
                cv2.putText(
                    canvas,
                    f"{prefix}->{corrected[row][col]}",
                    (x0 + 5, y0 + tile_size - 7),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.34,
                    (90, 50, 0),
                    1,
                    cv2.LINE_AA,
                )
    for index in range(10):
        width = 3 if index % 3 == 0 else 1
        position = index * tile_size
        cv2.line(canvas, (position, 0), (position, tile_size * 9), (35, 35, 35), width)
        cv2.line(canvas, (0, position), (tile_size * 9, position), (35, 35, 35), width)
    cv2.putText(
        canvas,
        result["status"].upper(),
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (20, 20, 130),
        1,
        cv2.LINE_AA,
    )
    return canvas
