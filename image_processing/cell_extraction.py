"""Extract and visualize 81 row-major Sudoku cells."""

from __future__ import annotations

import cv2
import numpy as np

from core.config import GridConfig
from core.data_models import CellImage, GridGeometry
from core.exceptions import GridNotFoundError


def extract_cells(
    board_image: np.ndarray,
    grid_geometry: GridGeometry,
    config: GridConfig | None = None,
) -> list[CellImage]:
    """Extract 81 row-major cells using detected local grid coordinates."""
    config = config or GridConfig()
    if not grid_geometry.detected:
        reason = grid_geometry.diagnostics.get("failure_reason", "网格未通过质量验证")
        raise GridNotFoundError(reason)
    horizontal = np.asarray(grid_geometry.horizontal_lines, dtype=np.int32)
    vertical = np.asarray(grid_geometry.vertical_lines, dtype=np.int32)
    if len(horizontal) != 10 or len(vertical) != 10:
        raise GridNotFoundError("切分需要10条横边界和10条竖边界")
    if np.any(np.diff(horizontal) <= 0) or np.any(np.diff(vertical) <= 0):
        raise GridNotFoundError("网格坐标必须严格递增")

    height, width = board_image.shape[:2]
    horizontal_widths = grid_geometry.diagnostics["horizontal"].get("widths", [1] * 10)
    vertical_widths = grid_geometry.diagnostics["vertical"].get("widths", [1] * 10)

    def safe_margin(cell_extent: int, detected_line_width: int | float) -> int:
        """Use measured line width without allowing a broad shadow to erase a cell."""
        fixed = int(round(cell_extent * config.inner_margin_ratio))
        maximum = max(fixed, int(round(cell_extent * config.max_line_margin_ratio)))
        measured = int(np.ceil(float(detected_line_width) / 2.0)) + 2
        return max(fixed, min(measured, maximum))

    cells: list[CellImage] = []
    for row in range(config.grid_size):
        for col in range(config.grid_size):
            x0 = int(np.clip(vertical[col], 0, width - 1))
            x1 = int(np.clip(vertical[col + 1], x0 + 1, width - 1))
            y0 = int(np.clip(horizontal[row], 0, height - 1))
            y1 = int(np.clip(horizontal[row + 1], y0 + 1, height - 1))
            raw = board_image[y0 : y1 + 1, x0 : x1 + 1].copy()
            cell_width = x1 - x0
            cell_height = y1 - y0
            left_margin = safe_margin(cell_width, vertical_widths[col])
            right_margin = safe_margin(cell_width, vertical_widths[col + 1])
            top_margin = safe_margin(cell_height, horizontal_widths[row])
            bottom_margin = safe_margin(cell_height, horizontal_widths[row + 1])

            # A grid projection can merge a real line with a broad page shadow.
            # If both capped margins would still leave too little evidence,
            # retry with the stable fixed-ratio crop instead of returning a
            # narrow strip that the blank detector cannot recover from.
            minimum_inner_width = max(
                1,
                int(round(cell_width * config.min_inner_size_ratio)),
            )
            minimum_inner_height = max(
                1,
                int(round(cell_height * config.min_inner_size_ratio)),
            )
            if cell_width - left_margin - right_margin + 1 < minimum_inner_width:
                left_margin = right_margin = int(
                    round(cell_width * config.inner_margin_ratio)
                )
            if cell_height - top_margin - bottom_margin + 1 < minimum_inner_height:
                top_margin = bottom_margin = int(
                    round(cell_height * config.inner_margin_ratio)
                )
            inner_x0 = min(x1, x0 + left_margin)
            inner_x1 = max(inner_x0 + 1, x1 - right_margin + 1)
            inner_y0 = min(y1, y0 + top_margin)
            inner_y1 = max(inner_y0 + 1, y1 - bottom_margin + 1)
            inner = board_image[inner_y0:inner_y1, inner_x0:inner_x1].copy()
            cells.append(
                CellImage(
                    row=row,
                    col=col,
                    image=inner,
                    raw_image=raw,
                    bounds=(x0, y0, x1, y1),
                    inner_bounds=(inner_x0, inner_y0, inner_x1 - 1, inner_y1 - 1),
                )
            )
    return cells


def build_cells_montage(cells: list[CellImage], tile_size: int = 100) -> np.ndarray:
    """Build a labeled 9-by-9 contact sheet for visual QA."""
    if len(cells) != 81:
        raise ValueError("单元格总览需要恰好81格")
    montage = np.full((tile_size * 9, tile_size * 9, 3), 245, dtype=np.uint8)
    for cell in cells:
        image = cell.image
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        available = tile_size - 8
        scale = min(available / image.shape[1], available / image.shape[0])
        resized = cv2.resize(
            image,
            (max(1, int(round(image.shape[1] * scale))), max(1, int(round(image.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        y0 = cell.row * tile_size + (tile_size - resized.shape[0]) // 2
        x0 = cell.col * tile_size + (tile_size - resized.shape[1]) // 2
        montage[y0 : y0 + resized.shape[0], x0 : x0 + resized.shape[1]] = resized
        origin = (cell.col * tile_size, cell.row * tile_size)
        cv2.rectangle(
            montage,
            origin,
            (origin[0] + tile_size - 1, origin[1] + tile_size - 1),
            (80, 80, 80),
            1,
        )
        cv2.putText(
            montage,
            f"{cell.row},{cell.col}",
            (origin[0] + 3, origin[1] + 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )
    return montage

