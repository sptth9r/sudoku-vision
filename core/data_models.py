"""Data contracts shared by image-processing modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


ImageArray = NDArray[np.uint8]
PointArray = NDArray[np.float32]


@dataclass
class BoardDetection:
    """Result of locating a Sudoku board in the input image."""

    corners: PointArray | None
    confidence: float
    detected: bool
    diagnostics: dict[str, Any] = field(default_factory=dict)
    # Ranked candidates are kept in memory for downstream full-resolution
    # grid validation.  They are serialized separately in diagnostics.
    candidate_corners: list[PointArray] = field(default_factory=list, repr=False)


@dataclass
class GridGeometry:
    """Detected positions of the ten horizontal and vertical grid boundaries."""

    horizontal_lines: NDArray[np.int32]
    vertical_lines: NDArray[np.int32]
    confidence: float
    detected: bool
    diagnostics: dict[str, Any] = field(default_factory=dict)
    horizontal_mask: ImageArray | None = field(default=None, repr=False)
    vertical_mask: ImageArray | None = field(default=None, repr=False)


@dataclass
class CellImage:
    """One cell crop and its stable row/column identity."""

    row: int
    col: int
    image: ImageArray
    is_blank_candidate: bool = False
    raw_image: ImageArray | None = None
    bounds: tuple[int, int, int, int] | None = None
    inner_bounds: tuple[int, int, int, int] | None = None


@dataclass
class CellAnalysis:
    """Pre-recognition evidence for blank, digit candidate, or unknown state."""

    row: int
    col: int
    state: str
    is_blank: bool
    blank_confidence: float
    foreground_ratio: float
    largest_component_ratio: float
    component_count: int
    cleaned_image: ImageArray
    normalized_image: ImageArray | None
    normalized_gray_image: ImageArray | None
    digit_bbox: tuple[int, int, int, int] | None
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RecognitionCandidate:
    """One printed-digit hypothesis with an uncalibrated similarity score."""

    digit: int
    confidence: float
    template_name: str


@dataclass
class CellRecognition:
    """Recognition result kept separate from Sudoku constraint reasoning."""

    row: int
    col: int
    is_blank: bool
    state: str
    candidates: list[RecognitionCandidate]
    predicted_digit: int | None
    recognition_mode: str
    image_index: str
    diagnostics: dict[str, Any] = field(default_factory=dict)

