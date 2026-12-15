"""Tests for printed multi-template digit recognition."""

from pathlib import Path

import cv2
import numpy as np

from core.config import TemplateMatchingConfig
from image_processing.image_io import write_image
from recognition.template_matcher import PrintedTemplateRecognizer, canonicalize_glyph


def _make_library(root: Path) -> None:
    for digit in range(1, 10):
        image = np.zeros((64, 64), dtype=np.uint8)
        cv2.putText(
            image,
            str(digit),
            (12, 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.8,
            255,
            4,
            cv2.LINE_AA,
        )
        write_image(root / str(digit) / f"synthetic_{digit}.png", image)


def test_canonicalize_preserves_nonempty_glyph() -> None:
    image = np.zeros((90, 40), dtype=np.uint8)
    cv2.rectangle(image, (10, 15), (25, 75), 255, -1)
    result = canonicalize_glyph(image)
    assert result.shape == (64, 64)
    assert np.count_nonzero(result) > 0


def test_template_recognizer_returns_top_k_and_accepts_match(tmp_path: Path) -> None:
    _make_library(tmp_path)
    config = TemplateMatchingConfig(
        template_root=tmp_path,
        top_k=3,
        min_score=0.40,
        min_margin=0.01,
        translation_radius=0,
    )
    recognizer = PrintedTemplateRecognizer(config)
    query = np.zeros((64, 64), dtype=np.uint8)
    cv2.putText(query, "5", (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 255, 4, cv2.LINE_AA)

    result = recognizer.recognize(query, 2, 4)

    assert result.predicted_digit == 5
    assert result.state == "recognized"
    assert len(result.candidates) == 3
    assert result.candidates[0].digit == 5
    assert result.diagnostics["confidence_type"] == "uncalibrated_template_similarity"


def test_ambiguous_match_can_be_rejected(tmp_path: Path) -> None:
    _make_library(tmp_path)
    recognizer = PrintedTemplateRecognizer(
        TemplateMatchingConfig(
            template_root=tmp_path,
            min_score=0.0,
            min_margin=1.0,
            translation_radius=0,
        )
    )
    query = np.zeros((64, 64), dtype=np.uint8)
    cv2.putText(query, "3", (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 255, 4)
    result = recognizer.recognize(query, 0, 0)
    assert result.predicted_digit is None
    assert result.state == "unknown"
