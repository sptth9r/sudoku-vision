"""Tests for per-cell template/CNN evidence fusion."""

from core.data_models import CellRecognition, RecognitionCandidate
from recognition.fusion_recognizer import fuse_recognition_boards


def _board(
    top_digit: int,
    scores: list[tuple[int, float]],
    mode: str,
    state: str = "recognized",
) -> list[CellRecognition]:
    results = []
    for row in range(9):
        for col in range(9):
            results.append(
                CellRecognition(
                    row=row,
                    col=col,
                    is_blank=False,
                    state=state,
                    candidates=[
                        RecognitionCandidate(digit, score, mode)
                        for digit, score in scores
                    ],
                    predicted_digit=top_digit if state == "recognized" else None,
                    recognition_mode=mode,
                    image_index=f"r{row:02d}_c{col:02d}",
                )
            )
    return results


def test_agreement_is_accepted() -> None:
    template = _board(8, [(8, 0.90), (3, 0.60), (5, 0.55)], "template")
    cnn = _board(8, [(8, 0.72), (3, 0.18), (5, 0.10)], "cnn")
    fused = fuse_recognition_boards(template, cnn)
    assert fused[0].state == "recognized"
    assert fused[0].predicted_digit == 8
    assert fused[0].diagnostics["decision"] == "branch_agreement"


def test_clear_template_shape_can_override_cnn_font_confusion() -> None:
    template = _board(4, [(4, 0.94), (5, 0.64), (3, 0.61)], "template")
    cnn = _board(7, [(7, 0.93), (4, 0.06), (2, 0.01)], "cnn")
    fused = fuse_recognition_boards(template, cnn, quality_class="normal")
    assert fused[0].state == "recognized"
    assert fused[0].predicted_digit == 4
    assert fused[0].diagnostics["decision"] == "template_shape_evidence"


def test_severe_blur_can_favor_strong_cnn() -> None:
    template = _board(3, [(3, 0.72), (8, 0.70), (5, 0.66)], "template")
    cnn = _board(8, [(8, 0.88), (3, 0.07), (5, 0.05)], "cnn")
    fused = fuse_recognition_boards(template, cnn, quality_class="severe_blur")
    assert fused[0].state == "recognized"
    assert fused[0].predicted_digit == 8
    assert fused[0].diagnostics["decision"] == "cnn_calibrated_evidence"
    assert fused[0].diagnostics["weights"] == {"template": 0.40, "cnn": 0.60}


def test_mild_blur_uses_validation_selected_weights() -> None:
    template = _board(3, [(3, 0.78), (8, 0.74), (5, 0.70)], "template")
    cnn = _board(8, [(8, 0.86), (3, 0.09), (5, 0.05)], "cnn")
    fused = fuse_recognition_boards(template, cnn, quality_class="mild_blur")
    assert fused[0].predicted_digit == 8
    assert fused[0].diagnostics["weights"] == {"template": 0.30, "cnn": 0.70}


def test_two_weak_but_agreeing_branches_can_form_consensus() -> None:
    template = _board(4, [(4, 0.75), (7, 0.73), (2, 0.60)], "template")
    cnn = _board(
        4,
        [(4, 0.53), (7, 0.37), (2, 0.10)],
        "cnn",
        state="unknown",
    )
    fused = fuse_recognition_boards(template, cnn, quality_class="mild_blur")
    assert fused[0].state == "recognized"
    assert fused[0].predicted_digit == 4
    assert fused[0].diagnostics["decision"] == "branch_agreement_consensus"
