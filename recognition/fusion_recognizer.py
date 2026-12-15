"""Per-cell fusion of template similarity and calibrated CNN candidates."""

from __future__ import annotations

from typing import Any

import numpy as np

from core.data_models import CellRecognition, RecognitionCandidate


QUALITY_FUSION_WEIGHTS: dict[str, tuple[float, float]] = {
    "sharp": (0.60, 0.40),
    "normal": (0.60, 0.40),
    "mild_blur": (0.30, 0.70),
    "severe_blur": (0.40, 0.60),
}


def _candidate_payload(item: CellRecognition) -> list[dict[str, Any]]:
    return [
        {
            "digit": candidate.digit,
            "confidence": candidate.confidence,
            "source": candidate.template_name,
        }
        for candidate in item.candidates
    ]


def _distribution(
    item: CellRecognition,
    source: str,
) -> dict[int, float]:
    if not item.candidates:
        return {}
    digits = [candidate.digit for candidate in item.candidates]
    values = np.asarray(
        [candidate.confidence for candidate in item.candidates],
        dtype=np.float64,
    )
    if source == "template":
        # Template scores are similarities rather than probabilities.  A
        # local softmax preserves their rank/margin without comparing their
        # raw scale directly with CNN softmax probabilities.
        shifted = (values - float(values.max())) / 0.10
        weights = np.exp(np.clip(shifted, -30.0, 0.0))
    else:
        weights = np.clip(values, 1e-8, None)
    total = float(weights.sum())
    if total <= 0:
        return {}
    return {
        int(digit): float(weight / total)
        for digit, weight in zip(digits, weights)
    }


def fuse_recognition_boards(
    template_results: list[CellRecognition],
    cnn_results: list[CellRecognition],
    quality_class: str = "normal",
    weight_override: tuple[float, float] | None = None,
) -> list[CellRecognition]:
    """Fuse aligned board results while retaining branch diagnostics.

    Clear/normal boards favor exact template shape evidence; severe blur
    favors the CNN.  Disagreements remain unknown unless one branch supplies
    strong, margin-separated evidence after branch-local normalization.
    """
    if len(template_results) != 81 or len(cnn_results) != 81:
        raise ValueError("逐格融合需要模板和CNN各提供81格结果")
    template_by_position = {
        (item.row, item.col): item for item in template_results
    }
    cnn_by_position = {(item.row, item.col): item for item in cnn_results}
    if template_by_position.keys() != cnn_by_position.keys():
        raise ValueError("模板与CNN结果坐标不一致")

    if weight_override is not None:
        template_weight, cnn_weight = weight_override
        if (
            template_weight < 0
            or cnn_weight < 0
            or abs(template_weight + cnn_weight - 1.0) > 1e-6
        ):
            raise ValueError("融合权重必须非负且总和为1")
    else:
        template_weight, cnn_weight = QUALITY_FUSION_WEIGHTS.get(
            quality_class,
            QUALITY_FUSION_WEIGHTS["normal"],
        )

    fused: list[CellRecognition] = []
    for position in sorted(template_by_position):
        template_item = template_by_position[position]
        cnn_item = cnn_by_position[position]
        row, col = position
        if template_item.is_blank and cnn_item.is_blank:
            fused.append(
                CellRecognition(
                    row=row,
                    col=col,
                    is_blank=True,
                    state="blank",
                    candidates=[],
                    predicted_digit=None,
                    recognition_mode="printed_cell_fusion",
                    image_index=f"r{row:02d}_c{col:02d}",
                    diagnostics={
                        "decision": "both_branches_blank",
                        "template_state": template_item.state,
                        "cnn_state": cnn_item.state,
                    },
                )
            )
            continue

        template_distribution = _distribution(template_item, "template")
        cnn_distribution = _distribution(cnn_item, "cnn")
        digits = sorted(set(template_distribution) | set(cnn_distribution))
        if not digits:
            fused.append(
                CellRecognition(
                    row=row,
                    col=col,
                    is_blank=False,
                    state="unknown",
                    candidates=[],
                    predicted_digit=None,
                    recognition_mode="printed_cell_fusion",
                    image_index=f"r{row:02d}_c{col:02d}",
                    diagnostics={
                        "decision": "no_branch_candidates",
                        "template_state": template_item.state,
                        "cnn_state": cnn_item.state,
                    },
                )
            )
            continue

        template_top = (
            template_item.candidates[0].digit if template_item.candidates else None
        )
        cnn_top = cnn_item.candidates[0].digit if cnn_item.candidates else None
        agreement = template_top is not None and template_top == cnn_top
        combined = {
            digit: (
                template_weight * template_distribution.get(digit, 0.0)
                + cnn_weight * cnn_distribution.get(digit, 0.0)
            )
            for digit in digits
        }
        if agreement and template_top is not None:
            combined[template_top] += 0.08
        combined_total = sum(combined.values())
        combined = {
            digit: score / combined_total
            for digit, score in combined.items()
        }
        ranked = sorted(combined.items(), key=lambda item: item[1], reverse=True)
        top_digit, top_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = top_score - second_score

        template_margin = (
            template_item.candidates[0].confidence
            - template_item.candidates[1].confidence
            if len(template_item.candidates) > 1
            else 1.0
        )
        cnn_margin = (
            cnn_item.candidates[0].confidence
            - cnn_item.candidates[1].confidence
            if len(cnn_item.candidates) > 1
            else 1.0
        )
        template_strong = bool(
            template_item.candidates
            and template_item.candidates[0].confidence >= 0.78
            and template_margin >= 0.07
        )
        cnn_strong = bool(
            cnn_item.candidates
            and cnn_item.state == "recognized"
            and cnn_item.candidates[0].confidence >= 0.65
            and cnn_margin >= 0.10
        )
        if agreement and (template_strong or cnn_strong):
            accepted = top_score >= 0.42
            decision = "branch_agreement"
        elif agreement:
            accepted = top_score >= 0.54 and margin >= 0.18
            decision = (
                "branch_agreement_consensus"
                if accepted
                else "branch_agreement_weak"
            )
        elif top_digit == template_top and template_strong:
            accepted = top_score >= 0.45 and margin >= 0.06
            decision = "template_shape_evidence"
        elif top_digit == cnn_top and cnn_strong:
            accepted = top_score >= 0.45 and margin >= 0.08
            decision = "cnn_calibrated_evidence"
        else:
            accepted = False
            decision = "branch_disagreement_kept_unknown"

        candidates = [
            RecognitionCandidate(
                digit=int(digit),
                confidence=float(score),
                template_name="fusion_weighted_evidence",
            )
            for digit, score in ranked[:3]
        ]
        fused.append(
            CellRecognition(
                row=row,
                col=col,
                is_blank=False,
                state="recognized" if accepted else "unknown",
                candidates=candidates,
                predicted_digit=int(top_digit) if accepted else None,
                recognition_mode="printed_cell_fusion",
                image_index=f"r{row:02d}_c{col:02d}",
                diagnostics={
                    "decision": decision,
                    "agreement": agreement,
                    "fusion_score": top_score,
                    "fusion_margin": margin,
                    "quality_class": quality_class,
                    "weights": {
                        "template": template_weight,
                        "cnn": cnn_weight,
                    },
                    "template": {
                        "state": template_item.state,
                        "predicted_digit": template_item.predicted_digit,
                        "top_digit": template_top,
                        "margin": template_margin,
                        "candidates": _candidate_payload(template_item),
                    },
                    "cnn": {
                        "state": cnn_item.state,
                        "predicted_digit": cnn_item.predicted_digit,
                        "top_digit": cnn_top,
                        "margin": cnn_margin,
                        "candidates": _candidate_payload(cnn_item),
                    },
                },
            )
        )
    return fused
