"""Select diverse, clean templates for one printed digit from training glyphs."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from image_processing.image_io import read_image, write_image
from recognition.template_matcher import canonicalize_glyph


@dataclass(frozen=True)
class Candidate:
    path: Path
    image: np.ndarray
    foreground_ratio: float
    width_ratio: float
    height_ratio: float
    discarded_foreground_ratio: float


def _prepare_candidate(path: Path) -> Candidate | None:
    image = read_image(path)
    canonical = canonicalize_glyph(image)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(canonical, connectivity=8)
    if count <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = int(np.argmax(areas)) + 1
    total_foreground = int(np.count_nonzero(canonical))
    largest_area = int(stats[largest_label, cv2.CC_STAT_AREA])
    if total_foreground == 0:
        return None
    discarded_ratio = 1.0 - largest_area / total_foreground
    if discarded_ratio > 0.08:
        return None
    cleaned = np.where(labels == largest_label, 255, 0).astype(np.uint8)
    cleaned = canonicalize_glyph(cleaned)
    points = cv2.findNonZero(cleaned)
    if points is None:
        return None
    x, y, width, height = cv2.boundingRect(points)
    foreground_ratio = float(np.count_nonzero(cleaned) / cleaned.size)
    width_ratio = width / cleaned.shape[1]
    height_ratio = height / cleaned.shape[0]
    touches_border = (
        x <= 1
        or y <= 1
        or x + width >= cleaned.shape[1] - 1
        or y + height >= cleaned.shape[0] - 1
    )
    if not 0.025 <= foreground_ratio <= 0.20:
        return None
    if not 0.18 <= width_ratio <= 0.80:
        return None
    if not 0.50 <= height_ratio <= 0.92:
        return None
    if touches_border:
        return None
    return Candidate(
        path=path,
        image=cleaned,
        foreground_ratio=foreground_ratio,
        width_ratio=width_ratio,
        height_ratio=height_ratio,
        discarded_foreground_ratio=discarded_ratio,
    )


def _feature(image: np.ndarray) -> np.ndarray:
    resized = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
    pixels = resized.astype(np.float32).reshape(-1) / 255.0
    moments = cv2.moments(image, binaryImage=True)
    hu = cv2.HuMoments(moments).flatten()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
    return np.concatenate((pixels, 0.03 * hu.astype(np.float32)))


def _binary_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left_fg = left > 0
    right_fg = right > 0
    union = int(np.count_nonzero(left_fg | right_fg))
    if union == 0:
        return 0.0
    iou = np.count_nonzero(left_fg & right_fg) / union
    correlation = float(
        cv2.matchTemplate(
            left.astype(np.float32) / 255.0,
            right.astype(np.float32) / 255.0,
            cv2.TM_CCOEFF_NORMED,
        )[0, 0]
    )
    correlation = float(np.clip((correlation + 1.0) / 2.0, 0.0, 1.0))
    return 0.65 * float(iou) + 0.35 * correlation


def select_candidates(
    candidates: list[Candidate],
    existing: list[np.ndarray],
    count: int,
    seed: int,
    duplicate_similarity: float,
) -> list[tuple[Candidate, int, int]]:
    if len(candidates) < count:
        raise ValueError(f"质量过滤后只有{len(candidates)}张候选，少于请求的{count}张")
    features = np.stack([_feature(candidate.image) for candidate in candidates])
    cluster_count = min(max(count, 2), len(candidates))
    model = KMeans(n_clusters=cluster_count, random_state=seed, n_init=20)
    labels = model.fit_predict(features)
    selected: list[tuple[Candidate, int, int]] = []
    selected_images = list(existing)
    cluster_order = sorted(
        range(cluster_count),
        key=lambda cluster: int(np.count_nonzero(labels == cluster)),
        reverse=True,
    )
    for cluster in cluster_order:
        indices = np.flatnonzero(labels == cluster)
        distances = np.linalg.norm(features[indices] - model.cluster_centers_[cluster], axis=1)
        for local_index in np.argsort(distances):
            candidate = candidates[int(indices[int(local_index)])]
            if any(
                _binary_similarity(candidate.image, other) >= duplicate_similarity
                for other in selected_images
            ):
                continue
            cluster_size = int(len(indices))
            selected.append((candidate, cluster, cluster_size))
            selected_images.append(candidate.image)
            break
        if len(selected) >= count:
            break
    if len(selected) < count:
        selected_paths = {item[0].path for item in selected}
        remaining = [candidate for candidate in candidates if candidate.path not in selected_paths]
        while remaining and len(selected) < count:
            candidate = min(
                remaining,
                key=lambda item: max(
                    _binary_similarity(item.image, other) for other in selected_images
                ),
            )
            selected.append((candidate, -1, 1))
            selected_images.append(candidate.image)
            remaining.remove(candidate)
    if len(selected) < count:
        raise ValueError(f"去重后只能选择{len(selected)}张模板")
    return selected


def _reference_consistent(
    candidate: Candidate,
    references: dict[int, list[np.ndarray]],
    digit: int,
    minimum_margin: float,
) -> bool:
    scores = {
        reference_digit: max(
            _binary_similarity(candidate.image, reference)
            for reference in reference_images
        )
        for reference_digit, reference_images in references.items()
        if reference_images
    }
    if digit not in scores:
        raise ValueError(f"参考模板缺少目标数字{digit}")
    best_negative = max(score for key, score in scores.items() if key != digit)
    return scores[digit] - best_negative >= minimum_margin


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "processed" / "cnn_digits_v2" / "train" / "4",
    )
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "templates" / "printed" / "4")
    parser.add_argument("--digit", type=int, default=4, choices=range(1, 10))
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--duplicate-similarity", type=float, default=0.94)
    parser.add_argument("--minimum-reference-margin", type=float, default=-0.01)
    parser.add_argument("--replace-generated", action="store_true")
    args = parser.parse_args()
    if args.count < 1:
        raise ValueError("count必须为正数")

    if args.replace_generated:
        for path in args.output.glob(f"train{args.digit}_*.png"):
            path.unlink()
    paths = sorted(path for path in args.source.glob("*.png") if path.is_file())
    quality_candidates = [candidate for path in paths if (candidate := _prepare_candidate(path))]
    reference_root = args.output.parent
    references: dict[int, list[np.ndarray]] = {}
    for reference_digit in range(1, 10):
        reference_paths = sorted(
            path
            for path in (reference_root / str(reference_digit)).glob("*.png")
            if path.is_file() and not path.name.startswith("train")
        )
        references[reference_digit] = [
            canonicalize_glyph(read_image(path)) for path in reference_paths
        ]
    candidates = [
        candidate
        for candidate in quality_candidates
        if _reference_consistent(
            candidate,
            references,
            args.digit,
            args.minimum_reference_margin,
        )
    ]
    existing_paths = sorted(path for path in args.output.glob("*.png") if path.is_file())
    existing = [canonicalize_glyph(read_image(path)) for path in existing_paths]
    selected = select_candidates(
        candidates,
        existing,
        args.count,
        args.seed,
        args.duplicate_similarity,
    )

    records: list[dict[str, object]] = []
    for candidate, cluster, cluster_size in selected:
        destination = args.output / f"train{args.digit}_{candidate.path.stem}.png"
        write_image(destination, candidate.image)
        records.append(
            {
                "source": str(candidate.path.resolve()),
                "destination": str(destination.resolve()),
                "cluster": cluster,
                "cluster_size": cluster_size,
                "foreground_ratio": candidate.foreground_ratio,
                "width_ratio": candidate.width_ratio,
                "height_ratio": candidate.height_ratio,
                "discarded_foreground_ratio": candidate.discarded_foreground_ratio,
            }
        )
    manifest = {
        "digit": args.digit,
        "source_split": "cnn_digits_v2/train",
        "source_candidates": len(paths),
        "quality_candidates": len(quality_candidates),
        "reference_consistent_candidates": len(candidates),
        "existing_templates": len(existing_paths),
        "selected_templates": len(records),
        "seed": args.seed,
        "duplicate_similarity": args.duplicate_similarity,
        "minimum_reference_margin": args.minimum_reference_margin,
        "records": records,
    }
    manifest_path = args.output / "optimization_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
