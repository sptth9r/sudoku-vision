"""Component-based blank, digit-candidate, and unknown cell analysis."""

from __future__ import annotations

import cv2
import numpy as np

from core.config import CellProcessingConfig
from core.data_models import CellAnalysis


def _binary_variants(cell_image: np.ndarray) -> list[tuple[str, np.ndarray]]:
    if not isinstance(cell_image, np.ndarray) or cell_image.size == 0:
        raise ValueError("单元格图像不能为空")
    if cell_image.ndim == 2:
        gray = cell_image
    elif cell_image.ndim == 3 and cell_image.shape[2] == 3:
        gray = cv2.cvtColor(cell_image, cv2.COLOR_BGR2GRAY)
    elif cell_image.ndim == 3 and cell_image.shape[2] == 4:
        gray = cv2.cvtColor(cell_image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError("单元格必须是灰度、BGR 或 BGRA 图像")
    if gray.dtype != np.uint8:
        raise ValueError("单元格图像必须是 uint8")
    unique = np.unique(gray)
    if len(unique) <= 2 and set(int(value) for value in unique).issubset({0, 255}):
        binary = gray.copy()
        # Upstream sources use both polarities: local thresholding produces
        # white glyphs on black, while the global grid mask can retain a
        # white cell background with black glyphs.  Treat the minority tone
        # as foreground so a white blank cell is not interpreted as one huge
        # digit component.
        if np.count_nonzero(binary) > binary.size * 0.5:
            binary = cv2.bitwise_not(binary)
        return [("binary_input", binary)]
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    adaptive = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        15,
        5,
    )
    adaptive_no_blur = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        15,
        5,
    )
    unsharp = cv2.addWeighted(gray, 1.45, blurred, -0.45, 0)
    unsharp_adaptive = cv2.adaptiveThreshold(
        unsharp,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        15,
        5,
    )
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(gray)
    clahe_blurred = cv2.GaussianBlur(clahe, (3, 3), 0)
    clahe_adaptive = cv2.adaptiveThreshold(
        clahe_blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        15,
        4,
    )
    _, clahe_otsu = cv2.threshold(
        clahe_blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
    )
    kernel_side = max(9, int(round(min(gray.shape) * 0.35)))
    if kernel_side % 2 == 0:
        kernel_side += 1
    blackhat = cv2.morphologyEx(
        gray,
        cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_side, kernel_side)),
    )
    _, blackhat_binary = cv2.threshold(
        blackhat,
        0,
        255,
        cv2.THRESH_BINARY | cv2.THRESH_OTSU,
    )
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return [
        ("adaptive", adaptive),
        ("adaptive_no_blur", adaptive_no_blur),
        ("unsharp_adaptive", unsharp_adaptive),
        (
            "clahe_adaptive",
            cv2.morphologyEx(clahe_adaptive, cv2.MORPH_CLOSE, close_kernel),
        ),
        ("clahe_otsu", cv2.morphologyEx(clahe_otsu, cv2.MORPH_CLOSE, close_kernel)),
        (
            "blackhat_otsu",
            cv2.morphologyEx(blackhat_binary, cv2.MORPH_CLOSE, close_kernel),
        ),
    ]


def _select_binary_variant(
    variants: list[tuple[str, np.ndarray]],
    config: CellProcessingConfig,
    cell_image: np.ndarray,
) -> tuple[str, np.ndarray]:
    """Prefer a centered digit-sized component, not simply more foreground."""
    if cell_image.ndim == 2:
        source_gray = cell_image
    elif cell_image.shape[2] == 3:
        source_gray = cv2.cvtColor(cell_image, cv2.COLOR_BGR2GRAY)
    else:
        source_gray = cv2.cvtColor(cell_image, cv2.COLOR_BGRA2GRAY)

    def plausible_components(binary: np.ndarray) -> tuple[list[dict[str, int]], int, int]:
        _, components, _ = _filter_components(binary, config)
        height, width = binary.shape
        plausible = []
        for component in components:
            width_ratio = component["width"] / width
            height_ratio = component["height"] / height
            area_ratio = component["area"] / (height * width)
            if (
                area_ratio >= config.min_digit_area_ratio
                and 0.08 <= width_ratio <= 0.70
                and config.min_digit_extent_ratio <= height_ratio <= 0.88
            ):
                plausible.append(component)
        return plausible, height, width

    # Preserve the established path on sharp cells.  Blurry cells compare all
    # variants because an apparently plausible blob may already have merged
    # distinct strokes.
    base_components, _, _ = plausible_components(variants[0][1])
    cell_laplacian = float(cv2.Laplacian(source_gray, cv2.CV_64F).var())
    if base_components and cell_laplacian >= config.blurred_cell_laplacian_threshold:
        return variants[0]

    best_name, best_binary = variants[0]
    best_score = float("-inf")
    for name, binary in variants:
        components, height, width = plausible_components(binary)
        image_area = height * width
        for component in components:
            width_ratio = component["width"] / width
            height_ratio = component["height"] / height
            area_ratio = component["area"] / image_area
            x, y = component["x"], component["y"]
            crop = source_gray[
                y : y + component["height"],
                x : x + component["width"],
            ]
            raw_contrast = float(
                np.median(source_gray) - np.percentile(crop, 20)
            )
            if raw_contrast < 12.0:
                continue
            center_x = (component["x"] + component["width"] / 2.0) / width
            center_y = (component["y"] + component["height"] / 2.0) / height
            center_distance = float(np.hypot(center_x - 0.5, center_y - 0.5))
            horizontal_line_penalty = (
                0.9
                if width_ratio >= config.interior_line_extent_ratio
                and height_ratio <= config.interior_line_thickness_ratio
                else 0.0
            )
            score = (
                1.4 * height_ratio
                + 0.35 * min(area_ratio / 0.10, 1.0)
                - 0.45 * center_distance
                - 0.04 * max(0, len(components) - 1)
                + 0.01 * min(raw_contrast, 30.0)
                - horizontal_line_penalty
                + (0.04 if name == "adaptive" else 0.0)
            )
            if score > best_score:
                best_name, best_binary, best_score = name, binary, score
    return best_name, best_binary


def _filter_components(
    binary: np.ndarray,
    config: CellProcessingConfig,
) -> tuple[
    np.ndarray,
    list[dict[str, int]],
    list[dict[str, int | str]],
]:
    height, width = binary.shape
    image_area = height * width
    minimum_area = max(3, int(round(image_area * config.min_component_area_ratio)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cleaned = np.zeros_like(binary)
    kept: list[dict[str, int]] = []
    removed: list[dict[str, int | str]] = []
    for label in range(1, count):
        x, y, component_width, component_height, area = (
            int(value) for value in stats[label]
        )
        touches_border = (
            x <= 0
            or y <= 0
            or x + component_width >= width
            or y + component_height >= height
        )
        horizontal_border_line = (
            component_width >= width * config.border_touch_ratio
            and component_height <= height * config.border_line_thickness_ratio
        )
        vertical_border_line = (
            component_height >= height * config.border_touch_ratio
            and component_width <= width * config.border_line_thickness_ratio
        )
        elongated_border_line = touches_border and (
            horizontal_border_line or vertical_border_line
        )
        width_ratio = component_width / width
        height_ratio = component_height / height
        oversized_cell_region = (
            width_ratio >= config.max_component_extent_ratio
            and height_ratio >= config.max_component_extent_ratio
        )
        interior_horizontal_line = (
            width_ratio >= config.interior_line_extent_ratio
            and height_ratio <= config.interior_line_thickness_ratio
        )
        interior_vertical_line = (
            height_ratio >= config.interior_line_extent_ratio
            and width_ratio <= config.interior_line_thickness_ratio
        )
        corner_grid_fragment = (
            touches_border
            and width_ratio >= config.corner_artifact_extent_ratio
            and height_ratio >= config.corner_artifact_extent_ratio
            and area / image_area <= config.corner_artifact_max_area_ratio
        )
        border_slab_artifact = (
            touches_border
            and area / image_area <= config.border_artifact_max_area_ratio
            and (
                (
                    width_ratio >= config.border_artifact_min_extent_ratio
                    and height_ratio <= config.border_artifact_max_thickness_ratio
                )
                or (
                    height_ratio >= config.border_artifact_min_extent_ratio
                    and width_ratio <= config.border_artifact_max_thickness_ratio
                )
            )
        )
        record = {
            "x": x,
            "y": y,
            "width": component_width,
            "height": component_height,
            "area": area,
        }
        if (
            area < minimum_area
            or elongated_border_line
            or oversized_cell_region
            or interior_horizontal_line
            or interior_vertical_line
            or corner_grid_fragment
            or border_slab_artifact
        ):
            if area < minimum_area:
                removed_reason = "small_component"
            elif elongated_border_line:
                removed_reason = "elongated_border_line"
            elif interior_horizontal_line:
                removed_reason = "interior_horizontal_line"
            elif interior_vertical_line:
                removed_reason = "interior_vertical_line"
            elif corner_grid_fragment:
                removed_reason = "corner_grid_fragment"
            elif border_slab_artifact:
                removed_reason = "border_slab_artifact"
            else:
                removed_reason = "oversized_cell_region"
            removed.append({**record, "removed_reason": removed_reason})
            continue
        cleaned[labels == label] = 255
        kept.append(record)
    return cleaned, kept, removed


def _normalize_digit(
    cleaned: np.ndarray,
    bbox: tuple[int, int, int, int],
    config: CellProcessingConfig,
) -> np.ndarray:
    x, y, width, height = bbox
    pad = max(2, int(round(max(width, height) * config.digit_padding_ratio)))
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(cleaned.shape[1], x + width + pad)
    y1 = min(cleaned.shape[0], y + height + pad)
    crop = cleaned[y0:y1, x0:x1]
    target = config.normalized_size
    canvas = np.zeros((target, target), dtype=np.uint8)
    available = target - 8
    scale = min(available / crop.shape[1], available / crop.shape[0])
    resized = cv2.resize(
        crop,
        (max(1, int(round(crop.shape[1] * scale))), max(1, int(round(crop.shape[0] * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    start_y = (target - resized.shape[0]) // 2
    start_x = (target - resized.shape[1]) // 2
    canvas[start_y : start_y + resized.shape[0], start_x : start_x + resized.shape[1]] = resized
    return canvas


def _as_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError("灰度参考图必须是灰度、BGR 或 BGRA 图像")
    if gray.dtype != np.uint8:
        raise ValueError("灰度参考图必须是 uint8")
    return gray


def _normalize_gray_digit(
    gray_reference: np.ndarray,
    cleaned: np.ndarray,
    bbox: tuple[int, int, int, int],
    config: CellProcessingConfig,
) -> np.ndarray:
    """Preserve grayscale stroke evidence using the binary crop geometry."""
    gray = _as_gray(gray_reference)
    if gray.shape != cleaned.shape:
        gray = cv2.resize(
            gray,
            (cleaned.shape[1], cleaned.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
    x, y, width, height = bbox
    pad = max(2, int(round(max(width, height) * config.digit_padding_ratio)))
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(cleaned.shape[1], x + width + pad)
    y1 = min(cleaned.shape[0], y + height + pad)
    gray_crop = gray[y0:y1, x0:x1]
    mask_crop = cleaned[y0:y1, x0:x1]

    # Convert dark ink on a light page into white-on-black while subtracting
    # the local paper/screen background.  A dilated binary mask retains the
    # antialiased stroke boundary but suppresses unrelated cell texture.
    inverted = 255.0 - gray_crop.astype(np.float32)
    background_level = float(np.percentile(inverted, 25.0))
    ink = np.clip(inverted - background_level, 0.0, None)
    foreground_values = ink[mask_crop > 0]
    scale_level = (
        float(np.percentile(foreground_values, 95.0))
        if foreground_values.size
        else float(np.percentile(ink, 99.0))
    )
    if scale_level > 1e-6:
        ink = np.clip(ink * (255.0 / scale_level), 0.0, 255.0)
    support = cv2.dilate(
        np.where(mask_crop > 0, 255, 0).astype(np.uint8),
        np.ones((3, 3), dtype=np.uint8),
        iterations=1,
    )
    ink[support == 0] = 0
    ink_uint8 = ink.astype(np.uint8)

    target = config.normalized_size
    canvas = np.zeros((target, target), dtype=np.uint8)
    available = target - 8
    scale = min(available / ink_uint8.shape[1], available / ink_uint8.shape[0])
    resized = cv2.resize(
        ink_uint8,
        (
            max(1, int(round(ink_uint8.shape[1] * scale))),
            max(1, int(round(ink_uint8.shape[0] * scale))),
        ),
        interpolation=cv2.INTER_AREA,
    )
    start_y = (target - resized.shape[0]) // 2
    start_x = (target - resized.shape[1]) // 2
    canvas[start_y : start_y + resized.shape[0], start_x : start_x + resized.shape[1]] = resized
    return canvas


def analyze_cell(
    cell_image: np.ndarray,
    row: int,
    col: int,
    config: CellProcessingConfig | None = None,
    gray_reference: np.ndarray | None = None,
) -> CellAnalysis:
    """Classify pre-recognition evidence without guessing a digit identity."""
    config = config or CellProcessingConfig()
    variants = _binary_variants(cell_image)
    binary_variant, binary = _select_binary_variant(variants, config, cell_image)
    cleaned, components, removed = _filter_components(binary, config)
    image_area = cleaned.size
    foreground_ratio = float(np.count_nonzero(cleaned) / image_area)
    largest_area = max((component["area"] for component in components), default=0)
    largest_ratio = float(largest_area / image_area)
    digit_components = [
        component
        for component in components
        if component["area"] / image_area >= config.min_digit_area_ratio
        and max(
            component["width"] / binary.shape[1],
            component["height"] / binary.shape[0],
        ) >= config.min_digit_extent_ratio
    ]

    normalized: np.ndarray | None = None
    normalized_gray: np.ndarray | None = None
    bbox: tuple[int, int, int, int] | None = None
    if digit_components:
        x0 = min(component["x"] for component in digit_components)
        y0 = min(component["y"] for component in digit_components)
        x1 = max(component["x"] + component["width"] for component in digit_components)
        y1 = max(component["y"] + component["height"] for component in digit_components)
        bbox = (x0, y0, x1 - x0, y1 - y0)
        normalized = _normalize_digit(cleaned, bbox, config)
        normalized_gray = _normalize_gray_digit(
            cell_image if gray_reference is None else gray_reference,
            cleaned,
            bbox,
            config,
        )
        state = "digit_candidate"
        is_blank = False
        blank_confidence = float(np.clip(1.0 - largest_ratio / config.min_digit_area_ratio, 0.0, 0.25))
    elif foreground_ratio <= config.blank_foreground_ratio:
        state = "blank"
        is_blank = True
        blank_confidence = float(
            np.clip(1.0 - foreground_ratio / config.blank_foreground_ratio, 0.0, 1.0)
        )
        blank_reason = "low_foreground"
    elif (
        len(components) >= config.texture_blank_min_components
        and largest_ratio < config.min_digit_area_ratio
    ):
        state = "blank"
        is_blank = True
        blank_confidence = float(
            np.clip(
                0.65 * (1.0 - largest_ratio / config.min_digit_area_ratio),
                0.15,
                0.65,
            )
        )
        blank_reason = "scattered_texture_without_digit_body"
    elif (
        len(components) == 1
        and foreground_ratio <= config.artifact_max_area_ratio
        and components[0]["height"] / binary.shape[0]
        <= config.artifact_max_height_ratio
        and components[0]["width"] / binary.shape[1] <= 0.40
    ):
        state = "artifact"
        is_blank = True
        blank_confidence = float(
            np.clip(
                1.0 - foreground_ratio / config.artifact_max_area_ratio,
                0.20,
                0.85,
            )
        )
        blank_reason = None
        artifact_reason = "small_non_digit_component"
    else:
        state = "unknown"
        is_blank = False
        blank_confidence = 0.0
        blank_reason = None
        artifact_reason = None

    if state != "artifact":
        artifact_reason = None

    return CellAnalysis(
        row=row,
        col=col,
        state=state,
        is_blank=is_blank,
        blank_confidence=blank_confidence,
        foreground_ratio=foreground_ratio,
        largest_component_ratio=largest_ratio,
        component_count=len(components),
        cleaned_image=cleaned,
        normalized_image=normalized,
        normalized_gray_image=normalized_gray,
        digit_bbox=bbox,
        diagnostics={
            "kept_components": components,
            "removed_components": removed,
            "blank_reason": blank_reason if state == "blank" else None,
            "artifact_reason": artifact_reason,
            "binary_variant": binary_variant,
        },
    )


def build_cell_state_map(analyses: list[CellAnalysis], tile_size: int = 80) -> np.ndarray:
    """Visualize blank/digit/unknown decisions without implying OCR results."""
    if len(analyses) != 81:
        raise ValueError("状态图需要恰好81个分析结果")
    colors = {
        "blank": (90, 190, 90),
        "digit_candidate": (210, 150, 70),
        "artifact": (180, 180, 90),
        "unknown": (0, 165, 255),
    }
    canvas = np.full((tile_size * 9, tile_size * 9, 3), 255, dtype=np.uint8)
    for analysis in analyses:
        x0 = analysis.col * tile_size
        y0 = analysis.row * tile_size
        color = colors[analysis.state]
        cv2.rectangle(canvas, (x0, y0), (x0 + tile_size - 1, y0 + tile_size - 1), color, -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + tile_size - 1, y0 + tile_size - 1), (40, 40, 40), 1)
        cv2.putText(canvas, f"{analysis.row},{analysis.col}", (x0 + 4, y0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
        label = {
            "blank": "BLANK",
            "digit_candidate": "DIGIT",
            "artifact": "ARTIFACT",
            "unknown": "UNKNOWN",
        }[analysis.state]
        cv2.putText(canvas, label, (x0 + 4, y0 + tile_size // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"fg={analysis.foreground_ratio:.3f}", (x0 + 4, y0 + tile_size - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (0, 0, 0), 1, cv2.LINE_AA)
    return canvas
