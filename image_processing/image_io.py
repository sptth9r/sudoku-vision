"""Unicode-safe image I/O with EXIF orientation handling."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from core.exceptions import ImageReadError, ImageWriteError


def read_image(path: str | Path) -> np.ndarray:
    """Read an image from any Windows path into OpenCV channel order.

    Grayscale images remain two-dimensional. RGB and RGBA images are returned
    as BGR and BGRA respectively. EXIF orientation is applied before conversion.
    """
    image_path = Path(path)
    if not image_path.is_file():
        raise ImageReadError(f"图片不存在或不是文件：{image_path}")

    try:
        with Image.open(image_path) as source:
            oriented = ImageOps.exif_transpose(source)
            if oriented.mode in {"1", "L", "I", "I;16", "F"}:
                array = np.asarray(oriented.convert("L"), dtype=np.uint8)
            elif oriented.mode == "RGBA":
                array = cv2.cvtColor(np.asarray(oriented), cv2.COLOR_RGBA2BGRA)
            else:
                array = cv2.cvtColor(
                    np.asarray(oriented.convert("RGB")),
                    cv2.COLOR_RGB2BGR,
                )
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        raise ImageReadError(f"无法解码图片：{image_path}") from exc

    if array.size == 0:
        raise ImageReadError(f"图片内容为空：{image_path}")
    return np.ascontiguousarray(array)


def write_image(path: str | Path, image: np.ndarray) -> None:
    """Encode and save an image without relying on cv2 Unicode path support."""
    output_path = Path(path)
    if not output_path.suffix:
        raise ImageWriteError(f"输出图片缺少扩展名：{output_path}")
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ImageWriteError("不能保存空图像")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(output_path.suffix, image)
    if not success:
        raise ImageWriteError(f"OpenCV 无法编码该图片格式：{output_path.suffix}")
    try:
        encoded.tofile(output_path)
    except OSError as exc:
        raise ImageWriteError(f"无法写入图片：{output_path}") from exc

