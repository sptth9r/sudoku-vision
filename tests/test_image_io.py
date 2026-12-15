"""Regression tests for Chinese-path image I/O."""

from pathlib import Path

import numpy as np

from image_processing.image_io import read_image, write_image


def test_round_trip_on_chinese_path(tmp_path: Path) -> None:
    image = np.zeros((24, 32, 3), dtype=np.uint8)
    image[4:20, 8:24] = (10, 120, 240)
    path = tmp_path / "中文目录" / "测试图像.png"

    write_image(path, image)
    loaded = read_image(path)

    assert loaded.shape == image.shape
    assert np.array_equal(loaded, image)


def test_grayscale_image_remains_two_dimensional(tmp_path: Path) -> None:
    image = np.full((16, 16), 127, dtype=np.uint8)
    path = tmp_path / "灰度图.png"

    write_image(path, image)
    loaded = read_image(path)

    assert loaded.ndim == 2
    assert loaded.dtype == np.uint8

