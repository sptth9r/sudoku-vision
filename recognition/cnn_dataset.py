"""Folder dataset and realistic binary-glyph augmentation for CNN training."""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from image_processing.image_io import read_image
from recognition.cnn_recognizer import dual_images_to_tensor, image_to_tensor


class DigitFolderDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(self, root: Path, augment: bool = False, seed: int = 42) -> None:
        self.root = root
        self.augment = augment
        self.rng = random.Random(seed)
        self.samples: list[tuple[Path, int]] = []
        for digit in range(1, 10):
            digit_dir = root / str(digit)
            for path in sorted(digit_dir.glob("*.png")) if digit_dir.is_dir() else []:
                self.samples.append((path, digit - 1))
        if not self.samples:
            raise ValueError(f"数据目录中没有数字样本：{root}")

    def __len__(self) -> int:
        return len(self.samples)

    def _augment(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape
        angle = self.rng.uniform(-7.0, 7.0)
        scale = self.rng.uniform(0.90, 1.08)
        tx = self.rng.uniform(-3.0, 3.0)
        ty = self.rng.uniform(-3.0, 3.0)
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
        matrix[:, 2] += (tx, ty)
        result = cv2.warpAffine(
            image,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        operation = self.rng.random()
        kernel = np.ones((2, 2), dtype=np.uint8)
        if operation < 0.12:
            result = cv2.dilate(result, kernel, iterations=1)
        elif operation < 0.24:
            result = cv2.erode(result, kernel, iterations=1)

        # Simulate the low-resolution phone images used by Sudoku Dataset V2.
        # Downsample/upsample blur is materially different from applying only
        # a small Gaussian kernel to an already normalized binary glyph.
        if self.rng.random() < 0.40:
            reduction = self.rng.uniform(0.35, 0.75)
            small_width = max(8, int(round(width * reduction)))
            small_height = max(8, int(round(height * reduction)))
            result = cv2.resize(
                cv2.resize(
                    result,
                    (small_width, small_height),
                    interpolation=cv2.INTER_AREA,
                ),
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            )
        if self.rng.random() < 0.35:
            blur_size = self.rng.choice((3, 5))
            result = cv2.GaussianBlur(
                result,
                (blur_size, blur_size),
                self.rng.uniform(0.4, 1.6),
            )
        if self.rng.random() < 0.18:
            motion_size = self.rng.choice((3, 5))
            motion = np.zeros((motion_size, motion_size), dtype=np.float32)
            direction = self.rng.randrange(4)
            if direction == 0:
                motion[motion_size // 2, :] = 1.0
            elif direction == 1:
                motion[:, motion_size // 2] = 1.0
            elif direction == 2:
                np.fill_diagonal(motion, 1.0)
            else:
                np.fill_diagonal(np.fliplr(motion), 1.0)
            result = cv2.filter2D(result, -1, motion / motion.sum())
        if self.rng.random() < 0.25:
            contrast = self.rng.uniform(0.60, 1.10)
            result = np.clip(result.astype(np.float32) * contrast, 0, 255).astype(np.uint8)
        if self.rng.random() < 0.18:
            quality = self.rng.randint(25, 70)
            success, encoded = cv2.imencode(
                ".jpg",
                result,
                [cv2.IMWRITE_JPEG_QUALITY, quality],
            )
            if success:
                result = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
        if self.rng.random() < 0.18:
            # Residual grid fragments stay near cell borders after extraction.
            side = self.rng.randrange(4)
            offset = self.rng.randint(0, 4)
            start = self.rng.randint(0, max(0, width // 3))
            end = self.rng.randint(max(start + 1, width * 2 // 3), width - 1)
            thickness = self.rng.randint(1, 3)
            if side == 0:
                cv2.line(result, (start, offset), (end, offset), 255, thickness)
            elif side == 1:
                cv2.line(
                    result,
                    (start, height - 1 - offset),
                    (end, height - 1 - offset),
                    255,
                    thickness,
                )
            elif side == 2:
                cv2.line(result, (offset, start), (offset, end), 255, thickness)
            else:
                cv2.line(
                    result,
                    (width - 1 - offset, start),
                    (width - 1 - offset, end),
                    255,
                    thickness,
                )
        if self.rng.random() < 0.25:
            noise_count = self.rng.randint(3, 18)
            ys = [self.rng.randrange(height) for _ in range(noise_count)]
            xs = [self.rng.randrange(width) for _ in range(noise_count)]
            result[ys, xs] = 255
        return result

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        image = read_image(path)
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if self.augment:
            image = self._augment(image)
        return image_to_tensor(image), label


class DualChannelDigitFolderDataset(Dataset[tuple[torch.Tensor, int]]):
    """Paired grayscale/binary glyph dataset with synchronized augmentation."""

    def __init__(self, root: Path, augment: bool = False, seed: int = 42) -> None:
        self.root = root
        self.augment = augment
        self.rng = random.Random(seed)
        self.samples: list[tuple[Path, Path, int]] = []
        for digit in range(1, 10):
            gray_dir = root / str(digit) / "gray"
            binary_dir = root / str(digit) / "binary"
            for binary_path in (
                sorted(binary_dir.glob("*.png")) if binary_dir.is_dir() else []
            ):
                gray_path = gray_dir / binary_path.name
                if not gray_path.is_file():
                    raise ValueError(f"双通道样本缺少灰度配对：{gray_path}")
                self.samples.append((gray_path, binary_path, digit - 1))
        if not self.samples:
            raise ValueError(f"数据目录中没有双通道数字样本：{root}")
        self.cached_samples: list[tuple[np.ndarray, np.ndarray, int]] = []
        for gray_path, binary_path, label in self.samples:
            gray = read_image(gray_path)
            binary = read_image(binary_path)
            if gray.ndim == 3:
                gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
            if binary.ndim == 3:
                binary = cv2.cvtColor(binary, cv2.COLOR_BGR2GRAY)
            self.cached_samples.append((gray, binary, label))

    def __len__(self) -> int:
        return len(self.samples)

    def _augment_pair(
        self,
        gray: np.ndarray,
        binary: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        height, width = binary.shape
        angle = self.rng.uniform(-7.0, 7.0)
        scale = self.rng.uniform(0.90, 1.08)
        tx = self.rng.uniform(-3.0, 3.0)
        ty = self.rng.uniform(-3.0, 3.0)
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
        matrix[:, 2] += (tx, ty)
        gray = cv2.warpAffine(
            gray,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        binary = cv2.warpAffine(
            binary,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        if self.rng.random() < 0.40:
            reduction = self.rng.uniform(0.35, 0.75)
            small = (
                max(8, int(round(width * reduction))),
                max(8, int(round(height * reduction))),
            )
            gray = cv2.resize(
                cv2.resize(gray, small, interpolation=cv2.INTER_AREA),
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            )
            binary = cv2.resize(
                cv2.resize(binary, small, interpolation=cv2.INTER_AREA),
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            )
        if self.rng.random() < 0.35:
            blur_size = self.rng.choice((3, 5))
            sigma = self.rng.uniform(0.4, 1.6)
            gray = cv2.GaussianBlur(gray, (blur_size, blur_size), sigma)
            binary = cv2.GaussianBlur(binary, (blur_size, blur_size), sigma)
        if self.rng.random() < 0.18:
            motion_size = self.rng.choice((3, 5))
            motion = np.zeros((motion_size, motion_size), dtype=np.float32)
            direction = self.rng.randrange(4)
            if direction == 0:
                motion[motion_size // 2, :] = 1.0
            elif direction == 1:
                motion[:, motion_size // 2] = 1.0
            elif direction == 2:
                np.fill_diagonal(motion, 1.0)
            else:
                np.fill_diagonal(np.fliplr(motion), 1.0)
            kernel = motion / motion.sum()
            gray = cv2.filter2D(gray, -1, kernel)
            binary = cv2.filter2D(binary, -1, kernel)

        operation = self.rng.random()
        morphology = np.ones((2, 2), dtype=np.uint8)
        if operation < 0.12:
            binary = cv2.dilate(binary, morphology, iterations=1)
        elif operation < 0.24:
            binary = cv2.erode(binary, morphology, iterations=1)
        if self.rng.random() < 0.25:
            gray = np.clip(
                gray.astype(np.float32) * self.rng.uniform(0.60, 1.15),
                0,
                255,
            ).astype(np.uint8)
        if self.rng.random() < 0.18:
            quality = self.rng.randint(25, 70)
            success, encoded = cv2.imencode(
                ".jpg",
                gray,
                [cv2.IMWRITE_JPEG_QUALITY, quality],
            )
            if success:
                gray = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
        return gray, binary

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        gray, binary, label = self.cached_samples[index]
        if self.augment:
            gray, binary = self._augment_pair(gray, binary)
        return dual_images_to_tensor(gray, binary), label
