"""Lightweight PyTorch CNN for printed Sudoku digit recognition."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn

from core.config import CNNRecognitionConfig
from core.data_models import CellAnalysis, CellRecognition, RecognitionCandidate
from core.exceptions import RecognitionError
from recognition.template_matcher import canonicalize_glyph


class LightweightDigitCNN(nn.Module):
    """Small one- or two-channel classifier for printed digits 1-9."""

    def __init__(self, num_classes: int = 9, input_channels: int = 1) -> None:
        super().__init__()
        if input_channels not in {1, 2}:
            raise ValueError("CNN input_channels 必须是1或2")
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.15),
            nn.Linear(64, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))


def select_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RecognitionError("请求使用 CUDA，但当前 PyTorch 未检测到可用 GPU")
        return torch.device("cuda")
    if requested == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def image_to_tensor(image: np.ndarray, input_size: int = 64) -> torch.Tensor:
    glyph = canonicalize_glyph(image, size=input_size, extent=input_size - 12)
    values = glyph.astype(np.float32) / 255.0
    values = (values - 0.5) / 0.5
    return torch.from_numpy(values).unsqueeze(0)


def dual_images_to_tensor(
    gray_image: np.ndarray,
    binary_image: np.ndarray,
    input_size: int = 64,
) -> torch.Tensor:
    """Canonicalize aligned grayscale/binary glyphs with one shared transform."""
    if gray_image.ndim == 3:
        gray_image = cv2.cvtColor(gray_image, cv2.COLOR_BGR2GRAY)
    if binary_image.ndim == 3:
        binary_image = cv2.cvtColor(binary_image, cv2.COLOR_BGR2GRAY)
    if (
        gray_image.ndim != 2
        or binary_image.ndim != 2
        or gray_image.dtype != np.uint8
        or binary_image.dtype != np.uint8
    ):
        raise ValueError("双通道数字图像必须是二维 uint8")
    if gray_image.shape != binary_image.shape:
        gray_image = cv2.resize(
            gray_image,
            (binary_image.shape[1], binary_image.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
    binary = np.where(binary_image > 0, 255, 0).astype(np.uint8)
    points = cv2.findNonZero(binary)
    gray_canvas = np.zeros((input_size, input_size), dtype=np.uint8)
    binary_canvas = np.zeros_like(gray_canvas)
    if points is not None:
        x, y, width, height = cv2.boundingRect(points)
        pad = 2
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1 = min(binary.shape[1], x + width + pad)
        y1 = min(binary.shape[0], y + height + pad)
        binary_crop = binary[y0:y1, x0:x1]
        gray_crop = gray_image[y0:y1, x0:x1]
        extent = input_size - 12
        scale = min(extent / binary_crop.shape[1], extent / binary_crop.shape[0])
        target_width = max(1, int(round(binary_crop.shape[1] * scale)))
        target_height = max(1, int(round(binary_crop.shape[0] * scale)))
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        binary_resized = cv2.resize(
            binary_crop,
            (target_width, target_height),
            interpolation=interpolation,
        )
        gray_resized = cv2.resize(
            gray_crop,
            (target_width, target_height),
            interpolation=interpolation,
        )
        binary_resized = np.where(binary_resized >= 96, 255, 0).astype(np.uint8)
        start_x = (input_size - target_width) // 2
        start_y = (input_size - target_height) // 2
        binary_canvas[
            start_y : start_y + target_height,
            start_x : start_x + target_width,
        ] = binary_resized
        gray_canvas[
            start_y : start_y + target_height,
            start_x : start_x + target_width,
        ] = gray_resized
    values = np.stack((gray_canvas, binary_canvas)).astype(np.float32) / 255.0
    values = (values - 0.5) / 0.5
    return torch.from_numpy(values)


class CNNPrintedDigitRecognizer:
    """Load a trained CNN and expose the same score/recognize contract as templates."""

    def __init__(self, config: CNNRecognitionConfig | None = None) -> None:
        self.config = config or CNNRecognitionConfig()
        if not self.config.model_path.is_file():
            raise RecognitionError(
                f"CNN 模型不存在：{self.config.model_path}；请先运行训练脚本"
            )
        self.device = select_device(self.config.device)
        checkpoint: dict[str, Any] = torch.load(
            self.config.model_path,
            map_location=self.device,
        )
        class_digits = checkpoint.get("class_digits", list(range(1, 10)))
        if class_digits != list(range(1, 10)):
            raise RecognitionError("CNN 模型类别必须按 1-9 排列")
        self.temperature = float(checkpoint.get("temperature", 1.0))
        if self.temperature <= 0:
            raise RecognitionError("CNN 模型 temperature 必须为正数")
        self.input_channels = int(
            checkpoint.get(
                "input_channels",
                checkpoint.get("metadata", {}).get("input_channels", 1),
            )
        )
        if self.input_channels not in {1, 2}:
            raise RecognitionError("CNN 模型 input_channels 必须是1或2")
        self.model = LightweightDigitCNN(
            num_classes=9,
            input_channels=self.input_channels,
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
        self.metadata = checkpoint.get("metadata", {})

    def score(
        self,
        image: np.ndarray,
        gray_image: np.ndarray | None = None,
    ) -> list[RecognitionCandidate]:
        if self.input_channels == 2:
            if gray_image is None:
                raise RecognitionError("双通道 CNN 缺少对齐的灰度数字图")
            tensor = dual_images_to_tensor(
                gray_image,
                image,
                self.config.input_size,
            )
        else:
            tensor = image_to_tensor(image, self.config.input_size)
        tensor = tensor.unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self.model(tensor) / self.temperature
            probabilities = torch.softmax(logits, dim=1)[0]
            values, indices = torch.topk(probabilities, k=self.config.top_k)
        return [
            RecognitionCandidate(
                digit=int(index.item()) + 1,
                confidence=float(value.item()),
                template_name="cnn_softmax",
            )
            for value, index in zip(values.cpu(), indices.cpu())
        ]

    def recognize(self, image: np.ndarray, row: int, col: int) -> CellRecognition:
        candidates = self.score(image)
        return self._build_recognition(candidates, row, col)

    def score_analysis(
        self,
        analysis: CellAnalysis,
        degrees_clockwise: int = 0,
    ) -> list[RecognitionCandidate]:
        if analysis.normalized_image is None:
            return []
        turns = (degrees_clockwise // 90) % 4
        binary = np.rot90(analysis.normalized_image, k=-turns).copy()
        gray = (
            np.rot90(analysis.normalized_gray_image, k=-turns).copy()
            if analysis.normalized_gray_image is not None
            else None
        )
        return self.score(binary, gray)

    def recognize_analysis(
        self,
        analysis: CellAnalysis,
        degrees_clockwise: int = 0,
    ) -> CellRecognition:
        candidates = self.score_analysis(analysis, degrees_clockwise)
        return self._build_recognition(candidates, analysis.row, analysis.col)

    def _build_recognition(
        self,
        candidates: list[RecognitionCandidate],
        row: int,
        col: int,
    ) -> CellRecognition:
        if not candidates:
            raise RecognitionError("CNN 未生成数字候选")
        top_score = candidates[0].confidence
        second_score = candidates[1].confidence if len(candidates) > 1 else 0.0
        margin = top_score - second_score
        accepted = (
            top_score >= self.config.min_confidence
            and margin >= self.config.min_margin
        )
        return CellRecognition(
            row=row,
            col=col,
            is_blank=False,
            state="recognized" if accepted else "unknown",
            candidates=candidates,
            predicted_digit=candidates[0].digit if accepted else None,
            recognition_mode="printed_cnn",
            image_index=f"r{row:02d}_c{col:02d}",
            diagnostics={
                "top_score": top_score,
                "margin": margin,
                "temperature": self.temperature,
                "confidence_type": "temperature_scaled_softmax",
                "device": str(self.device),
                "input_channels": self.input_channels,
            },
        )
