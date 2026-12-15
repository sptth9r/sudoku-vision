"""Tests for the optional lightweight PyTorch recognition branch."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from core.config import CNNRecognitionConfig
from core.exceptions import RecognitionError
from image_processing.image_io import write_image
from recognition.cnn_dataset import DigitFolderDataset, DualChannelDigitFolderDataset
from recognition.cnn_recognizer import (
    CNNPrintedDigitRecognizer,
    LightweightDigitCNN,
    dual_images_to_tensor,
    image_to_tensor,
)


def test_lightweight_model_shape_and_parameter_budget() -> None:
    model = LightweightDigitCNN()
    output = model(torch.zeros((2, 1, 64, 64)))
    parameters = sum(parameter.numel() for parameter in model.parameters())
    assert output.shape == (2, 9)
    assert parameters < 100_000


def test_image_to_tensor_normalizes_shape() -> None:
    image = np.zeros((80, 50), dtype=np.uint8)
    cv2.putText(image, "7", (8, 65), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 255, 4)
    tensor = image_to_tensor(image)
    assert tensor.shape == (1, 64, 64)
    assert float(tensor.min()) >= -1.0
    assert float(tensor.max()) <= 1.0


def test_dual_channel_tensor_and_model_contract() -> None:
    gray = np.zeros((64, 64), dtype=np.uint8)
    binary = np.zeros_like(gray)
    cv2.putText(gray, "8", (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 180, 4)
    cv2.putText(binary, "8", (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 255, 4)
    tensor = dual_images_to_tensor(gray, binary)
    model = LightweightDigitCNN(input_channels=2)
    output = model(tensor.unsqueeze(0))
    assert tensor.shape == (2, 64, 64)
    assert output.shape == (1, 9)


def test_missing_checkpoint_is_explicit(tmp_path: Path) -> None:
    with pytest.raises(RecognitionError):
        CNNPrintedDigitRecognizer(CNNRecognitionConfig(model_path=tmp_path / "missing.pt"))


def test_checkpoint_can_be_loaded_and_scored(tmp_path: Path) -> None:
    path = tmp_path / "model.pt"
    torch.save(
        {
            "model_state": LightweightDigitCNN().state_dict(),
            "class_digits": list(range(1, 10)),
            "temperature": 1.0,
            "metadata": {"test": True},
        },
        path,
    )
    recognizer = CNNPrintedDigitRecognizer(
        CNNRecognitionConfig(
            model_path=path,
            min_confidence=0.0,
            min_margin=0.0,
            device="cpu",
        )
    )
    image = np.zeros((64, 64), dtype=np.uint8)
    cv2.putText(image, "3", (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 255, 4)
    result = recognizer.recognize(image, 1, 2)
    assert result.recognition_mode == "printed_cnn"
    assert result.predicted_digit in range(1, 10)
    assert len(result.candidates) == 3


def test_dual_channel_checkpoint_scores_cell_analysis(tmp_path: Path) -> None:
    path = tmp_path / "dual.pt"
    torch.save(
        {
            "model_state": LightweightDigitCNN(input_channels=2).state_dict(),
            "class_digits": list(range(1, 10)),
            "input_channels": 2,
            "temperature": 1.0,
            "metadata": {"input_channels": 2},
        },
        path,
    )
    recognizer = CNNPrintedDigitRecognizer(
        CNNRecognitionConfig(
            model_path=path,
            min_confidence=0.0,
            min_margin=0.0,
            device="cpu",
        )
    )
    gray = np.full((80, 80), 220, dtype=np.uint8)
    cv2.putText(gray, "3", (18, 62), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 50, 5)
    from recognition.blank_detector import analyze_cell

    analysis = analyze_cell(gray, 1, 2, gray_reference=gray)
    result = recognizer.recognize_analysis(analysis)
    assert recognizer.input_channels == 2
    assert result.predicted_digit in range(1, 10)
    assert result.diagnostics["input_channels"] == 2


def test_folder_dataset_reads_digit_directories(tmp_path: Path) -> None:
    image = np.zeros((64, 64), dtype=np.uint8)
    cv2.putText(image, "4", (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 255, 4)
    write_image(tmp_path / "4" / "sample.png", image)
    dataset = DigitFolderDataset(tmp_path)
    tensor, label = dataset[0]
    assert tensor.shape == (1, 64, 64)
    assert label == 3


def test_augmented_folder_dataset_preserves_tensor_contract(tmp_path: Path) -> None:
    image = np.zeros((64, 64), dtype=np.uint8)
    cv2.putText(image, "8", (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 255, 4)
    write_image(tmp_path / "8" / "sample.png", image)

    dataset = DigitFolderDataset(tmp_path, augment=True, seed=7)
    for _ in range(12):
        tensor, label = dataset[0]
        assert tensor.shape == (1, 64, 64)
        assert torch.isfinite(tensor).all()
        assert label == 7


def test_dual_channel_folder_dataset_reads_paired_images(tmp_path: Path) -> None:
    gray = np.zeros((64, 64), dtype=np.uint8)
    binary = np.zeros_like(gray)
    cv2.putText(gray, "4", (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 170, 4)
    cv2.putText(binary, "4", (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 255, 4)
    write_image(tmp_path / "4" / "gray" / "sample.png", gray)
    write_image(tmp_path / "4" / "binary" / "sample.png", binary)
    dataset = DualChannelDigitFolderDataset(tmp_path, augment=True, seed=7)
    tensor, label = dataset[0]
    assert tensor.shape == (2, 64, 64)
    assert torch.isfinite(tensor).all()
    assert label == 3
