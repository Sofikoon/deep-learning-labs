"""Завдання з пункту 2 (і модель для пункту 4): підготовка графа й статична квантизація після навчання.

Калібрування MinMax проганяє калібрувальні зображення через FP32-граф і записує для кожної
активації мінімум і максимум; з них обчислюються масштаби й нульові точки, які стають
частиною моделі INT8. Тому калібрувальні зображення беруться з train, а не з test.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)

from common import INPUT_NAME


class CalibrationReader(CalibrationDataReader):
    """Подає калібрувальні зображення по одному: вхід форми 1 x 3 x s x s."""

    def __init__(self, images: np.ndarray):
        self._images = iter(images)

    def get_next(self) -> dict | None:
        image = next(self._images, None)
        return None if image is None else {INPUT_NAME: image[np.newaxis]}


def quantization_settings(per_channel: bool) -> dict:
    return {"pre_process": "quant_pre_process(fp32, prep, skip_symbolic_shape=True)",
            "function": "quantize_static", "quant_format": "QuantFormat.QDQ",
            "activation_type": "QuantType.QUInt8", "weight_type": "QuantType.QInt8",
            "per_channel": per_channel, "calibrate_method": "CalibrationMethod.MinMax",
            "calibration_input": "CalibrationDataReader, one image of shape 1x3xHxW per call",
            "other_arguments": "default"}


def pre_process(fp32_path: Path, prep_path: Path) -> float:
    """Підготовка графа до квантизації; повертає час у секундах."""
    start = time.perf_counter()
    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
    return time.perf_counter() - start


def quantize(prep_path: Path, out_path: Path, calib_images: np.ndarray, per_channel: bool) -> float:
    """Статична квантизація з налаштуваннями умови; повертає час (калібрування + квантизація)."""
    start = time.perf_counter()
    quantize_static(
        str(prep_path),
        str(out_path),
        CalibrationReader(calib_images),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=CalibrationMethod.MinMax,
    )
    return time.perf_counter() - start
