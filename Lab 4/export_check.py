"""Завдання з пункту 1: експорт моделі ЛР3 у lab4_fp32.onnx і перевірка, що файл ONNX обчислює
ту саму функцію, що й модель PyTorch."""

from __future__ import annotations

import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import torch

from common import (
    INPUT_NAME,
    OPSET,
    OUTPUT_NAME,
    QUALITY_BATCH,
    file_mb,
    macro_f1,
    make_session,
    onnx_logits,
)

MAX_LOGIT_DIFF = 1e-3       # контроль умови: різниця логітів має бути меншою


def export_settings() -> dict:
    return {"function": "torch.onnx.export", "dynamo": False, "opset_version": OPSET,
            "input_names": [INPUT_NAME], "output_names": [OUTPUT_NAME],
            "dynamic_axes": {INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}},
            "model_mode": "eval()", "other_arguments": "default"}


def export_fp32(model: torch.nn.Module, path: Path, img_size: int) -> float:
    """Експорт із фіксованими налаштуваннями умови; повертає час у секундах."""
    if model.training:
        raise RuntimeError("Модель має бути в eval(): інакше BN не зіллється зі згорткою.")
    path.parent.mkdir(parents=True, exist_ok=True)
    example = torch.zeros(1, 3, img_size, img_size)
    start = time.perf_counter()
    with warnings.catch_warnings():
        # dynamo=False - експортер TorchScript, якого вимагає умова; починаючи з PyTorch 2.9
        # він видає DeprecationWarning про те, що застарів. На результат це не впливає.
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(model, (example,), str(path), dynamo=False, opset_version=OPSET,
                          input_names=[INPUT_NAME], output_names=[OUTPUT_NAME],
                          dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}})
    return time.perf_counter() - start


def op_counts(path: Path) -> Counter:
    return Counter(node.op_type for node in onnx.load(str(path)).graph.node)


@torch.no_grad()
def torch_logits(model: torch.nn.Module, x: np.ndarray, batch: int = QUALITY_BATCH) -> np.ndarray:
    parts = [model(torch.from_numpy(x[i:i + batch])).numpy() for i in range(0, len(x), batch)]
    return np.concatenate(parts)


def check_export(model: torch.nn.Module, fp32_path: Path, x: np.ndarray,
                 labels: np.ndarray) -> tuple[dict, np.ndarray]:
    """Числа пункту 1 на всіх зображеннях test; повертає їх і логіти ONNX FP32."""
    z_torch = torch_logits(model, x)
    z_onnx = onnx_logits(make_session(fp32_path), x)
    ops = op_counts(fp32_path)

    max_diff = float(np.abs(z_onnx - z_torch).max())
    agreement = float(np.mean(z_onnx.argmax(axis=1) == z_torch.argmax(axis=1)))
    f1_torch = macro_f1(labels, z_torch.argmax(axis=1))
    f1_onnx = macro_f1(labels, z_onnx.argmax(axis=1))
    result = {
        "max_abs_logit_diff": max_diff,
        "argmax_agreement": agreement,
        "macro_f1_pytorch": f1_torch,
        "macro_f1_onnx_fp32": f1_onnx,
        "conv_nodes": ops["Conv"],
        "batchnorm_nodes": ops["BatchNormalization"],
        "op_counts": dict(sorted(ops.items())),
        "fp32_file_bytes": fp32_path.stat().st_size,
        "fp32_file_mb": file_mb(fp32_path),
        "controls": {
            "max_abs_logit_diff_below_1e-3": max_diff < MAX_LOGIT_DIFF,
            "argmax_agreement_is_1": agreement == 1.0,
            "macro_f1_equal": f1_torch == f1_onnx,
            "conv_20_batchnorm_0": ops["Conv"] == 20 and ops["BatchNormalization"] == 0,
        },
    }
    return result, z_onnx
