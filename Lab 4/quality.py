"""Завдання з пункту 3: оцінка якості (правильності класифікації) кожного варіанта моделі на test і
порівняння з FP32 з урахуванням шуму.

Порівняння попарне, бо всі варіанти оцінюються на тих самих зображеннях:
b - кількість зображень, на яких варіант відповідає правильно, а FP32 помиляється;
c - кількість зображень, на яких FP32 відповідає правильно, а варіант помиляється.
Зображення, де обидва праві або обидва помиляються, різниці точностей не змінюють. Якщо
варіанти однаково точні, кожне з b + c зображень - як підкидання монети: b ~ Bin(b + c, 1/2),
звідки
    Δacc = acc_variant - acc_FP32 = (b - c) / n,   SE(Δacc) ≈ sqrt(b + c) / n.
Правило: |b - c| <= 2 sqrt(b + c) - різниця не відрізняється від шуму.
"""

from __future__ import annotations

import math

import numpy as np

from common import macro_f1


def quality_row(labels: np.ndarray, preds: np.ndarray, preds_fp32: np.ndarray) -> dict:
    """Рядок таблиці пункту 3 для одного варіанта: preds - його класи, preds_fp32 - класи FP32."""
    n = len(labels)
    correct = preds == labels
    correct_fp32 = preds_fp32 == labels
    b = int(np.sum(correct & ~correct_fp32))
    c = int(np.sum(~correct & correct_fp32))
    threshold = 2 * math.sqrt(b + c)
    differs = abs(b - c) > threshold
    return {
        "macro_f1": macro_f1(labels, preds),
        "accuracy": float(correct.mean()),
        "agreement_with_fp32": float(np.mean(preds == preds_fp32)),
        "b": b,
        "c": c,
        "delta_acc": (b - c) / n,
        "se_delta_acc": math.sqrt(b + c) / n,
        "abs_b_minus_c": abs(b - c),
        "two_sqrt_b_plus_c": threshold,
        "differs_from_noise": differs,
        "direction": ("better" if b > c else "worse") if differs else None,
    }


def se_single_model(accuracy: float, n: int) -> float:
    """Стандартна похибка частки правильних відповідей однієї моделі, як у ЛР3."""
    return math.sqrt(accuracy * (1 - accuracy) / n)
