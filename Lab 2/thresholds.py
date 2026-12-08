"""Матриця плутанини, вартість помилок і пошук порога за мінімумом вартості.

Правило рішення: шахрайство (1) прогнозується, якщо s >= t.
Вартість: C(t) = 10 * FN(t) + FP(t).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

FN_COST = 10   # пропущене шахрайство
FP_COST = 1    # хибна тривога
COLUMNS = ["threshold", "TP", "FP", "FN", "TN", "C"]


def cost(fn, fp):
    """C = 10 * FN + FP (працює і для чисел, і для масивів)."""
    return FN_COST * fn + FP_COST * fp


def _check_inputs(scores, y) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(scores)
    labels = np.asarray(y).astype(np.int64)
    if s.ndim != 1 or s.shape != labels.shape:
        raise ValueError("Оцінки й мітки мають бути одновимірними масивами однакової довжини.")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("Мітки мають бути 0 або 1.")
    if not np.isfinite(s).all():
        raise ValueError("Оцінки мають бути скінченними.")
    return s, labels


def confusion_at(scores, y, t: float) -> dict[str, int]:
    """TP, FP, FN, TN і C для одного порога: прямий підрахунок за правилом s >= t."""
    s, labels = _check_inputs(scores, y)
    pred = s >= t                 # t = +inf дає "усі негативні"
    pos = labels == 1
    tp = int(np.count_nonzero(pred & pos))
    fp = int(np.count_nonzero(pred & ~pos))
    fn = int(np.count_nonzero(~pred & pos))
    tn = int(np.count_nonzero(~pred & ~pos))
    return {"threshold": float(t), "TP": tp, "FP": fp, "FN": fn, "TN": tn, "C": int(cost(fn, fp))}


def threshold_table(scores, y) -> pd.DataFrame:
    """Повна таблиця кандидатів за O(n log n): +inf і всі унікальні оцінки.

    1. Сортуємо оцінки за спаданням (O(n log n)).
    2. Якщо позитивними оголосити перші k об'єктів відсортованого списку, то
       TP = кількість одиниць серед них, FP = кількість нулів. Для всіх k одразу
       це кумулятивні суми міток (O(n)).
    3. Правило s >= t не може розділити рівні оцінки: при t = u позитивними стають
       усі об'єкти з оцінкою >= u. Тому значення беремо лише в останній позиції
       кожної групи рівних оцінок.
    4. Окремий кандидат t = +inf (TP = FP = 0) - "усі негативні". Найменша оцінка
       як поріг означає "усі позитивні".

    Рядки впорядковано за спаданням порога: +inf, найбільша оцінка, ..., найменша.
    """
    s, labels = _check_inputs(scores, y)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos

    order = np.argsort(-s, kind="stable")
    s_sorted = s[order]
    y_sorted = labels[order]

    tp_cum = np.cumsum(y_sorted)          # TP, якщо позитивні перші k+1 об'єктів
    fp_cum = np.cumsum(1 - y_sorted)      # FP для тих самих k+1 об'єктів
    if len(s_sorted):
        group_end = np.r_[s_sorted[1:] != s_sorted[:-1], True]
    else:
        group_end = np.zeros(0, dtype=bool)

    thresholds = np.r_[math.inf, s_sorted[group_end].astype(np.float64)]
    tp = np.r_[0, tp_cum[group_end]].astype(np.int64)
    fp = np.r_[0, fp_cum[group_end]].astype(np.int64)
    fn = n_pos - tp
    tn = n_neg - fp
    return pd.DataFrame(
        {"threshold": thresholds, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "C": cost(fn, fp)}
    )


def select_threshold(table: pd.DataFrame) -> dict:
    """Рядок із мінімальною вартістю; за кількох мінімумів - найбільший поріг."""
    best = table[table["C"] == table["C"].min()]
    row = best.loc[best["threshold"].idxmax()]
    return {"threshold": float(row["threshold"]),
            **{k: int(row[k]) for k in ("TP", "FP", "FN", "TN", "C")}}


def precision_recall(tp: int, fp: int, fn: int) -> tuple[float | None, float | None]:
    """precision = TP/(TP+FP), recall = TP/(TP+FN); None, якщо знаменник нульовий."""
    precision = tp / (tp + fp) if tp + fp > 0 else None
    recall = tp / (tp + fn) if tp + fn > 0 else None
    return precision, recall
