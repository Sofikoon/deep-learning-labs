"""Завдання з пункту 5: обрахунок затримки lab4_fp32.onnx і lab4_int8.onnx згідно умови.

1. Обидві сесії створено заздалегідь (створення сесії, експорт і квантизація в час не входять).
2. Вхід один і той самий: перше зображення test, float32 форми 1 x 3 x s x s, готове до виміру.
3. Три раунди; у кожному спершу FP32, потім INT8; для кожного 20 прогрівальних викликів
без запису, потім 100 вимірів.
4. Вимір - один виклик sess.run між двома зчитуваннями time.perf_counter(), і нічого більше.
5. p50 і p95 за всіма 300 вимірами кожного варіанта; окремо p50 кожного раунду.

Правило: для кожного варіанта беремо три p50 (по одному на раунд) і відрізок від найменшого
до найбільшого з них - розкид результату між раундами. Зміна затримки виміряна, якщо відрізки
FP32 і INT8 не перетинаються, тобто різниця між варіантами більша за розкид між раундами.
"""

from __future__ import annotations

import time

import numpy as np
import onnxruntime as ort

from common import INPUT_NAME, LATENCY_ROUNDS, LATENCY_RUNS, LATENCY_WARMUP


def protocol() -> dict:
    return {"rounds": LATENCY_ROUNDS, "warmup_calls": LATENCY_WARMUP,
            "measured_calls": LATENCY_RUNS, "order_in_round": ["fp32", "int8"],
            "timer": "time.perf_counter() around one sess.run",
            "percentiles": "numpy.percentile, method='linear'", "unit": "ms"}


def measure(sessions: dict[str, ort.InferenceSession], x: np.ndarray) -> dict[str, list[list[float]]]:
    """Сирі виміри в мілісекундах: варіант -> раунд -> 100 значень."""
    feed = {INPUT_NAME: x}
    times: dict[str, list[list[float]]] = {name: [] for name in sessions}
    for _ in range(LATENCY_ROUNDS):
        for name, session in sessions.items():          # порядок словника: fp32, потім int8
            for _ in range(LATENCY_WARMUP):
                session.run(None, feed)
            round_ms = [0.0] * LATENCY_RUNS
            for i in range(LATENCY_RUNS):
                start = time.perf_counter()
                session.run(None, feed)
                end = time.perf_counter()
                round_ms[i] = (end - start) * 1000
            times[name].append(round_ms)
    return times


def summarize(times: dict[str, list[list[float]]]) -> dict:
    """p50, p95, p50 за раундами, прискорення й вердикт за правилом неперетину."""
    result = {}
    for name, rounds in times.items():
        all_ms = np.concatenate(rounds)
        p50_rounds = [float(np.percentile(r, 50)) for r in rounds]
        result[name] = {"p50_ms": float(np.percentile(all_ms, 50)),
                        "p95_ms": float(np.percentile(all_ms, 95)),
                        "p50_rounds_ms": p50_rounds,
                        "p50_rounds_interval_ms": [min(p50_rounds), max(p50_rounds)],
                        "times_ms": rounds}
    fp32_low, fp32_high = result["fp32"]["p50_rounds_interval_ms"]
    int8_low, int8_high = result["int8"]["p50_rounds_interval_ms"]
    overlap = max(fp32_low, int8_low) <= min(fp32_high, int8_high)
    result["speedup_p50"] = result["fp32"]["p50_ms"] / result["int8"]["p50_ms"]
    result["ratio_p95"] = result["fp32"]["p95_ms"] / result["int8"]["p95_ms"]
    result["intervals_overlap"] = overlap
    result["change_measured"] = not overlap
    return result
