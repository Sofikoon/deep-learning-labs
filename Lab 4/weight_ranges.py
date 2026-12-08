"""Завдання з пункту 4: знайти діапазони вихідних каналів ваг згорток графа lab4_fp32.onnx.

Для кожного вузла Conv: α_c = max|w| за всіма елементами вихідного каналу c,
r = max_c α_c / median_c α_c. Потензорна квантизація бере один крок max_c α_c на весь
тензор, тож каналу c вона коштує приблизно log2(max_c' α_c' / α_c) біта, а медіанному
каналу - log2 r біта. Ваги в графі вже злиті з BN (eval()), тому r рахується саме для них.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


def conv_weight_ranges(fp32_path: Path) -> list[dict]:
    """Рядок на кожен вузол Conv у порядку графа."""
    graph = onnx.load(str(fp32_path)).graph
    initializers = {t.name: t for t in graph.initializer}
    # Експортер об'єднує однакові тензори, і тоді вхід вузла - вихід Identity над initializer.
    identity_source = {n.output[0]: n.input[0] for n in graph.node if n.op_type == "Identity"}
    rows = []
    for node in graph.node:
        if node.op_type != "Conv":
            continue
        name = node.input[1]
        while name not in initializers and name in identity_source:
            name = identity_source[name]
        if name not in initializers:
            raise KeyError(f"Ваг вузла {node.name} ({node.input[1]}) немає в graph.initializer.")
        w = numpy_helper.to_array(initializers[name])           # (C_out, C_in, kH, kW)
        alpha = np.abs(w).reshape(w.shape[0], -1).max(axis=1)   # α_c для кожного каналу
        r = float(alpha.max() / np.median(alpha))
        rows.append({"node": node.name, "weight": name, "shape": list(w.shape),
                     "alpha_max": float(alpha.max()), "alpha_median": float(np.median(alpha)),
                     "r": r, "log2_r": math.log2(r)})
    return rows


def summarize(rows: list[dict]) -> dict:
    """Три згортки з найбільшим r і медіана r за всіма згортками."""
    top3 = sorted(rows, key=lambda d: d["r"], reverse=True)[:3]
    median_r = float(np.median([d["r"] for d in rows]))
    return {"conv_count": len(rows),
            "top3": [{"node": d["node"], "r": d["r"], "log2_r": d["log2_r"]} for d in top3],
            "median_r": median_r,
            "log2_median_r": math.log2(median_r)}
