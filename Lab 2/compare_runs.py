"""Порівняння двох запусків навчання: поділ, статистики стандартизації, оцінки.

Використання (після повторного навчання в нову теку):
    uv run python lab2_starter.py --data creditcard.csv --out results_rerun
    uv run python compare_runs.py results results_rerun

Поділ і статистики стандартизації мають збігатися точно. Оцінки s можуть
відрізнятися в молодших розрядах через версію PyTorch і платформу.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from lab2_starter import load_predictions


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("Використання: uv run python compare_runs.py <тека_1> <тека_2>")
    a_dir, b_dir = Path(sys.argv[1]), Path(sys.argv[2])
    a, b = load_predictions(a_dir), load_predictions(b_dir)
    ok = True
    for name in ("train", "validation", "test"):
        for key in ("row_ids", "y", "amount"):
            same = np.array_equal(a[f"{name}_{key}"], b[f"{name}_{key}"])
            ok &= same
            print(f"{name}_{key}: {'збігається' if same else 'ВІДРІЗНЯЄТЬСЯ'}")
    with np.load(a_dir / "preprocessing.npz") as pa, np.load(b_dir / "preprocessing.npz") as pb:
        for key in ("mean", "scale"):
            same = np.array_equal(pa[key], pb[key])
            ok &= same
            print(f"scaler.{key}: {'збігається' if same else 'ВІДРІЗНЯЄТЬСЯ'}")
    for name in ("validation", "test"):
        diff = np.max(np.abs(a[f"{name}_scores"].astype(np.float64) - b[f"{name}_scores"]))
        print(f"{name}_scores: максимальна абсолютна різниця {diff:.3e}")
    print("Поділ і стандартизація відтворені." if ok else "Поділ або стандартизація НЕ збігаються.")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
