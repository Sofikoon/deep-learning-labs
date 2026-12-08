"""Незалежна перевірка пошуку порога на трьох малих наборах з умови (A, B, C).

Перевірочна реалізація свідомо повільна і не використовує нічого з thresholds.py:
кандидати будуються окремо, кожен поріг застосовується прямо за правилом s >= t,
вартість і вибір порога обчислюються заново. Порівнюється лише кінцевий результат.

Запуск окремо:  uv run python checks.py
"""

from __future__ import annotations

import math

import pandas as pd

from thresholds import COLUMNS, select_threshold, threshold_table

# Набори з умови. У C: 0,8 (мітка 1), одинадцять оцінок 0,5 (перша з міткою 1,
# решта десять з міткою 0), 0,2 (мітка 0).
CHECK_SETS = {
    "A": ([0.9, 0.7, 0.7, 0.4, 0.2, 0.1], [0, 1, 0, 1, 0, 0]),
    "B": ([0.9, 0.6, 0.3], [0, 0, 0]),
    "C": ([0.8] + [0.5] * 11 + [0.2], [1, 1] + [0] * 10 + [0]),
}


def brute_force_table(scores, labels) -> pd.DataFrame:
    """Повільний перебір: для кожного кандидата пряме застосування правила s >= t."""
    scores = [float(v) for v in scores]
    labels = [int(v) for v in labels]
    candidates = [math.inf] + sorted(set(scores), reverse=True)
    rows = []
    for t in candidates:
        tp = fp = fn = tn = 0
        for s, label in zip(scores, labels, strict=True):
            predicted_fraud = s >= t
            if predicted_fraud and label == 1:
                tp += 1
            elif predicted_fraud and label == 0:
                fp += 1
            elif not predicted_fraud and label == 1:
                fn += 1
            else:
                tn += 1
        rows.append({"threshold": t, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "C": 10 * fn + fp})
    return pd.DataFrame(rows, columns=COLUMNS)


def brute_force_select(table: pd.DataFrame) -> float:
    """Мінімум C, за нічиєї - більший поріг; окремий прохід без pandas-фільтрів."""
    best_t, best_c = None, None
    for t, c in zip(table["threshold"], table["C"], strict=True):
        if best_c is None or c < best_c or (c == best_c and t > best_t):
            best_t, best_c = t, c
    return best_t


def run_check(name: str) -> dict:
    scores, labels = CHECK_SETS[name]
    fast = threshold_table(scores, labels)
    slow = brute_force_table(scores, labels)
    same_candidates = len(fast) == len(slow) and bool(
        (fast["threshold"].to_numpy() == slow["threshold"].to_numpy()).all()
    )
    same_counts = same_candidates and all(
        bool((fast[col].to_numpy() == slow[col].to_numpy()).all())
        for col in ("TP", "FP", "FN", "TN", "C")
    )
    t_fast = select_threshold(fast)["threshold"]
    t_slow = float(brute_force_select(slow))
    return {
        "name": name,
        "scores": scores,
        "labels": labels,
        "table": slow,
        "t_fast": t_fast,
        "t_slow": t_slow,
        "same_candidates": same_candidates,
        "same_counts": same_counts,
        "same_threshold": t_fast == t_slow,
        "passed": same_candidates and same_counts and t_fast == t_slow,
    }


def run_all_checks() -> list[dict]:
    return [run_check(name) for name in CHECK_SETS]


def main() -> None:
    results = run_all_checks()
    for r in results:
        print(f"Набір {r['name']}: s = {r['scores']}, y = {r['labels']}")
        print(r["table"].to_string(index=False))
        print(f"  поріг (швидкий) = {r['t_fast']}, поріг (перебір) = {r['t_slow']}, "
              f"перевірку пройдено: {'так' if r['passed'] else 'НІ'}\n")
    if not all(r["passed"] for r in results):
        raise SystemExit("Перевірку пошуку порога не пройдено.")


if __name__ == "__main__":
    main()
