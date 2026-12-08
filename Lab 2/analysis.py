"""ЛР2, пункти 2-4: аналіз порогів зі збережених прогнозів, без навчання і без CSV.

Запуск (після навчання заданим нам стартовим кодом):
    uv run python analysis.py --saved results

Порядок роботи:
    1. перевірка пошуку порога на малих наборах A, B, C (без моделі);
    2. validation: PR- і ROC-криві, ROC-AUC, таблиця кандидатів, поріг t*;
    3. test: один раз із зафіксованим t* - матриця плутанини, C, precision, recall;
    4. розбір перших п'яти FP і FN за номером рядка CSV.

Результати записуються в ту саму теку (report.md, CSV, PNG, threshold.json).

Виконувала: Кононенко СофіЯ КМ-32
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from checks import run_all_checks
from lab2_starter import load_predictions, split_summary
from thresholds import (
    confusion_at,
    precision_recall,
    select_threshold,
    threshold_table,
)

DEFAULT_THRESHOLD = 0.5
N_ERRORS = 5

# Кольори графіків (категоріальна палітра, перші три слоти)
CURVE = "#257de0"
POINT_DEFAULT = "#f47230"
POINT_BEST = "#00b894"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e5e5e5"


# ---------------------------------------------------------------- форматування

def fmt_t(t: float) -> str:
    return "+∞" if math.isinf(t) else f"{t:.8g}"


def fmt_metric(x: float | None) -> str:
    return "не визначена" if x is None else f"{x:.4f}"


def md_table(headers: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    return lines


def threshold_rows(rows: list[tuple[str, dict]]) -> list[list]:
    return [[name, fmt_t(r["threshold"]), r["TP"], r["FP"], r["FN"], r["TN"], r["C"]]
            for name, r in rows]


# ------------------------------------------------------- побудова графіків

def style_axes(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def mark_point(ax, x, y, color, marker, label) -> None:
    ax.plot([x], [y], linestyle="none", marker=marker, markersize=9, color=color,
            markeredgecolor="white", markeredgewidth=1.5, label=label, zorder=3)


def plot_pr(y, s, points, path: Path) -> float:
    precision, recall, _ = precision_recall_curve(y, s)
    ap = average_precision_score(y, s)
    base = float(np.mean(y))
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=150)
    ax.step(recall, precision, where="post", color=CURVE, linewidth=2, label=f"PR-крива (AP = {ap:.4f})")
    ax.axhline(base, color=INK_SECONDARY, linewidth=1, linestyle="--",
               label=f"випадковий класифікатор (частка шахрайства {base:.4%})")
    for name, r, color, marker in points:
        p, rec = precision_recall(r["TP"], r["FP"], r["FN"])
        if p is not None and rec is not None:
            mark_point(ax, rec, p, color, marker, f"{name}: P = {p:.3f}, R = {rec:.3f}")
    ax.set_xlabel("Повнота (recall)")
    ax.set_ylabel("Точність (precision)")
    ax.set_title("PR-крива на validation")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.02)
    style_axes(ax)
    ax.legend(loc="lower left", frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return ap


def plot_roc(y, s, points, auc: float, path: Path) -> None:
    fpr, tpr, _ = roc_curve(y, s)
    n_pos = int(np.sum(y == 1))
    n_neg = len(y) - n_pos
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)
    for ax, log_x in zip(axes, (False, True), strict=True):
        if log_x:
            keep = fpr > 0
            ax.step(fpr[keep], tpr[keep], where="post", color=CURVE, linewidth=2,
                    label=f"ROC-крива (AUC = {auc:.4f})")
            ax.set_xscale("log")
            ax.set_xlim(1 / n_neg / 2, 1)
            ax.set_title("ROC-крива, логарифмічна шкала FPR")
        else:
            ax.step(fpr, tpr, where="post", color=CURVE, linewidth=2,
                    label=f"ROC-крива (AUC = {auc:.4f})")
            ax.plot([0, 1], [0, 1], color=INK_SECONDARY, linewidth=1, linestyle="--",
                    label="випадковий класифікатор")
            ax.set_xlim(0, 1)
            ax.set_title("ROC-крива на validation")
        for name, r, color, marker in points:
            x = r["FP"] / n_neg
            yv = r["TP"] / n_pos
            if log_x and x == 0:
                continue
            mark_point(ax, x, yv, color, marker, f"{name}: FPR = {x:.5f}, TPR = {yv:.3f}")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Частка хибних тривог FPR = FP / (FP + TN)")
        ax.set_ylabel("Повнота TPR = TP / (TP + FN)")
        style_axes(ax)
        ax.legend(loc="lower right", frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- завдання

def write_threshold_json(path: Path, best: dict, n_candidates: int) -> None:
    t = best["threshold"]
    data = {
        "threshold": "+inf" if math.isinf(t) else t,
        "rule": "fraud if score >= threshold",
        "cost": "C = 10*FN + FP",
        "selected_on": "validation",
        "validation_counts": {k: int(best[k]) for k in ("TP", "FP", "FN", "TN", "C")},
        "n_candidates": n_candidates,
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def error_examples(data: dict, t_star: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = data["test_row_ids"]
    y = data["test_y"]
    s = data["test_scores"]
    amount = data["test_amount"]
    pred = s >= t_star
    groups = {"TP": pred & (y == 1), "FP": pred & (y == 0),
              "FN": ~pred & (y == 1), "TN": ~pred & (y == 0)}

    examples = []
    for kind in ("FP", "FN"):
        idx = np.flatnonzero(groups[kind])
        idx = idx[np.argsort(rows[idx], kind="stable")][:N_ERRORS]
        for i in idx:
            examples.append({"row": int(rows[i]), "type": kind, "label": int(y[i]),
                             "score": float(s[i]), "score_minus_t": float(s[i]) - t_star,
                             "amount": float(amount[i])})

    summary = []
    for kind, mask in groups.items():
        n = int(mask.sum())
        summary.append({
            "group": kind,
            "n": n,
            "amount_median": float(np.median(amount[mask])) if n else None,
            "amount_mean": float(np.mean(amount[mask])) if n else None,
            "dist_median": float(np.median(np.abs(s[mask] - t_star))) if n else None,
        })
    return pd.DataFrame(examples), pd.DataFrame(summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--saved", type=Path, default=Path("results"),
                        help="тека зі збереженими прогнозами (predictions.npz)")
    args = parser.parse_args()
    out = args.saved
    data = load_predictions(out)
    report: list[str] = ["# Результати аналізу порогів (ЛР2)", ""]

    # ---- поділ
    summary = split_summary(data)
    report += ["## Поділ даних", ""]
    report += md_table(
        ["Вибірка", "Об'єктів", "Шахрайських", "Частка шахрайських"],
        [[r.split, r.n, r.positives, f"{r.positive_fraction:.4%}"] for r in summary.itertuples()],
    )
    report.append("")

    # ---- пункт 3: перевірка пошуку (до будь-якої роботи з test)
    checks = run_all_checks()
    report += ["## Перевірка пошуку порога на малих наборах", ""]
    check_rows = []
    for c in checks:
        report += [f"### Набір {c['name']}", "",
                   f"s = {c['scores']}, y = {c['labels']}", ""]
        report += md_table(["Поріг", "TP", "FP", "FN", "TN", "C"],
                           [[fmt_t(r.threshold), r.TP, r.FP, r.FN, r.TN, r.C]
                            for r in c["table"].itertuples()])
        report += ["",
                f"Поріг: швидкий пошук {fmt_t(c['t_fast'])}, перебір {fmt_t(c['t_slow'])}. "
                f"Кандидати збігаються: {'так' if c['same_candidates'] else 'ні'}; "
                f"лічильники й C збігаються: {'так' if c['same_counts'] else 'ні'}; "
                f"поріг збігається: {'так' if c['same_threshold'] else 'ні'}.", ""]
        tab = c["table"].copy()
        tab.insert(0, "set", c["name"])
        check_rows.append(tab)
    pd.concat(check_rows).to_csv(out / "threshold_checks.csv", index=False)
    report += md_table(["Набір", "Обраний поріг", "Перевірку пройдено"],
                       [[c["name"], fmt_t(c["t_fast"]), "так" if c["passed"] else "ні"]
                        for c in checks])
    report.append("")
    if not all(c["passed"] for c in checks):
        (out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
        raise SystemExit("Перевірку пошуку порога не пройдено - тестову оцінку не виконано.")

    # ---- пункт 2: validation
    y_va, s_va = data["validation_y"], data["validation_scores"]
    table = threshold_table(s_va, y_va)
    table.to_csv(out / "threshold_candidates_validation.csv", index=False)
    best = select_threshold(table)
    t_star = best["threshold"]
    # контроль: рядок таблиці збігається з прямим підрахунком при t*
    direct = confusion_at(s_va, y_va, t_star)
    assert all(best[k] == direct[k] for k in ("TP", "FP", "FN", "TN", "C"))
    write_threshold_json(out / "threshold.json", best, len(table))

    at_default = confusion_at(s_va, y_va, DEFAULT_THRESHOLD)
    all_negative = confusion_at(s_va, y_va, math.inf)
    auc = roc_auc_score(y_va, s_va)
    points = [("поріг 0,5", at_default, POINT_DEFAULT, "o"),
              ("поріг t*", best, POINT_BEST, "D")]
    ap = plot_pr(y_va, s_va, points, out / "pr_curve_validation.png")
    plot_roc(y_va, s_va, points, auc, out / "roc_curve_validation.png")

    report += ["## Validation", "",
            f"ROC-AUC = {auc:.6f}, average precision (площа під PR-кривою) = {ap:.6f}.", "",
            f"Кандидатів порога: {len(table)} (усі унікальні оцінки validation і +∞). "
            f"Кандидатів із мінімальною вартістю: {int((table['C'] == table['C'].min()).sum())} "
            f"(за кількох обирається найбільший поріг).", "",
            f"t* = {t_star!r} (повне значення; у таблицях округлено для відображення).", ""]
    report += md_table(["Правило на validation", "Поріг", "TP", "FP", "FN", "TN", "C"],
                       threshold_rows([("Стандартний поріг", at_default),
                                       ("Мінімум вартості", best),
                                       ("Усі негативні", all_negative)]))
    report.append("")
    pr_rows = []
    for name, r in (("Стандартний поріг", at_default), ("Мінімум вартості", best)):
        p, rec = precision_recall(r["TP"], r["FP"], r["FN"])
        pr_rows.append([name, fmt_t(r["threshold"]), fmt_metric(p), fmt_metric(rec)])
    report += md_table(["Правило на validation", "Поріг", "Precision", "Recall"], pr_rows)
    report.append("")

    # ---- пункт 4: test, один раз із зафіксованим t*
    y_te, s_te = data["test_y"], data["test_scores"]
    test_best = confusion_at(s_te, y_te, t_star)
    p_te, r_te = precision_recall(test_best["TP"], test_best["FP"], test_best["FN"])
    test_default = confusion_at(s_te, y_te, DEFAULT_THRESHOLD)
    p_te_d, r_te_d = precision_recall(test_default["TP"], test_default["FP"], test_default["FN"])

    report += ["## Test (поріг t* зафіксовано на validation)", ""]
    report += md_table(["", "Прогноз: шахрайство", "Прогноз: легітимна"],
                       [["Факт: шахрайство", f"TP = {test_best['TP']}", f"FN = {test_best['FN']}"],
                        ["Факт: легітимна", f"FP = {test_best['FP']}", f"TN = {test_best['TN']}"]])
    report.append("")
    report += md_table(["Правило на test", "Поріг", "TP", "FP", "FN", "TN", "C", "Precision", "Recall"],
                       [["Мінімум вартості (t*)", fmt_t(t_star), test_best["TP"], test_best["FP"],
                         test_best["FN"], test_best["TN"], test_best["C"], fmt_metric(p_te), fmt_metric(r_te)],
                        ["Стандартний поріг (довідково)", fmt_t(DEFAULT_THRESHOLD), test_default["TP"],
                         test_default["FP"], test_default["FN"], test_default["TN"], test_default["C"],
                         fmt_metric(p_te_d), fmt_metric(r_te_d)]])
    report += ["", "Рядок зі стандартним порогом 0,5 наведено лише для порівняння; "
               "на вибір порога результати test не впливали.", ""]

    examples, groups = error_examples(data, t_star)
    examples.to_csv(out / "test_errors.csv", index=False)
    report += ["## Розбір помилок на test", ""]
    report += md_table(["Рядок CSV (від 0, без заголовка)", "Тип помилки", "Мітка", "Оцінка s",
                        "s − t*", "Amount"],
                       [[r.row, r.type, r.label, f"{r.score:.8g}", f"{r.score_minus_t:+.3e}",
                         f"{r.amount:.2f}"] for r in examples.itertuples()])
    report.append("")
    report += md_table(["Група на test", "Кількість", "Медіана Amount", "Середнє Amount",
                        "Медіана |s − t*|"],
                       [[g.group, g.n,
                         "—" if g.amount_median is None or pd.isna(g.amount_median) else f"{g.amount_median:.2f}",
                         "—" if g.amount_mean is None or pd.isna(g.amount_mean) else f"{g.amount_mean:.2f}",
                         "—" if g.dist_median is None or pd.isna(g.dist_median) else f"{g.dist_median:.3e}"]
                        for g in groups.itertuples()])
    report.append("")

    text = "\n".join(report) + "\n"
    (out / "report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Збережено в {out}: report.md, threshold.json, threshold_candidates_validation.csv, "
          "threshold_checks.csv, test_errors.csv, pr_curve_validation.png, roc_curve_validation.png")


if __name__ == "__main__":
    main()
