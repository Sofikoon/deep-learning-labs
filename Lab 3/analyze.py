"""ЛР3, команда аналізу: журнали семи запусків, ефекти, перевірка вибору й одноразова оцінка на test.

    uv run python analyze.py --data <тека набору з seg_train і seg_test>

1. Перевірка, що SHA-256 split.csv однаковий у всіх семи журналах і збігається з поточним файлом.
2. Зі збережених журналів: таблиця запусків, криві, середні й розмахи, ефекти Δpre і Δunf.
3. Перевірка, що lab3_model.pt - це запуск, вибраний за правилом (і що його логіти validation
   збігаються зі збереженими).
4. Test - лише тут: логіти на CPU, macro-F1, матриця плутанини, п'ять характерних помилок.

Результати: reports/analysis.md, figures/curves.png, figures/confusion_matrix.png,
figures/test_errors.png, reports/test_predictions.csv.

Виконувала: Кононенко Софія КМ-32
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from PIL import Image
from sklearn.metrics import confusion_matrix

from common import (
    CLASSES,
    EPOCHS,
    FIGURES_DIR,
    IMG_SIZE,
    MODEL_PATH,
    REGIMES,
    REPORTS_DIR,
    RUNS,
    RUNS_DIR,
    SPLIT_CSV,
    SplitDataset,
    eval_transform,
    macro_f1,
    make_eval_loader,
    predict_logits,
    read_json,
    read_split,
    run_name,
    select_run,
    sha256_file,
)

matplotlib.use("Agg")  # без вікон: рисунки лише зберігаються у файли

N_ERRORS = 5
REGIME_COLORS = {"scratch": "#257de0", "frozen": "#f47230", "unfreeze": "#00a37a"}
SEED_STYLES = {1: ("-", "o"), 2: ("--", "s"), 3: (":", "^")}
INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"


def md_table(headers, rows) -> list[str]:
    return (["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
            + ["| " + " | ".join(str(v) for v in r) + " |" for r in rows])


def style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK_2)


# ------------------------------------------------------------------ 1. журнали
def load_logs() -> tuple[dict, str]:
    if not SPLIT_CSV.exists():
        raise SystemExit("Немає split.csv - спочатку виконайте команду навчання.")
    current = sha256_file(SPLIT_CSV)
    logs = {}
    for regime, seed in RUNS:
        path = RUNS_DIR / run_name(regime, seed) / "run.json"
        if not path.exists():
            raise SystemExit(f"Немає журналу {path} - потрібні всі сім запусків.")
        log = read_json(path)
        if not log.get("completed"):
            raise SystemExit(f"Запуск {path.parent.name} не завершено.")
        logs[(regime, seed)] = log
    hashes = {log["split_csv_sha256"] for log in logs.values()}
    if len(hashes) != 1:
        raise SystemExit("SHA-256 split.csv різний у журналах: запуски зроблено на різних поділах.")
    if hashes != {current}:
        raise SystemExit("SHA-256 split.csv у журналах не збігається з поточним split.csv.")
    return logs, current


def plot_curves(logs: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), dpi=150, layout="constrained")
    epochs = np.arange(1, EPOCHS + 1)
    for (regime, seed), log in logs.items():
        ls, marker = SEED_STYLES[seed]
        kw = dict(color=REGIME_COLORS[regime], linestyle=ls, marker=marker, markersize=5,
                  linewidth=2, label=f"{regime}, зерно {seed}")
        axes[0].plot(epochs, [h["train_loss"] for h in log["history"]], **kw)
        axes[1].plot(epochs, [h["val_macro_f1"] for h in log["history"]], **kw)
    axes[0].set_title("Втрата на train", color=INK)
    axes[0].set_ylabel("Крос-ентропія (середня за об'єктами)")
    axes[1].set_title("macro-F1 на validation", color=INK)
    axes[1].set_ylabel("macro-F1")
    axes[1].axhline(1 / 6, color=INK_2, linewidth=1, linestyle="--")
    axes[1].text(1, 1 / 6 + 0.015, "вгадування 1/6", color=INK_2, fontsize=8, ha="left")
    axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.set_xlabel("Епоха")
        ax.set_xticks(epochs)
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------------ 3. перевірка вибору
def load_selected_model() -> tuple[torch.nn.Module, dict]:
    if not MODEL_PATH.exists():
        raise SystemExit("Немає lab3_model.pt - його створює команда навчання.")
    saved = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    missing = {"state_dict", "regime", "seed", "classes", "img_size"} - set(saved)
    if missing:
        raise SystemExit(f"У lab3_model.pt бракує ключів: {sorted(missing)}")
    model = torchvision.models.resnet18(weights=None)
    model.fc = torch.nn.Linear(512, len(CLASSES))
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, saved


# ------------------------------------------------------------------ 4. помилки
def pick_errors(y_true, y_pred, files) -> list[tuple[str, int, int]]:
    """П'ять найчастіших позадіагональних пар; для кожної - перший за іменем файл."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    pairs = [(int(cm[i, j]), i, j) for i in range(len(CLASSES)) for j in range(len(CLASSES))
             if i != j and cm[i, j] > 0]
    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))          # частота ↓, потім справжній ↑, передбачений ↑
    pairs = pairs[:N_ERRORS]
    files_by_pair = {(i, j): sorted(f for f, t, p in zip(files, y_true, y_pred, strict=True) if t == i and p == j)
                     for _, i, j in pairs}
    chosen, round_ = [], 0
    while len(chosen) < N_ERRORS and any(len(v) > round_ for v in files_by_pair.values()):
        for _, i, j in pairs:               # якщо пар менше п'яти - другий файл найчастішої пари і т. д.
            if len(chosen) < N_ERRORS and len(files_by_pair[(i, j)]) > round_:
                chosen.append((files_by_pair[(i, j)][round_], i, j))
        round_ += 1
    return chosen


def plot_confusion(cm: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 5.8), dpi=150)
    im = ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] > cm.max() * 0.55 else INK)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Передбачений клас")
    ax.set_ylabel("Справжній клас")
    ax.set_title("Матриця плутанини на test")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_errors(errors: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(1, len(errors), figsize=(3.2 * len(errors), 4.3), dpi=150, squeeze=False,
                             layout="constrained")
    for ax, e in zip(axes[0], errors, strict=True):
        with Image.open(e["path"]) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(f"{e['file']}\nсправжній: {e['true']}\nпередбачено: {e['pred']} ({e['prob']:.2f})",
                     fontsize=9)
        ax.axis("off")
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True,
                        help="тека набору, що містить seg_train і seg_test (шлях від kagglehub)")
    args = parser.parse_args()
    FIGURES_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    report = ["# Аналіз ЛР3", ""]

    # ---- 1. хеш поділу
    logs, split_hash = load_logs()
    report += [f"SHA-256 split.csv: `{split_hash}` - однаковий у всіх семи журналах і збігається "
               "з поточним файлом.", ""]
    commits = sorted({str(log["git"]["commit"]) for log in logs.values()})
    dirty = [run_name(*k) for k, log in logs.items() if log["git"].get("uncommitted_code_changes")]
    resumed = [run_name(*k) for k, log in logs.items() if log.get("resumed")]
    report += [f"Коміти коду в журналах: {', '.join(commits)}. "
               f"Запуски з незакоміченими змінами коду: {', '.join(dirty) or 'немає'}. "
               f"Запуски, продовжені з чекпоінта: {', '.join(resumed) or 'немає'}.", ""]

    # ---- 2. таблиця, криві, ефекти
    final = {k: log["final"]["val_macro_f1"] for k, log in logs.items()}
    report += ["## Сім запусків", ""]
    report += md_table(
        ["#", "Режим", "Зерно", "Втрата train, епоха 8", "macro-F1 validation, епоха 8", "Час навчання, с"],
        [[i + 1, r, s, f"{logs[(r, s)]['final']['train_loss']:.4f}", f"{final[(r, s)]:.4f}",
          f"{logs[(r, s)]['train_time_s']:.0f}"] for i, (r, s) in enumerate(RUNS)])
    report += ["", "Час навчання - сума часу кроків оптимізатора за 8 епох (з читанням і аугментацією "
               "зображень, без оцінки на validation).", ""]
    plot_curves(logs, FIGURES_DIR / "curves.png")

    f_scratch = final[("scratch", 1)]
    stats = {}
    for regime in ("frozen", "unfreeze"):
        values = [final[(regime, s)] for s in (1, 2, 3)]
        stats[regime] = (float(np.mean(values)), float(max(values) - min(values)))
    R = max(stats["frozen"][1], stats["unfreeze"][1])
    d_pre = stats["frozen"][0] - f_scratch
    d_unf = stats["unfreeze"][0] - stats["frozen"][0]

    def verdict(d: float) -> str:
        if abs(d) > R:
            return "|Δ| > R: ефект вартий перевірки, але не доведений"
        return "|Δ| ≤ R: різниця не відрізняється від розкиду"

    report += ["## Розклад ефектів", ""]
    report += md_table(["Величина", "Значення"], [
        ["F_scratch,1", f"{f_scratch:.4f}"],
        ["F̄_frozen, R_frozen", f"{stats['frozen'][0]:.4f}, {stats['frozen'][1]:.4f}"],
        ["F̄_unfreeze, R_unfreeze", f"{stats['unfreeze'][0]:.4f}, {stats['unfreeze'][1]:.4f}"],
        ["R = max(R_frozen, R_unfreeze)", f"{R:.4f}"],
        ["Δpre = F̄_frozen − F_scratch,1", f"{d_pre:+.4f} ({verdict(d_pre)})"],
        ["Δunf = F̄_unfreeze − F̄_frozen", f"{d_unf:+.4f} ({verdict(d_unf)})"],
        ["Δpre + Δunf = F̄_unfreeze − F_scratch,1", f"{d_pre + d_unf:+.4f}"],
    ])
    report.append("")

    # ---- 3. перевірка вибору
    sel_regime, sel_seed, means = select_run(final)
    model, saved = load_selected_model()
    rows = read_split()
    val_ds = SplitDataset(args.data, "validation", eval_transform(), rows)
    val_logits = predict_logits(model, make_eval_loader(val_ds), torch.device("cpu"))
    saved_logits = np.load(RUNS_DIR / run_name(sel_regime, sel_seed) / "val_logits.npy")
    max_diff = float(np.abs(val_logits - saved_logits).max())
    f1_recomputed = macro_f1(val_ds.labels, val_logits)
    selection_ok = (saved["regime"] == sel_regime and saved["seed"] == sel_seed
                    and saved["classes"] == CLASSES and saved["img_size"] == IMG_SIZE)
    report += ["## Вибір конфігурації", "",
               "Середні macro-F1 на validation за режимами: "
               + ", ".join(f"{r} {means[r]:.4f}" for r in REGIMES) + ".", "",
               f"За правилом вибрано режим **{sel_regime}**, запуск **{run_name(sel_regime, sel_seed)}** "
               f"(macro-F1 validation {final[(sel_regime, sel_seed)]:.4f}).", "",
               f"lab3_model.pt: regime = {saved['regime']}, seed = {saved['seed']}, "
               f"img_size = {saved['img_size']}; відповідає правилу вибору: "
               f"{'так' if selection_ok else 'НІ'}.", "",
               f"Логіти validation моделі з lab3_model.pt на CPU відрізняються від збережених у журналі "
               f"щонайбільше на {max_diff:.2e}; macro-F1 за ними {f1_recomputed:.4f}.", ""]
    if abs(d_unf) <= R:
        report += ["|Δunf| ≤ R: вибір між frozen і unfreeze визначив шум.", ""]
    if not selection_ok:
        (REPORTS_DIR / "analysis.md").write_text("\n".join(report) + "\n", encoding="utf-8")
        raise SystemExit("lab3_model.pt не відповідає правилу вибору - тестову оцінку не виконано.")

    # ---- 4. test: один раз, на CPU
    test_ds = SplitDataset(args.data, "test", eval_transform(), rows)
    test_logits = predict_logits(model, make_eval_loader(test_ds), torch.device("cpu"))
    probs = torch.softmax(torch.from_numpy(test_logits), dim=1).numpy()
    y_true = np.array(test_ds.labels)
    y_pred = probs.argmax(axis=1)
    f1_test = macro_f1(y_true, test_logits)
    acc = float((y_true == y_pred).mean())
    n = len(y_true)
    se = math.sqrt(acc * (1 - acc) / n)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    with (REPORTS_DIR / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file", "true", "pred", "prob_pred"] + [f"p_{c}" for c in CLASSES])
        for i in range(n):
            w.writerow([test_ds.files[i], CLASSES[y_true[i]], CLASSES[y_pred[i]], f"{probs[i, y_pred[i]]:.6f}"]
                       + [f"{p:.6f}" for p in probs[i]])
    plot_confusion(cm, FIGURES_DIR / "confusion_matrix.png")

    report += ["## Test (один раз, CPU)", "",
               f"macro-F1 на test = **{f1_test:.4f}**; на validation у вибраного запуску "
               f"{final[(sel_regime, sel_seed)]:.4f} (різниця test − validation "
               f"{f1_test - final[(sel_regime, sel_seed)]:+.4f}).", "",
               f"Accuracy на test p = {acc:.4f}, n = {n}; стандартна похибка частки "
               f"√(p(1−p)/n) = {se:.4f}.", ""]
    report += ["Матриця плутанини (рядки - справжній клас, стовпці - передбачений):", ""]
    report += md_table(["справжній \\ передбачений", *CLASSES],
                       [[CLASSES[i]] + [str(v) for v in cm[i]] for i in range(len(CLASSES))])
    report.append("")

    chosen = pick_errors(y_true.tolist(), y_pred.tolist(), test_ds.files)
    index = {f: i for i, f in enumerate(test_ds.files)}
    errors = [{"file": f, "true": CLASSES[t], "pred": CLASSES[p], "prob": float(probs[index[f], p]),
               "count": int(cm[t, p]), "path": test_ds.paths[index[f]]} for f, t, p in chosen]
    plot_errors(errors, FIGURES_DIR / "test_errors.png")
    report += ["## П'ять характерних помилок", ""]
    report += md_table(["Файл", "Справжній клас", "Передбачений клас", "Імовірність передбаченого класу",
                        "Кількість таких помилок у test"],
                       [[e["file"], e["true"], e["pred"], f"{e['prob']:.4f}", e["count"]] for e in errors])
    report.append("")

    text = "\n".join(report) + "\n"
    (REPORTS_DIR / "analysis.md").write_text(text, encoding="utf-8")
    print(text)
    print("Збережено: reports/analysis.md, reports/test_predictions.csv, figures/curves.png, "
          "figures/confusion_matrix.png, figures/test_errors.png")


if __name__ == "__main__":
    main()
