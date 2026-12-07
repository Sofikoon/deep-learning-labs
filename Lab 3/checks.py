"""Перевірки до навчання (пункт 1) і перевірка режимів навчання (пункт 2).

Викликаються з train.py перед сімома запусками; результати пишуться в
reports/checks.md, рисунок пакета - у figures/train_batch.png.
Жодна модель звідси не зберігається і не оцінюється на validation.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import torch

from common import (
    CLASSES,
    EVAL_MODULES,
    EXPECTED_GROUPS,
    EXPECTED_TRAINABLE,
    FIGURES_DIR,
    MEAN,
    REGIMES,
    STD,
    TOP_MODULES,
    TOTAL_PARAMS,
    SplitDataset,
    build_model,
    count_params,
    make_train_loader,
    set_train_mode,
    train_transform,
)
from split import control_markdown

matplotlib.use("Agg")  # без вікон: рисунки лише зберігаються у файли

CHECK_SEED = 1
N_STEPS = 5


def yes_no(flag: bool) -> str:
    return "так" if flag else "ні"


def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", " ")


# ------------------------------------------------------------------ пункт 1
def save_batch_figure(train_ds, path: Path) -> None:
    """Перші 16 зображень першого пакета після аугментацій, з оберненим нормуванням."""
    torch.manual_seed(CHECK_SEED)
    x, y = next(iter(make_train_loader(train_ds)))
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    fig, axes = plt.subplots(4, 4, figsize=(8, 8.6), dpi=120)
    for ax, img, label in zip(axes.flat, x[:16], y[:16], strict=True):
        ax.imshow((img * std + mean).clamp(0, 1).permute(1, 2, 0).numpy())
        ax.set_title(CLASSES[int(label)], fontsize=10)
        ax.axis("off")
    fig.suptitle("Перший пакет train після перетворень (160×160, обернене нормування)", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def initial_loss(regime: str, train_ds, device) -> dict:
    """L0 на першому пакеті до жодного кроку; модель після цього не використовується."""
    model, _ = build_model(regime, CHECK_SEED, device)
    loader = make_train_loader(train_ds)
    set_train_mode(model, regime)
    with torch.no_grad():
        x, y = next(iter(loader))
        logits = model(x.to(device))
        loss = torch.nn.functional.cross_entropy(logits, y.to(device)).item()
    return {"regime": regime, "L0": loss, "ln6": math.log(6), "diff": loss - math.log(6),
            "logit_std": float(logits.std().item())}


# ------------------------------------------------------------------ пункт 2
def param_check(regime: str, device) -> dict:
    model, opt = build_model(regime, CHECK_SEED, device)
    total = count_params(model.parameters())
    trainable = count_params(p for p in model.parameters() if p.requires_grad)
    groups = [(g["name"], count_params(g["params"]), g["lr"]) for g in opt.param_groups]
    opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    frozen_in_opt = sum(1 for p in model.parameters() if not p.requires_grad and id(p) in opt_ids)
    trainable_missing = sum(1 for p in model.parameters() if p.requires_grad and id(p) not in opt_ids)
    ok = (total == TOTAL_PARAMS and trainable == EXPECTED_TRAINABLE[regime]
          and groups == EXPECTED_GROUPS[regime] and frozen_in_opt == 0 and trainable_missing == 0)
    return {"regime": regime, "total": total, "trainable": trainable, "groups": groups,
            "frozen_in_optimizer": frozen_in_opt, "trainable_not_in_optimizer": trainable_missing,
            "passed": ok}


def change_check(regime: str, train_ds, device, use_set_train_mode: bool = True) -> dict:
    """5 кроків на перших 5 пакетах; які модулі змінили параметри й статистики BN."""
    model, opt = build_model(regime, CHECK_SEED, device)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    loader = make_train_loader(train_ds)
    if use_set_train_mode:
        set_train_mode(model, regime)
    else:
        model.train()                      # навмисна помилка: заморожені BN теж у train()
    loss_fn = torch.nn.CrossEntropyLoss()
    batches = iter(loader)
    for _ in range(N_STEPS):
        x, y = next(batches)
        opt.zero_grad()
        loss_fn(model(x.to(device)), y.to(device)).backward()
        opt.step()
    after = model.state_dict()

    param_names = [n for n, _ in model.named_parameters()]
    stat_names = [n for n, _ in model.named_buffers()
                  if n.endswith("running_mean") or n.endswith("running_var")]
    rows = []
    for module in TOP_MODULES:
        p_keys = [k for k in param_names if k.split(".")[0] == module]
        s_keys = [k for k in stat_names if k.split(".")[0] == module]
        params_changed = any(not torch.equal(before[k], after[k]) for k in p_keys)
        stats_changed = None if not s_keys else any(not torch.equal(before[k], after[k]) for k in s_keys)
        frozen = module in EVAL_MODULES[regime]
        expected_params = not frozen
        expected_stats = None if not s_keys else (not frozen)
        rows.append({"module": module, "params_changed": params_changed,
                     "stats_changed": stats_changed,
                     "as_expected": params_changed == expected_params and stats_changed == expected_stats})

    bn = "layer1.0.bn1"
    detail = {
        "running_mean_max_abs_change": float((after[f"{bn}.running_mean"] - before[f"{bn}.running_mean"]).abs().max()),
        "running_var_max_abs_change": float((after[f"{bn}.running_var"] - before[f"{bn}.running_var"]).abs().max()),
        "num_batches_tracked": (int(before[f"{bn}.num_batches_tracked"]), int(after[f"{bn}.num_batches_tracked"])),
    }
    return {"regime": regime, "set_train_mode": use_set_train_mode, "rows": rows,
            "passed": all(r["as_expected"] for r in rows), "layer1_0_bn1": detail}


def bn_experiment_matches_prediction(result: dict) -> bool:
    """Прогноз досліду: параметри кістяка не змінились, статистики BN кістяка змінились, fc навчилась."""
    ok = True
    for r in result["rows"]:
        if r["module"] == "fc":
            ok &= r["params_changed"] and r["stats_changed"] is None
        else:
            ok &= not r["params_changed"]
            ok &= r["stats_changed"] in (None, True)
    return ok


def change_table(result: dict, expected_column: str = "Збігається з очікуваним") -> list[str]:
    lines = [f"| Режим | Модуль | Параметри змінилися | Ковзні статистики BN змінилися | {expected_column} |",
             "|---|---|---|---|---|"]
    for r in result["rows"]:
        stats = "немає BN" if r["stats_changed"] is None else yes_no(r["stats_changed"])
        lines.append(f"| {result['regime']} | {r['module']} | {yes_no(r['params_changed'])} | "
                     f"{stats} | {yes_no(r['as_expected'])} |")
    return lines


# ------------------------------------------------------------------ усе разом
def run_checks(data_root: Path, device, rows: list[dict], split_check: dict) -> tuple[bool, list[str]]:
    report = ["# Перевірки до навчання (пункти 1-2)", ""]

    # 1. поділ
    report += ["## 1. Поділ", "", *control_markdown(split_check), ""]
    report += [f"Усі 18 клітинок і підсумки збігаються з умовою: {yes_no(split_check['control_ok'])}. "
               f"Перетин частин: " + ", ".join(f"{k} = {v}" for k, v in split_check["overlaps"].items()) +
               f"; жоден файл не входить у дві частини: {yes_no(split_check['disjoint'])}.", ""]

    train_ds = SplitDataset(data_root, "train", train_transform(), rows)
    save_batch_figure(train_ds, FIGURES_DIR / "train_batch.png")
    report += ["## 1. Пакет після перетворень", "", "Рисунок: `figures/train_batch.png`.", ""]

    l0 = [initial_loss(r, train_ds, device) for r in ("scratch", "frozen")]
    report += ["## 1. Початкова втрата", "",
               "| Режим | L0 на першому пакеті | ln 6 | L0 − ln 6 | Стандартне відхилення логітів |",
               "|---|---|---|---|---|"]
    report += [f"| {r['regime']} | {r['L0']:.4f} | {r['ln6']:.4f} | {r['diff']:+.4f} | {r['logit_std']:.4f} |"
               for r in l0]
    report.append("")

    # 2. параметри
    params = [param_check(r, device) for r in REGIMES]
    report += ["## 2. Параметри й групи оптимізатора", "",
               "| Режим | Усього параметрів | requires_grad=True | Групи AdamW (параметрів, lr) | "
               "Заморожених в оптимізаторі | Збігається з умовою |", "|---|---|---|---|---|---|"]
    for p in params:
        groups = "; ".join(f"{name}: {fmt_int(n)}, lr = {lr:g}" for name, n, lr in p["groups"])
        report.append(f"| {p['regime']} | {fmt_int(p['total'])} | {fmt_int(p['trainable'])} | {groups} | "
                      f"{p['frozen_in_optimizer']} | {yes_no(p['passed'])} |")
    report.append("")

    # 2. що змінюється
    changes = [change_check(r, train_ds, device) for r in ("frozen", "unfreeze")]
    report += ["## 2. Що змінюється за 5 кроків (з set_train_mode)", ""]
    for c in changes:
        report += change_table(c)
        report.append("")

    # 2. дослід із навмисною помилкою
    bug = change_check("frozen", train_ds, device, use_set_train_mode=False)
    bug_ok = bn_experiment_matches_prediction(bug)
    d = bug["layer1_0_bn1"]
    report += ["## 2. Дослід: frozen із model.train() замість set_train_mode", ""]
    report += change_table(bug, expected_column="Як у правильній реалізації")
    report += ["",
               f"Результат збігається з прогнозом (параметри кістяка не змінились, статистики BN "
               f"кістяка змінились, fc навчилась): {yes_no(bug_ok)}.", "",
               f"layer1.0.bn1: максимальна абсолютна зміна running_mean = {d['running_mean_max_abs_change']:.6g}, "
               f"running_var = {d['running_var_max_abs_change']:.6g}; num_batches_tracked: "
               f"{d['num_batches_tracked'][0]} → {d['num_batches_tracked'][1]}.", ""]
    report += [f"Для порівняння, з set_train_mode у frozen: running_mean змінився на "
               f"{changes[0]['layer1_0_bn1']['running_mean_max_abs_change']:.6g}, running_var на "
               f"{changes[0]['layer1_0_bn1']['running_var_max_abs_change']:.6g}.", ""]

    passed = (split_check["passed"] and all(p["passed"] for p in params)
              and all(c["passed"] for c in changes) and bug_ok)
    report += ["## Підсумок", "",
               f"Усі перевірки збіглися з очікуваними: {yes_no(passed)}.", ""]
    return passed, report
