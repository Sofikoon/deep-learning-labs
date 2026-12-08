"""ЛР3, команда навчання: поділ, перевірки пунктів 1-2, сім запусків, вибір і lab3_model.pt.

    uv run python train.py --data <тека набору з seg_train і seg_test>

Test тут не завантажується і не використовується.

Чекпоінти. Після кожної епохи стан запуску (ваги, стан AdamW, стани генераторів
випадкових чисел, журнал епох) записується в runs/<запуск>/checkpoint.pt. Якщо навчання
перервалося, повторна команда продовжує запуск з останньої завершеної епохи, і результат
збігається з неперервним навчанням. Завершені запуски (є run.json) пропускаються.
Чекпоінт не використовується для вибору епохи: підсумок запуску - завжди ваги після 8-ї епохи.
Прапорець --force видаляє попередні запуски й навчає всі сім заново.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from checks import run_checks
from common import (
    CLASSES,
    EPOCHS,
    IMG_SIZE,
    MODEL_PATH,
    REPORTS_DIR,
    RUNS,
    RUNS_DIR,
    SPLIT_CSV,
    SplitDataset,
    build_model,
    env_info,
    eval_transform,
    git_info,
    macro_f1,
    make_eval_loader,
    make_train_loader,
    predict_logits,
    read_json,
    run_name,
    select_device,
    select_run,
    settings_dict,
    sha256_file,
    train_epoch,
    train_transform,
    write_json,
)
from split import ensure_split


def save_atomic(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def rng_state() -> dict:
    state = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict) -> None:
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def train_run(regime: str, seed: int, data_root: Path, rows: list[dict], device, split_hash: str) -> dict:
    name = run_name(regime, seed)
    run_dir = RUNS_DIR / name
    run_json, ckpt_path, weights_path = run_dir / "run.json", run_dir / "checkpoint.pt", run_dir / "weights.pt"

    if run_json.exists():
        log = read_json(run_json)
        if log["split_csv_sha256"] != split_hash:
            raise SystemExit(f"{name}: журнал записано для іншого split.csv. Перенавчіть усі запуски (--force).")
        print(f"[{name}] уже завершено - пропускаю")
        return log

    run_dir.mkdir(parents=True, exist_ok=True)
    model, optimizer = build_model(regime, seed, device)          # кроки 1-5
    settings = settings_dict(regime, model, optimizer)
    history, start_epoch, sessions = [], 0, []

    if ckpt_path.exists():                                         # продовження після переривання
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if ckpt["split_csv_sha256"] != split_hash or ckpt["run"] != name:
            raise SystemExit(f"{name}: чекпоінт не відповідає поточному split.csv - видаліть {ckpt_path}.")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        restore_rng_state(ckpt["rng"])
        history, start_epoch, sessions = ckpt["history"], ckpt["epoch"], ckpt["sessions"]
        print(f"[{name}] продовжую з епохи {start_epoch + 1} (чекпоінт)")

    sessions.append({"resumed_from_epoch": start_epoch, "git": git_info(),
                     "started": time.strftime("%Y-%m-%d %H:%M:%S")})

    train_ds = SplitDataset(data_root, "train", train_transform(), rows)
    val_ds = SplitDataset(data_root, "validation", eval_transform(), rows)
    train_loader, val_loader = make_train_loader(train_ds), make_eval_loader(val_ds)
    assert len(train_ds) == 1200 and len(train_loader) == 38

    val_logits = None
    for epoch in range(start_epoch, EPOCHS):
        t0 = time.perf_counter()
        loss = train_epoch(model, optimizer, train_loader, regime, device)
        t1 = time.perf_counter()
        val_logits = predict_logits(model, val_loader, device)
        f1 = macro_f1(val_ds.labels, val_logits)
        t2 = time.perf_counter()
        history.append({"epoch": epoch + 1, "train_loss": loss, "val_macro_f1": f1,
                        "train_time_s": t1 - t0, "val_time_s": t2 - t1})
        print(f"[{name}] епоха {epoch + 1}/{EPOCHS}: втрата train {loss:.4f}, "
              f"macro-F1 validation {f1:.4f}, {t1 - t0:.0f} с + {t2 - t1:.0f} с")
        save_atomic({"run": name, "epoch": epoch + 1, "split_csv_sha256": split_hash,
                     "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "rng": rng_state(), "history": history, "sessions": sessions}, ckpt_path)

    if val_logits is None:     # перервано після 8-ї епохи, але до запису підсумків
        val_logits = predict_logits(model, val_loader, device)

    np.save(run_dir / "val_logits.npy", val_logits.astype(np.float32))
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, weights_path)
    log = {
        "run": name, "regime": regime, "seed": seed, "completed": True,
        "settings": settings,
        "split_csv_sha256": split_hash,
        "git": sessions[0]["git"],
        "sessions": sessions,
        "resumed": len(sessions) > 1,
        "environment": env_info(device),
        "history": history,
        "final": {"train_loss": history[-1]["train_loss"], "val_macro_f1": history[-1]["val_macro_f1"]},
        "train_time_s": sum(h["train_time_s"] for h in history),
        "total_time_s": sum(h["train_time_s"] + h["val_time_s"] for h in history),
        "val_logits_file": "val_logits.npy",
        "val_logits_shape": list(val_logits.shape),
    }
    write_json(run_json, log)
    ckpt_path.unlink(missing_ok=True)
    print(f"[{name}] завершено: macro-F1 validation {log['final']['val_macro_f1']:.4f}, "
          f"час навчання {log['train_time_s']:.0f} с")
    return log


def save_selected(logs: dict) -> None:
    final = {(log["regime"], log["seed"]): log["final"]["val_macro_f1"] for log in logs.values()}
    regime, seed, means = select_run(final)
    weights = RUNS_DIR / run_name(regime, seed) / "weights.pt"
    if not weights.exists():
        raise SystemExit(f"Немає {weights}: ваги вибраного запуску потрібні для lab3_model.pt.")
    torch.save({"state_dict": torch.load(weights, map_location="cpu"), "regime": regime, "seed": seed,
                "classes": CLASSES, "img_size": IMG_SIZE}, MODEL_PATH)
    print("Середні macro-F1 за режимами: " + ", ".join(f"{r} {m:.4f}" for r, m in means.items()))
    print(f"Вибрано {run_name(regime, seed)} (macro-F1 validation {final[(regime, seed)]:.4f}) -> {MODEL_PATH.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True,
                        help="тека набору, що містить seg_train і seg_test (шлях від kagglehub)")
    parser.add_argument("--device", default="auto", help="auto (за замовчуванням), cpu, cuda або mps")
    parser.add_argument("--force", action="store_true", help="видалити попередні запуски й навчити всі сім заново")
    args = parser.parse_args()
    device = select_device(args.device)
    print(f"Пристрій: {device}, потоків PyTorch: {torch.get_num_threads()}")

    rows, split_check = ensure_split(args.data)
    split_hash = sha256_file(SPLIT_CSV)
    print(f"split.csv: {len(rows)} рядків, SHA-256 {split_hash[:16]}…, "
          f"контроль поділу {'збігається' if split_check['passed'] else 'НЕ ЗБІГАЄТЬСЯ'}")
    if not split_check["passed"]:
        from split import control_markdown
        print("\n".join(control_markdown(split_check)))
        raise SystemExit("Поділ не збігається з контрольною таблицею умови - навчання зупинено.")

    passed, report = run_checks(args.data, device, rows, split_check)
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "checks.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Перевірки пунктів 1-2: {'усі збіглися' if passed else 'Є РОЗБІЖНОСТІ'} (reports/checks.md)")
    if not passed:
        raise SystemExit("Перевірки не збіглися з очікуваними - до основного експерименту не переходимо.")

    if args.force and RUNS_DIR.exists():
        shutil.rmtree(RUNS_DIR)
    logs = {}
    for regime, seed in RUNS:
        logs[run_name(regime, seed)] = train_run(regime, seed, args.data, rows, device, split_hash)
    save_selected(logs)


if __name__ == "__main__":
    main()
