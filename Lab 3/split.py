"""Поділ Intel Image Classification за процедурою з умови та його контроль.

train: по 200 файлів кожного класу з seg_train (один генератор default_rng(0) на всі класи);
validation / test: половини seg_test (новий default_rng(0), один на всі класи).
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np

from common import (
    CLASSES,
    PARTS,
    SPLIT_CSV,
    TRAIN_PER_CLASS,
    read_split,
    resolve_folder,
)

# Контрольна таблиця з умови: (кількість, сума числових імен файлів)
EXPECTED_CONTROL = {
    "buildings": {"train": (200, 1_996_761), "validation": (218, 4_837_323), "test": (219, 4_837_559)},
    "forest":    {"train": (200, 2_032_625), "validation": (237, 5_276_962), "test": (237, 5_291_326)},
    "glacier":   {"train": (200, 2_183_923), "validation": (276, 6_135_652), "test": (277, 6_157_250)},
    "mountain":  {"train": (200, 1_950_345), "validation": (262, 5_789_535), "test": (263, 5_849_765)},
    "sea":       {"train": (200, 1_987_613), "validation": (255, 5_655_068), "test": (255, 5_668_011)},
    "street":    {"train": (200, 1_841_817), "validation": (250, 5_541_845), "test": (251, 5_547_533)},
}
EXPECTED_TOTAL = {"train": (1200, 11_993_084), "validation": (1498, 33_236_385),
                  "test": (1502, 33_351_444)}


def class_files(folder: Path, cls: str) -> list[str]:
    """Імена .jpg-файлів класу, відсортовані як рядки (як sorted() і ImageFolder)."""
    return sorted(p.name for p in (folder / cls).iterdir()
                  if p.is_file() and p.suffix.lower() == ".jpg")


def make_split(data_root: Path) -> list[dict]:
    rows = []
    train_dir = resolve_folder(data_root, "seg_train")
    rng = np.random.default_rng(0)                 # один генератор на всі класи
    for cls in CLASSES:
        files = class_files(train_dir, cls)
        idx = np.arange(len(files))
        rng.shuffle(idx)
        rows += [{"file": files[i], "label": cls, "part": "train"} for i in idx[:TRAIN_PER_CLASS]]

    test_dir = resolve_folder(data_root, "seg_test")
    rng = np.random.default_rng(0)                 # новий генератор для seg_test
    for cls in CLASSES:
        files = class_files(test_dir, cls)
        idx = np.arange(len(files))
        rng.shuffle(idx)
        cut = len(files) // 2
        rows += [{"file": files[i], "label": cls, "part": "validation"} for i in idx[:cut]]
        rows += [{"file": files[i], "label": cls, "part": "test"} for i in idx[cut:]]

    # порядок рядків: частина, клас, ім'я файлу як рядок
    rows.sort(key=lambda r: (PARTS.index(r["part"]), CLASSES.index(r["label"]), r["file"]))
    return rows


def split_to_csv_bytes(rows: list[dict]) -> bytes:
    """Детерміновані байти CSV: UTF-8, розділювач рядків \\n на будь-якій ОС."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["file", "label", "part"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def control_table(rows: list[dict]) -> dict:
    """{клас: {частина: (кількість, сума числових імен)}} і підсумок за частинами."""
    table = {cls: {part: [0, 0] for part in PARTS} for cls in CLASSES}
    for r in rows:
        cell = table[r["label"]][r["part"]]
        cell[0] += 1
        cell[1] += int(Path(r["file"]).stem)
    total = {part: (sum(table[c][part][0] for c in CLASSES), sum(table[c][part][1] for c in CLASSES))
             for part in PARTS}
    return {"cells": {c: {p: tuple(v) for p, v in d.items()} for c, d in table.items()}, "total": total}


def check_split(rows: list[dict]) -> dict:
    """Збіг 18 клітинок контрольної таблиці й відсутність файлів у кількох частинах."""
    ctrl = control_table(rows)
    cell_ok = {c: {p: ctrl["cells"][c][p] == EXPECTED_CONTROL[c][p] for p in PARTS} for c in CLASSES}
    total_ok = {p: ctrl["total"][p] == EXPECTED_TOTAL[p] for p in PARTS}
    files = [r["file"] for r in rows]
    by_part = {p: {r["file"] for r in rows if r["part"] == p} for p in PARTS}
    overlaps = {f"{a}∩{b}": len(by_part[a] & by_part[b])
                for i, a in enumerate(PARTS) for b in PARTS[i + 1:]}
    disjoint = len(files) == len(set(files)) and all(v == 0 for v in overlaps.values())
    all_ok = all(all(d.values()) for d in cell_ok.values()) and all(total_ok.values())
    return {"control": ctrl, "cell_ok": cell_ok, "total_ok": total_ok, "overlaps": overlaps,
            "disjoint": disjoint, "control_ok": all_ok, "passed": all_ok and disjoint}


def ensure_split(data_root: Path) -> tuple[list[dict], dict]:
    """Будує поділ; записує split.csv або перевіряє, що наявний файл збігається байт у байт."""
    rows = make_split(data_root)
    data = split_to_csv_bytes(rows)
    if SPLIT_CSV.exists():
        if SPLIT_CSV.read_bytes() != data:
            raise SystemExit(
                "Наявний split.csv відрізняється від поділу, побудованого за процедурою. "
                "Запуски на різних поділах порівнювати не можна: видаліть split.csv і теку runs/ "
                "та перенавчіть усі сім запусків."
            )
    else:
        SPLIT_CSV.write_bytes(data)
    return read_split(), check_split(rows)


def control_markdown(check: dict) -> list[str]:
    lines = ["| Клас | train | validation | test | Збігається з умовою |", "|---|---|---|---|---|"]

    def fmt(v):
        return f"{v[0]} / {v[1]:,}".replace(",", " ")

    for cls in CLASSES:
        cells = check["control"]["cells"][cls]
        ok = all(check["cell_ok"][cls].values())
        lines.append(f"| {cls} | " + " | ".join(fmt(cells[p]) for p in PARTS) +
                     f" | {'так' if ok else 'ні'} |")
    tot = check["control"]["total"]
    lines.append("| Разом | " + " | ".join(fmt(tot[p]) for p in PARTS) +
                 f" | {'так' if all(check['total_ok'].values()) else 'ні'} |")
    return lines
