"""Дані ЛР4: використання результатів ЛР 3, калібрувальна вибірка з розподілом (згідно умови)

Перетворення для всіх зображень (і калібрувальних, і тестових) - як для test у ЛР3:
Resize((s, s)) -> ToTensor() -> Normalize(mean, std), s = img_size з файлу моделі.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import transforms as T

from common import CLASS_TO_IDX, CLASSES, MEAN, STD

# ------------------------------------------------------------------ контрольні числа умови
EXPECTED_SPLIT = {          # частина: (кількість, сума числових імен файлів)
    "train": (1200, 11_993_084),
    "test": (1502, 33_351_444),
}
CALIB_SIZE = 200
CALIB_SEED = 0
EXPECTED_CALIB_SUM = 1_921_470
EXPECTED_CALIB_PER_CLASS = {"buildings": 40, "forest": 35, "glacier": 36,
                            "mountain": 33, "sea": 29, "street": 27}


# ================================================================== поділ
def read_split(path: Path) -> list[dict]:
    """Рядки split.csv (file, label, part) у порядку файлу."""
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def name_number(file: str) -> int:
    """20057.jpg -> 20057."""
    return int(Path(file).stem)


def part_rows(rows: list[dict], part: str) -> list[dict]:
    return [r for r in rows if r["part"] == part]


def split_control(rows: list[dict]) -> dict:
    """Кількість зображень і сума імен для train і test проти рядка «Разом» ЛР3."""
    result = {}
    for part, (count, name_sum) in EXPECTED_SPLIT.items():
        files = [r["file"] for r in part_rows(rows, part)]
        got = (len(files), sum(name_number(f) for f in files))
        result[part] = {"count": got[0], "name_sum": got[1],
                        "expected_count": count, "expected_name_sum": name_sum,
                        "matches": got == (count, name_sum)}
    return result


# ================================================================== калібрувальна вибірка
def calibration_rows(rows: list[dict]) -> list[dict]:
    """Кроки умови: рядки train, відсортовані за іменем файлу як рядки, потім
    idx = default_rng(0).permutation(1200)[:200] - номери у відсортованому списку."""
    train = sorted(part_rows(rows, "train"), key=lambda r: r["file"])
    idx = np.random.default_rng(CALIB_SEED).permutation(len(train))[:CALIB_SIZE]
    return [train[i] for i in idx]


def calibration_control(calib: list[dict]) -> dict:
    per_class = {c: sum(r["label"] == c for r in calib) for c in CLASSES}
    name_sum = sum(name_number(r["file"]) for r in calib)
    return {
        "count": len(calib), "name_sum": name_sum, "per_class": per_class,
        "expected_count": CALIB_SIZE, "expected_name_sum": EXPECTED_CALIB_SUM,
        "expected_per_class": EXPECTED_CALIB_PER_CLASS,
        "matches": (len(calib) == CALIB_SIZE and name_sum == EXPECTED_CALIB_SUM
                    and per_class == EXPECTED_CALIB_PER_CLASS),
        "files": [r["file"] for r in calib],
    }


# ================================================================== зображення
def resolve_folder(data_root: Path, name: str) -> Path:
    """Тека з класами: <root>/seg_train/seg_train (як в архіві Kaggle) або <root>/seg_train."""
    nested = data_root / name / name
    if nested.is_dir():
        return nested
    flat = data_root / name
    if flat.is_dir() and (flat / CLASSES[0]).is_dir():
        return flat
    raise FileNotFoundError(f"Не знайдено теку {name} з класами в {data_root}. "
                            f"Очікується {nested} (так розпаковано архів Kaggle).")


def eval_transform(img_size: int) -> T.Compose:
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def load_images(data_root: Path, rows: list[dict], img_size: int) -> np.ndarray:
    """Масив float32 форми (N, 3, s, s) у порядку rows; train - seg_train, test - seg_test."""
    folders = {"train": resolve_folder(data_root, "seg_train"),
               "test": resolve_folder(data_root, "seg_test")}
    transform = eval_transform(img_size)
    out = np.empty((len(rows), 3, img_size, img_size), dtype=np.float32)
    for i, r in enumerate(rows):
        with Image.open(folders[r["part"]] / r["label"] / r["file"]) as im:
            out[i] = transform(im.convert("RGB")).numpy()
    return out


def labels_of(rows: list[dict]) -> np.ndarray:
    return np.array([CLASS_TO_IDX[r["label"]] for r in rows], dtype=np.int64)
