"""Спільні налаштування ЛР3: дані, перетворення, модель і режими, цикл навчання, оцінка.

Усі фіксовані значення з умови зібрано тут, щоб навчання, перевірки й аналіз
використовували одні й ті самі налаштування.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

# ------------------------------------------------------------------ шляхи
ROOT = Path(__file__).resolve().parent
SPLIT_CSV = ROOT / "split.csv"
RUNS_DIR = ROOT / "runs"
FIGURES_DIR = ROOT / "figures"
REPORTS_DIR = ROOT / "reports"
MODEL_PATH = ROOT / "lab3_model.pt"

# ------------------------------------------------------------------ дані
CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
PARTS = ("train", "validation", "test")
TRAIN_PER_CLASS = 200

# ------------------------------------------------------------------ перетворення
IMG_SIZE = 160
CROP_SCALE = (0.7, 1.0)
MEAN = (0.485, 0.456, 0.406)   # статистики ImageNet - для всіх режимів, і для scratch
STD = (0.229, 0.224, 0.225)

# ------------------------------------------------------------------ модель і режими
REGIMES = ("scratch", "frozen", "unfreeze")
RUNS = [("scratch", 1), ("frozen", 1), ("frozen", 2), ("frozen", 3),
        ("unfreeze", 1), ("unfreeze", 2), ("unfreeze", 3)]
TOP_MODULES = ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc"]
TRAINABLE_MODULES = {
    "scratch": TOP_MODULES,
    "frozen": ["fc"],
    "unfreeze": ["layer4", "fc"],
}
EVAL_MODULES = {   # модулі, які під час навчання стоять у eval()
    "scratch": [],
    "frozen": ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"],
    "unfreeze": ["conv1", "bn1", "layer1", "layer2", "layer3"],
}
LR_HEAD = 3e-3
LR_BACKBONE = 3e-4
WEIGHT_DECAY = 1e-4
TOTAL_PARAMS = 11_179_590
EXPECTED_TRAINABLE = {"scratch": 11_179_590, "frozen": 3_078, "unfreeze": 8_396_806}
EXPECTED_GROUPS = {   # (назва групи, кількість параметрів, швидкість навчання)
    "scratch": [("all", 11_179_590, LR_HEAD)],
    "frozen": [("fc", 3_078, LR_HEAD)],
    "unfreeze": [("fc", 3_078, LR_HEAD), ("layer4", 8_393_728, LR_BACKBONE)],
}

# ------------------------------------------------------------------ цикл навчання
EPOCHS = 8
TRAIN_BATCH = 32
EVAL_BATCH = 64


# ================================================================== дані
def resolve_folder(data_root: Path, name: str) -> Path:
    """Тека з класами: <root>/seg_train/seg_train (як в архіві Kaggle) або <root>/seg_train."""
    nested = data_root / name / name
    if nested.is_dir():
        return nested
    flat = data_root / name
    if flat.is_dir() and (flat / CLASSES[0]).is_dir():
        return flat
    raise FileNotFoundError(
        f"Не знайдено теку {name} з класами в {data_root}. "
        f"Очікується {nested} (так розпаковує kagglehub)."
    )


def part_folder(data_root: Path, part: str) -> Path:
    return resolve_folder(data_root, "seg_train" if part == "train" else "seg_test")


def read_split(path: Path = SPLIT_CSV) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SplitDataset(Dataset):
    """Зображення однієї частини поділу в порядку рядків split.csv."""

    def __init__(self, data_root: Path, part: str, transform, rows: list[dict] | None = None):
        rows = read_split() if rows is None else rows
        rows = [r for r in rows if r["part"] == part]
        folder = part_folder(data_root, part)
        self.files = [r["file"] for r in rows]
        self.labels = [CLASS_TO_IDX[r["label"]] for r in rows]
        self.paths = [folder / r["label"] / r["file"] for r in rows]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        return self.transform(img), self.labels[i]


def train_transform():
    return T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=CROP_SCALE),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def eval_transform():
    return T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def make_train_loader(dataset: Dataset) -> DataLoader:
    # без власного generator/sampler: перемішування бере глобальний генератор PyTorch
    return DataLoader(dataset, batch_size=TRAIN_BATCH, shuffle=True, drop_last=False, num_workers=0)


def make_eval_loader(dataset: Dataset) -> DataLoader:
    return DataLoader(dataset, batch_size=EVAL_BATCH, shuffle=False, num_workers=0)


# ================================================================== модель
def is_trainable(regime: str, param_name: str) -> bool:
    return param_name.split(".")[0] in TRAINABLE_MODULES[regime]


def make_optimizer(model: torch.nn.Module, regime: str) -> torch.optim.Optimizer:
    """AdamW лише з параметрами, що навчаються; кістяку в unfreeze - менша швидкість."""
    if regime == "scratch":
        groups = [{"name": "all", "params": list(model.parameters()), "lr": LR_HEAD}]
    elif regime == "frozen":
        groups = [{"name": "fc", "params": list(model.fc.parameters()), "lr": LR_HEAD}]
    elif regime == "unfreeze":
        groups = [{"name": "fc", "params": list(model.fc.parameters()), "lr": LR_HEAD},
                  {"name": "layer4", "params": list(model.layer4.parameters()), "lr": LR_BACKBONE}]
    else:
        raise ValueError(regime)
    return torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)


def build_model(regime: str, seed: int, device: torch.device):
    """Кроки 1-5 умови: зерна, ResNet-18, нова голова, requires_grad, пристрій і оптимізатор."""
    torch.manual_seed(seed)                                             # 1
    np.random.seed(seed)
    weights = None if regime == "scratch" else torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    model = torchvision.models.resnet18(weights=weights)               # 2
    model.fc = torch.nn.Linear(512, len(CLASSES))                       # 3
    for name, p in model.named_parameters():                            # 4
        p.requires_grad = is_trainable(regime, name)
    model.to(device)                                                    # 5
    optimizer = make_optimizer(model, regime)
    return model, optimizer


def set_train_mode(model: torch.nn.Module, regime: str) -> None:
    """model.train(), потім eval() для заморожених модулів: їхні статистики BN не змінюються."""
    model.train()
    for name in EVAL_MODULES[regime]:
        getattr(model, name).eval()


def count_params(params) -> int:
    return sum(p.numel() for p in params)


# ================================================================== навчання й оцінка
def train_epoch(model, optimizer, loader, regime: str, device, mode_fn=None) -> float:
    """Одна епоха; повертає sum(L_b * |b|) / N - середню втрату за об'єктами."""
    (mode_fn or (lambda m: set_train_mode(m, regime)))(model)
    loss_fn = torch.nn.CrossEntropyLoss()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / n


@torch.no_grad()
def predict_logits(model, loader, device) -> np.ndarray:
    model.eval()
    out = [model(x.to(device)).float().cpu() for x, _ in loader]
    return torch.cat(out).numpy()


def macro_f1(labels, logits: np.ndarray) -> float:
    return float(f1_score(labels, logits.argmax(axis=1), average="macro",
                          labels=list(range(len(CLASSES))), zero_division=0))


def select_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ================================================================== вибір конфігурації
def select_run(final_f1: dict[tuple[str, int], float]) -> tuple[str, int, dict[str, float]]:
    """Режим із найбільшим середнім F за зернами, у ньому - запуск із найбільшим F.

    За рівності береться перший у фіксованому порядку (режими як у REGIMES, менше зерно).
    """
    means = {}
    for regime in REGIMES:
        values = [f for (r, _), f in final_f1.items() if r == regime]
        means[regime] = float(np.mean(values))
    best_regime = max(REGIMES, key=lambda r: (means[r], -REGIMES.index(r)))
    seeds = sorted(s for (r, s) in final_f1 if r == best_regime)
    best_seed = max(seeds, key=lambda s: (final_f1[(best_regime, s)], -s))
    return best_regime, best_seed, means


# ================================================================== журнали
def git_info() -> dict:
    """Хеш коміту та чи є незакомічені зміни в коді (.py, pyproject.toml, uv.lock)."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--", "*.py", "pyproject.toml",
                                 "uv.lock"], cwd=ROOT, capture_output=True, text=True,
                                check=True).stdout.strip()
        return {"commit": commit, "uncommitted_code_changes": bool(status),
                "changed_files": status.splitlines()}
    except (OSError, subprocess.CalledProcessError) as e:
        return {"commit": None, "uncommitted_code_changes": None,
                "note": f"git недоступний або це не репозиторій: {e}"}


def env_info(device: torch.device) -> dict:
    if device.type == "cuda":
        device_name = torch.cuda.get_device_name(device)
    else:
        device_name = platform.processor() or platform.machine()
    import matplotlib
    import PIL
    import sklearn
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "pillow": PIL.__version__,
        "matplotlib": matplotlib.__version__,
        "device": str(device),
        "device_name": device_name,
        "torch_num_threads": torch.get_num_threads(),
    }


def settings_dict(regime: str, model=None, optimizer=None) -> dict:
    """Усі налаштування з розділів «Перетворення», «Модель і режими», «Цикл навчання»."""
    if model is None:
        model, optimizer = build_model(regime, 0, torch.device("cpu"))
    bn = model.bn1
    return {
        "transforms": {
            "train": [repr(t) for t in train_transform().transforms],
            "validation_test": [repr(t) for t in eval_transform().transforms],
            "image_loading": "PIL.Image.open(...).convert('RGB')",
        },
        "model": {
            "architecture": "torchvision.models.resnet18",
            "weights": None if regime == "scratch" else "ResNet18_Weights.IMAGENET1K_V1",
            "fc": repr(model.fc),
            "trainable_modules": TRAINABLE_MODULES[regime],
            "eval_modules_during_training": EVAL_MODULES[regime],
            "total_params": count_params(model.parameters()),
            "trainable_params": count_params(p for p in model.parameters() if p.requires_grad),
            "batchnorm": {"momentum": bn.momentum, "eps": bn.eps},
            "optimizer": "torch.optim.AdamW",
            "optimizer_defaults": {k: v for k, v in optimizer.defaults.items()
                                   if isinstance(v, (int, float, bool, str, tuple, type(None)))},
            "optimizer_groups": [{"name": g["name"], "params": count_params(g["params"]),
                                  "lr": g["lr"], "weight_decay": g["weight_decay"]}
                                 for g in optimizer.param_groups],
            "not_used": ["lr scheduler", "gradient clipping", "mixed precision",
                         "label smoothing", "class weights", "early stopping",
                         "epoch/checkpoint selection by validation"],
        },
        "training_loop": {
            "loss": "torch.nn.CrossEntropyLoss(reduction='mean')",
            "epochs": EPOCHS,
            "train_loader": {"batch_size": TRAIN_BATCH, "shuffle": True, "drop_last": False,
                             "num_workers": 0, "generator": None, "sampler": None},
            "eval_loader": {"batch_size": EVAL_BATCH, "shuffle": False, "num_workers": 0},
            "steps_per_epoch": 38,
            "total_steps": 304,
            "epoch_loss": "sum_b L_b*|b| / 1200",
            "metric": "macro-F1 on validation after each epoch",
            "final_weights": "after epoch 8",
            "dtype": "float32",
        },
    }


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def run_name(regime: str, seed: int) -> str:
    return f"{regime}_seed{seed}"
