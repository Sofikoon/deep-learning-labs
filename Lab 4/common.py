"""Спільні налаштування до ЛР4: фіксовані параметри з умови, модель ЛР3, сесії ONNX Runtime,
параметри середовища й запис результатів.

Усі фіксовані значення занесла до одного файлу, щоб експорт, квантизація, оцінка якості
й вимірювання затримки використовували одні й ті самі налаштування.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import PIL
import sklearn
import torch
import torchvision
from sklearn.metrics import f1_score

# ------------------------------------------------------------------ шляхи
ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"          # файли .onnx (до git не додаються)
REPORTS_DIR = ROOT / "reports"
RESULTS_JSON = ROOT / "lab4_results.json"

FP32_ONNX = "lab4_fp32.onnx"
PREP_ONNX = "lab4_fp32_prep.onnx"           # FP32 після quant_pre_process - вхід квантизації
INT8_ONNX = "lab4_int8.onnx"
INT8_PER_TENSOR_ONNX = "lab4_int8_per_tensor.onnx"

# ------------------------------------------------------------------ модель і дані
CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
MODEL_KEYS = ("state_dict", "regime", "seed", "classes", "img_size")
MEAN = (0.485, 0.456, 0.406)                # статистики ImageNet, як для test у ЛР3
STD = (0.229, 0.224, 0.225)

# ------------------------------------------------------------------ експорт
OPSET = 17
INPUT_NAME = "input"
OUTPUT_NAME = "logits"

# ------------------------------------------------------------------ сесія, якість, затримка
THREADS = 1                                 # intra_op_num_threads і inter_op_num_threads
QUALITY_BATCH = 64
LATENCY_BATCH = 1
LATENCY_ROUNDS = 3
LATENCY_WARMUP = 20
LATENCY_RUNS = 100


class ControlError(RuntimeError):
    """Розбіжність із контрольним числом умови - помилка реалізації, роботу зупинено."""


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ControlError(message)


# ================================================================== модель
def load_model(path: Path) -> tuple[torch.nn.Module, dict]:
    """Модель ЛР3 так, як описано в умові: resnet18(weights=None), fc = Linear(512, 6), eval()."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    missing = [k for k in MODEL_KEYS if k not in ckpt]
    require(not missing, f"У {path} немає ключів {missing}; очікуються {list(MODEL_KEYS)}.")
    require(list(ckpt["classes"]) == CLASSES,
            f"Порядок класів у моделі {list(ckpt['classes'])} не збігається з {CLASSES}.")
    model = torchvision.models.resnet18(weights=None)
    model.fc = torch.nn.Linear(512, len(CLASSES))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    meta = {"regime": ckpt["regime"], "seed": int(ckpt["seed"]),
            "classes": list(ckpt["classes"]), "img_size": int(ckpt["img_size"])}
    return model, meta


# ================================================================== ONNX Runtime
def make_session(path: Path) -> ort.InferenceSession:
    """Сесія з умови: лише CPU, по одному потоку, рівень оптимізації графа за замовчуванням."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.inter_op_num_threads = THREADS
    return ort.InferenceSession(str(path), sess_options=options,
                                providers=["CPUExecutionProvider"])


def onnx_logits(session: ort.InferenceSession, x: np.ndarray,
                batch: int = QUALITY_BATCH) -> np.ndarray:
    """Логіти для всіх зображень x пакетами по batch, у порядку x."""
    parts = [session.run([OUTPUT_NAME], {INPUT_NAME: x[i:i + batch]})[0]
             for i in range(0, len(x), batch)]
    return np.concatenate(parts)


def macro_f1(labels: np.ndarray, preds: np.ndarray) -> float:
    return float(f1_score(labels, preds, average="macro",
                          labels=list(range(len(CLASSES))), zero_division=0))


# ================================================================== файли
def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_mb(path: Path) -> float:
    """Розмір файлу за умовою: кількість байтів, поділена на 10^6."""
    return path.stat().st_size / 1e6


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


# ================================================================== середовище
def cpu_name() -> str:
    """Назва моделі процесора (platform.processor() у Windows дає лише родину й степінг)."""
    system = platform.system()
    try:
        if system == "Windows":
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        if system == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True, check=True).stdout.strip()
        if system == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return platform.processor() or platform.machine()


def env_info() -> dict:
    """Параметри середовища з пункту 5 і версії решти бібліотек."""
    return {
        "cpu": cpu_name(),
        "cpu_logical_cores": os.cpu_count(),
        "machine": platform.machine(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "pillow": PIL.__version__,
        "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "onnxruntime_providers": ort.get_available_providers(),
        "intra_op_num_threads": THREADS,
        "inter_op_num_threads": THREADS,
        "latency_batch_size": LATENCY_BATCH,
    }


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
