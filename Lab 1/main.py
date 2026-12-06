"""ЛР1: ручний backprop у NumPy, звірка з PyTorch і чисельна перевірка.

Запуск:
    uv run python main.py           # правильна реалізація (за замовчуванням)
    uv run python main.py --buggy   # дослід із навмисною помилкою

Результати друкуються в консоль і зберігаються в results/correct.md або results/buggy.md.

Виконувала студентка гр. КМ-32 Кононенко Софія Олександрівна
"""

import argparse
from pathlib import Path

import numpy as np

from data import load_data
from gradcheck import CHECKS, EPS, numerical_grad
from model_np import backward, forward, init_params
from reference_torch import torch_reference

TOL_TORCH = 1e-12   # критерій |a - b| <= 1e-12 для звірки з PyTorch
TOL_NUM = 1e-7      # критерій |g_num - g_manual| <= 1e-7 для чисельної перевірки
NAMES = ["W1", "b1", "W2", "b2"]
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def compare(a, b, tol):
    """Максимальна абсолютна різниця та чи пройдено критерій (усе скінченне)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    finite = bool(np.all(np.isfinite(a)) and np.all(np.isfinite(b)))
    diff = float(np.max(np.abs(a - b)))
    return diff, finite and diff <= tol


def yes_no(ok: bool) -> str:
    return "так" if ok else "ні"


def shape_str(arr) -> str:
    return " × ".join(str(s) for s in np.shape(arr)) or "скаляр"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--buggy", action="store_true",
                        help="прибрати ділення на N у градієнті за логітами (пункт 4)")
    args = parser.parse_args()

    X, y, _, _ = load_data()
    params = init_params()

    loss_np, cache = forward(params, X, y)
    grads_np = backward(params, cache, buggy=args.buggy)
    loss_t, grads_t = torch_reference(params, X, y)

    mode = "навмисна помилка (--buggy)" if args.buggy else "правильна реалізація"
    out = [f"# Результати: {mode}", ""]
    out.append(f"Навчальна вибірка: {X.shape[0]} об'єктів, обчислення у {X.dtype}.")
    out.append("")

    # --- розмірності ---
    out += ["## Розмірності проміжних масивів і градієнтів", "",
            "| Масив | Розмірність |", "|---|---|"]
    for key in ("X", "Z1", "H", "probs"):
        out.append(f"| {key} | {shape_str(cache[key])} |")
    for name in NAMES:
        out.append(f"| d{name} | {shape_str(grads_np[name])} |")
    out.append("")

    # --- звірка з PyTorch ---
    out += ["## Звірка з PyTorch", "",
            f"Втрата NumPy:   {loss_np:.17g}",
            f"Втрата PyTorch: {loss_t:.17g}", "",
            f"Критерій: |a − b| ≤ {TOL_TORCH:g} для кожної пари значень, усі значення скінченні.", "",
            "| Величина | Максимальна абсолютна різниця NumPy / PyTorch | Перевірку пройдено |",
            "|---|---|---|"]
    diff, ok = compare(loss_np, loss_t, TOL_TORCH)
    out.append(f"| Втрата | {diff:.3e} | {yes_no(ok)} |")
    all_torch_ok = ok
    for name in NAMES:
        diff, ok = compare(grads_np[name], grads_t[name], TOL_TORCH)
        all_torch_ok &= ok
        out.append(f"| Градієнт {name} | {diff:.3e} | {yes_no(ok)} |")
    out.append("")

    # --- чисельна перевірка ---
    out += ["## Чисельна перевірка (центральна різниця)", "",
            f"ε = {EPS:g}, критерій |g_num − g_manual| ≤ {TOL_NUM:g}.", "",
            "| Параметр | Градієнт backward() | Чисельна похідна | Абсолютна різниця | Перевірку пройдено |",
            "|---|---|---|---|---|"]
    all_num_ok = True
    for name, idx in CHECKS:
        g_manual = float(grads_np[name][idx])
        g_num = numerical_grad(params, X, y, name, idx)
        diff, ok = compare(g_manual, g_num, TOL_NUM)
        all_num_ok &= ok
        label = f"{name}[{', '.join(map(str, idx))}]"
        out.append(f"| {label} | {g_manual:.12e} | {g_num:.12e} | {diff:.3e} | {yes_no(ok)} |")
    out.append("")

    # --- додатковий аналіз для досліду з помилкою ---
    if args.buggy:
        grads_ok = backward(params, cache, buggy=False)
        out += ["## Відношення помилкових градієнтів до правильних", "",
                f"Очікуване відношення для ненульових елементів: N = {X.shape[0]}.", "",
                "| Градієнт | Ненульових елементів | min відношення | max відношення |",
                "|---|---|---|---|"]
        for name in NAMES:
            mask = grads_ok[name] != 0
            ratio = grads_np[name][mask] / grads_ok[name][mask]
            out.append(f"| {name} | {int(mask.sum())} / {mask.size} | "
                       f"{ratio.min():.12f} | {ratio.max():.12f} |")
        out.append("")

    out += ["## Підсумок", "",
            f"- Звірка з PyTorch: {'усі перевірки пройдено' if all_torch_ok else 'є непройдені перевірки'}",
            f"- Чисельна перевірка: {'усі перевірки пройдено' if all_num_ok else 'є непройдені перевірки'}"]
    if args.buggy:
        out.append("- Для режиму --buggy непройдені перевірки градієнтів - очікуваний результат "
                   "(помилку виявлено).")

    text = "\n".join(out) + "\n"
    print(text)
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / ("buggy.md" if args.buggy else "correct.md")
    path.write_text(text, encoding="utf-8")
    print(f"Збережено: {path.relative_to(Path(__file__).resolve().parent)}")


if __name__ == "__main__":
    main()
