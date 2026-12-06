"""Мережа X -> Linear(4, 8) -> ReLU -> Linear(8, 3) у NumPy з ручним backprop.

Автоматичне диференціювання тут не використовується.
Ваги зберігаються у формі (in, out): Z = X @ W + b.
"""

import numpy as np


def init_params(seed: int = 0) -> dict:
    """Початкові параметри. Новий default_rng(seed): спочатку W1, потім W2."""
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0.0, np.sqrt(2.0 / 4), size=(4, 8))         # He
    W2 = rng.normal(0.0, np.sqrt(2.0 / (8 + 3)), size=(8, 3))   # Xavier
    return {
        "W1": W1,
        "b1": np.zeros(8, dtype=np.float64),
        "W2": W2,
        "b2": np.zeros(3, dtype=np.float64),
    }


def log_softmax(Z: np.ndarray) -> np.ndarray:
    """Чисельно стабільний log-softmax по рядках (зсув на максимум рядка)."""
    S = Z - Z.max(axis=1, keepdims=True)
    return S - np.log(np.exp(S).sum(axis=1, keepdims=True))


def forward(params: dict, X: np.ndarray, y: np.ndarray):
    """Прямий прохід. Повертає (втрата, кеш проміжних значень для backward).

    Втрата: крос-ентропія, усереднена за об'єктами.
    """
    Z1 = X @ params["W1"] + params["b1"]   # (N, 8)
    H = np.maximum(Z1, 0.0)                # (N, 8)  ReLU
    Z2 = H @ params["W2"] + params["b2"]   # (N, 3)  логіти
    logp = log_softmax(Z2)                 # (N, 3)

    N = X.shape[0]
    loss = -logp[np.arange(N), y].mean()

    cache = {
        "X": X,                 # потрібен для dW1
        "Z1": Z1,               # маска Z1 > 0 потрібна для похідної ReLU
        "H": H,                 # потрібна для dW2
        "probs": np.exp(logp),  # softmax, потрібен для dZ2
        "y": y,                 # мітки, потрібні для dZ2
    }
    return loss, cache


def backward(params: dict, cache: dict, buggy: bool = False) -> dict:
    """Ручне обчислення градієнтів за W1, b1, W2, b2.

    buggy=True вмикає навмисну помилку (пункт 4 завдання): у градієнті за
    логітами прибрано ділення на кількість об'єктів N, функція втрат та сама.
    За замовчуванням працює правильна реалізація.
    """
    X, Z1, H, probs, y = (cache[k] for k in ("X", "Z1", "H", "probs", "y"))
    N = X.shape[0]

    # dL/dZ2 = (P - Y) / N, Y - one-hot мітки
    dZ2 = probs.copy()                     # (N, 3)
    dZ2[np.arange(N), y] -= 1.0
    if not buggy:
        dZ2 /= N

    dW2 = H.T @ dZ2                        # (8, 3)
    db2 = dZ2.sum(axis=0)                  # (3,)

    dH = dZ2 @ params["W2"].T              # (N, 8)
    dZ1 = dH * (Z1 > 0)                    # (N, 8), похідна ReLU у нулі = 0

    dW1 = X.T @ dZ1                        # (4, 8)
    db1 = dZ1.sum(axis=0)                  # (8,)

    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
