"""Завантаження Iris, стратифікований поділ 70/30 і стандартизація ознак."""

import numpy as np
from sklearn.datasets import load_iris

N_TRAIN_PER_CLASS = 35  # 35 у train і 15 у test для кожного з 3 класів


def load_data(seed: int = 0):
    """Повертає (X_train, y_train, X_test, y_test); ознаки у float64.

    Поділ: один генератор np.random.default_rng(seed); класи перебираються
    в порядку 0, 1, 2, індекси кожного класу перемішуються, перші 35 ідуть
    у навчальну вибірку, решта 15 у тестову.

    Стандартизація: середнє та стандартне відхилення (ddof=0) обчислюються
    лише на навчальній вибірці й ті самі статистики застосовуються до тестової.
    """
    X, y = load_iris(return_X_y=True)
    X = X.astype(np.float64)

    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for c in (0, 1, 2):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        train_idx.append(idx[:N_TRAIN_PER_CLASS])
        test_idx.append(idx[N_TRAIN_PER_CLASS:])
    train_idx = np.concatenate(train_idx)
    test_idx = np.concatenate(test_idx)

    mean = X[train_idx].mean(axis=0)
    std = X[train_idx].std(axis=0, ddof=0)

    X_train = (X[train_idx] - mean) / std
    X_test = (X[test_idx] - mean) / std
    return X_train, y[train_idx], X_test, y[test_idx]
