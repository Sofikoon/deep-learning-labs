"""Чисельна перевірка окремих градієнтів центральною різницею."""

from model_np import forward

EPS = 1e-6
CHECKS = [("W1", (0, 0)), ("b1", (0,)), ("W2", (0, 0)), ("b2", (0,))]


def numerical_grad(params: dict, X, y, name: str, idx: tuple, eps: float = EPS) -> float:
    """g_num = (L(theta + eps) - L(theta - eps)) / (2 eps) для одного елемента.

    Змінюється лише вибраний елемент; після обчислення його початкове
    значення відновлюється (навіть якщо станеться виняток).
    """
    theta = params[name]
    old = theta[idx]
    try:
        theta[idx] = old + eps
        loss_plus, _ = forward(params, X, y)
        theta[idx] = old - eps
        loss_minus, _ = forward(params, X, y)
    finally:
        theta[idx] = old
    return (loss_plus - loss_minus) / (2 * eps)
