"""Еталонна реалізація в PyTorch (autograd) для звірки з NumPy.

torch.nn.Linear зберігає ваги у формі (out, in), а NumPy-мережа - у формі
(in, out), тому ваги копіюються транспонованими, а градієнти за вагами
транспонуються назад.
"""

import numpy as np
import torch


def build_net(params: dict) -> torch.nn.Sequential:
    """Еквівалентна мережа у float64 з параметрами, скопійованими з NumPy."""
    net = torch.nn.Sequential(
        torch.nn.Linear(4, 8),
        torch.nn.ReLU(),
        torch.nn.Linear(8, 3),
    ).double()
    with torch.no_grad():
        net[0].weight.copy_(torch.from_numpy(params["W1"].T.copy()))
        net[0].bias.copy_(torch.from_numpy(params["b1"].copy()))
        net[2].weight.copy_(torch.from_numpy(params["W2"].T.copy()))
        net[2].bias.copy_(torch.from_numpy(params["b2"].copy()))
    return net


def torch_reference(params: dict, X: np.ndarray, y: np.ndarray):
    """Повертає (втрата, градієнти) у формах NumPy-мережі."""
    net = build_net(params)
    logits = net(torch.from_numpy(X))
    # cross_entropy приймає логіти; reduction='mean' (усереднення за об'єктами)
    loss = torch.nn.functional.cross_entropy(logits, torch.from_numpy(y).long())
    loss.backward()
    grads = {
        "W1": net[0].weight.grad.numpy().T.copy(),
        "b1": net[0].bias.grad.numpy().copy(),
        "W2": net[2].weight.grad.numpy().T.copy(),
        "b2": net[2].bias.grad.numpy().copy(),
    }
    return loss.item(), grads
