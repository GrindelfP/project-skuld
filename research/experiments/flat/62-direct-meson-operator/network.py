"""Direct multi-output MLP and its parameter Jacobian. No training data at inference."""

import numpy as np


def initialize(seed, widths, scale):
    rng = np.random.default_rng(seed)
    return [
        rng.standard_normal((a + 1, b)) * s / np.sqrt(a)
        for a, b, s in zip(widths[:-1], widths[1:], scale, strict=True)
    ]


def activation(z, name):
    if name == "sin":
        return np.sin(z), np.cos(z)
    if name == "tanh":
        a = np.tanh(z)
        return a, 1.0 - a * a
    if name == "sinh":
        return np.sinh(z), np.cosh(z)
    if name == "identity":
        return z, np.ones_like(z)
    raise ValueError(name)


def augment(x):
    return np.column_stack((x, np.ones(len(x))))


def forward(x, weights, names, jacobian=False, features=False):
    """Each matrix has a bias in its last row. Entries of J follow C order."""
    states, slopes = [], []
    h = x
    for w, name in zip(weights, (*names, "identity"), strict=True):
        states.append(augment(h))
        h, slope = activation(states[-1] @ w, name)
        slopes.append(slope)
    if features:
        return h, states
    if not jacobian:
        return h
    n, c = h.shape
    delta = np.broadcast_to(np.eye(c), (n, c, c))
    blocks = []
    for k in reversed(range(len(weights))):
        if k < len(weights) - 1:
            delta = (delta @ weights[k + 1][:-1].T) * slopes[k][:, None, :]
        block = states[k][:, None, :, None] * delta[:, :, None, :]
        blocks.append(block.reshape(n, c, -1))
    return h, np.concatenate(blocks[::-1], axis=-1)
