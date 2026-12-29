"""Direct neural operator. Inference needs NumPy, two graph parameters and the weights."""

from pathlib import Path
import numpy as np
from cases import SCALE, EXPAND, encode
from network import forward, initialize

SPECS = (
    ((2, 5, 12, 6), ("sin", "sinh"), (0.24, 1.0, 1.0), 1.0),
    ((2, 7, 31, 6), ("sin", "sin"), (0.24, 1.0, 0.003), 6e-6),
)


def start(seed, broad=False):
    branches = []
    for k, (widths, names, scales, factor) in enumerate(SPECS):
        if broad:
            scales = ((0.32, 0.66)[k], *scales[1:])
        branches.append((initialize(100 * seed + k, widths, scales), names, factor))
    return branches


def evaluate(x, branches, jacobian=False):
    out = np.zeros((len(x), 6))
    blocks = []
    for weights, names, factor in branches:
        if jacobian:
            f, j = forward(x, weights, names, True)
            blocks.append(j.reshape(f.size, -1) * factor)
        else:
            f = forward(x, weights, names)
        out += f * factor
    return (out, np.column_stack(blocks)) if jacobian else out


def matrices(branches):
    return [w for weights, _, _ in branches for w in weights]


def load(path: Path):
    with np.load(path, allow_pickle=False) as data:
        return [
            ([data[f"w{i}_{j}"] for j in range(len(widths) - 1)], names, factor)
            for i, (widths, names, _, factor) in enumerate(SPECS)
        ]


def predict(parameters, branches):
    """Input pairs (common mass, -PP). All eight outputs on 0 <= t <= 80."""
    x = encode(np.atleast_2d(parameters))
    if x.shape[1] != 2 or not np.all(np.abs(x) <= 1 + 1e-14):
        raise ValueError("Expected in-domain pairs of mass and -PP")
    return (evaluate(x, branches) * SCALE)[:, EXPAND]
