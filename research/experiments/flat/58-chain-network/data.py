"""Only this adapter knows the physical integrands."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from physics import D_R2


def batch(axes, cutoff):
    s, v, u = np.ix_(*axes)
    x, y = s * v, s * (1 - v)
    L = np.log1p(cutoff)
    t = np.expm1(L * u)
    q = t / (1 + t)
    d, r2 = D_R2(x, y)
    base = L * s * q * np.exp(-t * d - q * r2)
    return np.stack([base * a * b for a in (1, q) for b in (1, y, x, x * y)], axis=-1)


def challenge(axes):
    x, y, z = np.ix_(*axes)
    return np.stack(
        [(1 + a * x + b * y + c * z) ** (-4) for a, b, c in slopes()], axis=-1
    )


def slopes():
    return np.random.default_rng(4431).uniform(0.25, 2.5, (8, 3))
