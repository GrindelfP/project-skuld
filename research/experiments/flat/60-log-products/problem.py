import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from physics import D_R2


def oracle(pts, T):
    s, v, u = ((pts + 1) / 2).T
    x, y = s * v, s * ((1 - pts[:, 1]) / 2)
    L = np.log1p(T)
    t = np.expm1(L * u)
    q = t / (1 + t)
    d, r = D_R2(x, y)
    base = L * s * q * np.exp(-t * d - q * r)
    return np.stack([base * i * j for i in (1, q) for j in (1, y, x, x * y)], 1)


def samples(rng, n):
    x = np.sin(np.pi * rng.uniform(-0.5, 0.5, (n, 3)))
    idx = rng.random((n, 3)) < 0.045
    x[idx] = np.sign(x[idx]) * (1 - 10 ** rng.uniform(-11, -4, idx.sum()))
    return np.clip(x, -1 + 1e-12, 1 - 1e-12)
