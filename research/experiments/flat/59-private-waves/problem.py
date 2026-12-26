import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from physics import D_R2


def target(axes, T=80):
    s, v, u = np.ix_(*[x + 0.5 for x in axes])
    x, y = s * v, s * (1 - v)
    L = np.log1p(T)
    t = np.expm1(L * u)
    q = t / (1 + t)
    d, r2 = D_R2(x, y)
    f = L * s * q * np.exp(-t * d - q * r2)
    return np.stack([f * a * b for a in (1, q) for b in (1, y, x, x * y)], axis=-1)
