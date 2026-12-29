"""Gauss–Legendre labels for independent training and validation tasks only."""

import numpy as np
from numpy.polynomial.legendre import leggauss

from cases import UNIQUE, splits


# Physical powers (a, b, m, n), in the order selected by cases.UNIQUE.
_CHANNELS = (
    (0, 0, 1, 2),
    (0, 1, 1, 2),
    (1, 1, 1, 2),
    (0, 0, 2, 3),
    (0, 1, 2, 3),
    (1, 1, 2, 3),
)


def labels(split, order=40) -> np.ndarray:
    """Return float64 physical integrals for train or validation, shape (N, 6)."""
    if split not in ("train", "validation"):
        raise ValueError("Labels are available only for train and validation")
    if not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("order must be a positive integer")
    assert list(UNIQUE) == [0, 1, 3, 4, 5, 7]
    params = np.asarray(splits()[split], dtype=np.float64)
    x, w = leggauss(order)
    x, w = (x + 1.0) / 2.0, w / 2.0

    # alpha1=s, alpha2=(1-s)z, alpha3=(1-s)(1-z).
    s, z = np.meshgrid(x, x, indexing="ij")
    a1, a2, a3 = s.ravel(), ((1.0 - s) * z).ravel(), ((1.0 - s) * (1.0 - z)).ravel()
    wa = (w[:, None] * w[None, :] * (1.0 - s)).ravel()
    h = 0.14**2
    # log(1+t) is integrated over [0, log(81)].
    length = np.log1p(80.0)
    t = np.expm1(length * x)
    wt = w * length * (1.0 + t)
    powers = np.stack(
        [
            (a1**a * a2**b * wa)[:, None] * (t**m / (1.0 + t) ** n * wt)[None, :]
            for a, b, m, n in _CHANNELS
        ]
    )

    result = np.empty((len(params), 6), dtype=np.float64)
    for i, (mass, q) in enumerate(params):
        # PP=-q, P1P1=P2P2=-h, and all three masses are equal.
        d = mass**2 - q * a1 * a2 - h * a3 * (a1 + a2)
        r2 = -h * (a1**2 + a2**2) + (q - 2.0 * h) * a1 * a2
        kernel = np.exp(-d[:, None] * t - r2[:, None] * (t / (1.0 + t)))
        result[i] = np.einsum("cij,ij->c", powers, kernel, optimize=False)
    return result
