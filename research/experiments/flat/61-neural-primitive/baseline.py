"""External classical control. No part of the neural fit depends on this module."""

import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy.linalg import lstsq

from dynamics import OUT, readout


DEGREE = 64
FIRST_PRIMITIVE = 9


def fit(x, s, seed):
    """Joint unweighted least squares in independent polynomial coordinates."""
    R, D, F = s
    x = np.asarray(x, dtype=np.float64)
    phi = cheb.chebvander(x, DEGREE)
    dphi = phi[:, :-1] @ cheb.chebder(np.eye(DEGREE + 1))

    # The six primitives only occur differentiated. Set their arbitrary
    # constant Chebyshev coefficients to zero to remove the exact nullspace.
    if np.any(R[:, :, FIRST_PRIMITIVE:]):
        raise ValueError("Expected primitives to enter only through derivatives")
    active = np.ones((OUT, DEGREE + 1), dtype=bool)
    active[FIRST_PRIMITIVE:, 0] = False
    nfree = int(active.sum())
    design = np.zeros((len(x), OUT, nfree))
    start = 0
    for j in range(OUT):
        first = int(j >= FIRST_PRIMITIVE)
        stop = start + DEGREE + 1 - first
        for i in np.flatnonzero(np.any(R[:, :, j], axis=0)):
            design[:, i, start:stop] = R[:, i, j, None] * phi[:, first:]
        design[:, j, start:stop] += D[:, j, None] * dphi[:, first:]
        start = stop

    # Pivoted QR on the entire coupled problem, without normal equations.
    weights, _, rank, _ = lstsq(
        design.reshape(-1, nfree), -F.ravel(), lapack_driver="gelsy"
    )
    coef = np.zeros_like(active, dtype=np.float64)
    coef[active] = weights
    y = phi @ coef.T
    dy = dphi @ coef.T
    residual = (R @ y[..., None])[..., 0] + D * dy + F
    endpoints = cheb.chebvander([-1.0, 1.0], DEGREE) @ coef.T
    stats = {
        "seed": int(seed),
        "degree": DEGREE,
        "rows": int(F.size),
        "columns": nfree,
        "rank": int(rank),
        "rms": float(np.sqrt(np.mean(residual**2))),
        "max_abs": float(np.max(np.abs(residual))),
    }
    return readout(endpoints), stats


def head(x, s, p):
    """External control with the best linear output at the initial hidden state."""
    from network import residual

    q = p.copy()
    q[-1] = np.zeros_like(p[-1])
    r, J, _, _ = residual(x, q, s, "frozen", group=0)
    w = lstsq(J, -r, lapack_driver="gelsy")[0]
    q[-1] = w.reshape(q[-1].shape)
    return q
