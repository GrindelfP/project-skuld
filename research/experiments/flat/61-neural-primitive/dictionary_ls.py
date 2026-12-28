"""External classical control using the complete initial damped-sine dictionary.

The original frequencies, phases and envelope slopes stay fixed. All field
coefficients are independent. No learned parameters or reference values enter.
"""

import numpy as np
from scipy.linalg import lstsq, qr

from dynamics import OUT, readout


def dictionary(x, W):
    """A constant followed by the initial functions and their x derivatives."""
    w, b, c = W
    t = x[:, None] * w + b
    envelope = np.exp(x[:, None] * c - np.abs(c))
    h = envelope * np.sin(t)
    dh = c * h + w * envelope * np.cos(t)
    return np.column_stack((np.ones(len(x)), h)), np.column_stack(
        (np.zeros(len(x)), dh)
    )


def solve(x, s, W):
    """Fit RY + DY' + F jointly on the entire pool by pivoted QR."""
    x = np.asarray(x, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    R, D, F = s
    phi, dphi = dictionary(x, W)
    # Keep the constant explicitly. Remove its direction for rank detection
    # only. Pivot selection is independent of the differential system.
    stacked = np.vstack((phi[:, 1:] - phi[:, 1:].mean(axis=0), dphi[:, 1:]))
    _, triangular, order = qr(stacked, mode="economic", pivoting=True)
    rtol = np.finfo(np.float64).eps * max(stacked.shape)
    diagonal = np.abs(triangular.diagonal())
    threshold = rtol * diagonal[0]
    retained = int(np.count_nonzero(diagonal > threshold))
    indices = np.r_[0, 1 + order[:retained]]
    # Solve with the selected raw functions. Additive constants of the six
    # primitive fields affect neither the residual nor the endpoint difference.
    phi, dphi = phi[:, indices], dphi[:, indices]
    primitive = 9
    if np.any(R[:, :, primitive:]):
        raise ValueError("Only derivatives of the primitive fields are expected")
    columns = len(indices) * OUT - (OUT - primitive)
    design = np.zeros((len(x), OUT, columns))
    active = np.ones((OUT, len(indices)), dtype=bool)
    active[primitive:, 0] = False
    start = 0
    for j in range(OUT):
        offset = int(j >= primitive)
        stop = start + len(indices) - offset
        for i in np.flatnonzero(np.any(R[:, :, j], axis=0)):
            design[:, i, start:stop] = R[:, i, j, None] * phi[:, offset:]
        design[:, j, start:stop] += D[:, j, None] * dphi[:, offset:]
        start = stop

    cond = np.finfo(np.float64).eps * max(F.size, columns)
    solution, _, rank, _ = lstsq(
        design.reshape(-1, columns), -F.ravel(), cond=cond, lapack_driver="gelsy"
    )
    coeff = np.zeros_like(active, dtype=np.float64)
    coeff[active] = solution
    y, dy = phi @ coeff.T, dphi @ coeff.T
    r = (R @ y[..., None])[..., 0] + D * dy + F
    ends, _ = dictionary(np.array([-1.0, 1.0]), W)
    values = readout(ends[:, indices] @ coeff.T)
    stats = {
        "initial_columns": int(W.shape[1] + 1),
        "dictionary_rank": int(len(indices)),
        "qr_rtol": float(rtol),
        "qr_threshold": float(threshold),
        "lstsq_cond": float(cond),
        "rows": int(F.size),
        "columns": int(columns),
        "rank": int(rank),
        "rms": float(np.sqrt(np.mean(r * r))),
        "max_abs": float(np.max(np.abs(r))),
    }
    return values, stats
