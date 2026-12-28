"""Pointwise differential constraints for the finite-cutoff problem."""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from physics import M1, M2, M3, P1P1, P2P2, PP

if M1 != M2 or M2 != M3 or P1P1 != P2P2:
    raise ValueError("The reduction requires equal masses and external virtualities.")

MU, B, A = M1**2, -P1P1, P1P1 - PP / 4
ETA = B / (4 * A)
OUT = 15
# States E0 E2 C0 C1 C2 H00 H10 H20 H02 U1 U2 U4 U5 U6 U8
SCALE = np.array([1, 0.3, 1, 0.5, 0.3, 0.5, 0.3, 0.25, 0.1, 1, 0.3, 0.09, 1, 0.3, 0.09])


def system(x, T):
    """Return lhs R*V + D*V_x + F of simultaneous scaled equations."""
    n = len(x)
    # Linear in the fourth root of 1+t.
    v = (np.power(1 + T, 0.25) - 1) / 2
    z = 1 + v * (1 + x)
    u = 4 * np.log(z)
    tx = z / (4 * v)
    t = np.expm1(u)
    q = t / (1 + t)
    h = q * t
    g = 1 - q / 2
    P = np.exp(-MU * t + B * q)
    Q = np.exp(-MU * t)
    R = np.zeros((n, OUT, OUT))
    F = np.zeros((n, OUT))
    for i, j in enumerate((0, 2)):
        R[:, i, i] = (1 + j) * g
        F[:, i] = -g * np.exp(-(A + B) * h)
    for i in range(3):
        k = 2 + i
        R[:, k, k] = (MU - B / 4) * t + (1 + i) * g
        R[:, k, k - 1] = -i / 4
        F[:, k] = -(g - 0.25) * P - (i == 0) * Q / 4
    for k, (i, j) in enumerate(((0, 0), (1, 0), (2, 0), (0, 2)), 5):
        R[:, k, k] = (MU + B * ETA) * t + (2 + i + j) * g
        R[:, k, j // 2] = (-g - ETA) * np.exp((B - MU) * t + A * h)
        R[:, k, 2 + i + j] = ETA
        R[:, k, k - 1] += i * ETA
    for m in (1, 2):
        k = 9 + (m - 1) * 3
        R[:, k, 5] = -(q**m)
        R[:, k + 1, 6] = -(q**m) / 2
        R[:, k + 2, 7] = -(q**m) / 4
        R[:, k + 2, 8] = q**m / 4
    D = np.broadcast_to(tx[:, None], (n, OUT)).copy()
    D[:, :9] *= q[:, None]
    return R * (SCALE[None, :] / SCALE[:, None]), D, F / SCALE


def readout(endpoints):
    changes = ((endpoints[1] - endpoints[0]) * SCALE)[9:]
    return changes[[0, 1, 1, 2, 3, 4, 4, 5]]
