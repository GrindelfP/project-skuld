"""Analytic readout only. No function samples are used."""

import ctypes as ct
from math import exp
import numpy as np
from scipy.special import betaln
from network import K, G, D, A, B, C


def coefficients(p, exact=False):
    # Form ordinary coefficients first in extended arithmetic, without fitting.
    import mpmath as mp

    with mp.workdps(52):
        out = np.full((5, 5, D + 1), mp.mpf(0), dtype=object)
        weights = np.array([mp.mpf(x) for x in p], object)
        for j in range(K):
            spat = np.full((5, 5), mp.mpf(0), dtype=object)
            for i, edges in enumerate(weights[7:A].reshape(K, G, 4, 3)[j]):
                T = np.zeros((5, 5), dtype=object)
                T[0, 0] = weights[A + j * G + i]
                for a, b, c in edges:
                    U = T * c
                    U[1:] += T[:-1] * a
                    U[:, 1:] += T[:, :-1] * b
                    T = U
                spat += T
            H = np.zeros(D + 1, dtype=object)
            H[0] = weights[B + j]
            for a, b, c in weights[C:].reshape(D, K, 3)[:, j]:
                U = H * b
                U[1:] += a * H[:-1]
                U[0] += c
                H = U
            out += spat[:, :, None] * H
        out[0, 0, 0] += weights[0]
        # x T_j=(T_{j+1}+T_{|j-1|})/2. Pure algebra, no projection.
        for axis, N in enumerate(out.shape):
            M = np.zeros((N, N), dtype=object)
            M[0, 0] = mp.mpf(1)
            for j in range(1, N):
                M[1:, j] += M[:-1, j - 1] * mp.mpf(".5")
                M[:-1, j] += M[1:, j - 1] * mp.mpf(".5")
                M[1, j] += M[0, j - 1] * mp.mpf(".5")
            out = np.moveaxis(np.tensordot(M, out, axes=(1, axis)), 0, axis)
    return out if exact else out.astype(float)


def moments(p, q, n):
    a = p + q + 2
    b = p - q
    m = np.ones(n)
    m[1] = b / a
    for j in range(1, n - 1):
        m[j + 1] = (2 * b * m[j] + (j - a) * m[j - 1]) / (j + a)
    return m


def integrate(coeff, p, lib, threshold=1e-20):
    limit = 640
    weights = np.array([moments(a, b, limit) for a, b in zip(p[1:4], p[4:7])])
    prefactor = exp(
        coeff[0, 0, 0] + sum(betaln(a + 1, b + 1) for a, b in zip(p[1:4], p[4:7]))
    )
    pol = np.ascontiguousarray(coeff.copy())
    pol[0, 0, 0] = 0
    stats = np.zeros(4)
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.series.argtypes = [arr, arr, ct.c_int, ct.c_int, ct.c_double, arr]
    status = lib.series(pol, weights, limit, 160, threshold, stats)
    if status:
        raise ArithmeticError(status)
    return prefactor * stats[0], stats
