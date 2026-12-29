"""External scoring only. No dependency on training, predictions or model code.

reference integrates the original physical kernel by three-dimensional
cubature. certified encloses the same integrals independently by exact
integer moment calculations and rigorous tail bounds. See certification.md.
"""

from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
from functools import cache
from math import factorial, log

import numpy as np

_P = 0.14**2
_J, _K = 88, 27
_S = 1 << 192


@cache
def _nodes(order):
    x, w = np.polynomial.legendre.leggauss(order)
    return (1 + x) / 2, w / 2


def reference(mass: float, q: float, order: int = 56) -> np.ndarray:
    """Gauss–Legendre check on the simplex and log(1+t), in physics.py order."""
    x, w = _nodes(order)
    a = x[:, None]
    b = (1 - a) * x[None, :]
    c = 1 - a - b
    d = -q * a * b - _P * (a * c + b * c) + (a + b + c) * float(mass) ** 2
    r2 = -_P * (a**2 + b**2) + (q - 2 * _P) * a * b
    t = np.expm1(log(81) * x[:, None, None])
    z = t / (1 + t)
    # dt/(1+t) = d log(1+t). Evaluate both symmetric channels separately.
    measure = log(81) * w[:, None, None] * (1 - a) * w[:, None] * w[None, :]
    density = measure * np.exp(-t * d - z * r2)
    return np.array(
        [np.sum(density * z**m * weight) for m in (1, 2) for weight in (1, b, a, a * b)]
    )


def _moments():
    """Fixed-point H[d,r] and a worst-case integer radius, scale S."""
    nd, nr = _J + _K + 1, _J + _K + 3
    h = np.empty((nd, nr), dtype=object)
    err = np.empty_like(h)
    n = _S.bit_length() // 2 + 2
    h[0, 0] = sum(4 * _S // (4**i * (2 * i + 1)) for i in range(n))
    err[0, 0] = n + 1
    for r in range(1, nr):
        h[0, r] = h[0, r - 1] - _S * 80**r // (81**r * r)
        err[0, r] = err[0, r - 1] + 1
    for d in range(1, nd):
        for r in range(nr):
            h[d, r] = (h[d, r - 1] if r else _S // d) - h[d - 1, r] // 80
            err[d, r] = (err[d, r - 1] if r else 1) + (err[d - 1, r] + 79) // 80 + 1
    return h, max(err.flat)


@cache
def _coefficients():
    """Coefficients shared by all external tasks. Object arrays hold Python ints."""
    h, eh = _moments()
    pairs = [
        (k + n, k, factorial(k) * factorial(n))
        for k in range(_K + 1)
        for n in range(_K + 1 - k)
    ]
    degree, negative, _ = np.array(pairs, dtype=object).T
    degree = degree.astype(int)
    negative = negative.astype(int)
    p, den = (80 * Fraction.from_float(_P)).as_integer_ratio()
    powers = [(p**d, den**d) for d in range(_K + 1)]
    coeff = []
    max_weight = 0
    for j in range(_J + 1):
        weights = []
        for a, b in ((0, 0), (0, 1), (1, 1)):
            num = _S * 4**j * factorial(j + a) * factorial(j + b)
            denom = factorial(2 * j + a + b + 1)
            row = []
            for d, k, fac in pairs:
                u, v = powers[d]
                w = num * u // (v * fac * denom * (2 * j + a + b + d + k + 2))
                row.append(-w if k % 2 else w)
            max_weight = max(max_weight, sum(map(abs, row)))
            weights.append(row)
        # Rows enumerate l = 0,...,J-j. Columns enumerate (k,n).
        idx = j + degree + np.arange(_J + 1 - j)[:, None]
        coeff.append(
            np.hstack(
                [
                    h[idx, j + negative + m] @ np.array(weights, dtype=object).T
                    for m in (1, 2)
                ]
            )
        )
    # Each spatial weight was rounded by < 1 unit. Every exact H is below 5.
    radius = len(pairs) * 5 * _S + max_weight * eh
    return np.vstack(coeff), radius


def _powers(x):
    """Floor of S*x**j/j! for an exact rational x."""
    num, den = x.as_integer_ratio()
    return np.array(
        [(_S * num**j) // (den**j * factorial(j)) for j in range(_J + 1)], dtype=object
    )


def _tail():
    a = Fraction(14 ** (_J + 1), factorial(_J + 1))
    b = Fraction(21, 50) ** (_K + 1) / factorial(_K + 1)
    return Fraction(5, 2) * 3**15 * (a + b + a * b)


def certified(mass: float, q: float) -> tuple[tuple[Decimal, ...], tuple[Decimal, ...]]:
    """Return eight lower and eight upper bounds, for binary64 mass**2, q, 0.14**2."""
    mu = Fraction.from_float(float(mass) ** 2)
    q = Fraction.from_float(float(q))
    if not (0 <= mu <= Fraction(7, 40) and 0 <= q <= Fraction(7, 10)):
        raise ValueError("outside certified parameter range")
    coeff, ec = _coefficients()
    x, y = _powers(20 * q), _powers(-80 * mu)
    j, total_degree = np.triu_indices(_J + 1)
    left, right = x[j], y[total_degree - j]
    total = (left * right) @ coeff
    ew = sum(abs(left) + abs(right) + 1)
    weight_bound = sum((abs(left) + 1) * (abs(right) + 1))
    radius = Fraction(ec * weight_bound + ew * abs(coeff).max(), _S**4) + _tail()
    center = [Fraction(total[i], _S**4) for i in (0, 1, 1, 2, 3, 4, 4, 5)]

    def endpoints(sign, rounding):
        with localcontext() as ctx:
            ctx.prec = 50
            ctx.rounding = rounding
            values = (v + sign * radius for v in center)
            return tuple(Decimal(v.numerator) / Decimal(v.denominator) for v in values)

    return endpoints(-1, ROUND_FLOOR), endpoints(1, ROUND_CEILING)
