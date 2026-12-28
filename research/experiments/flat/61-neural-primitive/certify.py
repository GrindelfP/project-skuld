"""External validated reference. Interval arithmetic with integer endpoints.
Run only after predictions are sealed. See certification.md for error bounds.
"""

from fractions import Fraction
import hashlib
import json
from math import factorial
from pathlib import Path
import sys

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from physics import M1, M2, M3, PP, P1P1, P2P2, PARAM_SETS
from utils.paths import get_mirror_path

N = 48
BITS = 224
S = 1 << BITS
ONE = (S, S)
ZERO = (0, 0)


def exact(x):
    f = Fraction(x) * S
    assert f.denominator == 1
    return (int(f), int(f))


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def sub(a, b):
    return a[0] - b[1], a[1] - b[0]


def mul(a, b):
    x, y = a
    z, w = b
    terms = x * z, x * w, y * z, y * w
    return min(terms) >> BITS, -((-max(terms)) >> BITS)


def divide(a, k):
    assert k > 0
    return a[0] // k, -((-a[1]) // k)


def recip(a):
    assert a[0] > 0
    return S * S // a[1], -((-S * S) // a[0])


def legendre(x):
    # Exact rational signs at bracket endpoints.
    a, b = Fraction(1), Fraction(x, S)
    for k in range(2, N + 1):
        a, b = b, ((2 * k - 1) * Fraction(x, S) * b - (k - 1) * a) / k
    return b


def rule():
    # mpmath is only a source of guesses. Prove there are N disjoint roots.
    nodes, _ = mp.gauss_quadrature(N, "legendre")
    out = []
    last = -S
    for guess in nodes:
        i = int(guess * S)
        x = i - 2, i + 2
        assert last < x[0] < x[1] < S and legendre(x[0]) * legendre(x[1]) < 0
        last = x[1]
        a, b = ONE, x
        for k in range(2, N):
            a, b = (
                b,
                divide(sub(mul(exact(2 * k - 1), mul(x, b)), mul(exact(k - 1), a)), k),
            )
        # Weight on [0,1] at a root of P_N.
        w = mul(sub(ONE, mul(x, x)), recip(mul(exact(N * N), mul(b, b))))
        assert w[0] > 0
        out.append((divide(add(ONE, x), 2), w))
    assert len(out) == N
    return out


DENOMS = tuple(32 * k * S for k in range(24, 0, -1))
REMAINDER = 2 * S // (4**25 * factorial(25)) + 1


def scalar_exp(x):
    z = abs(x)
    assert z <= 8 * S
    # Downward Horner for exp(|x|/32). Rounding loss < 2 final units.
    lo = S
    for d in DENOMS:
        lo = S + (z * lo) // d
    hi = lo + 2 + REMAINDER
    for _ in range(5):
        lo, hi = (lo * lo) >> BITS, -((-hi * hi) >> BITS)
    return (lo, hi) if x >= 0 else recip((lo, hi))


def enclose():
    assert M1 == M2 == M3 == 0.3 and PP == -(0.70**2) and P1P1 == P2P2 == -(0.14**2)
    assert PARAM_SETS == [
        (a, b, m, m + 1) for m in (1, 2) for a in (0, 1) for b in (0, 1)
    ]
    nodes = rule()
    time = []
    for lo, hi in [(0, 1), (1, 4), (4, 16), (16, 40), (40, 80), (40, 76.5)]:
        panel = []
        for u, w in nodes:
            t = add(exact(lo), mul(exact(hi - lo), u))
            inv = recip(add(ONE, t))
            q = mul(t, inv)
            weight = mul(mul(w, exact(hi - lo)), mul(q, inv))
            panel.append((t, q, weight, mul(weight, q)))
        time.append(panel)
    totals = {T: [ZERO] * 8 for T in (80.0, 76.5)}
    pp, p, mu, c = map(exact, (PP, P1P1, M1**2, PP - P1P1 - P2P2))
    for x, wx in nodes:
        for v, wv in nodes:
            y = mul(sub(ONE, x), v)
            area = mul(mul(wx, wv), sub(ONE, x))
            xy = mul(x, y)
            D = add(mu, add(mul(xy, pp), mul(mul(p, add(x, y)), sub(sub(ONE, x), y))))
            R = sub(mul(p, add(mul(x, x), mul(y, y))), mul(c, xy))
            common = [ZERO, ZERO]
            for j, panel in enumerate(time):
                m1, m2 = common
                for t, q, w1, w2 in panel:
                    a, b = sub(ZERO, add(mul(t, D), mul(q, R)))
                    exp = scalar_exp(a)[0], scalar_exp(b)[1]
                    m1 = add(m1, mul(exp, w1))
                    m2 = add(m2, mul(exp, w2))
                if j < 4:
                    common = [m1, m2]
                else:
                    row = totals[80.0 if j == 4 else 76.5]
                    for k, m in enumerate((m1, m2)):
                        for i, f in enumerate((ONE, y, x, xy)):
                            idx = 4 * k + i
                            row[idx] = add(row[idx], mul(mul(area, f), m))
    # The total truncation allowance includes both time and space.
    pad = S // 10**22 + 1
    return {T: [(a - pad, b + pad) for a, b in row] for T, row in totals.items()}


def decimal_shift():
    """Uniform bound on |log(K_binary/K_decimal)| from coefficient rounding."""
    binary = (M1**2, PP, P1P1, PP - P1P1 - P2P2)
    decimal = ("0.09", "-0.49", "-0.0196", "-0.4508")
    mu, pp, p, c = (
        abs(Fraction(x) - Fraction(y)) for x, y in zip(binary, decimal, strict=True)
    )
    return 80 * (mu + pp / 4 + p / 4) + p + c / 4


def main():
    if not __debug__:
        raise RuntimeError("Assertion checks must be enabled")
    out = get_mirror_path(__file__, "results")
    blob = (out / "predictions.json").read_bytes()
    rows = json.loads(blob)
    assert len(rows) == 72
    assert len({(r["T"], r["seed"], r["mode"]) for r in rows}) == len(rows)
    eta = decimal_shift()
    assert 0 <= eta < Fraction(1634, 10**18)
    with mp.workdps(95):
        bounds = enclose()
    records = []
    for row in rows:
        if row["mode"] != "full":
            continue
        errors = []
        decimal_errors = []
        for val, (a, b) in zip(row["values"], bounds[row["T"]], strict=True):
            assert 0 < a <= b and (b - a) * 10**21 < S
            v = Fraction(val) * S
            error = max(abs(v - a), abs(v - b)) / a
            errors.append(-((-error.numerator * 10**24) // error.denominator))
            decimal_error = (1 + error) / (1 - eta) - 1
            decimal_errors.append(
                -((-decimal_error.numerator * 10**24) // decimal_error.denominator)
            )
        records.append(
            dict(
                T=row["T"],
                seed=row["seed"],
                upper_in_units_of_1e_24=errors,
                decimal_upper_in_units_of_1e_24=decimal_errors,
            )
        )
    assert len(records) == 12
    report = dict(
        sha256=hashlib.sha256(blob).hexdigest(),
        denominator=S,
        numerators=bounds,
        full=records,
    )
    (out / "enclosures.json").write_text(json.dumps(report, indent=1) + "\n")
    for T in bounds:
        worst = max(max(r["upper_in_units_of_1e_24"]) for r in records if r["T"] == T)
        decimal_worst = max(
            max(r["decimal_upper_in_units_of_1e_24"]) for r in records if r["T"] == T
        )
        print(T, "worst full relative error at most", worst, "* 1e-24")
        print(T, "bound for exact decimal parameters", decimal_worst, "* 1e-24")


if __name__ == "__main__":
    main()
