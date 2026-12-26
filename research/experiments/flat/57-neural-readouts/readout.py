"""Evaluate the learned two-neuron exponential by analytic moment recurrences."""

from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal as D, getcontext
from math import factorial
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from utils.paths import get_mirror_path

ORDER = 92


def spatial(params, scale):
    k, w, v, b, h, r = params
    factor = scale * k / (1 + (2 * r).exp()).sqrt()
    A, B, C, H = [factor * z for z in [w * w, 2 * w * b, b * b + h, -v * v]]
    # Max over the triangle occurs at d=0 or |d|=s for fixed s.
    bound = D(0)
    for a in (A, A + H):
        points = [0, 1]
        if a and 0 < -B / (2 * a) < 1:
            points.append(-B / (2 * a))
        bound = max(bound, *(abs(a * s * s + B * s + C) for s in points))
    return (A + B + C, B, C, H, r), bound * abs(r.exp() - 1)


def time_table(L, r, h):
    # Pure exponential moments followed by finite binomial identities.
    def primitive(z):
        return (z.exp() - 1) / z if z else D(1)

    table = []
    for j in range(ORDER + 1):
        row = []
        for k in range(ORDER + 1 - j):
            z = j * r + k * h
            a, b, c = (primitive(z - i * L) for i in range(3))
            row.append((L * (a - b), L * (a - 2 * b + c)))
        table.append(row)
    for axis in [0, 1]:
        for n in range(ORDER):
            for i in range(ORDER - n):
                j, k = (n, i) if axis == 0 else (i, n)
                for power in range(ORDER - j - k, 0, -1):
                    a, b = (j + power, k) if axis == 0 else (j, k + power)
                    x, y = table[a][b]
                    u, v = table[a - (axis == 0)][b - (axis == 1)]
                    table[a][b] = (x - u, y - v)
    return table


def integrate(record, precision=110):
    getcontext().prec = precision
    p = list(map(D, record["params"]))
    (U, B, C, H, r), m = spatial(p[:6], record["scale"])
    (V, E, F, G, h), n = spatial(p[6:], record["scale"])
    bound = (m + n).exp() * (m + n) ** (ORDER + 1) / factorial(ORDER + 1)
    if bound > D("1e-37"):
        raise ArithmeticError(bound)
    L = D(1 + record["cutoff"]).ln()
    times = time_table(L, r, h)
    sums = [D(0)] * 8
    previous = {}
    for degree in range(ORDER + 1):
        current = {}
        for j in range(degree + 1):
            k = degree - j
            left = previous.get(j - 1)
            right = previous.get(j)
            # Boundary integrals on s=1, with d^0 or d^2.
            end = (U + H) ** j * (V + G) ** k
            edge = []
            for a in (0, 2):
                val = end
                if j:
                    val += 2 * j * U * left[0][a // 2]
                if k:
                    val += 2 * k * V * right[0][a // 2]
                edge.append(val / (2 * degree + a + 1))
            # Radial Euler identity on the physical simplex, also weighted by xy.
            parts = [edge]
            for index, e in enumerate([edge[0], (edge[0] - edge[1]) / 4], 1):
                col = []
                for power in range(ORDER - degree + 3 - index):
                    val = e
                    if j:
                        a = left[index]
                        val += j * (B * a[power + 1] + 2 * C * a[power])
                    if k:
                        a = right[index]
                        val += k * (E * a[power + 1] + 2 * F * a[power])
                    col.append(val / (2 * degree + 2 * index + power))
                parts.append(col)
            current[j] = parts
            for offset, time in zip([0, 4], times[j][k]):
                weight = time / (factorial(j) * factorial(k))
                for a, value in enumerate(
                    [parts[1][0], parts[1][1] / 2, parts[1][1] / 2, parts[2][0]]
                ):
                    sums[offset + a] += weight * value
        previous = current
        if degree == ORDER - 8:
            coarse = sums.copy()
    change = max(abs(a / b - 1) for a, b in zip(coarse, sums))
    print(record["cutoff"], record["seed"], record["mode"], float(change), flush=True)
    return {
        **{k: record[k] for k in ["method", "cutoff", "seed", "mode"]},
        "values": [str(x) for x in sums],
        "change": str(change),
        "exp_tail": str(bound),
    }


if __name__ == "__main__":
    out = get_mirror_path(__file__, "results")
    runs = [
        r for f in sorted(out.glob("ridge-*-*.json")) for r in json.loads(f.read_text())
    ]
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(integrate, runs))
    (out / "ridge-predictions.json").write_text(json.dumps(results, indent=2))
