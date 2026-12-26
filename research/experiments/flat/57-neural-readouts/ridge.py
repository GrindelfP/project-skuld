"""Fit two exchange-symmetric product neurons. No integral labels or readout here."""

import json
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from physics import D_R2, T_MAX
from utils.paths import get_mirror_path

SEEDS = range(11, 89, 11)


def samples(rng, extent, scale, count):
    rows = []
    for x, v, u in rng.random((count, 3)):
        x, v, u = map(mp.mpf, (x, v, u))
        y = (1 - x) * v
        t = mp.expm1(extent * u)
        d, r2 = D_R2(x, y)
        f = mp.exp(-t * d - t / (1 + t) * r2)
        rows.append([x + y, x - y, u, mp.log(f) / scale])
    return rows


def objective(p, rows, lib, frozen):
    s, d, u, target = rows
    prediction = 0
    jac = []
    for i in [0, 6]:
        k, w, v, b, h, r = p[i : i + 6]
        z = w * s + b
        spatial = z * z - (v * d) ** 2 + h
        den = lib.sqrt(1 + lib.exp(2 * r))
        time = lib.expm1(r * u) / den
        prediction += k * spatial * time
        jac.append(spatial * time)
        if not frozen:
            dr = u * lib.exp(r * u) / den - time * lib.exp(2 * r) / den**2
            jac.extend(
                [
                    2 * k * z * s * time,
                    -2 * k * v * d * d * time,
                    2 * k * z * time,
                    k * time,
                    k * spatial * dr,
                ]
            )
    e = prediction - target
    return e * e / 2, [e * j for j in jac]


def fit(start, rows, frozen):
    idx = [0, 6] if frozen else list(range(12))
    data = np.array(rows, dtype=float).T
    p = start.copy()
    history = []

    def loss(x):
        p[idx] = x
        f, g = objective(p, data, np, frozen)
        return f.mean(), np.mean(g, axis=1)

    def record(x):
        history.append(float(loss(x)[0]))

    record(p[idx])
    result = minimize(
        loss,
        p[idx],
        jac=True,
        method="BFGS",
        callback=record,
        options=dict(maxiter=1500, gtol=1e-20),
    )
    p[idx] = result.x
    return p, history, result.hess_inv


def refine(p, rows, frozen, inverse):
    # Continue inverse BFGS in high precision, with Armijo backtracking.
    idx = [0, 6] if frozen else list(range(12))
    params = list(map(mp.mpf, p))

    def loss(x):
        for i, value in zip(idx, x):
            params[i] = value
        total = mp.matrix(len(idx) + 1, 1)
        for row in rows:
            f, g = objective(params, row, mp, frozen)
            total += mp.matrix([f, *g])
        return total[0] / len(rows), total[1:, :] / len(rows)

    x = mp.matrix([params[i] for i in idx])
    H = mp.matrix((inverse + inverse.T) / 2)
    f, g = loss(x)
    history = [float(f)]
    for _ in range(90):
        if f < mp.mpf("1e-50") or mp.norm(g) < mp.mpf("1e-29"):
            break
        step = -H * g
        if mp.fdot(step, g) >= 0:
            H = mp.eye(len(idx))
            step = -g
        for _ in range(80):
            fn, gn = loss(x + step)
            if fn <= f + mp.mpf("0.0001") * mp.fdot(step, g):
                break
            step /= 2
        else:
            raise RuntimeError("line search failed")
        y = gn - g
        curvature = mp.fdot(step, y)
        if curvature > 0:
            V = mp.eye(len(idx)) - step * y.T / curvature
            H = V * H * V.T + step * step.T / curvature
        x, f, g = x + step, fn, gn
        history.append(float(f))
    return params, history


def train(seed, cutoff):
    rng = np.random.default_rng(seed)
    L = mp.log1p(cutoff)
    scale = mp.mpf(10)
    rows = samples(rng, L, scale, 64)
    check = samples(np.random.default_rng(seed + 1000), L, scale, 256)
    # Random starts. Select only by training loss, never by integral accuracy.
    attempts = []
    for _ in range(24):
        start = rng.uniform(0.3, 1.5, 12)
        start[[3, 9]] = rng.uniform(-0.2, 0.2, 2)
        start[[4, 10]] = rng.uniform(-1, 0.2, 2)
        start[[5, 11]] = rng.uniform(1, 7, 2) * [1, -1]
        pair = [fit(start, rows, frozen) for frozen in [False, True]]
        attempts.append([model[1][-1] for model in pair])
        if attempts[-1][0] < 1e-26:
            break
    for mode, (p, history, H) in zip(["full", "frozen"], pair):
        frozen = mode == "frozen"
        params, extra = refine(p, rows, frozen, H)
        err = max(
            mp.sqrt(2 * objective(params, row, mp, False)[0]) * scale for row in check
        )
        print(cutoff, seed, mode, len(history), len(extra), float(err), flush=True)
        yield dict(
            method="ridge",
            seed=seed,
            mode=mode,
            cutoff=cutoff,
            scale=int(scale),
            attempt_losses=attempts,
            start=start.tolist(),
            params=list(map(str, params)),
            history=history + extra,
            validation_max_log=float(err),
        )


if __name__ == "__main__":
    mp.mp.dps = 65
    out = get_mirror_path(__file__, "results")
    for cutoff in [int(T_MAX), 63]:
        for seed in SEEDS:
            (out / f"ridge-{cutoff}-{seed}.json").write_text(
                json.dumps(list(train(seed, cutoff)))
            )
