"""Retrospective controls for removing all learned hidden representations.

These are classical approximation algorithms. Their results are isolated from
the original solver. No trained parameters are loaded to fit either model.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy import linalg as la

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from utils.paths import get_mirror_path
from dynamics import OUT, readout, system
from network import STEPS
from run import setup, digest, LIMITS, SEEDS


def dictionary(x, W):
    """Values and first derivatives, with a constant column."""
    w, b, c = W
    phase = x[:, None] * w + b
    envelope = np.exp(x[:, None] * c - abs(c))
    values = envelope * np.sin(phase)
    slopes = c * values + w * envelope * np.cos(phase)
    return np.column_stack((values, np.ones(len(x)))), np.column_stack(
        (slopes, np.zeros(len(x)))
    )


def defect(h, dh, coef, s):
    R, D, F = s
    return ((R @ (h @ coef)[..., None])[..., 0] + D * (dh @ coef) + F).ravel()


def matrix(h, dh, R, D):
    basis = R[:, :, None, :] * h[:, None, :, None]
    basis += (D[..., None] * np.eye(OUT))[:, :, None, :] * dh[:, None, :, None]
    return basis.reshape(len(R) * OUT, -1)


def folded(p):
    # Matches the initial affine (plain) variant in exact arithmetic.
    return np.vstack([*p[1:-2:2], p[-2]]) @ p[-1]


def robust(x, s, p, batches, *, zero=False):
    W = np.hstack(p[:-2:2])
    h, dh = dictionary(x, W)
    coef = np.zeros((h.shape[1], OUT)) if zero else folded(p)
    start = 0
    history = []
    for g, steps in enumerate(STEPS):
        stop = start + p[2 * g].shape[1]
        active = np.r_[start:stop, len(coef) - 1]
        damping = 3.0e-3
        for _ in range(steps):
            idx = batches[len(history)]
            R, D, F = (arr[idx] for arr in s)
            H, dH = h[idx], dh[idx]
            r = defect(H, dH, coef, (R, D, F))
            rms = np.sqrt(np.mean(r * r))
            delta = 3 * rms

            def loss(e):
                z = e / delta
                return np.sum(z * z / (1 + np.sqrt(1 + z * z)))

            before = loss(r)
            weights = (1 + (r / delta) ** 2) ** (-0.25)
            J = matrix(H[:, active], dH[:, active], R, D)
            J *= weights[:, None]
            gram = J.T @ J
            g_rhs = -J.T @ (weights * r)
            diag = np.diag_indices(len(g_rhs))
            old = gram[diag].copy()
            accepted = False
            for _ in range(15):
                gram[diag] = old + damping
                try:
                    step = la.cho_solve(
                        la.cho_factor(gram, check_finite=False),
                        g_rhs,
                        check_finite=False,
                    )
                except la.LinAlgError:
                    damping *= 5
                    continue
                trial = coef.copy()
                trial[active] += step.reshape(-1, OUT)
                # Linear fields have no nonlinear Taylor correction.
                if loss(defect(H, dH, trial, (R, D, F))) < before:
                    coef = trial
                    accepted = True
                    break
                damping *= 5
            history.append([g, float(rms), damping, accepted])
            damping = max(1.0e-10, damping * 0.1) if accepted else 3.0e-3
        start = stop
    assert start == len(coef) - 1
    return (
        readout(h[[0, -1]] @ coef),
        coef,
        dict(history=history, rms=float(np.sqrt(np.mean(defect(h, dh, coef, s) ** 2)))),
    )


def fit(job):
    T, seed, mode = job
    x, p, batches = setup(seed)
    assert x[0] == -1.0 and x[-1] == 1.0
    s = system(x, T)
    W = np.hstack(p[:-2:2])
    if mode in ("coefficients", "zero"):
        values, coef, stats = robust(x, s, p, batches, zero=mode == "zero")
        grid = np.linspace(-1.0, 1.0, 2049)
        val = defect(*dictionary(grid, W), coef, system(grid, T))
        stats.update(check_rms=float(np.sqrt(np.mean(val * val))))
    elif mode == "dictionary_ls":
        from dictionary_ls import solve

        values, stats = solve(x, s, W)
    else:
        raise ValueError(mode)
    print(T, seed, mode, "done", flush=True)
    return dict(
        T=T,
        seed=seed,
        mode=mode,
        start=digest(p),
        points=digest([x, batches]),
        values=values.tolist(),
        stats=stats,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("coefficients", "zero", "dictionary_ls"))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    out = get_mirror_path(__file__, "results")
    jobs = [(T, seed, args.mode) for T in LIMITS for seed in SEEDS]
    with ProcessPoolExecutor(args.workers) as pool:
        runs = list(pool.map(fit, jobs))
    data = json.dumps(runs, indent=1, allow_nan=False) + "\n"
    (out / f"removal_{args.mode}.json").write_text(data)
    print(args.mode, sha256(data.encode()).hexdigest())


if __name__ == "__main__":
    main()
