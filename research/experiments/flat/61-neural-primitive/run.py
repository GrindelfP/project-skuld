"""Freeze predictions, trained states and diagnostics without importing the scorer."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from utils.paths import get_mirror_path
from dynamics import readout, system
from network import initialize, optimize, predict, residual, STEPS

SEEDS = (1021, 2053, 3067, 4091, 5119, 6151)
LIMITS = (80.0, 76.5)
MODES = ("full", "frozen", "features", "plain", "head_ls", "polynomial")


def setup(seed):
    rng = np.random.default_rng(seed)
    x = np.r_[-1.0, np.sin(rng.uniform(-np.pi / 2, np.pi / 2, 598)), 1.0]
    initial = initialize(rng)
    batches = np.stack(
        [
            np.r_[
                0, rng.choice(np.arange(1, len(x) - 1), 238, replace=False), len(x) - 1
            ]
            for _ in range(sum(STEPS))
        ]
    )
    return x, initial, batches


def digest(arrays):
    return hashlib.sha256(b"".join(a.tobytes() for a in arrays)).hexdigest()


def fit(task):
    T, seed, mode = task
    x, p, batches = setup(seed)
    s = system(x, T)
    row = dict(T=T, seed=seed, mode=mode)
    stats = dict(start=digest(p), points=digest([x, batches]))
    state = {}
    if mode == "polynomial":
        from baseline import fit as polynomial

        y, details = polynomial(x, s, seed)
        stats.update(details)
    else:
        if mode == "head_ls":
            from baseline import head

            q = head(x, s, p)
        else:
            q, history = optimize(x, s, p, mode, batches)
            stats["history"] = history
        fixed = {
            "frozen": range(len(p) - 1),
            "head_ls": range(len(p) - 1),
            "features": range(0, len(p) - 2, 2),
        }.get(mode, ())
        for i, (old, new) in enumerate(zip(p, q, strict=True)):
            if np.array_equal(old, new) != (i in fixed):
                raise ValueError(f"Unexpected parameter mask {mode} {i}")
        y = readout(predict(np.array([-1.0, 1.0]), q, mode))
        grid = np.linspace(-1, 1, 2049)
        r = residual(grid, q, system(grid, T), mode).reshape(len(grid), -1)
        stats.update(
            deltas=[float(np.linalg.norm(a - b)) for a, b in zip(p, q, strict=True)],
            check_rms=float(np.sqrt(np.mean(r * r))),
            check_max=np.max(abs(r), axis=0).tolist(),
        )
        state = {f"{T:g}_{seed}_{mode}_{j}": a for j, a in enumerate(q)}
    if not np.isfinite(y).all():
        raise ValueError(task)
    print(task, "check RMS", stats.get("check_rms", stats.get("rms")), flush=True)
    return dict(**row, values=y.tolist()), row | stats, state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    out = get_mirror_path(__file__, "results")
    jobs = [(T, s, m) for T in LIMITS for s in SEEDS for m in MODES]
    with ProcessPoolExecutor(args.workers) as pool:
        runs = list(pool.map(fit, jobs))
    predictions, records, states = zip(*runs, strict=True)
    meta = {
        "history_columns": [
            "group",
            "step",
            "rms_before",
            "damping",
            "trials",
            "accepted",
            "loss_before",
            "loss_after",
            "tangent_defect",
            "weighted_rms_ratio",
        ],
        "runs": records,
    }
    np.savez_compressed(
        out / "weights.npz", **{k: v for state in states for k, v in state.items()}
    )
    (out / "training.json").write_text(
        json.dumps(meta, indent=1, allow_nan=False) + "\n"
    )
    blob = (json.dumps(predictions, indent=1, allow_nan=False) + "\n").encode()
    (out / "predictions.json").write_bytes(blob)
    print("Forecast SHA-256", hashlib.sha256(blob).hexdigest())


if __name__ == "__main__":
    main()
