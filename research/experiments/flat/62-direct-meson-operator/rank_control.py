"""Supplementary pre-score relaxation of derivative paths at matched effective rank."""

import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from utils.paths import get_mirror_path
from cases import SCALE, EXPAND, splits, encode
from controls import _features, _svd
from experiment import SEEDS, HOLDOUT, package, save, stats
from model import start, matrices


def limited(x, y, vx, vy, z, initial):
    cap = sum(a.size for a in matrices(initial)) // 6
    m, v, p = (_features(t, initial, "paths") for t in (x, vx, z))
    options = []
    for weighting in ["absolute", "sample_l2"]:
        weights = (
            np.ones((len(x), 1))
            if weighting == "absolute"
            else 1 / np.linalg.norm(y, axis=1, keepdims=True)
        )
        norms, u, s, vt = _svd(m * weights)
        projections = u.T @ (weights * y)
        for rank in range(64, cap + 1):
            coef = vt[:rank].T @ (projections[:rank] / s[:rank, None]) / norms[:, None]
            d = stats(v @ coef, vy)
            options.append(
                (d[0], coef, dict(rank=rank, weighting=weighting, validation=d))
            )
    _, coef, meta = max(options, key=lambda c: c[0])
    return p @ coef, meta


def main():
    directory = get_mirror_path(__file__, "results")
    if (directory / "predictions.json").exists():
        raise FileExistsError("Predictions are sealed")
    cases = splits()
    x, v = encode(cases["train"]), encode(cases["validation"])
    z = encode(np.vstack([cases[k] for k in HOLDOUT]))
    with np.load(directory / "development.npz") as data:
        y, vy = data["train"] / SCALE, data["validation"] / SCALE
    path = directory / "controls.json"
    rows = json.loads(path.read_text())
    assert not any(r["mode"].endswith("_limited") for r in rows)
    for seed in SEEDS:
        for broad in [False, True]:
            pred, meta = limited(x, y, v, vy, z, start(seed, broad))
            name = ("broad_" if broad else "") + "paths_limited"
            print(name, seed, meta, flush=True)
            rows.append(
                dict(
                    seed=seed,
                    mode=name,
                    meta=meta,
                    values=package((pred * SCALE)[:, EXPAND]),
                )
            )
    save(path, rows)


if __name__ == "__main__":
    main()
