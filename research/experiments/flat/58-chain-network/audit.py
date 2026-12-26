"""Probe linearity and optimizer scaling. No integrals or scores are computed."""

import json
import numpy as np
from chain import activ, forward, power, train
from data import batch, challenge
from run import get_mirror_path
from smooth import PLAN, SEEDS


def audit(seed, mode):
    n, width, left, right, freq = PLAN[0]
    rng = np.random.default_rng(seed)
    axes = [
        0.5 - 0.5 * np.cos(np.pi * (np.arange(n) + rng.uniform(0.1, 0.9, n)) / n)
        for _ in range(3)
    ]
    test = [rng.random(22) for _ in range(3)]

    def one(j):
        def fn(axes):
            x = [0.5 - 0.5 * np.cos(np.pi * a) for a in axes]
            y = batch(x, 80)
            z = challenge(x)
            return (y, z, y + z)[j]

        _, p, w, s, initial = train(
            fn,
            seed,
            "wave",
            mode,
            n=n,
            width=width,
            left=left,
            right=right,
            steps=144,
            freq=freq,
        )
        phi = [activ(q, x, "wave")[0] for q, x in zip(p, test)]
        return forward(phi, w)[0] * s, p, initial

    first, p, initial = one(0)
    second, _, other = one(1)
    total, _, third = one(2)
    assert initial == other == third
    norm = np.linalg.norm
    mismatch = norm(total - first - second) / norm(total)
    defects = []
    for q, x in zip(p, axes):
        phi = activ(q, x, "wave")[0]
        P = phi @ power(phi, 1e-6, 0.96) @ phi.T
        square = P @ P
        # Minimize ||P² - cP|| over c to allow an arbitrary scalar step.
        factor = np.sum(square * P) / np.sum(P * P)
        defects.append(float(norm(square - factor * P) / norm(square)))
    return dict(
        seed=seed,
        mode=mode,
        initial=initial,
        relative_nonadditivity=float(mismatch),
        scaled_projector_defects=defects,
    )


if __name__ == "__main__":
    out = get_mirror_path(__file__, "results")
    records = [audit(seed, mode) for mode in ["full", "features"] for seed in SEEDS]
    for row in records:
        filename = out / f"smooth-80-{row['seed']}-{row['mode']}.json"
        if filename.exists():
            assert (
                row["initial"]
                == json.loads(filename.read_text())["blocks"][0]["initial"]
            )
    print(records)
    (out / "operator-audit.json").write_text(json.dumps(records, indent=2) + "\n")
