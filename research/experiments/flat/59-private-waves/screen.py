"""Lock all predictions before scoring. Do not print unverified accuracy."""

import sys
import json
import numpy as np
from model import forward, train, read
from problem import target
from utils.paths import get_mirror_path

KINDS = ("gauss", "wave", "logistic")
MODES = ("full", "phase", "fixed", "frozen")
SEEDS = (2371, 2377, 2381, 2383)
PLAN = [
    (31, 10, 20, 64, 9, 27),
    (40, 12, 28, 88, 12, 53),
    (49, 14, 36, 112, 15, 79),
    (58, 16, 44, 136, 18, 105),
]
FRESH = 73


def fit(kind, seed, mode, cutoff):
    rng = np.random.default_rng(seed + 812)
    validation = [rng.random(39) - 0.5 for _ in range(3)]
    goals = target(validation, cutoff)
    blocks = []
    logs = []

    def residual(x):
        out = target(x, cutoff)
        for p, s in blocks:
            out -= forward(x, p, kind)[0] * s
        return out

    for i, params in enumerate(PLAN):
        p, s, history, digest = train(
            residual, seed + i * 10000, mode, *params, steps=150, kind=kind
        )
        blocks.append((p, s))
        err = np.linalg.norm(residual(validation).reshape(-1, 8), axis=0)
        logs.append(
            dict(
                history=history,
                start=digest,
                scale=s.tolist(),
                validation=(
                    err / np.linalg.norm(goals.reshape(-1, 8), axis=0)
                ).tolist(),
            )
        )
    values = sum(read(p, kind) * s for p, s in blocks)
    assert np.isfinite(values).all()
    return dict(
        kind=kind,
        mode=mode,
        seed=seed,
        cutoff=cutoff,
        logs=logs,
        values=values.tolist(),
    )


def run(mode, cutoff):
    out = get_mirror_path(__file__, "results")
    if mode not in MODES or cutoff not in (80, FRESH):
        raise ValueError((mode, cutoff))
    if cutoff == 80:
        kinds = KINDS
    else:
        kinds = json.loads((out / "shortlist.json").read_text())
    for seed in SEEDS:
        for kind in kinds:
            record = fit(kind, seed, mode, cutoff)
            path = out / f"{kind}-{cutoff}-{seed}-{mode}.json"
            path.write_text(json.dumps(record, allow_nan=False) + "\n")
        print("Completed", seed, mode, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
