"""Second, locked schedule. Change coordinates for every input channel equally."""

import sys
import json
import numpy as np
from run import evaluate, train, MODES, get_mirror_path
from chain import forward, polish
from data import batch

SEEDS = [1009, 1013, 1019, 1021]
PLAN = [
    (37, 77, 14, 24, 37),
    (49, 105, 18, 32, 73),
    (62, 135, 22, 40, 109),
    (74, 165, 26, 48, 145),
    (88, 195, 30, 56, 181),
    (102, 225, 34, 64, 217),
]


def moment(p):
    # dx=(pi/2) sin(pi*u) du for x=(1-cos(pi*u))/2.
    a, b = p

    def integral(w):
        return np.sin(b + w / 2) * np.sinc(w / (2 * np.pi))

    return np.pi / 4 * (integral(np.pi + a) - integral(a - np.pi))


def fit(fn, seed, mode):
    def mapped(axes):
        return fn([0.5 - 0.5 * np.cos(np.pi * x) for x in axes])

    rng = np.random.default_rng(seed + 2091)
    test = [rng.random(44) for _ in range(3)]
    truth = mapped(test)
    norms = np.linalg.norm(truth.reshape(-1, 8), axis=0)
    blocks = []
    log = []

    def residual(axes):
        return mapped(axes) - evaluate(blocks, axes)

    for i, (n, width, left, right, freq) in enumerate(PLAN):
        hist, p, w, s, initial = train(
            residual,
            seed + 10000 * i,
            "wave",
            mode=mode,
            n=n,
            width=width,
            left=left,
            right=right,
            steps=144,
            freq=freq,
        )
        blocks.append((p, w, s, "wave"))
        rel = np.linalg.norm(residual(test).reshape(-1, 8), axis=0) / norms
        log.append(
            dict(
                initial=initial, history=hist, validation=rel.tolist(), scale=s.tolist()
            )
        )
        print(seed, mode, i, max(rel), flush=True)
    # Block gradients for the same joint objective on an independent large batch.
    x = [(np.arange(120) + rng.random(120)) / 120 for _ in range(3)]
    error = residual(x)
    for i, (p, w, s, kind) in enumerate(blocks):
        before = evaluate([blocks[i]], x)
        log[i]["joint"] = polish(x, error, p, w, s, kind, mode, np.sum(error**2))
        error += before - evaluate([blocks[i]], x)
    values = sum(
        forward([moment(z)[None, :] for z in p], w)[0].ravel() * s
        for p, w, s, _ in blocks
    )
    return dict(
        seed=seed,
        mode=mode,
        blocks=log,
        validation=(
            np.linalg.norm(residual(test).reshape(-1, 8), axis=0) / norms
        ).tolist(),
        values=values.tolist(),
    )


if __name__ == "__main__":
    out = get_mirror_path(__file__, "results")
    mode = sys.argv[1]
    if mode not in MODES:
        raise ValueError(mode)
    for seed in SEEDS:
        for t in [80, 67]:
            path = out / f"smooth-{t}-{seed}-{mode}.json"
            if path.exists():
                continue
            result = fit(lambda a: batch(a, t), seed, mode)
            path.write_text(json.dumps(result, allow_nan=False) + "\n")
