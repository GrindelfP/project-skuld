"""Paired experiments. No access to scoring references."""

import sys
import json
from time import monotonic
import numpy as np

from chain import train, forward, activ, estimate
from data import batch
from utils.paths import get_mirror_path

SEEDS = [121, 232, 343, 454]
MODES = ["full", "frozen", "features"]
# Width and frequency grow as new branches refine the common prediction.
SCHEDULE = [
    (34, 64, 14, 22, 31),
    (46, 94, 18, 30, 62),
    (58, 124, 22, 38, 93),
    (70, 154, 26, 46, 124),
    (82, 184, 30, 54, 155),
    (94, 214, 34, 62, 186),
]


def evaluate(blocks, axes):
    return sum(
        forward([activ(z, x, kind)[0] for z, x in zip(p, axes)], w)[0] * s
        for p, w, s, kind in blocks
    )


def fit(fn, seed, mode, variant):
    test = [np.random.default_rng(seed + 741 + j).random(42) for j in range(3)]
    val = fn(test)
    norms = np.linalg.norm(val.reshape(-1, 8), axis=0)
    blocks = []
    log = []
    start = monotonic()

    def residual(axes):
        return fn(axes) - evaluate(blocks, axes)

    for i, (n, width, left, right, freq) in enumerate(
        SCHEDULE[: 2 if variant == "gauss" else 6]
    ):
        kind = variant
        hist, p, w, s, initial = train(
            residual,
            seed + 1000 * i,
            kind,
            mode=mode,
            n=n,
            width=width,
            left=left,
            right=right,
            steps=165,
            freq=freq,
        )
        blocks.append((p, w, s, kind))
        rel = np.linalg.norm(residual(test).reshape(-1, 8), axis=0) / norms
        log.append(dict(initial=initial, history=hist, validation=rel.tolist()))
        print(
            seed, mode, variant, i, max(rel), round(monotonic() - start, 1), flush=True
        )
    # Final block-coordinate pass on the summed network. Every block participates.
    for i, (p, w, s, kind) in enumerate(blocks):
        rng = np.random.default_rng(seed + 781 + i)
        x = [rng.random(24) for _ in range(3)]
        res = residual(x)
        base = np.sum(res * res)
        # Random minibatch directional backprop for all trainable groups.
        from chain import polish

        log[i]["joint"] = polish(x, res, p, w, s, kind, mode, base)
    val_error = (val - evaluate(blocks, test)).reshape(-1, 8)
    return dict(
        seed=seed,
        mode=mode,
        variant=variant,
        blocks=log,
        validation=(np.linalg.norm(val_error, axis=0) / norms).tolist(),
        values=sum(estimate(p, w, kind) * s for p, w, s, kind in blocks).tolist(),
    )


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in MODES:
        raise SystemExit("Expected full, frozen or features")
    out = get_mirror_path(__file__, "results")
    for variant in ["wave", "gauss"]:
        for seed in SEEDS:
            result = fit(lambda axes: batch(axes, 80), seed, sys.argv[1], variant)
            (out / f"{variant}-{seed}-{sys.argv[1]}.json").write_text(
                json.dumps(result, allow_nan=False) + "\n"
            )
