"""Train all arms before any integral is computed."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from problem import samples, oracle
from network import init, fit, data, forward, mask
from utils.paths import get_mirror_path

SEEDS = (1201, 1213, 1217, 1223)
CUTOFFS = (80, 73)
MODES = ("full", "output", "fixed", "shape")


def train(job):
    T, seed, channel = job
    rng = np.random.default_rng(np.random.SeedSequence([seed, channel, T]))
    x = samples(rng, 768)
    v = samples(rng, 1536)
    y = np.log(oracle(x, T)[:, channel])
    test = np.log(oracle(v, T)[:, channel])
    inputs = data(x)
    validation = data(v)
    attempts = []
    for _ in range(20):
        p0 = init(rng)
        models = {}
        for mode in MODES:
            p, hist = fit(inputs, y, p0, mode)
            errors = forward(p, validation) - test
            assert np.isfinite(p).all() and np.isfinite(errors).all()
            assert np.array_equal(p[~mask(mode)], p0[~mask(mode)])
            models[mode] = dict(
                weights=p.tolist(),
                history=hist,
                validation_max=float(np.max(abs(errors))),
                validation_rms=float(np.linalg.norm(errors) / np.sqrt(len(errors))),
            )
        attempts.append({m: a["validation_max"] for m, a in models.items()})
        if (
            attempts[-1]["full"] < 1e-11
            and np.max(abs(np.array(models["full"]["weights"]))) < 40
        ):
            break
    return dict(
        T=T,
        seed=seed,
        channel=channel,
        initial=p0.tolist(),
        attempts=attempts,
        data_hash=hashlib.sha256(
            x.tobytes() + v.tobytes() + y.tobytes() + test.tobytes()
        ).hexdigest(),
        models=models,
    )


if __name__ == "__main__":
    out = get_mirror_path(__file__, "results")
    jobs = [(t, s, c) for t in CUTOFFS for s in SEEDS for c in range(8)]
    with ProcessPoolExecutor(4) as pool:
        for row in pool.map(train, jobs):
            path = out / "fit-{}-{}-{}.json".format(
                row["T"], row["seed"], row["channel"]
            )
            path.write_text(
                json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
            )
            print(
                path.name,
                len(row["attempts"]),
                row["attempts"][-1]["full"] < 1e-11,
                flush=True,
            )
