"""Post-training superposition diagnostic on nonphysical sources at fixed nodes."""

import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from utils.paths import get_mirror_path
from dynamics import system, readout
from network import optimize, predict, residual
from run import setup, SEEDS


def main():
    out = get_mirror_path(__file__, "results")
    blob = (out / "predictions.json").read_bytes()
    seed = SEEDS[0]
    T = 80.0
    x, initial, batches = setup(seed)
    R, D, F = system(x, T)
    # Deterministic perturbation of the same right-hand side array.
    # The frequency exceeds those of the initial first layer.
    h = np.zeros_like(F)
    h[:, 0] = 1.0e-7 * np.cos(173 * x)
    estimates = []
    rms = []
    for mult in (-1.0, 0.0, 1.0):
        s = (R, D, F + mult * h)
        p, _ = optimize(x, s, initial, "full", batches)
        estimates.append(readout(predict(np.array([-1.0, 1.0]), p, "full")))
        rms.append(float(np.sqrt(np.mean(residual(x, p, s, "full") ** 2))))
    center = next(
        r["values"]
        for r in json.loads(blob)
        if r["mode"] == "full" and r["seed"] == seed and r["T"] == T
    )
    delta = np.array(estimates) - estimates[1]
    second = delta[0] + delta[2]
    data = dict(
        seed=seed,
        T=T,
        sha256=sha256(blob).hexdigest(),
        rms=rms,
        repeat_difference=float(np.max(abs(estimates[1] - center))),
        delta=delta.tolist(),
        second_difference=second.tolist(),
        maximum=float(np.max(abs(second))),
    )
    (out / "probe.json").write_text(json.dumps(data, indent=1) + "\n")
    print(data)


if __name__ == "__main__":
    main()
