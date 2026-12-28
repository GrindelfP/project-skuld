"""Replay the full optimizer, testing a local affine explanation of each group.

This is a diagnostic of realized displacements. It is not a separate solver.
"""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from utils.paths import get_mirror_path
from dynamics import system, readout
from network import activations, optimize
from run import SEEDS, LIMITS, setup


def trace(job):
    T, seed = job
    x, p, batches = setup(seed)
    s = system(x, T)
    # Updates in network.optimize replace arrays. Keep each stage for replay.
    states = [p]
    q, _ = optimize(
        x,
        s,
        p,
        "full",
        batches,
        observe_group=lambda g, weights: states.append(weights),
    )
    out = get_mirror_path(__file__, "results")
    with np.load(out / "weights.npz", allow_pickle=False) as saved:
        for i, a in enumerate(q):
            np.testing.assert_array_equal(a, saved[f"{T:g}_{seed}_full_{i}"])
    grid = np.linspace(-1.0, 1.0, 2049)
    R, D, F = system(grid, T)

    def residual(y, dy):
        return ((R @ y[..., None])[..., 0] + D * dy + F).ravel()

    def rms(r):
        return float(np.sqrt(np.mean(r * r)))

    stages = []
    for g, (old, new) in enumerate(zip(states[:-1], states[1:], strict=True)):
        G, dG, Gp, dGp, (H, dH, _, _) = activations(grid, old, g)
        C = old[-1]
        Y0, dY0 = G @ C, dG @ C
        # Use only the linearized change due to V, beta and C.
        # Keep every frequency, phase and envelope at the group start.
        dV = new[2 * g + 1] - old[2 * g + 1]
        dz = H @ dV + (new[-2] - old[-2])
        dC = new[-1] - C
        Ylin = Y0 + G @ dC + (Gp * dz) @ C
        dYlin = dY0 + dG @ dC + (dGp * dz + Gp * (dH @ dV)) @ C
        Z, dZ, *_ = activations(grid, new)
        Y1, dY1 = Z @ new[-1], dZ @ new[-1]
        r0 = residual(Y0, dY0)
        r1 = residual(Y1, dY1)
        rlin = residual(Ylin, dYlin)
        stages.append(
            dict(
                group=g,
                before=rms(r0),
                after=rms(r1),
                affine_rms=rms(rlin),
                relative_defect=rms(rlin - r1) / rms(r1 - r0),
                actual=readout(Y1[[0, -1]]).tolist(),
                affine=readout(Ylin[[0, -1]]).tolist(),
            )
        )
    print(T, seed, "matched all archived weights", flush=True)
    return dict(T=T, seed=seed, stages=stages)


if __name__ == "__main__":
    out = get_mirror_path(__file__, "results")
    with ProcessPoolExecutor(2) as pool:
        runs = list(pool.map(trace, [(t, s) for t in LIMITS for s in SEEDS]))
    (out / "removal_trace.json").write_text(
        json.dumps(runs, indent=1, allow_nan=False) + "\n"
    )
