"""Retrospective diagnostic. The sealed primary forecasts remain untouched."""

import csv
import hashlib
import json
from pathlib import Path
import sys

import mpmath as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from utils.paths import get_mirror_path
from dynamics import readout, system
from network import optimize, predict
from run import SEEDS, LIMITS, setup, digest
from score import CHANNELS, describe, paired


def main():
    out = get_mirror_path(__file__, "results")
    blob = (out / "predictions.json").read_bytes()
    primary = json.loads(blob)
    runs = []
    for T in LIMITS:
        for seed in SEEDS:
            x, p, b = setup(seed)
            q, h = optimize(x, system(x, T), p, "fixed_mix", b)
            frozen = [
                i
                for i, (u, v) in enumerate(zip(p, q, strict=True))
                if np.array_equal(u, v)
            ]
            assert frozen == [1, 3, 5, 7]
            vals = readout(predict(np.array([-1.0, 1.0]), q, "fixed_mix"))
            runs.append(
                dict(
                    T=T,
                    seed=seed,
                    mode="fixed_mix",
                    values=vals.tolist(),
                    start=digest(p),
                    points=digest([x, b]),
                    history=h,
                )
            )
    audit = dict(primary_sha256=hashlib.sha256(blob).hexdigest(), runs=runs)
    (out / "mix_control.json").write_text(json.dumps(audit, indent=1) + "\n")
    ref = json.loads((out / "references.json").read_bytes())

    def digits(row):
        values = ref[str(row["T"])]
        return np.array(
            [
                float(-mp.log10(abs(mp.mpf(v) / mp.mpf(values[k]["direct"]) - 1)))
                for k, v in zip(CHANNELS, row["values"], strict=True)
            ]
        )

    with (out / "mix_control.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["T", "seed", "mode", *CHANNELS, "min", "mean", "max"])
        for T in LIMITS:
            full = np.array(
                [digits(r) for r in primary if r["mode"] == "full" and r["T"] == T]
            )
            fixed = np.array([digits(r) for r in runs if r["T"] == T])
            for seed, d in zip(SEEDS, fixed, strict=True):
                writer.writerow([T, seed, "fixed_mix", *d, d.min(), d.mean(), d.max()])
            print(
                T,
                describe(fixed),
                paired(full - fixed),
                paired(np.minimum(full, 12) - fixed),
                flush=True,
            )


if __name__ == "__main__":
    with mp.workdps(55):
        main()
