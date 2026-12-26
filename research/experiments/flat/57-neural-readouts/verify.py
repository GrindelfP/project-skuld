"""Check paired initialization, frozen stationarity and precision of saved readouts."""

import json
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal as D

import mpmath as mp
import numpy as np

from readout import get_mirror_path, integrate
from ridge import SEEDS, samples, objective


def check(record):
    repeat = integrate(record, 145)
    return max(abs(D(a) / D(b) - 1) for a, b in zip(repeat["values"], record["values"]))


if __name__ == "__main__":
    mp.mp.dps = 65
    out = get_mirror_path(__file__, "results")
    saved = json.loads((out / "ridge-predictions.json").read_text())
    runs = []
    gradients = []
    for cutoff in [63, 80]:
        for seed in SEEDS:
            pair = json.loads((out / f"ridge-{cutoff}-{seed}.json").read_text())
            assert pair[0]["start"] == pair[1]["start"]
            data = samples(np.random.default_rng(seed), mp.log1p(cutoff), 10, 64)
            for record, mode in zip(pair, ["full", "frozen"], strict=True):
                assert record["mode"] == mode
                p = list(map(mp.mpf, record["params"]))
                changed = [
                    i for i, (a, b) in enumerate(zip(p, record["start"])) if a != b
                ]
                assert changed == ([0, 6] if mode == "frozen" else list(range(12)))
                if mode == "frozen":
                    g = [objective(p, row, mp, True)[1] for row in data]
                    gradients.append(max(abs(mp.fsum(c) / len(data)) for c in zip(*g)))
                (match,) = (
                    r
                    for r in saved
                    if (r["seed"], r["cutoff"], r["mode"]) == (seed, cutoff, mode)
                )
                runs.append({**record, "values": match["values"]})
    with ProcessPoolExecutor(4) as pool:
        delta = max(pool.map(check, runs))
    print(
        "Maximum relative change",
        delta,
        "maximum frozen gradient",
        float(max(gradients)),
    )
    assert delta < D("1e-38") and max(gradients) < mp.mpf("1e-24")
