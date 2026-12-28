"""Audit the frozen artifacts and independently reevaluate the neural endpoints."""

import hashlib
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import sys

import mpmath as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from utils.paths import get_mirror_path
from dynamics import SCALE, readout, system
from network import predict, residual, STEPS
from run import setup, digest, LIMITS, MODES, SEEDS


def endpoint(p, x):
    # Independent scalar arithmetic on the saved binary64 parameters.
    u = list(map(mp.mpf, p[-2]))
    for W, V in zip(p[:-2:2], p[1:-2:2], strict=True):
        for (w, b, c), v in zip(W.T, V, strict=True):
            w, b, c = map(mp.mpf, (w, b, c))
            h = mp.exp(x * c - abs(c)) * mp.sin(w * x + b)
            u = [a + h * mp.mpf(t) for a, t in zip(u, v, strict=True)]
    g = list(map(mp.sin, u))
    return [
        mp.fdot(g, list(map(mp.mpf, p[-1][:, k]))) * mp.mpf(SCALE[k])
        for k in (9, 10, 10, 11, 12, 13, 13, 14)
    ]


def key(r):
    return r["T"], r["seed"], r["mode"]


def main():
    out = get_mirror_path(__file__, "results")
    blob = (out / "predictions.json").read_bytes()
    seal = hashlib.sha256(blob).hexdigest()
    reports = json.loads((out / "training.json").read_text())["runs"]
    cert = json.loads((out / "enclosures.json").read_text())
    refs = json.loads((out / "references.json").read_text())
    assert cert["sha256"] == seal and seal in (out / "summary.md").read_text()
    predictions = json.loads(blob)
    expected = list(product(LIMITS, SEEDS, MODES))
    assert list(map(key, reports)) == list(map(key, predictions)) == expected
    for T in LIMITS:
        for (a, b), data in zip(
            cert["numerators"][str(T)], refs[str(T)].values(), strict=True
        ):
            for k in ("direct", "reduced"):
                assert a < Fraction(data[k]) * cert["denominator"] < b
    assert [(r["T"], r["seed"]) for r in cert["full"]] == list(product(LIMITS, SEEDS))
    for row in cert["full"]:
        assert max(row["upper_in_units_of_1e_24"]) <= 10**14
        assert max(row["decimal_upper_in_units_of_1e_24"]) <= 10**14
    records = []
    with np.load(out / "weights.npz", allow_pickle=False) as weights, mp.workdps(65):
        for report, forecast in zip(reports, predictions, strict=True):
            T, seed, mode = key(report)
            x, p0, batches = setup(seed)
            assert (
                digest(p0) == report["start"]
                and digest([x, batches]) == report["points"]
            )
            if mode == "polynomial":
                assert report["rank"] == report["columns"]
                continue
            if "history" in report:
                history = report["history"]
                assert [(h[0], h[1]) for h in history] == [
                    (k, i) for k, n in enumerate(STEPS) for i in range(n)
                ]
                assert all(h[7] < h[6] for h in history if h[5])
            p = [weights[f"{T:g}_{seed}_{mode}_{i}"] for i in range(len(p0))]
            fixed = [
                i
                for i, (a, b) in enumerate(zip(p0, p, strict=True))
                if np.array_equal(a, b)
            ]
            expected_mask = {
                "frozen": list(range(9)),
                "head_ls": list(range(9)),
                "features": [0, 2, 4, 6],
            }.get(mode, [])
            assert fixed == expected_mask
            ends = np.array([-1.0, 1.0])
            y = readout(predict(ends, p, mode))
            np.testing.assert_allclose(
                y, forecast["values"], rtol=1.0e-13, atol=1.0e-14
            )
            if mode != "full":
                continue
            left, right = endpoint(p, -1), endpoint(p, 1)
            high = [b - a for a, b in zip(left, right, strict=True)]
            drift = max(
                abs(h / mp.mpf(v) - 1)
                for h, v in zip(high, forecast["values"], strict=True)
            )
            errors = [
                abs(h / mp.mpf(refs[str(T)][f"I_{k}"]["direct"]) - 1)
                for k, h in enumerate(high, 1)
            ]
            test = np.linspace(-1, 1, 2049)
            coeff = system(test, T)
            # Bypass the second sine at the *same* trained parameters.
            bypass = residual(test, p, coeff, "plain")
            jump = np.max(abs(readout(predict(ends, p, "plain")) / y - 1))
            records.append(
                dict(
                    T=T,
                    seed=seed,
                    endpoint_drift=float(drift),
                    recomputed=[mp.nstr(v, 45) for v in high],
                    worst_recomputed_error=float(max(errors)),
                    bypass_rms=float(np.sqrt(np.mean(bypass**2))),
                    bypass_max_relative_shift=float(jump),
                    check_rms=report["check_rms"],
                    accepted=sum(h[5] for h in history),
                    last_step_ratios=[h[9] for h in history[-3:]],
                )
            )
    (out / "verification.json").write_text(
        json.dumps(dict(sha256=seal, full=records), indent=1) + "\n"
    )
    for field in (
        "endpoint_drift",
        "worst_recomputed_error",
        "bypass_rms",
        "bypass_max_relative_shift",
        "check_rms",
        "accepted",
    ):
        values = [r[field] for r in records]
        print(field, min(values), max(values))


if __name__ == "__main__":
    main()
