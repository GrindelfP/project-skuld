"""Numerical eligibility only. A separate structural review is mandatory."""

import csv
import json
import math
import statistics as stats
import sys
from itertools import product

import mpmath as mp
from scipy.stats import t

from screen import MODES, SEEDS, KINDS, PLAN, FRESH, get_mirror_path
from physics import PARAM_SETS


def load(out, cutoff, kinds):
    all_runs = {}
    for kind, seed in product(kinds, SEEDS):
        hashes = set()
        for mode in MODES:
            key = kind, seed, mode
            d = json.loads((out / f"{kind}-{cutoff}-{seed}-{mode}.json").read_text())
            if (d["kind"], d["seed"], d["mode"]) != key or d["cutoff"] != cutoff:
                raise ValueError(key)
            if len(d["values"]) != 8 or not all(map(math.isfinite, d["values"])):
                raise ValueError(key)
            if len(d["logs"]) != len(PLAN):
                raise ValueError(key)
            hashes.add(tuple(row["start"] for row in d["logs"]))
            all_runs[key] = d["values"]
        if len(hashes) != 1:
            raise ValueError("Unpaired initialization")
    return all_runs


def references(out, cutoff):
    if cutoff == 80:
        (path,) = out.parent.glob("*-precision-water-volume/integrals.csv")
        with path.open() as f:
            rows = list(csv.DictReader(f))
        for row, params in zip(rows, PARAM_SETS, strict=True):
            if (
                tuple(int(row[c]) for c in ("a", "b", "m", "n")) != params
                or float(row["t_max"]) != 80
                or not 0 <= float(row["reference_relative_change"]) < 1e-30
            ):
                raise ValueError("Reference mismatch")
        return [mp.mpf(row["reference"]) for row in rows]
    from benchmarks import meson_reference

    saved = meson_reference.T_MAX
    try:
        meson_reference.T_MAX = cutoff
        low, high = [meson_reference.physical_references(n) for n in [30, 38]]
        if max(abs(x / y - 1) for x, y in zip(low, high)) > mp.mpf("1e-20"):
            raise ValueError("Reference unstable")
        return high
    finally:
        meson_reference.T_MAX = saved


def assess(scores, kind):
    full = [scores[kind, seed, "full"] for seed in SEEDS]
    passed = all(d >= 10 for row in full for d in row)
    precision_review = any(d >= 14 for row in full for d in row)
    pairs = {}
    for mode in MODES[1:]:
        diffs = [
            [a - b for a, b in zip(row, scores[kind, seed, mode])]
            for row, seed in zip(full, SEEDS)
        ]
        avg = list(map(stats.mean, diffs))
        s, sd = stats.mean(avg), stats.stdev(avg)
        delta = float(t.ppf(0.975, len(SEEDS) - 1) * sd / math.sqrt(len(SEEDS)))
        pairs[mode] = dict(
            S=s,
            sd=sd,
            interval=[s - delta, s + delta],
            per_channel=list(map(stats.mean, zip(*diffs))),
        )
        passed = passed and s >= 1 and s - delta > 0
    return dict(numerical_pass=passed, precision_review=precision_review, pairs=pairs)


def gate(cutoff):
    if cutoff not in (80, FRESH):
        raise ValueError(cutoff)
    out = get_mirror_path(__file__, "results")
    kinds = KINDS if cutoff == 80 else json.loads((out / "shortlist.json").read_text())
    if not kinds:
        print("No eligible candidate. No new references opened.")
        return
    runs = load(out, cutoff, kinds)
    refs = references(out, cutoff)
    scores = {
        key: [float(-mp.log10(abs(mp.mpf(x) / y - 1))) for x, y in zip(row, refs)]
        for key, row in runs.items()
    }
    if not all(math.isfinite(v) for row in scores.values() for v in row):
        raise ValueError("Exact match requires a higher precision audit")
    with (out / f"diagnostics-{cutoff}.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "kind",
                "seed",
                "mode",
                *[f"I_{i + 1}" for i in range(8)],
                "min",
                "mean",
                "max",
            ]
        )
        for key, row in scores.items():
            writer.writerow([*key, *row, min(row), stats.mean(row), max(row)])
    summary = {k: assess(scores, k) for k in kinds}
    (out / f"controls-{cutoff}.json").write_text(json.dumps(summary, indent=2) + "\n")
    shortlist = [k for k in kinds if summary[k]["numerical_pass"]]
    if cutoff == 80:
        (out / "shortlist.json").write_text(json.dumps(shortlist) + "\n")
    print(
        "Numerical gate passed. Further review required."
        if shortlist
        else "No eligible candidate."
    )


if __name__ == "__main__":
    mp.mp.dps = 55
    gate(int(sys.argv[1]))
