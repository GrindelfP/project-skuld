"""Score fixed, complete predictions against independent finite-cutoff references."""

import csv
import json
import math
import statistics
import sys
from pathlib import Path

import mpmath as mp
from scipy.stats import t

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from physics import PARAM_SETS
from utils.paths import get_mirror_path

SEEDS = (11, 22, 33, 44, 55, 66, 77, 88)
MODES = ("full", "frozen")
GROUPS = (("flux", 80), ("flow", 80), ("wave", 80), ("ridge", 63), ("ridge", 80))


def load_predictions(results):
    expected = {
        (method, cutoff, seed, mode)
        for method, cutoff in GROUPS
        for seed in SEEDS
        for mode in MODES
    }
    predictions = {}
    for filename, methods in (
        ("trials.json", {"flux", "flow", "wave"}),
        ("ridge-predictions.json", {"ridge"}),
    ):
        with (results / filename).open() as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError(f"{filename} must contain a list")
        for record in data:
            if not isinstance(record, dict):
                raise ValueError(f"Non-object in {filename}")
            method = record.get("method")
            cutoff = record.get(
                "cutoff", 80 if method in methods and method != "ridge" else None
            )
            key = (method, cutoff, record.get("seed"), record.get("mode"))
            if key not in expected or method not in methods:
                continue
            if key in predictions:
                raise ValueError(f"Duplicate prediction: {key}")
            values = record.get("values")
            if not isinstance(values, list) or len(values) != len(PARAM_SETS):
                raise ValueError(f"Expected {len(PARAM_SETS)} values for {key}")
            converted = []
            for value in values:
                if isinstance(value, bool) or not isinstance(value, (int, float, str)):
                    raise ValueError(f"Invalid prediction for {key}")
                # mp.mpf(float) preserves the exact binary float, not its decimal display.
                try:
                    number = mp.mpf(value)
                except (ValueError, TypeError):
                    raise ValueError(f"Invalid prediction for {key}") from None
                if not mp.isfinite(number):
                    raise ValueError(f"Non-finite prediction for {key}")
                converted.append(number)
            predictions[key] = converted
    missing = expected - predictions.keys()
    if missing:
        raise ValueError(f"Incomplete predictions; missing: {sorted(missing)}")
    return predictions


def references(results):
    # Called only after both input files have passed the completeness checks.
    paths = list(results.parent.glob("*-precision-water-volume/integrals.csv"))
    if len(paths) != 1:
        raise ValueError(
            f"Expected exactly one precision reference CSV; found {len(paths)}"
        )
    with paths[0].open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(PARAM_SETS):
        raise ValueError("Wrong number of cutoff-80 reference rows")
    ref80, changes80 = [], []
    for i, (row, params) in enumerate(zip(rows, PARAM_SETS), 1):
        if (
            row["integral"] != f"I_{i}"
            or tuple(mp.mpf(row[k]) for k in ("a", "b", "m", "n")) != params
            or mp.mpf(row["t_max"]) != 80
        ):
            raise ValueError(f"Reference metadata mismatch at I_{i}")
        value, change = (
            mp.mpf(row["reference"]),
            mp.mpf(row["reference_relative_change"]),
        )
        if (
            not mp.isfinite(value)
            or value == 0
            or not mp.isfinite(change)
            or change < 0
            or change > mp.mpf("1e-36")
        ):
            raise ValueError(f"Invalid or unconverged cutoff-80 reference at I_{i}")
        ref80.append(value)
        changes80.append(change)
    import benchmarks.meson_reference as benchmark

    previous = benchmark.T_MAX
    try:
        benchmark.T_MAX = 63
        r48 = benchmark.physical_references(48)
        r60 = benchmark.physical_references(60)
    finally:
        benchmark.T_MAX = previous
    if len(r48) != len(PARAM_SETS) or len(r60) != len(PARAM_SETS):
        raise ValueError("Wrong number of cutoff-63 reference values")
    changes63 = []
    for a, b in zip(r48, r60):
        if not mp.isfinite(a) or not mp.isfinite(b) or b == 0:
            raise ValueError("Invalid cutoff-63 reference")
        change = abs(a - b) / abs(b)
        if change >= mp.mpf("1e-34"):
            raise ValueError(
                f"Cutoff-63 reference failed convergence: {mp.nstr(change, 10)}"
            )
        changes63.append(change)
    return {63: (r60, changes63), 80: (ref80, changes80)}


def digits(value, reference):
    error = abs(value - reference) / abs(reference)
    return float(-mp.log10(error)) if error else math.inf


def fmt(value):
    return f"{value:.8g}"


def main():
    with mp.workdps(65):
        results = get_mirror_path(__file__, "results")
        predictions = load_predictions(results)
        refs = references(results)
        scores = {
            key: [digits(v, refs[key[1]][0][i]) for i, v in enumerate(values)]
            for key, values in predictions.items()
        }
        with (results / "metrics.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                [
                    "method",
                    "cutoff",
                    "seed",
                    "mode",
                    *[f"I_{i + 1}" for i in range(len(PARAM_SETS))],
                    "min",
                    "mean",
                    "max",
                ]
            )
            for key in sorted(scores):
                ds = scores[key]
                writer.writerow([*key, *ds, min(ds), sum(ds) / len(ds), max(ds)])
        lines = [
            "# Independent scoring",
            "",
            "References are finite-cutoff physical integrals. Relative changes compare reference calculations, not rigorous error bounds.",
            "",
        ]
        for cutoff, (values, changes) in sorted(refs.items()):
            lines += [
                f"## References, cutoff {cutoff}",
                "",
                "| Integral | Reference | Relative change |",
                "|---|---:|---:|",
            ]
            for i, (value, change) in enumerate(zip(values, changes), 1):
                lines.append(
                    f"| I_{i} | {mp.nstr(value, 65)} | {mp.nstr(change, 12)} |"
                )
            lines.append("")
        lines += [
            "Digits are relative; paired S is full minus frozen digits and wins count strictly positive differences. The proposed S ≥ 1 threshold is not yet approved. The two-sided Student 95% interval uses the eight seed-level mean paired differences. Exact matches and errors near reference uncertainty require independent higher-precision verification.",
            "",
        ]
        for method, cutoff in GROUPS:
            lines += [
                f"## {method}, cutoff {cutoff}",
                "",
                "| Integral | Mean full estimate | Absolute error of mean | Mean full digits | Mean frozen digits | Paired S | Wins / 8 |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
            for i in range(len(PARAM_SETS)):
                full = [scores[(method, cutoff, seed, "full")][i] for seed in SEEDS]
                frozen = [scores[(method, cutoff, seed, "frozen")][i] for seed in SEEDS]
                diffs = [a - b for a, b in zip(full, frozen)]
                estimate = mp.fsum(
                    predictions[(method, cutoff, seed, "full")][i] for seed in SEEDS
                ) / len(SEEDS)
                error = abs(estimate - refs[cutoff][0][i])
                lines.append(
                    f"| I_{i + 1} | {mp.nstr(estimate, 65)} | {mp.nstr(error, 12)} | {fmt(sum(full) / len(full))} | {fmt(sum(frozen) / len(frozen))} | {fmt(sum(diffs) / len(diffs))} | {sum(d > 0 for d in diffs)} |"
                )
            for mode in MODES:
                ds = [d for seed in SEEDS for d in scores[(method, cutoff, seed, mode)]]
                lines.append(
                    f"\n{mode}: min / mean / max digits = {fmt(min(ds))} / {fmt(sum(ds) / len(ds))} / {fmt(max(ds))}."
                )
            seed_s = [
                sum(
                    a - b
                    for a, b in zip(
                        scores[(method, cutoff, seed, "full")],
                        scores[(method, cutoff, seed, "frozen")],
                    )
                )
                / len(PARAM_SETS)
                for seed in SEEDS
            ]
            if all(math.isfinite(x) for x in seed_s):
                s, sd = statistics.mean(seed_s), statistics.stdev(seed_s)
                margin = t.ppf(0.975, len(SEEDS) - 1) * sd / math.sqrt(len(SEEDS))
                lower, upper = s - margin, s + margin
                criterion = "met" if s >= 1 and lower > 0 else "not met"
                lines.append(
                    f"\nPaired S = {fmt(s)}; seed SD = {fmt(sd)}; 95% CI = [{fmt(lower)}, {fmt(upper)}]; proposed criterion S ≥ 1 and lower bound > 0: **{criterion}**."
                )
            else:
                lines.append(
                    "\nPaired S, seed SD and 95% CI are undefined due to exact matches; proposed criterion: **not established**."
                )
            lines.append("")
        (results / "summary.md").write_text("\n".join(lines).rstrip() + "\n")


if __name__ == "__main__":
    main()
