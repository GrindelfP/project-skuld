"""Score fixed predictions externally; no model or training code is imported.

Run with --sha256 DIGEST after independently fixing predictions.json in the
results mirror. Results are written under score-<full digest>/ in that mirror.
Only certified() provides rigorous reference bounds; the two quadratures are
independent diagnostic checks. All interval endpoints and error bounds are
serialized as decimal strings, preserving their precision.
"""

import argparse
import csv
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from utils.paths import get_mirror_path
from reference import certified, reference
from scipy.stats import t

SPLITS = ("legacy", "test", "gap", "corners")
GROUPS = {**{s: (s,) for s in SPLITS}, "blind": ("test", "gap", "corners")}
CHANNELS = {"all8": tuple(range(8)), "unique6": (0, 1, 3, 4, 5, 7)}


def number(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError(f"{name} must be a finite binary64 number")
    try:
        y = float(x)
    except (OverflowError, ValueError):
        raise ValueError(f"{name} must be a finite binary64 number") from None
    if not math.isfinite(y):
        raise ValueError(f"{name} must be a finite binary64 number")
    return y


def validate(data):
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("cases"), dict)
        or not isinstance(data.get("runs"), list)
    ):
        raise ValueError("expected cases object and runs list")
    cases = data["cases"]
    if set(cases) != set(SPLITS):
        raise ValueError("cases must contain exactly legacy, test, gap, corners")
    for split in SPLITS:
        if not isinstance(cases[split], list) or not cases[split]:
            raise ValueError(f"{split} must be a nonempty list")
        for case in cases[split]:
            if not isinstance(case, list) or len(case) != 2:
                raise ValueError(f"invalid {split} case")
            mass, q = (number(x, split) for x in case)
            # certified uses rounded binary64 mass squared.
            if not 0 <= mass * mass <= 7 / 40 or not 0 <= q <= 7 / 10:
                raise ValueError(f"{split} case is outside certified domain")
    seen = set()
    for run in data["runs"]:
        if (
            not isinstance(run, dict)
            or type(run.get("seed")) is not int
            or not isinstance(run.get("mode"), str)
            or not run["mode"]
        ):
            raise ValueError("each run requires an integer seed and nonempty mode")
        key = (run["mode"], run["seed"])
        if key in seen:
            raise ValueError(f"duplicate run {key}")
        seen.add(key)
        values = run.get("values")
        if not isinstance(values, dict) or set(values) != set(SPLITS):
            raise ValueError(f"{key}: values must contain exactly the four splits")
        for split in SPLITS:
            rows = values[split]
            if not isinstance(rows, list) or len(rows) != len(cases[split]):
                raise ValueError(f"{key}: wrong case count in {split}")
            for row in rows:
                if not isinstance(row, list) or len(row) != 8:
                    raise ValueError(f"{key}: each prediction must have eight channels")
                for value in row:
                    number(value, "prediction")
    full = {seed for mode, seed in seen if mode == "full"}
    frozen = {seed for mode, seed in seen if mode == "frozen"}
    if not full or full != frozen:
        raise ValueError(
            "full and frozen must both have exactly the same nonempty seed set"
        )


def upward(value):
    """Round an exact nonnegative Fraction upward as a decimal string."""
    with localcontext() as ctx:
        ctx.prec = 100
        ctx.rounding = ROUND_CEILING
        return str(Decimal(value.numerator) / Decimal(value.denominator))


def metrics(value, lo, hi):
    """Midpoint digits and rigorous worst-case relative error over [lo, hi]."""
    p = Fraction.from_float(number(value, "prediction"))
    a, b = Fraction(lo), Fraction(hi)
    if a > b or a <= 0 <= b:
        raise ValueError("invalid reference interval or interval contains zero")
    # |p/x - 1| is monotone on either side of p, so endpoints suffice.
    worst = max(abs(p - a) / abs(a), abs(p - b) / abs(b))
    midpoint = (a + b) / 2
    relative = abs(p - midpoint) / abs(midpoint)
    # Inside the interval the reference uncertainty sets a finite lower bound on
    # attainable digits. Do not claim infinite digits or use a magic floor.
    coincident = a <= p <= b
    if coincident:
        relative = worst
    if not relative:
        raise ValueError(
            "zero-width interval and exactly equal prediction: digits undefined"
        )
    with localcontext() as ctx:
        ctx.prec = 100
        d = Decimal(relative.numerator) / Decimal(relative.denominator)
        digits = -d.log10()
    return {
        "digits": float(digits),
        "digits_kind": "bound" if coincident else "midpoint",
        "relative_error_upper": upward(worst),
        "prediction_decimal": str(Decimal.from_float(float(value))),
    }


def ci95(values):
    if len(values) < 2:
        return None
    mean = statistics.mean(values)
    half = (
        float(t.ppf(0.975, len(values) - 1))
        * statistics.stdev(values)
        / math.sqrt(len(values))
    )
    return [mean - half, mean + half]


def summarize(rows):
    result = {}
    for group, included in GROUPS.items():
        result[group] = {}
        selected = [r for r in rows if r["split"] in included]
        for cname, indices in CHANNELS.items():
            result[group][cname] = {
                "channels": [i + 1 for i in indices],
                "modes": {},
                "full_vs_frozen": {},
            }
            item = result[group][cname]
            means = {}
            for mode in sorted({r["mode"] for r in selected}):
                mr = [r for r in selected if r["mode"] == mode]
                vals = [r["metrics"][i]["digits"] for r in mr for i in indices]
                per_seed = {
                    seed: statistics.mean(
                        r["metrics"][i]["digits"]
                        for r in mr
                        if r["seed"] == seed
                        for i in indices
                    )
                    for seed in sorted({r["seed"] for r in mr})
                }
                means[mode] = per_seed
                item["modes"][mode] = {
                    "min_digits": min(vals),
                    "mean_digits": statistics.mean(vals),
                    "max_digits": max(vals),
                    "worst_relative_error_upper": max(
                        (
                            r["metrics"][i]["relative_error_upper"]
                            for r in mr
                            for i in indices
                        ),
                        key=Decimal,
                    ),
                    "seed_mean_digits": {str(k): v for k, v in per_seed.items()},
                    "seed_mean_ci95": ci95(list(per_seed.values())),
                    "bound_digits_count": sum(
                        r["metrics"][i]["digits_kind"] == "bound"
                        for r in mr
                        for i in indices
                    ),
                }
            seeds = sorted(means["full"])
            deltas = [means["full"][s] - means["frozen"][s] for s in seeds]
            paired = {
                (r["mode"], r["seed"], r["split"], r["case_index"]): r for r in selected
            }
            pair_differences = [
                paired[("full", seed, split, index)]["metrics"][i]["digits"]
                - paired[("frozen", seed, split, index)]["metrics"][i]["digits"]
                for mode, seed, split, index in paired
                if mode == "full"
                for i in indices
            ]
            item["full_vs_frozen"] = {
                "case_channel_wins": {
                    "full": sum(d > 0 for d in pair_differences),
                    "frozen": sum(d < 0 for d in pair_differences),
                    "ties": sum(d == 0 for d in pair_differences),
                },
                "seed_differences": {str(s): d for s, d in zip(seeds, deltas)},
                "mean_difference": statistics.mean(deltas),
                "ci95": ci95(deltas),
                "n_seeds": len(seeds),
                "positive_seed_wins": sum(d > 0 for d in deltas),
                "negative_seed_wins": sum(d < 0 for d in deltas),
                "ties": sum(d == 0 for d in deltas),
                "unit": "mean digits over cases and channels per seed",
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sha256", required=True, help="SHA-256 of fixed predictions.json"
    )
    args = parser.parse_args()
    if len(args.sha256) != 64 or any(
        c not in "0123456789abcdefABCDEF" for c in args.sha256
    ):
        parser.error("--sha256 must be 64 hexadecimal characters")
    mirror = get_mirror_path(__file__, "results")
    payload = (mirror / "predictions.json").read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != args.sha256.lower():
        raise ValueError("predictions.json SHA-256 mismatch; scoring aborted")
    data = json.loads(
        payload,
        parse_constant=lambda x: (_ for _ in ()).throw(
            ValueError(f"invalid JSON constant {x}")
        ),
    )
    validate(data)
    out = mirror / ("score-" + digest)
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    refs = {}
    for split in SPLITS:
        refs[split] = []
        for mass, q in data["cases"][split]:
            lo, hi = certified(float(mass), float(q))
            r40, r64 = (
                reference(float(mass), float(q), order=40),
                reference(float(mass), float(q), order=64),
            )
            channels = []
            for i in range(8):
                a, b = Fraction(lo[i]), Fraction(hi[i])
                midpoint = (a + b) / 2
                v40, v64 = (
                    Fraction.from_float(float(r40[i])),
                    Fraction.from_float(float(r64[i])),
                )
                channels.append(
                    {
                        "lower": str(lo[i]),
                        "upper": str(hi[i]),
                        "order40": str(Decimal.from_float(float(r40[i]))),
                        "order64": str(Decimal.from_float(float(r64[i]))),
                        "abs_order40_minus_order64_upper": upward(abs(v40 - v64)),
                        "abs_order40_minus_midpoint_upper": upward(abs(v40 - midpoint)),
                        "abs_order64_minus_midpoint_upper": upward(abs(v64 - midpoint)),
                        "order40_in_interval": a <= v40 <= b,
                        "order64_in_interval": a <= v64 <= b,
                    }
                )
            refs[split].append({"mass": mass, "q": q, "channels": channels})
    rows = []
    for run in data["runs"]:
        for split in SPLITS:
            for index, prediction in enumerate(run["values"][split]):
                channels = refs[split][index]["channels"]
                rows.append(
                    {
                        "mode": run["mode"],
                        "seed": run["seed"],
                        "split": split,
                        "case_index": index,
                        "mass": data["cases"][split][index][0],
                        "q": data["cases"][split][index][1],
                        "metrics": [
                            metrics(
                                prediction[i],
                                Decimal(channels[i]["lower"]),
                                Decimal(channels[i]["upper"]),
                            )
                            for i in range(8)
                        ],
                    }
                )
    summary = {
        "predictions_sha256": digest,
        "digits_definition": "-log10 relative error to certified interval midpoint; predictions within the interval use worst-case error and are flagged as a bound",
        "interval_definition": "certified binary64 coefficient enclosure; relative upper bounds are outward-rounded",
        "unique_channels": [1, 2, 4, 5, 6, 8],
        "caveat": "Digits flagged as bounds are censored; summaries, wins and t intervals involving them use the bound values and are descriptive, not certified inferences. Seed t intervals assume independent seed-level observations; paired seed initialization is not verified by this script.",
        "groups": summarize(rows),
    }
    out.mkdir()
    (out / "references.json").write_text(
        json.dumps(refs, indent=2, allow_nan=False) + "\n"
    )
    (out / "scores.json.gz").write_bytes(
        gzip.compress(
            (json.dumps(rows, indent=2, allow_nan=False) + "\n").encode(), mtime=0
        )
    )
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    with (out / "digits.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ["mode", "seed", "split", "case_index", "mass", "q"]
            + [f"I_{i}" for i in range(1, 9)]
        )
        for row in rows:
            writer.writerow(
                [row[k] for k in ("mode", "seed", "split", "case_index", "mass", "q")]
                + [m["digits"] for m in row["metrics"]]
            )
    print(out)


if __name__ == "__main__":
    main()
