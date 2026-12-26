"""Score complete records only. No training code accesses references."""

import csv
import json
from itertools import product
import math
import statistics

import mpmath as mp
from scipy.stats import t

from data import slopes
from run import MODES, SEEDS, get_mirror_path
from smooth import SEEDS as NEW_SEEDS
from physics import PARAM_SETS
from benchmarks import meson_reference


def rational():
    # Three ordinary antiderivatives of (1+a*x+b*y+c*z)^(-4).
    return [
        mp.fsum(
            (-1) ** sum(v) / (1 + mp.fdot(v, row)) for v in product([0, 1], repeat=3)
        )
        / (6 * mp.fprod(row))
        for row in slopes()
    ]


def references(out):
    (path,) = out.parent.glob("*-precision-water-volume/integrals.csv")
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    for row, p in zip(rows, PARAM_SETS, strict=True):
        assert (
            tuple(int(row[x]) for x in ("a", "b", "m", "n")) == p
            and float(row["t_max"]) == 80
        )
        assert float(row["reference_relative_change"]) < 1e-30
    orig = meson_reference.T_MAX
    extra = {}
    try:
        for cutoff in [71, 67]:
            meson_reference.T_MAX = cutoff
            low, high = [meson_reference.physical_references(n) for n in [30, 38]]
            assert max(abs(a / b - 1) for a, b in zip(low, high)) < mp.mpf("1e-20")
            extra[cutoff] = high
    finally:
        meson_reference.T_MAX = orig
    standard = [mp.mpf(row["reference"]) for row in rows]
    return dict(
        wave=standard,
        gauss=standard,
        fresh=extra[71],
        rational=rational(),
        **{"smooth-80": standard, "smooth-67": extra[67]},
    )


def main():
    out = get_mirror_path(__file__, "results")
    runs = {}
    for task in ["wave", "gauss", "fresh", "rational"]:
        paired = task in ("wave", "gauss")
        for seed in SEEDS if paired else [565]:
            hashes = set()
            for mode in MODES if paired else ["full"]:
                d = json.loads((out / f"{task}-{seed}-{mode}.json").read_text())
                assert (d["seed"], d["mode"], d["variant"]) == (
                    seed,
                    mode,
                    "gauss" if task == "gauss" else "wave",
                )
                assert len(d["values"]) == 8 and all(
                    math.isfinite(x) for x in d["values"]
                )
                hashes.add(tuple(b["initial"] for b in d["blocks"]))
                runs[task, seed, mode] = d["values"]
            assert len(hashes) == 1
    for seed in NEW_SEEDS:
        for cutoff in [80, 67]:
            task = f"smooth-{cutoff}"
            hashes = set()
            for mode in MODES:
                d = json.loads((out / f"{task}-{seed}-{mode}.json").read_text())
                assert d["seed"] == seed and d["mode"] == mode
                assert len(d["values"]) == 8 and all(
                    math.isfinite(x) for x in d["values"]
                )
                hashes.add(tuple(b["initial"] for b in d["blocks"]))
                runs[task, seed, mode] = d["values"]
            assert len(hashes) == 1
    combined = json.loads((out / "superposition.json").read_text())
    for case in ["rational", "combined"]:
        d = combined[case]
        assert d["seed"] == NEW_SEEDS[0] and len(d["values"]) == 8
        runs["smooth-" + case, d["seed"], "full"] = d["values"]
    refs = references(out)
    refs["smooth-rational"] = refs["rational"]
    refs["smooth-combined"] = [x + y for x, y in zip(refs["wave"], refs["rational"])]
    scores = {}
    lines = [
        "# Relative correct digits",
        "",
        "| Task | Training | Min | Mean | Max |",
        "|---|---|---:|---:|---:|",
    ]
    with (out / "metrics.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "task",
                "seed",
                "mode",
                *[f"I_{i + 1}" for i in range(8)],
                "min",
                "mean",
                "max",
            ]
        )
        for key, values in runs.items():
            ds = [
                float(-mp.log10(abs(mp.mpf(v) / r - 1)))
                for v, r in zip(values, refs[key[0]])
            ]
            scores[key] = ds
            w.writerow([*key, *ds, min(ds), statistics.mean(ds), max(ds)])
    for task in refs:
        for mode in MODES:
            ds = [
                v
                for (name, _, arm), values in scores.items()
                if name == task and mode == arm
                for v in values
            ]
            if ds:
                lines.append(
                    f"| {task} | {mode} | {min(ds):.5f} | {statistics.mean(ds):.5f} | {max(ds):.5f} |"
                )
    for task in ["wave", "gauss", "smooth-80", "smooth-67"]:
        seeds = NEW_SEEDS if task.startswith("smooth") else SEEDS
        for arm in MODES[1:]:
            delta = [
                [a - b for a, b in zip(scores[task, j, "full"], scores[task, j, arm])]
                for j in seeds
            ]
            by_seed = list(map(statistics.mean, delta))
            s = statistics.mean(by_seed)
            sd = statistics.stdev(by_seed)
            margin = sd * t.ppf(0.975, len(seeds) - 1) / math.sqrt(len(seeds))
            lines.extend(
                [
                    "",
                    f"**{task}, full minus {arm}**. S = {s:.5f}, seed SD = {sd:.5f}, Student 95% CI [{s - margin:.5f}, {s + margin:.5f}]. Wins {sum(x > 0 for row in delta for x in row)}/32.",
                    "",
                    "Mean paired gains for I₁ through I₈ are "
                    + ", ".join(f"{statistics.mean(col):.4f}" for col in zip(*delta))
                    + ".",
                ]
            )
    lines.extend(
        [
            "",
            "The cutoff-71, rational and combined checks each use a single initialization. Values near double precision are resolution-limited.",
        ]
    )
    print("\n".join(lines))
    (out / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    mp.mp.dps = 48
    main()
