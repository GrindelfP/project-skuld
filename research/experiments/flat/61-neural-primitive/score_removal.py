"""Validate the matches and score only the retrospective removal controls."""

import csv
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

import mpmath as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from utils.paths import get_mirror_path
from dynamics import system
from network import predict, residual, STEPS
from run import SEEDS, LIMITS, setup, digest
from removal import dictionary, folded, defect, matrix
from score import CHANNELS, describe, paired


def check_fold(seed):
    """Test the identical initial fields, residuals and coefficient Jacobian."""
    x, p, batches = setup(seed)
    knots = x[:7]
    h, dh = dictionary(knots, np.hstack(p[:-2:2]))
    B = folded(p)
    np.testing.assert_allclose(h @ B, predict(knots, p, "plain"), atol=1.0e-13)
    R, D, F = s = system(knots, LIMITS[0])
    np.testing.assert_allclose(
        defect(h, dh, B, s), residual(knots, p, s, "plain"), atol=1.0e-12
    )
    # Exact linear identity with an arbitrary coefficient displacement.
    d = np.random.default_rng(seed + 1).normal(size=B.shape)
    np.testing.assert_allclose(
        defect(h, dh, B + d, s) - defect(h, dh, B, s),
        matrix(h, dh, R, D) @ d.ravel(),
        rtol=1.0e-11,
        atol=1.0e-11,
    )
    from dictionary_ls import dictionary as qr_dictionary

    v, dv = qr_dictionary(knots, np.hstack(p[:-2:2]))
    np.testing.assert_array_equal(h, np.roll(v, -1, axis=1))
    np.testing.assert_array_equal(dh, np.roll(dv, -1, axis=1))
    return digest(p), digest([x, batches])


def metrics(values, ref, num, scale):
    digits = []
    bounds = []
    for val, key, (lo, hi) in zip(values, CHANNELS, num, strict=True):
        target = mp.mpf(ref[key]["direct"])
        assert 0 < lo <= target * scale <= hi
        digits.append(float(-mp.log10(abs(mp.mpf(val) / target - 1))))
        v = Fraction(val) * scale
        upper = max(abs(v - lo), abs(v - hi)) / lo
        bounds.append(-((-upper.numerator * 10**24) // upper.denominator))
    return np.array(digits), max(bounds)


def upper_label(n):
    with localcontext() as ctx:
        ctx.rounding = ROUND_CEILING
        return f"{Decimal(n).scaleb(-24):.4E}"


def main():
    out = get_mirror_path(__file__, "results")
    seal = json.loads((out / "enclosures.json").read_bytes())
    primary = (out / "predictions.json").read_bytes()
    assert sha256(primary).hexdigest() == seal["sha256"]
    full = {(r["T"], r["seed"]): r for r in json.loads(primary) if r["mode"] == "full"}
    archives = {
        (r["T"], r["seed"]): r
        for r in json.loads((out / "training.json").read_bytes())["runs"]
        if r["mode"] == "full"
    }
    refs = json.loads((out / "references.json").read_bytes())
    expected = [(T, s) for T in LIMITS for s in SEEDS]
    checks = {s: check_fold(s) for s in SEEDS}
    samples = {"full": {k: v["values"] for k, v in full.items()}}
    samples["polynomial"] = {
        (r["T"], r["seed"]): r["values"]
        for r in json.loads(primary)
        if r["mode"] == "polynomial"
    }
    ranks = []
    for mode in ("coefficients", "zero", "dictionary_ls"):
        data = json.loads((out / f"removal_{mode}.json").read_bytes())
        assert [(r["T"], r["seed"]) for r in data] == expected
        samples[mode] = {}
        for r in data:
            k = r["T"], r["seed"]
            assert r["mode"] == mode
            assert (
                (r["start"], r["points"])
                == checks[k[1]]
                == (archives[k]["start"], archives[k]["points"])
            )
            if mode != "dictionary_ls":
                assert len(r["stats"]["history"]) == sum(STEPS)
            else:
                ranks.append(r["stats"]["dictionary_rank"])
            samples[mode][k] = r["values"]
    trace = json.loads((out / "removal_trace.json").read_bytes())
    assert [(r["T"], r["seed"]) for r in trace] == expected
    for r in trace:
        k = r["T"], r["seed"]
        for j, a in enumerate(r["stages"], 1):
            assert j - 1 == a["group"]
            for key in ("actual", "affine"):
                samples.setdefault(f"{key}_{j}", {})[k] = a[key]
        np.testing.assert_allclose(
            r["stages"][-1]["actual"], full[k]["values"], rtol=1.0e-13, atol=1.0e-14
        )

    lines = [
        "# Removal audit",
        "",
        "These are retrospective comparisons on the original problems. The benchmark was already known.",
        f"Original prediction SHA-256 is `{seal['sha256']}`. All seed, point and batch hashes match.",
        "Both iterative fits use the same initial dictionary. The coefficients run starts from the folded initial linear model, zero starts from zero. The affine diagnostics use realized displacements.",
        f"QR retained {min(ranks)} to {max(ranks)} columns including the constant. Both iterative controls kept all 435.",
        "Error bounds use the original binary-constant enclosures and are rounded up. The CSV gives integer multiples of 1e-24.",
        "The paired differences are computed over six seed averages. Near-roundoff raw digits are descriptive.",
        "The stage estimates use endpoints in a 2049-point evaluation. Floating-point rounding may differ from a two-point pass.",
        "",
    ]
    table = [
        [
            "T",
            "seed",
            "mode",
            *CHANNELS,
            "min",
            "mean",
            "max",
            "worst_relative_error_upper_in_1e-24",
        ]
    ]
    for T in LIMITS:
        lines.extend(
            [
                f"## T = {T:g}",
                "",
                "| Fit or stage | Min / mean / max relative digits | ≥10 digits | Error bound | Full minus control ± SD [95% CI] |",
                "|---|---|---|---|---|",
            ]
        )
        for mode, runs in samples.items():
            rows = []
            upper = 0
            for seed in SEEDS:
                v = runs[T, seed]
                d, err = metrics(
                    v, refs[str(T)], seal["numerators"][str(T)], seal["denominator"]
                )
                table.append([T, seed, mode, *d, d.min(), d.mean(), d.max(), err])
                upper = max(upper, err)
                rows.append(d)
            d = np.stack(rows)
            if mode == "full":
                original = d
            effect = (
                paired(original - d)
                if mode in ("coefficients", "zero", "dictionary_ls", "polynomial")
                else "—"
            )
            lines.append(
                f"| {mode} | {describe(d)} | {np.sum(d >= 10)}/{d.size} | {upper_label(upper)} | {effect} |"
            )
        lines.extend(
            [
                "",
                "| Stage | Median RMS before | Median RMS after | Median RMS affine | Relative defect min / median / max |",
                "|---|---|---|---|---|",
            ]
        )
        for j in range(len(STEPS)):
            a = [r["stages"][j] for r in trace if r["T"] == T]
            rms = [
                np.median([r[k] for r in a]) for k in ("before", "after", "affine_rms")
            ]
            rel = [r["relative_defect"] for r in a]
            lines.append(
                f"| {j + 1} | {rms[0]:.4g} | {rms[1]:.4g} | {rms[2]:.4g} | {min(rel):.4g} / {np.median(rel):.4g} / {max(rel):.4g} |"
            )
        lines.append("")
    with (out / "removal_digits.csv").open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(table)
    report = "\n".join(lines)
    (out / "removal.md").write_text(report)
    print(report)


if __name__ == "__main__":
    with mp.workdps(55):
        main()
