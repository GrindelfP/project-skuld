"""External scoring only. Freeze predictions.json before running this file."""

import csv
import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.stats import t as student

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from utils.paths import get_mirror_path

CUTOFFS = (80.0, 76.5)
CHANNELS = [f"I_{k}" for k in range(1, 9)]


def load(blob):
    """Check the complete paired design before importing either reference."""
    runs = {}
    for row in json.loads(blob):
        T, seed, mode = row["T"], row["seed"], row["mode"]
        key = T, seed, mode
        if T not in CUTOFFS or type(seed) is not int or not isinstance(mode, str):
            raise ValueError(f"Invalid run {key}")
        if key in runs or not mode or not isinstance(row["values"], list):
            raise ValueError(f"Duplicate or malformed run {key}")
        # JSON numbers are round-tripped binary64. Quoted decimals retain precision.
        values = tuple(mp.mpf(x) for x in row["values"])
        if len(values) != len(CHANNELS) or not all(map(mp.isfinite, values)):
            raise ValueError(f"Invalid predictions for {key}")
        runs[key] = values
    seeds = sorted({s for _, s, _ in runs})
    modes = sorted({m for _, _, m in runs})
    if len(seeds) < 2 or not {"full", "frozen"}.issubset(modes):
        raise ValueError("Expected full and frozen predictions for multiple seeds")
    if set(runs) != set(product(CUTOFFS, seeds, modes)):
        raise ValueError("Expected every cutoff × seed × mode pair")
    return runs, seeds, modes


def reduced(T, order):
    """Integrate the even part in v = (alpha1-alpha2)/s analytically.

    For s = alpha1+alpha2 and q = t/(1+t), the exponent is h-K*v**2.
    Folding v onto [0,1] gives Jacobian s. Odd parts of alpha1 and alpha2
    vanish. The two remaining coordinates are s and log(1+t)/log(1+T).
    """
    from physics import M1, M2, M3, P1P1, P2P2, PP, PARAM_SETS

    params = [(a, b, m, m + 1) for m in (1, 2) for a, b in product(range(2), repeat=2)]
    if not (M1 == M2 == M3 and P1P1 == P2P2 and PARAM_SETS == params):
        raise ValueError(
            "This reduction requires the symmetric benchmark and its channel order"
        )
    # Reproduce the binary64 constants and parenthesized subtraction in D_R2.
    mass2, p, pp = map(mp.mpf, (M1**2, P1P1, PP))
    cross = 2 * p + mp.mpf(PP - P1P1 - P2P2)
    z, w = mp.gauss_quadrature(order, "legendre01")
    scale = mp.log1p(T)
    total = [mp.mpf(0)] * 8
    for u, wu in zip(z, w, strict=True):
        t = mp.expm1(scale * u)
        q = t / (1 + t)
        for s, ws in zip(z, w, strict=True):
            K = (q * cross - t * pp) * s**2 / 4
            h = -t * (mass2 + p * s * (1 - s)) - q * p * s**2 + K
            r = mp.sqrt(K)
            g = mp.sqrt(mp.pi) * mp.erf(r) / (2 * r)
            g2 = (g - mp.exp(-K)) / (2 * K)
            base = wu * ws * scale * q * s * mp.exp(h)
            for j, factor in enumerate((g, s * g / 2, s * g / 2, s**2 * (g - g2) / 4)):
                total[j] += base * factor
                total[j + 4] += base * factor * q
    return total


def references(T):
    """Check both quadrature refinements and cross-check the two formulas."""
    from benchmarks import meson_reference

    saved = meson_reference.T_MAX
    try:
        meson_reference.T_MAX = T
        direct = [meson_reference.physical_references(n) for n in (34, 44)]
    finally:
        meson_reference.T_MAX = saved
    folded = [reduced(T, n) for n in (64, 88)]
    diagnostics = {}
    for name, a, b, c, d in zip(CHANNELS, *direct, *folded, strict=True):
        if not all(mp.isfinite(x) and x > 0 for x in (a, b, c, d)):
            raise ArithmeticError(f"Invalid reference at T={T}, {name}")
        changes = dict(
            direct_change=abs(a / b - 1),
            reduced_change=abs(c / d - 1),
            disagreement=abs(b / d - 1),
        )
        if max(changes.values()) > mp.mpf("1e-20"):
            raise ArithmeticError(f"Unstable reference at T={T}, {name}: {changes}")
        diagnostics[name] = {
            k: mp.nstr(v, 35) for k, v in dict(direct=b, reduced=d, **changes).items()
        }
    return direct[1], diagnostics


def describe(d):
    return f"{d.min():.5f} / {d.mean():.5f} / {d.max():.5f}"


def paired(delta):
    per_seed = delta.mean(axis=1)
    avg, sd = per_seed.mean(), per_seed.std(ddof=1)
    margin = student.ppf(0.975, len(per_seed) - 1) * sd / np.sqrt(len(per_seed))
    return f"{avg:.5f} ± {sd:.5f} [{avg - margin:.5f}, {avg + margin:.5f}]"


def evaluate(runs, T, seeds, modes, ref, table):
    lines = [
        f"## T = {T:g}",
        "",
        "| Mode | Relative digits, min / mean / max | Worst relative error | ≥10 digits |",
        "|---|---|---|---|",
    ]
    scores = {}
    for mode in modes:
        rows = []
        for seed in seeds:
            errors = [
                abs(v / r - 1) for v, r in zip(runs[T, seed, mode], ref, strict=True)
            ]
            if min(errors) <= mp.mpf("1e-19"):
                raise ArithmeticError(
                    "Error near the reference tolerance. Refine both references first."
                )
            d = np.array([float(-mp.log10(e)) for e in errors])
            rows.append(d)
            table.append([T, seed, mode, *d, d.min(), d.mean(), d.max()])
        d = scores[mode] = np.stack(rows)
        lines.append(
            f"| {mode} | {describe(d)} | {10.0 ** (-d.min()):.7g} | {(d >= 10).sum()}/{d.size} |"
        )
    full = scores.pop("full")
    lines += [
        "",
        "| Control | Paired S ± SD [95% CI] | Wins | S with full capped at 12 digits ± SD [95% CI] |",
        "|---|---|---|---|",
    ]
    for mode, control in scores.items():
        diff = full - control
        guard = np.minimum(full, 12) - control
        lines.append(
            f"| {mode} | {paired(diff)} | {(diff > 0).sum()}/{diff.size} | {paired(guard)} |"
        )
    lines += [
        "",
        "| Integral | Full digits, min / mean / max | Worst relative error | Mean gain vs frozen |",
        "|---|---|---|---|",
    ]
    for i, name in enumerate(CHANNELS):
        d = full[:, i]
        gain = (d - scores["frozen"][:, i]).mean()
        lines.append(
            f"| {name} | {describe(d)} | {10.0 ** (-d.min()):.7g} | {gain:.5f} |"
        )
    return lines + [""]


def main():
    out = get_mirror_path(__file__, "results")
    source = out / "predictions.json"
    blob = source.read_bytes()
    runs, seeds, modes = load(blob)
    lines = [
        "# External evaluation",
        "",
        f"SHA-256 of predictions.json is `{hashlib.sha256(blob).hexdigest()}`.",
        f"Seeds are {seeds}. Each paired Student interval uses the seed means over eight dependent channels.",
        "The intervals are descriptive. The capped comparison discounts near-roundoff gains by the full network.",
        "Both reference checks use 55 decimal digits of arithmetic and the binary constants from physics.py.",
        "Relative changes under refinement and between formulas are empirical diagnostics, not rigorous bounds.",
        "",
    ]
    table = [["T", "seed", "mode", *CHANNELS, "min", "mean", "max"]]
    audit = {}
    for T in CUTOFFS:
        ref, audit[T] = references(T)
        section = evaluate(runs, T, seeds, modes, ref, table)
        changes = [
            max(float(r[k]) for r in audit[T].values())
            for k in ("direct_change", "reduced_change", "disagreement")
        ]
        section[2:2] = [
            f"Maximum relative changes under refinement are {changes[0]:.3g} "
            f"for the physical simplex (orders 34, 44) and {changes[1]:.3g} "
            f"for the erf reduction (orders 64, 88). "
            f"The two finer estimates differ by at most {changes[2]:.3g} in relative terms.",
            "",
        ]
        lines.extend(section)
    if source.read_bytes() != blob:
        raise RuntimeError("Predictions changed during evaluation")
    (out / "references.json").write_text(json.dumps(audit, indent=2) + "\n")
    with (out / "digits.csv").open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(table)
    report = "\n".join(lines)
    (out / "summary.md").write_text(report)
    print(report)


if __name__ == "__main__":
    with mp.workdps(55):
        main()
