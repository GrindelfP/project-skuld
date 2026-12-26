"""Open references only after verifying the complete prediction set."""

import csv
import hashlib
import json
from itertools import product
import mpmath as mp
import numpy as np
from scipy.stats import t
from run import MODES, SEEDS, CUTOFFS, get_mirror_path
from physics import PARAM_SETS

ARMS = (*MODES, "directions")


def load(out):
    def read(name):
        return json.loads((out / name).read_text())

    ext = read("extended.json")
    extra = {r["file_hash"]: mp.mpf(r["value"]) for r in ext}
    assert len(extra) == len(ext) == 64
    runs = {}
    first = {}
    delta = []
    for row in read("predictions.json") + read("stress.json"):
        T, s, c, m = [row[k] for k in ("T", "seed", "channel", "mode")]
        stem = f"{T}-{s}-{c}.json"
        source = (out / ("fit-" + stem)).read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        first[T, s, c] = len(json.loads(source)["attempts"]) == 1
        if m == "directions":
            blob = (out / ("directions-" + stem)).read_bytes()
            assert json.loads(blob)["source"] == digest
        else:
            blob = source
        assert hashlib.sha256(blob).hexdigest() == row["file_hash"]
        a, b = row["readouts"]
        assert (a["tol"], b["tol"]) == (1e-16, 1e-21)
        val = mp.mpf(b["value"])
        assert mp.isfinite(val) and val > 0
        guard = max(1e-12, 2 * b["relative_truncation"] + row["change"])
        if m == "full":
            change = float(abs(extra.pop(digest) / val - 1))
            delta.append(change)
            guard += change
            assert guard < 1e-11
        assert (T, s, c, m) not in runs
        runs[T, s, c, m] = (val, guard)
    assert not extra and set(runs) == set(product(CUTOFFS, SEEDS, range(8), ARMS))
    print("largest extended change", max(delta), flush=True)
    return runs, first, max(delta)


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
        low, high = [meson_reference.physical_references(n) for n in [38, 48]]
        if max(abs(x / y - 1) for x, y in zip(low, high)) > mp.mpf("1e-28"):
            raise ValueError("Reference unstable")
        return high
    finally:
        meson_reference.T_MAX = saved


def interval(d):
    mean = d.mean()
    sd = d.std(ddof=1)
    margin = sd * t.ppf(0.975, len(d) - 1) / np.sqrt(len(d))
    return mean, sd, mean - margin, mean + margin


def describe(v):
    return f"{v.min():.4f} / {v.mean():.4f} / {v.max():.4f}"


def report(out):
    runs, first, change = load(out)
    lines = [
        "# Paired evaluation",
        "",
        f"Maximum relative change on extended readout {change:.3g}.",
        "Digits are relative. Each triple gives minimum / mean / maximum.",
        "Intervals use four paired seed means. Guarded comparisons floor full errors at 1e-11 and favor controls.",
        "",
    ]
    table = [
        ["T", "seed", "mode", *[f"I_{i + 1}" for i in range(8)], "min", "mean", "max"]
    ]
    passed = True
    for T in CUTOFFS:
        ref = references(out, T)
        assert len(ref) == 8
        lines.extend(
            [
                f"## T = {T}",
                "",
                "|Channel|Reference|Full digits|Worst relative error|",
                "|---|---|---|---|",
            ]
        )
        scores = {}
        guarded = {}
        for m in ARMS:
            errors, guards = np.array(
                [
                    [
                        (float(abs(v / ref[c] - 1)), u)
                        for c in range(8)
                        for v, u in [runs[T, s, c, m]]
                    ]
                    for s in SEEDS
                ]
            ).transpose(2, 0, 1)
            assert np.all(errors > 0) and np.all(np.isfinite(errors))
            d = scores[m] = -np.log10(errors)
            if m == "full":
                guarded[m] = -np.log10(np.maximum(errors + guards, 1e-11))
                passed &= bool(guarded[m].min() >= 10)
                for i, x in enumerate(ref):
                    lines.append(
                        f"|I_{i + 1}|{mp.nstr(x, 26)}|{describe(d[:, i])}|{errors[:, i].max():.5g}|"
                    )
            else:
                assert np.all(errors > guards)
                guarded[m] = -np.log10(errors - guards)
            for s, row in zip(SEEDS, d):
                table.append([T, s, m, *row, row.min(), row.mean(), row.max()])
        lines += [
            "",
            f"Full digits {describe(scores['full'])}",
            "",
            "|Control|Digits|Wins for full|S|SD|95% CI|Guarded S|Guarded CI|First start S|",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        ok = np.array([[first[T, s, c] for c in range(8)] for s in SEEDS])
        gains = []
        for m in ARMS[1:]:
            diff = scores["full"] - scores[m]
            a, b, lower, h = interval(diff.mean(axis=1))
            g, _, gl, gh = interval((guarded["full"] - guarded[m]).mean(axis=1))
            passed &= bool(min(a, g) >= 1 and min(lower, gl) > 0)
            lines.append(
                f"|{m}|{describe(scores[m])}|{(diff > 0).sum()}/32|{a:.4f}|{b:.4f}|[{lower:.4f}, {h:.4f}]|{g:.4f}|[{gl:.4f}, {gh:.4f}]|{diff[ok].mean():.4f}|"
            )
            gains.append(
                "|" + m + "|" + "|".join(f"{d:.4f}" for d in diff.mean(axis=0)) + "|"
            )
        lines += [
            "",
            f"First-start subset size {ok.sum()}/32. Mean paired gains by channel follow.",
            "",
            "|Control|I_1|I_2|I_3|I_4|I_5|I_6|I_7|I_8|",
            "|---|" + "---|" * 8,
            *gains,
            "",
        ]
    lines.append(f"Numerical gate passed = {passed}")
    with (out / "digits.csv").open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(table)
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if not passed:
        raise ValueError("Numerical gate failed")


if __name__ == "__main__":
    with mp.workdps(62):
        report(get_mirror_path(__file__, "results"))
