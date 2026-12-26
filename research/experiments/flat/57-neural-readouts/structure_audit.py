"""Diagnostic only. Encode the physical formula without fitting or sampling."""

import json
import re
import sys
from decimal import Decimal as D, getcontext
from pathlib import Path

import mpmath as mp
from readout import integrate

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from physics import M1, M2, M3, P1P1, P2P2, PP, D_R2
from utils.paths import get_mirror_path


def physical(cutoff):
    assert M1 == M2 == M3 and P1P1 == P2P2
    # Match the binary operations in physics.D_R2 before decimal promotion.
    p, q, mass = D(P1P1), D(PP), D(M1**2)
    cross = D(PP - P1P1 - P2P2)
    L = D(1 + cutoff).ln()
    # Each tuple encodes coefficients of (s², s, 1, d²) and the rate.
    return [
        (p - q / 4, -p, -mass, q / 4, L),
        (p / 2 - cross / 4, D(0), D(0), p / 2 + cross / 4, -L),
    ]


def encode(A, B, C, H, r):
    w = A.sqrt()
    b = B / (2 * w)
    return [(1 + (2 * r).exp()).sqrt() / 10, w, (-H).sqrt(), b, C - b * b, r]


def decode(params):
    k, w, v, b, h, r = map(D, params)
    z = 10 * k / (1 + (2 * r).exp()).sqrt()
    return (z * w * w, z * 2 * w * b, z * (b * b + h), -z * v * v, r)


def diagnose(out, cutoff):
    exact = physical(cutoff)
    params = [z for term in exact for z in encode(*term)]
    for i in [0, 1]:
        recovered = decode(params[6 * i : 6 * i + 6])
        assert max(abs(a - b) for a, b in zip(recovered, exact[i])) < D("1e-100")
    # Independent pointwise check of the signs and the binary constant convention.
    for x, y, u in [
        (D("0.1"), D("0.4"), D(".8")),
        (D(".5"), D(".5"), D(1)),
        (D(0), D(0), D(".3")),
    ]:
        t = (u * exact[0][-1]).exp() - 1
        with mp.workdps(120):
            d, r2 = [D(str(z)) for z in D_R2(mp.mpf(str(x)), mp.mpf(str(y)))]
        g = sum(
            (A * (x + y) ** 2 + B * (x + y) + C + H * (x - y) ** 2)
            * ((r * u).exp() - 1)
            for A, B, C, H, r in exact
        )
        assert abs(g + t * d + t / (1 + t) * r2) < D("1e-100")
    result = integrate(
        dict(
            method="formula-only",
            seed=None,
            mode="diagnostic",
            cutoff=cutoff,
            scale=10,
            params=params,
        )
    )
    errors = {}
    for path in sorted(out.glob(f"ridge-{cutoff}-*.json")):
        full, frozen = json.loads(path.read_text())
        assert full["mode"] == "full" and frozen["mode"] == "frozen"
        estimates = [decode(full["params"][i : i + 6]) for i in [0, 6]]
        errors[full["seed"]] = [
            str(max(abs(a[i] - b[i]) for a, b in zip(estimates, exact)))
            for i in range(5)
        ]
    assert len(errors) == 8
    result["max_abs_errors_by_seed_A_B_C_H_rate"] = errors
    return result


def main():
    getcontext().prec = 110
    out = get_mirror_path(__file__, "results")
    records = [diagnose(out, t) for t in [80, 63]]
    # Only now read the archived scores. Cap the report below reference resolution.
    summary = (out / "summary.md").read_text()
    for record in records:
        section = summary.split(f"## References, cutoff {record['cutoff']}\n")[1].split(
            "##"
        )[0]
        refs = re.findall(r"^\| I_(\d+) \| ([^ ]+) \| ([^ ]+) \|", section, re.M)
        assert [int(i) for i, _, _ in refs] == list(range(1, 9))
        assert all(D(delta) < D("1e-44") for _, _, delta in refs)
        errors = [
            abs(D(value) / D(ref) - 1)
            for value, (_, ref, _) in zip(record["values"], refs)
        ]
        digits = [min(D(40), -e.log10()) if e else D(40) for e in errors]
        record["digits_capped_at_40"] = list(map(str, digits))
        print(
            "capped digits min / mean / max", min(digits), sum(digits) / 8, max(digits)
        )
        assert min(digits) == 40
        print(
            "largest fitted coefficient errors",
            *[
                float(max(map(D, col)))
                for col in zip(*record["max_abs_errors_by_seed_A_B_C_H_rate"].values())
            ],
        )
    (out / "structure-audit.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
