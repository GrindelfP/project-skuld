"""Independent numerical audit of all supervised labels. Does not alter the models."""

from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from utils.paths import get_mirror_path
from cases import UNIQUE, splits
from reference import certified
from score import metrics


def main():
    directory = get_mirror_path(__file__, "results")
    report = {}
    with np.load(directory / "development.npz") as archive:
        for split in ("train", "validation"):
            rows = []
            for (m, q), values in zip(splits()[split], archive[split], strict=True):
                lo, hi = certified(m, q)
                data = [
                    metrics(float(v), lo[k], hi[k])
                    for k, v in zip(UNIQUE, values, strict=True)
                ]
                rows.append([d["relative_error_upper"] for d in data])
            errors = np.asarray(rows, dtype=float)
            d = -np.log10(errors)
            digits = [float(d.min()), float(d.mean()), float(d.max())]
            print(split, digits, flush=True)
            report[split] = {
                "bounds_min_mean_max_digits": digits,
                "worst_relative_error_upper": max(
                    (v for row in rows for v in row), key=Decimal
                ),
            }
            assert Fraction(report[split]["worst_relative_error_upper"]) < Fraction(
                1, 10**12
            )
    (directory / "labels-audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
