"""Train one neural primitive and return its eight finite-cutoff estimates."""

import argparse
import math

from run import SEEDS, fit


def integrate(cutoff=80.0, seed=SEEDS[0]):
    """Retrain on a single cutoff. Only the two cutoffs in the protocol were validated."""
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff must be positive and finite")
    forecast, _, _ = fit((float(cutoff), seed, "full"))
    return forecast["values"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff", type=float, default=80.0)
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    options = parser.parse_args()
    for i, value in enumerate(integrate(options.cutoff, options.seed), 1):
        print(f"I_{i} = {value:.17g}")
