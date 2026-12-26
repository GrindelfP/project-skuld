"""Check additivity at the end of the complete training pipeline."""

import json
import numpy as np
from data import batch, challenge
from smooth import fit, get_mirror_path, SEEDS

if __name__ == "__main__":
    out = get_mirror_path(__file__, "results")
    seed = SEEDS[0]
    a = json.loads((out / f"smooth-80-{seed}-full.json").read_text())
    b = fit(challenge, seed, "full")
    c = fit(lambda axes: batch(axes, 80) + challenge(axes), seed, "full")
    assert len({tuple(row["initial"] for row in r["blocks"]) for r in (a, b, c)}) == 1
    y, z, total = (np.array(r["values"]) for r in [a, b, c])
    delta = (total - y - z) / total
    result = dict(rational=b, combined=c, relative_nonadditivity=delta.tolist())
    print(delta)
    (out / "superposition.json").write_text(json.dumps(result, allow_nan=False) + "\n")
