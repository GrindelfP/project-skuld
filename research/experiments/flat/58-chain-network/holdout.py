"""Out-of-family and fresh-cutoff checks with the locked wave schedule."""

import json
from data import batch, challenge
from run import fit, get_mirror_path

if __name__ == "__main__":
    out = get_mirror_path(__file__, "results")
    for task, fn in [("fresh", lambda axes: batch(axes, 71)), ("rational", challenge)]:
        result = fit(fn, 565, "full", "wave")
        (out / f"{task}-565-full.json").write_text(
            json.dumps(result, allow_nan=False) + "\n"
        )
