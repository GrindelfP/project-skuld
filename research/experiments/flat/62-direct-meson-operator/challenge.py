"""Post-test stress sample. Pick points using model disagreement only, then score."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from utils.paths import get_mirror_path
from cases import decode, encode, splits, UNIQUE
from model import load, predict

SEEDS = (1163, 2371, 3541, 4721, 5843, 6971)


def sample(directory):
    rng = np.random.default_rng(6293453)
    random = rng.uniform(-1, 1, (64, 2))
    pool = rng.uniform(-1, 1, (150000, 2))
    for i in range(4):
        pool[5000 * i : 5000 * (i + 1), i // 2] = (-1.0, 1.0)[i % 2]
    models = [load(directory / f"full-{s}.npz") for s in SEEDS]
    scores = []
    for batch in np.array_split(pool, 60):
        values = np.stack([predict(decode(batch), m) for m in models])
        scores.append(np.max(np.ptp(values, axis=0) / np.mean(values, axis=0), axis=1))
    disagreement = np.concatenate(scores)
    selected = []
    for index in np.argsort(-disagreement):
        x = pool[index]
        if (
            selected
            and np.min(np.max(np.abs(np.asarray(selected) - x), axis=1)) < 0.115
        ):
            continue
        selected.append(x)
        if len(selected) == 64:
            break
    assert len(selected) == 64
    new = decode(np.vstack([selected, random]))
    sets = splits()
    old = np.vstack(
        [
            *sets.values(),
            decode(2 * encode(sets["train"])),
            decode(2 * encode(sets["validation"])),
        ]
    )
    assert np.min(np.linalg.norm(new[:, None, :] - old, axis=-1)) > 1e-10
    assert np.unique(new, axis=0).shape == new.shape
    return {
        "pairs": new.tolist(),
        "predictions": {
            str(s): predict(new, m).tolist() for s, m in zip(SEEDS, models, strict=True)
        },
        "max_pool_relative_spread": float(np.max(disagreement)),
    }


def assess(data):
    from reference import certified
    from score import metrics

    refs = [certified(m, q) for m, q in data["pairs"]]
    records = []
    for seed, y in data["predictions"].items():
        for j, (row, (lo, hi)) in enumerate(zip(y, refs, strict=True)):
            vals = [metrics(v, a, b) for v, a, b in zip(row, lo, hi, strict=True)]
            records.append(
                dict(
                    seed=seed,
                    case=j,
                    group="spread" if j < 64 else "random",
                    digits=[v["digits"] for v in vals],
                    upper=[v["relative_error_upper"] for v in vals],
                )
            )
    groups = {}
    for group in ("spread", "random"):
        chosen = [r for r in records if r["group"] == group]
        d = np.array([r["digits"] for r in chosen])
        worst = max((v for r in chosen for v in r["upper"]), key=float)
        groups[group] = {
            "all8": [float(d.min()), float(d.mean()), float(d.max())],
            "unique6": [
                float(d[:, UNIQUE].min()),
                float(d[:, UNIQUE].mean()),
                float(d[:, UNIQUE].max()),
            ],
            "worst_upper": worst,
        }
    return {
        "intervals": [[[str(v) for v in end] for end in pair] for pair in refs],
        "records": records,
        "groups": groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    directory = get_mirror_path(__file__, "results")
    path = directory / "challenge.json"
    if not args.sha256:
        with path.open("x") as f:
            json.dump(sample(directory), f, allow_nan=False)
        print(hashlib.sha256(path.read_bytes()).hexdigest())
    else:
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != args.sha256:
            raise ValueError("Challenge hash mismatch")
        result = assess(json.loads(blob))
        result["sha256"] = args.sha256
        with (directory / "challenge-score.json").open("x") as f:
            json.dump(result, f, allow_nan=False)
        print(result["groups"])


if __name__ == "__main__":
    main()
