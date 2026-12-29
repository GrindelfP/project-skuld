"""Prepare, fit, compare and seal direct predictions. No test labels here."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from utils.paths import get_mirror_path
from cases import CENTER, SCALE, EXPAND, encode, splits
from labels import labels
from model import evaluate, matrices, predict, start
from optimize import MASKS, optimize

SEEDS = (1163, 2371, 3541, 4721, 5843, 6971)
HOLDOUT = ("legacy", "test", "gap", "corners")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(file, obj):
    file.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")


def stats(pred, truth):
    d = -np.log10(np.maximum(abs((pred - truth) / truth), np.finfo(float).eps))
    return [float(d.min()), float(d.mean()), float(d.max())]


def setup(directory):
    cases = splits()
    dev = np.vstack((cases["train"], cases["validation"]))
    pilot = CENTER + 2 * (dev - CENTER)
    hold = np.vstack([cases[k] for k in HOLDOUT])
    assert (
        np.min(np.linalg.norm(hold[:, None, :] - np.vstack([dev, pilot]), axis=-1))
        > 1e-9
    )
    data = {}
    checks = {}
    for key in ("train", "validation"):
        y = labels(key)
        checks[key] = stats(y, labels(key, 56))
        data[key] = y
    print("Label agreement, min/mean/max with machine floor", checks, flush=True)
    np.savez(directory / "development.npz", **data, inputs=dev)
    save(
        directory / "setup.json",
        {
            "order_40_vs_56": checks,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "seeds": SEEDS,
            "sources": {
                p.name: digest(p.read_bytes())
                for p in Path(__file__).parent.iterdir()
                if p.name
                in (
                    "model.py",
                    "network.py",
                    "protocol.md",
                    "optimize.py",
                    "fit.py",
                    "cases.py",
                    "labels.py",
                    "experiment.py",
                )
            },
        },
    )


def package(values):
    sizes = [len(splits()[k]) for k in HOLDOUT]
    assert values.shape == (sum(sizes), 8)
    return {
        key: v.tolist()
        for key, v in zip(HOLDOUT, np.split(values, np.cumsum(sizes)[:-1]), strict=True)
    }


def fit_one(job):
    directory, seed, mode = job
    cases = splits()
    params = np.vstack([cases[k] for k in HOLDOUT])
    x, vx = encode(cases["train"]), encode(cases["validation"])
    with np.load(directory / "development.npz") as dev:
        assert np.array_equal(
            dev["inputs"], np.vstack([cases["train"], cases["validation"]])
        )
        y, vy = dev["train"] / SCALE, dev["validation"] / SCALE
    initial = start(seed)
    begin = time.perf_counter()
    if mode == "controls":
        from controls import fit_controls

        rows = fit_controls(
            x, y, vx, vy, encode(params), initial, start(seed, True), seed == SEEDS[0]
        )
        results = [
            dict(
                seed=0 if name.startswith("poly") else seed,
                mode=name,
                values=package((out * SCALE)[:, EXPAND]),
                meta=meta,
            )
            for name, (out, meta) in rows.items()
        ]
        print(seed, "controls", round(time.perf_counter() - begin, 2), flush=True)
        return results
    before = digest(b"".join(w.tobytes() for w in matrices(initial)))
    trained, hist = optimize(x, y, initial, mode)
    seconds = time.perf_counter() - begin
    assert before == digest(b"".join(w.tobytes() for w in matrices(initial)))
    changes = [
        int(np.count_nonzero(a != b))
        for a, b in zip(matrices(initial), matrices(trained), strict=True)
    ]
    assert [v > 0 for v in changes] == MASKS[mode] * 2
    tag = f"{mode}-{seed}"
    weights = {
        f"w{i}_{j}": w
        for i, (branch, _, _) in enumerate(trained)
        for j, w in enumerate(branch)
    }
    np.savez(directory / (tag + ".npz"), **weights)
    save(directory / (tag + ".json"), hist)
    meta = dict(
        initial_sha256=before,
        changes=changes,
        seconds=seconds,
        validation=stats(evaluate(vx, trained), vy),
        train=stats(evaluate(x, trained), y),
    )
    print(seed, mode, round(seconds, 2), meta["validation"], flush=True)
    return [
        dict(seed=seed, mode=mode, meta=meta, values=package(predict(params, trained)))
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "neural", "controls", "seal"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    directory = get_mirror_path(__file__, "results")
    if (directory / "predictions.json").exists():
        raise FileExistsError(
            "Sealed predictions already exist. Use a clean checkout for a fresh run."
        )
    if args.command == "prepare":
        setup(directory)
    elif args.command == "seal":
        runs = []
        for group in ["neural", "controls"]:
            runs.extend(json.loads((directory / (group + ".json")).read_text()))
        assert len({(row["mode"], row["seed"]) for row in runs}) == len(runs)
        for seed in SEEDS:
            selected = [r for r in runs if r["seed"] == seed and r["mode"] in MASKS]
            assert (
                len(selected) == len(MASKS)
                and len({r["meta"]["initial_sha256"] for r in selected}) == 1
            )
        preds = dict(cases={k: splits()[k].tolist() for k in HOLDOUT}, runs=runs)
        save(directory / "predictions.json", preds)
        print(digest((directory / "predictions.json").read_bytes()))
    else:
        jobs = [
            (directory, seed, mode)
            for mode in (MASKS if args.command == "neural" else ["controls"])
            for seed in SEEDS
        ]
        with ProcessPoolExecutor(args.workers) as pool:
            results = [r for group in pool.map(fit_one, jobs) for r in group]
        save(directory / (args.command + ".json"), results)


if __name__ == "__main__":
    main()
