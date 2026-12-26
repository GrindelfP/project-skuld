"""Stress control with double budget. Freeze only the spatial directions."""

import hashlib
import json
import tempfile
import subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from network import fit, forward, data, mask
from problem import samples, oracle
from readout import evaluate
from run import get_mirror_path


def stress(job):
    path, lib = job
    blob = path.read_bytes()
    row = json.loads(blob)
    T, seed, c = row["T"], row["seed"], row["channel"]
    rng = np.random.default_rng([seed, c, T])
    x, v = samples(rng, 768), samples(rng, 1536)
    y, test = [np.log(oracle(pts, T)[:, c]) for pts in (x, v)]
    assert (
        hashlib.sha256(
            x.tobytes() + v.tobytes() + y.tobytes() + test.tobytes()
        ).hexdigest()
        == row["data_hash"]
    )
    p0 = np.array(row["initial"])
    p, hist = fit(data(x), y, p0, "directions", 270)
    lock = ~mask("directions")
    assert (p[lock] == p0[lock]).all()
    record = dict(
        T=T,
        seed=seed,
        channel=c,
        source=hashlib.sha256(blob).hexdigest(),
        models=dict(
            directions=dict(
                weights=p.tolist(),
                history=hist,
                validation_max=float(max(abs(forward(p, data(v)) - test))),
            )
        ),
    )
    dest = path.with_name(path.name.replace("fit-", "directions-"))
    dest.write_text(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
    return evaluate((dest, "directions", lib))


if __name__ == "__main__":
    out = get_mirror_path(__file__, "results")
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "algebra.so"
        subprocess.run(
            [
                "c++",
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("multiply.cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        with ProcessPoolExecutor(4) as pool:
            results = []
            for row in pool.map(
                stress, [(path, lib) for path in sorted(out.glob("fit-*.json"))]
            ):
                results.append(row)
                if len(results) % 8 == 0:
                    print(len(results), flush=True)
    (out / "stress.json").write_text(
        json.dumps(results, allow_nan=False, indent=2) + "\n"
    )
