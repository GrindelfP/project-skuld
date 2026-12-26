"""Apply the same algebraic readout to complete sets of frozen and trained parameters."""

from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
import json
import hashlib
from pathlib import Path
import subprocess
import tempfile
from algebra import coefficients, integrate
from run import MODES, SEEDS, CUTOFFS, get_mirror_path


def evaluate(job):
    path, mode, binary = job
    blob = path.read_bytes()
    r = json.loads(blob)
    p = r["models"][mode]["weights"]
    poly = coefficients(p)
    if poly.shape != (5, 5, 18):
        raise ValueError("Unexpected coefficient layout for C++ kernel")
    norm = float(abs(poly).sum() - abs(poly[0, 0, 0]))
    lib = ct.CDLL(str(binary))
    values = []
    for tol in [1e-16, 1e-21]:
        value, stats = integrate(poly, p, lib, tol)
        integral, loss, current, n = stats
        # Bound the omitted series using the remaining l1 mass at this order.
        ratio = norm / (n + 1)
        assert ratio < 1 and integral > 0
        rel = (loss + (loss + current) * ratio / (1 - ratio)) / integral
        values.append(
            dict(tol=tol, value=value, degree=int(n), relative_truncation=rel)
        )
    delta = abs(values[0]["value"] / values[1]["value"] - 1)
    return dict(
        T=r["T"],
        seed=r["seed"],
        channel=r["channel"],
        mode=mode,
        norm=norm,
        file_hash=hashlib.sha256(blob).hexdigest(),
        change=delta,
        readouts=values,
    )


def main():
    out = get_mirror_path(__file__, "results")
    jobs = []
    for T in CUTOFFS:
        for seed in SEEDS:
            for channel in range(8):
                path = out / f"fit-{T}-{seed}-{channel}.json"
                r = json.loads(path.read_text())
                assert (r["T"], r["seed"], r["channel"]) == (T, seed, channel)
                assert set(r["models"]) == set(MODES)
                for mode in MODES:
                    jobs.append((path, mode))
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
        with ProcessPoolExecutor(5) as pool:
            results = []
            for row in pool.map(evaluate, [(path, mode, lib) for path, mode in jobs]):
                results.append(row)
                if len(results) % 32 == 0:
                    print(len(results), flush=True)
    (out / "predictions.json").write_text(
        json.dumps(results, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
