"""Extra precision verification on fixed weights. Never used to correct predictions."""

import ctypes as ct
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import tempfile
import mpmath as mp
import numpy as np
from algebra import coefficients
from run import get_mirror_path


def limbs(vals):
    hi = np.array(vals, dtype=float)
    lo = np.array(np.asarray(vals, dtype=object) - hi, dtype=float)
    return np.ascontiguousarray(np.stack([hi, lo], axis=-1))


def verify(job):
    path, binary = job
    mp.mp.dps = 55
    blob = path.read_bytes()
    rec = json.loads(blob)
    p = rec["models"]["full"]["weights"]
    poly = coefficients(p, True)
    if poly.shape != (5, 5, 18):
        raise ValueError("Unexpected coefficient layout for C++ kernel")
    scale = mp.exp(poly[0, 0, 0])
    poly[0, 0, 0] = mp.mpf(0)
    W = []
    n = 320
    for a, b in zip(p[1:4], p[4:7]):
        a, b = mp.mpf(a), mp.mpf(b)
        scale *= mp.beta(a + 1, b + 1)
        m = [mp.mpf(1), (a - b) / (a + b + 2)]
        for j in range(1, n - 1):
            m.append(
                (2 * (a - b) * m[j] + (j - a - b - 2) * m[j - 1]) / (j + a + b + 2)
            )
        W += m
    lib = ct.CDLL(str(binary))
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.extended.argtypes = [arr, arr, ct.c_int, ct.c_double, arr]
    result = np.zeros(2)
    order = lib.extended(limbs(poly), limbs(W), n, 1e-24, result)
    if order < 0:
        raise ArithmeticError(order)
    return dict(
        file_hash=hashlib.sha256(blob).hexdigest(),
        degree=order,
        value=str(scale * mp.fsum(result)),
    )


if __name__ == "__main__":
    out = get_mirror_path(__file__, "results")
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "extended.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        with ProcessPoolExecutor(2) as pool:
            results = []
            for row in pool.map(
                verify, [(f, lib) for f in sorted(out.glob("fit-*.json"))]
            ):
                results.append(row)
                if len(results) % 8 == 0:
                    print(len(results), flush=True)
    (out / "extended.json").write_text(json.dumps(results, indent=2) + "\n")
