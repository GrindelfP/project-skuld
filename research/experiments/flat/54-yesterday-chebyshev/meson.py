"""Fit a bank of four-qubit primitives to pointwise meson data using Yesterday."""
import argparse
import csv
from decimal import Decimal, localcontext
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

RESEARCH = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RESEARCH))

from physics import PARAM_SETS, T_MAX, integrand_transformed
from utils.paths import get_mirror_path


DEFAULT_JAR = (Path.home() / "deep-storage/code/apps/yesterday-library"
               / "yesterday-quantum-simulator/target/yesterday-1.0.0.jar")


class Yesterday:
    def __init__(self, jar, build):
        bridge = Path(build) / "bridge.jar"
        subprocess.run(["kotlinc", str(Path(__file__).with_name("Yesterday.kt")),
                        "-jvm-target", "21", "-classpath", str(jar),
                        "-include-runtime", "-d", str(bridge)], check=True)
        self.command = ["java", "-Xmx512m", "-cp", os.pathsep.join(map(str, (bridge, jar))),
                        "YesterdayKt"]
        self.calls = 0

    def query(self, action, payload, shape):
        result = subprocess.run([*self.command, action], input=payload,
                                stdout=subprocess.PIPE, check=True)
        values = np.frombuffer(result.stdout, dtype=">f8").astype(float).reshape(shape)
        if not np.isfinite(values).all():
            raise ArithmeticError(f"Invalid Yesterday output in {action}")
        return values

    def features(self, u, degree):
        header = struct.pack(">ii", len(u), degree)
        self.calls += 2 * len(u) * degree
        result = self.query("features", header + u.astype(">f8").tobytes(), (len(u), degree))
        # Check shift sign and chain rule against the first two U polynomials.
        np.testing.assert_allclose(result[:, 0], 1.0, atol=1e-11, rtol=0)
        np.testing.assert_allclose(result[:, 1], 4 * u - 2, atol=1e-11, rtol=0)
        return result

    def readout(self, coefficients):
        # Any even degree cancels identically between opposing faces.
        active = coefficients[::2, ::2, ::2, :]
        indices = 2 * np.indices(active.shape[:3]).reshape(3, -1).T + 1
        weights = active.reshape(len(indices), -1)
        # Share a scale across all eight channels of a mode. Zero modes
        # contribute exactly zero. The angle solution is a reparametrised LS fit.
        scale = np.max(np.abs(weights), axis=1, keepdims=True)
        ratio = np.divide(weights, scale, out=np.zeros_like(weights), where=scale > 0)
        angles = np.arccos(np.clip(ratio, -1, 1))
        records = np.empty(len(indices), dtype=[("ijk", ">i4", (3,)),
                                                ("theta", ">f8", (weights.shape[1],))])
        records["ijk"], records["theta"] = indices, angles
        self.calls += 8 * weights.size
        payload = struct.pack(">ii", *weights.shape) + records.tobytes()
        terms = self.query("corners", payload, weights.shape) * scale
        estimates = np.array([math.fsum(column) for column in terms.T])
        # Independent algebraic check of parity, normalisation and signs.
        check = (weights / indices.prod(axis=1)[:, None]).sum(axis=0)
        np.testing.assert_allclose(estimates, check, rtol=2e-11, atol=2e-13)
        return estimates


def target(points):
    u = torch.from_numpy(np.ascontiguousarray(points, dtype=np.float64))
    with torch.no_grad():
        values = torch.stack([integrand_transformed(u, *params)
                              for params in PARAM_SETS], dim=1)
    if values.shape != (len(u), len(PARAM_SETS)) or not torch.isfinite(values).all():
        raise ValueError("Invalid pointwise training data")
    return values.numpy()


def fit(backend, degrees, sizes):
    # Interior Chebyshev nodes avoid the coordinate singularity of acos.
    axes = [(1 + np.cos(np.pi * (np.arange(n) + 0.5) / n)) / 2 for n in sizes]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    tensor = target(points).reshape(*sizes, len(PARAM_SETS))
    conditions = []
    for axis, (u, degree) in enumerate(zip(axes, degrees, strict=True)):
        design = backend.features(u, degree)
        moved = np.moveaxis(tensor, axis, 0)
        solution, _, rank, singular = np.linalg.lstsq(
            design, moved.reshape(len(u), -1), rcond=None)
        if rank != degree:
            raise ArithmeticError(f"Rank deficient design on axis {axis}")
        conditions.append(float(singular[0] / singular[-1]))
        tensor = np.moveaxis(solution.reshape(degree, *moved.shape[1:]), 0, axis)
    return tensor, conditions


def validate(backend, coefficients, count):
    points = np.random.default_rng(42).random((count, 3))
    features = [backend.features(points[:, i], degree)
                for i, degree in enumerate(coefficients.shape[:3])]
    # Contract in small chunks to bound temporary memory.
    predicted = np.empty((count, len(PARAM_SETS)))
    for start in range(0, count, 32):
        sl = slice(start, start + 32)
        predicted[sl] = np.einsum("pi,pj,pk,ijkc->pc", *(x[sl] for x in features),
                                  coefficients, optimize=True)
    truth = target(points)
    return np.linalg.norm(predicted - truth, axis=0) / np.linalg.norm(truth, axis=0)


def references():
    path, = (RESEARCH / "results" / "flat").glob("*-precision-water-volume/integrals.csv")
    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    actual = [(r["integral"], *(int(r[key]) for key in "abmn"), float(r["t_max"]))
              for r in rows]
    expected = [(f"I_{i}", *params, T_MAX) for i, params in enumerate(PARAM_SETS, 1)]
    if actual != expected:
        raise ValueError("Saved references do not match physics.py")
    return [Decimal(r["reference"]) for r in rows]


def report(folder, estimates, residual, metadata):
    refs = references()
    digits = []
    with localcontext() as context, (folder / "integrals.csv").open("w", newline="") as out:
        context.prec = 70
        writer = csv.writer(out)
        writer.writerow(["integral", *"abmn", "t_max", "estimate", "reference",
                         "relative_error", "correct_digits", "validation_relative_l2"])
        for i, (params, value, ref, defect) in enumerate(
                zip(PARAM_SETS, estimates, refs, residual, strict=True), 1):
            error = abs(Decimal.from_float(float(value)) - ref) / abs(ref)
            score = -float(error.log10())
            digits.append(score)
            writer.writerow([f"I_{i}", *params, T_MAX, float(value), ref, error, score, defect])
            print(f"I_{i} = {value:.16g}  digits={score:.4f}  residual={defect:.3e}")
    scores = {"min": min(digits), "mean": math.fsum(digits) / len(digits), "max": max(digits)}
    print("Relative digits:", scores)
    metadata["digits"] = scores
    (folder / "run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jar", type=Path, default=os.environ.get("YESTERDAY_JAR", DEFAULT_JAR))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    jar = args.jar.expanduser().resolve(strict=True)
    if args.smoke:
        degrees, sizes, count = (6, 6, 6), (10, 10, 10), 32
    else:
        degrees, sizes, count = (64, 48, 48), (80, 64, 64), 512
    started = perf_counter()
    with TemporaryDirectory() as build:
        backend = Yesterday(jar, build)
        print(f"Fitting {degrees} on {sizes} nodes", flush=True)
        coefficients, conditions = fit(backend, degrees, sizes)
        residual = validate(backend, coefficients, count)
        print("Evaluating Yesterday corner sums", flush=True)
        estimates = backend.readout(coefficients)
    folder = get_mirror_path(__file__, "results")
    if args.smoke:
        folder = folder / "smoke"
        folder.mkdir(exist_ok=True)
    np.savez_compressed(folder / "model.npz", coefficients=coefficients, estimates=estimates)
    report(folder, estimates, residual, {
        "degrees": degrees, "sizes": sizes, "training_sites": math.prod(sizes),
        "validation_sites": count, "condition_numbers": conditions, "jar": str(jar),
        "circuit_evaluations": backend.calls, "elapsed_seconds": perf_counter() - started,
    })


if __name__ == "__main__":
    main()
