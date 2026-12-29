"""Verify the sealed predictions, masks, independent forward pass and all Jacobian columns."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from utils.paths import get_mirror_path
from cases import encode, splits
from experiment import digest, HOLDOUT, SEEDS
from model import start, evaluate, matrices, load, predict
from optimize import MASKS


def torch_check():
    import torch

    torch.set_num_threads(1)
    points = np.random.default_rng(732).uniform(-1, 1, (5, 2))
    x = torch.from_numpy(points)
    init = start(SEEDS[0])
    tensors = [
        torch.tensor(a, dtype=torch.float64, requires_grad=True) for a in matrices(init)
    ]

    def independent(*p):
        def branch(a, b, c, act):
            s = torch.sin(x @ a[:-1] + a[-1])
            h = act(s @ b[:-1] + b[-1])
            return h @ c[:-1] + c[-1]

        return branch(*p[:3], torch.sinh) + 6e-6 * branch(*p[3:], torch.sin)

    auto = torch.autograd.functional.jacobian(
        independent, tuple(tensors), vectorize=True
    )
    J = np.column_stack([u.detach().numpy().reshape(x.shape[0] * 6, -1) for u in auto])
    f, j = evaluate(points, init, True)
    np.testing.assert_allclose(
        f, independent(*tensors).detach().numpy(), atol=2e-15, rtol=1e-14
    )
    error = np.max(np.abs(J - j), axis=0) / np.maximum(
        np.max(np.abs(J), axis=0), 1e-300
    )
    assert J.shape[1] == 626 and error.max() < 1e-11
    return float(error.max())


def scalar_replay(params, model, expected):
    import mpmath as mp

    def affine(v, w):
        return [mp.fdot(v + [1], col) for col in w.T]

    with mp.workdps(55):
        peak = mp.mpf(0)
        for pair, row in zip(params, expected, strict=True):
            x = [
                (mp.mpf(float(a)) - c) / r
                for a, c, r in zip(pair, (0.30, 0.49), (0.03, 0.095))
            ]
            out = [0] * 6
            for (weights, _, _), s, act in zip(
                model, (1.0, 6e-6), (mp.sinh, mp.sin), strict=True
            ):
                u = [mp.sin(z) for z in affine(x, weights[0])]
                h = [act(z) for z in affine(u, weights[1])]
                out = [v + s * b for v, b in zip(out, affine(h, weights[2]))]
            for i, channel in enumerate((0, 1, 1, 2, 3, 4, 4, 5)):
                value = out[channel] * (1.0, 0.3, 0.1)[channel % 3]
                peak = max(peak, abs(value / float(row[i]) - 1))
        assert peak < mp.mpf("1e-12")
        return float(peak)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    directory = get_mirror_path(__file__, "results")
    payload = (directory / "predictions.json").read_bytes()
    assert digest(payload) == args.sha256
    data = json.loads(payload)
    setup = json.loads((directory / "setup.json").read_text())
    for name, h in setup["sources"].items():
        assert digest(Path(__file__).with_name(name).read_bytes()) == h
    cases = splits()
    assert data["cases"] == {k: cases[k].tolist() for k in HOLDOUT}
    params = np.vstack([cases[k] for k in HOLDOUT])
    report = dict(
        sha256=args.sha256, max_scaled_jacobian_difference=torch_check(), models={}
    )
    for row in data["runs"]:
        seed, mode = row["seed"], row["mode"]
        if mode not in MASKS:
            continue
        tag = f"{mode}-{seed}"
        init = start(seed)
        assert (
            seed in SEEDS
            and digest(b"".join(w.tobytes() for w in matrices(init)))
            == row["meta"]["initial_sha256"]
        )
        trained = load(directory / (tag + ".npz"))
        if mode in ("flat_first", "flat_second"):
            trained = [
                (
                    w,
                    ("identity", names[1])
                    if mode == "flat_first"
                    else (names[0], "identity"),
                    s,
                )
                for w, names, s in trained
            ]
        changes = [
            int(np.count_nonzero(a != b))
            for a, b in zip(matrices(init), matrices(trained), strict=True)
        ]
        assert changes == row["meta"]["changes"]
        assert [v > 0 for v in changes] == MASKS[mode] * 2
        history = json.loads((directory / (tag + ".json")).read_text())
        assert all(
            1 <= len(part) <= n
            for part, n in zip(history, [155, 160, 220], strict=True)
        )
        expected = np.vstack([row["values"][k] for k in HOLDOUT])
        replay = predict(params, trained)
        np.testing.assert_allclose(replay, expected, rtol=3e-14, atol=0)
        result = dict(
            changes=changes,
            max_relative_difference=float(np.max(abs(replay / expected - 1))),
            accepted_steps=[sum(v[5] for v in part) for part in history],
        )
        if mode == "full":
            result["max_relative_difference_55dps"] = scalar_replay(
                params, trained, expected
            )
            x = encode(params)
            f0, j0 = evaluate(x, init, True)
            step = np.concatenate(
                [
                    (b - a).ravel()
                    for a, b in zip(matrices(init), matrices(trained), strict=True)
                ]
            )
            diff = evaluate(x, trained) - f0
            result["global_tangent_relative_defect"] = float(
                np.linalg.norm(diff.ravel() - j0 @ step) / np.linalg.norm(diff)
            )
        report["models"][tag] = result
    assert len(report["models"]) == len(SEEDS) * len(MASKS)
    (directory / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Max scaled Jacobian difference", report["max_scaled_jacobian_difference"])
    print(
        "Max relative change at 55 dps",
        max(
            r.get("max_relative_difference_55dps", 0) for r in report["models"].values()
        ),
    )


if __name__ == "__main__":
    main()
