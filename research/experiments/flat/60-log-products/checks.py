"""Reconstruct random starts, check masks, derivatives, adapter and model algebra."""

import hashlib
import json
import numpy as np
import torch
from run import get_mirror_path, MODES
from network import init, forward, data, mask, A
from problem import samples, oracle
from algebra import coefficients, moments
from physics import PARAM_SETS, integrand_transformed, korobov, korobov_weight


def adapter():
    p = (
        torch.rand(
            (64, 3), dtype=torch.float64, generator=torch.Generator().manual_seed(73)
        )
        * 0.94
        + 0.03
    )
    x, v = korobov(p[:, :2]).T
    s = x + (1 - x) * v
    expected = torch.stack(
        [integrand_transformed(p, *params) for params in PARAM_SETS], 1
    )
    jac = korobov_weight(p[:, :2]).prod(1) * (1 - x) / s
    pts = torch.stack([s, x / s, p[:, 2]], 1)
    np.testing.assert_allclose(
        oracle(2 * pts.numpy() - 1, 80) * jac.numpy()[:, None],
        expected.numpy(),
        rtol=1e-11,
        atol=1e-15,
    )


def verify(out):
    rng = np.random.default_rng(327)
    x = rng.uniform(-0.85, 0.85, (50, 3))
    inputs = data(x)
    p = init(rng)
    _, J = forward(p, inputs, True)
    for u in rng.normal(size=(8, len(p))):
        delta = 1e-6 * u
        np.testing.assert_allclose(
            (forward(p + delta, inputs) - forward(p - delta, inputs)) / 2e-6,
            J @ u,
            rtol=1e-7,
            atol=1e-8,
        )
    for a, b in [(0, 0), (0.27, -0.41), (2, 3)]:
        j = np.arange(8)
        # Direct polynomial expansion with beta moments of x^i.
        powers = np.cumprod(np.r_[1, (a + 1 + j) / (a + b + 2 + j)])
        from numpy.polynomial import Chebyshev, Polynomial

        expected = [
            Chebyshev.basis(i, domain=[0, 1]).convert(kind=Polynomial).coef
            @ powers[: i + 1]
            for i in j
        ]
        np.testing.assert_allclose(moments(a, b, len(j)), expected, atol=2e-12)
    angles = []
    for path in sorted(out.glob("fit-*.json")):
        r = json.loads(path.read_bytes())
        T, s, c = r["T"], r["seed"], r["channel"]
        rng = np.random.default_rng([s, c, T])
        train, v = samples(rng, 768), samples(rng, 1536)
        y, test = [np.log(oracle(pts, T)[:, c]) for pts in (train, v)]
        assert (
            hashlib.sha256(
                train.tobytes() + v.tobytes() + y.tobytes() + test.tobytes()
            ).hexdigest()
            == r["data_hash"]
        )
        for _ in r["attempts"]:
            p0 = init(rng)
        np.testing.assert_array_equal(p0, r["initial"])
        r["models"].update(
            json.loads((out / f"directions-{T}-{s}-{c}.json").read_bytes())["models"]
        )
        for m, count in zip(
            (*MODES, "directions"), (371, 19, 91, 207, 275), strict=True
        ):
            rec = r["models"][m]
            p = np.array(rec["weights"])
            on = mask(m)
            assert on.sum() == count
            np.testing.assert_array_equal(p[~on], p0[~on])
            np.testing.assert_allclose(
                max(abs(forward(p, data(v)) - test)), rec["validation_max"], atol=1e-12
            )
            poly = coefficients(p)
            value = (
                np.polynomial.chebyshev.chebval3d(*x.T, poly)
                + inputs[2][:, 1:] @ p[1:7]
            )
            np.testing.assert_allclose(forward(p, inputs), value, rtol=1e-9, atol=1e-9)
            if m == "full":
                assert (
                    rec["validation_max"] < 1e-11
                    and max(abs(p)) < 40
                    and np.all(p != p0)
                )
                a, b = [w[7:A].reshape(-1, 3)[:, :2] for w in (p, p0)]
                angles.append(
                    np.median(
                        np.degrees(
                            np.arctan2(
                                abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]),
                                abs((a * b).sum(1)),
                            )
                        )
                    )
                )
    assert len(angles) == 64
    print(
        "Median spatial rotation in degrees, range across models",
        min(angles),
        max(angles),
    )


if __name__ == "__main__":
    adapter()
    verify(get_mirror_path(__file__, "results"))
