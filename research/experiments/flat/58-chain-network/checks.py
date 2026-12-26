"""Independent adapter, readout and paired parameter checks."""

import numpy as np
import torch
from scipy.special import erf

from data import batch
from smooth import moment
from chain import estimate, train
from physics import PARAM_SETS, integrand_transformed, korobov, korobov_weight


def check_adapter():
    pts = torch.rand(
        15, 3, generator=torch.Generator().manual_seed(209), dtype=torch.float64
    )
    x, v, u = korobov(pts).T
    y = (1 - x) * v
    s = x + y
    j = korobov_weight(pts[:, :2]).prod(1) * (1 - x) / s
    direct = torch.stack([integrand_transformed(pts, *p) for p in PARAM_SETS], 1)
    a = batch([s.numpy(), (x / s).numpy(), pts[:, 2].numpy()], 80)
    i = np.arange(len(pts))
    torch.testing.assert_close(
        torch.tensor(a[i, i, i]) * j[:, None], direct, rtol=2e-12, atol=1e-14
    )


def check_moments():
    # Independent complex exponential integral including both removable limits.
    a = np.array([0.0, np.pi, -np.pi, 1.27, 40.0, 216.0])
    b = np.array([0.5, -0.3, 0.72, 1.0, -0.2, 0.65])

    def E(w):
        out = np.ones(w.shape, dtype=complex)
        nz = w != 0
        out[nz] = np.expm1(1j * w[nz]) / (1j * w[nz])
        return out

    analytic = (np.exp(1j * b) * np.pi * (E(a + np.pi) - E(a - np.pi)) / (4j)).real
    np.testing.assert_allclose(moment((a, b)), analytic, atol=1e-14, rtol=1e-13)


def check_models():
    for kind in ["wave", "gauss"]:
        nets = []
        for mode in ["full", "features", "frozen"]:
            _, p, w, scale, initial = train(
                lambda a: batch(a, 80),
                121,
                kind,
                mode,
                n=12,
                width=10,
                left=4,
                right=5,
                steps=4,
            )
            nets.append((p, w, initial))
            # Compare the compact readout with an expanded sum on this tiny network.
            q = []
            for a, b in p:
                if kind == "wave":
                    q.append((np.sin(a + b) - np.sin(b)) / a)
                else:
                    q.append(np.sqrt(np.pi) / 2 * (erf(a + b) + erf(-b)) / a)
            explicit = np.einsum(
                "i,j,k,ia,jab,kbc->c", *q, w[0], w[1], w[2].reshape(10, 5, 8)
            )
            np.testing.assert_allclose(
                explicit, estimate(p, w, kind), rtol=1e-10, atol=1e-13
            )
        assert len({net[2] for net in nets}) == 1
        _, p0, w0, _, _ = train(
            lambda a: batch(a, 80), 121, kind, n=12, width=10, left=4, right=5, steps=0
        )
        for (p, w, _), mask in zip(nets, [(1, 1, 1, 1), (0, 1, 1, 1), (0, 0, 0, 1)]):
            assert (
                tuple(int(np.any(a != b)) for a, b in zip([p, *w], [p0, *w0])) == mask
            )


if __name__ == "__main__":
    check_adapter()
    check_moments()
    check_models()
    print("Adapter, analytic readouts, starts and training masks passed.")
