"""Verify the adapter, control masks, contracted readout and rejection logic."""

import numpy as np
import torch
import mpmath as mp

from model import train, read
from problem import target
from physics import PARAM_SETS, integrand_transformed, korobov, korobov_weight
from gate import assess, MODES, KINDS, SEEDS


def adapter():
    p = torch.rand(
        (16, 3), dtype=torch.float64, generator=torch.Generator().manual_seed(78)
    )
    x, v, u = korobov(p).T
    y = (1 - x) * v
    s = x + y
    expected = torch.stack(
        [integrand_transformed(p, *params) for params in PARAM_SETS], dim=1
    )
    factor = korobov_weight(p[:, :2]).prod(1) * (1 - x) / s
    f = target([s.numpy() - 0.5, (x / s).numpy() - 0.5, p[:, 2].numpy() - 0.5])
    i = np.arange(len(p))
    np.testing.assert_allclose(
        f[i, i, i] * factor.numpy()[:, None], expected.numpy(), rtol=2e-12, atol=1e-14
    )


def exact(kind, w, b):
    primitives = {
        "gauss": lambda x: mp.erf(x) * mp.sqrt(mp.pi) / 2,
        "wave": mp.sin,
        "logistic": lambda x: mp.log1p(mp.exp(x)),
    }
    P = primitives[kind]
    w, b = mp.mpf(w), mp.mpf(b)
    return float((P(b + w / 2) - P(b - w / 2)) / w)


def verify(kind):
    options = dict(n=14, r=3, h=4, width=9, k=3, band=7, kind=kind)
    p0, _, _, digest = train(target, 3001, "full", steps=0, **options)
    for mode in MODES:
        p, _, _, key = train(target, 3001, mode, steps=5, **options)
        assert key == digest
        for param, initial, mask in zip(
            p,
            p0,
            [
                mode != "frozen",
                mode == "full",
                mode in ("full", "phase"),
                mode in ("full", "phase"),
                mode != "frozen",
                True,
            ],
        ):
            assert np.any(param != initial) == mask
        if mode == "phase":
            np.testing.assert_array_equal(p[3][:, 0], p0[3][:, 0])
        a, w, b, banks, B, C = p
        with mp.workdps(50):
            X = np.sum(a * np.vectorize(lambda u, v: exact(kind, u, v))(w, b), axis=1)
            Y, Z = [
                np.vectorize(lambda u, v: exact("wave", u, v))(*pair) for pair in banks
            ]
        dense = np.einsum("i,y,z,yij,zjc->c", X, Y, Z, B, C.reshape(9, 4, 8))
        np.testing.assert_allclose(dense, read(p, kind), rtol=2e-11, atol=1e-14)


def gate():
    rows = {("toy", s, m): [11 if m == "full" else 8] * 8 for s in SEEDS for m in MODES}
    assert assess(rows, "toy")["numerical_pass"]
    for arm in MODES:
        trial = rows.copy()
        for seed in SEEDS:
            trial["toy", seed, arm] = [11] * 8
        if arm == "full":
            trial["toy", SEEDS[0], arm][-1] = 9.99
        assert not assess(trial, "toy")["numerical_pass"]


if __name__ == "__main__":
    adapter()
    gate()
    for k in KINDS:
        verify(k)
    print("Adapter, masks, readouts and rejection checks passed.")
