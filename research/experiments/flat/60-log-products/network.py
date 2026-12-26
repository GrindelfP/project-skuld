"""Learn log densities on a cube. No physical parameters or scoring data."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

K = 4
G = 3
D = 17
A = 7 + K * G * 12
B = A + K * G
C = B + K


def init(rng):
    return np.r_[
        rng.normal(0, 0.08, 7),
        rng.normal(0, 0.55, (K, G, 4, 3)).ravel(),
        rng.normal(0, 1, K * G),
        rng.normal(0, 0.2, K),
        (rng.normal(0, 1, (D, K, 3)) * [0.13, 0.12, 0.25] + [0.9, 0.0, 0.0]).ravel(),
    ]


def mask(mode):
    if mode == "directions":
        on = mask("full")
        on[7:A].reshape(-1, 3)[:, :2] = False
        return on
    if mode not in ("full", "shape", "fixed", "output"):
        raise ValueError(mode)
    on = np.zeros(C + D * K * 3, dtype=bool)
    on[:7] = True
    on[A:B] = True
    if mode != "output":
        on[B:C] = True
        on[C + 2 :: 3] = True
    if mode in ["full", "shape"]:
        on[9:A:3] = True
        on[C + 1 :: 3] = True
    if mode == "full":
        on[:] = True
    return on


def data(x):
    v = np.c_[x[:, :2], np.ones(len(x))]
    bounds = np.c_[np.ones(len(x)), np.log((1 + x) / 2), np.log((1 - x) / 2)]
    return v, x[:, 2, None], bounds


def forward(p, inputs, jac=False):
    v, z, bounds = inputs
    N = len(z)
    linear = (v @ p[7:A].reshape(-1, 3).T).reshape(N, K, G, 4)
    a, b, c, d = linear.transpose(3, 0, 1, 2)
    gains = p[A:B].reshape(K, G)
    spatial = (a * b * c * d * gains).sum(axis=2)
    H = p[B:C][None, :]
    cache = []
    for m, n, o in p[C:].reshape(-1, K, 3).transpose(0, 2, 1):
        gate = m * z + n
        cache.append((H, gate))
        H = gate * H + o
    g = bounds @ p[:7] + np.sum(spatial * H, axis=1)
    if not jac:
        return g
    deriv = (
        np.stack([b * c * d, a * c * d, a * b * d, a * b * c], axis=-1)
        * H[:, :, None, None]
        * gains[:, :, None]
    )
    deriv = deriv[..., None] * v[:, None, None, None, :]
    J = np.empty((N, D, K, 3))
    dH = spatial
    for i, (old, gate) in reversed(list(enumerate(cache))):
        J[:, i, :, 0] = dH * old * z
        J[:, i, :, 1] = dH * old
        J[:, i, :, 2] = dH
        dH = dH * gate
    return g, np.c_[
        bounds,
        deriv.reshape(N, -1),
        (a * b * c * d * H[:, :, None]).reshape(N, -1),
        dH,
        J.reshape(N, -1),
    ]


def fit(inputs, y, p0, mode, steps=135):
    on = mask(mode)
    p = p0.copy()
    f, J = forward(p, inputs, True)
    e = f - y
    damp = 0.002
    penalty = np.ones(len(p))
    penalty[B:C] = 1e-10
    penalty[C + 2 :: 3] = 1e-10
    penalty = penalty[on]
    hist = []
    for i in range(steps):
        rms = np.linalg.norm(e) / np.sqrt(len(y))
        hist.append([float(rms), float(np.max(abs(e))), float(damp)])
        if hist[-1][1] < 5e-13:
            break
        J = J[:, on]
        importance = (1 + (e / (3 * rms)) ** 2) ** (-0.3)
        H = J.T @ (importance[:, None] * J)
        g = J.T @ (e * importance)
        for _ in range(30):
            h = H.copy()
            h.flat[:: len(g) + 1] += np.maximum(
                1e-13, damp * np.maximum(penalty, min(0.05, 0.0005 * rms**1.4))
            ) * (1 + np.diag(H))
            try:
                factor = cho_factor(h, check_finite=False)
            except np.linalg.LinAlgError:
                damp *= 4
                continue
            dp = 0.85 * cho_solve(factor, g, check_finite=False)
            dest = f - J @ dp
            q = p.copy()
            for _ in range(6):
                q[on] = p[on] - dp
                if max(abs(q)) > 1e7:
                    break
                diff = forward(q, inputs) - dest
                if np.linalg.norm(diff) < 0.01 * np.linalg.norm(e):
                    break
                if np.linalg.norm(diff) > 1000 * np.linalg.norm(e):
                    break
                dp += cho_solve(factor, J.T @ (importance * diff), check_finite=False)
            q[on] = p[on] - dp
            if max(abs(q)) < 1e7 and min(q[1:7]) > -0.85:
                fn = forward(q, inputs)
                en = fn - y
                if np.linalg.norm(en) < np.linalg.norm(e):
                    p, e = q, en
                    f, J = forward(p, inputs, True)
                    damp = max(1e-13, damp * 0.38)
                    break
            damp *= 4
        else:
            break
    return p, hist
