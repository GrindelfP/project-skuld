"""Products of private oscillators and two shared dense layers."""

import hashlib
from scipy.linalg import solve
from scipy.special import erf, expit
import numpy as np


def power(mat, damp, exp=0.96):
    d, V = np.linalg.eigh(mat)
    return (V * (np.maximum(d, 0) + damp)[..., None, :] ** (-exp)) @ V.swapaxes(-2, -1)


def gram(x, damp):
    return power(x.T @ x, damp)


def initialize(seed, n, r, h, width, k, band):
    rng = np.random.default_rng(seed)
    axes = [
        -0.5 * np.cos(np.pi * (np.arange(n) + rng.uniform(0.1, 0.9, n)) / n)
        for _ in range(3)
    ]
    a = rng.normal(size=(r, k)) / np.sqrt(k)
    w = rng.uniform(0.1, band, (r, k))
    b = rng.uniform(-np.pi, np.pi, (r, k))
    banks = np.array(
        [
            [rng.uniform(0.1, band, width), rng.uniform(-np.pi, np.pi, width)]
            for _ in range(2)
        ]
    )
    B = 0.03 * rng.normal(size=(width, r, h)) / np.sqrt(width * r * h)
    C = rng.normal(size=(width, h * 8)) / np.sqrt(width)
    return axes, [a, w, b, banks, B, C]


def contract(L, Y, Z, B, C):
    n = len(Y)
    r, h = B.shape[1:]
    M = (Y @ B.reshape(len(B), -1)).reshape(n, r, h)
    R = (Z @ C).reshape(len(Z), h, 8).transpose(1, 0, 2).reshape(h, -1)
    H = (L @ M.transpose(1, 0, 2).reshape(r, -1)).reshape(-1, h)
    return (H @ R).reshape(len(L), n, len(Z), 8), (M, R, H)


def response(angle, kind):
    if kind == "logistic":
        return expit(angle)
    if kind == "gauss":
        return np.exp(-(angle**2))
    if kind == "wave":
        return np.cos(angle)
    raise ValueError(kind)


def forward(x, p, kind="wave"):
    a, w, b, banks, B, C = p
    angle = x[0][None, :, None] * w[:, None, :] + b[:, None, :]
    cos = response(angle, kind)
    L = np.sum(cos * a[:, None, :], axis=2).T
    ph = [t[:, None] * u + v for t, (u, v) in zip(x[1:], banks)]
    Y, Z = map(np.cos, ph)
    out, cache = contract(L, Y, Z, B, C)
    return out, (cos, angle, L, ph, Y, Z, *cache)


def read(p, kind="wave"):
    a, w, b, banks, B, C = p

    def moment(u, v):
        return np.cos(v) * np.sinc(u / (2 * np.pi))

    if kind == "wave":
        L = np.sum(a * moment(w, b), axis=1)
    else:
        if kind == "logistic":
            delta = np.logaddexp(0, b + w / 2) - np.logaddexp(0, b - w / 2)
        else:
            delta = np.sqrt(np.pi) / 2 * (erf(b + w / 2) - erf(b - w / 2))
        # Midpoint limit for a nearly constant learned response.
        close = abs(w) < 1e-7
        means = np.divide(delta, w, out=response(b, kind), where=~close)
        L = np.sum(a * means, axis=1)
    Y, Z = [moment(*t) for t in banks]
    return contract(L[None, :], Y[None, :], Z[None, :], B, C)[0].ravel()


def train(
    fn,
    seed,
    mode,
    n=36,
    r=13,
    h=22,
    width=70,
    k=7,
    band=29,
    steps=240,
    verbose=False,
    kind="wave",
):
    x, p = initialize(seed, n, r, h, width, k, band)
    if mode not in ("full", "fixed", "phase", "frozen"):
        raise ValueError(mode)
    if kind in ("gauss", "logistic"):
        rr = np.random.default_rng(seed + 15249)
        p[1][:] = np.exp(rr.uniform(-0.55, np.log(band * 0.16), (r, k)))
        if kind == "logistic":
            p[1] *= 3.0
        p[2][:] = rr.uniform(-0.7, 0.7, (r, k)) * p[1]
    digest = hashlib.sha256(b"".join(t.tobytes() for t in [*p, *x])).hexdigest()
    a, w, b, banks, B, C = p
    target = fn(x)
    scale = np.max(abs(target), axis=(0, 1, 2))
    target /= scale
    test = [np.random.default_rng(seed + 910 + j).random(21) - 0.5 for j in range(3)]
    valid = fn(test) / scale
    m = v = 0.0
    trust = 0.0001
    history = []
    for step in range(steps + 1):
        out, cache = forward(x, p, kind)
        cos, angle, L, ph, Y, Z, M, R, H = cache
        e = out - target
        if step % 30 == 0 or step == steps:
            val = forward(test, p, kind)[0] - valid
            history.append(
                [
                    step,
                    float(np.sqrt(np.mean(e**2))),
                    float(np.linalg.norm(val) / np.linalg.norm(valid)),
                ]
            )
            if verbose:
                print(mode, history[-1], flush=True)
        if step == steps:
            break
        g = (e / (1 + abs(e) / (np.mean(abs(e)) + 1e-25)) ** 0.15).reshape(n * n, -1)
        dH = (g @ R.T).reshape(n, n * h)
        dR = (H.T @ g).reshape(h, n, 8).transpose(1, 0, 2).reshape(n, -1)
        lam = max(1e-6, 0.05 * 0.9**step)
        if step < 40 or step % 5 == 0:
            preZ = gram(Z, lam)
            preY = gram(Y, lam)
        dC = (gram(H, lam) @ (preZ @ (Z.T @ dR)).reshape(width, h, 8)).reshape(
            width, -1
        )
        if mode != "frozen":
            mid = M.transpose(1, 0, 2).reshape(r, -1)
            dL = dH @ mid.T
            dM = (L.T @ dH).reshape(r, n, h).transpose(1, 0, 2).reshape(n, -1)
            dB = (
                gram(L, lam) @ (preY @ (Y.T @ dM)).reshape(width, r, h) @ gram(R.T, lam)
            )
            # Precondition along hidden units, then through each private nonlinear Jacobian.
            U = (M @ R).transpose(0, 2, 1).reshape(-1, r)
            J = [cos]
            if mode in ["full", "phase"]:
                slope = {
                    "wave": lambda: -np.sin(angle),
                    "gauss": lambda: -2 * angle * cos,
                    "logistic": lambda: cos * (1 - cos),
                }[kind]()
                db = a[:, None, :] * slope
                J.append(db)
                if mode == "full":
                    J.append(db * x[0][None, :, None])
            J = np.concatenate(J, axis=2)
            # Coupled damped curvature of the private layer, including frequency derivatives.
            gL = (J.transpose(0, 2, 1) @ dL.T[:, :, None]).reshape(-1)
            F = J.transpose(1, 0, 2).reshape(n, -1)
            q = J.shape[-1]
            G = F.T @ F
            G.reshape(r, q, r, q)[:] *= (U.T @ U)[:, None, :, None]
            mu = trust * G.diagonal().max()
            G.flat[:: len(G) + 1] += mu
            d = solve(
                G, gL, assume_a="pos", overwrite_a=True, check_finite=False
            ).reshape(r, q)
            rate = min(0.4, 0.25 / (np.max(abs(d)) + 1e-25))
            # Use the actual response of the nonlinear layer to limit curvature error.
            for trial in range(12):
                da, db, dw = ([*np.split(d, q // k, axis=1), 0.0, 0.0])[:3]
                dl = (
                    np.sum(
                        (a - rate * da)[:, None, :]
                        * response(
                            (w - rate * dw)[:, None, :] * x[0][None, :, None]
                            + (b - rate * db)[:, None, :],
                            kind,
                        ),
                        axis=-1,
                    ).T
                    - L
                )
                gain = -np.sum(dl * dL)
                cost = np.sum((dl @ (U.T @ U)) * dl)
                if gain >= 0.8 * cost:
                    break
                rate *= 0.5
            else:
                rate = 0.0
            trust = np.clip(trust * (2.0 if trial > 1 else 0.72), 1e-11, 0.1)
            if mode in ["full", "phase"]:
                dp = []
                for t, ang, err, mat in zip(x[1:], ph, [dM, dR], [B, C]):
                    dz = -(err @ mat.reshape(width, -1).T) * np.sin(ang)
                    dp.append([t @ dz, dz.sum(axis=0)])
                dp = np.array(dp)
                if mode == "phase":
                    dp[:, 0] = 0
                m = 0.9 * m + 0.1 * dp
                v = 0.99 * v + 0.01 * dp**2
                banks -= 0.01 * m / (np.sqrt(v) + 1e-20) / (1 + step / 9) ** 5
            for z, delta in zip([a, b, w], np.split(d, len(d[0]) // k, axis=1)):
                z -= rate * delta
            B -= min(0.16, 0.25 * np.linalg.norm(B) / (np.linalg.norm(dB) + 1e-25)) * dB
        C -= min(0.16, 0.25 * np.linalg.norm(C) / (np.linalg.norm(dC) + 1e-25)) * dC
    return p, scale, history, digest
