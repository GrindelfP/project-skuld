import numpy as np
from scipy.special import erf
from time import monotonic
import hashlib


def activ(p, x, kind):
    a, b = p
    phase = x[:, None] * a + b
    if kind == "wave":
        return np.cos(phase), -np.sin(phase)
    f = np.exp(-(phase**2))
    return f, -2 * phase * f


def primitive(p, kind):
    a, b = p
    if kind == "wave":
        return np.cos(b + a / 2) * np.sinc(a / (2 * np.pi))
    return np.sqrt(np.pi) / 2 * (erf(a + b) - erf(b)) / a


def power(x, damping, alpha):
    v, w = np.linalg.eigh(x.T @ x)
    return (w * (np.maximum(v, 0) + damping) ** (-alpha)) @ w.T


def forward(xs, params):
    a, b, c = params
    lhs = xs[0] @ a
    m = (xs[1] @ b.reshape(len(b), -1)).reshape(len(xs[1]), *b.shape[1:])
    r = xs[2] @ c
    h = (lhs @ m.transpose(1, 0, 2).reshape(len(a.T), -1)).reshape(-1, r.shape[1] // 8)
    right = r.reshape(len(r), -1, 8).transpose(1, 0, 2).reshape(h.shape[1], -1)
    y = h @ right
    return y.reshape(*map(len, xs), 8), (lhs, m, right, h)


def estimate(p, w, kind):
    return forward([primitive(z, kind)[None, :] for z in p], w)[0].ravel()


def train(
    batch,
    seed,
    kind,
    mode="full",
    steps=400,
    n=46,
    width=70,
    left=25,
    right=34,
    verbose=False,
    freq=108,
):
    start = monotonic()
    rng = np.random.default_rng(seed)
    axes = [
        0.5 - 0.5 * np.cos(np.pi * (np.arange(n) + rng.uniform(0.1, 0.9, n)) / n)
        for _ in range(3)
    ]
    test = [rng.random(22) for _ in range(3)]
    target = batch(axes)
    scale = abs(target).max(axis=(0, 1, 2))
    target /= scale
    truth = batch(test) / scale
    p = []
    for _ in range(3):
        if kind == "wave":
            a = rng.uniform(0.1, freq, width)
            b = rng.uniform(-np.pi, np.pi, width) - a / 2
        else:
            a = np.exp(rng.uniform(0, np.log(22), width))
            b = -rng.uniform(-0.1, 1.1, width) * a
        p.append(np.array([a, b]))
    p = np.stack(p)
    w = [
        rng.normal(size=shape) / np.sqrt(width)
        for shape in [(width, left), (width, left, right), (width, right * 8)]
    ]
    w[1] /= np.sqrt(left * right)
    initial = hashlib.sha256(b"".join(x.tobytes() for x in [p, *w, *axes])).hexdigest()
    history = []
    moment = np.zeros_like(p)
    variance = np.zeros_like(p)
    for step in range(steps + 1):
        phi, der = zip(*(activ(z, x, kind) for z, x in zip(p, axes)))
        pred, (lhs, m, r, h) = forward(phi, w)
        e = pred - target
        if step % 15 == 0 or step == steps:
            val = forward([activ(z, x, kind)[0] for z, x in zip(p, test)], w)[0]
            rel = np.linalg.norm((val - truth).reshape(-1, 8), axis=0) / np.linalg.norm(
                truth.reshape(-1, 8), axis=0
            )
            history.append([step, float(np.sqrt(np.mean(e * e))), float(rel.max())])
            if verbose:
                print(*history[-1], round(monotonic() - start, 2), flush=True)
        if step == steps:
            break
        # Robust loss, with an updated scale each step.
        grad = (e / (1 + np.abs(e) / (1e-20 + np.mean(np.abs(e)))) ** 0.12).reshape(
            n * n, -1
        )
        dh = (grad @ r.T).reshape(n, n * right)
        dr = (h.T @ grad).reshape(right, n, 8).transpose(1, 0, 2).reshape(n, -1)
        mid = m.transpose(1, 0, 2).reshape(left, -1)
        dl = dh @ mid.T
        dm = (lhs.T @ dh).reshape(left, n, right).transpose(1, 0, 2).reshape(n, -1)
        errors = [dl, dm, dr]
        # Damped layerwise gradient scaling.
        damp = max(1e-6, 10 ** (-3 - step / 18))
        if step < 55 or step % 4 == 0:
            pre = [power(x, damp, 0.96) for x in phi]
        lpre = power(lhs, damp, 0.96)
        rpre = power(r.T, damp, 0.96)
        dw = [pre[i] @ (phi[i].T @ errors[i]) for i in range(3)]
        dw[0] = dw[0] @ power(
            ((m @ r).transpose(0, 2, 1).reshape(-1, left)), damp, 0.96
        )
        dw[1] = lpre @ dw[1].reshape(width, left, right) @ rpre
        dw[2] = (power(h, damp, 0.96) @ dw[2].reshape(width, right, 8)).reshape(
            width, -1
        )
        if mode == "full":
            dp = []
            for j in range(3):
                dz = (errors[j] @ w[j].reshape(width, -1).T) * der[j]
                dp.append([axes[j] @ dz, dz.sum(axis=0)])
            moment = 0.9 * moment + 0.1 * np.array(dp)
            variance = 0.99 * variance + 0.01 * np.square(dp)
            p -= 0.01 * moment / (variance**0.5 + 1e-17) / (1 + step / 8) ** 5
        for i in [2] if mode == "frozen" else range(3):
            w[i] -= (
                min(0.17, 0.25 * np.linalg.norm(w[i]) / (1e-30 + np.linalg.norm(dw[i])))
                * dw[i]
            )
    return history, p, w, scale, initial


def polish(x, res, p, w, s, kind, mode, base):
    phi, der = zip(*(activ(z, t, kind) for z, t in zip(p, x)))
    old, (lhs, m, r, h) = forward(phi, w)
    grad = (-res * s).reshape(len(h), -1)
    dh = (grad @ r.T).reshape(len(lhs), -1)
    dr = (
        (h.T @ grad)
        .reshape(len(r), len(x[2]), 8)
        .transpose(1, 0, 2)
        .reshape(len(x[2]), -1)
    )
    dl = dh @ m.transpose(1, 0, 2).reshape(lhs.shape[1], -1).T
    dm = (
        (lhs.T @ dh)
        .reshape(lhs.shape[1], len(x[1]), -1)
        .transpose(1, 0, 2)
        .reshape(len(x[1]), -1)
    )
    delta = []
    dp = []
    for j, g in enumerate([dl, dm, dr]):
        delta.append((phi[j].T @ g).reshape(w[j].shape))
        dz = (g @ w[j].reshape(len(w[j]), -1).T) * der[j]
        dp.append([x[j] @ dz, dz.sum(axis=0)])
    dp = np.array(dp)
    if mode != "full":
        dp.fill(0)
    if mode == "frozen":
        for d in delta[:2]:
            d.fill(0)
    rate = base / (np.sum(dp**2) + sum(np.sum(d**2) for d in delta) + 1e-100)
    for _ in range(24):
        newp = p - rate * dp
        neww = [z - rate * g for z, g in zip(w, delta)]
        new = forward([activ(z, t, kind)[0] for z, t in zip(newp, x)], neww)[0]
        after = np.sum((res - (new - old) * s) ** 2)
        if after < base:
            p[:] = newp
            for a, b in zip(w, neww):
                a[:] = b
            return float(after / base)
        rate *= 0.5
    return 1.0
