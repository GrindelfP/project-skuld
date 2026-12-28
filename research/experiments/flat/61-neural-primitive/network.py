"""Deep sinusoidal network with learned exponential envelopes."""

import numpy as np
from scipy import linalg as la
from dynamics import OUT

# (width, slope range, initialization RMS scale, layer step scale)
GROUPS = (
    (64, 16.0, 0.16, 1.0),
    (98, 33.0, 1.0e-10, 1.0e-2),
    (124, 49.0, 1.0e-14, 1.0e-4),
    (148, 68.0, 1.0e-17, 1.0e-6),
)


def initialize(rng):
    p = []
    for n, freq, gain, _ in GROUPS:
        w = rng.uniform(-freq, freq, n)
        b = rng.uniform(-np.pi, np.pi, n)
        c = rng.uniform(-0.88 * freq, 0.88 * freq, n) * rng.uniform(0.1, 1.0, n)
        p.extend([np.stack([w, b, c]), rng.normal(size=(n, OUT)) * gain / np.sqrt(n)])
    p += [
        rng.normal(size=OUT) * 0.05,
        np.diag(rng.uniform(2.8, 3.2, OUT)) + 0.04 * rng.normal(size=(OUT, OUT)),
    ]
    return p


def layer(x, W):
    w, b, c = W
    t = x[:, None] * w + b
    shifted = x[:, None] - np.sign(c)
    env = np.exp(c * shifted)
    H, P = env * np.sin(t), env * np.cos(t)
    return H, P * w + H * c, P, shifted


def activations(x, p, group=None, plain=False):
    u = np.broadcast_to(p[-2], (len(x), OUT)).copy()
    du = np.zeros_like(u)
    saved = None
    for k in range(len(GROUPS)):
        W, V = p[2 * k : 2 * k + 2]
        H, dH, P, shifted = layer(x, W)
        u += H @ V
        du += dH @ V
        if k == group:
            saved = H, dH, P, shifted
    if plain:
        G, Gp, Gpp = u, np.ones_like(u), np.zeros_like(u)
    else:
        Gpp = -np.sin(u)
        G, Gp = -Gpp, np.cos(u)
    return G, Gp * du, Gp, Gpp * du, saved


def predict(x, p, mode):
    return activations(x, p, plain=mode == "plain")[0] @ p[-1]


def residual(x, p, s, mode, group=None, scale=1.0):
    G, dG, Gp, dGp, saved = activations(x, p, group, mode == "plain")
    C = p[-1]
    R, D, F = s
    r = ((R @ (G @ C)[..., None])[..., 0] + D * (dG @ C) + F).ravel()
    if group is None:
        return r
    n = len(x)
    # Assemble only the selected parameter columns.
    w, v = 2 * group, 2 * group + 1
    idx = [] if mode == "frozen" else ([v] if mode == "features" else [w, v]) + [-2]
    idx.append(-1)
    mult = {w: scale / GROUPS[group][3], v: 1.0, -2: 1.0, -1: scale}
    J = np.empty((n, OUT, sum(p[j].size for j in idx)))
    J[:, :, -C.size :] = (
        R[:, :, None, :] * (scale * G[:, None, :, None])
        + (D[..., None] * np.eye(OUT))[:, :, None, :] * (scale * dG[:, None, :, None])
    ).reshape(n, OUT, -1)
    if mode != "frozen":
        H, dH, P, shifted = saved
        W, V = p[w], p[v]
        K = D[..., None] * C.T
        M = (R @ C.T) * Gp[:, None, :] + K * dGp[:, None, :]
        K *= Gp[:, None, :]
        J[:, :, -C.size - OUT : -C.size] = M
        start = W.size if w in idx else 0
        J[:, :, start : start + V.size] = (
            M[:, :, None, :] * H[:, None, :, None]
            + K[:, :, None, :] * dH[:, None, :, None]
        ).reshape(n, OUT, -1)
        if w in idx:
            L = K @ (V.T * mult[w])
            Q = M @ (V.T * mult[w])
            T = Q * P[:, None, :] + L * (P * W[2] - H * W[0])[:, None, :]
            a = V.shape[0]
            J[:, :, 2 * a : 3 * a] = (
                Q * (H * shifted)[:, None, :] + L * (H + dH * shifted)[:, None, :]
            )
            J[:, :, a : 2 * a] = T
            J[:, :, :a] = T * x[:, None, None] + L * P[:, None, :]
    if mode == "fixed_mix":
        # Supplemental control. Keep the blocks of incoming mixture weights
        # at their original values, but train their biases and the other layers.
        idx.remove(v)
        J = np.concatenate((J[:, :, :start], J[:, :, start + V.size :]), axis=-1)
    return r, J.reshape(n * OUT, -1), idx, mult


def update(p, idx, mult, d):
    q = p.copy()
    k = 0
    for j in idx:
        z = p[j]
        q[j] = z + mult[j] * d[k : k + z.size].reshape(z.shape)
        k += z.size
    return q


def norm(a):
    return np.sqrt(a @ a)


STEPS = (14, 12, 12, 12)


def optimize(points, system, p, mode, batches, verbose=False, *, observe_group=None):
    if mode not in {"full", "features", "plain", "frozen", "fixed_mix"}:
        raise ValueError(mode)
    history = []
    for group, steps in enumerate(STEPS):
        lam = 3.0e-3
        for i in range(steps):
            subset = batches[sum(STEPS[:group]) + i]
            x = points[subset]
            s = tuple(a[subset] for a in system)
            scale = 0.7 if group == 0 and i < 6 else 0.1
            r, J, idx, mult = residual(x, p, s, mode, group, scale)
            rms = norm(r) / np.sqrt(len(r))
            delta = 3 * rms

            # Pseudo-Huber loss with fixed scale during each trial.
            def loss(e):
                z = e / delta
                return np.sum(z * z / (1 + np.sqrt(1 + z * z)))

            f0 = loss(r)
            weights = (1 + (r / delta) ** 2) ** (-0.25)
            J *= weights[:, None]
            gram = J.T @ J
            g = -J.T @ (weights * r)
            diag = np.diag_indices(len(g))
            old = gram[diag].copy()
            attempts = 0
            accepted = False
            for j in range(15):
                gram[diag] = old + lam
                try:
                    root = la.cho_factor(gram, check_finite=False)
                    d = la.cho_solve(root, g, check_finite=False)
                except la.LinAlgError:
                    lam *= 5
                    continue
                first = d
                for _ in range(4):
                    q = update(p, idx, mult, d)
                    a = residual(x, q, s, mode)
                    attempts += 1
                    if loss(a) < f0:
                        accepted = True
                        break
                    dr = weights * (r - a) + J @ d
                    adjust = la.cho_solve(root, J.T @ dr, check_finite=False)
                    if norm(adjust) > 0.9 * norm(first):
                        break
                    d = first + adjust
                if accepted:
                    p = q
                    break
                lam *= 5
            if accepted:
                tangent = J @ d
                defect = norm(weights * (a - r) - tangent) / max(
                    norm(tangent), 1.0e-300
                )
                fraction = norm(weights * a) / norm(weights * r)
            history.append(
                [
                    group,
                    i,
                    float(rms),
                    float(lam),
                    attempts,
                    accepted,
                    float(f0),
                    float(loss(a) if accepted else f0),
                    float(defect) if accepted else None,
                    float(fraction) if accepted else None,
                ]
            )
            if verbose and (i % 5 == 0 or i + 1 == steps or not accepted):
                print(history[-1], np.max(abs(p[2 * group + 1])), flush=True)
            if not accepted:
                lam = 3.0e-3
                continue
            lam = max(1.0e-10, lam * 0.1)
        if observe_group is not None:
            observe_group(group, p)
    return p, history
