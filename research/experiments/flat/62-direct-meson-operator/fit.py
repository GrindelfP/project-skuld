"""Joint damped Gauss-Newton training with nonlinear step correction."""

import numpy as np
from scipy import linalg as la
from network import forward


def train(x, target, initial, names, steps, mask=None, verbose=False, floor=1e-15):
    weights = [w.copy() for w in initial]
    history = []
    sizes = [w.size for w in weights]
    if mask is None:
        mask = [True] * len(weights)
    index = np.repeat(mask, sizes)
    damping = 1e-3
    for i in range(steps):
        h, jac = forward(x, weights, names, jacobian=True)
        r = (target - h).ravel()
        rms = np.sqrt(np.mean(r * r))
        J = np.ascontiguousarray(jac.reshape(r.size, -1)[:, index])
        gram = J.T @ J
        rhs = J.T @ r
        diag = np.diag_indices(len(gram))
        diag0 = gram[diag].copy()
        accepted = False
        for trial in range(22):
            gram[diag] = diag0 + damping
            try:
                root = la.cho_factor(gram, check_finite=False)
            except la.LinAlgError:
                damping *= 5
                continue

            def solve(g):
                return la.cho_solve(root, g, check_finite=False)

            step = first = solve(rhs)
            for sub in range(8):
                delta = np.zeros(sum(sizes))
                delta[index] = step
                candidate = [
                    w + d.reshape(w.shape)
                    for w, d in zip(weights, np.split(delta, np.cumsum(sizes)[:-1]))
                ]
                with np.errstate(over="ignore", invalid="ignore"):
                    e = (target - forward(x, candidate, names)).ravel()
                    updated = np.sqrt(np.mean(e * e))
                if updated < rms and (updated < 0.85 * rms or sub >= 2):
                    accepted = True
                    break
                if not np.isfinite(updated):
                    break
                correction = solve(J.T @ (e - r + J @ step))
                if np.linalg.norm(correction) > 0.9 * np.linalg.norm(first):
                    accepted = updated < rms
                    break
                step = first + correction
            if accepted:
                break
            damping *= 5
        defect = (
            float(np.linalg.norm(r - e - J @ step) / max(np.linalg.norm(r), 1e-300))
            if accepted
            else None
        )
        history.append(
            [i, float(rms), float(damping), trial, sub, bool(accepted), defect]
        )
        if verbose and (i % 10 == 0 or i == steps - 1):
            print(*history[-1], flush=True)
        if not accepted:
            break
        weights = candidate
        damping = max(floor, damping * (0.17 if updated < rms * 0.75 else 0.52))
    return weights, history
