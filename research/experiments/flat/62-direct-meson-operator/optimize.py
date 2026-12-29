"""Joint refinement of the two branches, with parameter masks for ablations."""

import numpy as np
from scipy import linalg as la

from fit import train
from model import evaluate, matrices


def perturb(pars, dx):
    candidate = []
    i = 0
    for weights, names, factor in pars:
        updated = []
        for z in weights:
            updated.append(z + dx[i : i + z.size].reshape(z.shape))
            i += z.size
        candidate.append((updated, names, factor))
    assert i == len(dx)
    return candidate


def refine(x, y, pars, steps, mask):
    index = np.repeat(mask * len(pars), [w.size for w in matrices(pars)])
    damping = 1e-11
    history = []
    for i in range(steps):
        y0, jac = evaluate(x, pars, True)
        r = (y - y0).ravel()
        relative = abs(r / y.ravel())
        mult = (1.0 + (relative / (np.mean(relative) * 2.0)) ** 2) ** 0.25 / y.ravel()
        r *= mult
        jac *= mult[:, None]
        scale = np.linalg.norm(jac, axis=0)
        jac /= np.where(scale > 0, scale, 1.0)
        J = jac if index.all() else np.ascontiguousarray(jac[:, index])
        rms = np.linalg.norm(r)
        gram = J.T @ J
        g = J.T @ r
        diag = np.diag_indices(len(gram))
        old = gram[diag].copy()
        best = rms
        for trial in range(20):
            gram[diag] = old + damping
            try:
                chol = la.cho_factor(gram, check_finite=False)
            except la.LinAlgError:
                damping *= 5
                continue
            first = step = la.cho_solve(chol, g, check_finite=False)
            for j in range(10):
                dx = np.zeros(len(index))
                dx[index] = step / np.maximum(scale[index], 1e-300)
                nxt = perturb(pars, dx)
                with np.errstate(over="ignore", invalid="ignore"):
                    e = (y - evaluate(x, nxt)).ravel() * mult
                    value = np.linalg.norm(e)
                if not np.isfinite(value):
                    break
                if value < best:
                    best = value
                    candidate = nxt
                    defect = np.linalg.norm(r - e - J @ step) / rms
                    if best < 0.75 * rms or j > 2:
                        break
                correction = la.cho_solve(
                    chol, J.T @ (e - r + J @ step), check_finite=False
                )
                if np.linalg.norm(correction) > 0.95 * np.linalg.norm(first):
                    break
                step = first + correction
            if best < rms:
                break
            damping *= 4
        else:
            history.append([i, float(rms), float(damping), trial, j, False, None])
            break
        history.append([i, float(rms), float(damping), trial, j, True, float(defect)])
        pars = candidate
        damping = max(1e-15, damping * 0.25)
    return pars, history


MASKS = {
    "full": [True, True, True],
    "frozen": [False, False, True],
    "fixed_first": [False, True, True],
    "flat_first": [True, True, True],
    "flat_second": [True, True, True],
}


def optimize(x, y, initial, mode):
    mask = MASKS[mode]
    history = []
    pars = []
    for (weights, names, s), steps in zip(initial, (155, 160), strict=True):
        if mode == "flat_first":
            names = ("identity", names[1])
        if mode == "flat_second":
            names = (names[0], "identity")
        target = (y - evaluate(x, pars)) / s
        w, h = train(x[:512], target[:512], weights, names, steps, mask)
        pars.append((w, names, s))
        history.append(h)
    pars, h = refine(x, y, pars, 220, mask)
    history.append(h)
    return pars, history
