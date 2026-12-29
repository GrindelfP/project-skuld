"""Independent least-squares controls for a direct multi-output operator.

These are diagnostic non-neural fits, not neural integration methods. Training
and validation labels must be independent of the unknown prediction tasks.
"""

import numpy as np
import scipy.linalg as la

from network import activation, forward


_CUTOFFS = (1e-9, 1e-11, 1e-13, 1e-14, 1e-15, 1e-16)
_EPS = np.finfo(np.float64).eps


def _digits(pred, truth):
    # Equal values cannot justify more than double-precision relative accuracy.
    error = np.abs((pred - truth) / truth)
    return -np.log10(np.maximum(error, _EPS))


def _features(x, branches, kind):
    parts = [np.ones((len(x), 1))]
    if kind != "head":
        parts.append(x)
    for weights, names, _scale in branches:
        _, states = forward(x, weights, names, features=True)
        if kind == "head":
            parts.append(states[-1][:, :-1])
            continue
        parts.extend(state[:, :-1] for state in states[1:])
        if kind == "paths":
            if len(names) != 2:
                raise ValueError("paths requires exactly two hidden layers")
            slopes = [activation(states[i] @ weights[i], names[i])[1] for i in range(2)]
            for i in range(2):
                parts.append(
                    (states[i][:, :, None] * slopes[i][:, None, :]).reshape(len(x), -1)
                )
            parts.append(
                (
                    states[0][:, :, None, None]
                    * slopes[0][:, None, :, None]
                    * slopes[1][:, None, None, :]
                ).reshape(len(x), -1)
            )
    return np.column_stack(parts)


def _tangent(x, branches):
    values, blocks = [], []
    for weights, names, scale in branches:
        value, jac = forward(x, weights, names, jacobian=True)
        values.append(scale * value)
        blocks.append(scale * jac.reshape(len(x) * value.shape[1], -1))
    return sum(values), np.column_stack(blocks)


def _poly(x, degree):
    # The input coordinates are already in the network's coordinates.
    a = np.polynomial.chebyshev.chebvander(x[:, 0], degree)
    b = np.polynomial.chebyshev.chebvander(x[:, 1], degree)
    return np.column_stack(
        [a[:, i] * b[:, j] for i in range(degree + 1) for j in range(degree + 1 - i)]
    )


def _svd(matrix):
    norms = la.norm(matrix, axis=0)
    norms[norms == 0] = 1.0
    u, s, vt = la.svd(matrix / norms, full_matrices=False, check_finite=True)
    return norms, u, s, vt


def _solve_all(
    matrix,
    target,
    validation,
    vtarget,
    predict,
    baseline_v,
    baseline_z,
    mode,
    tangent=False,
):
    """Evaluate every threshold from one SVD and return candidates."""
    norms, u, s, vt = _svd(matrix)
    projections = u.T @ target
    candidates = []
    for cutoff in _CUTOFFS:
        rank = int(np.count_nonzero(s > (s[0] * cutoff))) if len(s) else 0
        if rank:
            coefficients = vt[:rank].T @ (projections[:rank] / s[:rank, None])
            coefficients /= norms[:, None]
        else:
            coefficients = np.zeros((matrix.shape[1], target.shape[1]))
        vp = validation @ coefficients
        zp = predict @ coefficients
        if tangent:
            vp = vp.reshape(vtarget.shape)
            zp = zp.reshape(baseline_z.shape)
        vp = vp + baseline_v
        zp = zp + baseline_z
        digits = _digits(vp, vtarget)
        stats = {
            "min": float(np.min(digits)),
            "mean": float(np.mean(digits)),
            "max": float(np.max(digits)),
        }
        meta = {
            "criterion": "maximum minimum relative correct digits on validation",
            "weighting": mode,
            "weight_definition": {
                "absolute": "1",
                "relative": "1 / abs(y[i, j])",
                "sample_l2": "1 / L2_norm(y[i, :])",
                "channel_l2": "1 / L2_norm(y[:, j])",
            }[mode],
            "cutoff_relative_to_largest_singular_value": cutoff,
            "rank": rank,
            "columns": int(matrix.shape[1]),
            "validation_digits": stats,
            "digit_floor": "relative error floored at float64 epsilon",
            "column_normalization": "L2 norm after applying training weights; zero columns use 1",
            "tie_break": "first candidate in weighting then cutoff order",
        }
        candidates.append((zp, meta))
    return candidates


def _fit_features(x, y, vx, vy, z, feature_fn, path=False):
    m, v, p = (feature_fn(t) for t in (x, vx, z))
    candidates = []
    # One shared row weight balances the six-channel target for each sample.
    modes = (
        ("absolute", "sample_l2")
        if path
        else ("absolute", "relative", "sample_l2", "channel_l2")
    )
    for mode in modes:
        if mode == "relative":
            # Different row weights per output require separate SVDs and can
            # select a different rank for each output at the same cutoff.
            per_output = []
            for j in range(y.shape[1]):
                w = 1.0 / np.abs(y[:, j])
                per_output.append(
                    _solve_all(
                        m * w[:, None],
                        (y[:, j] * w)[:, None],
                        v,
                        vy[:, j : j + 1],
                        np.vstack((v, p)),
                        0,
                        0,
                        mode,
                    )
                )
            for k, cutoff in enumerate(_CUTOFFS):
                combined = np.column_stack([out[k][0][:, 0] for out in per_output])
                vpred, pred = combined[: len(v)], combined[len(v) :]
                digits = _digits(vpred, vy)
                meta = per_output[0][k][1].copy()
                meta["rank"] = [out[k][1]["rank"] for out in per_output]
                meta["validation_digits"] = {
                    "min": float(digits.min()),
                    "mean": float(digits.mean()),
                    "max": float(digits.max()),
                }
                candidates.append((pred, meta))
        elif mode == "sample_l2":
            w = 1.0 / la.norm(y, axis=1)
            candidates.extend(
                _solve_all(m * w[:, None], y * w[:, None], v, vy, p, 0, 0, mode)
            )
        else:
            scales = la.norm(y, axis=0) if mode == "channel_l2" else np.ones(y.shape[1])
            candidates.extend(_solve_all(m, y / scales, v, vy / scales, p, 0, 0, mode))
            # Predictions and validation digits must be restored to network units.
            for k in range(len(candidates) - len(_CUTOFFS), len(candidates)):
                pred, meta = candidates[k]
                candidates[k] = (pred * scales, meta)
            if mode == "channel_l2":
                for _, meta in candidates[-len(_CUTOFFS) :]:
                    meta["channel_scales"] = scales.tolist()
    return max(candidates, key=lambda item: item[1]["validation_digits"]["min"])


def _fit_tangent(x, y, vx, vy, z, branches):
    base, m = _tangent(x, branches)
    vb, v = _tangent(vx, branches)
    zb, p = _tangent(z, branches)
    target = (y - base).reshape(-1, 1)
    candidates = []
    for mode in ("absolute", "relative", "channel_l2"):
        if mode == "relative":
            w = 1.0 / np.abs(y)
        elif mode == "channel_l2":
            w = np.broadcast_to(1.0 / la.norm(y, axis=0), y.shape)
        else:
            w = np.ones_like(y)
        candidates.extend(
            _solve_all(
                m * w.reshape(-1, 1),
                target * w.reshape(-1, 1),
                v,
                vy,
                p,
                vb,
                zb,
                mode,
                tangent=True,
            )
        )
        if mode == "channel_l2":
            for _, meta in candidates[-len(_CUTOFFS) :]:
                meta["channel_scales"] = la.norm(y, axis=0).tolist()
    return max(candidates, key=lambda item: item[1]["validation_digits"]["min"])


def fit_controls(x, y, vx, vy, z, initial, broad, include_poly):
    """Fit controls and choose each cutoff using validation worst-case digits.

    Each branch is (weights, hidden activation names, output scale). Predictions
    and target arrays are in network units. No files are read or written.
    """
    x, y, vx, vy, z = (np.asarray(a, dtype=np.float64) for a in (x, y, vx, vy, z))
    if (
        x.ndim != 2
        or vx.ndim != 2
        or z.ndim != 2
        or any(a.shape[1] != 2 for a in (x, vx, z))
    ):
        raise ValueError("x, vx, z must have shape (N, 2)")
    if y.shape != (len(x), 6) or vy.shape != (len(vx), 6) or not len(x) or not len(vx):
        raise ValueError("y and vy must be nonempty arrays with six outputs")
    if (
        not all(np.isfinite(a).all() for a in (x, y, vx, vy, z))
        or np.any(y == 0)
        or np.any(vy == 0)
    ):
        raise ValueError(
            "inputs must be finite and all training and validation labels nonzero"
        )
    result = {}
    for prefix, branches in (("", initial), ("broad_", broad)):
        if not prefix:
            result["head_ls"] = _fit_features(
                x, y, vx, vy, z, lambda a: _features(a, branches, "head")
            )
        result[prefix + "dictionary"] = _fit_features(
            x, y, vx, vy, z, lambda a: _features(a, branches, "dictionary")
        )
        result[prefix + "tangent"] = _fit_tangent(x, y, vx, vy, z, branches)
        result[prefix + "paths"] = _fit_features(
            x, y, vx, vy, z, lambda a: _features(a, branches, "paths"), path=True
        )
    if include_poly:
        for degree in (12, 13, 14, 18):
            result[f"poly_{degree}"] = _fit_features(
                x, y, vx, vy, z, lambda a, d=degree: _poly(a, d)
            )
    return result
