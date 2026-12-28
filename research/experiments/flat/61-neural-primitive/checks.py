"""Local identity and derivative tests. No quadrature, labels or saved states."""

import sys
from pathlib import Path

import numpy as np
import torch
from torch.func import jacrev, jvp

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from physics import D_R2, PARAM_SETS
from dynamics import A, B, MU, OUT, SCALE, readout, system
from network import GROUPS, initialize, predict, residual, update


def check(name, got, expected, tol=3e-12):
    """Maximum absolute error scaled by max(1, |expected|) elementwise."""
    got, expected = np.asarray(got), np.asarray(expected)
    assert got.shape == expected.shape, (name, got.shape, expected.shape)
    error = np.max(np.abs(got - expected) / np.maximum(1, np.abs(expected)))
    assert error < tol, (name, error, tol)
    return error


def local_fields(x, s, z, T):
    """Densities, coordinate fluxes and outgoing fluxes before integration."""
    t = (1 + (x + 1) * ((1 + T) ** 0.25 - 1) / 2) ** 4 - 1
    q = t / (1 + t)
    g = 1 - q / 2
    one, zero = torch.ones_like(x), torch.zeros_like(x)

    def kernel(a, b):
        d, r = D_R2((a + b) / 2, (a - b) / 2)
        return torch.exp(-t * d - q * r)

    W = kernel(one, zero)
    J, K = kernel(s, s), kernel(s, z)
    edge, P, Q = kernel(one, z), kernel(one, one), kernel(zero, zero)
    fields, flux_s, flux_z, boundary = [], [], [], []
    for j in (0, 2):
        f = z**j * edge / W
        fields.append(f)
        flux_s.append(zero)
        flux_z.append(g * z * f)
        boundary.append(g * P / W)
    for i in range(3):
        f = s**i * J
        fields.append(f)
        flux_s.append((g * s - 0.25) * f)
        flux_z.append(zero)
        boundary.append((g - 0.25) * P + (i == 0) * Q / 4)
    # On the diagonal z=s the outgoing flux density is F_z - F_s.
    eta = B / (4 * A)
    for i, j in ((0, 0), (1, 0), (2, 0), (0, 2)):
        f = s**i * z**j * K
        fields.append(f)
        flux_s.append((g * s + eta) * f)
        flux_z.append(g * z * f)
        boundary.append((g + eta) * z**j * edge - eta * s ** (i + j) * J)
    # Zero primitive trial functions leave only the negative folded densities.
    a, b = (s + z) / 2, (s - z) / 2
    for i, j, m, n in dict.fromkeys(
        (min(i, j), max(i, j), m, n) for i, j, m, n in PARAM_SETS
    ):
        folded = (a**i * b**j + b**i * a**j) / 2
        fields.append(zero)
        flux_s.append(zero)
        flux_z.append(zero)
        boundary.append(folded * K * t**m / (1 + t) ** (n - 1))
    return tuple(
        torch.stack(items, dim=1) for items in (fields, flux_s, flux_z, boundary)
    )


def check_equations(rng, T):
    x = torch.from_numpy(np.r_[-1.0, rng.uniform(-1, 1, 128), 1.0])
    s = torch.from_numpy(rng.uniform(size=len(x)))
    z = s * torch.from_numpy(rng.uniform(size=len(x)))
    t = (1 + (x + 1) * ((1 + T) ** 0.25 - 1) / 2) ** 4 - 1
    d, r = D_R2((s + z) / 2, (s - z) / 2)
    log_k = -MU * t + B * s * t + t**2 / (1 + t) * (A * s**2 - (A + B) * z**2)
    exponent = check("exponent", log_k, -t * d - t / (1 + t) * r, 5e-14)

    # This tests the ODE pointwise as a divergence theorem identity. All edge
    # terms use the same free coordinates as their corresponding densities.
    def fields(*args):
        return local_fields(*args, T)

    xyz = (x, s, z)
    directions = [
        tuple(torch.full_like(x, float(k == j)) for k in range(3)) for j in range(3)
    ]
    (f, _, _, boundary), (dx, _, _, _) = jvp(fields, xyz, directions[0])
    _, (_, ds, _, _) = jvp(fields, xyz, directions[1])
    _, (_, _, dz, _) = jvp(fields, xyz, directions[2])
    R, D, F = system(x.numpy(), T)
    raw = np.einsum("nij,nj->ni", R, f.numpy() / SCALE) + D * dx.numpy() / SCALE + F
    expected = ds + dz - boundary
    ode = check("local balance", raw * SCALE, expected)
    # The zero trial primitive above cannot check its derivative coefficient.
    dx_du = (1 + t) ** 0.25 / (2 * ((1 + T) ** 0.25 - 1))
    derivative = check("primitive derivative", D[:, 9:], dx_du[:, None].expand(-1, 6))
    return exponent, ode, derivative


def autodiff(x, p, coeffs, plain):
    """A separate torch forward graph. Differentiate in x then in all weights."""
    x = torch.from_numpy(x)
    R, D, F = map(torch.from_numpy, coeffs)
    params = tuple(map(torch.from_numpy, p))

    def equation(weights):
        w, b, c = torch.cat(weights[:-2:2], dim=1)
        v = torch.cat(weights[1:-2:2])

        def model(t):
            h = torch.exp(t[:, None] * c - c.abs()) * torch.sin(t[:, None] * w + b)
            y = h @ v + weights[-2]
            return (y if plain else torch.sin(y)) @ weights[-1]

        y, dy = jvp(model, (x,), (torch.ones_like(x),))
        return (torch.einsum("nij,nj->ni", R, y) + D * dy + F).flatten(), y

    value, y = equation(params)
    jac = jacrev(lambda p: equation(p)[0])(params)
    return value.numpy(), y.numpy(), [a.flatten(1).numpy() for a in jac]


def check_network(rng):
    x = np.r_[-1.0, rng.uniform(-1, 1, 4), 1.0]
    coeffs = system(x, 80.0)
    p = initialize(rng)
    # Avoid testing a vanishing Jacobian for the later groups.
    for k in range(len(GROUPS)):
        v = p[2 * k + 1]
        v[:] = rng.normal(size=v.shape) * 0.2 / np.sqrt(len(v))
    errors = dict(
        forward=0.0, residual=0.0, W=0.0, V=0.0, bias=0.0, output=0.0, update=0.0
    )
    for plain in (False, True):
        r0, y0, j0 = autodiff(x, p, coeffs, plain)
        for mode in (
            ("plain",) if plain else ("full", "features", "frozen", "fixed_mix")
        ):
            errors["forward"] = max(
                errors["forward"], check(mode, predict(x, p, mode), y0)
            )
            for k, (_, _, _, step) in enumerate(GROUPS):
                scale = 0.7 if k == 0 else 0.1
                r, jac, idx, mult = residual(x, p, coeffs, mode, k, scale)
                errors["residual"] = max(errors["residual"], check(mode, r, r0))
                w, v = 2 * k, 2 * k + 1
                active = [w, v, -2, -1]
                if mode == "features":
                    active = active[1:]
                elif mode == "fixed_mix":
                    active.remove(v)
                elif mode == "frozen":
                    active = active[-1:]
                assert idx == active, (mode, k, idx)
                names = {w: "W", v: "V", -2: "bias", -1: "output"}
                scales = {w: scale / step, v: 1.0, -2: 1.0, -1: scale}
                offset = 0
                delta = rng.normal(size=jac.shape[1]) * step * 0.001
                trial = p.copy()
                for j in active:
                    label = names[j]
                    block = slice(offset, offset + p[j].size)
                    e = check((mode, k, label), jac[:, block] / scales[j], j0[j])
                    errors[label] = max(errors[label], e)
                    trial[j] = p[j] + scales[j] * delta[block].reshape(p[j].shape)
                    offset = block.stop
                assert offset == jac.shape[1]
                updated = update(p, idx, mult, delta)
                for a, b in zip(updated, trial, strict=True):
                    errors["update"] = max(errors["update"], check(mode, a, b, 1e-15))
    endpoints = rng.normal(size=(2, OUT))
    changes = endpoints[1] * SCALE - endpoints[0] * SCALE
    expected = [changes[9 + 3 * (m - 1) + i + j] for i, j, m, n in PARAM_SETS]
    errors["readout"] = check("readout", readout(endpoints), expected)
    return errors


if __name__ == "__main__":
    torch.set_num_threads(1)
    rng = np.random.default_rng(139831)
    maxima = np.max([check_equations(rng, T) for T in (80.0, 76.5)], axis=0)
    errors = dict(zip(("exponent", "balance", "chain_rule"), maxima, strict=True))
    errors.update(check_network(rng))
    print("Max scaled discrepancies")
    for name, value in errors.items():
        print(f"{name:12s} {value:.3e}")
