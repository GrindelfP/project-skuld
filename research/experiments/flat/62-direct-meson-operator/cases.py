"""Physical graph parameters, disjoint whole-function splits, and unit conversion."""

import numpy as np

# x0,x1 in [-1,1] parameterise common mass M and q=-PP.
CENTER = np.array([0.30, 0.49])
SPAN = np.array([0.03, 0.095])
SCALE = np.array([1.0, 0.3, 0.1, 1.0, 0.3, 0.1])
UNIQUE = [0, 1, 3, 4, 5, 7]
EXPAND = [0, 1, 1, 2, 3, 4, 4, 5]


def decode(x):
    return CENTER + x * SPAN


def encode(p):
    return (np.asarray(p) - CENTER) / SPAN


def in_gap(x):
    return (np.abs(x[:, 0]) < 0.12) & (np.abs(x[:, 1]) < 0.48)


def sample(seed, count, edge):
    rng = np.random.default_rng(seed)
    raw = rng.uniform(-1, 1, size=(count * 3, 2))
    if edge:
        raw = np.sin(raw * np.pi / 2)
    return raw[~in_gap(raw)][:count]


def splits():
    train = sample(300514, 1024, True)
    validation = sample(961518, 256, True)
    test = sample(710952, 96, False)
    gap = np.random.default_rng(560814).uniform(-1, 1, size=(32, 2)) * [0.12, 0.48]
    corners = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    sets = {
        k: decode(v)
        for k, v in zip(
            ("train", "validation", "test", "gap", "corners"),
            (train, validation, test, gap, corners),
            strict=True,
        )
    }
    sets["legacy"] = np.array([[0.3, 0.70**2]])
    all_cases = np.vstack(list(sets.values()))
    assert len(np.unique(all_cases, axis=0)) == len(all_cases)
    assert not np.any(in_gap(encode(np.vstack((sets["train"], sets["validation"])))))
    return sets
