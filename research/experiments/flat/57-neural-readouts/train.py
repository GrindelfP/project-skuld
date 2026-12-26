"""Three independent neural readouts; predictions are saved without reference scoring."""

import copy
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from physics import PARAM_SETS, integrand_transformed
from utils.paths import get_mirror_path

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
SEEDS = (11, 22, 33, 44, 55, 66, 77, 88)
METHODS = ("flux", "flow", "wave")
WIDTH = 32
POINTS = 1024
STEPS = 120


class Readout(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind != "flow":
            self.w = nn.Parameter(torch.randn(WIDTH, 3) * 2)
            self.b = nn.Parameter(torch.randn(WIDTH))
        if kind == "flow":
            self.slopes = nn.Parameter(torch.randn(WIDTH, 3))
            self.shifts = nn.Parameter(torch.randn(WIDTH, 3))
            self.conditional = nn.Parameter(torch.randn(WIDTH, 3) * 0.5)
        n = WIDTH * 3 + 3 if kind == "flux" else WIDTH
        self.output = nn.Parameter(torch.randn(n, len(PARAM_SETS)) * 0.02)

    def features(self, x):
        if self.kind == "wave":
            return torch.cos(x @ self.w.T + self.b)
        if self.kind == "flux":
            phase = x @ self.w.T + self.b
            features = (1 - 2 * x[:, None, :]) * torch.sin(phase)[:, :, None] + x[
                :, None, :
            ] * (1 - x[:, None, :]) * torch.cos(phase)[:, :, None] * self.w[None, :, :]
            return torch.cat((features.flatten(1), 2 * x), dim=1)
        # Each conditional logistic density integrates to one for fixed preceding coordinates.
        c = self.conditional
        offsets = torch.stack(
            (
                torch.zeros_like(x[:, :1] * c[None, :, 0]),
                x[:, :1] * c[None, :, 0],
                x[:, :1] * c[None, :, 1] + x[:, 1:2] * c[None, :, 2],
            ),
            dim=-1,
        )
        shifts = self.shifts[None, :, :] + offsets
        slope = F.softplus(self.slopes)[None, :, :] + 0.05
        low = torch.sigmoid(-slope * shifts)
        high = torch.sigmoid(slope * (1 - shifts))
        z = torch.sigmoid(slope * (x[:, None, :] - shifts))
        density = slope * z * (1 - z) / (high - low).clamp_min(1e-15)
        return density.prod(dim=-1)

    def forward(self, x):
        return self.features(x) @ self.output

    def readout(self):
        if self.kind == "wave":
            basis = torch.cos(self.b + self.w.sum(dim=1) / 2) * torch.sinc(
                self.w / (2 * math.pi)
            ).prod(dim=1)
        elif self.kind == "flux":
            basis = torch.cat((torch.zeros(WIDTH * 3), torch.ones(3)))
        else:
            basis = torch.ones(WIDTH)
        return basis @ self.output


def validate():
    # Test the analytical divergence against autograd, and density normalizers against CDF endpoints.
    torch.manual_seed(904)
    x = torch.rand(4, 3, requires_grad=True)
    model = Readout("flux")
    phase = x @ model.w.T + model.b
    component = x[:, None, :] * (1 - x[:, None, :]) * torch.sin(phase)[:, :, None]
    divergence = torch.stack(
        [
            torch.autograd.grad(component[:, k, j].sum(), x, retain_graph=True)[0][:, j]
            for k in range(WIDTH)
            for j in range(3)
        ],
        dim=1,
    )
    assert torch.allclose(divergence, model.features(x)[:, : WIDTH * 3], atol=1e-12)
    model = Readout("wave")
    # Check the one-dimensional primitive at a generic learned frequency.
    u = torch.tensor(0.37, requires_grad=True)
    w, b = model.w[0, 0], model.b[0]
    primitive = torch.sin(w * u + b) / w
    derivative = torch.autograd.grad(primitive, u)[0]
    assert torch.allclose(derivative, torch.cos(w * u + b), atol=1e-12)
    # A zero-frequency ridge integrates to its constant value, including sinc's removable singularity.
    with torch.no_grad():
        model.w.zero_()
    assert torch.allclose(
        model.readout(), torch.cos(model.b) @ model.output, atol=1e-12
    )
    model = Readout("flow")
    slope = F.softplus(model.slopes) + 0.05
    low = torch.sigmoid(-slope * model.shifts)
    high = torch.sigmoid(slope * (1 - model.shifts))
    assert torch.allclose((high - low) / (high - low), torch.ones_like(low), atol=1e-12)
    u = torch.tensor(0.37, requires_grad=True)
    cdf = (torch.sigmoid(slope * (u - model.shifts)) - low) / (high - low)
    derivative = torch.autograd.grad(cdf.sum(), u)[0]
    z = torch.sigmoid(slope * (u - model.shifts))
    assert torch.allclose(
        derivative, (slope * z * (1 - z) / (high - low)).sum(), atol=1e-12
    )


def run(kind, seed):
    torch.manual_seed(seed)
    initial = Readout(kind)
    # The same nonuniform sample and initial weights are reused for both modes.
    x = torch.rand(POINTS, 3).pow(1.5)
    target = torch.stack(
        [integrand_transformed(x, *p) for p in PARAM_SETS], dim=1
    ).detach()
    scale = target.abs().amax(dim=0).clamp_min(1e-12)
    records = []
    for mode in ("full", "frozen"):
        model = copy.deepcopy(initial)
        if mode == "frozen":
            for name, param in model.named_parameters():
                param.requires_grad_(name == "output")
        optim = torch.optim.LBFGS(
            [p for p in model.parameters() if p.requires_grad],
            lr=0.8,
            max_iter=1,
            history_size=20,
            line_search_fn=None,
        )
        history = []
        for step in range(STEPS):

            def closure():
                optim.zero_grad()
                loss = torch.asinh((model(x) - target) / scale).square().mean()
                loss.backward()
                return loss

            loss = optim.step(closure)
            history.append(float(loss.detach()))
        with torch.no_grad():
            final = float(torch.asinh((model(x) - target) / scale).square().mean())
            values = model.readout().tolist()
        if not all(math.isfinite(v) for v in values + history + [final]):
            raise RuntimeError(f"Non-finite result for {kind}, {seed}, {mode}")
        records.append(
            dict(
                method=kind,
                seed=seed,
                mode=mode,
                values=values,
                history=history,
                final_loss=final,
                model={
                    name: value.detach().tolist()
                    for name, value in model.named_parameters()
                },
            )
        )
    return records


def main():
    validate()
    results = get_mirror_path(__file__, "results")
    records = []
    start = time.monotonic()
    for method in METHODS:
        for seed in SEEDS:
            records.extend(run(method, seed))
            # Atomic checkpoint, so an interrupted run retains completed pairs.
            temp = results / "trials.tmp"
            temp.write_text(json.dumps(records, allow_nan=False))
            temp.replace(results / "trials.json")
            print(
                f"{method} seed={seed} elapsed={time.monotonic() - start:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
