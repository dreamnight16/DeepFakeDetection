"""Numerical checks on the same input-response hook used by the native trainer."""
import json
import torch
from torch import nn
from torch.nn import functional as F
from g21.io import atomic_json
from method_ops import install_anchor, sample_weights, select_paths, verify_basis


class ProbeLinear(nn.Linear):
    """Minimal unmerged B00 linear forward used when loralib is unavailable."""
    def __init__(self, width):
        super().__init__(width, 12)
        self.r, self.scaling = 4, 4
        self.lora_dropout = nn.Identity()
        self.fan_in_fan_out = self.merge_weights = False
        self.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.randn(4, width) * .02)
        self.lora_B = nn.Parameter(torch.randn(12, 4) * .02)

    def forward(self, x):
        return super().forward(x) + self.scaling * F.linear(F.linear(x, self.lora_A), self.lora_B)


def check(basis_path=None):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1205)
        u = (torch.load(basis_path, map_location="cpu", weights_only=True).float() if basis_path
             else torch.linalg.qr(torch.randn(32, 8))[0])
        try:
            from loralib import Linear
        except ImportError:
            model, backend = ProbeLinear(len(u)), "B00 algebra fixture"
        else:
            model = Linear(len(u), 12, r=4, lora_alpha=16, merge_weights=False)
            model.bias.requires_grad_(False)
            with torch.no_grad():
                model.lora_B.normal_(0, .02)
            backend = "loralib.Linear"
        verify_basis(model, u)
        x = torch.randn(7, len(u))
        x_sub = torch.randn(5, u.shape[1]) @ u.T
        original_weight = model.weight.detach().clone()
        original = model(x).detach()
        warm = model(x_sub).detach()
        install_anchor(model, u)
        switch = (original - model(x)).abs().max().item()
        optim = torch.optim.Adam([model.lora_A, model.lora_B], lr=.01)
        for _ in range(3):
            optim.zero_grad()
            model(x).square().mean().backward()
            optim.step()
        locked = (model(x_sub) - warm).abs().max().item()
        delta = (original - model(x)).abs().max().item()
        if switch > 2e-5 or locked > 2e-5 or delta < 1e-5 or not torch.equal(original_weight, model.weight):
            raise AssertionError((switch, locked, delta))
        hard = ProbeLinear(len(u))
        with torch.no_grad():
            hard.lora_A.sub_((hard.lora_A @ u) @ u.T)
        hard_error = (hard(x_sub) - F.linear(x_sub, hard.weight, hard.bias)).abs().max().item()
        if hard_error > 2e-5:
            raise AssertionError(hard_error)
        obs = [(i, f"/m{m}/v{v}/{i}.png", str(m), .05 * (8-i)) for i in range(8)
               for m in range(2) for v in range(3)]
        easy, random = select_paths(obs, 2025)
        if len(easy) != len(random) or len(easy) != 12 or set(easy) == set(random):
            raise AssertionError("Source-matched control failed")
        g = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
        ce = torch.linspace(.01, 2., 8)
        select = torch.tensor([False, False, True, False, False, True, True, False])
        for mode in ("Early-easy", "Focal"):
            w = sample_weights(ce, g, select, mode)
            for label in g.unique():
                torch.testing.assert_close(w[g == label].mean(), torch.tensor(1.))
            torch.testing.assert_close(w[g == 0], torch.ones(2))
        return {"backend": backend, "basis": str(basis_path) if basis_path else "synthetic",
                "input_dim": len(u), "basis_dim": u.shape[1], "frozen_weight_identical": True,
                "switch_max_abs": switch, "on_basis_max_abs_after_three_steps": locked,
                "hard_projection_residual": hard_error, "response_change_full_input": delta,
                "matched_online_easy_random_n": len(easy), "per_method_mean_weight": 1.0}


def smoke(args):
    result = check(args.basis)
    if args.out:
        atomic_json(args.out, result)
    print(json.dumps(result, indent=2))
