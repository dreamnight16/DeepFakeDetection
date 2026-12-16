"""Frozen endpoint, bridge and time-score estimators. All scores require x alone."""

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

ARMS = [
    "CE",
    "rank",
    "mixup",
    "time",
    "random_time",
    "bridge",
    "bins",
    "velocity",
    "reverse",
    "continuous",
    "TS2",
    "TS4",
    "TS8",
    "TS16",
    "G_direct",
    "H_normal",
    "H_edit",
    "H_joint",
    "H_difference",
]


class PathHead(nn.Module):
    def __init__(self, d, arm):
        super().__init__()
        self.arm = arm
        self.k = int(arm[2:]) if arm.startswith("TS") else 4
        n = d if arm in ("velocity", "reverse") else 5 if arm == "bins" else 1
        self.net = nn.Sequential(
            nn.Linear((2 * d if arm == "reverse" else d) + 3, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, n),
        )

    def forward(self, x, t=0.0, branch=0.0):
        col = x[:, :1] * 0
        t = col + t
        return self.net(torch.cat([x, t, t * t, col + branch], 1))

    def loss(self, r, f, n):
        arm = self.arm
        t = torch.rand_like(r[:, :1])
        b = (torch.rand_like(t) > 0.5).float()
        if arm in ("random_time", "mixup"):
            f = f.roll(1, 0)
        if arm in ("G_direct", "H_edit"):
            r = n
        if arm == "H_normal":
            f = n
        if arm in ("CE", "G_direct"):
            return F.binary_cross_entropy_with_logits(self(torch.lerp(r, f, b)), b)
        if arm == "rank":
            return F.softplus(self(r) - self(f)).mean()
        if arm == "bins":
            j = torch.randint(5, (len(t),), device=r.device)
            return F.cross_entropy(self(torch.lerp(r, f, j[:, None] / 4)), j)
        if arm == "reverse":
            # Conditional denoising of the source, with independent Gaussian corruption.
            eps = torch.randn_like(r)
            return F.mse_loss(self(torch.cat([(1 - t) * r + t * eps, f], 1), t), r)
        if arm == "velocity":
            return F.mse_loss(self(torch.lerp(r, f, t), t), f - r)
        if arm.startswith("TS") or arm in ("H_difference", "H_joint"):
            branch = (
                (torch.rand_like(t) > 0.5).float() if arm == "H_difference" else 0.0
            )
            if arm == "H_difference":
                f = torch.lerp(f, n, branch)
            if arm == "H_joint":
                r = torch.lerp(r, n, torch.rand_like(t))
            j = torch.floor(t * self.k)
            return F.binary_cross_entropy_with_logits(
                self(torch.lerp(r, f, (j + b) / self.k), (j + 0.5) / self.k, branch), b
            )
        x = torch.lerp(r, f, t)
        if arm == "continuous":
            # Time score matching with w=t(1-t), so boundary terms vanish.
            # Partial derivative at fixed x, not the derivative along the interpolation.
            u = t.detach().requires_grad_(True)
            s = self(x.detach(), u)
            dt = torch.autograd.grad(s.sum(), u, create_graph=True)[0]
            return (u * (1 - u) * (0.5 * s.square() + dt) + (1 - 2 * u) * s).mean()
        if arm == "bridge":
            x = x + 0.25 * (t * (1 - t)).sqrt() * torch.randn_like(x)
        if arm in ("time", "random_time", "bridge", "H_normal", "H_edit"):
            return F.mse_loss(self(x), t)
        return F.binary_cross_entropy_with_logits(self(x), t)

    def score(self, x):
        if self.arm == "bins":
            return (self(x).softmax(1) * torch.arange(5, device=x.device)).sum(1) - 2
        if self.arm in ("time", "random_time", "bridge", "H_normal", "H_edit"):
            return 4 * (self(x).flatten() - 0.5)
        if self.arm == "velocity":
            return self(x, 1.0).square().mean(1).sqrt()
        if self.arm == "reverse":
            # Fixed zero-noise initial latent for a deterministic reconstruction diagnostic.
            return (self.recover(x, torch.zeros_like(x)) - x).square().mean(1).sqrt()
        if self.arm.startswith("TS") or self.arm in (
            "H_difference",
            "H_joint",
            "continuous",
        ):
            total = 0
            for j in range(self.k):
                t = (j + 0.5) / self.k
                total = total + self(x, t)
                if self.arm == "H_difference":
                    total = total - self(x, t, 1.0)
            return total.flatten() / (self.k if self.arm == "continuous" else 1)
        return self(x).flatten()

    def recover(self, f, z):
        for j in range(8, 0, -1):
            t = j / 8
            r = self(torch.cat([z, f], 1), t)
            eps = (z - (1 - t) * r) / t
            z = z + (r - eps) / 8
        return z


def fit(r, f, n, arm, seed):
    torch.manual_seed(seed)
    head = PathHead(r.shape[1], arm).to(r.device)
    opt = torch.optim.Adam(head.parameters(), lr=0.0002)
    for _ in range(11):
        for idx in torch.randperm(len(r), device=r.device).split(128):
            opt.zero_grad()
            loss = head.loss(r[idx], f[idx], n[idx])
            loss.backward()
            opt.step()
    if not torch.isfinite(loss):
        raise ValueError(arm)
    return head.eval()


@torch.no_grad()
def path_metrics(head, r, f):
    v = f - r
    if head.arm == "velocity":
        est = head((r + f) * 0.5, 0.5)
        return dict(
            velocity_mse=(est - v).square().mean().item(),
            velocity_cos=F.cosine_similarity(est, v).mean().item(),
        )
    if head.arm == "reverse":
        torch.manual_seed(1024)
        est = torch.stack([head.recover(f, torch.randn_like(f)) for _ in range(8)])
        return dict(
            recovery_mse=(est.mean(0) - r).square().mean().item(),
            variance=est.var(0).mean().item(),
            unchanged_mse=v.square().mean().item(),
        )
    return {}


class Relation(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.a = nn.Linear(d, 32, bias=False)
        self.b = nn.Linear(d, 32, bias=False)

    def forward(self, a, b):
        return (self.a(a) * self.b(b)).sum(1) / np.sqrt(32)


def relation(a, b, neg, seed):
    torch.manual_seed(seed)
    neg = torch.as_tensor(neg, device=a.device, dtype=torch.long)
    net = Relation(a.shape[1]).to(a.device)
    opt = torch.optim.Adam(net.parameters(), lr=0.0002)
    for _ in range(11):
        for i in torch.randperm(len(a), device=a.device).split(128):
            opt.zero_grad()
            loss = (
                F.softplus(-net(a[i], b[i])) + F.softplus(net(a[i], b[neg[i]]))
            ).mean() / 2
            loss.backward()
            opt.step()
    return net.eval()
