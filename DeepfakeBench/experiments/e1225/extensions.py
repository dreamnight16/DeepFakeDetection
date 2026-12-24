"""Seven-factor experiments. Equations and controls are defined in EXTENSIONS.md."""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from interventions import GRID, transform
from pair_ops import blur, correct_step
from protocol import SEED


def install_dual(model):
    original = model.forward
    model.response_weight = nn.Parameter(model.head.weight.new_zeros(model.head.in_features))

    def forward(self, data, inference=False):
        with torch.no_grad():
            probe = self.features({"image": blur(data["image"])})
        pred = original(data, inference=inference)
        response = F.normalize(probe, dim=-1) - F.normalize(pred["feat"].detach(), dim=-1)
        shift = response @ self.response_weight
        logits = pred["cls"] + 0.5 * torch.stack((-shift, shift), dim=-1)
        return {**pred, "cls": logits, "prob": logits.softmax(-1)[:, 1]}

    model.forward = MethodType(forward, model)
    return model


def decompose(d):
    mean = d.mean((0, 1), keepdim=True)
    source = d.mean(1, keepdim=True) - mean
    method = d.mean(0, keepdim=True) - mean
    return mean, source, method, d - mean - source - method


def energies(d):
    parts = decompose(d)
    energy = torch.stack([x.square().sum(-1).mean() for x in parts])
    return energy / (d.square().sum(-1).mean() + 1e-8)


def consensus(grads):
    agreement = (grads.amin(0) > 0) | (grads.amax(0) < 0)
    return grads.mean(0) * agreement


def distill(score, teacher, paired):
    if paired:
        center = (teacher[:, :1] + teacher[:, 1:].mean(1, keepdim=True)) / 2
        teacher = teacher - center
    return 4 * F.binary_cross_entropy_with_logits(score / 2, (teacher / 2).sigmoid())


def flatten(values):
    return torch.cat([p.reshape(-1) for p in values])


def unpack(vector, params):
    return tuple(x.view_as(p) for x, p in zip(vector.split([p.numel() for p in params]), params))


def protect(delta, direction):
    reversal = (-torch.dot(delta, direction)).clamp_min(0)
    return delta + reversal * direction, reversal


class Extension:
    def __init__(self, factors, params, config, teacher=None):
        self.factors = factors
        self.params = params
        self.config = config
        self.teacher = teacher
        self.reference = None
        self.early = None
        self.stats = {}

    @torch.no_grad()
    def cre_weights(self, feat, score):
        x = F.pad(feat[:, 1:], (0, 1), value=1)
        if self.reference is None:
            self.reference = x.new_zeros(x.shape[-1])
        estimate = x @ self.reference
        error = estimate - score[:, :1]
        self.reference.sub_(0.05 * (error.unsqueeze(-1) * x).mean((0, 1)))
        self.stats["reference_mae"] = error.abs().mean()
        return F.logsigmoid(1 - score[:, 1:] + estimate).flatten().softmax(0).view_as(estimate)

    def prepare(self, model, images, rows, step, epoch):
        factors = self.factors
        self.stats = {}
        multi = "Multi" in factors
        if multi:
            altered = transform(images, self.config, GRID[step % len(GRID)], step + SEED)
            images = torch.cat((images, altered))
        pred = model({"image": images})
        cls = pred["cls"].reshape(2 if multi else 1, 2, -1, 2)
        scores = cls[..., 1] - cls[..., 0]
        score = scores[0]
        gaps = scores[:, :, 1:] - scores[:, :, :1]
        margin = gaps[0].mean()
        feat = F.normalize(pred["feat"][:score.numel()], dim=-1).reshape(*score.shape, -1)
        rank = F.softplus(-gaps[0]).mean(0)
        other = []
        if "Decomp" in factors:
            energy = energies(feat[:, 1:] - feat[:, :1])
            self.stats.update(zip(("mean", "source", "method", "interaction"), energy.detach()))
            other.append(energy[1] + energy[3])
        if multi:
            other.append(F.smooth_l1_loss(gaps[1], gaps[0]))
        if "KD" in factors or "PlainKD" in factors:
            teacher = score.new_tensor([[self.teacher[p] for p in row] for row in rows])
            other.append(distill(score, teacher, "KD" in factors))
        if "CRE" in factors:
            weights = self.cre_weights(feat, score)
            self.weighted = (weights * gaps[0]).sum()
            self.cre_grad = torch.autograd.grad(self.weighted, self.params, retain_graph=True)
            self.weighted = self.weighted.detach()
        if "Early" in factors and epoch == 0:
            g = flatten(torch.autograd.grad(margin, self.params, retain_graph=True))
            direction = F.normalize(g, dim=0)
            self.early = direction if self.early is None else self.early + direction

        # Only the ranking signal is filtered. Retain the graph up to its last consumer.
        aux = rank.mean() + sum(other)
        if "Grad" in factors:
            grads = torch.stack([flatten(torch.autograd.grad(r, self.params,
                                 retain_graph=bool(other) or i < len(rank) - 1))
                                 for i, r in enumerate(rank)])
            common = consensus(grads)
            self.stats["gradient_ratio"] = common.norm() / (grads.mean(0).norm() + 1e-12)
            if other:
                # Decomposition alone does not involve the head.
                common = common + flatten(torch.autograd.grad(sum(other) + 0 * margin, self.params))
            extra = unpack(common, self.params)
        else:
            extra = torch.autograd.grad(aux, self.params)
        self.before = None
        if "CRE" in factors or ("Early" in factors and epoch > 0):
            self.before = [p.detach().clone() for p in self.params]
        return aux.detach(), margin.detach(), extra

    @torch.no_grad()
    def finish(self, epoch):
        feedback = self.params[0].new_zeros(3)
        if "CRE" in self.factors:
            feedback = correct_step(self.params, self.before, self.cre_grad, self.weighted)
            self.cre_grad = None
        if "Early" in self.factors and epoch > 0:
            delta = flatten([p - b for p, b in zip(self.params, self.before)])
            protected, reversal = protect(delta, F.normalize(self.early, dim=0))
            self.stats["early_reversal"] = reversal
            for p, correction in zip(self.params, unpack(protected - delta, self.params)):
                p.add_(correction)
        self.before = None
        return feedback
