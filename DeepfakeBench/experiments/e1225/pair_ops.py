"""Auxiliary supervision and actual Adam-step correction, independent of the CE stream."""
import torch
from torch import nn
from torch.nn import functional as F

from e1119_model import projections


class SharedProjection(nn.Module):
    def __init__(self, base, matrix):
        super().__init__()
        self.weight = base.weight.requires_grad_(False)
        self.bias = base.bias.requires_grad_(False)
        self.matrix = matrix

    def forward(self, x):
        # W(I+M)x. A single Parameter is shared by all attention projections.
        return F.linear(x + F.linear(x, self.matrix.weight), self.weight, self.bias)


def install_shared(model):
    layers = list(projections(model.backbone))
    if len(layers) != 96:
        raise ValueError("Expected 24 layers of Q/K/V/O")
    # Share a module so device transfers preserve identity across projections.
    matrix = nn.Module()
    matrix.weight = nn.Parameter(layers[0][1].weight.new_zeros(1024, 1024))
    for name, base in layers:
        parent, key = name.rsplit(".", 1)
        setattr(model.backbone.get_submodule(parent), key, SharedProjection(base, matrix))
    return model


def blur(x):
    return F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), 3, stride=1)


def load_groups(dataset, rows, device):
    images = [dataset.normalize(dataset.to_tensor(dataset.load_rgb(path)))
              for row in rows for path in row]
    return torch.stack(images).to(device)


def pair_terms(model, images, arm):
    kind = arm.objective
    perturbed = kind in {"consistency", "stable", "response", "rank_stable"}
    batch = torch.cat((images, blur(images))) if perturbed else images
    pred = model({"image": batch})
    views = 2 if perturbed else 1
    logits = pred["cls"].reshape(views, 2, -1, 2)
    score = logits[..., 1] - logits[..., 0]
    reference = score[:, :, :1]
    if arm.shuffle:
        reference = reference.flip(1)
    gap = score[:, :, 1:] - reference
    loss = None
    if kind == "ce":
        target = torch.ones_like(score, dtype=torch.long)
        target[:, :, 0] = 0
        loss = F.cross_entropy(logits.flatten(0, 2), target.flatten())
    if kind in {"rank", "common", "rank_stable"}:
        loss = F.softplus(-gap[0]).mean()
    if kind in {"common", "response"}:
        feat = F.normalize(pred["feat"], dim=-1).reshape(*score.shape, -1)
        if kind == "response":
            sensitivity = 1 - (feat[0] * feat[1]).sum(-1)
            loss = F.softplus(10 * (sensitivity[:, 1:] - sensitivity[:, :1])).mean()
        else:
            direction = F.normalize(feat[0, :, 1:] - feat[0, :, :1], dim=-1)
            # Mean pairwise cosine across methods, then compare across sources.
            n = direction.shape[1]
            agreement = (direction.sum(1).square().sum(-1) - direction.square().sum((1, 2))) / (n * (n - 1))
            across = F.cosine_similarity(*direction.mean(dim=1), dim=0)
            loss = loss + 1 - 0.5 * (agreement.mean() + across)
    if kind == "consistency":
        loss = F.smooth_l1_loss(score[1], score[0])
    if kind in {"stable", "rank_stable"}:
        stability = F.smooth_l1_loss(gap[1], gap[0])
        loss = stability if loss is None else loss + stability
    return loss, gap[0].mean()


def auxiliary_grad(loss, params, arm):
    if loss is None:
        return None
    # Response depends only on features. The classification head still receives native CE.
    return torch.autograd.grad(loss, params, retain_graph=arm.feedback,
                               allow_unused=arm.objective == "response")


@torch.no_grad()
def correct_step(params, before, gradient, margin):
    """Minimum-norm correction for a scalar linearized margin, capped by Adam step norm."""
    delta = [p - b for p, b in zip(params, before)]
    def dot(a, b):
        return torch.stack([(u * v).sum() for u, v in zip(a, b)]).sum()
    norm2 = dot(gradient, gradient)
    predicted = dot(gradient, delta)
    target = 0.1 * (1.0 - margin).clamp_min(0)
    needed = (target - predicted).clamp_min(0) / (norm2 + 1e-12)
    cap = 0.25 * (dot(delta, delta) / (norm2 + 1e-12)).sqrt()
    scale = torch.minimum(needed, cap)
    for p, g in zip(params, gradient):
        p.add_(scale * g)
    return torch.stack((predicted, scale * norm2, scale.gt(0).float()))
