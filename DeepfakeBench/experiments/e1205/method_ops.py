"""E1205 train-only weighting and an anchored LoRA response on an input subspace."""
from collections import defaultdict
from hashlib import sha256

import numpy as np
import torch
from torch.nn import functional as F


def verify_basis(module, basis):
    if (module.weight.requires_grad or getattr(module, "merge_weights", True)
            or getattr(module, "fan_in_fan_out", True) or module.r != 4
            or module.scaling != 4 or getattr(module.lora_dropout, "p", 0) != 0):
        raise ValueError("Expected frozen, unmerged B00 rank-4, scale-4 linear projection")
    if basis.ndim != 2 or basis.shape[0] != module.in_features or basis.shape[1] == 0:
        raise ValueError("Invalid LoRA input-space basis shape")
    gram = basis.T @ basis
    if not torch.allclose(gram, torch.eye(len(gram), device=gram.device), atol=1e-4, rtol=1e-4):
        raise ValueError("Non-orthonormal projection basis")


def install_anchor(module, basis, anchor=None):
    """Store D_warm U. Add (D_warm U - D_current U) U^T x to ordinary output."""
    verify_basis(module, basis)
    if anchor is None:
        with torch.no_grad():
            anchor = module.scaling * (module.lora_B @ (module.lora_A @ basis))
    if anchor.shape != (module.out_features, basis.shape[1]) or not torch.isfinite(anchor).all():
        raise ValueError("Invalid response anchor")
    module.register_buffer("e1205_input_basis", basis.detach())
    module.register_buffer("e1205_warm_response", anchor.detach())

    def correct(layer, args, output):
        u = layer.e1205_input_basis
        current = layer.scaling * (layer.lora_B @ (layer.lora_A @ u))
        return output + F.linear(args[0] @ u, layer.e1205_warm_response - current)

    module.register_forward_hook(correct)


def restore_anchors(model, state):
    modules = dict(model.named_modules())
    keys = [k for k in state if k.endswith(".e1205_input_basis")]
    if keys and len(keys) != 96:
        raise ValueError("Incomplete saved H8-future anchor set")
    for key in keys:
        prefix, _ = key.rsplit(".", 1)
        mod = modules[prefix]
        install_anchor(mod, state[key].to(mod.weight), state[prefix + ".e1205_warm_response"].to(mod.weight))
    model.load_state_dict(state, strict=True)
    return model


def select_paths(observations, seed):
    """Rank observed fake frame losses within method and exposure-time bin.
    Keep the easiest quarter per method/source video, plus a count-matched random set.
    """
    time_bins = defaultdict(list)
    for step, path, method, ce in observations:
        if not np.isfinite(ce):
            raise ValueError("Nonfinite online CE")
        time_bins[method, step // 50].append((ce, path))
    ranks = defaultdict(list)
    for (method, _), items in time_bins.items():
        items.sort()
        for i, (_, path) in enumerate(items):
            ranks[method, path].append((i + .5) / len(items))
    by_video = defaultdict(list)
    for (method, path), values in ranks.items():
        by_video[method, path.rsplit("/", 1)[0]].append((np.mean(values), path))
    easy, random = set(), set()
    for items in by_video.values():
        n = len(items) // 4
        easy.update(path for _, path in sorted(items)[:n])
        random.update(path for _, path in sorted(items, key=lambda item: sha256(
            f"{seed}:{item[1]}".encode()).digest())[:n])
    if not easy:
        raise ValueError("No source videos with four distinct epoch-0 fake frames")
    return easy, random


def sample_weights(ce, strata, selected, mode):
    # Per-method normalization preserves the total CE coefficient within each batch.
    if mode == "Focal":
        raw = (1 - torch.exp(-ce.detach())).square().clamp_min(1e-8)
        raw = torch.where(strata == 0, torch.ones_like(raw), raw)
    else:
        raw = torch.where(selected, .5, 1.).to(ce)
    sums = raw.new_zeros(5).scatter_add_(0, strata, raw)
    counts = raw.new_zeros(5).scatter_add_(0, strata, torch.ones_like(raw))
    return raw * counts[strata] / sums[strata]
