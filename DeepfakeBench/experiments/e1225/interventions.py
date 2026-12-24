"""Deterministic perturbations for training and held-out response diagnostics."""
import math

import torch
from torch.nn import functional as F

LEVELS = {
    "brightness": (0.05, 0.10, 0.20),
    "contrast": (0.95, 0.85, 0.70),
    "gaussian": (0.5, 1.0, 2.0),
    "jpeg": (95, 75, 50),
    "resize": (0.9, 0.75, 0.5),
    "rotation": (1, 3, 5),
    "noise": (0.01, 0.03, 0.05),
}
GRID = tuple((key, values[i]) for i in range(3) for key, values in LEVELS.items())


def jpeg(rgb, quality):
    import cv2
    import numpy as np

    images = rgb.mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    decoded = []
    for image in images:
        ok, buf = cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise ValueError("JPEG encoding failed")
        decoded.append(cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1])
    return torch.from_numpy(np.stack(decoded)).permute(0, 3, 1, 2).to(rgb) / 255


@torch.no_grad()
def transform(images, config, condition, seed):
    name, level = condition
    mean = images.new_tensor(config["mean"])[None, :, None, None]
    std = images.new_tensor(config["std"])[None, :, None, None]
    x = (images * std + mean).clamp(0, 1)
    if name == "brightness":
        y = x + level
    elif name == "contrast":
        y = torch.lerp(x.mean((-1, -2), keepdim=True), x, level)
    elif name == "gaussian":
        radius = math.ceil(3 * level)
        coord = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
        weights = (-0.5 * (coord / level).square()).softmax(0)
        kernel = torch.outer(weights, weights).expand(3, 1, -1, -1)
        y = F.conv2d(F.pad(x, (radius,) * 4, mode="reflect"), kernel, groups=3)
    elif name == "jpeg":
        y = jpeg(x, level)
    elif name == "resize":
        low = F.interpolate(x, scale_factor=level, mode="bilinear", align_corners=False)
        y = F.interpolate(low, size=x.shape[-2:], mode="bilinear", align_corners=False)
    elif name == "rotation":
        angle = math.radians(level)
        c, s = math.cos(angle), math.sin(angle)
        rot = x.new_tensor([[c, -s, 0], [s, c, 0]]).expand(len(x), -1, -1)
        grid = F.affine_grid(rot, x.shape, align_corners=False)
        y = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    elif name == "noise":
        rng = torch.Generator(device=x.device).manual_seed(seed)
        y = x + level * torch.randn(x.shape[1:], generator=rng, device=x.device, dtype=x.dtype)
    else:
        raise ValueError(name)
    return (y.clamp(0, 1) - mean) / std
