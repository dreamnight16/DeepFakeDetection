"""E1219 experimental factors. No experiment artifacts are imported."""

from typing import NamedTuple
import numpy as np
from e1201_protocol import METHODS, FULL, FAMILIES, SEED
from run_g25 import VAL_DS, CROSS_DS

SPLITS = {
    FULL: (METHODS, METHODS),
    **{m: (tuple(k for k in METHODS if k != m), (m,)) for m in METHODS},
    "train_swap": (FAMILIES["swap"], FAMILIES["reenactment"]),
    "train_reenactment": (FAMILIES["reenactment"], FAMILIES["swap"]),
}
CORE = tuple(SPLITS)
SPLITS.update({"only_" + m: ((m,), METHODS) for m in METHODS})
MAIN = ("M00", "M01", "M02", "M03", "M04", "M05", "M06", "M07")
C = ("C_rank", "C_smooth", "C_cos", "C_hard", "C_shared", "C_shape")
D = ("D_norm", "D_response", "D_within", "D_fisher")
E = ("E01", "E02", "E03", "E05", "E06", "E20", "E20_edit")
LEGACY = ("paired_CE", "A_relation", "B_time", "B_random", "C_path", "G_sham", "H_dual")
POINTS = (0, 2, 4, 6, 8, 10)
SIX = tuple(d for d in CROSS_DS if d != VAL_DS)
WEIGHT = 0.25


class Job(NamedTuple):
    seed: int
    fold: str
    arm: str

    @property
    def key(self):
        return f"seed{self.seed}/{self.fold}/{self.arm}"

    @property
    def legacy(self):
        return self.arm.startswith("A_") or self.arm == "B04"

    @property
    def baseline(self):
        if self.legacy:
            return "B04" if self.fold == FULL else "A_paired_CE"
        return "M00"


def matrix(stage, legacy=True):
    jobs = []

    def add(folds, arms, seeds=(SEED,)):
        jobs.extend(Job(s, f, a) for s in seeds for f in folds for a in arms)

    if stage in ("one", "all"):
        add(CORE, MAIN)
    if stage in ("two", "all"):
        add([FULL], ["B01", "B02", "B03", "B04", "B05"])
        focus = (FULL, "FF-NT", "train_swap")
        add(focus, C + D + E)
        add(["only_" + m for m in METHODS], ["M00", "M02", "M03", "M06"])
        add(focus, ["M00", "M02", "M03", "M07"], [2026, 3407])
        if legacy:
            for f in CORE:
                add(
                    [f],
                    ["A_" + a for a in LEGACY if not (f == FULL and a == "paired_CE")],
                )
    if len(set(jobs)) != len(jobs):
        raise ValueError("duplicate jobs")
    return jobs


def dataset_ids(fold, rows):
    test = SPLITS[fold][1]
    return np.array(
        [
            i
            for i, row in enumerate(rows)
            if row["split"] == "test" and row["method"] in ("FF-real", *test)
        ]
    )


def aux_loss(model, arm, r, f, n, edited, t):
    """Use one fixed random tape per step, independent of the main loader."""
    import torch
    from torch.nn import functional as fn

    def logit(x):
        z = model({"image": x})["cls"]
        return z[:, 1] - z[:, 0]

    def interp(a, b, u):
        return torch.lerp(a, b, u[:, None, None, None])

    def bce(x, y):
        return fn.binary_cross_entropy_with_logits(logit(x), y)

    if arm == "M01":
        b = (t < 0.5).float()
        return bce(interp(r, f, b), b)
    if arm in ("M02", "M03", "C_shared", "C_smooth", "C_cos", "C_hard"):
        if arm == "M02":
            f = f.roll(1, 0)
        if arm == "C_shared":
            t = t[:1].expand_as(t)
        target = {
            "C_smooth": 3 * t * t - 2 * t**3,
            "C_cos": (1 - torch.cos(torch.pi * t)) / 2,
            "C_hard": (t > 0.5).float(),
        }.get(arm, t)
        return bce(interp(r, f, t), target)
    if arm == "M04":
        u, v = t.chunk(2)
        a, b = logit(
            torch.cat(
                [
                    interp(r[:5], f[:5], torch.minimum(u, v)),
                    interp(r[:5], f[:5], torch.maximum(u, v)),
                ]
            )
        ).chunk(2)
        return fn.softplus(a - b).mean()
    if arm == "M06":
        return logit(interp(r, f, t[:1].expand_as(t))).sigmoid().var(unbiased=False)
    if arm == "C_shape":
        # 3 triplets per step, plus a fourth every third step = 10 images on average.
        a, b, x = logit(torch.cat([r, f, interp(r, f, t)])).chunk(3)
        return fn.mse_loss(x, torch.lerp(a.detach(), b.detach(), t))
    if arm in ("M05", "C_rank", *D):
        a, b = logit(torch.cat([r[:5], f[:5]])).chunk(2)
        d = b - a
        if arm == "C_rank":
            return fn.softplus(-d).mean()

        def var(x):
            return x.var(unbiased=False)

        center = var((a + b) / 2)
        if arm == "M05":
            return center
        if arm == "D_norm":
            return center / (var(a) + var(b) + 1e-6)
        if arm in ("D_response", "D_within"):
            return var(d)
        if arm == "D_fisher":
            return -torch.asinh(d.mean() / torch.sqrt(var(a) + var(b) + 1e-6))
    if arm == "E20_edit":
        return bce(interp(r, edited, t), t)
    if arm in ("E01", "E02"):
        return bce(interp(r if arm == "E01" else n, edited, t), t)
    if arm == "E06":
        return bce(interp(r, n, t), torch.zeros_like(t))
    if arm in ("M07", "E03", "E05", "E20"):
        k = 10 if arm == "E20" else 5
        start = n if arm == "E05" else r
        end = f if arm == "E03" else edited
        x = interp(start[:k], end[:k], t[:k])
        sham = interp(r[:k], n[:k], t[:k])
        return bce(torch.cat([x, sham]), torch.cat([t[:k], torch.zeros_like(t[:k])]))
    raise ValueError(arm)
