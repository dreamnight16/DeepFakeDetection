"""Matched full LoRA comparison with FF++ pair sampling and native CDF selection."""

import numpy as np
from scipy.special import expit
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
from e1201_capabilities import source_loader
from run_g25 import TEST_DS, TRAIN_DS, VAL_DS
from g21.io import atomic_json
from e1201_protocol import FULL
from observations import aligned, normal, normalize, masks
from study import evaluate
from paths import Relation

ARMS = ("paired_CE", "A_relation", "B_time", "B_random", "C_path", "G_sham", "H_dual")


def auxiliary(model, net, arm, a, b, n, t):
    if arm == "B_random":
        b = b.roll(1, 0)
    if arm in ("B_time", "B_random", "H_dual", "G_sham"):
        if arm == "G_sham":
            return F.cross_entropy(
                model({"image": torch.cat([n, b])})["cls"],
                torch.arange(2 * len(n), device=n.device).ge(len(n)).long(),
            )
        if arm == "H_dual":
            image = torch.cat([torch.lerp(a, b, t), torch.lerp(a, n, t)])
            target = torch.cat([t.flatten(), torch.zeros_like(t.flatten())])
        else:
            image = torch.lerp(a, b, t)
            target = t.flatten()
        cls = model({"image": image})["cls"]
        return F.binary_cross_entropy_with_logits(cls[:, 1] - cls[:, 0], target)
    if arm in ("A_relation", "C_path"):
        region = masks(a)[0]
        x = a if arm == "A_relation" else torch.lerp(a, b, t)
        u, v = model.features({"image": torch.cat([x * region, x * (~region)])}).chunk(
            2
        )
        if arm == "A_relation":
            return (
                F.softplus(-net(u, v)) + F.softplus(net(u, v.roll(1, 0)))
            ).mean() / 2
        return F.binary_cross_entropy_with_logits(-net(u, v), t.flatten())
    return a.new_zeros(())


@torch.no_grad()
def inference(model, loader):
    y = []
    paths = []
    logit = []
    model.eval()
    for batch in loader:
        p = model({"image": batch["image"].cuda()}, inference=True)["cls"]
        y.extend(batch["label"].tolist())
        paths.extend(batch["path"])
        logit.append((p[:, 1] - p[:, 0]).cpu().numpy())
    return np.asarray(y), paths, np.concatenate(logit)


def run_arm(args, cfg, fold, study, rgb, arm, dest):
    from detectors import DETECTOR
    from run_e1021 import seed_everything

    dest.mkdir(parents=True, exist_ok=True)
    seed_everything(study.seed)
    model = DETECTOR[cfg["model_name"]](cfg).cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    if sum(p.numel() for p in params) != 788482:
        raise ValueError("unexpected native Effort trainable count")
    net = Relation(1024).cuda()
    if arm in ("A_relation", "C_path"):
        params.extend(net.parameters())
    opt = torch.optim.Adam(params, lr=0.0002, weight_decay=0.0005)
    val = source_loader(cfg, dataset=VAL_DS)
    rng = np.random.default_rng(study.seed)
    best = -1.0
    history = []
    train = study.tr
    by_method = {}
    for i in train:
        by_method.setdefault(study.pairs[i]["method"], []).append(i)

    def draw(count):
        return [rng.choice(by_method[m]) for m in rng.choice(list(by_method), count)]

    for epoch in range(11):
        model.train()
        total = 0.0
        for _ in range(575):
            ids = draw(22)
            a_rgb = aligned(rgb, [study.pairs[i] for i in ids[:10]])
            a = normalize(a_rgb, cfg)
            f_rgb = aligned(rgb, [study.pairs[i] for i in ids], True)
            f = normalize(f_rgb, cfg)
            x = torch.cat([a, f])
            y = torch.arange(32, device="cuda").ge(10).long()
            t = torch.rand((10, 1, 1, 1), device="cuda")
            n = normalize(normal(a_rgb), cfg) if arm in ("G_sham", "H_dual") else None
            opt.zero_grad(set_to_none=True)
            ce = F.cross_entropy(model({"image": x})["cls"], y)
            ce.backward()
            endpoint = normalize(normal(f_rgb[:10]), cfg) if n is not None else f[:10]
            aux = auxiliary(model, net, arm, a, endpoint, n, t)
            if aux.requires_grad:
                (0.25 * aux).backward()
            opt.step()
            total += float(ce.detach() + 0.25 * aux.detach())
        y, _, s = inference(model, val)

        score = float(roc_auc_score(y, expit(s)))
        history.append(dict(epoch=epoch, frame_auc=score, loss=total / 575))
        if score > best:
            best = score
            torch.save(
                {
                    k: v.detach().cpu()
                    for k, v in model.named_parameters()
                    if v.requires_grad
                },
                dest / "best.pt",
            )
            if arm in ("A_relation", "C_path"):
                torch.save(net.state_dict(), dest / "aux.pt")
        atomic_json(dest / "history.json", history)
        print(f"{fold}/{arm}/{epoch} CDF={score:.6f}", flush=True)
    state = torch.load(dest / "best.pt", map_location="cpu")
    with torch.no_grad():
        for k, p in model.named_parameters():
            if p.requires_grad:
                p.copy_(state[k])
    results = []
    for dataset in TEST_DS if fold == FULL else [TRAIN_DS, VAL_DS]:
        y, paths, s = inference(model, source_loader(cfg, dataset=dataset))
        if dataset == TRAIN_DS:
            keep = {r["path"] for r, yes in zip(study.rows, study.test) if yes}
            use = np.array([p in keep for p in paths])
            if use.sum() != len(keep):
                raise ValueError("different FF++ sample set")
            y, paths, s = y[use], np.array(paths)[use], s[use]
        results += evaluate(dest, dataset, y, paths, {arm: s})
    atomic_json(dest / "complete.json", results)
    return results
