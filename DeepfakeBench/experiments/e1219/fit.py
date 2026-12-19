"""Two streams, one update. Checkpoints contain only the trainable Effort parameters."""

import hashlib
import random
from contextlib import contextmanager
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
from g21.io import atomic_json
from run_g25 import VAL_DS
from run_e1021 import seed_everything
from e1201_capabilities import source_loader
from observations import aligned, normal, normalize
from inputs import Stream, primary
from paths import Relation
from training_arms import auxiliary as legacy_aux
from protocol import WEIGHT, POINTS, aux_loss


@contextmanager
def isolated():
    py, state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[0]):
            yield
    finally:
        random.setstate(py)
        np.random.set_state(state)


def snapshot(model):
    return {
        k: p.detach().cpu().clone()
        for k, p in model.named_parameters()
        if p.requires_grad
    }


@torch.no_grad()
def restore(model, state):
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if params.keys() != state.keys():
        raise ValueError("Invalid adapter keys")
    for k, p in params.items():
        p.copy_(state[k])


def save_state(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


@torch.no_grad()
def validate(model, val):
    model.eval()
    y = []
    p = []
    for batch in val:
        prob = model({"image": batch["image"].cuda()}, inference=True)["prob"]
        y.extend(batch["label"].tolist())
        p.extend(prob.reshape(-1).cpu().tolist())
    model.train()
    return float(roc_auc_score(y, p))


def legacy_batch(stream):
    pairs = stream.draw(22)
    data = stream.data
    a = aligned(data.rgb, pairs[:10])
    b = aligned(data.rgb, pairs, True)
    x = normalize(np.concatenate([a, b]), data.ev)
    y = torch.arange(32, device=x.device).ge(10).long()
    n = (
        normalize(normal(a), data.ev)
        if stream.job.arm in ("A_G_sham", "A_H_dual")
        else None
    )
    endpoint = normalize(normal(b[:10]), data.ev) if n is not None else x[10:20]
    return x, y, n, endpoint


def model_for(native, cfg):
    model = native.DETECTOR[cfg["model_name"]](cfg).cuda()
    if sum(p.numel() for p in model.parameters() if p.requires_grad) != 788482:
        raise ValueError("unexpected trainable parameter count")
    return model


def train(native, data, job, dest):
    cfg = dict(data.tr, manualSeed=job.seed)
    seed_everything(job.seed)
    if cfg.get("cudnn"):
        torch.backends.cudnn.benchmark = True
    stream = Stream(data, job)
    if job.legacy:
        loader = None
        model = model_for(native, data.ev)
        net = Relation(1024).cuda()
        val = source_loader(data.ev, dataset=VAL_DS)
    else:
        loader = primary(native, data, job, cfg)
        val = native.prepare_testing_data(
            dict(cfg, dataset_json_folder=data.ev["dataset_json_folder"])
        )[VAL_DS]
        model = model_for(native, cfg)
    optimizer = native.choose_optimizer(model, cfg)
    if job.arm in ("A_A_relation", "A_C_path"):
        optimizer.add_param_group(dict(params=net.parameters()))
    init = hashlib.sha256()
    for k, v in snapshot(model).items():
        init.update(k.encode())
        init.update(v.numpy().tobytes())
    history = []
    epochs = []
    best = None
    states = {}
    step = 0
    for epoch in range(11):
        model.train()
        model.epoch = epoch
        main = hashlib.sha256()
        totals = torch.zeros(2, device="cuda")
        current = 0
        for batch in loader if loader is not None else range(575):
            current += 1
            step += 1
            if job.legacy:
                x, y, n, endpoint = legacy_batch(stream)
                main.update(y.cpu().numpy().tobytes())
                main.update(x[:, :, :, ::16].detach().cpu().numpy().tobytes())
            else:
                if len(batch["label"]) != 32 or int((batch["label"] == 0).sum()) != 10:
                    raise ValueError("bad real:fake ratio")
                main.update(batch["label"].numpy().tobytes())
                main.update(batch["image"][:, :, :, ::16].numpy().tobytes())
                x, y = batch["image"].cuda(), batch["label"].cuda().long()
            optimizer.zero_grad(set_to_none=True)
            ce = F.cross_entropy(model({"image": x})["cls"], y)
            ce.backward()
            if job.legacy:
                t = torch.rand((10, 1, 1, 1), device=x.device)
                aux = legacy_aux(model, net, job.arm[2:], x[:10], endpoint, n, t)
            elif job.arm.startswith("B") or job.arm == "M00":
                aux = x.new_zeros(())
            else:
                with isolated():
                    aux = aux_loss(model, job.arm, *stream.auxiliary(step))
            if aux.requires_grad:
                (WEIGHT * aux).backward()
            optimizer.step()
            totals += torch.stack([ce.detach(), aux.detach()])
            select_now = (current == 575) if job.legacy else (step % 287 == 0)
            if select_now:
                score = validate(model, val)
                record = dict(epoch=epoch, step=step, frame_auc=score)
                history.append(record)
                if best is None or score > best["frame_auc"]:
                    best = record
                    states["cdf"] = snapshot(model)
        if current != 575 or not torch.isfinite(totals).all():
            raise ValueError("nonfinite loss or step count")
        if epoch in POINTS:
            states[f"e{epoch}"] = snapshot(model)
        epochs.append(
            dict(
                epoch=epoch,
                mean_ce_aux=(totals / current).tolist(),
                main_hash=main.hexdigest(),
            )
        )
        atomic_json(
            dest / "history.json",
            dict(
                initial=init.hexdigest(), selection=best, history=history, epochs=epochs
            ),
        )
        print(
            f"{job.key} epoch={epoch} CDF={history[-1]['frame_auc']:.6f} best_step={best['step']}",
            flush=True,
        )
    if step != 6325:
        raise ValueError(step)
    save_state(dest / "adapters.pt", states)
    return model, states
