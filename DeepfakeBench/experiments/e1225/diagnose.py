"""Fixed FF++ diagnostic. This never supplies labels or gradients to training."""
from pathlib import Path
import torch
from torch.nn import functional as F

from protocol import FRAMES, SEED, aligned_groups, active
from interventions import GRID, transform
from e1201_protocol import FULL, TRAIN_DS, read
from g21.io import atomic_json
from pair_ops import blur, load_groups


def measurements(pred, count, trained):
    feat = F.normalize(pred["feat"].float(), dim=-1).reshape(2, count, -1, pred["feat"].shape[-1])
    sensitivity = 1 - (feat[0] * feat[1]).sum(-1)
    real = sensitivity[:, :1].expand_as(sensitivity[:, 1:])
    fake = sensitivity[:, 1:]
    values = {"s_real": real, "s_fake": fake, "s_difference": real - fake,
              "positive_fraction": (real > fake).float()}
    if trained:
        logits = pred["cls"].reshape(2, count, -1, 2)
        score = logits[..., 1] - logits[..., 0]
        margin = score[:, :, 1:] - score[:, :, :1]
        values.update(margin=margin[0], margin_shift=(margin[1] - margin[0]).abs())
        for name, field in (("logit", score), ("prob", score.sigmoid())):
            shift = (field[1] - field[0]).abs()
            values[name + "_real_shift"] = shift[:, :1].expand_as(fake)
            values[name + "_fake_shift"] = shift[:, 1:]
    return values


@torch.inference_mode()
def diagnose(dest):
    from experiment_utils import DETECTOR, DEVICE, get_data_loader
    from methods import selected_cdf

    cfg = read(dest / "eval_config.json")
    if cfg["frame_num"] != FRAMES:
        raise ValueError("Expected E1225 B00")
    index = read(Path(cfg["dataset_json_folder"]) / (TRAIN_DS + ".json"))[TRAIN_DS]
    groups, coverage = aligned_groups(index, FULL, phase="test")
    dataset = get_data_loader(cfg, TRAIN_DS).dataset
    # At initialization B00 has zero LoRA B matrices. Ignore its untrained head.
    model = DETECTOR[cfg["model_name"]](cfg).to(DEVICE).eval()
    selection = selected_cdf(read(dest / "training.json"))
    stages = {"frozen": None, **{f"epoch_{i}": dest / f"epoch_{i}.pth" for i in (0, 5, 10)},
              "cdf": selection["checkpoint"]}
    output, grid = {}, {}
    for stage, checkpoint in stages.items():
        if checkpoint is not None:
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        per_source = []
        for source_id, rows in enumerate(groups.values()):
            chunks = []
            for start in range(0, len(rows), 3):
                batch = rows[start:start + 3]
                x = load_groups(dataset, batch, DEVICE)
                pred = model({"image": torch.cat((x, blur(x)))}, inference=True)
                values = [measurements(pred, len(batch), checkpoint is not None)]
                for condition in GRID:
                    y = transform(x, cfg, condition, SEED + source_id * 32 + start)
                    probe = model({"image": y}, inference=True)
                    both = {k: torch.cat((pred[k][:len(x)], probe[k])) for k in ("feat", "cls")}
                    values.append(measurements(both, len(batch), checkpoint is not None))
                chunks.append({k: torch.stack([v[k] for v in values]) for k in values[0]})
            per_source.append({k: torch.cat([c[k] for c in chunks], dim=1).mean(1) for k in chunks[0]})
        means = {k: torch.stack([r[k] for r in per_source]).mean(0).tolist() for k in per_source[0]}
        output[stage] = {k: dict(zip(active(FULL), v[0])) for k, v in means.items()}
        grid[stage] = {f"{name}_{level}": {k: dict(zip(active(FULL), v[i])) for k, v in means.items()}
                       for i, (name, level) in enumerate(GRID, start=1)}
    atomic_json(dest / "diagnostics.json", {"coverage": coverage, "stages": output})
    atomic_json(dest / "grid_diagnostics.json", {"coverage": coverage, "stages": grid})
