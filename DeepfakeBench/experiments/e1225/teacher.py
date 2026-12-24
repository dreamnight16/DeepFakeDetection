"""Cache fold-local teacher training logits once. No test frames are used as KD examples."""
from pathlib import Path
import torch

from protocol import aligned_groups
from e1201_protocol import TRAIN_DS, read
from g21.io import atomic_json, file_digest
from methods import selected_cdf, require_hash
from pair_ops import load_groups


@torch.inference_mode()
def cache_teacher(dest, fold, arm):
    record = read(dest / "training.json")
    if record["fold"] != fold or record["arm"] != arm or arm not in ("B00", "Dual"):
        raise ValueError("Expected matching fold and teacher")
    selection = selected_cdf(record)
    cfg = read(dest / "resolved_train_config.json")
    manifest = Path(cfg["e1201_manifest"])
    require_hash(manifest, cfg["e1201_manifest_sha256"])
    index = manifest.parent / (TRAIN_DS + ".json")
    require_hash(index, read(manifest)["train_index_sha256"])
    path = dest / "teacher_train.json"
    identity = {"arm": arm, "fold": fold, "checkpoint": selection["checkpoint_sha256"],
                "manifest": cfg["e1201_manifest_sha256"], "teacher_source": file_digest(__file__)}
    if path.exists() and read(path)["identity"] == identity:
        return path

    from experiment_utils import DETECTOR, DEVICE, get_train_loader

    require_hash(selection["checkpoint"], selection["checkpoint_sha256"])
    dataset = get_train_loader(cfg).dataset
    groups, _ = aligned_groups(read(index)[TRAIN_DS], fold)
    frames = sorted({p for rows in groups.values() for row in rows for p in row})
    model = DETECTOR[cfg["model_name"]](cfg)
    if arm == "Dual":
        from extensions import install_dual
        install_dual(model)
    model.to(DEVICE).eval()
    model.load_state_dict(torch.load(selection["checkpoint"], map_location="cpu", weights_only=True))
    logits = {}
    for start in range(0, len(frames), 32):
        batch = frames[start:start+32]
        images = load_groups(dataset, [batch], DEVICE)
        cls = model({"image": images}, inference=True)["cls"]
        logits.update(zip(batch, (cls[:, 1] - cls[:, 0]).tolist()))
    atomic_json(path, {"identity": identity, "logits": logits})
    return path
