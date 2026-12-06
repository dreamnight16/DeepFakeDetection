"""Fixed-weight CLS counterfactuals for the registered evaluation frames."""
import numpy as np
from pathlib import Path
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from dynamics import (TRAIN_DS, capture, canonical, digest, file_digest, load_b00,
                      model_task, read, read_npz, write_npz, write_csv)
from g21.io import atomic_json
from replay import CDF_PROTOCOL, cdf_reference_meta, job


def corrected(z, clip, logit, w, u, alpha):
    return logit - alpha * (((z - clip) @ u) @ (u.T @ w))


def changes(y, base, arm):
    old, new = (base >= .5) == y, (arm >= .5) == y
    auc, reference = roc_auc_score(y, arm), roc_auc_score(y, base)
    return {"n": len(y), "video_auc": float(auc), "baseline_video_auc": float(reference),
            "delta_pp": float(100 * (auc-reference)), "repair": int((~old & new).sum()),
            "break": int((old & ~new).sum()), "real_mean_shift": float((arm-base)[y==0].mean()),
            "fake_mean_shift": float((arm-base)[y==1].mean())}


def score(args, config, paths, audit):
    from torch.utils.data import DataLoader, Subset
    from e0924_export import strict_loader
    from e1119_eval import video_rows
    from e1201_protocol import validate_rows
    from experiment_utils import get_data_loader
    from run_e1021 import seed_everything

    out = args.out / args.fold
    fit = read(out / "fit.json")
    ckpt = audit["checkpoints"]["cdf_best"]["sha256"]
    if (fit.get("selection_protocol") != CDF_PROTOCOL or fit["fold"] != args.fold or fit["manifest"] != audit["manifest"] or
        fit["checkpoint_sha256"] != ckpt or file_digest(out/"cls_bases.npz") != fit["cls_sha256"]):
        raise ValueError("Stale source fit")
    bases = read_npz(out / "cls_bases.npz")
    registered = read(args.run / "inputs.json")
    name = args.dataset
    if file_digest(Path(config["dataset_json_folder"])/(name+".json")) != registered["dataset_json_sha256"][name]:
        raise ValueError("Dataset index has changed")
    seed_everything(config["manualSeed"])
    ds = get_data_loader(config, name).dataset
    rgb_root = Path(config["rgb_root_override"])
    hashes = [(str(p).replace(chr(92), "/"), int(y), file_digest(rgb_root/canonical(p)))
              for p,y in sorted(zip(ds.image_list, ds.label_list))]
    rgb_hash = digest(hashes)
    if registered["native_rgb"][name]["sha256"] != rgb_hash:
        raise ValueError("Sampled RGB frames differ from archived protocol")
    expected = [canonical(p) for p in ds.image_list]
    key = digest([CDF_PROTOCOL, ckpt, config, rgb_hash, expected, args.batch_size,
                  file_digest(Path(__file__).with_name("dynamics.py")), file_digest(__file__)])
    dest = out / "scores" / name
    cache = out / "cache" / key / name
    model = None
    rows = []
    strict_ds = strict_loader(ds, args.batch_size).dataset
    all_labels = np.asarray(ds.label_list) != 0
    for start in range(0, len(expected), 512):
        stop = min(start + 512, len(expected))
        shard = cache / f"frames_{start:08d}.npz"
        receipt = shard.with_suffix(".json")
        if shard.exists() and receipt.exists() and file_digest(shard) == read(receipt)["sha256"]:
            feats = read_npz(shard)
        else:
            if model is None:
                model = load_b00(config, paths["cdf_best"])
            batches = []
            loader = DataLoader(Subset(strict_ds, range(start, stop)), batch_size=args.batch_size, shuffle=False)
            for batch in loader:
                encoded = capture(model, batch["image"].to(next(model.parameters()).device), False)
                batches.append({**encoded, "path":np.array(batch["path"])})
            feats = {k:np.concatenate([b[k] for b in batches]) for k in batches[0]}
            weights = model.head.weight.detach().cpu().numpy()
            feats["w"] = weights[1] - weights[0]
            write_npz(shard, **feats)
            atomic_json(receipt, {"sha256": file_digest(shard)})
        if feats["path"].tolist() != expected[start:stop]:
            raise ValueError("Cache row mismatch")
        z, clip, w, logits = [feats[k] for k in ("on_z","off_z","w","logit")]
        if not all(np.isfinite(v).all() for v in (z,clip,w,logits)):
            raise ValueError("Nonfinite representations")
        delta = z - clip
        row = {"path": feats["path"], "video_id": np.array([p.rsplit("/",1)[0] for p in feats["path"]]),
               "labels": all_labels[start:stop].astype(int),
               "global_log_odds": logits, "cls_prob": expit(logits), "delta_norm": np.linalg.norm(delta, axis=1),
               "delta_head": delta @ w}
        row.update({k:v for k,v in feats.items() if k.startswith(("direct_rms_","drift_block"))})
        for arm, u in bases.items():
            row[arm] = expit(corrected(z, clip, logits, w, u, fit["scale"][arm]))
            row["norm_" + arm] = np.linalg.norm(delta @ u, axis=1)
        rows.append(row)
    frames = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    video = video_rows(frames)
    identity = validate_rows(frames, video, expected, [int(y != 0) for y in ds.label_list])
    ref = cdf_reference_meta(audit["cdf_record"])
    canonical_ids = read(job(args.run,model_task("eval","ALL","B00"))/"evaluation.json")["identities"]
    if identity != canonical_ids[name]:
        raise ValueError("Native frame/video identities differ from the registered benchmark")
    if ref and name in ref["datasets"]:
        reference_auc = ref["datasets"][name]["video_auc_fullpath"]
        if identity != ref["identities"][name] or abs(reference_auc - roc_auc_score(video["label"],video["prob_fake"])) > .0001:
            raise ValueError("Native rows/AUC differ from the same CDF-v2-selected B00")
    summaries = {}
    for arm in bases:
        v = video_rows({**frames, "cls_prob": frames[arm]})
        np.testing.assert_array_equal(video["video_id"], v["video_id"])
        video[arm] = v["prob_fake"]
        summaries[arm] = changes(video["label"], video["prob_fake"], video[arm])
        if name == TRAIN_DS:
            test = read(args.run / "inputs" / args.fold / "manifest.json")["test"]
            by_id = {p:i for i,p in enumerate(video["video_id"])}
            summaries[arm]["by_method"] = {}
            for method in test:
                if method != "FF-real":
                    idx = [by_id[r["video_id"]] for r in [*test["FF-real"], *test[method]]]
                    summaries[arm]["by_method"][method] = changes(video["label"][idx],video["prob_fake"][idx],video[arm][idx])
    groups = {}
    for label in (0,1):
        for correct in (True,False):
            mask = (frames["labels"] == label) & (((frames["cls_prob"] >= .5) == label) == correct)
            keys = ["delta_norm","delta_head", *[k for k in frames if k.startswith(("norm_","direct_rms_","drift_block"))]]
            groups[f"label_{label}_correct_{correct}"] = {"n_frames":int(mask.sum()),
                **{k:float(frames[k][mask].mean()) if mask.any() else None for k in keys}}
    write_npz(dest / "frames.npz", **frames)
    write_npz(dest / "videos.npz", **video)
    columns = ["delta_norm","delta_head", *[k for k in frames if k.startswith(("norm_","direct_rms_","drift_block"))], *bases]
    write_csv(dest / "atlas_features.csv",
              ({"fold":args.fold,"dataset":name,"path":p, **{"cdfv2_"+k:float(frames[k][i]) for k in columns}}
               for i,p in enumerate(frames["path"])))
    atomic_json(dest / "report.json", {"dataset":name,"selection_protocol":CDF_PROTOCOL,"seed":audit["seed"],"checkpoint":ckpt, "cache":str(cache),
                "identity": identity, "intervention":"pooled_cls_adaptation_source_rms_matched",
                "per_arm":summaries, "error_groups":groups})
