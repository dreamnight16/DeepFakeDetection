"""Fixed-weight CLS counterfactuals for the registered evaluation frames."""
import numpy as np
from pathlib import Path
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from dynamics import (TRAIN_DS, capture, canonical, file_digest, load_b00, read, read_npz,
                      write_npz, write_csv)
from g21.io import atomic_json
from replay import CDF_PROTOCOL, cdf_reference_meta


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
    from e0924_export import strict_loader
    from e1119_eval import video_rows
    from e1201_protocol import validate_rows
    from experiment_utils import get_data_loader
    from run_e1021 import seed_everything

    out = args.out / args.fold
    fit = read(out / "fit.json")
    ckpt = audit["checkpoints"]["cdf_best"]["sha256"]
    if (fit.get("e1205_input_identity") != audit["e1205_input_identity"] or
        fit.get("selection_protocol") != CDF_PROTOCOL or fit["fold"] != args.fold or fit["manifest"] != audit["manifest"] or
        fit["checkpoint_sha256"] != ckpt or file_digest(out/"cls_bases.npz") != fit["cls_sha256"]):
        raise ValueError("Stale source fit")
    bases = read_npz(out / "cls_bases.npz")
    registered = read(args.run / "inputs.json")
    name = args.dataset
    if file_digest(Path(config["dataset_json_folder"])/(name+".json")) != registered["dataset_json_sha256"][name]:
        raise ValueError("Dataset index has changed")
    seed_everything(config["manualSeed"])
    ds = get_data_loader(config, name).dataset
    ref = cdf_reference_meta(audit["cdf_record"])
    if ref is None:
        raise ValueError("Complete the current B00 CDF evaluation first")
    if name not in ref["datasets"]:
        raise ValueError(f"Complete the current B00 CDF evaluation for {name} first")
    expected = [canonical(p) for p in ds.image_list]
    dest = out / "scores" / name
    model = load_b00(config, paths["cdf_best"])
    weights = model.head.weight.detach().cpu().numpy()
    w = weights[1] - weights[0]
    device = next(model.parameters()).device
    rows = []
    for batch in strict_loader(ds, args.batch_size):
        feats = capture(model, batch["image"].to(device), False)
        z, clip, logits = (feats[k] for k in ("on_z","off_z","logit"))
        if not all(np.isfinite(v).all() for v in (z,clip,w,logits)):
            raise ValueError("Nonfinite representations")
        delta = z - clip
        row = {"path":np.asarray(batch["path"]), "video_id":np.asarray(batch["video_id"]),
               "labels":batch["label"].numpy(),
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
    reference_auc = ref["datasets"][name]["video_auc_fullpath"]
    if identity != ref["identities"][name] or abs(reference_auc - roc_auc_score(video["label"],video["prob_fake"])) > .0001:
        raise ValueError("Native rows/AUC differ from this fold's CDF-selected B00 evaluation")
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
    atomic_json(dest / "report.json", {"dataset":name,"selection_protocol":CDF_PROTOCOL,"seed":audit["seed"],"checkpoint":ckpt, "e1205_input_identity":audit["e1205_input_identity"],
                "identity": identity, "intervention":"pooled_cls_adaptation_source_rms_matched",
                "per_arm":summaries, "error_groups":groups})
