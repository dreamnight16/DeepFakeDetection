"""E1205 B/C. Fixed source rows across checkpoints and source-fitted interventions.

python experiments/e1205/dynamics.py {audit,source,score} --help
"""
import argparse
import csv
from pathlib import Path
import json
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "training")]
from e1201_protocol import FOLDS, FULL, SEED, TEST_DS, TRAIN_DS, active, canonical, read
from g21.io import atomic_json, digest, file_digest
from replay import CDF_PROTOCOL, cdf_source

SNAPSHOTS = ("epoch_0", "epoch_5", "epoch_10")
ARMS = ("Easy-raw", "Easy-pair", "Easy-random-samples", "Easy-random-directions",
        "Easy-delta", "Easy-minus-hard", "Late-raw")
RANK = 2


def rows_for(manifest):
    methods = active(manifest["fold"])
    if tuple(manifest["methods"]) != methods:
        raise ValueError("Unexpected fold training methods")
    rows, partitions = [], {}
    for split in ("fit", "holdout"):
        partitions[split] = set()
        for pair in manifest[split]:
            sequence = pair["sequence"]
            ids = sequence.split("_")
            if sorted(ids) != pair["group"].split("_"):
                raise ValueError("Wrong source pair")
            if set(ids) & partitions[split]:
                raise ValueError("Source repeated across training-statistics groups")
            partitions[split].update(ids)
            for frame in pair["frames"]:
                if tuple(r["label_name"] for r in frame) != ("FF-real", *methods):
                    raise ValueError("Fold contains unexpected methods")
                paths = [canonical(r["frames"][0]) for r in frame]
                if (len({Path(p).name for p in paths}) != 1 or
                    Path(paths[0]).parent.name != ids[0] or
                    any(Path(p).parent.name != sequence for p in paths[1:])):
                    raise ValueError("Time or source mismatch in registered training pair")
                for p, r in zip(paths, frame):
                    rows.append(dict(path=p, real=paths[0], group=pair["group"], method=r["label_name"],
                                     split=split, label=int(r["label_name"] != "FF-real")))
    if partitions["fit"] & partitions["holdout"] or len(set(r["path"] for r in rows)) != len(rows):
        raise ValueError("Source leakage or duplicate path")
    for phase in ("validation", "test"):
        other = {v for r in manifest[phase]["FF-real"] for v in r["group"].split("_")}
        if other & (partitions["fit"] | partitions["holdout"]):
            raise ValueError("Official validation/test source found in training")
    return rows


def inputs(args):
    run, fold = args.run, args.fold
    manifest_path = run / "inputs" / fold / "manifest.json"
    manifest = read(manifest_path)
    registered = read(run / "inputs.json")
    if manifest["fold"] != fold or digest(manifest) != registered["fold_manifests"][fold]:
        raise ValueError("Changed registered fold manifest")
    rows = rows_for(manifest)
    if file_digest(manifest_path.parent / (TRAIN_DS + ".json")) != manifest["train_index_sha256"]:
        raise ValueError("Changed fold-local training index")
    record = cdf_source(run, fold, args.cdf_training)
    train = Path(record["training_dir"])
    config = read(train / "eval_config.json")
    if config["model_name"] != "effort" or not config["use_loralib"] or not config["full_train_head"]:
        raise ValueError("Expected native B00 evaluation config")
    for key, value in (("rgb_root_override", args.rgb), ("dataset_json_folder", args.metadata),
                       ("clip_pretrained_path", args.clip)):
        if value:
            config[key] = str(value.resolve())
    paths = {} if args.action == "score" else {k: train / (k + ".pth") for k in SNAPSHOTS}
    paths["cdf_best"] = Path(record["checkpoint"])
    out = args.out / fold
    if out.resolve().is_relative_to(run.resolve()):
        raise ValueError("Place E1205 outputs outside the registry")
    states = {}
    for tag, path in paths.items():
        ok = path.is_file() and zipfile.is_zipfile(path)
        states[tag] = {"path": str(path), "bytes": path.stat().st_size if path.exists() else None,
                       "valid_torch_zip": ok}
        if ok:
            states[tag]["sha256"] = file_digest(path)
            if tag == "cdf_best" and states[tag]["sha256"] != record["checkpoint_sha256"]:
                raise ValueError("CDF-v2-selected checkpoint checksum mismatch")
    rgb = Path(config["rgb_root_override"])
    rgb_files = [rgb / r["path"] for r in rows]
    present = sum(p.is_file() for p in rgb_files)
    metadata = Path(config["dataset_json_folder"]) / (TRAIN_DS + ".json")
    clip = Path(config["clip_pretrained_path"])
    missing_clip = [name for name in registered["clip_sha256"] if not (clip/name).is_file()]
    issues = [k + ": missing/truncated checkpoint" for k, row in states.items() if not row["valid_torch_zip"]]
    if present != len(rows):
        issues.append(f"source RGB {present}/{len(rows)} present")
    if not metadata.is_file():
        issues.append("full FF++ dataset index missing")
    if missing_clip:
        issues.append("CLIP files missing: " + ", ".join(missing_clip))
    audit = {"fold": fold, "methods": list(active(fold)), "rows": len(rows),
             "groups": {s: len({r["group"] for r in rows if r["split"] == s}) for s in ("fit", "holdout")},
             "source_rgb_present": present, "checkpoints": states, "issues": issues,
             "e1205_input_identity":record["e1205_input_identity"], "manifest": file_digest(manifest_path), "cdf_best_epoch": record["epoch"], "seed": record["seed"],
             "selection_protocol":CDF_PROTOCOL, "cdf_record":record}
    if args.action != "score":
        atomic_json(out / "audit.json", audit)
    if args.action != "audit":
        needed = issues if args.action == "source" else [issue for issue in issues if not issue.startswith(("epoch_", "source RGB"))]
        if needed:
            raise RuntimeError("; ".join(needed))
        if file_digest(metadata) != registered["dataset_json_sha256"][TRAIN_DS] or any(
            file_digest(clip/name) != sha for name, sha in registered["clip_sha256"].items()):
            raise ValueError("Metadata/CLIP identity differs from registered baseline")
    return rows, config, paths, audit


def select(rows, loss, fraction=.25):
    """One video per group/method with equal frame count. Rank group mean CE within method."""
    selected = np.zeros(len(rows), dtype=bool)
    hard = selected.copy()
    random_controls = selected.copy()
    for split in ("fit", "holdout"):
        for method in sorted({r["method"] for r in rows}):
            groups = {}
            for i, r in enumerate(rows):
                if r["method"] == method and r["split"] == split:
                    groups.setdefault(r["group"], []).append(i)
            ordered = sorted(groups, key=lambda g: (np.mean(loss[groups[g]]), g))
            n = int(fraction * len(ordered))
            if n < 1 or len({len(v) for v in groups.values()}) != 1:
                raise ValueError("Insufficient or imbalanced source groups")
            controls = sorted(ordered, key=lambda g: digest([SEED, split, method, g]))[:n]
            for mask, keys in ((selected, ordered[:n]), (hard, ordered[-n:]), (random_controls, controls)):
                mask[[i for g in keys for i in groups[g]]] = True
    return selected, hard, random_controls


def axes(rows, features, clip, loss_masks, seed):
    """All fitted candidates use exactly the fit partition and same rank."""
    path_to_index = {r["path"]: i for i, r in enumerate(rows)}
    real = np.array([path_to_index[r["real"]] for r in rows])
    fit = np.array([r["split"] == "fit" and r["label"] == 1 for r in rows])
    low, high, control, late = [fit & mask for mask in loss_masks]
    dx = features - clip
    paired = clip - clip[real]
    means = []
    for method in sorted({rows[i]["method"] for i in np.flatnonzero(fit)}):
        mask = np.array([r["method"] == method for r in rows])
        means.append(paired[mask & low].mean(0) - paired[mask & high].mean(0))
    candidates = {"Easy-raw": clip[low], "Easy-pair": paired[low],
                  "Easy-random-samples": clip[control], "Easy-delta": (dx - dx[real])[low],
                  "Easy-minus-hard": np.stack(means), "Late-raw": clip[late]}
    rng = np.random.default_rng(seed)
    bases = {"Easy-random-directions": np.linalg.qr(rng.normal(size=(clip.shape[1], RANK)))[0].astype("f")}
    unavailable = {}
    for arm, x in candidates.items():
        # Uncentered second moments for raw/difference directions. No covariance inversion.
        _, s, vt = np.linalg.svd(x.astype("d"), full_matrices=False)
        if len(s) < RANK or s[RANK-1] <= max(1e-8, s[0] * 1e-6):
            unavailable[arm] = "insufficient nonzero singular directions"
        else:
            bases[arm] = vt[:RANK].T.astype("f")
    return bases, unavailable


def pair_indices(rows):
    index = {r["path"]: i for i, r in enumerate(rows)}
    return np.array([index[r["real"]] for r in rows])


def partition_geometry(rows, delta, masks, head):
    real = pair_indices(rows)
    diff = delta - delta[real]
    report = {}
    norms = np.linalg.norm(delta, axis=1)
    for split in ("fit", "holdout"):
        mask = np.array([r["split"] == split for r in rows])
        f = np.flatnonzero(mask & np.array([bool(r["label"]) for r in rows]))
        matrix = np.stack([diff[f[real[f] == k]] for k in np.unique(real[f])])
        shared = matrix.mean(axis=1, keepdims=True)
        parts = {"paired_delta_common_ms": float(np.mean(shared**2)),
                 "paired_delta_between_ms": float(np.mean((matrix - shared)**2))}
        for name, use in zip(("early_easy", "early_hard"), masks):
            idx = f[use[f]]
            parts[name] = {"n_frames": len(idx), "mean_delta_norm": float(norms[idx].mean()),
                           "paired_delta_head_margin": float((diff[idx] @ head).mean())}
        report[split] = parts
    return report


def write_npz(path, /, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(path)


def read_npz(path):
    with np.load(path, allow_pickle=False) as bundle:
        return dict(bundle)


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        items = iter(rows)
        first = next(items)
        writer = csv.DictWriter(f, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(items)
    tmp.replace(path)


def capture(model, images, projection_inputs):
    """Two forwards of the same RGB tensor. No parameter changes."""
    import torch
    from e1119_model import blocks, bypass, hidden, hooks, native_delta, projections
    from contextlib import nullcontext

    out = {}
    with torch.no_grad(), hooks() as handles:
        layers = blocks(model)
        stage_values = {}
        for depth in (8, 16, 24):
            def capture_block(block, args, output, depth=depth):
                tokens = hidden(output).float()
                for region, x in (("cls",tokens[:,0]),("mean_patch",tokens[:,1:].mean(1))):
                    name = f"block{depth}_{region}"
                    v = x.cpu().numpy()
                    if prefix == "on_":
                        stage_values[name] = v
                    else:
                        out["drift_"+name] = np.linalg.norm(stage_values[name]-v, axis=1)
            handles.append(layers[depth-1].register_forward_hook(capture_block))
            for name, mod in projections(layers[depth-1]):
                def response(module, args, name=name, depth=depth):
                    if prefix == "on_":
                        d = native_delta(module,args[0]).float()
                        out[f"direct_rms_block{depth}_{name.split('.')[-1]}"] = (
                            d.square().mean(dim=(1,2)).sqrt().cpu().numpy())
                handles.append(mod.register_forward_pre_hook(response))
        if projection_inputs:
            n_before = len(handles)
            for name, mod in projections(model.backbone):
                if not name.endswith(("q_proj", "out_proj")):
                    continue
                def collect(module, args, name=name):
                    out[prefix + name] = args[0][:, 1:].float().mean(1).cpu().numpy()
                handles.append(mod.register_forward_pre_hook(collect))
            if len(handles) - n_before != 48:
                raise ValueError("Expected 48 patch-mean projection inputs")
        for prefix, scope in (("on_", nullcontext()), ("off_", bypass(blocks(model)))):
            with scope:
                pred = model({"image": images}, inference=True)
            out[prefix + "z"] = pred["feat"].float().cpu().numpy()
            if prefix == "on_":
                out["logit"] = (pred["cls"][:, 1] - pred["cls"][:, 0]).float().cpu().numpy()
    return out


def load_b00(config, path):
    from experiment_utils import load_model
    from e1119_model import projections
    model = load_model(config, path)
    mods = list(projections(model.backbone))
    if len(mods) != 96 or any(not hasattr(m, "lora_A") or getattr(m, "merged", False)
                             or m.weight.requires_grad for _, m in mods):
        raise ValueError("Expected 96 unmerged B00 adapters with frozen base weights")
    return model


def CE(logits, labels):
    return np.logaddexp(0, np.asarray(logits, dtype="d") * (1 - 2 * np.asarray(labels, dtype=int)))


def encode_source(args, rows, config, paths, audit):
    import torch
    from e1201_capabilities import source_loader
    out = args.out / args.fold
    records = [{"frames": [r["path"]], "label_name": r["method"]} for r in rows]
    config = {**config, "test_batchSize": args.batch_size}
    rgb = Path(config["rgb_root_override"])
    key = digest([audit, digest(config), file_digest(__file__), [(r["path"], file_digest(rgb/r["path"])) for r in rows]])
    cache = out / "cache" / key
    loader = source_loader(config, records)
    for tag, path in paths.items():
        file = cache / (tag + ".npz")
        receipt = file.with_suffix(".json")
        if receipt.exists() and file.exists() and read(receipt)["sha256"] == file_digest(file):
            continue
        model = load_b00(config, path)
        batches = []
        with torch.no_grad():
            for batch in loader:
                images = batch["image"].to(next(model.parameters()).device)
                if tag == "cdf_best":
                    data = capture(model, images, True)
                else:
                    pred = model({"image": images}, inference=True)
                    data = {"logit": (pred["cls"][:, 1] - pred["cls"][:, 0]).cpu().numpy(),
                            "on_z": pred["feat"].cpu().numpy()}
                batches.append({**data, "path": np.asarray(batch["path"]), "label": batch["label"].numpy()})
        merged = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
        if (merged["path"].tolist() != [r["path"] for r in rows] or
            merged["label"].tolist() != [r["label"] for r in rows] or
            any(not np.isfinite(v).all() for k,v in merged.items() if k != "path")):
            raise ValueError("Invalid source forward export")
        weight, bias = model.head.weight.detach().cpu().numpy(), model.head.bias.detach().cpu().numpy()
        merged["w"], merged["bias"] = weight[1] - weight[0], bias[1] - bias[0]
        np.testing.assert_allclose(merged["on_z"] @ merged["w"] + merged["bias"], merged["logit"],
                                   rtol=1e-4, atol=1e-4)
        write_npz(file, **merged)
        atomic_json(receipt, {"sha256": file_digest(file), "checkpoint_sha256": audit["checkpoints"][tag]["sha256"]})
        del model, batches, merged
    return cache


def fit_source(args, rows, cache, audit):
    import torch
    from e1119_assets import save_asset
    out = args.out / args.fold
    selected = read_npz(cache / "cdf_best.npz")
    epochs = [read_npz(cache / (tag + ".npz")) for tag in SNAPSHOTS]
    labels = selected["label"]
    losses = np.array([CE(epoch["logit"], labels) for epoch in epochs])
    masks = [select(rows, loss) for loss in losses]
    early, hard, control = masks[0]
    late = masks[-1][0]
    common = (early, hard, control, late)
    correct = np.array([(e["logit"] >= 0) == labels for e in epochs])
    persistent_low = np.logical_and.reduce([m[0] for m in masks])
    persistent_high = np.logical_and.reduce([m[1] for m in masks])
    delta = selected["on_z"] - selected["off_z"]
    w = selected["w"]
    table = []
    for i, r in enumerate(rows):
        table.append({**r, **{tag + "_clean_ce": float(loss[i]) for tag, loss in zip(SNAPSHOTS, losses)},
                      "early_easy": int(early[i]), "persistent_easy": int(persistent_low[i]),
                      "late_easy": int(late[i] and not early[i]), "persistent_hard": int(persistent_high[i]),
                      "sampled_forgetting_count": int((correct[:-1, i] & ~correct[1:, i]).sum()),
                      "delta_cls_norm": float(np.linalg.norm(delta[i])), "delta_cls_margin": float(delta[i] @ w)})
    for key, values in selected.items():
        if key.startswith(("direct_rms_", "drift_block")):
            for r, v in zip(table, values):
                r[key] = float(v)
    write_csv(out / "difficulty.csv", table)
    fit = np.array([r["split"] == "fit" for r in rows])
    bases, invalid = axes(rows, selected["on_z"], selected["off_z"], common, SEED)
    rms = {arm: float(np.sqrt(np.mean(np.sum((delta[fit] @ u)**2, axis=1)))) for arm, u in bases.items()}
    # A single source-only target in representation units, no amplification.
    positive = {k: v for k, v in rms.items() if v > 1e-8}
    if not positive:
        raise ValueError("No measurable source intervention response")
    scale = {k: min(positive.values()) / v for k, v in positive.items()}
    cls = out / "cls_bases.npz"
    write_npz(cls, **{k: bases[k] for k in positive})
    def measure(e):
        return partition_geometry(rows, e["on_z"] - selected["off_z"], common, e["w"])
    points = [k[3:] for k in selected if k.startswith("on_") and k != "on_z"]
    if len(points) != 48:
        raise ValueError("Incomplete projection cache")
    folders, errors, files, overlaps = out / "input_bases", {}, {}, {}
    source_bases = args.bases
    source_meta = read(source_bases / "complete.json")
    if (source_meta["manifest"] != audit["manifest"] or
            source_meta.get("e1205_input_identity") != audit["e1205_input_identity"]):
        raise ValueError("Reference directions belong to another registry or fold")
    for i, point in enumerate(points):
        fitted, unavailable = axes(rows, selected["on_" + point], selected["off_" + point], common, SEED + i)
        for arm, why in unavailable.items():
            errors.setdefault(arm, []).append(point)
        for arm, u in fitted.items():
            save_asset(folders / arm, point, torch.from_numpy(u.copy()), files)
        # Compare directions in the same Q/K/V or O projection input coordinates.
        overlaps[point] = {}
        for name in ("H8", "L8", "F-within", "F-between", "M8"):
            p = source_bases / name / (point + ".pt")
            expected_sha = source_meta["sha256"].get(name + "/" + point)
            if expected_sha is not None:
                if file_digest(p) != expected_sha:
                    raise ValueError(f"Basis checksum mismatch: {p}")
                v = torch.load(p, weights_only=True, map_location="cpu").numpy()
                overlaps[point][name] = {arm: float(np.square(u.T @ v).sum()/RANK) for arm,u in fitted.items()}
    atomic_json(folders / "complete.json", {"e1205_input_identity":audit["e1205_input_identity"], "manifest": audit["manifest"], "fold": args.fold, "sha256": files,
                "unavailable_arms": errors, "rank": RANK, "cache": cache.name, "seed": audit["seed"],
                "selection_protocol":CDF_PROTOCOL,"checkpoint_sha256":audit["checkpoints"]["cdf_best"]["sha256"]})
    real_index = pair_indices(rows)
    fake_fit = np.flatnonzero(fit & (labels == 1))
    paired = selected["off_z"] - selected["off_z"][real_index]
    pairs = np.stack([paired[fake_fit[real_index[fake_fit] == k]] for k in np.unique(real_index[fake_fit])])
    common_pair = pairs.mean(axis=1,keepdims=True)
    reference_rows = {"raw_clip":selected["off_z"][fit], "shared_fake_real":common_pair[:,0],
                      "between_methods":(pairs-common_pair).reshape(-1,pairs.shape[-1])}
    cls_overlap = {}
    for name, values in reference_rows.items():
        _, s, v = np.linalg.svd(values.astype("d"),full_matrices=False)
        if len(s) >= RANK and s[RANK-1] > max(1e-8, s[0]*1e-6):
            cls_overlap[name] = {a:float(np.square(u.T@v[:RANK].T).sum()/RANK) for a,u in bases.items()}
    atomic_json(out / "fit.json", {"e1205_input_identity":audit["e1205_input_identity"],"cache": cache.name, "cls_reference_overlap":cls_overlap, "fold": args.fold, "manifest": audit["manifest"],
                "selection_protocol":CDF_PROTOCOL,"seed":audit["seed"],
                "checkpoint_sha256": audit["checkpoints"]["cdf_best"]["sha256"], "scale": scale, "rms": rms,
                "cls_sha256": file_digest(cls), "input_bases_sha256": file_digest(folders / "complete.json"),
                "unavailable_cls": invalid, "projection_overlap": overlaps,
                "head_overlap": {a: float(np.square(w @ u).sum()/np.square(w).sum()) for a,u in bases.items()},
                "epochs": {k: measure(v) for k,v in zip((*SNAPSHOTS, "cdf_best"), (*epochs, selected))}})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("audit", "source", "score"))
    p.add_argument("--cdf-training",type=Path,required=True,help="completed current B00 attempt for this fold")
    p.add_argument("--bases",type=Path,help="current fold basis directory (source only)")
    p.add_argument("--registry","--run",dest="run",type=Path,required=True,help="current E1205 input registry")
    p.add_argument("--out", type=Path, required=True, help="E1205 dynamics output")
    p.add_argument("--fold", choices=FOLDS, default=FULL)
    p.add_argument("--rgb", type=Path)
    p.add_argument("--metadata", type=Path)
    p.add_argument("--clip", type=Path)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--dataset", choices=TEST_DS, default=TRAIN_DS)
    args = p.parse_args()
    if args.batch_size < 1 or (args.action == "source") != (args.bases is not None):
        p.error("Use a positive batch size and provide --bases only for source, where it is required")
    if args.out.resolve().is_relative_to(args.run.resolve()):
        p.error("--out must be outside the registry")
    try:
        rows, config, paths, audit = inputs(args)
    except (FileNotFoundError, json.JSONDecodeError, KeyError, ValueError) as exc:
        if args.action != "audit":
            raise
        detail = {"fold": args.fold, "status": "BLOCKED", "selection_protocol":CDF_PROTOCOL, "issues": [f"{type(exc).__name__}: {exc}"]}
        atomic_json(args.out / args.fold / "audit.json", detail)
        print(detail)
        return
    if args.action == "audit":
        print(audit)
    elif args.action == "source":
        cache = encode_source(args, rows, config, paths, audit)
        fit_source(args, rows, cache, audit)
    else:
        from dynamics_eval import score
        score(args, config, paths, audit)


if __name__ == "__main__":
    main()
