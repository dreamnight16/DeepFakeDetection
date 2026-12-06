"""Shared measurements for E1201 baseline capability experiments."""

from pathlib import Path
import random

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from e1201_eval import ff_scores, binary_auc, same_rows, load_rows
from e1201_protocol import FULL, METHODS, SEED, TRAIN_DS, evaluation_records, key_order, read, validate_rows
from g21.io import atomic_json
from run_e1001 import readout_metrics, save_npz


def ff_index(config):
    return read(Path(config["dataset_json_folder"]) / f"{TRAIN_DS}.json")[TRAIN_DS]


def fresh_model(config):
    import torch
    from detectors import DETECTOR
    from run_e1021 import seed_everything

    seed_everything(SEED)
    return DETECTOR[config["model_name"]](config).to(torch.device("cuda:0")).eval()


def source_loader(config, records=None, dataset=TRAIN_DS):
    from e0924_export import strict_loader
    from experiment_utils import get_data_loader

    # Native evaluation reseeds before each dataset. Its constructor shuffles frame rows.
    # Preserve the caller's RNG stream across this read-only measurement.
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        random.seed(config["manualSeed"])
        np.random.seed(config["manualSeed"])
        ds = get_data_loader(config, dataset).dataset
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    return strict_loader(ds, config["test_batchSize"], records)


def rows_from_batch(batch):
    return {"labels": batch["label"].numpy(), "path": np.asarray(batch["path"]),
            "video_id": np.asarray(batch["video_id"])}


def join_rows(batches):
    return {key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]}


def fit_head(features, labels):
    head = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000, solver="lbfgs"))
    return head.fit(features, labels)


def scored_rows(model, loader, channel):
    return join_rows(list(score_batches(model, loader, channel)))


def score_batches(model, loader, channel):
    import torch

    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            yield {**rows_from_batch(batch), **channel(model, images)}


def save_scores(folder, name, rows, logits, reference):
    from e1119_eval import video_rows
    from scipy.special import expit

    frames = {**{k: rows[k] for k in ("path", "video_id", "labels")},
              "global_log_odds": np.asarray(logits), "cls_prob": expit(logits)}
    videos = video_rows(frames)
    original = load_rows(reference / name / "frames.npz")
    same_rows(frames, original, ("path", "video_id", "labels"))
    validate_rows(frames, videos)
    folder = folder / name
    folder.mkdir(parents=True, exist_ok=True)
    save_npz(folder / "frames.npz", frames)
    save_npz(folder / "videos.npz", videos)
    metrics = {**readout_metrics(frames, frames["cls_prob"]), "status": "OK"}
    atomic_json(folder / "metrics.json", metrics)
    return metrics, videos


def held_out_auc(videos, fold, manifest):
    if fold == FULL:
        return None
    _, scores = ff_scores(videos, manifest["test"])
    return binary_auc(scores["FF-real"], scores[fold])


def comparison(fold, manifest, arm, protocol, metrics, test_videos):
    from e1119_eval import means

    return {"fold": fold, "arm": arm, "seed": SEED, "protocol": protocol,
            "held_out_auc": held_out_auc(test_videos, fold, manifest),
            **means(metrics), "datasets": metrics}


def reference_scores(folder, fold, manifest):
    metrics = read(folder / "evaluation.json")["datasets"]
    return comparison(fold, manifest, "B00", "native", metrics,
                      load_rows(folder / TRAIN_DS / "videos.npz"))


def finish_study(destination, reference, results):
    identities = read(reference / "evaluation.json")["identities"]
    for row in results:
        if row["protocol"] == "native":
            row["eval_dir"] = str(reference)
            row["evaluation_status"] = "OK"
            continue
        folder = destination / row["arm"]
        row["eval_dir"] = str(folder)
        missing = [name for name in identities if name not in row["datasets"]]
        row["evaluation_status"] = "COMPLETE_WITH_UNAVAILABLE" if missing else "OK"
        atomic_json(folder / "evaluation.json", {
            "status": row["evaluation_status"], "missing_datasets": missing,
            "datasets": row["datasets"], "identities": {name: identities[name] for name in row["datasets"]},
            **{k: v for k, v in row.items() if k.startswith(("video_auc_", "independent_video_", "AUC_cross_"))},
        })
    atomic_json(destination / "comparison.json", results)


def layer_features(model, loader, layers):
    import torch
    from e1119_analysis import dump_cls

    with torch.no_grad():
        for batch, features in dump_cls(model, loader, layers):
            yield {**rows_from_batch(batch), **features}


def matched_subset(index, phase, methods):
    records = evaluation_records(index, phase, methods)
    result = [*records["FF-real"]]
    for method in methods:
        result.extend(records[method])
    return result


def representation(run, fold, config, record, reference, dest):
    from e1201_protocol import TEST_DS, active, fold_manifest
    from run_e1201 import load_verified

    index = ff_index(config)
    methods = active(fold)
    train = matched_subset(index, "train", methods)
    path_labels = {x["video_id"]: x["label_name"] for x in train}
    manifest = fold_manifest(run, fold)
    results = []
    # Fixed-head comparisons use the original source videos and matched fake methods.
    for encoder in ("CLIP", "B00"):
        model = fresh_model(config) if encoder == "CLIP" else load_verified(config, record)
        depths = (8, 16, 24)
        fitted = join_rows(list(layer_features(model, source_loader(config, train), depths)))
        labels = fitted["labels"]
        method_labels = np.asarray([path_labels[x] for x in fitted["video_id"]])
        heads = {}
        for depth in depths:
            for source in (*methods, "joint"):
                mask = np.ones(len(labels), dtype=bool) if source == "joint" else (
                    (labels == 0) | (method_labels == source))
                heads[depth, source] = fit_head(fitted[depth][mask], labels[mask])
        del fitted
        online = {key: {} for key in heads}
        ff_videos = {}
        for dataset in TEST_DS:
            layers = depths if dataset == TRAIN_DS else (24,)
            batches = layer_features(model, source_loader(config, dataset=dataset), layers)
            scores = join_rows([{**{k: b[k] for k in ("video_id", "path", "labels")},
                                 **{key: head.decision_function(b[key[0]])
                                    for key, head in heads.items() if key[0] in layers}} for b in batches])
            rows = {key: scores[key] for key in ("video_id", "path", "labels")}
            for key in heads:
                if key not in scores:
                    continue
                depth, source = key
                arm = f"{encoder}-block{depth}-{source}"
                metrics, videos = save_scores(dest / arm, dataset, rows, scores[key], reference)
                online[key][dataset] = metrics
                if dataset == TRAIN_DS:
                    ff_videos[key] = videos
        for (depth, source), metrics in online.items():
            arm = f"{encoder}-block{depth}-{source}"
            results.append(comparison(fold, manifest, arm, "source_only_probe", metrics, ff_videos[depth, source]))
        del model
    finish_study(dest, reference, [reference_scores(reference, fold, manifest), *results])


def support_pairs(index, fold):
    pairs = evaluation_records(index, "val", (fold,))
    selected = {}
    for true, false in zip(pairs["FF-real"], pairs[fold]):
        selected.setdefault(true["group"], (true, false))
    if len(selected) < 64:
        raise ValueError(f"Not enough independent FF++ validation groups for {fold}")
    ranked = sorted(selected, key=lambda group: key_order("E1201-adaptation", group))
    return [selected[group] for group in ranked[:64]]


def trainable_copy(model):
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


def restore_trainable(model, state, *, reset_head):
    import torch
    from run_e1021 import seed_everything

    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in state:
                p.copy_(state[name])
        if reset_head:
            seed_everything(SEED)
            model.head.reset_parameters()


def adaptation(run, fold, config, record, reference, dest):
    import torch
    from e1201_protocol import TEST_DS, fold_manifest
    from run_e1201 import load_verified

    manifest = fold_manifest(run, fold)
    pairs = support_pairs(ff_index(config), fold)
    atomic_json(dest / "support.json", pairs)
    loader = source_loader(config, [item for pair in pairs for item in pair])
    results = [reference_scores(reference, fold, manifest)]

    def evaluate_variants(model, name, budget, step, *, fitted=None):
        metrics, videos_by_ds = {}, {}
        arm = f"{name}-{budget}-step{step}"
        def channel(model, images):
            if fitted is None:
                logits = model({"image": images}, inference=True)["cls"]
                value = (logits[:, 1] - logits[:, 0]).cpu().numpy()
            else:
                feature = model.features({"image": images}).float().cpu().numpy()
                value = fitted.decision_function(feature)
            return {"score": value}
        for dataset in TEST_DS:
            scores = scored_rows(model, source_loader(config, dataset=dataset), channel)
            metrics[dataset], videos_by_ds[dataset] = save_scores(
                dest / arm, dataset, scores, scores["score"], reference)
        row = comparison(fold, manifest, arm, "labeled_target_support", metrics, videos_by_ds[TRAIN_DS])
        row.update(support_per_class=budget, optimizer_steps=step)
        results.append(row)

    for encoder in ("CLIP", "B00"):
        model = fresh_model(config) if encoder == "CLIP" else load_verified(config, record)
        initial = trainable_copy(model)
        with torch.no_grad():
            cached = join_rows([{**rows_from_batch(batch), "feature": model.features(
                {"image": batch["image"].cuda()}).float().cpu().numpy()} for batch in loader])
        for budget in (4, 16, 64):
            ids = {r["video_id"] for pair in pairs[:budget] for r in pair}
            use = np.isin(cached["video_id"], list(ids))
            fitted = fit_head(cached["feature"][use], cached["labels"][use])
            evaluate_variants(model, encoder + "-frozen", budget, 0, fitted=fitted)
            support_loader = source_loader(config, [item for pair in pairs[:budget] for item in pair])
            for head_type in ("reset", "retained") if encoder == "B00" else ("reset",):
                restore_trainable(model, initial, reset_head=head_type == "reset")
                opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=1e-4)
                generator = np.random.default_rng(SEED)
                # Sample the same number of real and fake input frames at each update.
                by_label = (np.flatnonzero(use & (cached["labels"] == 0)),
                            np.flatnonzero(use & (cached["labels"] == 1)))
                locations = {cached["path"][i]: j for j, i in enumerate(np.flatnonzero(use))}
                for step in range(1, 101):
                    indices = np.concatenate([generator.choice(side, 8, replace=len(side) < 8)
                                              for side in by_label])
                    batch = support_loader.collate_fn(
                        [support_loader.dataset[locations[cached["path"][i]]] for i in indices])
                    model.train()
                    opt.zero_grad(set_to_none=True)
                    logits = model({"image": batch["image"].cuda()})["cls"]
                    torch.nn.functional.cross_entropy(logits, batch["label"].cuda()).backward()
                    opt.step()
                    if step in (20, 100):
                        evaluate_variants(model, f"{encoder}-lora-{head_type}", budget, step)
                restore_trainable(model, initial, reset_head=False)
        del model
    finish_study(dest, reference, results)
