"""Controlled response and spatial organization on a frozen E1201 B00."""

import numpy as np
from scipy.ndimage import label
from scipy.special import expit

from e1201_capabilities import (comparison, finish_study, fit_head, reference_scores, save_scores,
                                score_batches, join_rows, source_loader)
from e1201_eval import same_rows, load_rows
from e1201_protocol import FULL, SEED, TEST_DS, TRAIN_DS, fold_manifest
from g21.io import atomic_json


def original_logit(model, images):
    output = model({"image": images}, inference=True)["cls"]
    return output[:, 1] - output[:, 0]


def response_channels(config):
    import torch
    from torch.nn import functional as F

    def extract(model, x):
        mean = x.new_tensor(config["mean"])[None, :, None, None]
        std = x.new_tensor(config["std"])[None, :, None, None]
        rgb = x * std + mean
        h, w = x.shape[-2:]
        ys = torch.linspace(-1, 1, h, device=x.device)
        xs = torch.linspace(-1, 1, w, device=x.device)
        y, xx = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack((xx, y), dim=-1).expand(len(x), -1, -1, -1)
        dx = grid.new_tensor([2 / (w - 1), 0])
        base = F.grid_sample(x, grid, padding_mode="border", align_corners=True)
        original = original_logit(model, x)
        sham = original_logit(model, base)
        texture = (rgb - F.avg_pool2d(rgb, 3, stride=1, padding=1)).square().mean((1, 2, 3)).sqrt()
        entropy = torch.nn.functional.softplus(original) - original * original.sigmoid()
        quality = torch.stack((original, entropy, rgb.mean((1, 2, 3)), texture), dim=1)
        channels = {"original": original.cpu().numpy(), "quality": quality.cpu().numpy()}
        for region, cx in (("left", -.30), ("right", .30)):
            mask = (1 - ((xx - cx) / .34).square() - ((y - .15) / .38).square()).clamp_min(0).square()
            blend = (F.grid_sample(x, grid + dx, padding_mode="border", align_corners=True) - base) * mask
            light = ((xx - cx) * mask)[None, None] / std
            light = light.expand_as(x)
            scale = blend.flatten(1).norm(dim=1) / light.flatten(1).norm(dim=1).clamp_min(1e-8)
            light = light * scale[:, None, None, None]
            for kind, perturbation in (("blend", blend), ("light", light)):
                lo = original_logit(model, base + .25 * perturbation) - sham
                hi = original_logit(model, base + .50 * perturbation) - sham
                channels[region + "-" + kind] = torch.stack((lo / .25, (hi - lo) / .25), dim=1).cpu().numpy()
        return channels

    return extract


def risk_curve(videos, risk):
    labels = videos["label"]
    scores = videos["prob_fake"]
    order = np.argsort(risk, kind="stable")
    rows = []
    for coverage in (.8, .9, 1.0):
        keep = order[:max(1, int(np.ceil(coverage * len(labels))))]
        rows.append({"coverage": len(keep) / len(labels),
                     "real_coverage": float((labels[keep] == 0).sum() / (labels == 0).sum()),
                     "fake_coverage": float((labels[keep] == 1).sum() / (labels == 1).sum()),
                     "error_rate": float(((scores[keep] > .5) != labels[keep]).mean())})
    return rows


def held_scores_to_video(rows, scores):
    from e1119_eval import video_rows

    return video_rows({**rows, "cls_prob": scores})


def evidence_probe(run, fold, config, model, reference, dest):
    manifest = fold_manifest(run, fold)
    validation = [row for part in manifest["validation"].values() for row in part]
    extractor = response_channels(config)
    source = join_rows(list(score_batches(model, source_loader(config, validation), extractor)))

    def views(row):
        return {name: np.column_stack([row["quality"]] + [row[f"{region}-{kind}"]
                                                   for region in ("left", "right") if kind])
                for name, kind in (("score-quality", None), ("blend-response", "blend"),
                                   ("light-response", "light"))}

    heads = {name: fit_head(x, source["labels"]) for name, x in views(source).items()}
    failed = ((source["original"] > 0) != source["labels"]).astype(int)
    risks = ({name: fit_head(x, failed) for name, x in views(source).items()}
             if np.unique(failed).size == 2 else {})
    metrics, ff, selective = {name: {} for name in heads}, {}, {}
    for dataset in TEST_DS:
        rows = join_rows(list(score_batches(model, source_loader(config, dataset=dataset), extractor)))
        ref = load_rows(reference / dataset / "frames.npz")
        same_rows(rows, ref, ("path", "video_id", "labels"))
        np.testing.assert_allclose(rows["original"], ref["global_log_odds"], atol=2e-3, rtol=5e-4)
        video_ref = load_rows(reference / dataset / "videos.npz")
        inference = views(rows)
        # Evaluate cross-probe transfer with the same blend-response coefficients.
        inference["blend-head-light-response"] = inference["light-response"]
        for name, values in inference.items():
            fitted = "blend-response" if name == "blend-head-light-response" else name
            score = heads[fitted].decision_function(values)
            metric, videos = save_scores(dest / name, dataset, rows, score, reference)
            metrics.setdefault(name, {})[dataset] = metric
            if dataset == TRAIN_DS:
                ff[name] = videos
            if risks:
                risk = held_scores_to_video(rows, risks[fitted].predict_proba(values)[:, 1])
                same_rows(risk, video_ref, ("video_id", "label", "frame_count"))
                selective.setdefault(name, {})[dataset] = risk_curve(video_ref, risk["prob_fake"])
    atomic_json(dest / "risk_coverage.json", {
        "status": "OK" if risks else "UNAVAILABLE", "datasets": selective,
    })
    finish_study(dest, reference, [reference_scores(reference, fold, manifest),
                *(comparison(fold, manifest, name, "frozen_b00_response", values, ff[name])
                  for name, values in metrics.items())])


def variogram(maps):
    result = []
    for d in (1, 2, 4):
        result.append(.25 * (np.square(maps[:, d:] - maps[:, :-d]).mean((1, 2)) +
                             np.square(maps[:, :, d:] - maps[:, :, :-d]).mean((1, 2))))
    return np.column_stack(result)


def spatial_features(maps, corr=None):
    from scipy.ndimage import generate_binary_structure

    flat = maps.reshape(len(maps), -1)
    pixels = np.column_stack((flat.mean(axis=1), flat.std(axis=1),
                              np.quantile(flat, [.5, .75, .9, .99], axis=1).T))
    topology = []
    forward = generate_binary_structure(2, 1)
    dual = generate_binary_structure(2, 2)
    for grid in maps:
        signature = []
        for q in (.6, .7, .8, .9, .95):
            supralevel = grid > np.quantile(grid, q)
            components, n = label(supralevel, structure=forward)
            background, _ = label(~supralevel, structure=dual)
            edge = np.r_[background[0], background[-1], background[:, 0], background[:, -1], 0]
            holes = len(np.setdiff1d(np.unique(background), edge))
            biggest = np.bincount(components.ravel())[1:].max(initial=0)
            signature.extend((n, holes, biggest))
        topology.append(signature)
    return pixels, variogram(maps) if corr is None else corr, np.asarray(topology)


def shuffle_regions(maps, generator):
    result = maps.copy()
    for i in range(0, 16, 4):
        for j in range(0, 16, 4):
            region = maps[:, i:i+4, j:j+4].reshape(len(maps), 16)
            result[:, i:i+4, j:j+4] = region[:, generator.permutation(16)].reshape(-1, 4, 4)
    return result


def spatial_controls(maps, corr):
    generator = np.random.default_rng(SEED)
    shuffled = shuffle_regions(maps, generator)
    closest = shuffled.copy()
    best = np.full(len(maps), np.inf)
    for attempt in range(12):
        candidate = shuffled if attempt == 0 else shuffle_regions(maps, generator)
        distance = np.abs(variogram(candidate) - corr) / np.maximum(corr, 1e-6)
        change = distance.mean(axis=1) < best
        closest[change] = candidate[change]
        best[change] = distance[change].mean(axis=1)
    return shuffled, closest, best


def spatial(run, fold, config, model, reference, dest):
    import torch
    from e1119_model import hidden, hooks

    manifest = fold_manifest(run, fold)
    from e1201_capabilities import ff_index, matched_subset

    train = matched_subset(ff_index(config), "train", manifest["methods"])
    real = [row for row in train if row["label_name"] == "FF-real"]
    total, square, count = None, None, 0
    current = None

    def capture(_, args, output):
        nonlocal current
        current = hidden(output)[:, 1:].float()

    with torch.no_grad(), hooks() as handles:
        handles.append(model.backbone.encoder.layers[23].register_forward_hook(capture))
        for batch in source_loader(config, real):
            model.features({"image": batch["image"].cuda()})
            a = current.sum(dim=0)
            b = current.square().sum(dim=(0, 2))
            total = a if total is None else total + a
            square = b if square is None else square + b
            count += len(batch["label"])
        center = total / count
        scale = (square / count - center.square().sum(dim=1)).clamp_min(1e-6).sqrt()

    def extract(model, inputs):
        with hooks() as handles:
            handles.append(model.backbone.encoder.layers[23].register_forward_hook(capture))
            z = original_logit(model, inputs).cpu().numpy()[:, None]
        maps = ((current - center).norm(dim=-1) / scale).reshape(-1, 16, 16).cpu().numpy()
        hist, corr, shape = spatial_features(maps)
        shuffled, closest, mismatch = spatial_controls(maps, corr)
        _, corr_control, shape_control = spatial_features(shuffled)
        _, corr_close, shape_close = spatial_features(closest)
        return {"histogram": np.column_stack((z, hist)),
                "spatial": np.column_stack((z, hist, corr)),
                "topology": np.column_stack((z, hist, corr, shape)),
                "topology-region-shuffle": np.column_stack((z, hist, corr_control, shape_control)),
                "topology-nearest-variogram": np.column_stack((z, hist, corr_close, shape_close)),
                "variogram_mismatch": mismatch}

    source = join_rows(list(score_batches(
        model, source_loader(config, [r for group in manifest["validation"].values() for r in group]), extract)))
    arms = ("histogram", "spatial", "topology", "topology-region-shuffle", "topology-nearest-variogram")
    heads = {name: fit_head(source[name], source["labels"]) for name in arms}
    metrics, ff, surrogate = {name: {} for name in arms}, {}, {}
    for dataset in TEST_DS:
        current_scores = join_rows(list(score_batches(model, source_loader(config, dataset=dataset), extract)))
        surrogate[dataset] = np.quantile(current_scores["variogram_mismatch"], [.1, .5, .9]).tolist()
        for name, head in heads.items():
            metric, videos = save_scores(dest / name, dataset, current_scores,
                                         head.decision_function(current_scores[name]), reference)
            metrics[name][dataset] = metric
            if dataset == TRAIN_DS:
                ff[name] = videos
    atomic_json(dest / "spatial_controls.json", {"nearest_relative_variogram_error_q10_q50_q90": surrogate})
    finish_study(dest, reference, [reference_scores(reference, fold, manifest),
                *(comparison(fold, manifest, name, "frozen_b00_spatial", values, ff[name])
                  for name, values in metrics.items())])
