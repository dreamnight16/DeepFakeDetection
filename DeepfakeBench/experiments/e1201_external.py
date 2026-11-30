"""Additional E1201 prediction exports and external-comparison contracts."""

from pathlib import Path

import numpy as np

from e1201_eval import evaluate, load_rows, same_rows
from e1201_protocol import DF40, FIXED_UPDATES, SEED, TEST_DS, TRAIN_DS, canonical, read, validate_rows
from g21.io import atomic_json, digest, file_digest
from run_e1001 import readout_metrics, save_npz


def adapter_responses(model, config, manifest, basis_folder, destination, *, hard):
    import torch
    from e0924_export import strict_loader
    from e1119_model import hooks, native_delta, projections
    from experiment_utils import get_data_loader

    dataset = get_data_loader(config, TRAIN_DS).dataset
    cases = [row for group in manifest["holdout"] for frame in group["frames"] for row in frame]
    records = list({canonical(r["frames"][0]): r for r in cases}.values())
    complete = read(basis_folder.parent / "complete.json")["sha256"]
    device = next(model.parameters()).device
    bases, totals, budget = {}, {}, {}
    with torch.no_grad(), hooks() as handles:
        for name, module in projections(model.backbone):
            point = name.rsplit(".", 1)[0] + (".out_proj" if name.endswith(".out_proj") else ".q_proj")
            if point not in bases:
                path = basis_folder / f"{point}.pt"
                if file_digest(path) != complete[f"{basis_folder.name}/{point}"]:
                    raise ValueError(f"Invalid evaluation basis {path}")
                bases[point] = torch.load(path, map_location=device, weights_only=True)
            basis = bases[point]
            a = module.lora_A if hasattr(module, "fan_in_fan_out") else module.lora_A.T
            b = module.lora_B if hasattr(module, "fan_in_fan_out") else module.lora_B.T
            update = b @ a
            budget[name] = float((b @ (a @ basis)).norm() / (update.norm() + 1e-12))
            totals[name] = torch.zeros((2, 2), device=device)

            def measure(mod, args, name=name, basis=basis):
                x = args[0]
                projected = ((x.float() @ basis) @ basis.T).to(x.dtype)
                response = torch.stack((native_delta(mod, projected).float().square().mean((1, 2)),
                                        native_delta(mod, x).float().square().mean((1, 2))), dim=1)
                totals[name].index_add_(0, labels, response)
            handles.append(module.register_forward_pre_hook(measure))
        for batch in strict_loader(dataset, config["test_batchSize"], records):
            labels = batch["label"].to(device)
            model({"image": batch["image"].to(device)}, inference=True)
    atomic_json(destination / "adapter_responses.json", {
        "scope": "fold_training_statistical_holdout",
        "frames": len(records), "relative_update_residual": budget,
        "true_fake_response_ratio": {k: (v[:, 0] / (v[:, 1] + 1e-8)).tolist() for k, v in totals.items()},
    })
    if hard and max(budget.values()) > 1e-5:
        raise ValueError("The evaluated checkpoint did not maintain its hard projection")


def fixed_update(model, config, manifest, assets, baseline, destination):
    from collections import Counter

    import torch
    from e0924_export import strict_loader
    from e1119_eval import video_rows
    from e1119_model import hooks, projections
    from experiment_utils import get_data_loader

    model.eval()
    device = next(model.parameters()).device
    registered = read(assets / "complete.json")["sha256"]
    mappings, loaded = {}, {}
    for name, module in projections(model.backbone):
        point = name.rsplit(".", 1)[0] + (".out_proj" if name.endswith(".out_proj") else ".q_proj")
        a = module.lora_A if hasattr(module, "fan_in_fan_out") else module.lora_A.T
        b = module.lora_B if hasattr(module, "fan_in_fan_out") else module.lora_B.T
        mappings[name] = {}
        for arm in ("H8", "L8"):
            if (arm, point) not in loaded:
                path = assets / arm / f"{point}.pt"
                if file_digest(path) != registered[f"{arm}/{point}"]:
                    raise ValueError(f"Changed intervention basis: {path}")
                loaded[arm, point] = torch.load(path, map_location=device, weights_only=True).float()
            basis = loaded[arm, point]
            with torch.no_grad():
                mappings[name][arm] = (basis, (b.float() @ (a.float() @ basis)) * module.scaling)
    modules = dict(projections(model.backbone))
    if len(modules) != 96:
        raise ValueError("Input intervention requires the 96 original LoRA projections")

    def removed(x, name, arm):
        basis, response = mappings[name][arm]
        return (x.float() @ basis) @ response.T

    cases = [row for group in manifest["fit"] for frame in group["frames"] for row in frame]
    multiplicity = Counter(canonical(r["frames"][0]) for r in cases)
    records = list({canonical(r["frames"][0]): r for r in cases}.values())
    fit = get_data_loader(config, TRAIN_DS).dataset
    calibrate = {name: torch.zeros(2, device=device, dtype=torch.float64) for name in modules}
    with torch.no_grad(), hooks() as handles:
        for name, module in modules.items():
            def measure(_, args, name=name):
                for i, arm in enumerate(("H8", "L8")):
                    energy = removed(args[0], name, arm).square().mean(dim=(1, 2))
                    calibrate[name][i] += (energy * weight).sum(dtype=torch.float64)
            handles.append(module.register_forward_pre_hook(measure))
        for batch in strict_loader(fit, config["test_batchSize"], records):
            weight = torch.tensor([multiplicity[p] for p in batch["path"]], device=device)
            model({"image": batch["image"].to(device)}, inference=True)
    rms = {name: (v / len(cases)).sqrt().tolist() for name, v in calibrate.items()}
    if not np.isfinite(list(rms.values())).all():
        raise ValueError("Nonfinite calibration response")
    strengths = {name: [min(a, b) / t if min(a, b) > 0 else 0.0 for t in (a, b)]
                 for name, (a, b) in rms.items()}
    atomic_json(destination / "calibration.json", {
        "fit_frame_occurrences": len(cases), "fit_unique_frames": len(records),
        "fit_rms_H8_L8": rms, "matched_alpha_H8_L8": strengths,
        "zero_response_projections": [name for name, pair in rms.items() if min(pair) == 0.0],
    })
    all_results = {}
    for rule, (arm, matched) in FIXED_UPDATES.items():
        alpha = {name: strengths[name][int(arm == "L8")] if matched else 1.0 for name in modules}
        total = {name: torch.zeros((), device=device, dtype=torch.float64) for name in modules}
        actual = {}
        folder = destination / rule

        def finish(dataset):
            n = read(folder / dataset / "metrics.json")["num_frames"]
            actual[dataset] = {name: float((energy / n).sqrt()) for name, energy in total.items()}
            for energy in total.values():
                energy.zero_()

        with hooks() as handles:
            for name, module in modules.items():
                def intervene(_, args, output, name=name):
                    response = removed(args[0], name, arm) * alpha[name]
                    total[name].add_(response.square().mean(dim=(1, 2)).sum(dtype=torch.float64))
                    return output - response.to(output.dtype)
                handles.append(module.register_forward_hook(intervene))
            metrics = evaluate(model, config, folder, on_dataset_end=finish)

        results = {}
        for name in TEST_DS:
            original = load_rows(baseline / name / "frames.npz")
            changed = load_rows(folder / name / "frames.npz")
            same_rows(original, changed, ("path", "video_id", "labels"))
            before = load_rows(baseline / name / "videos.npz")
            after = load_rows(folder / name / "videos.npz")
            same_rows(before, after, ("video_id", "label", "frame_count"))
            original_logit = video_rows({**original, "cls_prob": original["global_log_odds"]})["prob_fake"]
            changed_logit = video_rows({**changed, "cls_prob": changed["global_log_odds"]})["prob_fake"]
            original_auc = read(baseline / name / "metrics.json")["video_auc_fullpath"]
            results[name] = {
                "auc": metrics[name]["video_auc_fullpath"], "baseline_auc": original_auc,
                "delta_pp": 100 * (metrics[name]["video_auc_fullpath"] - original_auc),
                "mean_abs_video_logit_change": float(np.abs(changed_logit - original_logit).mean()),
                "projection_response_rms": actual[name],
            }
        all_results[rule] = results
    atomic_json(destination / "fixed_update.json", {"baseline_evaluation": str(baseline),
                                                    "datasets": all_results})


def df40_records(settings, config, *, fingerprint=False):
    from e1111_paths import input_file

    path = settings["df40_manifest"]
    if file_digest(path) != settings["df40_sha256"]:
        raise ValueError("DF40 manifest changed")
    document = read(path)
    if set(document["slices"]) != set(DF40):
        raise ValueError("Required four registered DF40 slices are missing")
    root = Path(document.get("rgb_root", config["rgb_root_override"])).resolve()
    result, hashes = {}, {}
    for name, spec in document["slices"].items():
        if spec["deduplication"] not in ("verified", "unverified"):
            raise ValueError(f"{name}: declare the scope of source deduplication")
        if spec["deduplication"] == "verified" and not spec.get("deduplication_evidence"):
            raise ValueError(f"{name}: verified deduplication needs provenance")
        rows = spec["records"]
        if set(r["label_name"] for r in rows) != {"FF-real", "FF-DF"}:
            raise ValueError(f"{name}: both real and fake labels required")
        if any(not 1 <= len(r["frames"]) <= 8 or not r["source_group"] for r in rows):
            raise ValueError(f"{name}: each video needs source metadata and 1–8 frames")
        frames = set()
        for row in rows:
            identifiers = {canonical(p).rsplit("/", 1)[0] for p in row["frames"]}
            if identifiers != {row["video_id"]}:
                raise ValueError(f"{name}: the declared video key does not match the frame paths")
            for p in row["frames"]:
                normalized = canonical(p)
                if normalized in frames:
                    raise ValueError(f"{name}: repeated frame")
                frames.add(normalized)
                rgb = input_file(p, root)
                if not rgb.is_file():
                    raise FileNotFoundError(rgb)
                if fingerprint and normalized not in hashes:
                    hashes[normalized] = file_digest(rgb)
        result[name] = rows
    return {**config, "rgb_root_override": str(root)}, result, digest(hashes) if fingerprint else None


def import_selop(run, dest, folder, reference, fold):
    from e1119_eval import video_rows

    settings = read(run / "settings.json")
    original = read(run / "inputs.json")
    source = Path(folder) / fold
    provenance = read(source / "provenance.json")
    if (provenance["seed"] != SEED or provenance["fold"] != fold
            or provenance["input_identity"] != original["input_identity"]
            or provenance["fold_manifest"] != original["fold_manifests"][fold]
            or provenance["selection_dataset"] != ("Celeb-DF-v2" if fold == "ALL" else "FF++/val")
            or not provenance["author_commit"] or not provenance["checkpoint_sha256"]):
        raise ValueError("SeLop provenance does not match the registered split, seed and selection")
    names = DF40 if reference is None else TEST_DS
    df_records = None
    if reference is None:
        if provenance.get("df40_sha256") != settings["df40_sha256"]:
            raise ValueError("External DF40 scores were not exported under the locked slice manifest")
        config = read(run / "baseline" / str(SEED) / "eval.json")
        _, df_records, _ = df40_records(settings, config)
        source = source / "df40"
    metrics, identities = {}, {}
    for name in names:
        data = load_rows(source / name / "frames.npz")
        videos = video_rows(data)
        if df_records is None:
            expected = load_rows(reference / name / "frames.npz")
            paths, labels = expected["path"], expected["labels"]
        else:
            paths = [canonical(p) for row in df_records[name] for p in row["frames"]]
            labels = [int(row["label_name"] != "FF-real") for row in df_records[name] for _ in row["frames"]]
        identities[name] = validate_rows(data, videos, paths, labels)
        output = dest / name
        output.mkdir()
        save_npz(output / "frames.npz", data)
        save_npz(output / "videos.npz", videos)
        metrics[name] = readout_metrics(data, data["cls_prob"])
        atomic_json(output / "metrics.json", metrics[name])
    atomic_json(dest / "checkpoint.json", provenance)
    atomic_json(dest / "evaluation.json", {"status": "OK", "datasets": metrics, "identities": identities})


def external_task(run, dest, kind, tag, deps, config):
    from run_e1201 import load_verified

    settings = read(run / "settings.json")
    if kind == "external" or tag == "SeLop":
        exports = settings["selop_exports"]
        if exports is None:
            return {"status": "FAILED", "reason": "UNAVAILABLE", "error": "Author SeLop score exports missing"}
        if tag == "SeLop":
            if settings["df40_manifest"] is None:
                return {"status": "FAILED", "reason": "UNAVAILABLE", "error": "DF40 manifest missing"}
            import_selop(run, dest, exports, None, "ALL")
            if read(dest / "checkpoint.json") != read(deps[0] / "checkpoint.json"):
                raise ValueError("SeLop checked into DF40 with a different checkpoint")
        else:
            import_selop(run, dest, exports, deps[0], tag)
    else:
        if settings["df40_manifest"] is None:
            return {"status": "FAILED", "reason": "UNAVAILABLE", "error": "DF40 manifest missing"}
        model_record = read(deps[0] / "training.json")
        model = load_verified(config, model_record)
        evaluation, records, identity = df40_records(settings, config, fingerprint=True)
        if identity != settings["df40_input_identity"]:
            raise ValueError("DF40 frame bytes changed after registration")
        evaluate(model, evaluation, dest, DF40, records)
        atomic_json(dest / "checkpoint.json", model_record)
    return {"status": "OK"}
