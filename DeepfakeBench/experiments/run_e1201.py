"""Schedule the full E1201 matrix at training seed 1024."""

import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

import run_e1119 as native
from e1201_protocol import ARMS, BASES, DF40, FIXED_UPDATES, FOLDS, FULL, PROTOCOL, SEED, TEST_DS, TRAIN_DS
from e1201_protocol import CAPABILITIES, STUDENTS, TEACHERS, active, fold_manifest, model_scope
from e1201_protocol import model_task, prepare_inputs, read, scope_dir
from g21.io import atomic_json, digest, file_digest
from run_g25 import VAL_DS


ROOT = native.ROOT


def plan():
    graph = {f"asset:{fold}": [] for fold in FOLDS}
    for fold in FOLDS:
        for arm in ARMS:
            train = model_task("train", fold, arm)
            graph[train] = [] if arm == "B00" else [f"asset:{fold}"]
            graph[model_task("eval", fold, arm)] = [train]
        baseline = model_task("eval", fold, "B00")
        graph[f"fixed_update:{fold}:{SEED}"] = [f"asset:{fold}", model_task("train", fold, "B00"), baseline]
        graph[f"external:{fold}:{SEED}"] = [baseline]
    for teacher in TEACHERS:
        graph[f"teacher:{teacher}:{SEED}"] = []
    for fold in FOLDS:
        native_eval = model_task("eval", fold, "B00")
        base = [model_task("train", fold, "B00"), native_eval]
        for kind in ("evidence_probe", "spatial"):
            graph[f"{kind}:{fold}:{SEED}"] = base
        if fold == FULL:
            continue
        for kind in ("representation", "adaptation"):
            graph[f"{kind}:{fold}:{SEED}"] = base
        targets = f"teacher_targets:{fold}:{SEED}"
        graph[targets] = [f"teacher:{tag}:{SEED}" for tag, pair in TEACHERS.items()
                          if set(pair) <= set(active(fold))]
        for arm in STUDENTS:
            train = f"student:{fold}--{arm}:{SEED}"
            graph[train] = [targets]
            graph[f"student_eval:{fold}--{arm}:{SEED}"] = [train, native_eval]
    for arm in ("B00", "L1"):
        graph[f"replay:{arm}:{SEED}"] = []
    for arm in ("B00", "H8", "S-M", "SeLop"):
        source = f"external:{FULL}:{SEED}" if arm == "SeLop" else model_task("train", FULL, arm)
        graph[f"df40:{arm}:{SEED}"] = [source]
    return graph


def task_location(root, key):
    kind, tag, *_ = key.split(":")
    if kind in ("train", "eval"):
        fold, arm = model_scope(tag)
        return scope_dir(root, fold), model_task(kind, FULL, arm)
    if kind == "asset":
        return scope_dir(root, tag), "asset:paired"
    if kind == "fixed_update":
        return scope_dir(root, tag), f"mechanism:B00-input:{SEED}"
    if kind in ("student", "student_eval"):
        fold, arm = model_scope(tag)
        return scope_dir(root, fold), f"{'train' if kind == 'student' else 'eval'}:{arm}:{SEED}"
    if kind in CAPABILITIES or kind == "teacher_targets":
        return scope_dir(root, tag), f"{kind}:B00:{SEED}"
    return root, key


def task_lookup(root, key):
    return native.task_status(*task_location(root, key))


def task(root, key, dependencies, jobs, args):
    from datetime import datetime

    scope, local_key = task_location(root, key)
    folder = native.task_dir(scope, local_key) / datetime.now().strftime("attempt_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    kind, tag, *_ = key.split(":")
    spec = {"kind": kind, "key": key, "run": str(root),
            "dependencies": [str(jobs[dep]["folder"]) for dep in dependencies]}
    if kind == "asset":
        spec.update(point="paired", fold=tag, feature_batch_size=args.feature_batch_size)
    elif kind in ("train", "eval"):
        fold, arm = model_scope(tag)
        spec.update(arm=arm, fold=fold, seed=SEED)
        if kind == "train":
            spec["asset_folders"] = {"paired": spec["dependencies"][0]} if dependencies else {}
        else:
            spec["training_folder"] = spec["dependencies"][0]
    elif kind == "fixed_update":
        assets, training, evaluation = spec["dependencies"]
        spec.update(arm="B00", seed=SEED, fold=tag, training_folder=training, evaluation_folder=evaluation,
                    asset_folders={"paired": assets})
    elif kind in ("student", "student_eval"):
        fold, arm = model_scope(tag)
        spec.update(arm=arm, fold=fold, seed=SEED)
    elif kind in CAPABILITIES or kind == "teacher_targets":
        spec.update(fold=tag, seed=SEED)
    atomic_json(folder / "request.json", spec)
    return folder


def reusable(key, deps, jobs):
    try:
        if any(jobs[d]["status"] != "OK" for d in deps):
            return False
        folder = jobs[key]["folder"]
        request = read(folder / "request.json")
        if request["dependencies"] != [str(jobs[d]["folder"]) for d in deps]:
            return False
        if key.startswith(("train:", "student:", "teacher:")):
            best = read(folder / "training.json")
            if file_digest(best["checkpoint"]) != best["checkpoint_sha256"]:
                return False
        if key.startswith("teacher_targets:"):
            return (folder / "targets.json").is_file()
        if key.split(":", 1)[0] in CAPABILITIES:
            return (folder / "comparison.json").is_file()
        if key.startswith("fixed_update:"):
            return ((folder / "fixed_update.json").is_file() and
                    all((folder / rule / d / f"{level}.npz").is_file()
                        for rule in FIXED_UPDATES for d in TEST_DS for level in ("frames", "videos")))
        if key.startswith("eval:"):
            done = read(folder / "evaluation.json")
            return done["status"] == "OK" and all(
                (folder / d / f"{level}.npz").is_file() for d in TEST_DS for level in ("frames", "videos"))
        return True
    except (OSError, ValueError, KeyError):
        return False


def train(run, destination, fold, arm, assets, baseline, evaluation, *, teacher_manifest=None, targets=None):
    import yaml

    manifest = teacher_manifest or run / "inputs" / fold / "manifest.json"
    registered = read(manifest)
    inputs = read(run / "inputs.json")
    if teacher_manifest is None and digest(registered) != inputs["fold_manifests"][fold]:
        raise ValueError("Fold manifest changed after preparation")
    index_sha = registered["train_index_sha256"]
    if file_digest(manifest.parent / f"{TRAIN_DS}.json") != index_sha:
        raise ValueError("Fold training index no longer matches the manifest")
    config = {**baseline, "e1201_arm": arm, "e1201_fold": fold, "e1201_manifest": str(manifest),
              "e1201_manifest_sha256": file_digest(manifest), "e1201_eval_config": evaluation,
              "e1201_selection": VAL_DS if fold == FULL else "FF++/val",
              "log_dir": str(destination / "native_logs"), "e1119_record_dir": str(destination),
              "dataset_json_folder": (baseline["dataset_json_folder"] if fold == FULL
                                      else str(manifest.parent))}
    if teacher_manifest:
        config["e1115_steps_per_epoch"] = 575
    if targets:
        config["e1201_targets"] = str(targets)
        config["e1201_targets_sha256"] = file_digest(targets)
    if assets:
        asset_record = read(assets / "complete.json")
        if asset_record["manifest"] != file_digest(manifest):
            raise ValueError("Asset was fitted under a different fold manifest")
        basis = BASES.get(arm, arm)
        unavailable = asset_record.get("unavailable_arms", {}).get(basis, [])
        if unavailable:
            status = {"status": "FAILED", "reason": "UNESTIMABLE_BASIS", "points": unavailable,
                      "error": f"{fold}/{arm}: required direction is unestimable"}
            atomic_json(destination / "task.json", status)
            return 1
        config["e1201_basis"] = str(assets / basis)
    for phase, source, resolved in (("train", baseline, config), ("eval", evaluation, evaluation)):
        atomic_json(destination / f"baseline_{phase}.json", source)
        atomic_json(destination / f"{phase}_config.json", resolved)
        atomic_json(destination / f"{phase}_diff.json", {
            k: {"source": source.get(k), "actual": v}
            for k, v in resolved.items() if k not in source or source[k] != v
        })
    (destination / "train.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "training"), env.get("PYTHONPATH")]))
    subprocess.run([sys.executable, str(ROOT / "experiments/e1201_train.py"),
                    "--detector_path", str(destination / "train.yaml"),
                    "--train_dataset", TRAIN_DS, "--test_dataset", VAL_DS,
                    "--dataset_json_folder", config["dataset_json_folder"], "--data_root", config["rgb_root_override"]],
                   cwd=ROOT, env=env, check=True)
    best = read(destination / "best.json")
    shadow = read(destination / "ff_val_best.json")
    for record in (best, shadow):
        record["checkpoint_sha256"] = file_digest(record["checkpoint"])
    epochs = [read(destination / f"epoch_{i}.json") for i in range(11)]
    protocol = read(destination / "training_protocol.json")
    if (tuple(protocol[k] for k in PROTOCOL[3:]) != (575, 6325, 10, 22)
            or protocol["trainable_count"] != 788482 or sum(e["steps"] for e in epochs) != 6325):
        raise ValueError("Training budget does not match the registered model")
    asset_sha = file_digest(assets / "complete.json") if assets else None
    if any(not (destination / f"epoch_{epoch}.pth").is_file() for epoch in (0, 5, 10)):
        raise FileNotFoundError("Native epoch checkpoint is missing")
    atomic_json(destination / "training.json", {
        **best, "ff_val_best": shadow, "fold": fold, "arm": arm, "seed": SEED,
        "methods": registered["methods"], "paired_targets_sha256": config.get("e1201_targets_sha256"),
        "config_sha256": file_digest(destination / "train_config.json"),
        "asset_manifest_sha256": None,
        "asset_manifest_sha256_by_kind": {"paired": asset_sha} if assets else {},
        "training_wall_seconds": sum(e["wall_seconds"] for e in epochs),
        "peak_allocated_bytes": max(e["peak_allocated_bytes"] for e in epochs),
    })
    return 0


def load_verified(config, record):
    from experiment_utils import load_model

    path = Path(record["checkpoint"])
    if file_digest(path) != record["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint has changed: {path}")
    return load_model(config, path)


def archived(run, arm):
    from run_e1124 import archive_path

    root = Path(read(run / "settings.json")["e1124_root"])
    queue = read(root / "queue.json")
    training = archive_path(root, queue, f"train:{arm}:{SEED}")
    evaluation = archive_path(root, queue, f"eval:{arm}:{SEED}")
    record = read(training / "training.json")
    path = Path(record["checkpoint"])
    if not path.is_file() and "native_logs" in path.parts:
        path = training.joinpath(*path.parts[path.parts.index("native_logs"):])
    if read(evaluation / "checkpoint.json")["sha256"] != record["checkpoint_sha256"]:
        raise ValueError("Archive model and native prediction provenance disagree")
    config = read(training / "eval_config.json")
    anchors = archive_path(root, queue, "asset:anchors")
    if file_digest(root / "queue.json") != read(run / "settings.json")["e1124_queue_sha256"]:
        raise ValueError("The E1124 queue changed")
    if arm == "L1":
        config["e1124_assets"] = {k: str(anchors / v) for k, v in
                                   {"real": "P01", "random": "random", "mixed": "P04"}.items()}
    return config, {**record, "checkpoint": str(path)}, evaluation, anchors


def worker(request):
    spec = read(request)
    dest = request.parent
    run = Path(spec["run"])
    kind, tag, *_ = spec["key"].split(":")
    deps = [Path(p) for p in spec["dependencies"]]
    scope = scope_dir(run, spec.get("fold", FULL))
    baseline, evaluation = (read(scope / "baseline" / str(SEED) / f"{phase}.json")
                            for phase in ("train", "eval"))
    try:
        import torch
        from e1201_eval import evaluate, matched_metrics, replay

        torch.cuda.set_device(0)
        if kind == "asset":
            from e1201_assets import build

            config = {**baseline, "dataset_json_folder": str(run / "inputs" / tag)}
            build(run, tag, dest, config, spec["feature_batch_size"])
        elif kind == "train":
            fold, arm = model_scope(tag)
            exit_code = train(run, dest, fold, arm, deps[0] if deps else None, baseline, evaluation)
            if exit_code:
                return exit_code
        elif kind == "eval":
            from e1119_eval import export_folded
            from e1124_analysis import fold_check

            trained = read(deps[0] / "training.json")
            model = load_verified(evaluation, trained)
            evaluate(model, evaluation, dest)
            atomic_json(dest / "checkpoint.json", {"path": trained["checkpoint"],
                                                  "sha256": trained["checkpoint_sha256"]})
            export_folded(model, dest, trained["arm"])
            atomic_json(dest / "matched_ffpp.json", matched_metrics(
                dest, fold_manifest(run, trained["fold"])["test"]))
            fold_check(model, evaluation, dest)
            from e1201_external import adapter_responses

            asset_sha = trained["asset_manifest_sha256_by_kind"].get("paired")
            if asset_sha:
                request_train = read(deps[0] / "request.json")
                path = Path(request_train["dependencies"][0])
                if file_digest(path / "complete.json") != asset_sha:
                    raise ValueError("Training and evaluation assets differ")
                basis = path / BASES.get(trained["arm"], trained["arm"])
                adapter_responses(model, evaluation, fold_manifest(run, trained["fold"]), basis, dest,
                                  hard=trained["arm"] not in ("S-M", "S-R"))
            if trained["fold"] == FULL:
                shadow = trained["ff_val_best"]
                folder = dest / "ff_val_selected"
                folder.mkdir()
                if shadow["checkpoint_sha256"] == trained["checkpoint_sha256"]:
                    atomic_json(folder / "reuse.json", {"evaluation": str(dest)})
                else:
                    del model
                    model = load_verified(evaluation, shadow)
                    evaluate(model, evaluation, folder)
                    atomic_json(folder / "checkpoint.json", {"path": shadow["checkpoint"],
                                                            "sha256": shadow["checkpoint_sha256"]})
        elif kind in ("teacher", "teacher_targets", "student", "student_eval"):
            from e1201_learning import evaluate_student, teacher_inputs, teacher_targets

            if kind == "teacher":
                manifest = teacher_inputs(evaluation, tag, dest)
                exit_code = train(run, dest, tag, "teacher", None, baseline, evaluation, teacher_manifest=manifest)
                if exit_code:
                    return exit_code
            elif kind == "teacher_targets":
                teacher_targets(run, tag, evaluation, deps, dest)
            elif kind == "student":
                fold, arm = model_scope(tag)
                exit_code = train(run, dest, fold, arm, None, baseline, evaluation,
                                  targets=deps[0] / "targets.json")
                if exit_code:
                    return exit_code
            else:
                fold, _ = model_scope(tag)
                evaluate_student(run, fold, evaluation, deps[0], deps[1], dest)
        elif kind in CAPABILITIES:
            from e1201_capabilities import adaptation, representation
            from e1201_evidence import evidence_probe, spatial

            trained = read(deps[0] / "training.json")
            before = read(deps[1] / "checkpoint.json")
            if before["sha256"] != trained["checkpoint_sha256"] or trained["fold"] != tag:
                raise ValueError("Capability task does not match its own B00 benchmark")
            atomic_json(dest / "checkpoint.json", before)
            if kind == "representation":
                representation(run, tag, evaluation, trained, deps[1], dest)
            elif kind == "adaptation":
                adaptation(run, tag, evaluation, trained, deps[1], dest)
            else:
                model = load_verified(evaluation, trained)
                analysis = evidence_probe if kind == "evidence_probe" else spatial
                analysis(run, tag, evaluation, model, deps[1], dest)
        elif kind == "fixed_update":
            from e1201_external import fixed_update

            assets, train_dir, baseline_dir = deps
            record = read(train_dir / "training.json")
            before = read(baseline_dir / "checkpoint.json")
            if record["fold"] != tag or record["arm"] != "B00" or before["sha256"] != record["checkpoint_sha256"]:
                raise ValueError("The intervention requires the matching fold's evaluated B00 checkpoint")
            manifest_path = run / "inputs" / tag / "manifest.json"
            if read(assets / "complete.json")["manifest"] != file_digest(manifest_path):
                raise ValueError("Intervention basis and B00 fold manifest disagree")
            model = load_verified(evaluation, record)
            atomic_json(dest / "checkpoint.json", before)
            fixed_update(model, evaluation, read(manifest_path), assets, baseline_dir, dest)
        elif kind == "replay":
            from e1124_assets import RECEIVER

            config, record, original, anchors = archived(run, tag)
            anchor_files = read(anchors / "complete.json")["sha256"]

            def anchor(key):
                path = anchors / key / f"{RECEIVER}.pt"
                if file_digest(path) != anchor_files[f"{key}/{RECEIVER}"]:
                    raise ValueError(f"Invalid archived anchor {path}")
                return torch.load(path, map_location="cuda", weights_only=True)

            real, random = anchor("P01"), anchor("random")
            model = load_verified({**config, **{k: evaluation[k] for k in
                                  ("clip_pretrained_path", "dataset_json_folder", "rgb_root_override")}}, record)
            atomic_json(dest / "checkpoint.json", record)
            replay(model, evaluation, dest, real, random, original, tag, fold_manifest(run, FULL))
        elif kind in ("external", "df40"):
            from e1201_external import external_task

            status = external_task(run, dest, kind, tag, deps, evaluation)
            atomic_json(dest / "task.json", status)
            return 0
        atomic_json(dest / "task.json", {"status": "OK"})
    except Exception as exc:
        traceback.print_exc()
        atomic_json(dest / "task.json", {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"})
        return 1
    return 0


def main(argv=None):
    cli = native.parser()
    cli.description = __doc__
    cli.set_defaults(output_dir=ROOT / "experiment_results/E1201")
    cli.add_argument("--e1124-root", type=Path)
    cli.add_argument("--pair-manifest", type=Path, help="Optional E1201 full-condition manifest for verification")
    cli.add_argument("--selop-exports", type=Path)
    cli.add_argument("--df40-manifest", type=Path)
    args = cli.parse_args(argv)
    if args.worker:
        return worker(args.worker)
    graph = plan()
    if args.plan:
        print(json.dumps({"experiment": "E1201", "seed": SEED, "folds": FOLDS, "arms": ARMS,
                          "test_datasets": TEST_DS, "df40": DF40, "fixed_updates": list(FIXED_UPDATES), "jobs": graph}, indent=2))
        return 0
    if args.e1124_root is None:
        cli.error("--e1124-root must point to the completed original run")
    if args.historical_b0 or args.feature_batch_size < 1:
        cli.error("E1201 trains its own fold B00 and needs a positive feature batch size")

    import torch
    import experiment_utils as utilities
    from e1201_report import summarize
    from run_e1115 import build_training_config

    native.normalize_arguments(args, ROOT)
    for k in ("rgb_root", "clip_pretrained_path"):
        setattr(args, k, str(Path(getattr(args, k)).resolve()))
    args.dataset_json_folder = args.dataset_json_folder.resolve()
    args.output_dir = args.output_dir.resolve()
    args.seed, args.n_epochs, args.batch_size, args.sampler_real_ratio = SEED, 10, 32, .3
    train_cfg, eval_cfg = build_training_config(args, "B0_NATIVE", args.output_dir, utilities, steps=None)
    values = args.gpus or os.environ.get("CUDA_VISIBLE_DEVICES") or ",".join(map(str, range(torch.cuda.device_count())))
    gpus = [gpu.strip() for gpu in values.split(",") if gpu.strip()]
    if not torch.cuda.is_available() or not gpus or "-1" in gpus or len(set(gpus)) != len(gpus):
        cli.error("E1201 requires at least one unique CUDA device")
    print("Verifying the original FF++, eight evaluation inputs and CLIP snapshot.", flush=True)
    inputs = native.input_identity(args, train_cfg, eval_cfg)
    root = args.e1124_root.resolve()
    if read(root / "inputs.json")["input_identity"] != inputs["input_identity"]:
        raise ValueError("Native RGB, metadata or CLIP does not match the E1124 experiment")
    if any(row.get("missing_files", -1) != 0 for row in inputs["native_rgb"].values()):
        raise ValueError("Native inputs are missing frames")
    sources = native.source_identity()
    for path in [*(ROOT / "experiments").glob("*e1201*.py"), *(ROOT / "experiments").glob("e1124*.py"),
                 ROOT / "training/detectors/effort_detector_e1124.py"]:
        sources[str(path.relative_to(ROOT))] = file_digest(path)
    settings = {"e1124_root": str(root),
                "e1124_queue_sha256": file_digest(root / "queue.json"),
                "selop_exports": str(args.selop_exports.resolve()) if args.selop_exports else None,
                "df40_manifest": str(args.df40_manifest.resolve()) if args.df40_manifest else None,
                "df40_sha256": file_digest(args.df40_manifest) if args.df40_manifest else None}
    if args.df40_manifest:
        from e1201_external import df40_records

        _, _, settings["df40_input_identity"] = df40_records(settings, eval_cfg, fingerprint=True)
    from e1201_protocol import validation_input_identity

    validation = validation_input_identity(args.dataset_json_folder, args.rgb_root)
    inputs["ff_val_rgb"] = validation
    folder = args.output_dir / digest([inputs, sources, train_cfg, eval_cfg, settings, args.feature_batch_size])[:20]
    folder.mkdir(parents=True, exist_ok=True)
    with native.lock(folder):
        manifests = prepare_inputs(folder, args.dataset_json_folder)
        atomic_json(folder / "inputs.json", {**inputs, "fold_manifests": manifests})
        atomic_json(folder / "settings.json", settings)
        atomic_json(folder / "source_sha256.json", sources)
        for fold in FOLDS:
            scope = scope_dir(folder, fold)
            manifest = fold_manifest(folder, fold)
            if fold == FULL and args.pair_manifest and read(args.pair_manifest) != manifest:
                raise ValueError("Supplied E1201 pair manifest differs from the registered full-condition inputs")
            atomic_json(scope / "pair_manifest.json", manifest)
            atomic_json(scope / "references.json", {"e1124_root": str(root),
                        "pair_manifest": str(scope / "pair_manifest.json"),
                        "source_material": {"pair_manifest_digest": manifests[fold]}})
            for phase, cfg in (("train", train_cfg), ("eval", eval_cfg)):
                atomic_json(scope / "baseline" / str(SEED) / f"{phase}.json", cfg)
        atomic_json(folder / "plan.json", graph)
        jobs = native.schedule(folder, gpus, args, graph=graph, entrypoint=__file__,
                               task_factory=task, validate_cached=reusable, task_lookup=task_lookup)
        complete = summarize(folder, jobs)
    print(f"E1201 results: {folder}", flush=True)
    return int(not complete)


if __name__ == "__main__":
    sys.exit(main())
