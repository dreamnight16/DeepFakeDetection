"""E1205 native training and checkpoint evaluation. Run --help for paths."""
import argparse
from datetime import datetime
from math import isfinite
import os
from pathlib import Path
import subprocess
import sys
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent), str(ROOT / "training")]
from e1201_protocol import FULL, FOLDS, SEED, active, read, scope_dir
from g21.io import atomic_json, digest, file_digest
from run_g25 import TRAIN_DS, VAL_DS
from prepare import FROZEN_BASES, basis_dir, registry_inputs

NEW_BASES = ("Easy-raw", "Easy-pair", "Easy-random-samples", "Easy-random-directions", "Easy-delta")
SELECTION_PROTOCOL = "cdf_v2_native_frame_auc_v1"
ARMS = ("B00", "GeneratorCE", "Early-easy", "Random-easy", "Focal", "H8-future", *FROZEN_BASES, *NEW_BASES)


def cdf_record(selection):
    score = selection.get("frame_auc")
    if (selection.get("selection_dataset") != VAL_DS or not isinstance(score, (int, float))
            or not isfinite(score) or not 0 <= score <= 1 or not selection.get("checkpoint")
            or not selection.get("checkpoint_sha256")):
        raise ValueError("Expected a CDF-v2 frame-AUC-selected checkpoint with provenance")
    return selection


def selected_cdf(training):
    if (training.get("selection_protocol") != SELECTION_PROTOCOL or training.get("primary") != "cdf"
            or set(training.get("selections", {})) != {"cdf"}):
        raise ValueError("Training attempt belongs to a different checkpoint selection protocol")
    return cdf_record(training["selections"]["cdf"])


def cdf_loader(config, prepare):
    if config["e1201_selection"] != VAL_DS or config["test_dataset"] != [VAL_DS]:
        raise ValueError("Checkpoint selection loader requires only CDF-v2")
    return prepare({**config, "dataset_json_folder": config["e1201_eval_config"]["dataset_json_folder"]})


def native_best(dest):
    selected = read(dest / "best.json")
    history = read(dest / "cdf_history.json")
    # Native save_best uses strict improvement and keeps the earliest maximum.
    if not history or not all(isfinite(row["frame_auc"]) and 0 <= row["frame_auc"] <= 1 for row in history):
        raise ValueError("Missing or invalid CDF evaluation history")
    best = max(history, key=lambda row: row["frame_auc"])
    if any(selected[key] != best[key] for key in ("epoch", "iteration", "step", "frame_auc")):
        raise ValueError("Saved native checkpoint differs from maximum CDF-v2 frame AUC")
    selected["checkpoint_sha256"] = file_digest(selected["checkpoint"])
    return cdf_record(selected)


def require_hash(path, expected):
    if file_digest(path) != expected:
        raise ValueError(f"Content digest mismatch: {path}")


def get_bases(args, manifest, inputs):
    name = "H8" if args.arm == "H8-future" else args.arm
    if name not in (*NEW_BASES, *FROZEN_BASES):
        if args.bases:
            raise ValueError("Unconstrained model does not take a basis")
        return None
    if name in FROZEN_BASES:
        root = basis_dir(args.registry, args.fold)
        if args.bases and args.bases.resolve() != root:
            raise ValueError("Frozen-CLIP bases must come from this registry")
    elif args.bases:
        root = args.bases.resolve()
        if not root.is_relative_to(args.registry.parent):
            raise ValueError("Low-loss bases must be generated within this E1205 output root")
    else:
        raise ValueError("Specify --bases pointing to this run's fold-local input_bases directory")
    record = read(root / "complete.json")
    if (record.get("e1205_input_identity") != inputs["input_identity"] or record.get("seed") != SEED
            or record.get("fold") != args.fold):
        raise ValueError("Basis does not match this E1205 registry, fold and training seed")
    if name in NEW_BASES:
        source_hash = record.get("checkpoint_sha256", "")
        if (record.get("selection_protocol") != SELECTION_PROTOCOL or record.get("fold") != args.fold
                or len(source_hash) != 64 or any(c not in "0123456789abcdef" for c in source_hash)):
            raise ValueError("Low-loss basis requires the fold's CDF-selected B00 checkpoint provenance")
    if record["manifest"] != file_digest(manifest) or record.get("unavailable_arms", {}).get(name):
        raise ValueError("Different source fold or unestimable directions")
    for i in range(24):
        for proj in ("q_proj", "out_proj"):
            point = f"encoder.layers.{i}.self_attn.{proj}"
            require_hash(root / name / f"{point}.pt", record["sha256"][f"{name}/{point}"])
    return root / name


def setup(args):
    args.registry = args.registry.resolve()
    fold_root = scope_dir(args.registry, args.fold)
    base, evaluation = [read(fold_root / "baseline" / str(SEED) / f"{phase}.json")
                        for phase in ("train", "eval")]
    inputs = registry_inputs(args.registry)
    if args.seed != SEED or any(c.get("e1205_input_identity") != inputs["input_identity"] for c in (base, evaluation)):
        raise ValueError("Expected this registry's seed-1024 B00 configuration")
    manifest = args.registry / "inputs" / args.fold / "manifest.json"
    reg = read(manifest)
    if (reg["fold"] != args.fold or tuple(reg["methods"]) != active(args.fold)
            or digest(reg) != inputs["fold_manifests"][args.fold]):
        raise ValueError("Unregistered fold manifest")
    require_hash(manifest.parent / f"{TRAIN_DS}.json", reg["train_index_sha256"])
    assets = get_bases(args, manifest, inputs)
    paths = {}
    for key, arg, role in (("dataset_json_folder", args.metadata, "metadata"),
                           ("clip_pretrained_path", args.clip, "clip"), ("rgb_root_override", args.rgb, "rgb")):
        path = Path(inputs["paths"][role])
        if arg is not None and arg.resolve() != path:
            raise ValueError(f"{role} differs from the registered path; initialize a new output directory")
        paths[key] = str(path)
    for name in (TRAIN_DS, VAL_DS):
        require_hash(Path(paths["dataset_json_folder"]) / f"{name}.json", inputs["dataset_json_sha256"][name])
    for name, checksum in inputs["clip_sha256"].items():
        path = Path(paths["clip_pretrained_path"]) / name
        require_hash(path, checksum)
    first = reg["fit"][0]["frames"][0][0]["frames"][0].replace(chr(92), "/")
    if not (Path(paths["rgb_root_override"]) / first).is_file():
        raise FileNotFoundError(f"Missing training RGB at {paths['rgb_root_override']}/{first}")
    # Evaluation row identities are independent of training seed.
    evaluation = {**evaluation, **paths, "manualSeed": SEED}
    cfg = {**base, **paths, "manualSeed": args.seed, "e1205_seed": args.seed,
           "e1205_arm": args.arm, "e1201_eval_config": evaluation, "e1201_fold": args.fold,
           "e1201_manifest": str(manifest), "e1201_manifest_sha256": file_digest(manifest),
           "e1201_selection": VAL_DS, "e1205_selection_protocol": SELECTION_PROTOCOL}
    if args.arm == "GeneratorCE":
        from method_generator import MODEL, class_names
        if base["model_name"] != "effort" or not base.get("full_train_head"):
            raise ValueError("GeneratorCE requires the registered native B00 baseline")
        cfg.update(model_name=MODEL, e1205_classes=list(class_names(args.fold)))
    if args.fold != FULL:
        cfg["dataset_json_folder"] = str(manifest.parent)
    if assets:
        cfg["e1201_basis"] = str(assets)
        cfg["e1205_basis_record_sha256"] = file_digest(assets.parent / "complete.json")
    return base, cfg, evaluation


def train(args, *, entry=HERE / "method_native.py", trainable_count=788482, extra_sources=()):
    import yaml
    from filelock import FileLock
    base, cfg, evaluation = setup(args)
    parent = args.out.resolve() / args.fold / args.arm / f"seed{args.seed}"
    if parent.is_relative_to(args.registry):
        raise ValueError("Training output must be separate from the E1205 input registry")
    signature = digest({"cfg": cfg, "implementation": {p.name: file_digest(p) for p in
                        [HERE / name for name in ("methods.py", "method_native.py", "method_data.py",
                                                 "method_generator.py", "method_ops.py")] + [HERE.parent / "e1201_train.py",
                         ROOT / "training/train.py", ROOT / "training/trainer/trainer_v2.py"] + list(extra_sources)}})
    parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(parent / ".job.lock"), timeout=0):
        for p in sorted(parent.glob("attempt_*/training.json"), reverse=True):
            prior = read(p)
            if (prior["signature"] == signature and prior.get("selection_protocol") == SELECTION_PROTOCOL
                    and (p.parent / "task.json").exists() and read(p.parent / "task.json")["status"] == "OK"):
                sel = selected_cdf(prior)
                require_hash(sel["checkpoint"], sel["checkpoint_sha256"])
                print(p.parent)
                return p.parent
        dest = parent / datetime.now().strftime("attempt_%Y%m%d_%H%M%S_%f")
        dest.mkdir()
        cfg.update(log_dir=str(dest / "native_logs"), e1119_record_dir=str(dest))
        atomic_json(dest / "baseline_train.json", base)
        atomic_json(dest / "eval_config.json", evaluation)
        (dest / "train.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf8")
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(HERE), str(HERE.parent), str(ROOT / "training"),
                                              env.get("PYTHONPATH", "")])
        atomic_json(dest / "task.json", {"status": "RUNNING", "signature": signature})
        try:
            with (dest / "train.log").open("w", encoding="utf8") as log:
                subprocess.run([sys.executable, str(entry),
                                "--detector_path", str(dest / "train.yaml"), "--train_dataset", TRAIN_DS,
                                "--test_dataset", VAL_DS, "--dataset_json_folder", cfg["dataset_json_folder"],
                                "--data_root", cfg["rgb_root_override"]], cwd=ROOT, env=env,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            protocol = read(dest / "training_protocol.json")
            expected = {"steps_per_epoch": 575, "total_steps": 6325, "real_per_batch": 10,
                        "fake_per_batch": 22, "trainable_count": trainable_count}
            if args.arm == "GeneratorCE":
                expected["trainable_count"] += (len(cfg["e1205_classes"]) - 2) * 1025
            if any(protocol[k] != v for k, v in expected.items()):
                raise ValueError(f"Training protocol changed, inspect {dest}/training_protocol.json")
            epochs = [read(dest / f"epoch_{i}.json") for i in range(11)]
            if [(e["epoch"], e["steps"]) for e in epochs] != [(i, 575) for i in range(11)]:
                raise ValueError("Full training requires 575 completed optimizer iterations in each of 11 epochs")
            selections = {"cdf": native_best(dest)}
            for epoch in (0, 5, 10):
                if (dest / f"epoch_{epoch}.pth").stat().st_size == 0:
                    raise ValueError(f"Empty epoch-{epoch} checkpoint")
            atomic_json(dest / "training.json", {"signature": signature, "fold": args.fold, "arm": args.arm,
                        "seed": args.seed, "selections": selections, "primary": "cdf",
                        "e1205_input_identity": cfg["e1205_input_identity"], "registry": str(args.registry),
                        "selection_protocol": SELECTION_PROTOCOL,
                        **({"classes": cfg["e1205_classes"]} if args.arm == "GeneratorCE" else {}),
                        "wall_seconds": sum(e["wall_seconds"] for e in epochs),
                        "peak_bytes": max(e["peak_allocated_bytes"] for e in epochs)})
            atomic_json(dest / "task.json", {"status": "OK"})
        except BaseException:
            atomic_json(dest / "task.json", {"status": "FAILED", "error": traceback.format_exc()})
            raise
    print(dest)
    return dest


def evaluate(args, *, model_factory=None):
    import torch
    from e1201_eval import evaluate as export, matched_metrics
    from experiment_utils import DETECTOR, DEVICE
    from method_ops import restore_anchors
    from run_g25 import TEST_DS
    dest = args.training.resolve()
    record = read(dest / "training.json")
    training = read(dest / "resolved_train_config.json")
    fold = record["fold"]
    manifest = Path(training["e1201_manifest"])
    require_hash(manifest, training["e1201_manifest_sha256"])
    config = read(dest / "eval_config.json")
    sel = selected_cdf(record)
    require_hash(sel["checkpoint"], sel["checkpoint_sha256"])
    from method_generator import build_for_eval, MethodPredictions
    model = (model_factory or build_for_eval)(config, record, DETECTOR).to(DEVICE)
    state = torch.load(sel["checkpoint"], map_location="cpu", weights_only=True)
    restore_anchors(model, state)
    del state
    evaluation = dest / ("eval_" + args.selection)
    evaluation.mkdir(exist_ok=True)
    sets = TEST_DS if fold == FULL or record["arm"] == "B00" else [TRAIN_DS]
    inputs = registry_inputs(manifest.parents[2])
    if (record.get("seed") != SEED or record.get("e1205_input_identity") != inputs["input_identity"]
            or training.get("e1205_input_identity") != inputs["input_identity"]):
        raise ValueError("Checkpoint does not belong to this E1205 registry and seed")
    for name in sets:
        require_hash(Path(config["dataset_json_folder"]) / f"{name}.json", inputs["dataset_json_sha256"][name])
    registered = read(manifest)
    if record["arm"] == "GeneratorCE":
        exporter = MethodPredictions(evaluation, registered, record["classes"])
        with model.register_forward_hook(exporter.capture):
            export(model.eval(), config, evaluation, datasets=sets, on_dataset_end=exporter.finish)
    else:
        export(model.eval(), config, evaluation, datasets=sets)
    stats = matched_metrics(evaluation, registered["test"])
    atomic_json(evaluation / "matched_ffpp.json", stats)
    atomic_json(evaluation / "checkpoint.json", sel)
    if fold != FULL:
        atomic_json(evaluation / "held_out.json", {"method": fold,
                    "video_auc": stats["probability"]["method_auc"][fold]})
    print(evaluation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for kind in ("preflight", "train"):
        p = sub.add_parser(kind)
        p.add_argument("--registry", required=True, type=Path)
        p.add_argument("--out", type=Path, required=kind == "train")
        p.add_argument("--arm", choices=ARMS, required=True)
        p.add_argument("--seed", type=int, choices=(SEED,), default=SEED)
        p.add_argument("--fold", choices=FOLDS, default=FULL)
        for opt in ("bases", "metadata", "rgb", "clip"):
            p.add_argument("--" + opt, type=Path)
        p.set_defaults(action=train if kind == "train" else lambda args: print(setup(args)[1]["e1201_manifest"]))
    p = sub.add_parser("evaluate")
    p.add_argument("--training", type=Path, required=True, help="completed attempt directory")
    p.add_argument("--selection", choices=("cdf",), default="cdf")
    p.set_defaults(action=evaluate)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
