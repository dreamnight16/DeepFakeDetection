"""Evaluate registered DF40 slices and import SeLop rows under CDF-v2 checkpoint selection."""
import argparse
from pathlib import Path
from datetime import datetime

from replay import configs, cdf_reference_meta, cdf_source
from methods import SELECTION_PROTOCOL, selected_cdf
from e1201_protocol import DF40, FOLDS, SEED, TEST_DS, read, validate_rows
from g21.io import file_digest, atomic_json


def latest_attempt(root, fold, arm="B00"):
    """Locate this run's completed seed-1024 attempt for a fold and arm."""
    seed_root = Path(root) / fold / arm / f"seed{SEED}"
    for task in sorted(seed_root.glob("attempt_*/training.json"), reverse=True):
        try:
            if read(task.parent / "task.json")["status"] != "OK":
                continue
            record = read(task)
            if (record.get("fold"), record.get("arm"), record.get("seed")) != (fold, arm, SEED):
                continue
            selected_cdf(record)
            return task.parent
        except (OSError, KeyError, TypeError, ValueError):
            continue
    raise ValueError(f"No completed seed-{SEED} {fold}/{arm} attempt under {seed_root}")


def selop_provenance(source, fold, original):
    item = read(source / "provenance.json")
    if (item.get("seed") != SEED or item.get("fold") != fold or
        item.get("input_identity") != original["input_identity"] or
        item.get("fold_manifest") != original["fold_manifests"][fold] or
        item.get("selection_dataset") != "Celeb-DF-v2" or item.get("selection_metric") != "frame_auc" or
        not item.get("author_commit") or not item.get("checkpoint_sha256")):
        raise ValueError("SeLop needs aligned inputs, fold, seed, author commit and CDF-v2 frame-AUC selection")
    return item


def import_cdf_selop(run, dest, exports, fold, attempts):
    from e1119_eval import video_rows
    from e1201_eval import load_rows
    from run_e1001 import readout_metrics, save_npz

    source = exports / fold
    provenance = selop_provenance(source, fold, read(run / "inputs.json"))
    # All folds use the registered test row order. Only row hashes enter from the reference.
    record = cdf_source(run, "ALL", latest_attempt(attempts, "ALL", "B00"), "B00")
    reference = cdf_reference_meta(record)
    if reference is None:
        raise ValueError("Complete the current B00 CDF evaluation before importing SeLop rows")
    expected = reference["identities"]
    metrics, identities = {}, {}
    for name in TEST_DS:
        frames = load_rows(source / name / "frames.npz")
        videos = video_rows(frames)
        identities[name] = validate_rows(frames, videos)
        if identities[name] != expected[name]:
            raise ValueError(f"SeLop frame or video identities differ for {name}")
        folder = dest / name
        folder.mkdir()
        save_npz(folder / "frames.npz", frames)
        save_npz(folder / "videos.npz", videos)
        metrics[name] = readout_metrics(frames, frames["cls_prob"])
        atomic_json(folder / "metrics.json", metrics[name])
    atomic_json(dest / "checkpoint.json", provenance)
    atomic_json(dest / "evaluation.json", {"status": "OK", "selection_protocol": SELECTION_PROTOCOL,
                "datasets": metrics, "identities": identities})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("register","df40","selop"))
    cli.add_argument("--registry","--archive",dest="run",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    for key in ("manifest","training","exports","attempts","rgb","clip","metadata"):
        cli.add_argument("--"+key,type=Path)
    cli.add_argument("--fold",choices=FOLDS,default="ALL")
    a = cli.parse_args()
    run, out = a.run.resolve(), a.out.resolve()
    registered = read(run / "inputs.json")
    if registered.get("registry_version") != "E1205-native-v1" or out.is_relative_to(run):
        cli.error("Specify the registered E1205 inputs and an independent output directory")
    attempts = (a.attempts or out.parent / "methods").resolve()
    from e1201_external import df40_records
    cfg = configs(run, a)[1]
    if a.action == "register":
        if not a.manifest:
            cli.error("register requires --manifest")
        settings = {"df40_manifest":str(a.manifest.resolve()),"df40_sha256":file_digest(a.manifest)}
        _, slices, fingerprint = df40_records(settings,cfg,fingerprint=True)
        for name, rows in slices.items():
            if len({r["video_id"] for r in rows}) != len(rows):
                raise ValueError(f"Repeated video within {name}")
        receipt = out / "registered.json"
        data = {**settings,"df40_input_identity":fingerprint}
        if receipt.exists() and read(receipt) != data:
            raise ValueError("Use a new output root for a different DF40 registration")
        atomic_json(receipt,data)
        return
    if a.action == "selop" and not a.exports:
        cli.error("selop requires --exports from an aligned author implementation")
    dest = out/a.action/datetime.now().strftime("attempt_%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True)
    if a.action == "selop":
        import_cdf_selop(run, dest, a.exports, a.fold, attempts)
        return
    from e1201_eval import evaluate
    record = read(out/"registered.json")
    cfg, rows, identity = df40_records(record,cfg,fingerprint=True)
    if identity != record["df40_input_identity"]:
        raise ValueError("Registered DF40 RGB changed")
    if a.training:
        import torch
        from experiment_utils import DETECTOR, DEVICE
        from method_ops import restore_anchors
        training = read(a.training/"training.json")
        if training["fold"] != "ALL":
            raise ValueError("DF40 comparison is registered for full-method training")
        sel = selected_cdf(training)
        if file_digest(sel["checkpoint"]) != sel["checkpoint_sha256"]:
            raise ValueError("Checkpoint checksum mismatch")
        from method_generator import build_for_eval
        model = build_for_eval(cfg, training, DETECTOR).to(DEVICE)
        state = torch.load(sel["checkpoint"],map_location="cpu",weights_only=True)
        restore_anchors(model,state)
    else:
        from run_e1201 import load_verified
        training = read(latest_attempt(attempts, "ALL", "B00")/"training.json")
        if (training["fold"], training["arm"], training["seed"]) != ("ALL", "B00", SEED):
            raise ValueError("Current DF40 baseline is not the registered B00")
        saved = selected_cdf(training)
        sel = {k: saved[k] for k in ("epoch", "iteration", "step", "selection_dataset",
                                      "frame_auc", "checkpoint_sha256")}
        sel["checkpoint"] = str(Path(saved["checkpoint"]).resolve())
        model = load_verified(cfg,sel)
    atomic_json(dest/"checkpoint.json",sel)
    atomic_json(dest/"inputs.json",{**record, "selection_protocol": SELECTION_PROTOCOL})
    evaluate(model.eval(),cfg,dest,DF40,rows)


if __name__ == "__main__":
    main()
