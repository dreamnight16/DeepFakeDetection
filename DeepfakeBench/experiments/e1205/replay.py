"""Replay current E1205 training checkpoints and measure frozen readouts."""
import argparse
import csv
from collections import Counter
from datetime import datetime
from pathlib import Path
import sys
import traceback
import zipfile

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]
sys.path[:0] = [str(HERE.parent), str(BENCH / "training")]
from e1201_protocol import SEED, fold_manifest, read
from g21.io import atomic_json, digest, file_digest
from run_g25 import TEST_DS, TRAIN_DS, VAL_DS
from methods import SELECTION_PROTOCOL as CDF_PROTOCOL, selected_cdf

SPEC = read(HERE / "protocol.json")


def cdf_source(run, fold, attempt=None, arm="B00"):
    """Bind the selected native checkpoint to this registry and training attempt."""
    if attempt is None:
        raise ValueError("Supply --cdf-training for this fold and arm")
    registered = read(run / "inputs.json")
    if registered.get("registry_version") != "E1205-native-v1":
        raise ValueError("Expected the current E1205 native registry")
    folder = Path(attempt).resolve()
    manifest = run / "inputs" / fold / "manifest.json"
    cfg = read(folder / "resolved_train_config.json")
    record = read(folder / "training.json")
    identity = registered["input_identity"]
    if (read(folder / "task.json")["status"] != "OK" or record.get("e1205_input_identity") != identity
            or cfg.get("e1205_input_identity") != identity
            or (record["arm"], record["fold"], record["seed"]) != (arm, fold, SEED)
            or (cfg["e1205_arm"], cfg["e1201_fold"], cfg["manualSeed"]) != (arm, fold, SEED)
            or cfg["e1201_selection"] != VAL_DS or cfg.get("e1205_selection_protocol") != CDF_PROTOCOL
            or cfg["e1201_manifest_sha256"] != file_digest(manifest)
            or digest(read(manifest)) != registered["fold_manifests"][fold]):
        raise ValueError("Training attempt does not match the registered fold, arm, seed or input identity")
    selection = selected_cdf(record)
    parts = selection["checkpoint"].replace(chr(92), "/").split("/")
    if parts.count("native_logs") != 1 or ".." in parts:
        raise ValueError("Unexpected native CDF checkpoint member")
    path = folder.joinpath(*parts[parts.index("native_logs"):])
    return {**selection, "selection_protocol":CDF_PROTOCOL, "point":"cdf_best", "checkpoint":str(path),
            "seed":SEED, "fold":fold, "arm":arm, "training_dir":str(folder),
            "reference_dir":str(folder / "eval_cdf"), "e1205_input_identity":identity}


def cdf_reference_meta(record):
    folder = Path(record["reference_dir"])
    provenance_path = folder / "checkpoint.json"
    if not provenance_path.is_file():
        return None
    provenance = read(provenance_path)
    if provenance.get("checkpoint_sha256") != record["checkpoint_sha256"]:
        raise ValueError("Current CDF evaluation and selected checkpoint disagree")
    return read(folder / "evaluation.json")


def checkpoint_state(path):
    if not path.is_file():
        return "missing"
    if not path.stat().st_size:
        return "empty"
    return "zip_directory_present" if zipfile.is_zipfile(path) else "invalid_zip"


def csv_table(path, rows):
    import io
    from g21.io import atomic_text
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, stream.getvalue())


def matrix(*, include_development=False):
    tasks = [f"epoch/{arm}/{n}" for arm in SPEC["trajectory_arms"] for n in SPEC["epochs"]]
    tasks += [f"fixed/B00/{n}" for n in SPEC["epochs"]]
    for fold in [SPEC["first_capability_fold"], *[f for f in SPEC["folds"] if f != SPEC["first_capability_fold"]]]:
        for kind in SPEC["capabilities"]:
            if kind == "representation" or (include_development and (fold != "ALL" or kind != "adaptation")):
                tasks.append(f"{kind}/{fold}")
    return tasks


def configs(run, args):
    cfgs = [read(run / "baseline/1024" / f"{phase}.json") for phase in ("train", "eval")]
    for cfg in cfgs:
        for field, override in (("clip_pretrained_path", args.clip), ("dataset_json_folder", args.metadata),
                                ("rgb_root_override", args.rgb)):
            if override:
                cfg[field] = str(override.resolve())
    return cfgs


def valid_reference(folder, name, expected):
    from e1201_eval import load_rows
    from e1119_eval import video_rows
    from e1201_protocol import validate_rows
    from sklearn.metrics import roc_auc_score
    import numpy as np
    frames = load_rows(folder / name / "frames.npz")
    derived = video_rows(frames)
    if validate_rows(frames, derived) != expected["identities"][name]:
        raise ValueError(f"Reference identities changed for {name}")
    auc = roc_auc_score(derived["label"], derived["prob_fake"])
    np.testing.assert_allclose(auc, expected["datasets"][name]["video_auc_fullpath"], atol=1e-9, rtol=0)
    return frames, derived


def reference_folder(record):
    """Reuse native CDF predictions in place across all readouts."""
    expected = cdf_reference_meta(record)
    if expected is None:
        raise ValueError("Complete the current B00 eval_cdf on all registered datasets first")
    base = Path(record["reference_dir"])
    if set(TEST_DS) - set(expected["datasets"]):
        raise ValueError("Complete the current B00 eval_cdf on all registered datasets first")
    for name in TEST_DS:
        for level in ("frames","videos"):
            if checkpoint_state(base / name / (level+".npz")) != "zip_directory_present":
                raise ValueError(f"Damaged current reference {name}/{level}; rerun native evaluation")
    return base


def cross_method(run, fold, ref, output):
    from e1201_eval import binary_auc, ff_scores, load_rows
    rows = []
    for result in read(output / "comparison.json"):
        directory = ref if result["protocol"] == "native" else output / result["arm"]
        videos = load_rows(directory / TRAIN_DS / "videos.npz")
        _, scores = ff_scores(videos, fold_manifest(run, fold)["test"])
        for method in SPEC["folds"][:-1]:
            rows.append(dict(fold=fold, readout=result["arm"], method=method,
                             backbone_saw_target=(False if result["arm"].startswith("CLIP") else method != fold),
                             target_auc=binary_auc(scores["FF-real"], scores[method])))
    csv_table(output / "cross_method.csv", rows)


def checked_record(run, fold, arm, epoch=None, attempt=None):
    rec = cdf_source(run, fold, attempt, arm)
    if epoch is not None:
        path = Path(rec["training_dir"]) / f"epoch_{epoch}.pth"
        if checkpoint_state(path) != "zip_directory_present":
            raise ValueError(f"Missing or truncated epoch checkpoint {path}")
        return {k: rec[k] for k in ("arm","fold","seed","training_dir","reference_dir","e1205_input_identity")} | {
                "epoch":epoch, "checkpoint":str(path), "checkpoint_sha256":file_digest(path),
                "point":f"epoch_end_{epoch}", "selection_protocol":"fixed_epoch_diagnostic"}
    path = Path(rec["checkpoint"])
    if checkpoint_state(path) != "zip_directory_present" or file_digest(path) != rec["checkpoint_sha256"]:
        raise ValueError(f"Missing, damaged or changed CDF-best checkpoint {path}")
    return rec


def execute(run, name, output, args):
    from e1201_eval import evaluate
    from run_e1201 import load_verified
    import torch
    torch.cuda.set_device(0)
    _, cfg = configs(run, args)
    fields = name.split("/")
    kind = fields[0]
    fold = "ALL" if len(fields) == 3 else fields[1]
    manifest = fold_manifest(run, fold)
    if digest(manifest) != read(run / "inputs.json")["fold_manifests"][fold]:
        raise ValueError("Fold manifest changed")
    arm, epoch = (fields[1], int(fields[2])) if len(fields) == 3 else ("B00", None)
    record = args.resolved_record
    atomic_json(output / "checkpoint.json", record)
    if kind == "epoch":
        model = load_verified(cfg, record)
        baseline = cdf_reference_meta(cdf_source(run, fold, args.cdf_training, arm))
        if baseline is None:
            raise ValueError("Complete the matched B00 CDF evaluation first")
        evaluate(model, cfg, output)
        if read(output / "evaluation.json")["identities"] != baseline["identities"]:
            raise ValueError("Epoch replay differs from B00 benchmark samples")
    elif kind == "fixed":
        from e1201_external import fixed_update
        baseline = completed(args.out, f"epoch/B00/{epoch}")
        if baseline is None or read(baseline / "checkpoint.json")["checkpoint_sha256"] != record["checkpoint_sha256"]:
            raise ValueError("Complete matching native B00 epoch replay first")
        assets = args.bases
        meta = read(assets / "complete.json")
        if (meta.get("e1205_input_identity") != record["e1205_input_identity"] or
            meta["manifest"] != file_digest(run / "inputs/ALL/manifest.json")):
            raise ValueError("Fixed intervention bases do not match manifest")
        fixed_update(load_verified(cfg, record), cfg, manifest, assets, baseline, output)
    else:
        from e1201_capabilities import adaptation, representation
        from e1201_evidence import evidence_probe, spatial
        ref = reference_folder(record)
        if kind == "representation":
            representation(run, fold, cfg, record, ref, output)
            cross_method(run, fold, ref, output)
        elif kind == "adaptation":
            from e1201_protocol import validation_input_identity
            if validation_input_identity(Path(cfg["dataset_json_folder"]), Path(cfg["rgb_root_override"])) != read(run/"inputs.json")["ff_val_rgb"]:
                raise ValueError("FF++ few-shot support RGB changed")
            adaptation(run, fold, cfg, record, ref, output)
        else:
            {"spatial": spatial, "evidence_probe": evidence_probe}[kind](
                run, fold, cfg, load_verified(cfg, record), ref, output)
        rows = read(output/"comparison.json")
        for row in rows:
            row.update(probe_seed=row["seed"], backbone_seed=record["seed"], selection_protocol=CDF_PROTOCOL,
                       checkpoint_sha256=record["checkpoint_sha256"])
        atomic_json(output/"comparison.json",rows)


def products(name, folder):
    kind = name.split("/")[0]
    if kind == "epoch":
        return [folder / "evaluation.json", *(folder / ds / f"{k}.npz" for ds in TEST_DS for k in ("frames","videos"))]
    if kind == "fixed":
        from e1201_protocol import FIXED_UPDATES
        return [folder / "fixed_update.json", *(folder / r / ds / f"{k}.npz"
                for r in FIXED_UPDATES for ds in TEST_DS for k in ("frames","videos"))]
    report = folder / "comparison.json"
    rows = read(report)
    if len(rows) < 2:
        raise ValueError("Incomplete capability result")
    extra = [folder / "cross_method.csv"] if kind == "representation" else []
    return [report, *extra, *(folder / r["arm"] / ds / f"{k}.npz" for r in rows
            if r["protocol"] != "native" for ds in r["datasets"] for k in ("frames", "videos"))]


def completed(out, name):
    state = out / name / "state.json"
    if not state.exists():
        return None
    try:
        meta = read(state)
        if meta["status"] != "OK":
            return None
        folder = state.parent / meta["attempt"]
        if len(name.split("/")) == 2 and read(folder/"checkpoint.json")["selection_protocol"] != CDF_PROTOCOL:
            return None
        for path in products(name, folder):
            if not path.is_file() or not path.stat().st_size:
                return None
            if path.suffix == ".npz" and not zipfile.is_zipfile(path):
                return None
            if path.suffix == ".json":
                read(path)
        return folder
    except (OSError, KeyError, TypeError, ValueError, zipfile.BadZipFile):
        return None


def run_task(run, name, args):
    from run_e1119 import lock
    parts = name.split("/")
    fold, arm, epoch = ("ALL",parts[1],int(parts[2])) if len(parts) == 3 else (parts[1],"B00",None)
    args.resolved_record = checked_record(run, fold, arm, epoch, args.cdf_training)
    identity = {"record":args.resolved_record, "cfg":configs(run, args)[1],
                "bases":file_digest(args.bases/"complete.json") if args.bases else None,
                "source":file_digest(__file__)}
    signature = digest(identity)
    root = args.out / name
    root.mkdir(parents=True, exist_ok=True)
    with lock(root):
        prior = completed(args.out, name)
        if prior and read(root / "state.json").get("signature") == signature:
            return
        attempt = datetime.now().strftime("attempt_%Y%m%d_%H%M%S_%f")
        folder = root / attempt
        folder.mkdir()
        state = {"status": "RUNNING", "attempt": attempt, "signature":signature}
        atomic_json(root / "state.json", state)
        try:
            execute(run, name, folder, args)
            if not all(p.is_file() and p.stat().st_size for p in products(name, folder)):
                raise ValueError("Expected output missing or empty")
            state["status"] = "OK"
        except Exception as exc:
            state.update(status="FAILED", reason=str(exc))
            (folder / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
            raise
        finally:
            atomic_json(root / "state.json", state)


def summarize(out):
    states, epoch_rows, capability_rows = {}, [], []
    default_tasks = set(matrix())
    for task in matrix(include_development=True):
        path = out / task / "state.json"
        if task not in default_tasks and not path.exists():
            continue
        try:
            states[task] = read(path)["status"] if path.exists() else "NOT_RUN"
        except (ValueError, KeyError, OSError):
            states[task] = "DAMAGED"
        if states[task] != "OK":
            continue
        folder = completed(out, task)
        if not folder:
            states[task] = "DAMAGED"
            continue
        if task.startswith("epoch/"):
            _, arm, ep = task.split("/")
            for ds, item in read(folder / "evaluation.json")["datasets"].items():
                epoch_rows.append(dict(arm=arm, epoch=int(ep), dataset=ds, video_auc=item["video_auc_fullpath"]))
        elif (folder / "comparison.json").exists():
            for r in read(folder / "comparison.json"):
                capability_rows.append({k:r.get(k) for k in ("fold","protocol","arm","backbone_seed","selection_protocol","checkpoint_sha256","held_out_auc",
                                                              "independent_video_auc_mean_fullpath")})
    if epoch_rows:
        native = {(r["epoch"],r["dataset"],r["arm"]): r["video_auc"] for r in epoch_rows}
        for r in epoch_rows:
            for ref in ("B00", "L8"):
                baseline = native.get((r["epoch"], r["dataset"], ref))
                r["delta_pp_vs_" + ref] = 100*(r["video_auc"]-baseline) if baseline is not None else None
        csv_table(out / "epoch_replay.csv", epoch_rows)
    if capability_rows:
        csv_table(out / "capabilities.csv", capability_rows)
    atomic_json(out / "status.json", states)
    return dict(Counter(states.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("plan","run","status"))
    p.add_argument("--registry","--archive",dest="registry",type=Path,help="current E1205 registry (run)")
    p.add_argument("--bases",type=Path,help="current ALL input basis directory (fixed only)")
    p.add_argument("--out", type=Path, default=BENCH.parents[1]/"result/E1205/replay")
    p.add_argument("--task", choices=matrix(include_development=True))
    p.add_argument("--defer-summary", action="store_true", help="Let the batch coordinator write shared reports")
    p.add_argument("--cdf-training", type=Path, help="current fold/arm training attempt (required for every run)")
    for option in ("clip","rgb","metadata"):
        p.add_argument("--" + option, type=Path)
    args = p.parse_args()
    args.out = args.out.resolve()
    if args.command == "run":
        if not args.registry or not args.task or not args.cdf_training:
            p.error("run requires --registry, --task and --cdf-training")
        if (args.bases is not None) != args.task.startswith("fixed/"):
            p.error("Supply --bases only for fixed/B00/epoch, where it is required")
        run = args.registry.resolve()
        if args.out.is_relative_to(run):
            p.error("--out must be separate from --registry")
    if args.command == "plan":
        print("\n".join(matrix()))
    elif args.command == "status":
        print(summarize(args.out))
    else:
        if not args.task:
            p.error("run needs --task (see plan)")
        run_task(run, args.task, args)
        if not args.defer_summary:
            print(summarize(args.out))


if __name__ == "__main__":
    main()
