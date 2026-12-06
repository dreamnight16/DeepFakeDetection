"""E1205 archive inventory, common-epoch replay and recovery of E1201 capability jobs."""
import argparse
import csv
from collections import Counter
from datetime import datetime
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace
import zipfile

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]
sys.path[:0] = [str(HERE.parent), str(BENCH / "training")]
from e1201_protocol import active, fold_manifest, model_task, read
from g21.io import atomic_json, digest, file_digest
from run_g25 import TEST_DS, TRAIN_DS, VAL_DS
from methods import SELECTION_PROTOCOL as CDF_PROTOCOL, cdf_record, selected_cdf

SPEC = read(HERE / "protocol.json")


def local(run, recorded):
    # Recover the exact attempt from the queue, including archives moved between hosts.
    parts = str(recorded).replace(chr(92), "/").split("/")
    if parts.count(run.name) != 1:
        raise ValueError(f"Unknown archived path {recorded}")
    suffix = parts[parts.index(run.name) + 1:]
    if not suffix or ".." in suffix:
        raise ValueError(f"Invalid archive member {recorded}")
    return run.joinpath(*suffix)


def job(run, key):
    row = read(run / "queue.json")[key]
    if row["status"] != "OK":
        raise ValueError(f"Archived job {key} has status {row['status']}")
    return local(run, row["folder"])



def cdf_source(run, fold, attempt=None, arm="B00"):
    """Resolve an actual CDF-selected checkpoint, without reading any alternate selection."""
    manifest = run / "inputs" / fold / "manifest.json"
    if attempt is None and fold != "ALL":
        raise ValueError(f"{fold}: E1201 did not select on CDF-v2. Supply --cdf-training with a completed E1205 B00 attempt.")
    if attempt is None:
        folder = job(run, model_task("train", fold, arm))
        record = read(folder / "training.json")
        selection = cdf_record(record)
        cfg_file = folder / "train_config.json"
        if (record["seed"] != 1024 or tuple(record["methods"]) != tuple(active(fold))
                or file_digest(cfg_file) != record["config_sha256"]):
            raise ValueError("Historical training record/config mismatch")
        path = local(run, selection["checkpoint"])
        ref = job(run, model_task("eval", fold, arm))
    else:
        folder = Path(attempt).resolve()
        record = read(folder / "training.json")
        if read(folder/"task.json")["status"] != "OK":
            raise ValueError("Expected a completed E1205 training record")
        selection = selected_cdf(record)
        cfg_file = folder / "resolved_train_config.json"
        # Bind a relocated checkpoint to its exact native_logs member in this attempt.
        parts = selection["checkpoint"].replace(chr(92), "/").split("/")
        if parts.count("native_logs") != 1 or ".." in parts:
            raise ValueError("Unexpected native CDF checkpoint member")
        path = folder.joinpath(*parts[parts.index("native_logs"):])
        ref = folder / "eval_cdf"
    cfg = read(cfg_file)
    if ((record["arm"],record["fold"]) != (arm,fold) or cfg["e1201_fold"] != fold or
            cfg["e1201_selection"] != VAL_DS or cfg["manualSeed"] != record["seed"] or
            cfg["e1201_manifest_sha256"] != file_digest(manifest) or
            (attempt is not None and cfg.get("e1205_selection_protocol") != CDF_PROTOCOL)):
        raise ValueError("Checkpoint selection, seed, model or fold mismatch")
    return {**{k:selection[k] for k in ("checkpoint_sha256","epoch","iteration","step","selection_dataset","frame_auc")},
            "selection_protocol":CDF_PROTOCOL, "point":"cdf_best", "checkpoint":str(path), "seed":record["seed"],
            "fold":fold, "arm":arm, "training_dir":str(folder), "reference_dir":str(ref),
            "historical":attempt is None}


def cdf_reference_meta(record):
    folder = Path(record["reference_dir"])
    if not (folder/"evaluation.json").exists() and not record["historical"]:
        return None
    provenance = read(folder / "checkpoint.json")
    key = "sha256" if record["historical"] else "checkpoint_sha256"
    if provenance[key] != record["checkpoint_sha256"]:
        raise ValueError("CDF reference belongs to a different checkpoint")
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


def inventory(run, dest):
    jobs = read(run / "queue.json")
    files, checkpoints, selected = [], [], []
    excluded_loo = 0
    for key, request in jobs.items():
        if not key.startswith("eval:") or request["status"] != "OK":
            continue
        _, tag, seed = key.split(":")
        if "--" in tag:
            excluded_loo += 1
            continue
        selected_record = cdf_source(run, "ALL", arm=tag)
        cdf_reference_meta(selected_record)
        folder = local(run, request["folder"])
        for name in TEST_DS:
            files.append(dict(model=tag, seed=seed, dataset=name, selection_protocol=CDF_PROTOCOL, **{
                level: checkpoint_state(folder / name / f"{level}.npz") for level in ("frames", "videos")}))
    for arm in SPEC["trajectory_arms"]:
        folder = job(run, model_task("train", "ALL", arm))
        rec = cdf_source(run,"ALL",arm=arm)
        ckpt = Path(rec["checkpoint"])
        checkpoints.append(dict(arm=arm, point="cdf_best", epoch=rec["epoch"], state=checkpoint_state(ckpt),
                                bytes=ckpt.stat().st_size if ckpt.is_file() else 0,
                                sha_matches=ckpt.is_file() and file_digest(ckpt) == rec["checkpoint_sha256"]))
        for ds, metric in cdf_reference_meta(rec)["datasets"].items():
            selected.append(dict(arm=arm, selection=CDF_PROTOCOL, epoch=rec["epoch"], step=rec["step"],
                                 dataset=ds, video_auc=metric["video_auc_fullpath"]))
        for epoch in SPEC["epochs"]:
            path = folder / f"epoch_{epoch}.pth"
            checkpoints.append(dict(arm=arm, point="epoch_end", epoch=epoch, state=checkpoint_state(path),
                                    bytes=path.stat().st_size if path.is_file() else 0, sha_matches=None))
    csv_table(dest / "prediction_inventory.csv", files)
    csv_table(dest / "checkpoint_inventory.csv", checkpoints)
    csv_table(dest / "selection.csv", selected)
    settings = read(run / "settings.json")
    report = {"archive": str(run), "selection_protocol":CDF_PROTOCOL, "excluded_non_cdf_loo_jobs":excluded_loo, "queue": dict(Counter(j["status"] for j in jobs.values())),
              "main_status": read(run / "completion.json")["status"],
              "study_status": read(run / "e1201_completion.json")["status"],
              "df40": settings["df40_manifest"], "selop": settings["selop_exports"],
              "predictions": {k: dict(Counter(r[k] for r in files)) for k in ("videos", "frames")},
              "empty_video_with_frame_zip": sum(r["videos"] == "empty" and
                 r["frames"] == "zip_directory_present" for r in files),
              "full_epoch_checkpoints": dict(Counter(r["state"] for r in checkpoints if r["point"] == "epoch_end"))}
    atomic_json(dest / "inventory.json", report)
    return report


def recover(run, dest):
    """Reconstruct missing video aggregates only from a verified, complete frame export."""
    from run_e1001 import save_npz
    restored = []
    for key, request in read(run / "queue.json").items():
        if request["status"] != "OK" or not key.startswith("eval:") or "--" in key.split(":")[1]:
            continue
        selected_record = cdf_source(run, "ALL", arm=key.split(":")[1])
        meta = cdf_reference_meta(selected_record)
        folder = local(run, request["folder"])
        for name in TEST_DS:
            source = folder / name
            if checkpoint_state(source / "videos.npz") == "zip_directory_present":
                continue
            if checkpoint_state(source / "frames.npz") != "zip_directory_present":
                continue
            _, videos = valid_reference(folder, name, meta)
            target = dest / "recovered" / key.split(":")[1] / name
            target.mkdir(parents=True, exist_ok=True)
            save_npz(target / "videos.npz", videos)
            restored.append({"job": key, "dataset": name, "video_count": len(videos["label"]),
                             "video_auc": meta["datasets"][name]["video_auc_fullpath"],
                             "source_sha256": file_digest(source / "frames.npz"),
                             "recovered_sha256": file_digest(target / "videos.npz")})
    atomic_json(dest / "recovered.json", restored)
    return restored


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


def preflight(run, args):
    from run_e1119 import input_identity
    train, evaluation = configs(run, args)
    raw = SimpleNamespace(clip_pretrained_path=evaluation["clip_pretrained_path"],
                          rgb_root=evaluation["rgb_root_override"],
                          dataset_json_folder=Path(evaluation["dataset_json_folder"]))
    original = read(run / "inputs.json")
    actual = input_identity(raw, train, evaluation)
    if actual["input_identity"] != original["input_identity"]:
        raise ValueError("RGB, metadata or CLIP fingerprint differs from E1201")
    return {"archive": str(run), "config": digest(evaluation), "input_identity": actual["input_identity"]}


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


def reference(run, fold, cfg, record, folder):
    """Rebuild from matching frames, or re-export the exact checkpoint if either level is damaged."""
    from e1201_eval import evaluate, load_rows, same_rows
    from run_e1001 import save_npz
    from run_e1201 import load_verified
    import numpy as np
    from e1119_eval import means
    base = Path(record["reference_dir"])
    expected = cdf_reference_meta(record) or {"datasets": {}, "identities": {}}
    native_ids = read(job(run, model_task("eval","ALL","B00"))/"evaluation.json")["identities"]
    metrics, identities = {}, {}
    model = None
    for name in TEST_DS:
        out = folder / name
        out.mkdir(parents=True, exist_ok=True)
        if name in expected["datasets"] and checkpoint_state(base / name / "frames.npz") == "zip_directory_present":
            frames, videos = valid_reference(base, name, expected)
            if checkpoint_state(base / name / "videos.npz") == "zip_directory_present":
                stored = load_rows(base / name / "videos.npz")
                same_rows(stored, videos, ("video_id", "frame_count", "label"))
                np.testing.assert_allclose(stored["prob_fake"], videos["prob_fake"], atol=1e-8)
            save_npz(out / "frames.npz", frames)
            save_npz(out / "videos.npz", videos)
        else:
            model = model if model is not None else load_verified(cfg, record)
            evaluate(model, cfg, folder, [name])
            current = read(folder / "evaluation.json")
            if name not in expected["datasets"]:
                expected["datasets"][name] = current["datasets"][name]
                expected["identities"][name] = current["identities"][name]
            valid_reference(folder, name, expected)
        if native_ids[name] != expected["identities"][name]:
            raise ValueError(f"Unexpected evaluation rows for {name}")
        metrics[name], identities[name] = expected["datasets"][name], expected["identities"][name]
        atomic_json(out / "metrics.json", metrics[name])
    atomic_json(folder / "evaluation.json", {"status":"OK", "datasets":metrics, "identities":identities,
                "selection_protocol":CDF_PROTOCOL, "checkpoint_sha256":record["checkpoint_sha256"], **means(metrics)})
    return folder


def shared_reference(run, fold, cfg, record, out):
    from run_e1119 import lock
    key = digest([CDF_PROTOCOL, record["checkpoint_sha256"], cfg, cdf_reference_meta(record), fold])
    folder = out / "references" / fold / key
    folder.mkdir(parents=True, exist_ok=True)
    with lock(folder):
        done = folder / "checksums.json"
        if done.is_file():
            hashes = read(done)
            if hashes and all((folder/p).is_file() and file_digest(folder/p) == sha for p,sha in hashes.items()):
                return folder
        reference(run, fold, cfg, record, folder)
        artifacts = [folder/"evaluation.json", *(folder/d/f for d in TEST_DS for f in ("frames.npz","videos.npz","metrics.json"))]
        atomic_json(done, {p.relative_to(folder).as_posix():file_digest(p) for p in artifacts})
    return folder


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
    if epoch is None:
        record = cdf_source(run, fold, attempt, arm)
        path = Path(record["checkpoint"])
        if checkpoint_state(path) != "zip_directory_present" or file_digest(path) != record["checkpoint_sha256"]:
            raise ValueError(f"Missing, damaged or changed CDF-best checkpoint: {path}")
        return record
    if attempt is not None:
        raise ValueError("--cdf-training is for selected-checkpoint capability jobs")
    folder = job(run, model_task("train", fold, arm))
    rec = read(folder / "training.json")
    if (rec["fold"], rec["arm"], rec["seed"], tuple(rec["methods"])) != (fold, arm, 1024, tuple(active(fold))):
        raise ValueError("Mismatched historical training record")
    if file_digest(folder / "train_config.json") != rec["config_sha256"]:
        raise ValueError("Training config digest mismatch")
    path = folder / f"epoch_{epoch}.pth"
    if checkpoint_state(path) != "zip_directory_present":
        raise ValueError(f"Missing or truncated PyTorch checkpoint {path}")
    sha = file_digest(path)
    return {"fold":fold,"arm":arm,"seed":rec["seed"],"epoch":epoch,"checkpoint":str(path),
            "checkpoint_sha256":sha,"point":f"epoch_end_{epoch}", "selection_protocol":"fixed_epoch_diagnostic"}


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
    record = checked_record(run, fold, arm, epoch, args.cdf_training)
    atomic_json(output / "checkpoint.json", record)
    if kind == "epoch":
        model = load_verified(cfg, record)
        baseline = read(job(run, model_task("eval", "ALL", "B00")) / "evaluation.json")
        evaluate(model, cfg, output)
        if read(output / "evaluation.json")["identities"] != baseline["identities"]:
            raise ValueError("Epoch replay differs from B00 benchmark samples")
    elif kind == "fixed":
        from e1201_external import fixed_update
        baseline = completed(args.out, f"epoch/B00/{epoch}")
        if baseline is None or read(baseline / "checkpoint.json")["checkpoint_sha256"] != record["checkpoint_sha256"]:
            raise ValueError("Complete matching native B00 epoch replay first")
        assets = job(run, "asset:ALL")
        if read(assets / "complete.json")["manifest"] != file_digest(run / "inputs/ALL/manifest.json"):
            raise ValueError("Fixed intervention bases do not match manifest")
        fixed_update(load_verified(cfg, record), cfg, manifest, assets, baseline, output)
    else:
        from e1201_capabilities import adaptation, representation
        from e1201_evidence import evidence_probe, spatial
        ref = shared_reference(run, fold, cfg, record, args.out)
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
    cfg = configs(run, args)[1]
    gate = read(args.out / "preflight.json")
    if gate != {"archive": str(run), "config": digest(cfg), "input_identity": read(run/"inputs.json")["input_identity"]}:
        raise ValueError("Run preflight with this archive and path configuration")
    root = args.out / name
    root.mkdir(parents=True, exist_ok=True)
    with lock(root):
        prior = completed(args.out, name)
        if prior:
            if len(name.split("/")) == 3 and args.cdf_training is None:
                return
            if len(name.split("/")) == 2:
                current = cdf_source(run, name.split("/")[1], args.cdf_training)
                if current["checkpoint_sha256"] == read(prior/"checkpoint.json")["checkpoint_sha256"]:
                    return
        attempt = datetime.now().strftime("attempt_%Y%m%d_%H%M%S_%f")
        folder = root / attempt
        folder.mkdir()
        state = {"status": "RUNNING", "attempt": attempt}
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
    p.add_argument("command", choices=("inventory","recover","plan","preflight","run","status"))
    p.add_argument("--archive", type=Path, default=BENCH.parents[1]/"result/E1201"/SPEC["archive_id"])
    p.add_argument("--out", type=Path, default=BENCH.parents[1]/"result/E1205/replay")
    p.add_argument("--task", choices=matrix(include_development=True))
    p.add_argument("--cdf-training", type=Path, help="CDF-only E1205 B00 attempt; required for selected-checkpoint LOO capability jobs")
    for option in ("clip","rgb","metadata"):
        p.add_argument("--" + option, type=Path)
    args = p.parse_args()
    run, args.out = args.archive.resolve(), args.out.resolve()
    if run.name != SPEC["archive_id"] or args.out.is_relative_to(run) or args.out == run.parent:
        p.error("Specify the registered E1201 batch and a separate E1205 output directory")
    if args.command == "plan":
        print("\n".join(matrix()))
    elif args.command == "inventory":
        print(inventory(run, args.out))
    elif args.command == "recover":
        print(recover(run, args.out))
    elif args.command == "status":
        print(summarize(args.out))
    elif args.command == "preflight":
        atomic_json(args.out/"preflight.json", preflight(run, args))
    else:
        if not args.task:
            p.error("run needs --task (see plan)")
        run_task(run, args.task, args)
        print(summarize(args.out))


if __name__ == "__main__":
    main()
