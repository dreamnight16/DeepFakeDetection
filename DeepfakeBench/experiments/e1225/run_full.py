"""E1225 training, CDF selection and evaluation. Run from DeepfakeBench."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from filelock import FileLock
from protocol import ARMS, FRAMES, HERE, LEGACY, ROOT, SEED, interaction_pp, requested_arms
from e1201_protocol import FOLDS, FULL, PROTOCOL, read
from g21.io import atomic_json
from run_g25 import TEST_DS
import methods
import prepare


def make_model(config, record, registry):
    from pair_ops import install_shared
    model = registry[config["model_name"]](config)
    if "Dual" in ARMS[record["arm"]].factors:
        from extensions import install_dual
        return install_dual(model)
    return install_shared(model) if ARMS[record["arm"]].shared else model


def train_one(out, fold, arm):
    from suite import eval_complete

    registry = out / "registry"
    if prepare.registry_inputs(registry).get("test_frames") != 32:
        raise ValueError("E1225 requires its own 8/32 input registry")
    args = SimpleNamespace(registry=registry, out=out / "methods", arm=arm,
                           fold=fold, seed=SEED, bases=None, rgb=None, metadata=None, clip=None)
    entry = LEGACY / "method_native.py" if arm == "B00" else HERE / "native1225.py"
    sources = [HERE / name for name in ("protocol.py", "native1225.py", "pair_ops.py")]
    factors = ARMS[arm].factors
    if factors:
        sources.extend([HERE / "extensions.py", HERE / "interventions.py"])
    if ARMS[arm].teacher:
        from teacher import cache_teacher
        base, _, _ = result(out, fold, ARMS[arm].teacher)
        sources.append(cache_teacher(base, fold, ARMS[arm].teacher))
        # Training runs in a child process on this same device.
        import torch
        torch.cuda.empty_cache()
    count = 1050626 if ARMS[arm].shared else 788482
    dest = methods.train(args, entry=entry, extra_sources=sources,
                         trainable_count=count + 1024 * ("Dual" in factors))
    record = read(dest / "training.json")
    for name in ("resolved_train_config", "eval_config"):
        if read(dest / (name + ".json"))["frame_num"] != FRAMES:
            raise ValueError(f"Frame configuration changed: {dest}/{name}")
    evaluation = dest / "eval_cdf"
    if not eval_complete(evaluation, record, "cdf"):
        methods.evaluate(SimpleNamespace(training=dest, selection="cdf"), model_factory=make_model)
    if not eval_complete(evaluation, record, "cdf"):
        raise RuntimeError(f"Incomplete evaluation: {dest}")
    if fold == FULL and arm == "B00" and not (dest / "grid_diagnostics.json").exists():
        from diagnose import diagnose
        diagnose(dest)
    atomic_json(dest.parent / "selected.json", {"attempt": dest.name})


def result(out, fold, arm):
    parent = out / "methods" / fold / arm / f"seed{SEED}"
    dest = parent / read(parent / "selected.json")["attempt"]
    evaluation = dest / "eval_cdf"
    report = read(evaluation / "evaluation.json")
    if fold == FULL:
        score = report["independent_video_auc_mean_fullpath"]
    else:
        score = read(evaluation / "held_out.json")["video_auc"]
    return dest, report, score


def summarize(out, jobs, table=None):
    if table is None:
        table = {}
    for fold, arm in jobs:
        base, ref, baseline = result(out, fold, "B00")
        dest, report, score = result(out, fold, arm)
        if dest != base:
            a, b = (read(d / "training_protocol.json") for d in (base, dest))
            if any(a[k] != b[k] for k in PROTOCOL):
                raise ValueError(f"Training protocol mismatch {dest}")
            for i in range(11):
                name = f"train_input_epoch_{i}.json"
                if read(base / name) != read(dest / name):
                    raise ValueError(f"Different first batch: {dest}/{name}")
            for name, ids in report["identities"].items():
                if ref["identities"][name] != ids:
                    raise ValueError(f"Evaluation rows changed: {dest}/{name}")
        table.setdefault(fold, {})[arm] = {
            "trainable_count": read(dest / "training_protocol.json")["trainable_count"],
            "auc": score, "delta_pp": 100 * (score - baseline), "attempt": str(dest),
            "cdf_frame_auc": read(dest / "best.json")["frame_auc"],
            "datasets": {k: v["video_auc_fullpath"] for k, v in report["datasets"].items()}}
    interactions = {}
    for fold, rows in table.items():
        if "Pair" in rows:
            for row in rows.values():
                row["delta_pair_pp"] = 100 * (row["auc"] - rows["Pair"]["auc"])
            interactions[fold] = interaction_pp(rows)
            if "DualTeacherKD" in rows and "KD" in rows:
                rows["DualTeacherKD"]["delta_kd_pp"] = 100 * (
                    rows["DualTeacherKD"]["auc"] - rows["KD"]["auc"])
        for combined, a, b in (("PairStable", "Pair", "Stable"),
                               ("SharedFeedback", "Shared", "Feedback"),
                               ("SharedPair", "Shared", "Pair"),
                               ("PairFeedback", "Pair", "Feedback")):
            if {combined, a, b} <= rows.keys():
                interactions.setdefault(fold, {})[combined] = (
                    rows[combined]["delta_pp"] - rows[a]["delta_pp"] - rows[b]["delta_pp"])
        triple = ("SharedPairFeedback", "Pair", "Feedback", "Shared")
        doubles = ("SharedPair", "SharedFeedback", "PairFeedback")
        if set(triple + doubles) <= rows.keys():
            interactions.setdefault(fold, {})["SharedPairFeedback"] = (
                sum(rows[k]["delta_pp"] for k in triple) - sum(rows[k]["delta_pp"] for k in doubles))
    held = [f for f in FOLDS if f != FULL]
    means = {arm: sum(table[f][arm]["auc"] for f in held) / len(held)
             for arm in ARMS if all(arm in table.get(f, {}) for f in held)}
    atomic_json(out / "summary.json", {"frame_num": FRAMES, "scores": table,
                "four_fold_video_auc": means, "interaction_pp": interactions})


def run(args, jobs):
    import torch
    out = args.out
    devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    count = torch.cuda.device_count()
    ids = devices.split(",") if devices else list(map(str, range(count)))
    if not count or len(ids) != count or len(set(ids)) != count:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to distinct available GPU IDs")
    ids = ids[:2]
    for name in TEST_DS:
        if not (args.metadata / (name + ".json")).is_file():
            raise FileNotFoundError(args.metadata / (name + ".json"))
    prepare.initialize(out / "registry", args.rgb, args.metadata, args.clip, test_frames=32)
    from threading import Lock
    lock = Lock()
    table = {}

    def worker(gpu, batch):
        for fold, arm in batch:
            print(f"GPU {gpu}: {fold}/{arm}", flush=True)
            subprocess.run([sys.executable, str(HERE / "run_full.py"), "--out", str(out),
                            "--worker", fold, arm], cwd=ROOT, check=True,
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu})
            with lock:
                summarize(out, [(fold, arm)], table)

    # Keep all arms of each fold on one device. Baseline always comes first.
    folds = list(dict.fromkeys(f for f, _ in jobs))
    with ThreadPoolExecutor(len(ids)) as pool:
        futures = []
        for i, gpu in enumerate(ids):
            batch = [(f, a) for f, a in jobs if f in folds[i::len(ids)]]
            futures.append(pool.submit(worker, gpu, batch))
        for future in futures:
            future.result()



def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "experiment_results/E1225/seed1024")
    cli.add_argument("--rgb", type=Path, default=Path("/mnt/data2/effort/data"))
    cli.add_argument("--metadata", type=Path, default=ROOT / "preprocessing/dataset_json")
    cli.add_argument("--clip", type=Path, default=ROOT / "training/models--openai--clip-vit-large-patch14")
    cli.add_argument("--arms", nargs="+", choices=ARMS)
    cli.add_argument("--folds", nargs="+", choices=FOLDS, default=[FULL, *FOLDS[:-1]])
    cli.add_argument("--plan", action="store_true")
    cli.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = cli.parse_args()
    args.out = args.out.resolve()
    if args.worker:
        return train_one(args.out, *args.worker)
    arms = requested_arms(args.arms)
    jobs = [(f, a) for f in dict.fromkeys(args.folds) for a in arms]
    plan = {"jobs": jobs, "seed": SEED, "frame_num": FRAMES,
            "arms": {name: asdict(ARMS[name]) for name in arms}}
    if args.plan:
        print(json.dumps(plan))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.out / "full.lock"), timeout=0):
        status = args.out / "full_status.json"
        atomic_json(status, {"status": "RUNNING", **plan})
        try:
            run(args, jobs)
        except BaseException as exc:
            atomic_json(status, {"status": "FAILED", "error": str(exc), **plan})
            raise
        atomic_json(status, {"status": "COMPLETE", **plan})


if __name__ == "__main__":
    main()
