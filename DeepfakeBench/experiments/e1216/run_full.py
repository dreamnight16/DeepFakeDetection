"""E1216 full FF++ / E1205 experiment entry. Run from DeepfakeBench."""

# ruff: noqa: E402
from pathlib import Path
import argparse
import sys
import os
import traceback
import subprocess
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import numpy as np
from filelock import FileLock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [
    str(HERE),
    str(HERE.parent),
    str(ROOT / "training"),
    str(HERE.parent / "e1205"),
]
from e1201_protocol import FULL, FAMILIES, METHODS, TRAIN_DS, SEED, read
from run_g25 import CROSS_DS, VAL_DS
from g21.io import atomic_json, digest, file_digest
from dynamics import write_csv, read_npz
from archive import archive, attempt

SPLITS = {
    FULL: (METHODS, METHODS),
    **{m: (tuple(k for k in METHODS if k != m), (m,)) for m in METHODS},
    "train_swap": (FAMILIES["swap"], FAMILIES["reenactment"]),
    "train_reenactment": (FAMILIES["reenactment"], FAMILIES["swap"]),
}


def register(args, provenance, rows):
    reg = read(args.previous / "registry/inputs.json")
    files = {
        args.metadata / (ds + ".json"): sha
        for ds, sha in reg["dataset_json_sha256"].items()
    }
    files.update({args.clip / k: v for k, v in reg["clip_sha256"].items()})
    for p, v in files.items():
        if file_digest(p) != v:
            raise ValueError(f"changed E1205 input: {p}")

    def signature(path):
        s = path.stat()
        return (s.st_size, s.st_mtime_ns)

    history = None
    if args.history:
        import csv

        with args.history.open(encoding="utf-8-sig") as f:
            history = [
                file_digest(args.history),
                [
                    [
                        file_digest(args.history.parent / r[k])
                        for k in ("after", "before", "sham")
                    ]
                    for r in csv.DictReader(f)
                ],
            ]
    record = dict(
        source=provenance,
        identity=reg["input_identity"],
        code={p.name: file_digest(p) for p in HERE.glob("*.py")},
        rgb=str(args.rgb),
        index=digest(rows),
        seed=args.seed,
        history=history,
        files=digest([signature(args.rgb / r["path"]) for r in rows]),
        batch_size=args.batch_size,
        early={
            f: file_digest(args.previous / "early" / f / "frames.csv")
            for f in (*METHODS, FULL)
        },
    )

    def compatible(path):
        old = read(path)
        # These releases share observation, training and scoring code. Only
        # allow the known runner changes, never ignore other file hashes.
        if old["code"]["run_full.py"] in {
            "d09c95fb3e31ab0d0c6af74ddf4322d4b54179261e2e69adc1bbebff551ba4cd",
            "d25080bf941547fff9a12918e0bcd480d7490926f344d2e102000834e20befd8",
        }:
            old["code"]["run_full.py"] = record["code"]["run_full.py"]
        return digest(old) == digest(record)

    if args.resume_folds and not compatible(args.original / "inputs.json"):
        raise ValueError("Registered E1216 inputs or training code changed")
    path = args.out / "inputs.json"
    if path.exists() and not (
        compatible(path) if args.resume_folds else digest(read(path)) == digest(record)
    ):
        raise ValueError("input or code changed; use another --out")
    atomic_json(path, record)
    atomic_json(
        args.out / "full_matrix.json",
        dict(
            splits={k: SPLITS[k] for k in args.selected},
            stages=args.stage,
            seed=args.seed,
            selection="frozen: fixed epoch 10; paired LoRA: best CDF-v2 frame AUC, epoch 0-10",
            history="observed + proxy" if args.history else "proxy only",
        ),
    )


def check_native(fold, ref, result, max_abs):
    dv = abs(result["video_auc"] - ref["video_auc"])
    df = abs(result["frame_auc"] - ref["frame_auc"])
    if not np.isfinite([dv, df, max_abs]).all() or max(dv, df) > 1e-3 or max_abs > 0.02:
        raise ValueError(
            f"{fold} B00 mismatch: video={dv}, frame={df}, max_abs={max_abs}"
        )
    if max(dv, df) > 1e-4:
        print(
            f"WARNING {fold} B00 drift: video={dv}, frame={df}, max_abs={max_abs}",
            flush=True,
        )


def verify_replay(args, fold, cfg, model, rows, rgb, b00, dest):
    """Audit using the original E1205 batches. Keep E1216 probe inputs unchanged."""
    from archive import stats
    from e1201_capabilities import source_loader
    from run_e1001 import export_scores
    from scipy.special import expit

    rec = attempt(args.previous, fold)
    native = read(Path(rec["training_dir"]) / "eval_config.json")
    config = {**cfg, "test_batchSize": native["test_batchSize"]}
    with np.load(Path(rec["reference_dir"]) / TRAIN_DS / "frames.npz") as data:
        paths = data["path"].tolist()
        labels = data["labels"]
        expected = data["cls_prob"]
    test = {r["path"]: i for i, r in enumerate(rows) if r["split"] == "test"}
    if len(paths) != len(test) or set(paths) != set(test):
        raise ValueError("E1205 and E1216 FF++ test paths differ")
    ids = np.array([test[path] for path in paths])
    records = [rows[i] for i in ids]
    if not np.array_equal(labels, [r["method"] != "FF-real" for r in records]):
        raise ValueError("E1205 and E1216 FF++ labels differ")

    def checked_batches():
        for batch in source_loader(config, records):
            x = batch["image"]
            raw = x.permute(0, 2, 3, 1) * x.new_tensor(config["std"]) + x.new_tensor(
                config["mean"]
            )
            pixels = (255 * raw).round().clamp(0, 255).byte().numpy()
            if not np.array_equal(pixels, rgb[[test[path] for path in batch["path"]]]):
                raise ValueError("E1216 cached RGB differs from E1205 loader")
            yield batch

    frames = export_scores(model, checked_batches(), auxiliary_enabled=False)
    if frames["path"].tolist() != paths or not np.array_equal(frames["labels"], labels):
        raise ValueError("E1205 replay row mismatch")
    mask = np.array([r["method"] in ("FF-real", *SPLITS[fold][1]) for r in records])
    videos = np.array([str(Path(p).parent) for p in paths])[mask]

    def metrics(values):
        return stats(labels[mask], values[mask], videos)

    actual = frames["cls_prob"]
    cached = expit(b00[ids])
    ref = metrics(expected)
    observed = metrics(actual)
    delta = float(np.max(np.abs(expected - actual)))
    drift = float(np.max(np.abs(expected[mask] - cached[mask])))
    cache_metrics = metrics(cached)
    atomic_json(
        dest / "native_check.json",
        dict(
            reference=ref,
            observed=observed,
            max_abs=delta,
            cached=cache_metrics,
            cached_max_abs=drift,
            rgb_verified=len(paths),
            native_batch_size=config["test_batchSize"],
        ),
    )
    check_native(fold, ref, observed, delta)
    # Cache and native layout can differ. Limit aggregate drift as these
    # cached logits also feed the reference regressors.
    gap = max(abs(cache_metrics[k] - ref[k]) for k in ("frame_auc", "video_auc"))
    if gap > 1e-3:
        raise ValueError(f"{fold} E1216 cache AUC mismatch: {gap}")
    if drift > 0.02 or gap > 1e-4:
        print(
            f"{fold}: cached B00 differs from native replay; see native_check.json",
            flush=True,
        )


def work(args, fold):
    from observations import index_rows, baseline
    from study import Study, evaluate, b00_scores, external
    from interventions import grid, degradation, early, order, evidence
    import training_arms
    from run_e1021 import seed_everything

    seed_everything(args.seed)
    dest = args.out / fold
    dest.mkdir(exist_ok=True)

    def progress(stage):
        print(f"{fold}: {stage}", flush=True)
        atomic_json(dest / "status.json", dict(stage=stage))

    progress("inputs")
    shared = args.original / "source"
    rows = index_rows(args)
    pairs = [p for p in read(shared / "registered.json") if p["accepted"]]
    rgb = np.load(shared / "rgb.npy", mmap_mode="c")
    cfg, model = baseline(args, fold if fold in METHODS else FULL)
    study = Study(args, rows, pairs, rgb, *SPLITS[fold], dest, args.seed)
    if args.stage in ("all", "study") and not (dest / "frozen.json").exists():
        b00 = None
        if not fold.startswith("train_"):
            progress("native B00 replay")
            b00 = b00_scores(args, cfg, model, rgb)
            verify_replay(args, fold, cfg, model, rows, rgb, b00, dest)
        progress("frozen")
        base, aligned, normal, edited, paired_fake = [
            read_npz(shared / (k + ".npz"))
            for k in ("original", "aligned", "normal", "edited", "paired_fake")
        ]
        study.learn(base, aligned, normal, edited, paired_fake, b00)
        del paired_fake
        evidence(study, edited, aligned, normal)
        if b00 is not None:
            early(args, fold, study, base)
            progress("curve and interference")
            grid(args, cfg, model, study, rgb)
        if fold == FULL:
            progress("matched degradation and order")
            degradation(args, cfg, model, study, rgb)
            order(args, cfg, model, study, rgb)
        results = []
        for phase in ["val", "test"]:
            methods = SPLITS[fold][0 if phase == "val" else 1]
            idx = np.array(
                [
                    i
                    for i, r in enumerate(rows)
                    if r["split"] == phase and r["method"] in ("FF-real", *methods)
                ]
            )
            scores = study.predict(
                {k: v[idx] for k, v in base.items()}, None if b00 is None else b00[idx]
            )
            paths = [rows[i]["path"] for i in idx]
            labels = np.array([rows[i]["method"] != "FF-real" for i in idx], int)
            results += evaluate(
                dest, TRAIN_DS if phase == "test" else "FF_val", labels, paths, scores
            )
        if fold == FULL:
            for ds in CROSS_DS:
                progress(ds)
                if (dest / (ds + ".json")).exists():
                    results += read(dest / (ds + ".json"))
                else:
                    metrics = external(args, cfg, model, study, ds)
                    atomic_json(dest / (ds + ".json"), metrics)
                    results += metrics
        atomic_json(dest / "frozen.json", results)
        del base, aligned, normal, edited
    del model
    if args.stage in ("all", "lora"):
        for arm in training_arms.ARMS:
            folder = dest / "lora" / arm
            if (folder / "complete.json").exists():
                continue
            progress(arm)
            training_arms.run_arm(args, cfg, fold, study, rgb, arm, folder)
    progress("complete")


def report(args):
    rows = []
    groups = defaultdict(list)
    for fold in SPLITS:
        folder = (args.out if fold in args.selected else args.original) / fold
        files = [folder / "frozen.json", *sorted(folder.glob("lora/*/complete.json"))]
        for file in files:
            if not file.exists():
                continue
            for r in read(file):
                rows.append(dict(fold=fold, **r))
                if fold == FULL and r["dataset"] in CROSS_DS and r["dataset"] != VAL_DS:
                    groups[r["arm"], "six"].append(r["video_auc"])
                if fold in METHODS and r["dataset"] == TRAIN_DS:
                    groups[r["arm"], "loo"].append(r["video_auc"])
    write_csv(args.out / "scores.csv", rows)
    html = [
        "<!doctype html><meta charset=utf-8><title>E1216</title><style>body{max-width:960px;margin:40px auto;font:16px system-ui}td,th{padding:6px 20px;border-bottom:1px solid #ccc;text-align:right}</style>",
        "<h1>E1216 · 无参考检测</h1><p>视频 AUC，按库或留出方法等权。CDF-v2 单列。velocity 和 reverse 使用无参考诊断分数。</p>",
        '<a href="scores.csv">全部分数</a> · <a href="archive/references.csv">有参照复算</a> · <a href="source/pair_audit.csv">配对审计</a>',
        "<table><tr><th>方法</th><th>独立六库</th><th>四折留一</th></tr>",
    ]
    summary = []
    for arm in sorted({k[0] for k in groups}):
        values = []
        for name, count in [("six", 6), ("loo", 4)]:
            v = groups[arm, name]
            values.append(f"{np.mean(v) * 100:.3f}" if len(v) == count else "—")
        html.append(f"<tr><td>{arm}</td><td>{values[0]}</td><td>{values[1]}</td></tr>")
        summary.append(dict(arm=arm, six_percent=values[0], loo_percent=values[1]))
    write_csv(args.out / "summary.csv", summary)
    html.append("</table><h2>机制与干预</h2>")
    if args.resume_folds:
        html = [line.replace('href="source/', 'href="../source/') for line in html]
    prefix = "../" if FULL not in args.selected else ""
    for file in sorted((args.out / prefix / FULL).glob("*")):
        if file.name in (
            "grid.csv",
            "mechanism.json",
            "degradation.csv",
            "early.csv",
            "trusted.csv",
            "order_proxy.csv",
            "order_observed.csv",
        ):
            html.append(f'<p><a href="{prefix}ALL/{file.name}">{file.name}</a></p>')
    (args.out / "index.html").write_text("\n".join(html), encoding="utf8")


def gpu_ids():
    import torch

    n = torch.cuda.device_count()
    setting = os.environ.get("CUDA_VISIBLE_DEVICES")
    ids = setting.split(",") if setting else [str(i) for i in range(min(2, n))]
    if not n or len(ids) > n or len(set(ids)) != len(ids):
        raise ValueError("Check CUDA_VISIBLE_DEVICES")
    return ids[: len(SPLITS)]


def dispatch(args, devices):
    def worker(i):
        failures = {}
        for fold in args.selected[i :: len(devices)]:
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": devices[i]}
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    *sys.argv[1:],
                    "--worker",
                    fold,
                ],
                env=env,
                check=False,
            )

            if proc.returncode:
                failures[fold] = proc.returncode
                print(
                    f"{fold}: FAILED (exit {proc.returncode}); continuing independent folds",
                    flush=True,
                )
        return failures

    with ThreadPoolExecutor(len(devices)) as pool:
        return {
            k: v
            for errors in pool.map(worker, range(len(devices)))
            for k, v in errors.items()
        }


def execute(args):
    status = args.out / "full_status.json"

    def record(stage, **extra):
        atomic_json(status, dict(status=stage, request=args.stage, **extra))

    record("ARCHIVE")
    out = args.out / "archive"
    out.mkdir(exist_ok=True)
    provenance = archive(args.previous, out)
    atomic_json(out / "provenance.json", provenance)
    if args.stage == "archive":
        record("ARCHIVE_COMPLETE")
        return
    from observations import index_rows, baseline, prepare

    if args.stage != "lora":
        for fold in (*METHODS, FULL):
            rec = attempt(args.previous, fold)
            if file_digest(rec["checkpoint"]) != rec["checkpoint_sha256"]:
                raise ValueError(
                    f"Invalid E1205 {fold} checkpoint: {rec['checkpoint']}"
                )
    rows = index_rows(args)
    register(args, provenance, rows)
    from run_e1119 import input_identity
    from types import SimpleNamespace

    src = args.previous / "registry/baseline/1024"

    def config(phase):
        return dict(
            read(src / (phase + ".json")),
            rgb_root_override=str(args.rgb),
            dataset_json_folder=str(args.metadata),
            clip_pretrained_path=str(args.clip),
        )

    fp = input_identity(
        SimpleNamespace(
            rgb_root=args.rgb,
            dataset_json_folder=args.metadata,
            clip_pretrained_path=args.clip,
        ),
        config("train"),
        config("eval"),
    )
    if (
        fp["input_identity"]
        != read(args.previous / "registry/inputs.json")["input_identity"]
    ):
        raise ValueError("Native RGB, CLIP or index differs from E1205")
    devices = gpu_ids()
    record("REGISTER_AND_ENCODE")

    def encode():
        cfg, model = baseline(args, FULL)
        prepare(args, rows, model, cfg)

    if not args.resume_folds:
        encode()
    import torch

    torch.cuda.empty_cache()
    record("RUNNING", devices=devices)

    failures = dispatch(args, devices)
    if failures:
        record("INCOMPLETE", failed=failures, selected=args.selected)
        print(f"Failed folds: {failures}", flush=True)
        raise SystemExit(1)
    report(args)
    record(
        "RESUME_COMPLETE" if args.resume_folds else "COMPLETE",
        report="index.html",
        observed_history=bool(args.history),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--previous", type=Path, default=ROOT / "experiment_results/E1205/seed1024"
    )
    parser.add_argument("--rgb", type=Path, default=Path("/mnt/data2/effort/data"))
    parser.add_argument(
        "--metadata", type=Path, default=ROOT / "preprocessing/dataset_json"
    )
    parser.add_argument(
        "--clip",
        type=Path,
        default=ROOT / "training/models--openai--clip-vit-large-patch14",
    )
    parser.add_argument("--history", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--stage", choices=["all", "archive", "study", "lora"], default="all"
    )
    parser.add_argument("--worker", choices=SPLITS, help=argparse.SUPPRESS)
    parser.add_argument(
        "--resume-folds",
        nargs="+",
        choices=SPLITS,
        help="Run selected unfinished folds in a separate directory using the original source cache",
    )
    args = parser.parse_args()
    args.out = (
        args.out or ROOT / f"experiment_results/E1216/seed{args.seed}"
    ).resolve()
    for attr in ("previous", "rgb", "metadata", "clip"):
        setattr(args, attr, getattr(args, attr).resolve())
    if args.previous == args.out or args.previous in args.out.parents:
        raise ValueError("do not write inside E1205")
    args.original = args.out
    args.selected = args.resume_folds or list(SPLITS)
    if args.resume_folds:
        if args.stage != "all" or len(set(args.selected)) != len(args.selected):
            parser.error("resume requires unique folds and stage all")
        if not (args.original / "inputs.json").is_file():
            parser.error("original inputs.json missing")
        args.out = args.original / ("resume_" + "_".join(args.selected))
    if args.worker:
        if args.worker not in args.selected:
            parser.error("worker outside selected folds")
        return work(args, args.worker)
    args.out.mkdir(exist_ok=True, parents=True)
    with FileLock(str(args.original / "full.lock"), timeout=0):
        if args.resume_folds:
            for fold in args.selected:
                folder = args.original / fold
                if (folder / "frozen.json").exists() or any(
                    folder.glob("lora/*/complete.json")
                ):
                    parser.error(
                        f"{fold} already has completed results in original run"
                    )
        try:
            execute(args)
        except Exception:
            atomic_json(
                args.out / "full_status.json",
                dict(status="FAILED", error=traceback.format_exc()),
            )
            raise
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
