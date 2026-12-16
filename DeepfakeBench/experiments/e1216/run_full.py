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
    path = args.out / "inputs.json"
    if path.exists() and digest(read(path)) != digest(record):
        raise ValueError("input or code changed; use another --out")
    atomic_json(path, record)
    atomic_json(
        args.out / "full_matrix.json",
        dict(
            splits=SPLITS,
            stages=args.stage,
            seed=args.seed,
            selection="frozen: fixed epoch 10; paired LoRA: best CDF-v2 frame AUC, epoch 0-10",
            history="observed + proxy" if args.history else "proxy only",
        ),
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
    shared = args.out / "source"
    rows = index_rows(args)
    pairs = [p for p in read(shared / "registered.json") if p["accepted"]]
    rgb = np.load(shared / "rgb.npy", mmap_mode="c")
    cfg, model = baseline(args, fold if fold in METHODS else FULL)
    study = Study(args, rows, pairs, rgb, *SPLITS[fold], dest, args.seed)
    if args.stage in ("all", "study") and not (dest / "frozen.json").exists():
        progress("frozen")
        base, aligned, normal, edited, paired_fake = [
            read_npz(shared / (k + ".npz"))
            for k in ("original", "aligned", "normal", "edited", "paired_fake")
        ]
        b00 = None if fold.startswith("train_") else b00_scores(args, cfg, model, rgb)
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
            if phase == "test" and b00 is not None:
                reference = (
                    Path(attempt(args.previous, fold)["reference_dir"])
                    / TRAIN_DS
                    / "frames.npz"
                )
                with np.load(reference) as source:
                    known = dict(zip(source["path"], source["cls_prob"]))
                from scipy.special import expit

                expected = np.array([known[p] for p in paths])
                actual = expit(scores["B00"])
                from archive import stats

                videos = np.array([str(Path(p).parent) for p in paths])
                ref = stats(labels, expected, videos)
                result = stats(labels, actual, videos)
                atomic_json(
                    dest / "native_check.json",
                    dict(
                        reference=ref,
                        observed=result,
                        max_abs=float(np.max(abs(expected - actual))),
                    ),
                )
                if abs(result["video_auc"] - ref["video_auc"]) > 1e-4:
                    raise ValueError(f"{fold} native B00 score mismatch")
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
        folder = args.out / fold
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
    for file in sorted((args.out / FULL).glob("*")):
        if file.name in (
            "grid.csv",
            "mechanism.json",
            "degradation.csv",
            "early.csv",
            "trusted.csv",
            "order_proxy.csv",
            "order_observed.csv",
        ):
            html.append(f'<p><a href="ALL/{file.name}">{file.name}</a></p>')
    (args.out / "index.html").write_text("\n".join(html), encoding="utf8")


def gpu_ids():
    import torch

    n = torch.cuda.device_count()
    setting = os.environ.get("CUDA_VISIBLE_DEVICES")
    ids = setting.split(",") if setting else [str(i) for i in range(min(2, n))]
    if not n or len(ids) > n or len(set(ids)) != len(ids):
        raise ValueError("Check CUDA_VISIBLE_DEVICES")
    return ids[: len(SPLITS)]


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

    encode()
    import torch

    torch.cuda.empty_cache()
    record("RUNNING", devices=devices)

    def worker(i):
        for fold in list(SPLITS)[i :: len(devices)]:
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": devices[i]}
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    *sys.argv[1:],
                    "--worker",
                    fold,
                ],
                env=env,
                check=True,
            )

    with ThreadPoolExecutor(len(devices)) as pool:
        list(pool.map(worker, range(len(devices))))
    report(args)
    record("COMPLETE", report="index.html", observed_history=bool(args.history))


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
    args = parser.parse_args()
    args.out = (
        args.out or ROOT / f"experiment_results/E1216/seed{args.seed}"
    ).resolve()
    for attr in ("previous", "rgb", "metadata", "clip"):
        setattr(args, attr, getattr(args, attr).resolve())
    if args.previous == args.out or args.previous in args.out.parents:
        raise ValueError("do not write inside E1205")
    if args.worker:
        return work(args, args.worker)
    args.out.mkdir(exist_ok=True, parents=True)
    with FileLock(str(args.out / "full.lock"), timeout=0):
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
