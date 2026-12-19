"""E1219 standalone experiment. Invoke from DeepfakeBench."""

# ruff: noqa: E402
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys
import traceback
import gc
from filelock import FileLock, Timeout

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [
    str(HERE),
    str(HERE.parent),
    str(ROOT / "training"),
    str(HERE.parent / "e1216"),
    str(HERE.parent / "e1205"),
]
from g21.io import atomic_json
from e1201_protocol import read
from protocol import matrix
from results import write_report


def run_job(args, native, data, job):
    import torch
    from fit import train, model_for, save_state
    from measure import evaluate

    dest = args.out / job.key
    adapters = dest / "adapters.pt"
    if adapters.is_file():
        states = torch.load(adapters, map_location="cpu", weights_only=True)
        model = model_for(native, data.ev)
    else:
        model, states = train(native, data, job, dest)
    if not {"cdf", "e10"}.issubset(states):
        raise ValueError("missing selected weights")
    scores = evaluate(data, job, dest, model, states)
    save_state(adapters, {k: states[k] for k in ["cdf", "e10"]})
    atomic_json(dest / "complete.json", scores)


def work(args, jobs):
    # train.py parses its own command line on import; isolate it in the GPU child.
    sys.argv = [sys.argv[0]]
    import train as native
    import torch
    from inputs import Inputs
    import cv2

    cv2.setNumThreads(1)
    data = Inputs(args)
    for job in jobs:
        dest = args.out / job.key
        dest.mkdir(parents=True, exist_ok=True)
        try:
            with FileLock(str(dest / "job.lock"), timeout=0):
                if (dest / "complete.json").exists():
                    continue
                status = dest / "status.json"
                if status.exists() and read(status).get("attempt") == args.attempt:
                    continue
                print("START", job.key, flush=True)
                atomic_json(
                    status,
                    dict(
                        status="RUNNING",
                        attempt=args.attempt,
                        gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                    ),
                )
                try:
                    run_job(args, native, data, job)
                except Exception:
                    traceback.print_exc()
                    atomic_json(
                        status,
                        dict(
                            status="FAILED",
                            attempt=args.attempt,
                            error=traceback.format_exc(),
                        ),
                    )
                else:
                    atomic_json(status, dict(status="COMPLETE", attempt=args.attempt))
                gc.collect()
                torch.cuda.empty_cache()
        except Timeout:
            continue


def launch(args, stage, devices):
    from uuid import uuid4

    attempt = uuid4().hex

    def worker(gpu):
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": gpu,
            "LOCAL_RANK": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            *sys.argv[1:],
            "--worker",
            stage,
            "--attempt",
            attempt,
        ]
        return subprocess.run(cmd, env=env, check=False).returncode

    with ThreadPoolExecutor(len(devices)) as pool:
        return list(pool.map(worker, devices))


def execute(args):
    import torch
    from inputs import prepare

    status = args.out / "full_status.json"
    n = torch.cuda.device_count()
    ids = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = (
        [v.strip() for v in ids.split(",")]
        if ids
        else [str(i) for i in range(min(2, n))]
    )
    if not n or len(devices) > n or len(set(devices)) != len(devices):
        raise ValueError("Check CUDA_VISIBLE_DEVICES")
    stages = ["one", "two"] if args.stage == "all" else [args.stage]
    jobs = matrix(args.stage, not args.skip_legacy)
    atomic_json(status, dict(status="PREPARING", stage=args.stage, count=len(jobs)))
    print(
        "Registering FF++ and independent RGB files, indices and CLIP weights",
        flush=True,
    )
    prepare(args)
    atomic_json(
        args.out / "full_matrix.json",
        {s: [j.key for j in matrix(s, not args.skip_legacy)] for s in ["one", "two"]},
    )
    codes = {}
    for stage in stages:
        current = matrix(stage, not args.skip_legacy)
        pending = [
            j for j in current if not (args.out / j.key / "complete.json").exists()
        ]
        print(f"Stage {stage}: {len(pending)} pending, GPUs {devices}", flush=True)
        atomic_json(
            status,
            dict(status="RUNNING", stage=stage, count=len(jobs), devices=devices),
        )
        if pending:
            codes[stage] = launch(args, stage, devices[: len(pending)])
        if stage == "one" and args.stage == "all":
            try:
                write_report(args, current)
            except Exception:
                traceback.print_exc()
    full = matrix("all", not args.skip_legacy)
    present = [
        j for j in full if j in jobs or (args.out / j.key / "complete.json").exists()
    ]
    missing = write_report(args, present)
    mismatch = (
        read(args.out / "stream_check.json")["mismatches"]
        if (args.out / "stream_check.json").exists()
        else []
    )
    failed = bool(
        missing or mismatch or any(c for group in codes.values() for c in group)
    )
    atomic_json(
        status,
        dict(
            status="INCOMPLETE" if failed else "COMPLETE",
            requested=args.stage,
            count=len(present),
            missing=missing,
            stream_mismatch=mismatch,
            exit_codes=codes,
        ),
    )
    print(read(status), flush=True)
    if failed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", type=Path, default=Path("/mnt/data2/effort/data"))
    parser.add_argument(
        "--metadata", type=Path, default=ROOT / "preprocessing/dataset_json"
    )
    parser.add_argument(
        "--clip",
        type=Path,
        default=ROOT / "training/models--openai--clip-vit-large-patch14",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "experiment_results/E1219")
    parser.add_argument("--stage", choices=["one", "two", "all"], default="all")
    parser.add_argument(
        "--skip-legacy",
        action="store_true",
        help="Omit the 48 extra E1216-style reconstructions",
    )
    parser.add_argument("--worker", choices=["one", "two"], help=argparse.SUPPRESS)
    parser.add_argument("--attempt", help=argparse.SUPPRESS)
    args = parser.parse_args()
    for k in ("rgb", "metadata", "clip", "out"):
        setattr(args, k, getattr(args, k).resolve())
    if Path.cwd().resolve() != ROOT:
        parser.error("run from DeepfakeBench")
    if args.worker:
        return work(args, matrix(args.worker, not args.skip_legacy))
    args.out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.out / "full.lock"), timeout=0):
        try:
            execute(args)
        except Exception:
            atomic_json(
                args.out / "full_status.json",
                dict(status="FAILED", error=traceback.format_exc()),
            )
            raise


if __name__ == "__main__":
    main()
