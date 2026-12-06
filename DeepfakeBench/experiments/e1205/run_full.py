"""Run the registered E1205 experiments on one visible GPU, from training through final reports."""
import argparse
from pathlib import Path
import subprocess
import sys
import traceback
from types import SimpleNamespace

from filelock import FileLock

import replay
import suite
from e1201_protocol import FULL, SEED, model_task, read
from g21.io import atomic_json
from run_g25 import TEST_DS, TRAIN_DS
from study_results import write_index
from visual_cases import generate


def unique_jobs(*blocks):
    return list(dict.fromkeys(job for block in blocks for job in suite.plan(block)))


def execute(args):
    out, archive = args.out, args.archive
    methods = out / "methods"
    dynamics = out / "dynamics"
    paths = read(archive / "inputs.json")["paths"]
    common = {key:(getattr(args,key) or Path(paths[key])).resolve() for key in ("rgb","metadata","clip")}
    native_args = SimpleNamespace(archive=archive,out=methods,dynamics=dynamics,**common)
    secondary = replay.SPEC["confirmation_seed"]
    primary = replay.SPEC["p1_seed"]
    folds = replay.SPEC["folds"]
    initial = unique_jobs("initial","generator","timing","generator-transfer","confirm-family")
    directions = [job for job in suite.plan("directions") if job not in initial]
    fit_jobs = suite.plan("baseline-folds")
    confirm = suite.plan("confirm-family")
    jobs = [(SEED,*job) for job in fit_jobs] + [(primary,*job) for job in initial+directions]
    jobs.extend((secondary,*job) for job in confirm)
    atomic_json(out/"full_matrix.json",{"selection_dataset":"Celeb-DF-v2","metric":"frame_auc",
                "steps_per_training":6325,"training_jobs":jobs,"replay":replay.matrix(),
                "dynamics_scores":{f:list(TEST_DS) if f==FULL else [TRAIN_DS] for f in folds}})
    state = out/"full_status.json"
    galleries = [methods/"historical_B00"/"summary.json"]

    def step(label, call, *items):
        print(label,flush=True)
        atomic_json(state,{"status":"RUNNING","stage":label})
        try:
            return call(*items)
        except BaseException:
            atomic_json(state,{"status":"FAILED","stage":label,"error":traceback.format_exc()})
            raise

    def train(seed, pairs):
        native_args.seed = seed
        attempts = suite.run(native_args,pairs)
        galleries.extend(folder/"eval_cdf/visual_cases/summary.json"
                         for (_,arm),folder in attempts.items() if arm == "B00")
        return attempts

    def history_gallery():
        base = replay.job(archive,model_task("eval",FULL,"B00"))
        generate(archive, base, FULL, common["rgb"], methods/"historical_B00")
        write_index(methods)

    def analysis(script, action, options):
        cmd = [sys.executable,"-u",str(replay.HERE/script),action,*options]
        for key,value in common.items():
            cmd.extend(["--"+key,str(value)])
        subprocess.run(cmd,cwd=replay.BENCH,check=True)

    print(f"E1205: {len(jobs)} training jobs. Report: {methods/'index.html'}",flush=True)
    step("Historical B00: export original error images",history_gallery)
    step(f"Full training and evaluation, seed {primary}",train,primary,initial)
    fold_attempts = step("CDF-selected B00 for each held-out method, seed 1024",train,SEED,fit_jobs)
    # Only ALL uses the already registered CDF-selected E1201 B00. The historical
    # leave-one-out selected checkpoints cannot be used as CDF references.
    for fold in [FULL, *(f for f in folds if f != FULL)]:
        supplied = [] if fold == FULL else ["--cdf-training",str(fold_attempts[fold,"B00"])]
        options = ["--run",str(archive),"--out",str(dynamics),"--fold",fold,*supplied]
        step(f"Fit source directions: {fold}",analysis,"dynamics.py","source",options)
        for dataset in TEST_DS if fold == FULL else (TRAIN_DS,):
            step(f"Score fixed-weight interventions: {fold}/{dataset}",analysis,"dynamics.py","score",
                 [*options,"--dataset",dataset])
    step("Train source-fitted constraints",train,primary,directions)
    step(f"Independent B00, F-between and F-perm replication, seed {secondary}",train,secondary,confirm)
    step("Aggregate paired training results",suite.summarize,native_args)
    for task in replay.matrix():
        supplied = []
        if task.startswith("representation/"):
            fold = task.split("/")[1]
            if fold != FULL:
                supplied = ["--cdf-training",str(fold_attempts[fold,"B00"])]
        options = ["--archive",str(archive),"--out",str(out/"replay"),"--task",task,*supplied]
        step(f"Replay: {task}",analysis,"replay.py","run",options)
    write_index(methods)
    image_coverage = {}
    for path in galleries:
        report = read(path) if path.is_file() else {}
        image_coverage[str(path.relative_to(out))] = {
            key:report.get(key) for key in ("status","cases_with_anchor","requested_frames","loaded_frames")}
    done = all(item["status"] == "COMPLETE" for item in image_coverage.values())
    status = "COMPLETE" if done else "INCOMPLETE_VISUAL_CASES"
    atomic_json(state,{"status":status,"training_jobs":len(jobs),"image_coverage":image_coverage,
                       "report":"methods/index.html"})
    print(f"{status}: {methods/'index.html'}",flush=True)
    if not done:
        raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = replay.BENCH/"experiment_results"
    parser.add_argument("--archive",type=Path,default=root/"E1201"/replay.SPEC["archive_id"])
    parser.add_argument("--out",type=Path,default=root/"E1205")
    for key in ("rgb","metadata","clip"):
        parser.add_argument("--"+key,type=Path,help="Override the path recorded in E1201 inputs.json")
    args = parser.parse_args()
    args.archive,args.out = args.archive.resolve(),args.out.resolve()
    if args.archive.name != replay.SPEC["archive_id"] or args.out.is_relative_to(args.archive):
        parser.error("Expected registered E1201 batch and a separate E1205 output root")
    args.out.mkdir(parents=True,exist_ok=True)
    with FileLock(str(args.out/"full.lock"),timeout=0):
        execute(args)


if __name__ == "__main__":
    main()
