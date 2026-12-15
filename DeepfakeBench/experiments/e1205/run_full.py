"""Schedule full E1205 experiments, with one independent job per visible GPU."""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from functools import partial
import os
from pathlib import Path
import subprocess
import sys
import traceback
from types import SimpleNamespace
from typing import Callable, Optional

from filelock import FileLock

import replay
import suite
from e1201_protocol import FULL, SEED, read
from g21.io import atomic_json
from run_g25 import TEST_DS, TRAIN_DS
from study_results import write_index


def unique_jobs(*blocks):
    return list(dict.fromkeys(job for block in blocks for job in suite.plan(block)))


def visible_devices():
    import torch

    count = torch.cuda.device_count()
    setting = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not count:
        raise RuntimeError("No CUDA devices are visible to the E1205 batch")
    if setting is None:
        ids = [str(i) for i in range(min(2,count))]
    else:
        ids = [v.strip() for v in setting.split(",")]
        if count != len(ids) or not all(ids) or len(set(ids)) != len(ids):
            raise ValueError(f"CUDA_VISIBLE_DEVICES={setting!r}, but PyTorch sees {count} distinct GPUs")
    # Pass the ORIGINAL IDs (or GPU UUIDs) to children. Each child sees only cuda:0.
    return {gpu:torch.cuda.get_device_name(i) for i,gpu in enumerate(ids)}


def training_routes(jobs, devices, methods, identity):
    # Keep all paired arms for a given seed and fold on the same accelerator.
    # A full-method evaluation additionally processes the external datasets.
    weights = Counter()
    for seed,fold,_ in jobs:
        weights[seed,fold] += 2 if fold == FULL else 1
    assigned, load = {}, dict.fromkeys(devices,0)
    previous = {}
    for seed,fold in weights:
        for task in sorted((methods/fold/"B00"/f"seed{seed}").glob("attempt_*/training.json"),reverse=True):
            record = read(task)
            if (record.get("e1205_input_identity") == identity and record.get("selection_protocol") == suite.SELECTION_PROTOCOL
                    and read(task.parent/"task.json")["status"] == "OK"):
                name = read(task.parent/"training_protocol.json")["device"]
                if name not in devices.values():
                    raise ValueError(f"{fold}/seed{seed}: previous B00 used {name}; use the same GPU type or a new --out")
                previous[seed,fold] = name
                break
    # Preserve physical ordinals/UUIDs recorded by the previous parallel run
    # when its device mapping is still valid. Legacy runs only recorded the GPU model.
    plan_path = methods.parent/"full_matrix.json"
    prior = read(plan_path) if plan_path.is_file() else {}
    old_devices = prior.get("devices",{}) if prior.get("input_identity") == identity else {}
    for seed,fold in weights:
        key = (seed,fold)
        old_gpu = prior.get("training_gpu",{}).get(f"train/{seed}/{fold}/B00")
        if old_gpu not in devices or old_devices.get(old_gpu) != devices[old_gpu]:
            continue
        if previous.get(key,devices[old_gpu]) != devices[old_gpu]:
            continue
        if old_devices == devices or key in previous:
            assigned[key] = old_gpu
            load[old_gpu] += weights[key]
    for key in sorted(weights.keys()-assigned.keys(),key=lambda k:(k not in previous,-weights[k],k)):
        eligible = [gpu for gpu,name in devices.items() if key not in previous or previous[key]==name]
        gpu = min(eligible,key=load.get)
        assigned[key] = gpu
        load[gpu] += weights[key]
    return assigned


@dataclass
class Job:
    run: Callable
    needs: tuple = ()
    gpu: Optional[str] = None


def dispatch(jobs, devices, state, completed):
    pending = dict(jobs)
    finished = set()
    running = {}
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        while pending or running:
            busy = {gpu for _,gpu in running.values()}
            for gpu in devices:
                if gpu in busy:
                    continue
                key = next((k for k,j in pending.items() if j.gpu in (None,gpu)
                            and all(dep in finished for dep in j.needs)),None)
                if key is None:
                    continue
                job = pending.pop(key)
                env = {**os.environ,"CUDA_VISIBLE_DEVICES":gpu,"LOCAL_RANK":"0","PYTHONUNBUFFERED":"1"}
                print(f"[GPU {gpu}] Starting {key}",flush=True)
                running[pool.submit(job.run,env)] = (key,gpu)
            if not running:
                raise RuntimeError(f"No runnable E1205 job; remaining: {list(pending)}")
            atomic_json(state,{"status":"RUNNING","finished":len(finished),"total":len(jobs),
                               "active":{gpu:k for k,gpu in running.values()}})
            ready,_ = wait(running,return_when=FIRST_COMPLETED)
            for future in ready:
                key,gpu = running.pop(future)
                try:
                    result = future.result()
                    completed(key,result)
                except BaseException as exc:
                    # Do not enqueue more work. The context waits for other in-flight
                    # jobs before releasing the full-run lock; completed outputs remain reusable.
                    print(f"[GPU {gpu}] Failed {key}; draining active jobs.",flush=True)
                    raise RuntimeError(f"GPU {gpu}: {key}") from exc
                finished.add(key)
                print(f"[GPU {gpu}] Finished {key} ({len(finished)}/{len(jobs)})",flush=True)


def execute(args):
    from prepare import basis_dir, initialize

    out = args.out
    registry = out/"registry"
    methods,dynamics = out/"methods",out/"dynamics"
    common = {k:getattr(args,k).resolve() for k in ("rgb","metadata","clip")}
    state = out/"full_status.json"
    print(f"Register E1205 seed {SEED} from RGB, dataset indices and CLIP in {registry}",flush=True)
    atomic_json(state,{"status":"RUNNING","stage":"register original inputs","seed":SEED})
    initialize(registry,**common)
    inputs = read(registry/"inputs.json")
    if inputs.get("registry_version") != "E1205-native-v1":
        raise ValueError("Expected this run's native E1205 registry")
    devices = visible_devices()
    native = SimpleNamespace(registry=registry,out=methods,dynamics=dynamics,seed=SEED,**common)
    folds = replay.SPEC["folds"]
    arms = unique_jobs("initial","generator","timing","generator-transfer","confirm-family","directions")
    training = [(SEED,fold,arm) for fold,arm in arms]
    routes = training_routes(training,devices,methods,inputs["input_identity"])
    galleries,attempts,jobs = [],{},{}
    constrained = {"H8","L8","H8-future","F-between","F-perm"}
    from methods import NEW_BASES

    def train_key(fold,arm):
        return f"train/{SEED}/{fold}/{arm}"

    def launch(script,action,options,env,*,raw_paths=False):
        cmd = [sys.executable,"-u",str(replay.HERE/script),action,"--registry",str(registry),*options]
        if raw_paths:
            for key,value in common.items():
                cmd.extend(["--"+key,str(value)])
        subprocess.run(cmd,cwd=replay.BENCH,env=env,check=True)

    def attempt(fold,arm):
        return str(attempts[train_key(fold,arm)])

    def dynamics_job(action,fold,dataset,env):
        options = ["--out",str(dynamics),"--fold",fold,"--cdf-training",attempt(fold,"B00")]
        if action == "source":
            options.extend(["--bases",str(basis_dir(registry,fold))])
        if dataset:
            options.extend(["--dataset",dataset])
        launch("dynamics.py",action,options,env,raw_paths=True)

    def early_job(fold,env):
        cmd = [sys.executable,"-u",str(replay.HERE/"early.py"),"--registry",str(registry),
               "--cdf-training",attempt(fold,"B00"),"--fold",fold,"--out",str(out/"early")]
        subprocess.run(cmd,cwd=replay.BENCH,env=env,check=True)

    def replay_job(task,fold,arm,env):
        options = ["--out",str(out/"replay"),"--task",task,"--defer-summary","--cdf-training",attempt(fold,arm)]
        if task.startswith("fixed/"):
            options.extend(["--bases",str(basis_dir(registry,fold))])
        launch("replay.py","run",options,env,raw_paths=True)

    train_specs = {}
    for seed,fold,arm in sorted(training,key=lambda t:(t[2]!="B00",t[1]!=FULL)):
        key = train_key(fold,arm)
        needs = [] if arm=="B00" else [train_key(fold,"B00")]
        if arm in constrained:
            needs.append("bases/"+fold)
        if arm in NEW_BASES:
            needs.append("source/"+fold)
        jobs[key] = Job(partial(suite.train_and_evaluate,native,seed,fold,arm),tuple(needs),routes[seed,fold])
        train_specs[key] = (fold,arm)
    for fold in folds:
        jobs["bases/"+fold] = Job(partial(launch,"prepare.py","bases",["--fold",fold]))
        needs = (train_key(fold,"B00"),"bases/"+fold)
        jobs["source/"+fold] = Job(partial(dynamics_job,"source",fold,None),needs)
        for ds in TEST_DS if fold==FULL else (TRAIN_DS,):
            jobs[f"score/{fold}/{ds}"] = Job(partial(dynamics_job,"score",fold,ds),("source/"+fold,))
    for fold in folds:
        jobs["early/"+fold] = Job(partial(early_job,fold),(train_key(fold,"B00"),),routes[SEED,fold])
    for task in replay.matrix():
        fields = task.split("/")
        if fields[0] == "representation":
            fold,arm = fields[1],"B00"
        else:
            fold,arm = FULL,fields[1]
        needs = [train_key(fold,arm)]
        gpu = None
        if fields[0] in ("epoch","fixed"):
            epoch = int(fields[2])
            gpu = list(devices)[replay.SPEC["epochs"].index(epoch) % len(devices)]
        if fields[0] == "fixed":
            needs.extend(["replay/epoch/B00/"+fields[2],"bases/"+FULL])
        jobs["replay/"+task] = Job(partial(replay_job,task,fold,arm),tuple(needs),gpu)

    def on_complete(key,result):
        if key in train_specs:
            attempts[key] = result
            if train_specs[key][1] == "B00":
                galleries.append(result/"eval_cdf/visual_cases/summary.json")
        if key in train_specs or key.startswith("early/"):
            write_index(methods,registry)

    from graphlib import TopologicalSorter
    missing = {parent for j in jobs.values() for parent in j.needs if parent not in jobs}
    if missing:
        raise ValueError(f"Missing E1205 job producers: {missing}")
    TopologicalSorter({k:j.needs for k,j in jobs.items()}).prepare()
    atomic_json(out/"full_matrix.json",{"seed":SEED,"selection_dataset":"Celeb-DF-v2","metric":"frame_auc",
                "input_identity":inputs["input_identity"],"steps_per_training":6325,"training_jobs":training,
                "early_steps":replay.SPEC["early_steps"],"early_folds":folds,
                "replay":replay.matrix(),"devices":devices,"training_gpu":{k:j.gpu for k,j in jobs.items() if k in train_specs},
                "dependencies":{k:list(j.needs) for k,j in jobs.items()}})
    print(f"E1205: {len(training)} seed-{SEED} training jobs, GPUs {devices}. Report: {methods/'index.html'}",flush=True)
    dispatch(jobs,devices,state,on_complete)
    atomic_json(state,{"status":"RUNNING","stage":"aggregate paired results"})
    replay.summarize(out/"replay")
    suite.summarize(native)
    write_index(methods,registry)
    coverage = {}
    for path in galleries:
        report = read(path) if path.is_file() else {}
        coverage[str(path.relative_to(out))] = {
            k:report.get(k) for k in ("status","cases_with_anchor","requested_frames","loaded_frames")}
    done = all(item["status"]=="COMPLETE" for item in coverage.values())
    status = "COMPLETE" if done else "INCOMPLETE_VISUAL_CASES"
    atomic_json(state,{"status":status,"seed":SEED,"training_jobs":len(training),"image_coverage":coverage,
                       "report":"methods/index.html"})
    print(f"{status}: {methods/'index.html'}",flush=True)
    if not done:
        raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=replay.BENCH/"experiment_results/E1205/seed1024")
    parser.add_argument("--rgb",type=Path,default=Path("/mnt/data2/effort/data"))
    parser.add_argument("--metadata",type=Path,default=replay.BENCH/"preprocessing/dataset_json")
    parser.add_argument("--clip",type=Path,default=replay.BENCH/"training/models--openai--clip-vit-large-patch14")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True,exist_ok=True)
    with FileLock(str(args.out/"full.lock"),timeout=0):
        try:
            execute(args)
        except Exception:
            atomic_json(args.out/"full_status.json",{"status":"FAILED","error":traceback.format_exc()})
            raise


if __name__ == "__main__":
    main()
