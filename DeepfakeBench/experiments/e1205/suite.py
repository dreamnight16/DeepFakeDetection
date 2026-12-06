"""Bounded E1205 training blocks. Compare matched predictions and training protocols."""
import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
from sklearn.metrics import roc_auc_score

from replay import HERE, SPEC, csv_table, read
from methods import SELECTION_PROTOCOL, selected_cdf
from e1201_protocol import fold_manifest
from g21.io import atomic_json
from run_g25 import TEST_DS, TRAIN_DS

BLOCKS = {
    "baseline-folds": (tuple(SPEC["folds"][:-1]), ("B00",)),
    "generator": (("ALL",), ("B00", "GeneratorCE")),
    "generator-transfer": (tuple(SPEC["folds"][:-1]), ("B00", "GeneratorCE")),
    "initial": (("ALL",), ("B00", "Early-easy", "Random-easy", "Focal", "F-between", "F-perm")),
    "transfer": (("FF-FS", "FF-NT"), ("B00", "F-between", "F-perm")),
    "timing": (("ALL",), ("B00", "H8", "H8-future")),
    "directions": (("ALL",), ("B00", "Easy-raw", "Easy-pair",
                               "Easy-random-samples", "Easy-random-directions")),
    "confirm-family": (tuple(SPEC["folds"]), ("B00", "F-between", "F-perm")),
}


def plan(block):
    folds, arms = BLOCKS[block]
    return [(fold, arm) for fold in folds for arm in arms]


def eval_complete(folder, record, selection):
    entry = folder / "checkpoint.json"
    held = record["fold"] != "ALL"
    try:
        if selection != "cdf" or read(entry) != selected_cdf(record):
            return False
    except (OSError,ValueError):
        return False
    datasets = (TRAIN_DS,) if held else TEST_DS
    files = [folder / "evaluation.json", folder / "matched_ffpp.json",
             *(folder / d / f"{level}.npz" for d in datasets for level in ("videos","frames"))]
    if record["arm"] == "GeneratorCE":
        files.extend(folder / d / "method_posteriors.npz" for d in datasets)
        files.extend(folder / TRAIN_DS / name for name in
                     ("method_metrics.json","frame_method_confusion.csv","video_method_confusion.csv"))
    return all(f.is_file() and f.stat().st_size > 0 and
               (f.suffix != ".npz" or zipfile.is_zipfile(f)) for f in files)


def run(args, tasks=None):
    from methods import NEW_BASES
    from replay import configs, preflight
    from g21.io import digest
    run_root = args.archive.resolve()
    receipt = args.out.resolve().parent / "replay" / "preflight.json"
    expected = {"archive": str(run_root), "config": digest(configs(run_root,args)[1]),
                "input_identity": read(run_root / "inputs.json")["input_identity"]}
    if not receipt.is_file() or read(receipt) != expected:
        atomic_json(receipt, preflight(run_root, args))
    attempts = {}
    for fold, arm in (plan(args.block) if tasks is None else tasks):
        print(f"Training or resuming {fold}/{arm}, seed={args.seed}", flush=True)
        cmd = [sys.executable, str(HERE / "methods.py"), "train", "--archive", str(args.archive),
               "--out", str(args.out), "--fold", fold, "--arm", arm, "--seed", str(args.seed)]
        for opt in ("rgb", "clip", "metadata"):
            value = getattr(args, opt)
            if value:
                cmd.extend(["--" + opt, str(value)])
        if arm in NEW_BASES:
            cmd.extend(["--bases", str(args.dynamics / fold / "input_bases")])
        # methods.py validates the code/config signature before it reuses an attempt.
        result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
        folder = Path(result.stdout.strip().splitlines()[-1]).resolve()
        rec = read(folder / "training.json")
        if (rec["arm"], rec["fold"], rec["seed"]) != (arm, fold, args.seed):
            raise ValueError("Trainer returned an unrelated attempt")
        selected_cdf(rec)
        if not eval_complete(folder / "eval_cdf", rec, "cdf"):
            subprocess.run([sys.executable, str(HERE/"methods.py"), "evaluate", "--training", str(folder),
                            "--selection", "cdf"], check=True)
        from study_results import generate_baseline_gallery, write_index
        if arm == "B00":
            generate_baseline_gallery(run_root, folder, fold)
        write_index(args.out.resolve())
        attempts[fold,arm] = folder
        print(f"Completed {fold} {arm} seed={args.seed}", flush=True)
    return attempts


def paired_scores(first, second, ds, manifest=None, fold=None):
    from e1201_eval import ff_scores, load_rows, same_rows
    from e1119_report import auc_resamples, paired_samples
    a, b = [load_rows(p / ds / "videos.npz") for p in (first, second)]
    same_rows(a, b, ("video_id", "label", "frame_count"))
    if not all(np.isfinite(x["prob_fake"]).all() for x in (a, b)):
        raise ValueError("Nonfinite prediction")
    if manifest is None:
        # Independent sampling across datasets, identical draws across arms for the same dataset.
        d = paired_samples(a, b, np.random.default_rng(1205 + TEST_DS.index(ds)))
        scores = [roc_auc_score(x["label"], x["prob_fake"]) for x in (a, b)]
        return scores[0], scores[1], np.asarray(d)
    groups, one = ff_scores(a, manifest["test"])
    _, two = ff_scores(b, manifest["test"])
    group_names, inv = np.unique(groups, return_inverse=True)
    methods = ["FF-real", *(SPEC["folds"][:-1] if fold == "ALL" else [fold])]
    y = np.repeat([int(m != "FF-real") for m in methods],len(groups))
    preds = [np.concatenate([v[m] for m in methods]) for v in (one, two)]
    rng = np.random.default_rng(1205)
    # Common source-group order and common draws across the four leave-one-out folds.
    draws = rng.multinomial(len(group_names), np.full(len(group_names), 1/len(group_names)), size=2000)
    weights = np.tile(draws[:,inv], len(methods))
    d = auc_resamples(preds[0], y, weights) - auc_resamples(preds[1], y, weights)
    return roc_auc_score(y,preds[0]), roc_auc_score(y,preds[1]), d


def summarize(args):
    completed, status, rows = {}, [], []
    folded = defaultdict(list)
    for task in sorted(args.out.glob("*/*/seed*/attempt_*/task.json")):
        folder = task.parent
        record_path = folder / "training.json"
        status.append({"attempt": str(folder), "state": read(task)["status"]})
        if not record_path.is_file() or read(task)["status"] != "OK":
            continue
        rec = read(record_path)
        if rec.get("selection_protocol") != SELECTION_PROTOCOL:
            status[-1]["state"] = "EXCLUDED_PREVIOUS_SELECTION_PROTOCOL"
            continue
        selected_cdf(rec)
        key = (rec["seed"], rec["fold"], rec["arm"])
        if key in completed:
            if completed[key][1]["signature"] != rec["signature"]:
                raise ValueError(f"Multiple incompatible successful runs for {key}; use a separate experiment root")
        completed[key] = folder, rec
    controls = {"Early-easy": ("Random-easy", "Focal"), "F-between": ("F-perm",),
                "H8-future": ("H8",), "Easy-raw": ("Easy-random-samples","Easy-random-directions"),
                "Easy-pair": ("Easy-raw","Easy-random-directions")}
    def add(seed, fold, arm, ref, sel, ds, metrics):
        a, b, draws = metrics
        lo, hi = np.percentile(100*draws, [2.5,97.5])
        rows.append(dict(seed=seed, fold=fold, arm=arm, reference=ref, selection=sel, dataset=ds,
                         auc=a, reference_auc=b, delta_pp=100*(a-b), low_pp=lo, high_pp=hi))

    for (seed, fold, arm), (folder, rec) in completed.items():
        if arm == "B00":
            continue
        manifest = fold_manifest(args.archive, fold)
        for ref in ("B00", *controls.get(arm, ())):
            if (seed,fold,ref) not in completed:
                status.append({"attempt": str(folder), "state": "WAITING_FOR_" + ref})
                continue
            baseline, base = completed[seed,fold,ref]
            conditions = [read(d/"training_protocol.json") for d in (folder, baseline)]
            keys = ["train_list_order_sha256","loader_rng_sha256","steps_per_epoch","total_steps",
                    "real_per_batch","fake_per_batch"]
            if arm == "GeneratorCE":
                from method_generator import class_names
                init = read(folder/"generator_init.json")
                if (tuple(init["classes"]) != class_names(fold) or init["in_features"] != 1024 or
                    init["binary_head_sha256"] != conditions[1]["head_initial_sha256"] or
                    conditions[0]["trainable_count"] - conditions[1]["trainable_count"] !=
                    (len(init["classes"]) - 2) * 1025):
                    raise ValueError(f"Unexpected initial head or parameter budget in {folder}")
            else:
                keys.extend(("head_initial_sha256","trainable_count"))
            for key in keys:
                if conditions[0][key] != conditions[1][key]:
                    raise ValueError(f"Protocol mismatch {key}: {folder}")
            if arm in ("Early-easy", "Random-easy", "Focal", "H8-future") and ref != "H8":
                if read(folder/"warm_state.json") != read(baseline/"warm_state.json"):
                    raise ValueError(f"Warm-start weights differ: {folder}")
            for sel in rec["selections"]:
                p, q = [d/("eval_"+sel) for d in (folder,baseline)]
                if not eval_complete(p, rec, sel) or not eval_complete(q, base, sel):
                    status.append({"attempt": str(folder), "state": "WAITING_FOR_EVAL_" + sel})
                    continue
                if read(p/"evaluation.json")["identities"] != read(q/"evaluation.json")["identities"]:
                    raise ValueError(f"Prediction identities differ in {p}, {q}")
                if fold == "ALL":
                    independent = []
                    for ds in TEST_DS:
                        metric = paired_scores(p,q,ds,manifest if ds == TRAIN_DS else None,fold)
                        add(seed,fold,arm,ref,sel,ds,metric)
                        if ds in SPEC["external_six"]:
                            independent.append(metric)
                    add(seed,fold,arm,ref,sel,"six_macro",tuple(np.mean(xs,axis=0) for xs in zip(*independent)))
                    if arm == "GeneratorCE":
                        for method in SPEC["folds"][:-1]:
                            metric = paired_scores(p,q,TRAIN_DS,manifest,method)
                            add(seed,fold,arm,ref,sel,"FF++/"+method,metric)
                else:
                    metric = paired_scores(p,q,TRAIN_DS,manifest,fold)
                    add(seed,fold,arm,ref,sel,"held_out",metric)
                    groups = sorted({v["group"] for v in manifest["test"]["FF-real"]})
                    folded[seed,arm,ref,sel].append((fold, groups, metric))
    for (seed,arm,ref,sel), entries in folded.items():
        if {e[0] for e in entries} == set(SPEC["folds"][:-1]):
            if any(e[1] != entries[0][1] for e in entries):
                raise ValueError("Different FF++ source groups across folds")
            mean = tuple(np.mean(xs,axis=0) for xs in zip(*(v[2] for v in entries)))
            add(seed,"four_folds",arm,ref,sel,"held_out_macro",mean)
    summary = args.out / "cdf_v2_summary"
    if rows:
        csv_table(summary/"paired_results.csv", rows)
        repeats = defaultdict(list)
        for r in rows:
            repeats[tuple(r[k] for k in ("fold","arm","reference","selection","dataset"))].append(r)
        aggregate = []
        for key, group in repeats.items():
            if len(group) >= 2:
                values = [r["delta_pp"] for r in group]
                aggregate.append(dict(zip(("fold","arm","reference","selection","dataset"),key),
                    seeds=",".join(str(r["seed"]) for r in group), mean_pp=np.mean(values),
                    sd_between_seeds_pp=np.std(values,ddof=1), min_pp=min(values), max_pp=max(values)))
        if aggregate:
            csv_table(summary/"across_seeds.csv",aggregate)
    from g21.io import atomic_text
    if not rows:
        atomic_text(summary/"paired_results.csv", "seed,fold,arm,reference,selection,dataset,auc,reference_auc,delta_pp,low_pp,high_pp\n")
    if not rows or not aggregate:
        atomic_text(summary/"across_seeds.csv", "fold,arm,reference,selection,dataset,seeds,mean_pp,sd_between_seeds_pp,min_pp,max_pp\n")
    atomic_json(summary/"suite_status.json", {"selection_protocol": SELECTION_PROTOCOL,
                "attempts": status, "paired_rows": len(rows)})
    from study_results import write_index
    write_index(args.out.resolve())
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["plan","run","summary"])
    p.add_argument("--block",choices=BLOCKS,default="initial")
    p.add_argument("--seed",type=int,default=SPEC["p1_seed"])
    for option in ("archive","out","rgb","clip","metadata","dynamics"):
        p.add_argument("--"+option,type=Path)
    args = p.parse_args()
    if args.action == "plan":
        for fold,arm in plan(args.block):
            print(f"{fold}\t{arm}\t{args.seed}")
        return
    if args.out is None or args.archive is None or args.out.resolve().is_relative_to(args.archive.resolve()):
        p.error("Provide a separate --out and the registered E1201 --archive")
    if args.action == "run":
        if args.block == "directions" and not args.dynamics:
            p.error("directions needs --dynamics pointing to completed fold-local bases")
        run(args)
    print(f"{len(summarize(args))} paired rows")


if __name__ == "__main__":
    main()
