"""Summarize E1201 with shared source-group and paired-video resampling."""

from functools import lru_cache
from statistics import mean

import numpy as np
from sklearn.metrics import roc_auc_score

from e1119_eval import INDEPENDENT
from e1119_report import auc_resamples, paired_samples, table
from e1201_eval import binary_auc, ff_scores, load_rows
from e1201_protocol import ARMS, CAPABILITIES, DF40, FAMILIES, FIXED_UPDATES, FOLDS, FULL, METHODS, model_scope
from e1201_protocol import PROTOCOL, SEED, TEST_DS, TRAIN_DS
from e1201_protocol import fold_manifest, model_task, read, scope_dir
from g21.io import atomic_json


COMPARISONS = {
    "H8-B00": (("H8", "B00"),), "H8-L8": (("H8", "L8"),),
    "H8-R8": (("H8", "R8"),), "H8-M8": (("H8", "M8"),),
    "H8-H8-shuf": (("H8", "H8-shuf"),), "H8-N1-16": (("H8", "N1-16"),),
    "N1-16-N0-16": (("N1-16", "N0-16"),), "S-M-W-M": (("S-M", "W-M"),),
    "S-M-S-R": (("S-M", "S-R"),), "S-M-B00": (("S-M", "B00"),),
    "W-M-N1-16": (("W-M", "N1-16"),),
    "S-strength-by-basis": (("S-M", "W-M"), ("W-R", "S-R")),
    "H8-SeLop": (("H8", "SeLop"),), "S-M-SeLop": (("S-M", "SeLop"),),
    "H8-H8-time": (("H8", "H8-time"),),
    "H8-time-H8-shuf": (("H8-time", "H8-shuf"),),
    "F-within-F-between": (("F-within", "F-between"),),
    "F-within-F-perm": (("F-within", "F-perm"),),
    "F-within-B00": (("F-within", "B00"),),
}
ATTRIBUTION = ("H8-L8", "H8-R8", "H8-M8", "H8-H8-shuf")


def estimates(delta, samples):
    low, high = np.percentile(samples, [2.5, 97.5])
    p = (1 + np.count_nonzero(np.abs(samples - delta) >= abs(delta))) / (1 + len(samples))
    return {"delta_pp": 100 * delta, "low_pp": 100 * float(low), "high_pp": 100 * float(high), "p": float(p)}


def source_interval(first, second, first_records, second_records):
    """Pair within shared sources, otherwise draw each source collection independently."""
    state = np.random.default_rng(SEED)

    def group_ids(videos, records):
        groups = {r["video_id"]: r["source_group"] for r in records}
        return np.asarray([groups[x] for x in videos["video_id"]])

    a = group_ids(first, first_records)
    b = group_ids(second, second_records)
    shared = set(a) == set(b)
    groups_a, inv_a = np.unique(a, return_inverse=True)
    groups_b, inv_b = np.unique(b, return_inverse=True)
    samples = []
    for start in range(0, 2000, 64):
        size = min(64, 2000 - start)
        weights_a = state.multinomial(len(groups_a), np.full(len(groups_a), 1 / len(groups_a)), size=size)
        weights_b = weights_a if shared else state.multinomial(
            len(groups_b), np.full(len(groups_b), 1 / len(groups_b)), size=size)
        weight_a, weight_b = weights_a[:, inv_a], weights_b[:, inv_b]
        valid = np.ones(size, dtype=bool)
        for data, weights in ((first, weight_a), (second, weight_b)):
            for label in (0, 1):
                valid &= weights[:, data["label"] == label].sum(axis=1) > 0
        if valid.any():
            samples.extend(auc_resamples(first["prob_fake"], first["label"], weight_a[valid])
                           - auc_resamples(second["prob_fake"], second["label"], weight_b[valid]))
    if not samples:
        raise ValueError("DF40 source-group bootstrap produced no draws containing both classes")
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"low": float(low), "high": float(high), "source_groups_paired": shared,
            "valid_resamples": len(samples)}


def native_scope_reports(run, jobs, rejected):
    from e1124_analysis import summarize as write_native_tables

    comparisons = {name: terms for name, terms in COMPARISONS.items()
                   if all(a in ARMS for pair in terms for a in pair)}
    complete = {}
    for fold in FOLDS:
        scoped = {}
        for arm in ARMS:
            for kind in ("train", "eval"):
                tag = model_task(kind, fold, arm)
                job = jobs[tag]
                if kind == "eval" and (fold, arm) in rejected:
                    job = {"status": "MISALIGNED"}
                scoped[model_task(kind, FULL, arm)] = job
        scoped["asset:paired"] = jobs[f"asset:{fold}"]
        scoped[f"mechanism:B00-input:{SEED}"] = jobs[f"fixed_update:{fold}:{SEED}"]
        if fold == FULL:
            scoped.update({key.replace("replay:", "mechanism:", 1): job
                           for key, job in jobs.items() if key.startswith("replay:")})
        scope = scope_dir(run, fold)
        if fold != FULL:
            from run_e1119 import save_queue

            save_queue(scope, scoped)
        complete[fold] = write_native_tables(scope, scoped, ARMS, SEED, PROTOCOL, comparisons=comparisons)
    return complete


def fixed_update_report(folder, rows, masks, ff_groups, labels, selected_weights):
    arms = {"B00": "B00", **FIXED_UPDATES}
    effects = [(mode, "B00") for mode in FIXED_UPDATES]
    effects.extend((("H8-off", "L8-off"), ("H8-matched", "L8-matched")))
    fixed_scores, output, comparisons = {}, [], []
    for fold in FOLDS:
        result = folder(f"fixed_update:{fold}:{SEED}")
        if result is None:
            continue
        base = folder(model_task("eval", fold, "B00"))
        register = read(result / "fixed_update.json")
        if base is None or register["baseline_evaluation"] != str(base):
            raise ValueError("Fixed-update report points to an unexpected B00 evaluation")
        paths = {mode: base if mode == "B00" else result / mode for mode in arms}
        for mode, results in register["datasets"].items():
            for dataset, metrics in results.items():
                output.append({"fold": fold, "rule": mode, "dataset": dataset,
                               **{k: metrics[k] for k in ("auc", "baseline_auc", "delta_pp",
                                                          "mean_abs_video_logit_change")}})
        if fold == FULL:
            for left, right in effects:
                points, samples = [], []
                for i, name in enumerate(INDEPENDENT):
                    a, b = rows(paths[left], name), rows(paths[right], name)
                    points.append(roc_auc_score(a["label"], a["prob_fake"]) -
                                  roc_auc_score(b["label"], b["prob_fake"]))
                    samples.append(paired_samples(a, b, np.random.default_rng(SEED + i)))
                comparisons.append({"comparison": f"{left}-{right}", "scope": "fixed_update_full_six",
                                    **estimates(mean(points), np.mean(samples, axis=0))})
            continue
        for mode, path in paths.items():
            grouped, values = ff_scores(rows(path, TRAIN_DS), masks[fold])
            if not np.array_equal(grouped, ff_groups):
                raise ValueError("Fixed-update replay changed the registered FF++ source groups")
            real, fake = values["FF-real"], values[fold]
            fixed_scores[fold, mode] = (binary_auc(real, fake),
                                        auc_resamples(np.r_[real, fake], labels, selected_weights))
    for row in output:
        fold, mode = row["fold"], row["rule"]
        if row["dataset"] == TRAIN_DS and (fold, mode) in fixed_scores:
            held_out = fixed_scores[fold, mode][0]
            row["held_out_auc"] = held_out
            row["held_out_delta_pp"] = 100 * (held_out - fixed_scores[fold, "B00"][0])
    if all((fold, mode) in fixed_scores for fold in METHODS for mode in arms):
        for left, right in effects:
            points = [fixed_scores[f, left][0] - fixed_scores[f, right][0] for f in METHODS]
            samples = [fixed_scores[f, left][1] - fixed_scores[f, right][1] for f in METHODS]
            comparisons.append({"comparison": f"{left}-{right}", "scope": "fixed_update_four_held_out",
                                **estimates(mean(points), np.mean(samples, axis=0))})
    return output, comparisons


def summarize(run, jobs):
    def folder(key):
        job = jobs[key]
        return job["folder"] if job["status"] == "OK" else None

    @lru_cache(maxsize=36)
    def rows(directory, data):
        return load_rows(directory / data / "videos.npz")

    masks = {f: fold_manifest(run, f)["test"] for f in FOLDS}
    ff_groups = np.asarray([r["group"] for r in masks[FULL]["FF-real"]])
    groups, inverse = np.unique(ff_groups, return_inverse=True)
    group_weights = np.random.default_rng(SEED).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=2000)
    selected_weights = np.column_stack([group_weights[:, inverse], group_weights[:, inverse]])
    labels = np.repeat([0, 1], len(ff_groups))
    scored, checks, main, ff, rejected = {}, [], [], [], set()
    for fold in FOLDS:
        ref = folder(model_task("eval", fold, "B00"))
        train_ref = folder(model_task("train", fold, "B00"))
        if ref is None or train_ref is None:
            continue
        protocol = read(train_ref / "training_protocol.json")
        initial = read(train_ref / "lora_initial.json")
        warm = read(train_ref / "warm_state.json")
        reference = read(ref / "evaluation.json")["identities"]
        for arm in (*ARMS, "SeLop"):
            key = f"external:{fold}:{SEED}" if arm == "SeLop" else model_task("eval", fold, arm)
            eval_dir = folder(key)
            if eval_dir is None:
                continue
            result = read(eval_dir / "evaluation.json")
            aligned = result["identities"] == reference
            check = {"fold": fold, "arm": arm, "prediction_rows": aligned}
            train_dir = None if arm == "SeLop" else folder(model_task("train", fold, arm))
            if train_dir:
                current = read(train_dir / "training_protocol.json")
                check.update({k: current[k] == protocol[k] for k in PROTOCOL})
                check["lora_initial"] = read(train_dir / "lora_initial.json") == initial
                if (train_dir / "warm_state.json").is_file():
                    check["unconstrained_epoch0"] = read(train_dir / "warm_state.json") == warm
                expected = [read(train_ref / f"ff_val_epoch_{e}.json")["identities"] for e in range(11)]
                actual = [read(train_dir / f"ff_val_epoch_{e}.json")["identities"] for e in range(11)]
                check["validation_rows"] = actual == expected
                check["first_augmented_batch_per_epoch"] = all(
                    read(train_dir / f"train_input_epoch_{e}.json") ==
                    read(train_ref / f"train_input_epoch_{e}.json") for e in range(11))
                shadow = eval_dir / "ff_val_selected"
                if fold == FULL and not (shadow / "reuse.json").is_file():
                    check["shadow_rows"] = read(shadow / "evaluation.json")["identities"] == reference
            checks.append(check)
            if not all(v for k, v in check.items() if k not in ("fold", "arm")):
                rejected.add((fold, arm))
                continue
            grouped, by_method = ff_scores(rows(eval_dir, TRAIN_DS), masks[fold])
            if not np.array_equal(grouped, ff_groups):
                raise ValueError("FF++ source-group alignment changed across folds")
            for method in METHODS:
                auc = binary_auc(by_method["FF-real"], by_method[method])
                ff.append({"fold": fold, "arm": arm, "method": method, "held_out": fold == method, "auc": auc})
            matched = None if fold == FULL else binary_auc(by_method["FF-real"], by_method[fold])
            tested = result["datasets"]
            main.append({"fold": fold, "arm": arm, "seed": SEED, "held_out_auc": matched,
                         "seen_method_auc": mean(binary_auc(by_method["FF-real"], by_method[m])
                                                 for m in METHODS if m != fold),
                         "six_auc": mean(tested[d]["video_auc_fullpath"] for d in INDEPENDENT),
                         "cdf_auc": tested["Celeb-DF-v2"]["video_auc_fullpath"],
                         "ff_auc": tested[TRAIN_DS]["video_auc_fullpath"]})
            boot = None if fold == FULL else auc_resamples(
                np.r_[by_method["FF-real"], by_method[fold]], labels, selected_weights)
            scored[fold, arm] = (eval_dir, matched, boot)
    contrast = []
    for name, terms in COMPARISONS.items():
        if all((f, a) in scored for f in METHODS for pair in terms for a in pair):
            differences = [sum(scored[f, a][1] - scored[f, b][1] for a, b in terms) for f in METHODS]
            samples = [sum(scored[f, a][2] - scored[f, b][2] for a, b in terms) for f in METHODS]
            contrast.append({"comparison": name, "scope": "four_held_out_methods",
                             **estimates(mean(differences), np.mean(samples, axis=0))})
            if name.startswith("F-within-"):
                for family, folds in FAMILIES.items():
                    positions = [METHODS.index(fold) for fold in folds]
                    group_result = estimates(mean(differences[i] for i in positions),
                                             np.mean([samples[i] for i in positions], axis=0))
                    contrast.append({"comparison": name, "scope": f"held_out_{family}", **group_result})
        if "SeLop" in {arm for pair in terms for arm in pair} and all(
                (FULL, a) in scored for pair in terms for a in pair):
            points, indices = [], []
            for d in INDEPENDENT:
                pairs = [(rows(scored[FULL, a][0], d), rows(scored[FULL, b][0], d)) for a, b in terms]
                points.append(sum(roc_auc_score(a["label"], a["prob_fake"]) -
                                  roc_auc_score(b["label"], b["prob_fake"]) for a, b in pairs))
                indices.append(sum(paired_samples(a, b, np.random.default_rng(SEED + INDEPENDENT.index(d)))
                                   for a, b in pairs))
            contrast.append({"comparison": name, "scope": "full_training_six_datasets",
                             **estimates(mean(points), np.mean(indices, axis=0))})
    family = sorted((r for r in contrast if r["scope"] == "four_held_out_methods"
                     and r["comparison"] in ATTRIBUTION), key=lambda r: r["p"])
    if len(family) == len(ATTRIBUTION):
        previous = 0
        for i, result in enumerate(family):
            previous = max(previous, min(1.0, (len(family) - i) * result["p"]))
            result["p_holm"] = previous
    replays = {arm: folder(f"replay:{arm}:{SEED}") for arm in ("B00", "L1")}
    if all(replays.values()):
        readouts = {arm: read(path / "replay.json") for arm, path in replays.items()}
        for mode in ("real", "random", "attenuated"):
            values, points = [], []
            for index, d in enumerate(INDEPENDENT):
                ds = {a: (rows(p / mode, d), rows(p / "full", d)) for a, p in replays.items()}
                points.append({a: readouts[a]["readouts"][mode]["datasets"][d]["delta_pp"] / 100
                               for a in ds})
                values.append({a: paired_samples(*pair, np.random.default_rng(SEED + index))
                               for a, pair in ds.items()})
            for arm in (*replays, "B00-L1"):
                single = arm in replays
                point = mean(v[arm] if single else v["B00"] - v["L1"] for v in points)
                sample = np.mean([v[arm] if single else v["B00"] - v["L1"] for v in values], axis=0)
                contrast.append({"comparison": mode + "-full", "scope": f"replay_{arm}",
                                 **estimates(point, sample)})
    df40_results, external_ref = [], None
    for arm in ("B00", "H8", "S-M", "SeLop"):
        path = folder(f"df40:{arm}:{SEED}")
        if path is None:
            continue
        model = read(path / "evaluation.json")
        if external_ref is None:
            external_ref = model["identities"]
        check = model["identities"] == external_ref
        checks.append({"fold": "DF40", "arm": arm, "prediction_rows": check})
        if check:
            aucs = {name: model["datasets"][name]["video_auc_fullpath"] for name in DF40}
            settings = read(run / "settings.json")
            slices = read(settings["df40_manifest"])["slices"]
            for name, auc in aucs.items():
                df40_results.append({"arm": arm, "slice": name, "value": auc, "metric": "auc",
                                     "deduplication": slices[name]["deduplication"],
                                     "num_videos": model["datasets"][name]["num_videos"]})
            pairs = [(f"{m}-CDF", f"{m}-FF") for m in ("SimSwap", "BlendFace")]
            pairs.extend((f"BlendFace-{x}", f"SimSwap-{x}") for x in ("FF", "CDF"))
            for first, second in pairs:
                interval = source_interval(rows(path, first), rows(path, second),
                                           slices[first]["records"], slices[second]["records"])
                df40_results.append({"arm": arm, "slice": f"{first} minus {second}",
                                     "value": aucs[first] - aucs[second], "metric": "auc_difference",
                                     **interval})
    fixed_rows, fixed_contrasts = fixed_update_report(folder, rows, masks, ff_groups, labels, selected_weights)
    contrast.extend(fixed_contrasts)
    capability_rows, capability_datasets = [], []
    for key in jobs:
        kind, tag, *_ = key.split(":")
        directory = folder(key)
        if kind not in CAPABILITIES or directory is None:
            continue
        fold = model_scope(tag)[0] if kind == "student_eval" else tag
        baseline_dir = folder(model_task("eval", fold, "B00"))
        anchor = read(baseline_dir / "evaluation.json")
        anchor_six = anchor["independent_video_auc_mean_fullpath"]
        base_ff = rows(baseline_dir, TRAIN_DS)
        if fold != FULL:
            _, groups = ff_scores(base_ff, masks[fold])
            anchor_held_out = binary_auc(groups["FF-real"], groups[fold])
        for item in read(directory / "comparison.json"):
            if item["fold"] != fold:
                raise ValueError("Capability report fold disagrees with its task")
            detail = item.pop("datasets")
            six = item["independent_video_auc_mean_fullpath"]
            held_out = item["held_out_auc"]
            item["analysis"] = kind
            item["delta_same_seed_B00_pp"] = 100 * (six - anchor_six) if six is not None else None
            item["held_out_delta_pp"] = (100 * (held_out - anchor_held_out)
                                         if fold != FULL and held_out is not None else None)
            capability_rows.append(item)
            for dataset, metrics in detail.items():
                capability_datasets.append({
                    **{k: item[k] for k in ("analysis", "fold", "arm", "seed", "protocol")},
                    "dataset": dataset, **metrics,
                })
    table(run / "capabilities.csv", capability_rows)
    table(run / "capability_datasets.csv", capability_datasets)
    for name, items in (("fold_summary", main), ("ffpp_methods", ff),
                        ("e1201_alignment", checks), ("contrasts", contrast), ("df40", df40_results),
                        ("fixed_update", fixed_rows)):
        table(run / f"{name}.csv", items)
    bad = [k for k, state in jobs.items() if state["status"] != "OK"]
    aligned = all(all(value for k, value in item.items() if k not in ("arm", "fold")) for item in checks)
    scopes = native_scope_reports(run, jobs, rejected)
    complete = not bad and aligned and all(scopes.values())
    atomic_json(run / "e1201_completion.json", {
        "status": "COMPLETE" if complete else "INCOMPLETE", "native_scopes_complete": scopes,
        "protocol_aligned": bool(checks) and aligned, "incomplete_tasks": bad,
        "model_rows": len(main), "df40_auc_rows": sum(item["metric"] == "auc" for item in df40_results),
        "fixed_update_dataset_rows": len(fixed_rows), "capability_rows": len(capability_rows),
    })
    return complete
