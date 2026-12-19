"""Video-level comparison with paired cluster or stratified bootstrap draws."""

from collections import defaultdict
import csv
import numpy as np
from e1201_protocol import FULL, METHODS, read, SEED
from run_g25 import TRAIN_DS
from g21.io import atomic_json, atomic_text
from dynamics import write_csv
from protocol import SIX, Job


def ff_draws(y, group, p, weights):
    # Pre-aggregate all pairwise wins by unordered source pair before resampling.
    y = y.astype(bool)
    a, b = p[y], p[~y]
    count = weights.shape[1]
    key = group[y, None] * count + group[None, ~y]
    wins = (a[:, None] > b) + 0.5 * (a[:, None] == b)
    tab = np.bincount(
        key.ravel(), weights=wins.ravel(), minlength=count * count
    ).reshape(count, count)
    denom = (weights @ np.bincount(group[y], minlength=count)) * (
        weights @ np.bincount(group[~y], minlength=count)
    )
    return ((weights @ tab) * weights).sum(1) / denom


def external_draws(y, p, rng):
    # Resampling counts shared across models by resetting the generator for each arm.
    y = y.astype(bool)
    n, m = int(y.sum()), int((~y).sum())
    order = np.argsort(p[~y])
    sorted_real = p[~y][order]
    left = np.searchsorted(sorted_real, p[y], "left")
    h = np.searchsorted(sorted_real, p[y], "right")
    out = []
    for _ in range(40):
        a = rng.multinomial(m, np.full(m, 1 / m), size=50)[:, order]
        b = rng.multinomial(n, np.full(n, 1 / n), size=50)
        cum = np.pad(a.cumsum(1), ((0, 0), (1, 0)))
        out.append((b * (cum[:, left] + cum[:, h])).sum(1) / (2 * m * n))
    return np.concatenate(out)


def bootstrap(args, job, point, file):
    dest = file.with_suffix(".bootstrap.npz")
    if dest.exists():
        with np.load(dest) as x:
            return dict(x)
    from dynamics import write_npz

    def labels(ds):
        return np.array(read(args.out / "inputs/eval" / (ds + ".json"))["labels"])

    with np.load(file, allow_pickle=False) as d:
        y = labels(TRAIN_DS)
        group, g = np.unique(d["ff_group"], return_inverse=True)
        if len(group) != 70:
            raise ValueError("FF++ group identity")
        w = np.random.default_rng(SEED).multinomial(70, np.full(70, 1 / 70), size=2000)
        from protocol import SPLITS

        out = {}
        for name, methods in [
            ("target", SPLITS[job.fold][1]),
            *[(k, (k,)) for k in METHODS],
        ]:
            keep = np.isin(d["ff_method"], ["FF-real", *methods])
            out[name] = ff_draws(y[keep], g.reshape(-1)[keep], d[TRAIN_DS][keep], w)
        if job.fold == FULL:
            for i, ds in enumerate(SIX):
                out[ds] = external_draws(
                    labels(ds), d[ds], np.random.default_rng(SEED + i + 1)
                )
            out["six"] = np.mean([out[ds] for ds in SIX], axis=0)
    write_npz(dest, **out)
    return out


def write_report(args, jobs):
    results = []
    means = {}
    draws = {}
    history = {}
    missing = []
    mismatch = []
    curve_summary = []
    geometry = []
    for job in jobs:
        dest = args.out / job.key
        if not (dest / "complete.json").is_file():
            missing.append(job.key)
            continue
        rows = read(dest / "complete.json")
        h = read(dest / "history.json")
        history[job] = h
        extra = dict(seed=job.seed, fold=job.fold, arm=job.arm)
        results.extend(dict(**extra, **row) for row in rows)
        with (dest / "geometry.csv").open(encoding="utf8") as stream:
            geometry.extend(dict(**extra, **r) for r in csv.DictReader(stream))
        for point in ("cdf", "e10"):
            with (dest / f"curves_{point}.csv").open(encoding="utf8") as stream:
                curves = defaultdict(list)
                for row in csv.DictReader(stream):
                    curves[row["method"], row["scale"]].append(row)
                for (method, scale), values in curves.items():
                    curve_summary.append(
                        dict(
                            **extra,
                            point=point,
                            method=method,
                            scale=scale,
                            mean_variance=np.mean(
                                [float(v["variance"]) for v in values]
                            ),
                            slope_variance=np.mean(
                                [float(v["slope_variance"]) for v in values[:-1]]
                            ),
                            increasing=values[0]["increasing"],
                            curvature=values[0]["curvature"],
                        )
                    )

        for point in sorted({r["point"] for r in rows}):
            metric = {
                r["subset"] if r["dataset"] == TRAIN_DS else r["dataset"]: r[
                    "video_auc"
                ]
                for r in rows
                if r["point"] == point
            }
            if job.fold == FULL:
                metric["six"] = np.mean([metric[d] for d in SIX])
            key = job.seed, job.fold, job.arm, point
            means[key] = metric
            if point in ("cdf", "e10"):
                draws[key] = bootstrap(args, job, point, dest / (point + ".npz"))
    if not results:
        return missing
    write_csv(args.out / "scores.csv", results)
    write_csv(args.out / "geometry.csv", geometry)
    write_csv(args.out / "curves.csv", curve_summary)
    for job, h in history.items():
        if job.legacy or job.arm.startswith("B"):
            continue
        ref = history.get(Job(job.seed, job.fold, "M00"))
        if ref and (
            ref["initial"] != h["initial"]
            or [e["main_hash"] for e in h["epochs"]]
            != [e["main_hash"] for e in ref["epochs"]]
        ):
            mismatch.append(job.key)
    atomic_json(
        args.out / "stream_check.json", dict(mismatches=mismatch, missing=missing)
    )
    for seed, arm, point in sorted({(s, a, p) for s, f, a, p in means}):
        keys = [(seed, f, arm, point) for f in METHODS]
        if all(k in means for k in keys):
            key = seed, "LOO", arm, point
            means[key] = {"target": np.mean([means[k]["target"] for k in keys])}
            if keys[0] in draws:
                draws[key] = {
                    "target": np.mean([draws[k]["target"] for k in keys], axis=0)
                }
    comparisons = []
    summary = []
    seeds = defaultdict(list)
    for key, metric in sorted(means.items()):
        seed, fold, arm, point = key
        base = Job(seed, fold, arm).baseline
        controls = {base}
        if arm == "M03":
            controls.update(["M01", "M02", "M04", "C_shared"])
        if arm == "M06":
            controls.update(["M03", "C_shared"])
        if arm.startswith("E") or arm == "M07":
            controls.update(["M03", "M07", "E01"])
        if arm.startswith("D"):
            controls.add("M05")
        if arm.startswith("B"):
            controls.add("M00")
        if arm == "B04":
            controls.update(["B03", "M00"])
        if arm == "E20":
            controls.add("E20_edit")
        if arm in ("M05", "M06"):
            controls.add("D_fisher")
        if arm.startswith("C_"):
            controls.add("M03")
        if arm == "B03":
            controls.add("B02")
        if arm in ("B02", "B05"):
            controls.add("B01" if arm == "B02" else "B02")
        for ds, score in metric.items():
            if ds not in ("target", "six", *SIX, *METHODS):
                continue
            common = dict(seed=seed, fold=fold, arm=arm, point=point, metric=ds)
            if ds in ("target", "six"):
                summary.append(dict(**common, auc=score))
            if key not in draws:
                continue
            seeds[fold, arm, point, ds].append(score)
            for control in sorted(controls - {arm}):
                other = (seed, fold, control, point)
                if other not in draws:
                    continue
                diff = draws[key][ds] - draws[other][ds]
                lo, hi = np.quantile(diff, [0.025, 0.975]) * 100
                comparisons.append(
                    dict(
                        **common,
                        control=control,
                        delta_pp=(score - means[other][ds]) * 100,
                        low=lo,
                        high=hi,
                    )
                )
    write_csv(args.out / "summary.csv", summary)
    if comparisons:
        write_csv(args.out / "comparisons.csv", comparisons)
    repeated = [
        dict(
            fold=f,
            arm=a,
            point=p,
            metric=d,
            n=len(v),
            mean=np.mean(v),
            sd=np.std(v, ddof=1),
        )
        for (f, a, p, d), v in seeds.items()
        if len(v) > 1
    ]
    if repeated:
        write_csv(args.out / "seeds.csv", repeated)
    html = [
        "<!doctype html><meta charset=utf-8><title>E1219</title><style>body{font:16px system-ui;max-width:1100px;margin:40px auto}th,td{padding:5px 12px;text-align:right;border-bottom:1px solid #ddd}</style>",
        f"<h1>E1219 · {len(history)} / {len(jobs)} 完成</h1><p>主流核对异常 {len(mismatch)} 项。视频 AUC %，CDF 选点与固定末轮分别报告。</p>",
    ]
    for name in [
        "full_status.json",
        "scores.csv",
        "geometry.csv",
        "curves.csv",
        "summary.csv",
        "comparisons.csv",
        "seeds.csv",
        "stream_check.json",
        "inputs/coverage.csv",
    ]:
        if (args.out / name).exists():
            html.append(f'<a href="{name}">{name}</a> ')
    html.append(
        "<table><tr><th>种子</th><th>划分</th><th>方法</th><th>CDF 选点</th><th>末轮</th><th>六库 CDF</th><th>六库末轮</th><th>机制</th></tr>"
    )
    for job in sorted(history):
        values = []
        for ds in ("target", "six"):
            for point in ("cdf", "e10"):
                score = means[(*job, point)].get(ds)
                values.append("—" if score is None else f"{100 * score:.2f}")
        html.append(
            f"<tr><td>{job.seed}</td><td>{job.fold}</td><td>{job.arm}</td>"
            + "".join(f"<td>{s}</td>" for s in values)
            + f'<td><a href="{job.key}/geometry.csv">配对</a> <a href="{job.key}/curves_cdf.csv">曲线</a></td></tr>'
        )
    atomic_text(args.out / "index.html", "\n".join(html + ["</table>"]))
    return missing
