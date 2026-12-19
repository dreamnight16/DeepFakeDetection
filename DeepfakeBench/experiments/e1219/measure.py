"""Video metrics, three paired coordinates, source controls and 21-point curves."""

from pathlib import Path
import numpy as np
import torch
from scipy.special import expit, logit, ndtr
from sklearn.metrics import roc_curve, roc_auc_score
from run_g25 import TRAIN_DS, VAL_DS
from e1201_protocol import FULL, METHODS, group_key, read
from e1201_capabilities import source_loader
from observations import batches, logits, REAL
from protocol import SIX, SPLITS, POINTS
from fit import restore
from dynamics import write_npz, write_csv
from g21.io import digest, atomic_json
from archive import method


def measures(y, v):
    fp, tp, _ = roc_curve(y, v)
    return dict(
        video_auc=float(roc_auc_score(y, v)),
        tpr01=float(tp[fp <= 0.01].max()),
        videos=len(y),
    )


def geometry(a, b):
    c, d = (a + b) / 2, b - a
    scale = np.hypot(np.sqrt(2) * c.std(), d.std() / np.sqrt(2))
    if not np.isclose(scale**2, a.var() + b.var()):
        raise ArithmeticError("variance identity")
    q = d.mean() / c.std() if c.std() > 0 else None
    corr = np.corrcoef(a, b)[0, 1] if min(a.std(), b.std()) > 0 else None
    auc = roc_auc_score(np.repeat([0, 1], len(a)), np.r_[a, b])
    approx = ndtr(d.mean() / scale) if scale > 0 else 0.5
    return dict(
        mu_d=d.mean(),
        sd_d=d.std(),
        sd_c=c.std(),
        q=q,
        sd_real=a.std(),
        sd_fake=b.std(),
        paired=(d > 0).mean(),
        corr=corr,
        auc=auc,
        gaussian=approx,
        error=approx - auc,
        oracle=max(np.mean((a < t) & (b >= t)) for t in np.unique(b)),
    )


def pair_analysis(ids, z, p, seed):
    names = [Path(v).name for v in ids]
    groups = {name: group_key(name) for name in names if "_" in name}
    mapping = {x: g for g in groups.values() for x in g.split("_")}
    if len(mapping) != 140 or len(set(mapping.values())) != 70:
        raise ValueError("unexpected source groups")
    source = np.array([groups[n] if n in groups else mapping[n] for n in names])
    methods = np.array([method(v) for v in ids])
    rr = {n: i for i, n in enumerate(names) if methods[i] == REAL}
    out = []
    for m in METHODS:
        f = np.flatnonzero(methods == m)
        if len(f) != 140:
            raise ValueError(m)
        r, o = [np.array([rr[names[i].split("_")[k]] for i in f]) for k in [0, 1]]
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(r))
        perm = np.roll(order, 1)[np.argsort(order)]
        for coord, v in [
            ("mean_logit", z),
            ("prob", p),
            ("video_logit", logit(np.clip(p, 1e-8, 1 - 1e-8))),
        ]:
            for control, idx in [("same", r), ("other", o), ("random", r[perm])]:
                out.append(
                    dict(
                        method=m, coord=coord, control=control, **geometry(v[idx], v[f])
                    )
                )
    return methods, source, out


@torch.no_grad()
def curves(data, model, dest, point):
    # Input interpolation before normalization is equivalent to this linear path.
    scores = []
    for pairs in batches(data.test, 32):
        a, b = data.tensors(pairs)
        scores.append(
            torch.stack([logits(model, torch.lerp(a, b, j / 20)) for j in range(21)], 1)
            .cpu()
            .numpy()
        )
    z = np.concatenate(scores).astype(float)
    if not np.isfinite(z).all():
        raise ValueError("nonfinite curve")
    vids = np.array([str(Path(p["path"]).parent) for p in data.test])
    write_npz(
        dest / f"curves_{point}.npz",
        logit=z.astype("f"),
        fake=np.array([p["fake"] for p in data.test]),
    )
    output = []
    for m in METHODS:
        use = np.array([p["method"] == m for p in data.test])
        names, j = np.unique(vids[use], return_inverse=True)
        j = j.reshape(-1)
        for scale, values in [("logit", z[use]), ("prob", expit(z[use]))]:
            u = np.zeros((len(names), 21))
            np.add.at(u, j, values)
            u /= np.bincount(j)[:, None]
            slope = np.diff(u, axis=1) * 20
            curvature = np.abs(np.diff(slope, axis=1)).sum(1)
            for i in range(21):
                output.append(
                    dict(
                        method=m,
                        scale=scale,
                        t=i / 20,
                        videos=len(u),
                        mean=u[:, i].mean(),
                        variance=u[:, i].var(),
                        mean_slope=slope[:, i].mean() if i < 20 else None,
                        slope_variance=slope[:, i].var() if i < 20 else None,
                        increasing=(slope > 0).mean(),
                        curvature=curvature.mean(),
                    )
                )
    write_csv(dest / f"curves_{point}.csv", output)


@torch.no_grad()
def infer(model, cfg, dataset, registry):
    loader = source_loader(cfg, dataset=dataset)
    paths = []
    labels = []
    zs = []
    for batch in loader:
        paths.extend(batch["path"])
        labels.extend(batch["label"].tolist())
        zs.append(logits(model, batch["image"].cuda()).cpu().numpy())
    z = np.concatenate(zs)
    if not np.isfinite(z).all() or len(set(paths)) != len(paths):
        raise ValueError(dataset)
    ids, j = np.unique([str(Path(k).parent) for k in paths], return_inverse=True)
    j = j.reshape(-1)
    n = np.bincount(j)
    y = np.bincount(j, weights=labels) / n
    if not np.isin(y, [0, 1]).all():
        raise ValueError("mixed video labels")
    identity = digest([paths, labels])
    from filelock import FileLock

    file = registry / (dataset + ".json")
    with FileLock(str(file) + ".lock"):
        if file.exists():
            if read(file)["identity"] != identity:
                raise ValueError("changed frame paths: " + dataset)
        else:
            atomic_json(
                file,
                dict(
                    identity=identity,
                    ids=ids.tolist(),
                    labels=y.astype(int).tolist(),
                    frames=paths if dataset == TRAIN_DS else None,
                ),
            )
    p = expit(z)
    return (
        ids,
        y,
        np.bincount(j, weights=z) / n,
        np.bincount(j, weights=p) / n,
        z,
        float(roc_auc_score(labels, p)),
    )


def evaluate(data, job, dest, model, states):
    results = []
    geometry_rows = []
    model.eval()
    folder = data.root / "eval"
    folder.mkdir(exist_ok=True)
    for point in ["cdf", *(f"e{i}" for i in POINTS)]:
        point_file = dest / (point + ".json")
        if point_file.exists() and point_file.with_suffix(".npz").exists():
            record = read(point_file)
        else:
            if point not in states:
                raise ValueError(f"missing adapter for {point}")
            restore(model, states[point])
            print(f"{job.key} evaluating {point}", flush=True)
            scores = {}
            metrics = []
            pairs = []
            for dataset in [TRAIN_DS, VAL_DS, *(SIX if job.fold == FULL else ())]:
                ids, y, z, p, frames, frame_auc = infer(model, data.ev, dataset, folder)
                scores[dataset] = p
                if dataset == TRAIN_DS:
                    methods, source, pairs = pair_analysis(ids, z, p, job.seed)
                    scores.update(
                        ff_method=methods, ff_group=source, ff_frame_logit=frames
                    )
                    for label, allowed in [
                        ("target", SPLITS[job.fold][1]),
                        *[(m, (m,)) for m in METHODS],
                    ]:
                        ix = np.isin(methods, [REAL, *allowed])
                        metrics.append(
                            dict(
                                dataset=dataset,
                                subset=label,
                                frame_auc=None,
                                **measures(y[ix], p[ix]),
                            )
                        )
                else:
                    metrics.append(
                        dict(
                            dataset=dataset,
                            subset="all",
                            frame_auc=frame_auc,
                            **measures(y, p),
                        )
                    )
            if point in ("cdf", "e10"):
                curves(data, model, dest, point)
            write_npz(dest / (point + ".npz"), **scores)
            record = dict(metrics=metrics, geometry=pairs)
            atomic_json(point_file, record)
        results.extend(dict(point=point, **m) for m in record["metrics"])
        geometry_rows.extend(dict(point=point, **g) for g in record["geometry"])
    write_csv(dest / "geometry.csv", geometry_rows)
    write_csv(dest / "scores.csv", results)
    return results
