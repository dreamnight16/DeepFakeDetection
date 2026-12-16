"""Reference-only tests, matched shifts, order interventions, and replay joins."""

import csv
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from dynamics import write_csv, write_npz
from archive import auc
from observations import transform, aligned, features, batches
from study import b00_scores
from e1201_protocol import canonical
from g21.io import atomic_json

OPS = [
    "jpeg95",
    "jpeg75",
    "jpeg50",
    "jpeg30",
    "jpeg15",
    "size160",
    "size112",
    "size80",
    "size56",
    "blur1",
    "blur2",
    "blur4",
    "gray",
    "crop",
    "light",
    "hide_core",
    "hide_outer",
]


def evidence(study, base, align, norm):
    rows = []
    ix = study.te
    # Same JPEG-matched test population; no source digest for the zero-bit arm.
    _, _, net = study.models["z_G_direct"]
    df, dn = [
        net.score(study.z(data, "z", ix)).detach().cpu().numpy()
        for data in (base, norm)
    ]
    rows.append(
        dict(key="G_direct", bits=0, auc=auc(dn, df), normal=dn.mean(), fake=df.mean())
    )
    for key in ["z", "inner", "outer", "cls8", "relations"]:
        a = study.z(align, key, ix).cpu().numpy()
        b = study.z(base, key, ix).cpu().numpy()
        c = study.z(norm, key, ix).cpu().numpy()
        rng = np.random.default_rng(study.seed)
        proj = rng.normal(size=(a.shape[1], 1024)).astype("f")
        x, y, z = [np.packbits(v @ proj >= 0, axis=1) for v in [a, b, c]]
        for budget in (16, 32, 64, 128, 256, 1024):

            def dist(q):
                return np.unpackbits((x ^ q)[:, : budget // 8], axis=1).mean(1)

            rows.append(
                dict(
                    key=key,
                    bits=budget,
                    auc=auc(dist(z), dist(y)),
                    normal=float(dist(z).mean()),
                    fake=float(dist(y).mean()),
                )
            )
        dn, df = [np.linalg.norm(v - a, axis=1) for v in [c, b]]
        rows.append(
            dict(
                key=key,
                bits="full_embedding",
                auc=auc(dn, df),
                normal=dn.mean(),
                fake=df.mean(),
            )
        )
    write_csv(study.out / "trusted.csv", rows)


def early(args, fold, study, data):
    file = args.previous / "early" / fold / "frames.csv"
    with file.open(encoding="utf-8-sig") as stream:
        log = list(csv.DictReader(stream))
    idx = {r["path"]: i for i, r in enumerate(study.rows)}
    ids = np.array([idx[canonical(r["path"])] for r in log])
    if any(study.rows[i]["split"] != "train" for i in ids):
        raise ValueError("early replay not train")
    z = study.z(data, "relations", ids).cpu().numpy()
    groups = np.unique(
        [canonical(r["path"]).rsplit("/", 1)[0] for r in log], return_inverse=True
    )[1].reshape(-1)

    def center(v):
        return v - (np.bincount(groups, weights=v) / np.bincount(groups))[groups]

    output = []
    for k in log[0]:
        if not k.startswith("logit_"):
            continue
        y = np.array([float(row[k]) for row in log])
        for m in sorted(set(r["method"] for r in log)):
            ix = np.array([r["method"] == m for r in log])
            for name, x in zip([n for n in study.models if n.startswith("A_")], z.T):
                output.append(
                    dict(
                        step=k,
                        method=m,
                        arm=name,
                        n=int(ix.sum()),
                        rho=spearmanr(-x[ix], y[ix])[0],
                        within_video=spearmanr(-center(x)[ix], center(y)[ix])[0],
                    )
                )
    write_csv(study.out / "early.csv", output)


def grouped(delta, groups, seed):
    _, idx = np.unique(groups, return_inverse=True)
    idx = idx.reshape(-1)
    v = np.bincount(idx, weights=delta) / np.bincount(idx)
    rng = np.random.default_rng(seed)
    lo, hi = np.quantile(rng.choice(v, (2000, len(v))).mean(1), [0.025, 0.975])
    p = (
        1 + sum(abs((rng.choice([-1, 1], (2000, len(v))) * v).mean(1)) >= abs(v.mean()))
    ) / 2001
    return dict(groups=len(v), mean=v.mean(), ci_low=lo, ci_high=hi, sign_flip_p=p)


def observe(args, cfg, model, study, images):
    data = features(args, model, cfg, images)
    score = study.predict(data, b00_scores(args, cfg, model, images))
    return data, {
        k: v
        for k, v in score.items()
        if k.startswith("A_")
        or k
        in [
            "B00",
            "z_CE",
            "z_time",
            "z_TS4",
            "z_H_difference",
            "relations_TS4",
            "F_outer",
        ]
    }


def grid(args, cfg, model, study, rgb):
    ix = study.te
    a = aligned(rgb, [study.pairs[i] for i in ix])
    b = aligned(rgb, [study.pairs[i] for i in ix], True)
    paths = np.array([study.pairs[i]["path"] for i in ix])
    methods = np.array([study.pairs[i]["method"] for i in ix])
    groups = study.groups[ix]
    curves = []
    detail = {}
    for op in ["raw", "jpeg75", "jpeg30", "size112"]:
        series = {}
        for j in range(5):
            x = np.rint((1 - j / 4) * a.astype("f") + (j / 4) * b.astype("f")).astype(
                "uint8"
            )
            if op != "raw":
                x = transform(x, op)
            _, s = observe(args, cfg, model, study, x)
            for k, v in s.items():
                series.setdefault(k, []).append(v)
        for k, v in series.items():
            z = np.stack(v)
            detail[op + "_" + k] = z
            raw = detail["raw_" + k]
            for m in sorted(set(methods)):
                mask = methods == m
                diff = np.diff(z[:, mask], axis=0)
                for kind, d in [
                    ("edit", z[-1] - z[0]),
                    ("normal", z[0] - raw[0]),
                    ("interaction", z[-1] - z[0] - raw[-1] + raw[0]),
                ]:
                    curves.append(
                        dict(
                            arm=k,
                            method=m,
                            op=op,
                            contrast=kind,
                            length=np.abs(diff).sum(0).mean(),
                            curvature=np.abs(np.diff(diff, axis=0)).sum(0).mean(),
                            rising=(diff > 0).mean(),
                            peak=(np.abs(diff).argmax(0) + 0.5).mean() / 4,
                            **grouped(d[mask], groups[mask], study.seed),
                        )
                    )
    write_csv(study.out / "grid.csv", curves)
    write_npz(study.out / "trajectories.npz", path=paths, **detail)


def degradation(args, cfg, model, study, rgb):
    # D0-D3 use the same aligned endpoints, fit only the linear readout.
    train = study.tr
    test = study.te
    ix = np.r_[train, test]
    a = aligned(rgb, [study.pairs[i] for i in ix])
    b = aligned(rgb, [study.pairs[i] for i in ix], True)
    y = np.tile([0, 1], len(ix))
    use = np.arange(len(y)) < 2 * len(train)

    def fit_head(x, y):
        return make_pipeline(
            StandardScaler(), LogisticRegression(C=0.01, max_iter=1000)
        ).fit(x, y)

    rows = []
    for op in ["raw", *OPS]:
        cache = study.out / ("D_" + op + ".npz")
        if not cache.exists():
            values = []
            native = []
            for ids in batches(np.arange(len(ix)), args.batch_size):
                sample = np.stack([a[ids], b[ids]], axis=1).reshape(-1, *a.shape[1:])
                if op != "raw":
                    sample = transform(sample, op)
                values.append(features(args, model, cfg, sample, False)["z"])
                native.append(b00_scores(args, cfg, model, sample))
            write_npz(cache, z=np.concatenate(values), b00=np.concatenate(native))
        with np.load(cache) as data:
            x = data["z"].astype("f")
            score = data["b00"][~use]
        matched = fit_head(x[use], y[use])
        if op == "raw":
            base = matched
            raw = x[use]
        switch = np.repeat(np.arange(len(raw) // 2) % 2 == 0, 2)
        mixed = fit_head(np.where(switch[:, None], x[use], raw), y[use])
        for label, s in [
            ("B00", score),
            ("fixed", base.decision_function(x[~use])),
            ("matched", matched.decision_function(x[~use])),
            ("mixed", mixed.decision_function(x[~use])),
        ]:
            rows.append(
                dict(
                    op=op,
                    head=label,
                    frame_auc=auc(s[::2], s[1::2]),
                    paired=(s[1::2] > s[::2]).mean(),
                )
            )
    write_csv(study.out / "degradation.csv", rows)


def order(args, cfg, model, study, rgb):
    # Controlled replacement operator with a fixed donor and soft elliptical mask.
    ids = study.te
    a = aligned(rgb, [study.pairs[i] for i in ids])
    b = aligned(rgb, [study.pairs[i] for i in ids], True)
    y, x = np.mgrid[-1 : 1 : complex(a.shape[1]), -1 : 1 : complex(a.shape[2])]
    mask = np.clip((1 - (x / 0.60) ** 2 - (y / 0.74) ** 2) * 5, 0, 1).astype("f")[
        None, :, :, None
    ]

    def replace(x):
        return np.rint(x * (1 - mask) + b * mask).astype("uint8")

    rows = []
    for op in ["jpeg75", "jpeg30", "size112", "blur2", "gray"]:
        left = transform(replace(a), op)
        right = replace(transform(a, op))
        u, s = observe(args, cfg, model, study, left)
        v, t = observe(args, cfg, model, study, right)
        for k in s:
            rows.append(
                dict(
                    op=op,
                    arm=k,
                    feature_l2=np.linalg.norm(
                        u["z"].astype("f") - v["z"], axis=1
                    ).mean(),
                    **grouped(s[k] - t[k], study.groups[ids], study.seed),
                )
            )
    write_csv(study.out / "order_proxy.csv", rows)
    if args.history:
        import cv2

        sets = {}

        def read_rgb(p):
            x = cv2.imread(str(args.history.parent / p))
            if x is None or x.shape != a.shape[1:]:
                raise ValueError(p)
            return x[:, :, ::-1]

        with args.history.open(encoding="utf-8-sig") as stream:
            for item in csv.DictReader(stream):
                sets.setdefault(item["case"], []).append(item)
        if not sets:
            raise ValueError("empty history")
        result = []
        for case, items in sets.items():
            items.sort(key=lambda r: float(r["alpha"]))
            for key in ("after", "before", "sham"):
                _, s = observe(
                    args, cfg, model, study, np.stack([read_rgb(r[key]) for r in items])
                )
                for i, r in enumerate(items):
                    result.append(
                        dict(
                            case=case,
                            alpha=r["alpha"],
                            order=key,
                            **{k: v[i] for k, v in s.items()},
                        )
                    )
        write_csv(study.out / "order_observed.csv", result)
    atomic_json(
        study.out / "order.json",
        dict(
            proxy="fixed donor replacement",
            observed="provided" if args.history else "not supplied",
        ),
    )
