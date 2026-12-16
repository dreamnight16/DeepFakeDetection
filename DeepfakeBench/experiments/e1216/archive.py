"""Exact E1205 paired response diagnostics, independent of local RGB availability."""

from itertools import combinations
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from e1201_protocol import METHODS, FULL, TRAIN_DS, read, canonical, group_key
from g21.io import file_digest
from replay import cdf_source, cdf_reference_meta
from dynamics import write_csv

NAMES = dict(zip(METHODS, ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")))


def attempt(root, fold):
    for p in sorted(
        (root / "methods" / fold / "B00" / "seed1024").glob("attempt_*"), reverse=True
    ):
        if (p / "training.json").exists() and read(p / "task.json")["status"] == "OK":
            rec = cdf_source(root / "registry", fold, p)
            if cdf_reference_meta(rec) is None:
                raise FileNotFoundError(p / "eval_cdf/checkpoint.json")
            return rec
    raise FileNotFoundError(f"No completed B00 for {fold} in {root}")


def method(path):
    parts = canonical(path).split("/")
    if "original_sequences" in parts:
        return "FF-real"
    return next(k for k, v in NAMES.items() if v in parts)


def auc(r, f):
    return float(roc_auc_score(np.r_[np.zeros(len(r)), np.ones(len(f))], np.r_[r, f]))


def rank_auc(r, f):
    diff = f[:, None] - r
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / diff.size)


def stats(y, p, video):
    ids, j = np.unique(video, return_inverse=True)
    count = np.bincount(j)
    label = np.bincount(j, weights=y) / count
    if not np.isin(label, [0, 1]).all():
        raise ValueError("mixed video labels")
    s = np.bincount(j, weights=p) / count
    fp, tp, _ = roc_curve(label, s)
    return dict(
        videos=len(ids),
        frame_auc=float(roc_auc_score(y, p)),
        video_auc=float(roc_auc_score(label, s)),
        tpr_fpr01=float(tp[fp <= 0.01].max()),
    )


def archive(root, out):
    rows = []
    detail = []
    provenance = {}
    for fold in (*METHODS, FULL):
        rec = attempt(root, fold)
        file = Path(rec["reference_dir"]) / TRAIN_DS / "frames.npz"
        provenance[fold] = [str(file), file_digest(file), rec["checkpoint_sha256"]]
        with np.load(file, allow_pickle=False) as data:
            by = {}
            for path, y, logit, p in zip(
                data["path"], data["labels"], data["global_log_odds"], data["cls_prob"]
            ):
                m = method(path)
                if bool(y) != (m != "FF-real"):
                    raise ValueError(path)
                v, t = canonical(path).split("/")[-2:]
                frames = by.setdefault(m, {}).setdefault(v, {})
                i = int(Path(t).stem)
                if i in frames:
                    raise ValueError(path)
                frames[i] = (logit, p)
        for m in METHODS if fold == FULL else [fold]:
            keys = sorted(by[m])
            if len(keys) != 140 or len({group_key(v) for v in keys}) != 70:
                raise ValueError(m)

            def matrix(source, names):
                mat = np.array(
                    [[source[v][k] for k in sorted(source[v])] for v in names],
                    dtype=float,
                )
                if mat.shape != (140, 8, 2) or not np.isfinite(mat).all():
                    raise ValueError("invalid FF++ archive")
                return mat

            f = matrix(by[m], keys)
            a, b = [
                matrix(by["FF-real"], [v.split("_")[i] for v in keys]) for i in (0, 1)
            ]
            for j, score in enumerate(("logit", "probability")):
                x, z = a[:, :, j].mean(1), f[:, :, j].mean(1)
                refs = []
                for ix in combinations(range(8), 4):
                    iy = sorted(set(range(8)) - set(ix))
                    r, h = a[:, ix, j].mean(1), f[:, ix, j].mean(1)
                    refs.append(
                        [
                            rank_auc(r - c, h - c)
                            for c in (0, a[:, iy, j].mean(1), b[:, iy, j].mean(1))
                        ]
                    )
                base, own, other = np.mean(refs, axis=0)
                rows.append(
                    dict(
                        fold=fold,
                        method=m,
                        score=score,
                        auc8=auc(x, z),
                        wins=int(sum(z > x)),
                        both_best=max(int(sum((x < t) & (z >= t))) for t in z),
                        corr=np.corrcoef(x, z)[0, 1],
                        other_corr=np.corrcoef(b[:, :, j].mean(1), z)[0, 1],
                        auc4=base,
                        own4=own,
                        other4=other,
                    )
                )
                for v, r, h in zip(keys, x, z):
                    detail.append(
                        dict(
                            fold=fold,
                            method=m,
                            score=score,
                            group=group_key(v),
                            video=v,
                            real=r,
                            fake=h,
                            delta=h - r,
                        )
                    )
    write_csv(out / "references.csv", rows)
    write_csv(out / "paired_videos.csv", detail)
    return provenance
