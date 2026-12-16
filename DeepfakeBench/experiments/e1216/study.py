"""Fold-local fitting. No test inference requires a pairing or donor identity."""

from pathlib import Path
import numpy as np
import torch
from scipy.special import expit
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from g21.io import digest, atomic_json
from dynamics import write_csv, write_npz
from archive import stats
from observations import REAL, batches, frozen, logits, normalize
from paths import fit, ARMS, relation, path_metrics


def as_tensor(a):
    return torch.as_tensor(a, dtype=torch.float32, device="cuda")


def negative(mode, video, brightness, rng):
    if mode == "global":
        idx = rng.permutation(len(video))
        return np.roll(idx, 1)[np.argsort(idx)]
    idx = np.argsort(brightness if mode == "light" else video, kind="stable")
    neg = np.empty_like(idx)
    for group in (
        [idx]
        if mode == "light"
        else np.split(
            idx,
            np.flatnonzero(np.diff(np.unique(video, return_inverse=True)[1][idx])) + 1,
        )
    ):
        if len(group) < 2:
            raise ValueError("singleton observation")
        neg[group] = np.roll(group, 1)
    return neg


def standard(x):
    return x.mean(0), x.std(0, unbiased=False).clamp_min(0.001)


def membership(rows, phase, methods):
    return np.array(
        [r["split"] == phase and r["method"] in (REAL, *methods) for r in rows]
    )


def fold_data(rows, pairs, train, test):
    tr = np.array(
        [
            i
            for i, p in enumerate(pairs)
            if p["split"] == "train" and p["method"] in train
        ]
    )
    te = np.array(
        [i for i, p in enumerate(pairs) if p["split"] == "test" and p["method"] in test]
    )
    return (
        tr,
        te,
        np.array([p["fake"] for p in pairs]),
        np.array([p["real"] for p in pairs]),
    )


class Study:
    def __init__(self, args, rows, pairs, rgb, train, test, folder, seed):
        self.rows, self.pairs, self.out, self.seed = rows, pairs, folder, seed
        self.models = {}
        self.norms = {}
        self.reg = {}
        self.mechanism = {}
        self.tr, self.te, self.fake, self.real = fold_data(rows, pairs, train, test)
        self.ri = np.flatnonzero(membership(rows, "train", ()))
        self.ti = np.flatnonzero(membership(rows, "test", ()))
        self.test = membership(rows, "test", test)
        self.ids = np.array([r["video"] for r in rows])
        self.light = np.array([im[::12, ::12].mean() for im in rgb])
        self.groups = np.array([p["group"] for p in pairs])

    def learn(self, base, aligned, normal, edited, paired_fake, b00):
        tr, te, f, r = self.tr, self.te, self.fake, self.real
        rng = np.random.default_rng(self.seed)
        for key in base:
            self.norms[key] = standard(as_tensor(base[key][self.ri]))
        for a, b in [("inner", "outer"), ("top", "bottom"), ("left", "right")]:
            for mode in ("global", "light", "temporal"):
                key = f"A_{a}_{mode}"
                i = self.ri
                perm = negative(mode, self.ids[i], self.light[i], rng)
                net = relation(self.z(base, a, i), self.z(base, b, i), perm, self.seed)
                self.models[key] = (a, b, net)
                i = self.ti
                perm = negative(mode, self.ids[i], self.light[i], rng)
                with torch.no_grad():
                    u, v = self.z(base, a, i), self.z(base, b, i)
                    pos = net(u, v)
                    neg = net(u, v[perm])
                    cross = pos + net(u[perm], v[perm]) - neg - net(u[perm], v)
                    self.mechanism[key] = dict(
                        pair_auc=float(
                            roc_auc_score(
                                np.repeat([1, 0], len(i)),
                                torch.cat([pos, neg]).cpu().numpy(),
                            )
                        ),
                        interaction=float(cross.mean()),
                        mixture=[
                            float(torch.lerp(pos, neg, t).mean())
                            for t in [0.0, 0.25, 0.5, 0.75, 1.0]
                        ],
                    )
        # Relation scores are fit exclusively on real pairs; the trajectory head sees training edits.
        for key in (
            "z",
            "cls8",
            "cls16",
            "cls24",
            "patch8",
            "patch16",
            "patch24",
            "relations",
        ):
            rr = self.z(aligned, key)
            ff = self.z(paired_fake, key)
            nn = self.z(normal, key)
            arms = ARMS if key == "z" else ["CE", "time", "TS4"]
            for arm in arms:
                name = f"{key}_{arm}"
                endpoint = self.z(edited, key) if arm.startswith(("G_", "H_")) else ff
                net = fit(rr[tr], endpoint[tr], nn[tr], arm, self.seed)
                self.models[name] = (key, None, net)
                self.mechanism[name] = path_metrics(net, rr[te], ff[te])
            if key == "z":
                groups = sorted(
                    set(self.groups[tr]), key=lambda g: digest([self.seed, g])
                )
                for pct in [10, 25, 50]:
                    ix = tr[
                        np.isin(
                            self.groups[tr], groups[: max(1, len(groups) * pct // 100)]
                        )
                    ]
                    for arm in ("CE", "time", "TS4"):
                        self.models[f"sub{pct}_{arm}"] = (
                            key,
                            None,
                            fit(rr[ix], ff[ix], nn[ix], arm, self.seed),
                        )
        if b00 is not None:
            for k in ["outer", "inner", "cls8", "z"]:
                x = self.z(base, k).cpu().numpy()
                reg = Ridge(alpha=100.0).fit(x[self.ri], b00[self.ri])
                self.reg[k] = (as_tensor(reg.coef_), float(reg.intercept_))
                pred = x @ reg.coef_ + reg.intercept_
                self.mechanism["F_" + k] = dict(
                    real_corr=float(np.corrcoef(pred[self.ti], b00[self.ti])[0, 1]),
                    drift=float(np.abs(pred[f[te]] - pred[r[te]]).mean()),
                )
                # Penalize reference drift on training edits. Scale both losses by row count.
                diff = x[f[tr]] - x[r[tr]]
                design = np.concatenate(
                    [x[self.ri], diff * np.sqrt(len(self.ri) / len(tr))]
                )
                target = b00[self.ri]
                bias = target.mean()
                srr = Ridge(alpha=100.0, fit_intercept=False).fit(
                    design, np.r_[target - bias, np.zeros(len(tr))]
                )
                self.reg["srr_" + k] = (as_tensor(srr.coef_), float(bias))
                prediction = x @ srr.coef_ + bias
                self.mechanism["F_srr_" + k] = dict(
                    real_corr=float(
                        np.corrcoef(prediction[self.ti], b00[self.ti])[0, 1]
                    ),
                    drift=float(np.abs(prediction[f[te]] - prediction[r[te]]).mean()),
                )
        atomic_json(self.out / "mechanism.json", self.mechanism)
        torch.save(
            dict(
                norms=self.norms,
                reg=self.reg,
                models={
                    k: (a, b, h.state_dict()) for k, (a, b, h) in self.models.items()
                },
            ),
            self.out / "heads.pt",
        )

    def z(self, data, k, i=None):
        if k == "relations":
            with torch.no_grad():
                return torch.stack(
                    [
                        net(self.z(data, a, i), self.z(data, b, i))
                        for a, b, net in self.models.values()
                        if b
                    ],
                    1,
                )
        x = as_tensor(data[k] if i is None else data[k][i])
        mu, sd = self.norms[k]
        return (x - mu) / sd

    @torch.no_grad()
    def predict(self, data, b00=None):
        scores = {}
        if b00 is not None:
            scores["B00"] = b00
        for name, (a, b, net) in self.models.items():
            x = self.z(data, a)
            y = -net(x, self.z(data, b)) if b else net.score(x)
            scores[name] = y.cpu().numpy()
        if b00 is not None:
            for k, (w, c) in self.reg.items():
                scores["F_" + k] = (
                    b00 - (self.z(data, k.removeprefix("srr_")) @ w + c).cpu().numpy()
                )
        return scores


def evaluate(out, ds, y, paths, scores):
    video = np.array([str(Path(p).parent) for p in paths])
    # Within-video dispersion is a video-level diagnostic. Keep it out of frame AUC.
    if "B00" in scores:
        _, idx = np.unique(video, return_inverse=True)
        count = np.bincount(idx)
        summaries = []
        for key in (
            "B00",
            "A_inner_temporal",
            "A_top_temporal",
            "A_left_temporal",
            "z_TS4",
        ):
            x = scores[key]
            delta = x - (np.bincount(idx, weights=x) / count)[idx]
            use = count >= 2
            yv = (np.bincount(idx, weights=y) / count)[use]
            sd = np.sqrt(np.bincount(idx, weights=delta**2)[use] / count[use])
            if len(np.unique(yv)) == 2:
                summaries.append(
                    dict(
                        arm=key, n=int(use.sum()), dispersion_auc=roc_auc_score(yv, sd)
                    )
                )
        if summaries:
            write_csv(out / (ds + "_temporal.csv"), summaries)
    records = []
    for name, s in scores.items():
        if not np.isfinite(s).all():
            raise ValueError(name)
        records.append(dict(dataset=ds, arm=name, **stats(y, expit(s), video)))
    write_npz(out / (ds + ".npz"), path=np.array(paths), labels=y, **scores)
    write_csv(out / (ds + ".csv"), records)
    return records


@torch.no_grad()
def b00_scores(args, cfg, model, rgb):
    return np.concatenate(
        [
            logits(model, normalize(batch, cfg)).cpu().numpy()
            for batch in batches(rgb, args.batch_size)
        ]
    )


@torch.no_grad()
def external(args, cfg, model, study, ds):
    from e1201_capabilities import source_loader

    batches_out = []
    paths = []
    labels = []
    for batch in source_loader(cfg, dataset=ds):
        x = batch["image"].cuda()
        features = {k: v.half().float() for k, v in frozen(model, x).items()}
        batches_out.append(study.predict(features, logits(model, x).cpu().numpy()))
        paths.extend(batch["path"])
        labels.extend(batch["label"].tolist())
    scores = {
        k: np.concatenate([item[k] for item in batches_out]) for k in batches_out[0]
    }
    return evaluate(study.out, ds, np.array(labels), paths, scores)
