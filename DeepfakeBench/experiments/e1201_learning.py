"""Teacher exposure controls for E1201."""

import itertools

import numpy as np

from e1201_capabilities import comparison, ff_index, scored_rows, source_loader
from e1201_eval import evaluate, load_rows
from e1201_protocol import SEED, TEACHERS, TRAIN_DS, canonical, evaluation_records, fold_manifest, read
from g21.io import atomic_json, file_digest




def teacher_inputs(config, tag, destination):
    index = ff_index(config)
    methods = TEACHERS[tag]
    folder = destination / "teacher_inputs"
    dataset = folder / f"{TRAIN_DS}.json"
    subset = {name: {"train": index[name]["train"]} for name in index
              if name in ("FF-real", *methods)}
    atomic_json(dataset, {TRAIN_DS: subset})
    manifest = folder / "manifest.json"
    atomic_json(manifest, {"fold": tag, "methods": methods,
                           "train_index_sha256": file_digest(dataset),
                           "validation": evaluation_records(index, "val", methods)})
    return manifest


def teacher_targets(run, fold, config, teacher_dirs, dest):
    from run_e1201 import load_verified

    registered = fold_manifest(run, fold)
    methods = registered["methods"]
    teacher_pairs = {frozenset(read(path / "training.json")["methods"]): path for path in teacher_dirs}
    expected = {frozenset(x) for x in itertools.combinations(methods, 2)}
    if set(teacher_pairs) != expected or fold in methods:
        raise ValueError("Teacher dependencies must cover exactly the outer fold's three pairs")
    frames = [frame for group in registered["fit"] for frame in group["frames"]]
    records = list({canonical(row["frames"][0]): row for frame in frames for row in frame}.values())
    values, hashes = {}, {}

    def channel(model, images):
        logits = model({"image": images}, inference=True)["cls"]
        return {"score": (logits[:, 1] - logits[:, 0]).cpu().numpy()}

    for pair, path in teacher_pairs.items():
        record = read(path / "training.json")
        model = load_verified(config, record)
        exported = scored_rows(model, source_loader(config, records), channel)
        values[pair] = dict(zip(exported["path"], exported["score"]))
        hashes["+".join(sorted(pair))] = record["checkpoint_sha256"]
        del model
    groups = []
    for i, method in enumerate(methods):
        unseen = frozenset(set(methods) - {method})
        seen = frozenset((method, methods[(i + 1) % len(methods)]))
        pairs = [(frame[0], frame[i + 1]) for frame in frames]
        def margins(teacher):
            scores = values[teacher]
            raw = np.asarray([scores[canonical(f["frames"][0])] - scores[canonical(r["frames"][0])]
                              for r, f in pairs])
            if not np.isfinite(raw).all() or raw.std() < 1e-5:
                raise ValueError(f"{method}: teacher margins are constant or non-finite")
            return (raw - raw.mean()) / raw.std(), float(raw.std())
        blind, blind_std = margins(unseen)
        familiar, seen_std = margins(seen)
        permutation = np.random.default_rng(SEED + i).permutation(len(pairs))
        groups.append({"method": method, "seen_std": seen_std, "unseen_std": blind_std,
                       "seen_teacher": sorted(seen), "unseen_teacher": sorted(unseen),
                       "pairs": [{"real": r, "fake": f, "KD-unseen": float(blind[j]),
                                   "KD-seen": float(familiar[j]), "KD-shuffled": float(blind[permutation[j]])}
                                  for j, (r, f) in enumerate(pairs)]})
    atomic_json(dest / "targets.json", {"fold": fold, "methods": methods,
                                       "teacher_sha256": hashes, "groups": groups})


class PairSupervision:
    """Provide the same clean source pairs to every student arm."""
    def __init__(self, config, path, fold, arm):
        import torch

        self.torch = torch
        self.arm = arm
        targets = read(path)
        if targets["fold"] != fold or fold in targets["methods"]:
            raise ValueError("Student targets disagree with outer fold")
        pairs = [pair for group in targets["groups"] for pair in group["pairs"]]
        records = list({canonical(row["frames"][0]): row for pair in pairs
                        for row in (pair["real"], pair["fake"])}.values())
        dataset = source_loader(config, records).dataset
        positions = {canonical(r["frames"][0]): i for i, r in enumerate(records)}
        self.dataset = dataset
        self.pairs = [(positions[canonical(row["real"]["frames"][0])],
                       positions[canonical(row["fake"]["frames"][0])], row.get(arm))
                      for row in pairs]
        self.generator = None

    def set_epoch(self, epoch):
        self.generator = np.random.default_rng(SEED + epoch)

    def loss(self, model):
        torch = self.torch
        rows = [self.pairs[i] for i in self.generator.choice(len(self.pairs), 8, replace=False)]
        images = torch.stack([self.dataset[j]["image"] for r, f, _ in rows for j in (r, f)]).cuda()
        logits = model({"image": images})["cls"]
        labels = torch.arange(16, device=logits.device) % 2
        loss = .25 * torch.nn.functional.cross_entropy(logits, labels)
        if self.arm != "CE-pairs":
            target = logits.new_tensor([value for _, _, value in rows])
            log_odds = (logits[:, 1] - logits[:, 0]).reshape(-1, 2)
            margin = log_odds[:, 1] - log_odds[:, 0]
            margin = (margin - margin.mean()) / margin.std(unbiased=False).clamp_min(.05)
            loss = loss + .1 * torch.nn.functional.smooth_l1_loss(margin, target)
        return loss


def evaluate_student(run, fold, config, training, reference, dest):
    from run_e1201 import load_verified

    record = read(training / "training.json")
    model = load_verified(config, record)
    datasets = evaluate(model, config, dest)
    if read(dest / "evaluation.json")["identities"] != read(reference / "evaluation.json")["identities"]:
        raise ValueError("Student predictions changed the evaluated frames or videos")
    atomic_json(dest / "checkpoint.json", {"path": record["checkpoint"], "sha256": record["checkpoint_sha256"]})
    score = comparison(fold, fold_manifest(run, fold), record["arm"], "source_only_distillation",
                       datasets, load_rows(dest / TRAIN_DS / "videos.npz"))
    score.update(eval_dir=str(dest), evaluation_status="OK")
    atomic_json(dest / "comparison.json", [score])
