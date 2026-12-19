"""Register raw inputs once. Reuse source code only, never prior results."""

from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from g21.io import atomic_json, digest, file_digest
from e1201_protocol import canonical, read, SEED, METHODS
from e1201_capabilities import source_loader
from observations import REAL, index_rows, register, aligned, normalize, normal
from dynamics import write_csv
from run_g25 import TRAIN_DS, VAL_DS
from protocol import SPLITS, FULL


def configs(args):
    import experiment_utils
    from run_e1115 import build_training_config

    spec = SimpleNamespace(
        seed=SEED,
        n_epochs=10,
        batch_size=32,
        sampler_real_ratio=0.30,
        rgb_root=str(args.rgb),
        dataset_json_folder=args.metadata,
        clip_pretrained_path=str(args.clip),
    )
    tr, ev = build_training_config(spec, "B0_NATIVE", args.out, experiment_utils, None)
    tr.update(ddp=False, local_rank=0, train_dataset=[TRAIN_DS], test_dataset=[VAL_DS])
    if not (
        tr["use_balance_batch_sampler"]
        and tr["use_data_augmentation"]
        and tr["use_loralib"]
        and tr["full_train_head"]
        and not tr["use_mixup"]
        and tr["lr_scheduler"] is None
    ):
        raise ValueError("Expected native rank-4 Effort CE settings")
    return spec, tr, ev


def source_rows(args):
    return [r for r in index_rows(args) if r["split"] in ("train", "test")]


def pixels(cfg, rows):
    # RGB stays in RAM for this process only. The mapping always uses registered row order.
    data = np.empty((len(rows), 224, 224, 3), dtype="uint8")
    pos = 0
    for batch in source_loader(cfg, rows):
        x = batch["image"].permute(0, 2, 3, 1)
        if batch["path"] != [r["path"] for r in rows[pos : pos + len(x)]]:
            raise ValueError("row identity")
        data[pos : pos + len(x)] = (
            ((x * x.new_tensor(cfg["std"]) + x.new_tensor(cfg["mean"])) * 255)
            .round()
            .clamp(0, 255)
            .byte()
            .numpy()
        )
        pos += len(x)
    if pos != len(rows):
        raise ValueError("missing RGB")
    return data


def prepare(args):
    from run_e1119 import input_identity

    spec, tr, ev = configs(args)
    root = args.out / "inputs"
    root.mkdir(exist_ok=True)
    rows = source_rows(args)
    identity = input_identity(spec, tr, ev)
    for ds, item in identity["native_rgb"].items():
        if item.get("missing_files") != 0 or not item.get("frames"):
            raise ValueError(f"{ds}: {item}")
    here = Path(__file__).resolve().parent
    bench = here.parents[1]
    code = list(here.glob("*.py")) + [
        bench / f
        for f in (
            "experiments/e1216/observations.py",
            "experiments/e1216/training_arms.py",
            "experiments/e1216/paths.py",
            "training/train.py",
            "training/detectors/effort_detector.py",
            "training/dataset/abstract_dataset.py",
            "training/dataset/balance_batch_sampler.py",
            "experiments/e1201_capabilities.py",
            "experiments/e0924_export.py",
        )
    ]
    stamp = dict(
        native=identity,
        rows=digest(rows),
        train=tr,
        evaluation=ev,
        code={str(p.relative_to(bench)): file_digest(p) for p in code},
    )
    stamp_path = root / "identity.json"
    if stamp_path.exists():
        old = read(stamp_path)
        if digest(old["stamp"]) != digest(stamp):
            raise ValueError(
                "Inputs, configuration or code changed. Use a separate --out."
            )
        for name, h in old["files"].items():
            if file_digest(root / name) != h:
                raise ValueError(f"changed input {name}")
        return
    print("Registering both candidate originals by exterior translation", flush=True)
    pairs = register(rows, pixels(ev, rows))
    write_csv(root / "pair_audit.csv", pairs)
    good = [p for p in pairs if p["accepted"]]
    coverage = []
    for split in ("train", "test"):
        for m in METHODS:
            subset = [p for p in pairs if (p["split"], p["method"]) == (split, m)]
            ok = [p for p in subset if p["accepted"]]
            if not ok:
                raise ValueError(f"No matched frames: {split}/{m}")
            coverage.append(
                dict(
                    split=split,
                    method=m,
                    total=len(subset),
                    accepted=len(ok),
                    groups=len({p["group"] for p in ok}),
                )
            )
    write_csv(root / "coverage.csv", coverage)
    atomic_json(root / "pairs.json", good)
    source = read(args.metadata / (TRAIN_DS + ".json"))[TRAIN_DS]
    files = ["pairs.json"]
    for fold, (methods, _) in SPLITS.items():
        index = {
            m: {"train": source[m]["train"]} for m in source if m in (REAL, *methods)
        }
        name = fold + "/" + TRAIN_DS + ".json"
        atomic_json(root / name, {TRAIN_DS: index})
        files.append(name)
    atomic_json(
        stamp_path, dict(stamp=stamp, files={k: file_digest(root / k) for k in files})
    )


class Inputs:
    def __init__(self, args):
        self.root = args.out / "inputs"
        stamp = read(self.root / "identity.json")["stamp"]
        self.tr, self.ev = stamp["train"], stamp["evaluation"]
        self.rows = source_rows(args)
        if digest(self.rows) != stamp["rows"]:
            raise ValueError("changed row order")
        self.pairs = read(self.root / "pairs.json")
        self.rgb = pixels(self.ev, self.rows)
        self.by_method = {
            m: [p for p in self.pairs if p["method"] == m and p["split"] == "train"]
            for m in METHODS
        }
        self.test = [p for p in self.pairs if p["split"] == "test"]

    def tensors(self, pairs):
        return tuple(
            normalize(aligned(self.rgb, pairs, fake), self.ev) for fake in (False, True)
        )


class Stream:
    def __init__(self, data, job):
        self.data = data
        self.job = job
        self.methods = SPLITS[job.fold][0]
        self.rng = np.random.default_rng(job.seed)
        self.extra = np.random.default_rng(job.seed + 2283)
        self.time = np.random.default_rng(job.seed + 3181)

    def draw(self, count):
        methods = self.rng.choice(self.methods, count)
        return [
            self.data.by_method[m][self.rng.integers(len(self.data.by_method[m]))]
            for m in methods
        ]

    def auxiliary(self, step):
        arm = self.job.arm
        pairs = self.draw(10)
        if arm == "E20_edit":
            for m in self.extra.choice(self.methods, 10):
                pairs.append(
                    self.data.by_method[m][
                        self.extra.integers(len(self.data.by_method[m]))
                    ]
                )
        if arm == "D_within":
            m = pairs[0]["method"]
            pool = self.data.by_method[m]
            pairs = [pool[i] for i in self.time.choice(len(pool), 5, replace=False)]
        if arm == "C_shape":
            pairs = pairs[: 3 + int(step % 3 == 0)]
        r, f = self.data.tensors(pairs)
        t = torch.as_tensor(
            self.time.random(20, dtype=np.float32)[: len(pairs)], device=r.device
        )
        n = edited = None
        if arm == "M07" or arm.startswith("E"):
            n, edited = (
                normalize(normal(aligned(self.data.rgb, pairs, flag)), self.data.ev)
                for flag in (False, True)
            )
        return r, f, n, edited, t


class Repeat:
    """Preserve native batches, only reshuffle on exhaustion."""

    def __init__(self, sampler):
        self.sampler = sampler

    def __len__(self):
        return 575

    def __iter__(self):
        n = 0
        while n < 575:
            for batch in self.sampler:
                yield batch
                n += 1
                if n == 575:
                    return


def seed_worker(_):
    info = torch.utils.data.get_worker_info()
    if hasattr(info.dataset.transform, "set_random_seed"):
        info.dataset.transform.set_random_seed(info.seed % (2**32))


def primary(native, data, job, cfg):
    # The ALL M00 baseline reads the native full index without rewriting it.
    if job.fold != FULL:
        cfg["dataset_json_folder"] = str(data.root / job.fold)
    if job.arm in ("B01", "B02", "B03"):
        cfg["use_data_augmentation"] = False
    base = native.prepare_training_data(cfg)
    ds = base.dataset
    if job.arm in ("B02", "B03", "B05"):
        allowed = {
            data.rows[p[key]]["path"]
            for m in METHODS
            for p in data.by_method[m]
            for key in ("real", "fake")
        }
        keep = [i for i, p in enumerate(ds.image_list) if canonical(p) in allowed]
        ds.image_list = [ds.image_list[i] for i in keep]
        ds.label_list = [ds.label_list[i] for i in keep]
        ds.data_dict.update(image=ds.image_list, label=ds.label_list)
        if len(ds.image_list) != len(allowed):
            raise ValueError("matched train index mismatch")
        if job.arm == "B03":
            # Real frames may serve several edits. Pick one registered transform deterministically.
            transforms = {}
            for m in METHODS:
                for pair in data.by_method[m]:
                    for k in ("fake", "real"):
                        transforms.setdefault(
                            data.rows[pair[k]]["path"], (pair, k == "fake")
                        )
            ds = AlignedFrames(ds, transforms, data.rgb)
        sampler = native.BalanceBatchSampler(
            ds.label_list, batch_size_per_class=16, real_ratio=0.30
        )
    else:
        sampler = base.batch_sampler
    if (sampler.n_real, sampler.n_fake) != (10, 22) or len(sampler) < 1:
        raise ValueError("training class ratio")
    if not base.num_workers and hasattr(ds.transform, "set_random_seed"):
        ds.transform.set_random_seed(job.seed)
    return torch.utils.data.DataLoader(
        ds,
        batch_sampler=Repeat(sampler),
        collate_fn=base.collate_fn,
        num_workers=base.num_workers,
        worker_init_fn=seed_worker,
    )


class AlignedFrames(torch.utils.data.Dataset):
    def __init__(self, ds, transforms, rgb):
        self.ds, self.transforms, self.rgb = ds, transforms, rgb
        self.label_list = ds.label_list
        self.transform = ds.transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        p, flag = self.transforms[canonical(self.ds.image_list[i])]
        x = aligned(self.rgb, [p], flag)[0]
        return (
            self.ds.normalize(self.ds.to_tensor(x)),
            self.label_list[i],
            None,
            None,
            None,
        )
