"""Native FF++ observations, fold-independent frozen measurements and registration."""

from pathlib import Path
import numpy as np
import torch
import cv2
from e1201_protocol import METHODS, TRAIN_DS, canonical, read, group_key
from e1201_capabilities import source_loader
from archive import attempt
from dynamics import load_b00, write_csv, write_npz
from g21.io import file_digest
from e1119_model import blocks, bypass, hooks, hidden

REAL = "FF-real"
REGIONS = ("inner", "outer", "top", "bottom", "left", "right")


def baseline(args, fold):
    rec = attempt(args.previous, fold)
    cfg = read(Path(rec["training_dir"]) / "eval_config.json")
    cfg.update(
        rgb_root_override=str(args.rgb),
        dataset_json_folder=str(args.metadata),
        clip_pretrained_path=str(args.clip),
        test_batchSize=args.batch_size,
    )
    if args.stage == "lora":
        return cfg, None
    ckpt = Path(rec["checkpoint"])
    if file_digest(ckpt) != rec["checkpoint_sha256"]:
        raise ValueError(f"B00 checkpoint changed: {ckpt}")
    return cfg, load_b00(cfg, ckpt)


def index_rows(args):
    index = read(args.metadata / (TRAIN_DS + ".json"))[TRAIN_DS]
    rows = []
    seen = set()
    for split in ["train", "val", "test"]:
        ids = set()
        for m in (REAL, *METHODS):
            for v, record in sorted(index[m][split]["c23"].items()):
                ids.update(v.split("_"))
                for p in record["frames"][:8]:
                    p = canonical(p)
                    if Path(p).parent.name != v:
                        raise ValueError(p)
                    rows.append(
                        dict(
                            split=split,
                            method=m,
                            video=v,
                            path=p,
                            label_name=m,
                            frames=[p],
                        )
                    )
        if ids & seen:
            raise ValueError("source leakage between official splits")
        seen.update(ids)
    return rows


def normalize(rgb, cfg):
    x = torch.as_tensor(rgb, device="cuda").permute(0, 3, 1, 2).float() / 255
    return (x - x.new_tensor(cfg["mean"])[None, :, None, None]) / x.new_tensor(
        cfg["std"]
    )[None, :, None, None]


def masks(x):
    y, z = torch.meshgrid(
        *(torch.linspace(-1, 1, n, device=x.device) for n in x.shape[-2:]),
        indexing="ij",
    )
    core = (z / 0.58) ** 2 + (y / 0.70) ** 2 < 1
    return [core, ~core, y < 0, y >= 0, z < 0, z >= 0]


def logits(model, x):
    pred = model({"image": x}, inference=True)["cls"]
    return pred[:, 1] - pred[:, 0]


@torch.no_grad()
def frozen(model, x, regions=True):
    result = {}
    with bypass(blocks(model)):
        with hooks() as handles:
            for depth in [8, 16, 24]:

                def take(_, inputs, out, k=depth):
                    t = hidden(out)
                    result[f"cls{k}"] = t[:, 0]
                    result[f"patch{k}"] = t[:, 1:].mean(1)

                handles.append(blocks(model)[depth - 1].register_forward_hook(take))
            result["z"] = model.features({"image": x})
        if regions:
            for name, mask in zip(REGIONS, masks(x)):
                result[name] = model.features({"image": x * mask})
    return result


def normal(rgb):
    return transform(rgb, "jpeg75")


def transform(rgb, op):
    def one(im):
        h, w = im.shape[:2]
        if op in ("hide_core", "hide_outer"):
            y, x = np.ogrid[-1 : 1 : complex(h), -1 : 1 : complex(w)]
            mask = (x / 0.58) ** 2 + (y / 0.70) ** 2 < 1
            dst = im.copy()
            dst[mask if op == "hide_core" else ~mask] = 127
            return dst
        if op.startswith("jpeg"):
            ok, buf = cv2.imencode(
                ".jpg", im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(op[4:])]
            )
            if not ok:
                raise ValueError("JPEG failed")
            return cv2.imdecode(buf, 1)[:, :, ::-1]
        if op.startswith("size"):
            n = int(op[4:])
            return cv2.resize(
                cv2.resize(im, (n, n), interpolation=cv2.INTER_AREA), (w, h)
            )
        if op.startswith("blur"):
            return cv2.GaussianBlur(im, (0, 0), float(op[4:]))
        if op == "gray":
            return cv2.cvtColor(
                cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB
            )
        if op == "crop":
            return cv2.resize(im[h // 8 : -h // 8, w // 8 : -w // 8], (w, h))
        if op == "light":
            return np.clip(im.astype(float) * 1.15, 0, 255).astype("uint8")
        raise ValueError(op)

    return np.stack([one(x) for x in rgb])


def register(rows, rgb):
    # Fit translation only on the exterior. Compare both sources at equal frame numbers.
    lookup = {
        (r["split"], r["video"], Path(r["path"]).stem): i
        for i, r in enumerate(rows)
        if r["method"] == REAL
    }
    pairs = []
    for i, row in enumerate(rows):
        if row["method"] == REAL:
            continue
        item = dict(
            fake=i,
            group=group_key(row["video"]),
            split=row["split"],
            method=row["method"],
            path=row["path"],
        )
        f = cv2.cvtColor(rgb[i], cv2.COLOR_RGB2GRAY)
        h, w = f.shape
        mask = np.ones_like(f)
        mask[h // 6 : 5 * h // 6, w // 5 : 4 * w // 5] = 0
        candidates = []
        for k, v in enumerate(row["video"].split("_")):
            r = lookup.get((row["split"], v, Path(row["path"]).stem))
            score = None
            if r is not None:
                a = cv2.cvtColor(rgb[r], cv2.COLOR_RGB2GRAY)
                try:
                    score, M = cv2.findTransformECC(
                        f,
                        a,
                        np.eye(2, 3, dtype=np.float32),
                        cv2.MOTION_TRANSLATION,
                        (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-4),
                        mask,
                    )
                    if np.isfinite(score) and np.max(np.abs(M[:, 2])) <= 8:
                        candidates.append((score, r, *M[:, 2].tolist()))
                except cv2.error:
                    score = None
            item[f"source{k}"] = r
            item[f"ecc{k}"] = (
                score if score is not None and np.isfinite(score) else None
            )
        candidates.sort(reverse=True)
        ok = bool(
            candidates
            and candidates[0][0] >= 0.80
            and (len(candidates) == 1 or candidates[0][0] - candidates[1][0] >= 0.03)
        )
        _, r, dx, dy = candidates[0] if candidates else (0, -1, 0, 0)
        pairs.append(dict(**item, real=r, dx=dx, dy=dy, accepted=ok))
    # Reject contradictory source assignments within the same fake video.
    votes = {}
    for p in pairs:
        if p["accepted"]:
            votes.setdefault(str(Path(p["path"]).parent), set()).add(
                rows[p["real"]]["video"]
            )
    for p in pairs:
        if p["accepted"] and len(votes[str(Path(p["path"]).parent)]) > 1:
            p["accepted"] = False
    return pairs


def aligned(rgb, pairs, fake=False):
    # Both endpoints are resampled into the midpoint coordinates.
    scale = -0.5 if fake else 0.5
    h, w = rgb.shape[1:3]
    return np.stack(
        [
            cv2.warpAffine(
                rgb[p["fake" if fake else "real"]],
                np.float32([[1, 0, scale * p["dx"]], [0, 1, scale * p["dy"]]]),
                (w, h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            for p in pairs
        ]
    )


def batches(items, n):
    for i in range(0, len(items), n):
        yield items[i : i + n]


def features(args, model, cfg, rgb, regions=True):
    dst = {}
    for batch in batches(rgb, args.batch_size):
        for k, v in frozen(model, normalize(batch, cfg), regions).items():
            dst.setdefault(k, []).append(v.half().cpu().numpy())
    return {k: np.concatenate(v) for k, v in dst.items()}


def prepare(args, rows, model, cfg):
    out = args.out / "source"
    out.mkdir(exist_ok=True)
    file = out / "rgb.npy"
    if not (out / "registered.json").exists():
        pos = 0
        for batch in source_loader(cfg, rows):
            x = batch["image"]
            if list(batch["path"]) != [r["path"] for r in rows[pos : pos + len(x)]]:
                raise ValueError("row order")
            if pos == 0:
                rgb = np.lib.format.open_memmap(
                    file, mode="w+", dtype="uint8", shape=(len(rows), *x.shape[2:], 3)
                )
            raw = x.permute(0, 2, 3, 1) * x.new_tensor(cfg["std"]) + x.new_tensor(
                cfg["mean"]
            )
            rgb[pos : pos + len(x)] = (255 * raw).round().clamp(0, 255).byte().numpy()
            pos += len(x)
        if pos != len(rows):
            raise ValueError("missing rows")
        rgb.flush()
        pairs = register(rows, rgb)
        write_csv(out / "pair_audit.csv", pairs)
        from g21.io import atomic_json

        coverage = []
        for phase in ("train", "val", "test"):
            for m in METHODS:
                subset = [p for p in pairs if p["split"] == phase and p["method"] == m]
                used = [p for p in subset if p["accepted"]]
                coverage.append(
                    dict(
                        phase=phase,
                        method=m,
                        total=len(subset),
                        matched=len(used),
                        groups=len({p["group"] for p in used}),
                    )
                )
        write_csv(out / "coverage.csv", coverage)
        atomic_json(out / "registered.json", pairs)
    rgb = np.load(file, mmap_mode="c")
    pairs = [p for p in read(out / "registered.json") if p["accepted"]]
    for phase in ("train", "val", "test"):
        for m in METHODS:
            if not any(p["split"] == phase and p["method"] == m for p in pairs):
                raise ValueError(f"no aligned {phase}/{m}")
    if args.stage == "lora":
        return rgb, pairs
    # Keep paired features separate: no matched frame is required for native inference.
    for key in ["original", "aligned", "normal", "edited", "paired_fake"]:
        path = out / (key + ".npz")
        if path.exists():
            continue
        if key == "original":
            data = rgb
        elif key in ("edited", "paired_fake"):
            data = aligned(rgb, pairs, True)
            if key == "edited":
                data = normal(data)
        else:
            data = aligned(rgb, pairs)
            if key == "normal":
                data = normal(data)
        write_npz(path, **features(args, model, cfg, data, regions=True))
    return rgb, pairs
