"""E1201 folds, source-group manifests and shared row-identity checks."""

from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path, PurePosixPath

from g21.io import atomic_json, digest, file_digest
from run_g25 import TEST_DS, TRAIN_DS


SEED = 1024
FULL = "ALL"
METHODS = ("FF-DF", "FF-F2F", "FF-FS", "FF-NT")
FOLDS = (*METHODS, FULL)
TEACHERS = {"+".join(pair): pair for pair in combinations(METHODS, 2)}
STUDENTS = ("CE-pairs", "KD-unseen", "KD-seen", "KD-shuffled")
CAPABILITIES = ("representation", "adaptation", "evidence_probe", "spatial", "student_eval")
FAMILIES = {"swap": ("FF-DF", "FF-FS"), "reenactment": ("FF-F2F", "FF-NT")}
EXTENSIONS = ("H8-time", "F-within", "F-between", "F-perm")
MAIN = ("B00", "N0-16", "N1-16", "M8", "R8", "H8", "L8", "H8-shuf", *EXTENSIONS)
FIXED_UPDATES = {"H8-off": ("H8", False), "L8-off": ("L8", False),
                 "H8-matched": ("H8", True), "L8-matched": ("L8", True)}
BUDGET = ("S-M", "S-R", "W-M", "W-R")
ARMS = (*MAIN, *BUDGET)
BASES = {"S-M": "N1-16", "W-M": "N1-16", "S-R": "N0-16", "W-R": "N0-16"}
ROUTES = ("full", "real", "random", "attenuated")
DF40 = ("SimSwap-FF", "SimSwap-CDF", "BlendFace-FF", "BlendFace-CDF")
PROTOCOL = ("head_initial_sha256", "loader_rng_sha256", "train_list_order_sha256",
            "steps_per_epoch", "total_steps", "real_per_batch", "fake_per_batch")


def scope_dir(run, fold):
    return run if fold == FULL else run / "leave_one_out" / fold


def model_task(kind, fold, arm):
    tag = arm if fold == FULL else f"{fold}--{arm}"
    return f"{kind}:{tag}:{SEED}"


def model_scope(tag):
    return tuple(tag.split("--", 1)) if "--" in tag else (FULL, tag)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def canonical(path):
    return path.replace(chr(92), "/").removeprefix("./").rstrip("/")


def key_order(kind, value):
    return sha256(f"E1131-budget-v1:{kind}:{value}".encode()).hexdigest(), value


def group_key(video):
    a, b = video.split("_")
    if a == b:
        raise ValueError(f"Invalid FF++ pair {video}")
    return "_".join(sorted((a, b)))


def active(fold):
    return tuple(m for m in METHODS if m != fold)


def frame_map(record):
    frames = {int(PurePosixPath(canonical(p)).stem): p for p in record["frames"][:8]}
    if len(frames) != len(record["frames"][:8]):
        raise ValueError("Duplicate frame number in FF++ index")
    return frames


def clip_maps(index, phase, methods):
    return {m: index[m][phase]["c23"] for m in ("FF-real", *methods)}


def paired_rows(index, fold):
    methods = active(fold)
    clips = clip_maps(index, "train", methods)
    grouped = {}
    for fake in sorted(set.intersection(*(set(clips[m]) for m in methods))):
        real = fake.split("_")[0]
        if real not in clips["FF-real"]:
            continue
        rows = [clips["FF-real"][real], *(clips[m][fake] for m in methods)]
        maps = [frame_map(r) for r in rows]
        common = set.intersection(*(set(m) for m in maps))
        if len(common) < 2:
            continue
        frames = sorted(sorted(common, key=lambda f: key_order("frame", f))[:2])
        record = {"sequence": fake, "frames": [
            [{"label_name": r["label"], "frames": [m[f]]} for r, m in zip(rows, maps)] for f in frames
        ]}
        grouped.setdefault(group_key(fake), []).append(record)
    ordered = sorted(grouped, key=lambda k: sha256(k.encode()).hexdigest())
    split = 4 * len(ordered) // 5
    fields = []
    for keys, count in ((ordered[:split], 67), (ordered[split:], 17)):
        if len(keys) < count:
            raise ValueError(f"{fold}: insufficient groups ({len(keys)} < {count})")
        if set(x for key in ordered[:split] for x in key.split("_")) & set(
                x for key in ordered[split:] for x in key.split("_")):
            raise ValueError(f"{fold}: train-statistics partitions share source IDs")
        fields.append([{"group": key, **min(grouped[key], key=lambda row: key_order("sequence", row["sequence"]))}
                       for key in sorted(keys, key=lambda k: key_order("group", k))[:count]])
    return dict(zip(("fit", "holdout"), fields))


def evaluation_records(index, phase, methods, *, limit=8):
    clips = clip_maps(index, phase, methods)
    ids = sorted(set.intersection(*(set(clips[m]) for m in methods)))
    ids = [k for k in ids if k.split("_")[0] in clips["FF-real"]]
    real_ids = [k.split("_")[0] for k in ids]
    if len(ids) != len(set(real_ids)) or not ids:
        raise ValueError(f"{phase}: missing or ambiguous matching originals")
    records = {"FF-real": [], **{m: [] for m in methods}}
    for k, real in zip(ids, real_ids):
        for method, identifier in (("FF-real", real), *((m, k) for m in methods)):
            clip = clips[method][identifier]
            paths = clip["frames"][:limit]
            parents = {canonical(f).rsplit("/", 1)[0] for f in paths}
            if len(parents) != 1:
                raise ValueError(f"Invalid video path at {phase}/{method}/{identifier}")
            records[method].append({"video_id": parents.pop(), "group": group_key(k),
                                    "label_name": clip["label"], "frames": paths})
    return records


def prepare_inputs(folder, source, *, test_frames=8):
    path = source / f"{TRAIN_DS}.json"
    index = read(path)[TRAIN_DS]
    train, val, test = ({source_id for method in METHODS for key in index[method][phase]["c23"]
                         for source_id in group_key(key).split("_")}
                        | set(index["FF-real"][phase]["c23"])
                        for phase in ("train", "val", "test"))
    if train & val or train & test or val & test:
        raise ValueError("FF++ official train/val/test share sequence IDs")
    manifests = {}
    for fold in FOLDS:
        dest = folder / "inputs" / fold
        methods = active(fold)
        train_index = {}
        for method in index:
            if method in ("FF-real", *methods):
                train_index[method] = {"train": {"c23": index[method]["train"]["c23"]}}
        train_path = dest / f"{TRAIN_DS}.json"
        atomic_json(train_path, {TRAIN_DS: train_index})
        manifest = {"fold": fold, "methods": methods, "source_sha256": file_digest(path),
                    "train_index_sha256": file_digest(train_path), **paired_rows(index, fold),
                    "validation": evaluation_records(index, "val", methods),
                    "test": evaluation_records(index, "test", METHODS, limit=test_frames)}
        atomic_json(dest / "manifest.json", manifest)
        manifests[fold] = digest(manifest)
    return manifests


def row_identity(values, keys):
    return digest([values[k].tolist() for k in keys])


def validate_rows(frames, videos, expected_paths=None, expected_labels=None):
    import numpy as np
    from scipy.special import expit

    path, video, label = (frames[k] for k in ("path", "video_id", "labels"))
    if len(set(path)) != len(path) or not np.isin(label, [0, 1]).all():
        raise ValueError("Duplicate frame paths or non-binary frame labels")
    if not np.array_equal(video, [p.rsplit("/", 1)[0] for p in path]):
        raise ValueError("Frame and full video paths disagree")
    if expected_paths is not None and not np.array_equal(path, expected_paths):
        raise ValueError("Export changed registered frame order, identity or count")
    if expected_labels is not None and not np.array_equal(label, expected_labels):
        raise ValueError("Export changed registered frame labels")
    if not np.isfinite(frames["global_log_odds"]).all() or not (
            (frames["cls_prob"] >= 0) & (frames["cls_prob"] <= 1)).all():
        raise ValueError("Invalid frame scores")
    if not np.allclose(expit(frames["global_log_odds"].astype(np.float64)), frames["cls_prob"],
                       rtol=1e-5, atol=2e-6):
        raise ValueError("Frame probability disagrees with two-class log odds")
    if not np.allclose(videos["prob_fake"], np.asarray(videos["prob_fake"]).clip(0, 1)):
        raise ValueError("Invalid video probabilities")
    return {"frames": row_identity(frames, ("path", "video_id", "labels")),
            "videos": row_identity(videos, ("video_id", "label", "frame_count")),
            "num_frames": len(path), "num_videos": len(videos["video_id"])}


def validation_input_identity(index_folder, rgb_root):
    from e1111_paths import input_file

    index = read(index_folder / f"{TRAIN_DS}.json")[TRAIN_DS]
    rows = {}
    for fold in FOLDS:
        for records in evaluation_records(index, "val", active(fold)).values():
            for row in records:
                for raw in row["frames"]:
                    key = canonical(raw)
                    if key not in rows:
                        rows[key] = file_digest(input_file(raw, rgb_root))
    return {"frames": len(rows), "sha256": digest(rows)}


def fold_manifest(folder, fold):
    return read(folder / "inputs" / fold / "manifest.json")
