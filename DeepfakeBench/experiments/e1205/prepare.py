"""Register native E1205 inputs and fit fold-local frozen-CLIP bases."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from filelock import FileLock

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]
sys.path[:0] = [str(HERE.parent), str(BENCH / "training")]
from e1201_protocol import FAMILIES, FOLDS, SEED, canonical, fold_manifest, key_order, prepare_inputs, read, scope_dir
from g21.io import atomic_json, digest, file_digest
from run_g25 import TEST_DS, TRAIN_DS

REGISTRY_VERSION = "E1205-native-v1"
FROZEN_BASES = ("H8", "L8", "F-between", "F-perm")


def basis_dir(registry, fold):
    if fold not in FOLDS:
        raise ValueError(f"Unknown FF++ fold: {fold}")
    return Path(registry) / "bases" / fold


def registry_inputs(registry):
    inputs = read(Path(registry) / "inputs.json")
    if inputs.get("registry_version") != REGISTRY_VERSION or inputs.get("seed") != SEED:
        raise ValueError("Expected this round's E1205 registry at seed 1024")
    return inputs


def initialize(registry, rgb, metadata, clip, *, test_frames=8):
    """Publish an entire registry atomically. Same-run resume reuses registered RGB fingerprints."""
    registry = Path(registry).resolve()
    paths = {}
    for name, source in (("rgb", rgb), ("metadata", metadata), ("clip", clip)):
        path = Path(source).resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Missing {name} directory: {path}")
        paths[name] = str(path)
    registry.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(registry.parent / (registry.name + ".lock"))):
        if (registry / "inputs.json").exists():
            registered = registry_inputs(registry)
            if registered.get("test_frames", 8) != test_frames:
                raise ValueError("Frame protocol changed; use a fresh registry")
            if registered["paths"] != paths:
                raise ValueError("Input locations changed; use a new E1205 output directory")
            for name, sha in registered["dataset_json_sha256"].items():
                if file_digest(Path(paths["metadata"]) / (name + ".json")) != sha:
                    raise ValueError(f"Metadata changed after input registration: {name}")
            for name, sha in registered["clip_sha256"].items():
                if file_digest(Path(paths["clip"]) / name) != sha:
                    raise ValueError(f"CLIP changed after input registration: {name}")
            for fold in FOLDS:
                if digest(fold_manifest(registry, fold)) != registered["fold_manifests"][fold]:
                    raise ValueError(f"Registered split changed: {fold}")
            return registered
        if registry.exists() and any(registry.iterdir()):
            raise ValueError(f"Refusing to reuse a nonempty unregistered directory: {registry}")
        import experiment_utils
        from run_e1115 import build_training_config
        from run_e1119 import input_identity

        args = SimpleNamespace(seed=SEED, n_epochs=10, batch_size=32, sampler_real_ratio=.30,
                               rgb_root=paths["rgb"], dataset_json_folder=Path(paths["metadata"]),
                               clip_pretrained_path=paths["clip"])
        # This factory merges effort.yaml with the native train/test YAML and B00 settings.
        train, evaluation = build_training_config(args, "B0_NATIVE", registry, experiment_utils, steps=None)
        if test_frames != 8:
            for cfg in (train, evaluation):
                cfg["frame_num"] = {"train": 8, "test": test_frames}
        identity = input_identity(args, train, evaluation)
        if test_frames != 8:
            identity["test_frames"] = test_frames
        for dataset in (TRAIN_DS + ":train", *TEST_DS):
            entry = identity["native_rgb"][dataset]
            if entry.get("missing_files") != 0 or not entry.get("frames"):
                raise ValueError(f"Incomplete registered RGB for {dataset}: {entry}")
        with TemporaryDirectory(prefix=".e1205-inputs-", dir=registry.parent) as temp:
            # The outer temporary folder may be cleaned after a successful rename.
            stage = Path(temp) / "registry"
            manifests = prepare_inputs(stage, args.dataset_json_folder, test_frames=test_frames)
            identity.update(registry_version=REGISTRY_VERSION, seed=SEED, fold_manifests=manifests)
            for fold in FOLDS:
                for phase, cfg in (("train", train), ("eval", evaluation)):
                    atomic_json(scope_dir(stage, fold) / "baseline" / str(SEED) / f"{phase}.json",
                                {**cfg, "e1205_input_identity": identity["input_identity"]})
            atomic_json(stage / "inputs.json", identity)
            if registry.exists():
                registry.rmdir()  # only an empty destination can reach this line
            stage.rename(registry)
        return identity


def fit_bases(registry, fold, batch_size):
    import torch
    from e0924_export import strict_loader
    from e1119_assets import frozen_vision, save_asset
    from e1119_model import hooks, projections
    from e1201_assets import diff_rows, family_rows, split
    from experiment_utils import get_train_loader
    from run_e1021 import seed_everything

    if batch_size < 1:
        raise ValueError("Feature batch size must be positive")
    inputs = registry_inputs(registry)
    manifest = fold_manifest(registry, fold)
    manifest_path = registry / "inputs" / fold / "manifest.json"
    if digest(manifest) != inputs["fold_manifests"][fold]:
        raise ValueError("Registered fold manifest changed")
    if file_digest(manifest_path.parent / f"{TRAIN_DS}.json") != manifest["train_index_sha256"]:
        raise ValueError("Fold training index changed")
    destination = basis_dir(registry, fold)
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected = {"manifest": file_digest(manifest_path), "fold": fold, "seed": SEED,
                "e1205_input_identity": inputs["input_identity"], "fit_version": 1}
    with FileLock(str(destination.parent / (fold + ".lock"))):
        if destination.exists():
            receipt = read(destination / "complete.json")
            if any(receipt.get(k) != v for k, v in expected.items()):
                raise ValueError("Different registry or fitting protocol for existing bases")
            for name, sha in receipt["sha256"].items():
                if file_digest(destination / (name + ".pt")) != sha:
                    raise ValueError(f"Changed basis: {name}")
            return destination
        seed_everything(SEED)
        config = read(scope_dir(registry, fold) / "baseline" / str(SEED) / "train.json")
        dataset = get_train_loader({**config, "dataset_json_folder": str(manifest_path.parent)}).dataset
        native_paths = {canonical(p) for p in dataset.image_list}
        records, positions, groups = [], {}, []
        for group in manifest["fit"]:
            pairs = []
            for frame in group["frames"]:
                indices = []
                for row in frame:
                    path = canonical(row["frames"][0])
                    if path not in native_paths:
                        raise ValueError(f"Basis-fit row is outside this fold's training index: {path}")
                    if path not in positions:
                        positions[path] = len(records)
                        records.append(row)
                    indices.append(positions[path])
                pairs.append(indices)
            groups.append(pairs)
        lookup = torch.tensor(groups, device="cuda")
        methods = manifest["methods"]
        labels = [next(i for i, group in enumerate(FAMILIES.values()) if m in group) for m in methods]
        assignment = lookup.new_tensor(labels).expand(len(groups), -1)
        permuted = lookup.new_tensor([
            [labels[i] for i in sorted(range(len(methods)), key=lambda i:
             key_order("family-label", f"{fold}:{group['group']}:{methods[i]}"))]
            for group in manifest["fit"]])
        vision = frozen_vision(config, "cuda:0")
        points = {n: m for n, m in projections(vision) if n.endswith(("q_proj", "out_proj"))}
        if len(points) != 48:
            raise ValueError("Expected 48 CLIP Q/K/V-shared and O input statistics points")
        captured = {n: [] for n in points}
        with torch.no_grad(), hooks() as handles:
            for name, module in points.items():
                def capture(_, args, point=name):
                    if args[0].shape[1:] != (257, 1024):
                        raise ValueError("Unexpected CLIP projection geometry")
                    captured[point].append(args[0][:, 1:].float().mean(1).cpu())
                handles.append(module.register_forward_pre_hook(capture))
            for batch in strict_loader(dataset, batch_size, records):
                vision(batch["image"].cuda())
        del vision, points
        with TemporaryDirectory(prefix="." + fold + "-", dir=destination.parent) as temp:
            stage = Path(temp) / "bases"
            hashes, unavailable = {}, {}
            for name, features in captured.items():
                sample = torch.cat(features).to(device="cuda", dtype=torch.float64)[lookup]
                method, common, _ = diff_rows(sample)
                parent, high, low, _ = split(method, common)
                axes = {"H8": high, "L8": low}
                for arm, family in (("F-between", assignment), ("F-perm", permuted)):
                    within, between = family_rows(sample[:, :, 1:], family)
                    try:
                        _, upper, lower, _ = split(within, between, parent=parent)
                    except ValueError:
                        unavailable.setdefault(arm, []).append(name)
                        continue
                    # Preserve the native E1201 definitions, including the permuted upper half.
                    axes[arm] = lower if arm == "F-between" else upper
                for arm, u in axes.items():
                    if not torch.allclose(u.T @ u, torch.eye(8, device=u.device, dtype=u.dtype), atol=1e-6):
                        raise ValueError(f"Non-orthogonal input basis: {arm}/{name}")
                    save_asset(stage / arm, name, u.float().cpu(), hashes)
            atomic_json(stage / "complete.json", {**expected, "sha256": hashes,
                        "unavailable_arms": unavailable, "fit_groups": len(groups), "fit_frames": len(records)})
            stage.rename(destination)
        return destination


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True, dest="action")
    for action in ("initialize", "bases"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--registry", type=Path, required=True)
        if action == "initialize":
            for name in ("rgb", "metadata", "clip"):
                cmd.add_argument("--" + name, type=Path, required=True)
        else:
            cmd.add_argument("--fold", choices=FOLDS, required=True)
            cmd.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()
    if args.action == "initialize":
        print(initialize(args.registry, args.rgb, args.metadata, args.clip)["input_identity"])
    else:
        print(fit_bases(args.registry.resolve(), args.fold, args.batch_size))


if __name__ == "__main__":
    main()

