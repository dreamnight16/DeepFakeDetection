"""Produce native scores and aligned causal readout comparisons."""

import time

import numpy as np
from sklearn.metrics import roc_auc_score

from e0924_export import strict_loader
from e1201_protocol import METHODS, ROUTES, canonical, validate_rows
from g21.io import atomic_json
from run_e1001 import export_scores, readout_metrics, save_npz
from run_g25 import TEST_DS, TRAIN_DS


def evaluate(model, config, destination, datasets=TEST_DS, records=None, *, on_dataset_end=None):
    import torch
    from e1119_eval import TimedDetector, means, video_rows
    from experiment_utils import get_data_loader
    from run_e1021 import seed_everything

    identities, metrics = {}, {}
    for name in datasets:
        seed_everything(config["manualSeed"])
        dataset = get_data_loader(config, name if records is None else TRAIN_DS).dataset
        rows = None if records is None else records[name]
        paths = dataset.image_list if rows is None else [p for row in rows for p in row["frames"]]
        labels = dataset.label_list if rows is None else [
            dataset.config["label_dict"][row["label_name"]] for row in rows for _ in row["frames"]]
        loader = strict_loader(dataset, config["test_batchSize"], rows)
        timer = TimedDetector(model)
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        frames = export_scores(timer, loader, auxiliary_enabled=False)
        wall = time.perf_counter() - start
        videos = video_rows(frames)
        identities[name] = validate_rows(frames, videos, [canonical(p) for p in paths],
                                         [int(x != 0) for x in labels])
        count = len(videos["label"])
        metrics[name] = {**readout_metrics(frames, frames["cls_prob"]), "status": "OK",
                         "forward_seconds": timer.seconds, "wall_seconds": wall,
                         "wall_seconds_per_video": wall / count, "forward_seconds_per_video": timer.seconds / count,
                         "first_batch_seconds": timer.batch_seconds, "first_batch_size": timer.batch_size,
                         "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
        folder = destination / name
        folder.mkdir(parents=True, exist_ok=True)
        save_npz(folder / "frames.npz", frames)
        save_npz(folder / "videos.npz", videos)
        atomic_json(folder / "metrics.json", metrics[name])
        if on_dataset_end is not None:
            on_dataset_end(name)
    result = {"status": "OK", "datasets": metrics, "missing_datasets": [], **means(metrics)}
    atomic_json(destination / "evaluation.json", {**result, "identities": identities})
    return metrics


def load_rows(path):
    with np.load(path, allow_pickle=False) as bundle:
        return dict(bundle)


def ff_scores(videos, records, score="prob_fake"):
    ids = {p: i for i, p in enumerate(videos["video_id"])}
    groups = [r["group"] for r in records["FF-real"]]
    result = {}
    for name, rows in records.items():
        if [r["group"] for r in rows] != groups:
            raise ValueError("FF++ matching order differs by method")
        index = [ids[r["video_id"]] for r in rows]
        if any(videos["label"][i] != (name != "FF-real") for i in index):
            raise ValueError(f"Video label disagrees with registered FF++ {name}")
        result[name] = videos[score][index]
    return np.asarray(groups), result


def matched_metrics(folder, records):
    from e1119_eval import video_rows

    videos = load_rows(folder / TRAIN_DS / "videos.npz")
    frames = load_rows(folder / TRAIN_DS / "frames.npz")
    logits = video_rows({**frames, "cls_prob": frames["global_log_odds"]})
    if not np.array_equal(logits["video_id"], videos["video_id"]):
        raise ValueError("Video identities changed under logit aggregation")

    def metrics(values):
        _, scores = ff_scores(values, records)
        real = scores["FF-real"]
        fakes = np.stack([scores[m] for m in METHODS])
        return {"method_auc": {m: binary_auc(real, scores[m]) for m in METHODS},
                "within_source_range": float(np.ptp(fakes, axis=0).mean()),
                "fake_minus_real": float(fakes.mean() - real.mean())}

    return {"probability": metrics(videos), "mean_log_odds": metrics(logits)}


def binary_auc(real, fake):
    return float(roc_auc_score(np.repeat([0, 1], [len(real), len(fake)]), np.r_[real, fake]))


class RoutedDetector:
    def __init__(self, model, rule, basis):
        self.model = model
        self.rule = rule
        self.basis = basis
        self.energy = None

    def parameters(self):
        return self.model.parameters()

    def eval(self):
        self.model.eval()

    def __call__(self, inputs, **kwargs):
        import torch
        from e1119_model import OFF, PROJECTIONS, REFERENCE, base_only, blocks, hooks, native_delta, paired_forward
        from detectors.effort_detector_e1124 import FULL_READ
        from e1119_model import setting

        layers = blocks(self.model)
        current = {}

        def bypass_reference(module, args, output):
            return base_only(module, args, output) if OFF.get() else output

        def replace(module, args, output, name):
            actual = args[0]
            delta = actual.float() - REFERENCE.get()[module].float()
            removed = (delta @ self.basis) @ self.basis.T
            if self.rule == "attenuated":
                norm = delta.norm(dim=-1, keepdim=True)
                scale = removed.norm(dim=-1, keepdim=True) / norm.clamp_min(1e-20)
                removed = delta * scale
            update = native_delta(module, removed.to(actual.dtype))
            full = native_delta(module, actual)
            current[name] = torch.stack((update.float().square().mean(dim=(1, 2)),
                                         full.float().square().mean(dim=(1, 2))), dim=1)
            return output - update

        with setting(FULL_READ, True):
            if self.rule == "full":
                return self.model(inputs, **kwargs)
            with hooks() as handles:
                for name in PROJECTIONS:
                    mod = getattr(layers[22].self_attn, name)
                    if not hasattr(mod, "delta"):
                        handles.append(mod.register_forward_hook(bypass_reference))
                for name in PROJECTIONS[:3]:
                    mod = getattr(layers[23].self_attn, name)
                    def hook(module, args, output, name=name):
                        return replace(module, args, output, name)
                    handles.append(mod.register_forward_hook(hook))
                output = paired_forward(layers, (22,), lambda: self.model(inputs, **kwargs))
                self.energy = torch.stack([current[k] for k in PROJECTIONS[:3]], dim=1)
                return output


class EnergyDetector(RoutedDetector):
    def __init__(self, model, rule, basis):
        super().__init__(model, rule, basis)
        self.batches = []

    def __call__(self, inputs, **kwargs):
        result = super().__call__(inputs, **kwargs)
        if self.energy is not None:
            self.batches.append(self.energy.cpu().numpy())
        return result


def video_response(folder, detector):
    frames = load_rows(folder / "frames.npz")
    videos = load_rows(folder / "videos.npz")
    if not detector.batches:
        return None
    all_energy = np.concatenate(detector.batches)
    if len(all_energy) != len(frames["labels"]):
        raise ValueError("Response measurements are not aligned to frame predictions")
    ids = {name: i for i, name in enumerate(videos["video_id"])}
    indices = [ids[name] for name in frames["video_id"]]
    energy = np.zeros((len(ids), 3, 2))
    np.add.at(energy, indices, all_energy)
    energy /= videos["frame_count"][:, None, None]
    return {str(label): (m[:, 0] / (m[:, 1] + 1e-8)).tolist()
            for label in (0, 1) for m in [energy[videos["label"] == label].mean(axis=0)]}


def flips(label, ref, out):
    count = np.zeros(3, dtype=np.int64)
    for start in range(0, len(ref[label == 1]), 128):
        a = ref[label == 1][start:start + 128, None] - ref[label == 0]
        b = out[label == 1][start:start + 128, None] - out[label == 0]
        count += (np.count_nonzero(a * b < 0), np.count_nonzero((a == 0) | (b == 0)), a.size)
    return {"flipped": int(count[0]), "tied_either": int(count[1]), "pairs": int(count[2]),
            "rate": float(count[0] / count[2])}


def same_rows(first, second, keys):
    if any(not np.array_equal(first[k], second[k]) for k in keys):
        raise ValueError("Archived and current prediction identities disagree")


def replay(model, config, destination, real, random, original, trained, manifest):
    import torch
    from e1119_eval import native_loader

    model.eval()
    device = next(model.parameters()).device
    inputs = {"image": next(iter(native_loader(config, TRAIN_DS)))["image"].to(device)}
    with torch.no_grad():
        expected = RoutedDetector(model, "full", real)(inputs, inference=True)["cls"]
        control = RoutedDetector(model, "zero", torch.zeros_like(real))(inputs, inference=True)["cls"]
        torch.testing.assert_close(expected, control, atol=5e-5, rtol=5e-5)
    energies, readouts = {}, {}
    for rule in ROUTES:
        bases = random if rule == "random" else real
        dest = destination / rule
        dest.mkdir(exist_ok=True)
        detector = EnergyDetector(model, rule, bases)
        # Discard measurement batches at dataset boundaries.
        energies[rule] = {}
        measures = {}
        for dataset in TEST_DS:
            measures[dataset] = evaluate(detector, config, dest, [dataset])[dataset]
            energies[rule][dataset] = video_response(dest / dataset, detector)
            detector.batches.clear()
        atomic_json(dest / "route_metrics.json", measures)
        readouts[rule] = {"datasets": {}, "matched": matched_metrics(dest, manifest["test"])}
        for dataset in TEST_DS:
            folder = dest / dataset
            rows = load_rows(folder / "videos.npz")
            baseline = load_rows(destination / "full" / dataset / "videos.npz")
            same_rows(rows, baseline, ("video_id", "label", "frame_count"))
            root = load_rows(original / dataset / "videos.npz")
            same_rows(rows, root, ("video_id", "label", "frame_count"))
            frames = load_rows(folder / "frames.npz")
            archived_frames = load_rows(original / dataset / "frames.npz")
            same_rows(frames, archived_frames, ("path", "labels", "video_id"))
            if rule == ("full" if trained == "B00" else "real"):
                np.testing.assert_allclose(rows["prob_fake"], root["prob_fake"], atol=5e-4, rtol=5e-4)
                np.testing.assert_allclose(frames["global_log_odds"], archived_frames["global_log_odds"],
                                           atol=2e-3, rtol=5e-4)
            f = load_rows(destination / "full" / dataset / "frames.npz")
            auc = float(roc_auc_score(rows["label"], rows["prob_fake"]))
            readouts[rule]["datasets"][dataset] = {
                "auc": auc, "delta_pp": 100 * (auc - roc_auc_score(baseline["label"], baseline["prob_fake"])),
                "mean_abs_logit_change": float(np.abs(f["global_log_odds"] - frames["global_log_odds"]).mean()),
                **flips(rows["label"], baseline["prob_fake"], rows["prob_fake"]),
            }
    atomic_json(destination / "replay.json", {"readouts": readouts, "energy": energies,
                                             "zero_max_logit_error": float((expected - control).abs().max())})
