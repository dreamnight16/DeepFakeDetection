"""Native child process. Arguments are parsed by training/train.py."""
import hashlib
from pathlib import Path
from types import MethodType

import torch
from torch.nn import functional as F

import train as native
import e1201_train as legacy
from e1119_model import projections
from e1201_protocol import METHODS, canonical, read
from g21.io import atomic_json, file_digest
from method_data import IndexedTrainDataset
from method_generator import ARM as GENERATOR, MODEL as GENERATOR_MODEL, detector_type, training_targets
from method_ops import install_anchor, sample_weights, select_paths, verify_basis
from run_g25 import TRAIN_DS, VAL_DS
from methods import cdf_loader

WEIGHTED = {"Early-easy", "Random-easy", "Focal"}


class MethodTrainer(native.Trainer):
    def __init__(self, config, model, optimizer, scheduler, logger, metric_scoring):
        super().__init__(config, model, optimizer, scheduler, logger, metric_scoring)
        self.spec = config
        self.folder = Path(config["e1119_record_dir"])
        self.arm = config["e1205_arm"]
        self.manifest = read(config["e1201_manifest"])
        if (config["e1201_selection"] != VAL_DS or config["test_dataset"] != [VAL_DS]
                or metric_scoring != "auc" or not config["save_avg"] or not config["save_ckpt"]):
            raise ValueError("Checkpoint selection requires native CDF-v2 frame AUC")
        if config.get("dry_run") or (config["start_epoch"], config["nEpochs"]) != (0, 10):
            raise ValueError("E1205 requires the full epoch-0 through epoch-10 training schedule")
        self.cdf_history = []
        self.directions = []
        self.observations = []
        self.selected = set()
        self.steps = 0
        self.weight_totals = []
        if (config["manualSeed"] != config["e1205_seed"] or config["optimizer"]["type"] != "adam"
                or config["use_mixup"] or config["e1115_class_balanced_loss"]
                or config["loss_func"] != "cross_entropy" or config["margin_loss_mode"] != "off"):
            raise ValueError("Seed or CE protocol drift")
        if config.get("e1201_basis"):
            folder = Path(config["e1201_basis"])
            metadata = read(folder.parent / "complete.json")
            if metadata["manifest"] != file_digest(config["e1201_manifest"]):
                raise ValueError("Basis fitted with different fold manifest")
            cache = {}
            for name, module in projections(model.backbone):
                prefix, opname = name.rsplit(".", 1)
                point = prefix + (".out_proj" if opname == "out_proj" else ".q_proj")
                if point not in cache:
                    path = folder / (point + ".pt")
                    if file_digest(path) != metadata["sha256"][f"{folder.name}/{point}"]:
                        raise ValueError(f"Basis digest mismatch in {path}")
                    cache[point] = torch.load(path, map_location=module.weight.device, weights_only=True).float()
                verify_basis(module, cache[point])
                self.directions.append((module, cache[point]))
            if len(self.directions) != 96 or len(cache) != 48:
                raise ValueError("Expected 96 Q/K/V/O projections and 48 input bases")
            if self.arm != "H8-future":
                legacy.project(self.directions)
                optimizer.register_step_post_hook(lambda *_: legacy.project(self.directions))

        if self.arm in WEIGHTED or self.arm == GENERATOR:
            index = read(Path(config["e1201_manifest"]).parent / f"{TRAIN_DS}.json")[TRAIN_DS]
        if self.arm == GENERATOR:
            self.method_targets = training_targets(index,model.classes)
            atomic_json(self.folder/"generator_init.json", {
                "classes":list(model.classes), "binary_head_sha256":model.binary_head_sha256,
                "in_features":model.head.in_features})
        if self.arm in WEIGHTED:
            self.method_index = {canonical(p): m for m in ("FF-real", *self.manifest["methods"])
                                 for record in index[m]["train"]["c23"].values() for p in record["frames"]}
            original = self.model.get_losses

            def get_losses(model, data, pred):
                losses = original(data, pred)
                if model.training:
                    paths = data["name"]
                    ce = F.cross_entropy(pred["cls"], data["label"], reduction="none")
                    strata = [self.method_index[path] for path in paths]
                    if self.epoch == 0:
                        for path, m, value in zip(paths, strata, ce.detach().tolist()):
                            if m != "FF-real":
                                self.observations.append((self.steps, path, m, value))
                    else:
                        ids = torch.tensor([0 if m == "FF-real" else 1 + METHODS.index(m)
                                            for m in strata], device=ce.device)
                        selected = torch.tensor([p in self.selected for p in paths], device=ce.device)
                        weights = sample_weights(ce, ids, selected, self.arm)
                        losses["overall"] = (ce * weights).mean()
                        self.weight_totals.append([float(weights.square().mean()), int(selected.sum()),
                                                   float(losses["overall"].detach()), float(ce.mean().detach())])
                    self.steps += 1
                return losses
            self.model.get_losses = MethodType(get_losses, self.model)

    def save_best(self, epoch, iteration, step, losses_one_dataset_recorder, key, metric_one_dataset):
        if key == "avg":
            by_set = metric_one_dataset["dataset_dict"]
            if set(by_set) != {VAL_DS} or by_set[VAL_DS] != metric_one_dataset["auc"]:
                raise ValueError("Native selection score differs from CDF-v2 frame AUC")
            self.cdf_history.append({"epoch": epoch, "iteration": iteration, "step": step,
                                     "frame_auc": float(by_set[VAL_DS])})
            atomic_json(self.folder / "cdf_history.json", self.cdf_history)
        return super().save_best(epoch, iteration, step, losses_one_dataset_recorder, key, metric_one_dataset)

    def train_step(self, data):
        if self.arm == GENERATOR:
            data["method_target"] = data["label"].new_tensor(
                [self.method_targets[path] for path in data["name"]], dtype=torch.long)
        if not self.first_batch:
            return super().train_step(data)
        self.first_batch = False
        params = [p for p in self.model.parameters() if p.requires_grad]
        before = [p.detach().clone() for p in params]
        with torch.no_grad():
            hashes = {k: hashlib.sha256(data[k].detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                      for k in ("image", "label")}
            atomic_json(self.folder / f"train_input_epoch_{self.epoch}.json", hashes)
        losses, predictions = super().train_step(data)
        with torch.no_grad():
            delta_norm = torch.stack([(p - v).square().sum() for p, v in zip(params, before)]).sum().sqrt()
            grad_norm = torch.stack([p.grad.square().sum() for p in params if p.grad is not None]).sum().sqrt()
        if not torch.isfinite(delta_norm) or not torch.isfinite(grad_norm):
            raise ValueError("Nonfinite first-step parameter update or gradient")
        atomic_json(self.folder / f"optimizer_step_epoch_{self.epoch}.json",
                    {"update_l2": float(delta_norm), "gradient_l2": float(grad_norm)})
        return losses, predictions

    def train_epoch(self, epoch, train_data_loader, test_data_loaders=None):
        self.epoch = epoch
        self.first_batch = True
        if len(train_data_loader) != 575:
            raise ValueError("Expected 575 native steps/epoch")
        if self.arm == "H8-future" and epoch == 1:
            for module, basis in self.directions:
                install_anchor(module, basis)
        self.weight_totals.clear()
        metrics = super().train_epoch(epoch, train_data_loader, test_data_loaders)
        if epoch == 0:
            h = hashlib.sha256()
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    h.update(name.encode())
                    h.update(param.detach().cpu().numpy().tobytes())
            atomic_json(self.folder / "warm_state.json", {"sha256": h.hexdigest()})
            if self.arm in WEIGHTED:
                easy, random = select_paths(self.observations, self.spec["manualSeed"])
                self.selected = easy if self.arm == "Early-easy" else random if self.arm == "Random-easy" else set()
                atomic_json(self.folder / "epoch0_online_difficulty.json", {
                    "columns": ["step", "path", "method", "augmented_online_ce"],
                    "rows": self.observations, "easy": sorted(easy), "random": sorted(random),
                    "source": "epoch0 augmented online CE before each optimizer step"})
                self.observations.clear()
        if self.weight_totals:
            values = torch.tensor(self.weight_totals).mean(dim=0).tolist()
            atomic_json(self.folder / f"weights_{epoch}.json", dict(zip(
                ("mean_weight_squared", "mean_selected_per_batch", "mean_weighted_ce", "mean_ce"), values)))
        return metrics


def run_native(trainer=MethodTrainer):
    native.DETECTOR.register_module(module_name=GENERATOR_MODEL)(detector_type(native.DETECTOR["effort"]))
    original_loader = native.prepare_training_data
    original_test = native.prepare_testing_data

    def prepare_training_data(config):
        if not config.get("e1115_strict_images", False):
            raise ValueError("Training images must fail closed to preserve row identity")
        dataset_cls = native.DeepfakeAbstractBaseDataset
        try:
            if config["e1205_arm"] in WEIGHTED or config["e1205_arm"] == GENERATOR:
                native.DeepfakeAbstractBaseDataset = IndexedTrainDataset
            loader = original_loader(config)
        finally:
            native.DeepfakeAbstractBaseDataset = dataset_cls
        if loader.num_workers:
            loader.worker_init_fn = legacy.seed_augmentation_worker
        elif hasattr(loader.dataset.transform, "set_random_seed"):
            loader.dataset.transform.set_random_seed(config["manualSeed"])
        return loader

    def prepare_testing_data(config):
        # Every fold uses the same registered CDF metadata. Its training loader keeps its own index.
        return cdf_loader(config, original_test)

    native.Trainer = trainer
    native.prepare_training_data = prepare_training_data
    native.prepare_testing_data = prepare_testing_data
    native.main()


if __name__ == "__main__":
    run_native()
