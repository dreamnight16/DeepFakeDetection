"""Train E1201 through the native Effort trainer with fold-local selection."""

import hashlib
import os
from pathlib import Path
import random
from types import MethodType

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import train as native
from e0924_export import strict_loader
from e1119_model import projections
from e1201_protocol import BUDGET, FULL, SEED, canonical, validate_rows
from e1119_eval import video_rows
from experiment_utils import get_data_loader
from g21.io import atomic_json, digest, file_digest
from run_e1001 import export_scores
from run_g25 import TRAIN_DS, VAL_DS


def factors(module):
    if hasattr(module, "fan_in_fan_out"):
        return module.lora_A, module.lora_B
    return module.lora_A.T, module.lora_B.T


def update_energy(module, basis):
    a, b = [v.float() for v in factors(module)]
    a_u = a @ basis
    gram = b.T @ b
    total = (gram * (a @ a.T)).sum().clamp_min(0) * module.scaling ** 2
    blocked = (gram * (a_u @ a_u.T)).sum().clamp_min(0) * module.scaling ** 2
    return blocked / (total + 1e-12), total


@torch.no_grad()
def project(modules):
    for module, basis in modules:
        a, _ = factors(module)
        a.sub_((a.float() @ basis) @ basis.T)


def frozen_rng(call):
    state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            return call()
    finally:
        random.setstate(state[0])
        np.random.set_state(state[1])


def save_model(path, model):
    tmp = path.with_suffix(".tmp")
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, path)


class Trainer(native.Trainer):
    def __init__(self, config, model, optimizer, scheduler, logger, metric_scoring):
        super().__init__(config, model, optimizer, scheduler, logger, metric_scoring)
        self.arm = config["e1201_arm"]
        self.folder = Path(config["e1119_record_dir"])
        self.spec = native.yaml.safe_load((self.folder / "train.yaml").read_text(encoding="utf-8"))
        self.selection = self.spec["e1201_selection"]
        from e1201_protocol import read

        manifest_path = self.spec["e1201_manifest"]
        if file_digest(manifest_path) != self.spec["e1201_manifest_sha256"]:
            raise ValueError("Fold manifest changed after submission")
        self.manifest = read(manifest_path)
        self.modules = []
        self.rank = 0
        basis_folder = self.spec.get("e1201_basis")
        if basis_folder:
            basis_folder = Path(basis_folder)
            manifest = read(basis_folder.parent / "complete.json")["sha256"]
            cache = {}
            for name, mod in projections(self.model.backbone):
                point = name.rsplit(".", 1)[0] + (".out_proj" if name.endswith("out_proj") else ".q_proj")
                if point not in cache:
                    path = basis_folder / f"{point}.pt"
                    if file_digest(path) != manifest[f"{basis_folder.name}/{point}"]:
                        raise ValueError(f"Changed basis: {path}")
                    cache[point] = torch.load(path, map_location=mod.weight.device, weights_only=True)
                basis = cache[point]
                self.modules.append((mod, basis))
                self.rank = basis.shape[1]
            if len(self.modules) != 96:
                raise ValueError("Expected 96 constrained projections")
        if config["manualSeed"] != SEED or config.get("use_mixup") or config["optimizer"]["type"] != "adam":
            raise ValueError("Expected original seed, hard-label CE and Adam")
        self.hard = bool(self.modules) and self.arm not in ("S-M", "S-R")
        initial = {}
        for name, module in projections(self.model.backbone):
            a, b = factors(module)
            if torch.count_nonzero(b):
                raise ValueError("Initial effective LoRA update must be zero")
            initial[name] = [a.detach().cpu().tolist(), b.detach().cpu().tolist()]
        atomic_json(self.folder / "lora_initial.json", {"sha256": digest(initial)})
        self.shadow_best = -1
        self.pair_supervision = None
        if self.spec.get("e1201_targets"):
            from e1201_learning import PairSupervision

            target_path = self.spec["e1201_targets"]
            if file_digest(target_path) != self.spec["e1201_targets_sha256"]:
                raise ValueError("Distillation targets changed after submission")
            self.pair_supervision = PairSupervision(
                self.spec["e1201_eval_config"], target_path, self.spec["e1201_fold"], self.arm)
            original = self.model.get_losses

            def pair_loss(model, data, prediction):
                losses = original(data, prediction)
                if model.training:
                    losses["overall"] = losses["overall"] + self.pair_supervision.loss(model)
                return losses

            self.model.get_losses = MethodType(pair_loss, self.model)
        if self.hard:
            optimizer.register_step_post_hook(self.after_step)
        if self.arm in ("S-M", "S-R"):
            original = self.model.get_losses

            def get_losses(model, data, prediction):
                losses = original(data, prediction)
                if model.training and self.active:
                    with torch.autocast(device_type="cuda", enabled=False):
                        q, total = self.measure()
                        penalty = .1 * (q / (16 / 1024) - 1).clamp_min(0).square().mean()
                        self.record(q, total)
                        if self.observed == 1:
                            params = [a for module, _ in self.modules for a in factors(module)]
                            self.gradient_norms = {
                                name: float(sum(g.square().sum() for g in torch.autograd.grad(
                                    term, params, retain_graph=True)).sqrt())
                                for name, term in (("ce", losses["overall"]), ("penalty", penalty))}
                    losses["overall"] = losses["overall"] + penalty
                return losses

            self.model.get_losses = MethodType(get_losses, self.model)

    def measure(self):
        return tuple(torch.stack(items) for items in zip(
            *(update_energy(module, basis) for module, basis in self.modules)))

    def record(self, q, total):
        self.observed += 1
        self.statistics += torch.stack((q.detach(), total.detach(), q.detach() > (16 / 1024)))

    def after_step(self, *_):
        if self.active:
            project(self.modules)
            if self.arm in BUDGET:
                with torch.no_grad():
                    self.record(*self.measure())

    def train_step(self, data_dict):
        if self.input_sample is None:
            keys = ("label", "image")
            self.input_sample = {key: hashlib.sha256(
                data_dict[key].detach().cpu().contiguous().numpy().tobytes()).hexdigest() for key in keys}
        return super().train_step(data_dict)

    def train_epoch(self, epoch, train_data_loader, test_data_loaders=None):
        if len(train_data_loader) != 575:
            raise ValueError(f"Expected 575 native training steps, got {len(train_data_loader)}")
        self.active = bool(self.modules) and (epoch > 0 or self.arm not in BUDGET)
        if self.hard and epoch == (1 if self.arm in BUDGET else 0):
            project(self.modules)
        self.observed = 0
        self.input_sample = None
        if self.pair_supervision is not None:
            self.pair_supervision.set_epoch(epoch)
        self.statistics = torch.zeros((3, len(self.modules)), device="cuda")
        self.gradient_norms = {}
        metrics = super().train_epoch(epoch, train_data_loader, test_data_loaders)
        atomic_json(self.folder / f"train_input_epoch_{epoch}.json", self.input_sample)
        if epoch == 0 and self.arm in ("B00", *BUDGET):
            path = self.folder / "warm_state.json"
            state = hashlib.sha256()
            for name, parameter in self.model.named_parameters():
                if parameter.requires_grad:
                    state.update(name.encode())
                    state.update(parameter.detach().cpu().numpy().tobytes())
            atomic_json(path, {"sha256": state.hexdigest()})
        if self.observed:
            atomic_json(self.folder / f"budget_epoch_{epoch}.json", {
                "steps": self.observed, "projection_order": [p for p, _ in projections(self.model.backbone)],
                "mean_q_update2_over_budget": (self.statistics / self.observed).tolist(),
                "first_step_gradient_norm": self.gradient_norms,
            })
        previous = self.model.training
        try:
            value = frozen_rng(lambda: self.validation(epoch))
        finally:
            self.model.train(previous)
        return metrics if metrics is not None else {"avg": {"auc": value}}

    def validation(self, epoch):
        config = self.spec["e1201_eval_config"]
        dataset = get_data_loader(config, TRAIN_DS).dataset
        records = self.manifest["validation"]
        identities, scores = {}, {}
        for method in self.manifest["methods"]:
            rows = [*records["FF-real"], *records[method]]
            loader = strict_loader(dataset, config["test_batchSize"], rows)
            frame = export_scores(self.model, loader, auxiliary_enabled=False)
            video = video_rows(frame)
            paths = [canonical(p) for row in rows for p in row["frames"]]
            labels = [int(row["label_name"] != "FF-real") for row in rows for _ in row["frames"]]
            identities[method] = validate_rows(frame, video, paths, labels)
            scores[method] = float(roc_auc_score(video["label"], video["prob_fake"]))
        score = float(np.mean(list(scores.values())))
        if scores.keys() != set(self.manifest["methods"]):
            raise ValueError("Validation included an unregistered method")
        atomic_json(self.folder / f"ff_val_epoch_{epoch}.json", {
            "epoch": epoch, "method_auc": scores, "macro_video_auc": score, "identities": identities,
        })
        if score > self.shadow_best:
            self.shadow_best = score
            path = self.folder / "ff_val_best.pth"
            if self.selection != VAL_DS:
                path = self.folder / "native_logs" / "test" / "avg" / "ckpt_best.pth"
                path.parent.mkdir(parents=True, exist_ok=True)
            save_model(path, self.model)
            best = {"checkpoint": str(path.resolve()), "selection_dataset": "FF++/val",
                    "macro_video_auc": score, "epoch": epoch, "iteration": 574,
                    "step": (epoch + 1) * 575 - 1}
            atomic_json(self.folder / "ff_val_best.json", best)
            if self.selection != VAL_DS:
                atomic_json(self.folder / "best.json", best)
        return score


def seed_augmentation_worker(_):
    info = torch.utils.data.get_worker_info()
    transform = info.dataset.transform
    if hasattr(transform, "set_random_seed"):
        transform.set_random_seed(info.seed % (2 ** 32))


if __name__ == "__main__":
    native.Trainer = Trainer
    original_train_loader = native.prepare_training_data
    original_prepare = native.prepare_testing_data

    def prepare_training_data(config):
        loader = original_train_loader(config)
        if loader.num_workers:
            loader.worker_init_fn = seed_augmentation_worker
        elif hasattr(loader.dataset.transform, "set_random_seed"):
            loader.dataset.transform.set_random_seed(config["manualSeed"])
        return loader

    def prepare_testing_data(config):
        if config["e1201_fold"] == FULL:
            # The native CDF selection must read the original metadata, not the training overlay.
            return original_prepare({**config, "dataset_json_folder":
                                     config["e1201_eval_config"]["dataset_json_folder"]})
        return None

    native.prepare_training_data = prepare_training_data
    native.prepare_testing_data = prepare_testing_data
    native.main()
