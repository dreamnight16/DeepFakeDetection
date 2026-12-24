"""E1205 native entry, with a separate aligned auxiliary pass on treatment arms only."""
from protocol import ARMS, FRAMES, SEED, aligned_groups, sample
from extensions import Extension, install_dual
from method_native import MethodTrainer, native, run_native
from e1201_protocol import read, TRAIN_DS
from g21.io import atomic_json
from pair_ops import auxiliary_grad, correct_step, install_shared, load_groups, pair_terms
import torch
from pathlib import Path


class ExperimentTrainer(MethodTrainer):
    def train_epoch(self, epoch, train_data_loader, test_data_loaders=None):
        if self.spec["frame_num"] != FRAMES:
            raise ValueError("Expected native 8/32 frame protocol")
        self.recipe = ARMS[self.arm]
        if not self.recipe.objective and not self.recipe.feedback:
            return super().train_epoch(epoch, train_data_loader, test_data_loaders)
        self.dataset = train_data_loader.dataset
        if epoch == 0:
            path = Path(self.spec["e1201_manifest"]).parent / (TRAIN_DS + ".json")
            self.groups, coverage = aligned_groups(read(path)[TRAIN_DS], self.spec["e1201_fold"])
            self.sources = sorted(self.groups)
            atomic_json(self.folder / "coverage.json", coverage)
            self.params = [p for p in self.model.parameters() if p.requires_grad]
            self.optimizer.register_step_pre_hook(self.add_auxiliary)
            self.extension = None
            factors = self.recipe.factors
            if factors:
                teacher = None
                if self.recipe.teacher:
                    base = self.folder.parents[2] / self.recipe.teacher / f"seed{SEED}"
                    dest = base / read(base / "selected.json")["attempt"]
                    cache = read(dest / "teacher_train.json")
                    identity = cache["identity"]
                    if (identity["arm"] != self.recipe.teacher or identity["fold"] != self.spec["e1201_fold"]
                            or identity["manifest"] != self.spec["e1201_manifest_sha256"]
                            or identity["checkpoint"] != read(dest / "training.json")["selections"]["cdf"]["checkpoint_sha256"]):
                        raise ValueError("Teacher source differs from selected fold")
                    teacher = cache["logits"]
                    atomic_json(self.folder / "teacher.json", identity)
                self.extension = Extension(factors, self.params, self.spec, teacher)
        self.stats = []
        self.extra_stats = []
        result = super().train_epoch(epoch, train_data_loader, test_data_loaders)
        means = torch.stack(self.stats).mean(0)
        if not torch.isfinite(means).all():
            raise ValueError("Nonfinite E1225 training statistics")
        atomic_json(self.folder / f"pair_epoch_{epoch}.json", dict(zip(
            ("margin", "auxiliary", "adam_predicted_change", "feedback_change", "feedback_rate"),
            means.tolist())))
        if self.extra_stats and self.extra_stats[0]:
            metrics = {key: torch.stack([r[key] for r in self.extra_stats]).mean().item()
                       for key in self.extra_stats[0]}
            atomic_json(self.folder / f"extension_epoch_{epoch}.json", metrics)
        return result

    @torch.no_grad()
    def add_auxiliary(self, optimizer, args, kwargs):
        if self.extra is not None:
            for p, g in zip(self.params, self.extra):
                if g is not None:
                    p.grad.add_(g, alpha=0.1)
            self.extra = None

    def train_step(self, data):
        if not self.recipe.objective and not self.recipe.feedback:
            return super().train_step(data)
        rows = sample(self.groups, self.sources, self.steps)
        self.steps += 1
        images = load_groups(self.dataset, rows, data["image"].device)
        if self.extension:
            aux, margin, self.extra = self.extension.prepare(
                self.model, images, rows, self.steps - 1, self.epoch)
        else:
            aux, margin = pair_terms(self.model, images, self.recipe)
            self.extra = auxiliary_grad(aux, self.params, self.recipe)
        if self.recipe.feedback:
            gradient = torch.autograd.grad(margin, self.params)
            before = [p.detach().clone() for p in self.params]
        result = super().train_step(data)
        feedback = (correct_step(self.params, before, gradient, margin.detach())
                    if self.recipe.feedback else margin.new_zeros(3))
        if self.extension:
            feedback = self.extension.finish(self.epoch)
            self.extra_stats.append(self.extension.stats)
        value = aux.detach() if aux is not None else margin.new_zeros(())
        self.stats.append(torch.cat((torch.stack((margin.detach(), value)), feedback)))
        return result


if __name__ == "__main__":
    original = native.choose_optimizer

    def choose_optimizer(model, config):
        if ARMS[config["e1205_arm"]].shared:
            install_shared(model)
        if "Dual" in ARMS[config["e1205_arm"]].factors:
            install_dual(model)
        return original(model, config)

    native.choose_optimizer = choose_optimizer
    run_native(ExperimentTrainer)
