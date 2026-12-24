from pathlib import Path
import sys
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protocol import ARMS, CONTRASTS, TRIPLE, interaction_pp, requested_arms  # noqa: E402
from extensions import (Extension, consensus, decompose, distill, energies,  # noqa: E402
                        install_dual, protect)
from interventions import GRID, transform  # noqa: E402


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Linear(12, 8)
        self.head = nn.Linear(8, 2)

    def features(self, data):
        x = torch.nn.functional.adaptive_avg_pool2d(data["image"], (2, 2))
        return self.body(x.flatten(1))

    def forward(self, data, inference=False):
        z = self.features(data)
        q = self.head(z)
        return {"feat": z, "cls": q, "prob": q.softmax(1)[:, 1]}


CFG = {"mean": [0.4] * 3, "std": [0.25] * 3}
CASES = [name for name, arm in ARMS.items() if arm.factors]


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def test_plan_and_interaction():
    assert len(ARMS) == 31
    assert len(CASES) == 16
    assert "Combined" not in ARMS and "Dual+KD" not in ARMS
    chosen = requested_arms(["DualTeacherKD"])
    assert chosen.index("Dual") < chosen.index("DualTeacherKD")
    assert {"B00", "Pair", "PlainKD", "KD"} <= set(chosen)
    assert ARMS["DualTeacherKD"].teacher == "Dual"
    assert ARMS["DualTeacherKD"].factors == ("KD",)
    assert set(requested_arms([TRIPLE])) >= {
        "Decomp+Grad", "Shared+Grad", "Shared+Decomp", "SharedPair", "Decomp", "Grad"}
    rows = {name: {"auc": 0.5 + 0.01 * (len(a.factors) + a.shared)} for name, a in ARMS.items()}
    rows[TRIPLE]["auc"] += 0.02
    effects = interaction_pp(rows)
    assert set(effects) == set(CONTRASTS) | {TRIPLE}
    assert effects[TRIPLE] == pytest.approx(2)
    assert all(effects[k] == pytest.approx(0) for k in CONTRASTS)
    assert TRIPLE not in interaction_pp({k: v for k, v in rows.items() if k != "Shared+Grad"})


def test_math():
    d = torch.randn(2, 4, 7)
    assert torch.allclose(sum(decompose(d)), d, atol=1e-6)
    assert energies(d).sum().item() == pytest.approx(1)
    gs = torch.tensor([[1., 2., -1., 0.], [3., -1., -3., 2.]])
    assert torch.equal(consensus(gs), torch.tensor([2., 0., -2., 0.]))
    delta, reversal = protect(torch.tensor([-1., 4.]), torch.tensor([1., 0.]))
    assert reversal.item() == 1 and delta.tolist() == [0., 4.]
    student, teacher = torch.randn(2, 5), torch.randn(2, 5)
    shifted = teacher + torch.tensor([[5.], [-3.]])
    assert torch.allclose(distill(student, teacher, True), distill(student, shifted, True))
    assert not torch.allclose(distill(student, teacher, False), distill(student, shifted, False))


@pytest.mark.parametrize("condition", GRID)
def test_grid(condition):
    x = torch.randn(1, 3, 16, 16).repeat(4, 1, 1, 1)
    before = torch.get_rng_state()
    y = transform(x, CFG, condition, 31)
    assert torch.equal(before, torch.get_rng_state())
    assert y.shape == x.shape and y.isfinite().all()
    assert torch.equal(y[0], y[-1])
    assert torch.equal(y, transform(x, CFG, condition, 31))


def exercise(name, device="cpu", methods=4):
    arm = ARMS[name]
    model = Tiny().to(device)
    if arm.shared:
        from pair_ops import SharedProjection
        matrix = nn.Module()
        matrix.weight = nn.Parameter(torch.zeros(12, 12, device=device))
        model.body = SharedProjection(model.body, matrix)
    x = torch.randn(2 * (1 + methods), 3, 16, 16, device=device)
    rows = [[str(s) + "/" + str(g) for g in range(methods + 1)] for s in range(2)]
    teacher = {p: float(i) for row in rows for i, p in enumerate(row)}
    data = {"image": x}
    if "Dual" in arm.factors:
        old = model(data)["cls"].detach()
        install_dual(model)
        assert torch.equal(model(data)["cls"], old)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=2e-4)
    state = Extension(arm.factors, params, CFG, teacher)
    for epoch in range(2):
        loss, margin, extra = state.prepare(model, x, rows, epoch, epoch)
        assert torch.isfinite(loss + margin)
        opt.zero_grad()
        model(data)["cls"].square().mean().backward()
        for p, g in zip(params, extra):
            p.grad.add_(g, alpha=0.1)
        opt.step()
        assert state.finish(epoch).isfinite().all()
        assert all(p.isfinite().all() for p in params)
        assert all(v.isfinite().all() for v in state.stats.values())
    if arm.shared:
        assert matrix.weight.norm() > 0
    if "Early" in arm.factors:
        assert "early_reversal" in state.stats
    if "Dual" in arm.factors:
        new = install_dual(Tiny()).to(device)
        new.load_state_dict(model.state_dict(), strict=True)
        assert model.response_weight.norm() > 0
        assert torch.allclose(new(data, inference=True)["prob"], model(data)["prob"])


@pytest.mark.parametrize("name", CASES)
def test_combination(name):
    exercise(name)


def test_dual_teacher_cache(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from e1201_protocol import TRAIN_DS, active, read
    from run_g25 import VAL_DS
    from g21.io import atomic_json, file_digest
    from methods import SELECTION_PROTOCOL
    from teacher import cache_teacher

    fold = "FF-NT"
    index = {}
    images = {}
    for method in ("FF-real", *active(fold)):
        clips = {}
        for source in ("01", "02"):
            seq = source if method == "FF-real" else source + "_99"
            path = f"{method}/{seq}/1.png"
            clips[seq] = {"frames": [path]}
            images[path] = torch.randn(3, 16, 16)
        index[method] = {"train": {"c23": clips}}
    data = tmp_path / (TRAIN_DS + ".json")
    atomic_json(data, {TRAIN_DS: index})
    manifest = tmp_path / "manifest.json"
    atomic_json(manifest, {"train_index_sha256": file_digest(data)})
    atomic_json(tmp_path / "resolved_train_config.json",
                {"model_name": "toy", "e1201_manifest": str(manifest),
                 "e1201_manifest_sha256": file_digest(manifest)})
    teacher = install_dual(Tiny()).eval()
    with torch.no_grad():
        teacher.response_weight.fill_(1)
    ckpt = tmp_path / "dual.pt"
    torch.save(teacher.state_dict(), ckpt)
    selection = {"selection_dataset": VAL_DS, "frame_auc": 0.8, "checkpoint": str(ckpt),
                 "checkpoint_sha256": file_digest(ckpt)}
    atomic_json(tmp_path / "training.json", {"fold": fold, "arm": "Dual", "primary": "cdf",
                "selection_protocol": SELECTION_PROTOCOL, "selections": {"cdf": selection}})
    dataset = SimpleNamespace(load_rgb=images.__getitem__, to_tensor=lambda x: x, normalize=lambda x: x)
    utilities = SimpleNamespace(DETECTOR={"toy": lambda cfg: Tiny()}, DEVICE="cpu",
                                get_train_loader=lambda cfg: SimpleNamespace(dataset=dataset))
    monkeypatch.setitem(sys.modules, "experiment_utils", utilities)
    cache = read(cache_teacher(tmp_path, fold, "Dual"))
    assert cache["identity"]["arm"] == "Dual"
    assert cache["logits"].keys() == images.keys()
    for path, image in images.items():
        logits = teacher({"image": image[None]})["cls"][0]
        assert cache["logits"][path] == pytest.approx((logits[1] - logits[0]).item(), abs=1e-6)
    with pytest.raises(ValueError):
        cache_teacher(tmp_path, fold, "B00")
