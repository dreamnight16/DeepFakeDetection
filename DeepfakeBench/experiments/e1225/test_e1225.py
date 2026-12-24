import sys
from pathlib import Path
import pytest
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protocol import ARMS, BASE_ARMS, active, aligned_groups, sample  # noqa: E402
from pair_ops import auxiliary_grad, correct_step, install_shared, pair_terms  # noqa: E402
from diagnose import measurements  # noqa: E402


def test_pair_fold_and_frame_intersection():
    index = {}
    for method in ("FF-real", *active("FF-NT")):
        clips = {}
        for source in ("12", "34"):
            seq = source if method == "FF-real" else source + "_99"
            ids = list(range(10)) if method == "FF-real" else list(range(7, 17))
            clips[seq] = {"frames": [f"{method}/{seq}/{i}.png" for i in ids]}
        index[method] = {"train": {"c23": clips}}
    groups, stats = aligned_groups(index, "FF-NT")
    assert stats["common_frames"] == 2
    rows = sample(groups, sorted(groups), 4)
    assert rows == sample(groups, sorted(groups), 4)
    assert rows[0][0] != rows[1][0]
    assert all(len(row) == 4 and all(p.endswith("/7.png") for p in row) for row in rows)


class ToyDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Linear(48, 6)
        self.head = nn.Linear(6, 2)

    def forward(self, data):
        feat = self.body(data["image"].flatten(1))
        return {"feat": feat, "cls": self.head(feat)}


@pytest.mark.parametrize("arm", [ARMS[k] for k in BASE_ARMS])
def test_step(arm):
    model = ToyDetector()
    params = tuple(model.parameters())
    opt = torch.optim.Adam(params, lr=2e-4)
    x = torch.randn(10, 3, 4, 4)
    loss, margin = pair_terms(model, x, arm)
    assert (loss is None) == (not arm.objective)
    extra = auxiliary_grad(loss, params, arm)
    if arm.objective == "response":
        assert extra[0] is not None and extra[-2:] == (None, None)
    if arm.feedback:
        grad = torch.autograd.grad(margin, params)
        before = [p.detach().clone() for p in params]
    F.cross_entropy(model({"image": x})["cls"], torch.arange(10) % 2).backward()
    if extra:
        for p, g in zip(params, extra):
            if g is not None:
                p.grad.add_(g, alpha=0.1)
    opt.step()
    if arm.feedback:
        stats = correct_step(params, before, grad, margin.detach())
        assert stats.isfinite().all() and stats[1] >= 0
    assert all(p.isfinite().all() for p in params)


def test_feedback_bound_and_target():
    p = torch.tensor([-0.1, 1.0])
    stats = correct_step([p], [torch.zeros(2)], [torch.tensor([1., 0.])], torch.tensor(0.))
    assert torch.allclose(p, torch.tensor([0.1, 1.0]))
    assert stats[1].item() == pytest.approx(0.2)
    p = torch.tensor([-0.1])
    correct_step([p], [torch.zeros(1)], [torch.ones(1)], torch.tensor(0.))
    assert p.item() == pytest.approx(-0.075)


def test_shared_identity_and_reload():
    model = nn.Module()
    # Reuse frozen weights to keep the test small, while retaining 96 distinct projections.
    model.backbone = nn.ModuleList([nn.Module() for _ in range(24)])
    weight = nn.Parameter(torch.eye(1024), requires_grad=False)
    for layer in model.backbone:
        for key in ("q_proj", "k_proj", "v_proj", "out_proj"):
            projection = nn.Linear(1, 1024)
            projection.weight = weight
            setattr(layer, key, projection)
    model.head = nn.Linear(1024, 2)
    x = torch.randn(2, 1024)
    expected = model.backbone[0].q_proj(x)
    install_shared(model)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 1050626
    assert torch.equal(expected, model.backbone[0].q_proj(x))
    assert model.backbone[0].q_proj.matrix is model.backbone[23].out_proj.matrix
    model.load_state_dict(model.state_dict(), strict=True)


def test_common_logit_shift():
    q = torch.tensor([0., 2., 1., 4., 5., 7., 6., 9.])
    pred = {"cls": torch.stack((torch.zeros_like(q), q), dim=1), "feat": torch.eye(8)}
    measured = measurements(pred, 2, True)
    assert measured["margin_shift"].eq(0).all()
    assert measured["logit_fake_shift"].eq(5).all()
    assert "margin" not in measurements(pred, 2, False)
