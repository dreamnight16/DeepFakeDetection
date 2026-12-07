"""Regression tests for method targets, the collapsed detection score and export."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent),str(HERE.parents[1]/"training")]
from e1201_protocol import METHODS, TRAIN_DS
from method_generator import MethodPredictions, build_for_eval, class_names, training_targets
from run_e1001 import save_npz
from e1119_eval import video_rows


class TinyB00(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.head = nn.Linear(4,2)

    def features(self,batch):
        return batch["image"].flatten(1)

    def get_losses(self,batch,pred):
        return {"overall": F.cross_entropy(pred["cls"],batch["label"])}


@pytest.mark.parametrize("fold",["ALL",*METHODS])
def test_source_fold_training_and_reload(fold):
    names = class_names(fold)
    cfg = {"model_name":"effort"}
    registry = {"effort":TinyB00}
    record = {"arm":"GeneratorCE","fold":fold,"classes":list(names)}
    torch.manual_seed(17)
    binary = TinyB00(cfg)
    initial_rng = torch.get_rng_state()
    torch.manual_seed(17)
    model = build_for_eval(cfg,record,registry)
    assert torch.equal(initial_rng,torch.get_rng_state())
    assert fold not in names
    assert model.head.weight.shape == (len(names),4)
    target = torch.arange(len(names)).repeat(3)
    batch = {"image":torch.randn(len(target),1,2,2),"label":target.ne(0).long(),"method_target":target}
    pred = model(batch)
    torch.testing.assert_close(pred["cls"],binary.head(binary.features(batch)))
    torch.testing.assert_close(pred["prob"],pred["method_logits"].softmax(1)[:,1:].sum(1))
    loss = model.get_losses(batch,pred)["overall"]
    torch.testing.assert_close(loss,F.cross_entropy(pred["method_logits"],target))
    opt = torch.optim.Adam(model.parameters(),lr=.01)
    loss.backward()
    opt.step()
    assert not torch.equal(model.head.weight[1],model.head.weight[2])
    model.eval()
    again = build_for_eval(cfg,record,registry)
    again.load_state_dict(model.state_dict(),strict=True)
    torch.testing.assert_close(again.eval()(batch)["method_logits"],model(batch)["method_logits"])
    assert torch.isfinite(model.get_losses({"label":batch["label"]},model(batch))["overall"])
    model.train()
    with pytest.raises(ValueError,match="binary"):
        model.get_losses({**batch,"label":1-batch["label"]},model(batch))


def test_reject_method_leak_and_contradictory_frame():
    names = class_names("FF-NT")
    index = {m:{"train":{"c23":{"v":{"label":m,"frames":[f"./{m}/v/1.png"]}}}} for m in names}
    assert training_targets(index,names)["FF-DF/v/1.png"] == 1
    with pytest.raises(ValueError,match="vocabulary"):
        training_targets({**index, "FF-NT":index["FF-DF"]},names)
    index["FF-FS"]["train"]["c23"]["v"]["frames"] = ["FF-DF/v/1.png"]
    with pytest.raises(ValueError,match="Conflicting"):
        training_targets(index,names)


def test_native_export_probabilities_and_unseen_rows(tmp_path):
    names = class_names("FF-NT")
    truth_names = ("FF-real",*METHODS)
    ids = np.asarray([f"dataset/{name}/video" for name in truth_names])
    # The first video has highest individual probability on real, yet total fake mass exceeds 0.5.
    probs = np.array([[.4,.2,.2,.2],[.1,.72,.1,.08],[.1,.08,.72,.1],[.1,.1,.08,.72],[.1,.08,.74,.08]])
    frames = {"video_id":np.tile(ids,2),"path":np.asarray([v+f"/{i}.png" for i in range(2) for v in ids]),
              "labels":np.tile([0,1,1,1,1],2)}
    fp = np.concatenate([probs,.8*probs+.2/4])
    frames["cls_prob"] = fp[:,1:].sum(1)
    folder = tmp_path/TRAIN_DS
    folder.mkdir()
    save_npz(folder/"frames.npz",frames)
    save_npz(folder/"videos.npz",video_rows(frames))
    manifest = {"test":{m:[{"video_id":v}] for m,v in zip(truth_names,ids)}}
    exporter = MethodPredictions(tmp_path,manifest,names)
    for p in np.array_split(fp,2):
        exporter.capture(None,(),{"method_logits":torch.tensor(np.log(p))})
    exporter.finish(TRAIN_DS)
    with np.load(folder/"method_posteriors.npz",allow_pickle=False) as saved:
        np.testing.assert_allclose(saved["video_prob"],(fp[:5]+fp[5:])/2,atol=1e-6)
        assert saved["video_truth"].tolist() == list(truth_names)
    from e1201_protocol import read
    report = read(folder/"method_metrics.json")["video"]
    assert report["counts"][-1] == [0,0,1,0]
    assert report["known_n"] == 4 and report["unseen_n"] == 1 and report["known_accuracy"] == 1
    by_method = report["detection_and_attribution_by_method"]
    assert by_method["FF-NT"]["detected_wrong_method"] is None
    assert by_method["FF-NT"]["detected_attributed_to"]["FF-F2F"] == 1
    assert (folder/"video_method_confusion.csv").is_file()
    assert not exporter.batches
