"""Small regression tests for the E1201 recovery path and paired inference."""
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np

import replay
from e1201_capabilities import source_loader
from suite import paired_scores
from g21.io import atomic_json, digest


def test_source_loader_order_is_independent_of_caller(monkeypatch):
    def native_loader(config, dataset):
        frame_ids = list(range(80))
        random.shuffle(frame_ids)
        return SimpleNamespace(dataset=frame_ids)

    monkeypatch.setitem(sys.modules, "experiment_utils", SimpleNamespace(get_data_loader=native_loader))
    import e0924_export
    monkeypatch.setattr(e0924_export, "strict_loader", lambda ds, batch, records: ds)
    expected = list(range(80))
    random.Random(1024).shuffle(expected)
    for seed in (1, 6):
        random.seed(seed)
        prev = random.getstate()
        assert source_loader({"manualSeed": 1024, "test_batchSize": 32}) == expected
        assert random.getstate() == prev


def test_damaged_attempt_retry(tmp_path):
    job = tmp_path / "representation/FF-NT"
    folder = job / "attempt"
    folder.mkdir(parents=True)
    (job / "state.json").write_text(json.dumps({"status": "OK","attempt":"attempt"}))
    (folder/"comparison.json").write_bytes(b"")
    assert replay.completed(tmp_path,"representation/FF-NT") is None
    replay.summarize(tmp_path)
    assert replay.read(tmp_path/"status.json")["representation/FF-NT"] == "DAMAGED"


def test_ff_group_comparison_keeps_ties_and_shared_sources(tmp_path):
    from sklearn.metrics import roc_auc_score
    methods = ["FF-real", *replay.SPEC["folds"][:-1]]
    recs = {m:[{"group":key, "video_id":f"{m}/{i}"} for i,key in enumerate(["01_02","01_02","03_04","03_04"])]
            for m in methods}
    paths = [r["video_id"] for v in recs.values() for r in v]
    labels = np.repeat([0,1,1,1,1],4)
    a = np.array([.2,.5,.3,.5] + [.7,.5,.1,.8]*4)
    b = a[::-1]
    folders = [tmp_path / name for name in ("first","second")]
    for root, p in zip(folders, (a,b)):
        ds = root / replay.TRAIN_DS
        ds.mkdir(parents=True)
        np.savez(ds/"videos.npz", video_id=paths, label=labels, prob_fake=p, frame_count=np.ones(20))
    for fold in ("ALL","FF-NT"):
        one,two,draws = paired_scores(*folders,replay.TRAIN_DS,{"test":recs},fold)
        mask = np.ones(20,dtype=bool) if fold=="ALL" else np.array([p.split("/")[0] in ("FF-real",fold) for p in paths])
        np.testing.assert_allclose([one,two],[roc_auc_score(labels[mask],v[mask]) for v in (a,b)])
        assert len(draws) == 2000 and np.isfinite(draws).all()
        # Both directions in a group always move together. With two groups,
        # the bootstrap can realize exactly three distinct group count vectors.
        assert len(np.unique(np.round(draws,10))) <= 3

def test_cdf_only_fold_checkpoint(tmp_path):
    import pytest
    import zipfile
    from g21.io import atomic_json, file_digest
    archive = tmp_path / "archive"
    fold = "FF-NT"
    manifest = archive / "inputs" / fold / "manifest.json"
    atomic_json(manifest, {"fold":fold})
    atomic_json(archive / "inputs.json", {"registry_version":"E1205-native-v1", "seed":replay.SEED,
                "input_identity":"fixture", "fold_manifests":{fold:digest({"fold":fold})}})
    with pytest.raises(ValueError, match="--cdf-training"):
        replay.cdf_source(archive, fold)
    attempt = tmp_path / "moved_attempt"
    checkpoint = attempt / "native_logs/test/avg/ckpt_best.pth"
    checkpoint.parent.mkdir(parents=True)
    with zipfile.ZipFile(checkpoint,"w") as bundle:
        bundle.writestr("fixture","fixture for provenance checks only")
    selection = dict(selection_dataset="Celeb-DF-v2",frame_auc=.87,epoch=4,iteration=3,step=9,
                     checkpoint="/old/host/attempt/native_logs/test/avg/ckpt_best.pth",
                     checkpoint_sha256=file_digest(checkpoint))
    record = dict(arm="B00", fold=fold, seed=replay.SEED, primary="cdf", selection_protocol=replay.CDF_PROTOCOL,
                  selections={"cdf":selection}, e1205_input_identity="fixture")
    atomic_json(attempt/"task.json", {"status":"OK"})
    atomic_json(attempt/"training.json", record)
    cfg = dict(e1201_fold=fold,e1201_selection="Celeb-DF-v2",manualSeed=replay.SEED,
               e1205_arm="B00",e1205_input_identity="fixture",
               e1205_selection_protocol=replay.CDF_PROTOCOL,e1201_manifest_sha256=file_digest(manifest))
    atomic_json(attempt/"resolved_train_config.json",cfg)
    resolved = replay.checked_record(archive,fold,"B00",attempt=attempt)
    assert resolved["seed"] == replay.SEED and Path(resolved["checkpoint"]) == checkpoint
    assert resolved["selection_protocol"] == replay.CDF_PROTOCOL
    assert replay.cdf_reference_meta(resolved) is None
    atomic_json(attempt/"eval_cdf/evaluation.json", {"datasets":{}})
    atomic_json(attempt/"eval_cdf/checkpoint.json", {**selection, "checkpoint_sha256":"wrong"})
    with pytest.raises(ValueError,match="checkpoint"):
        replay.cdf_reference_meta(resolved)
    for wrong in ({**record,"primary":"ff"}, {**record,"selections":{"cdf":selection,"ff":selection}},
                  {**record,"fold":"FF-FS"},
                  {**record,"selections":{"cdf":{**selection,"selection_dataset":"FF++/val"}}}):
        atomic_json(attempt/"training.json", wrong)
        with pytest.raises(ValueError):
            replay.cdf_source(archive,fold,attempt)

