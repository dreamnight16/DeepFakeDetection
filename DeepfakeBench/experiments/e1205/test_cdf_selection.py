"""Protocol tests for single CDF selection across full and leave-one-method-out training."""
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from methods import (SELECTION_PROTOCOL, VAL_DS, cdf_loader, native_best, selected_cdf, setup)
from e1201_protocol import FULL, FOLDS, SEED, TRAIN_DS, active, scope_dir, read
from g21.io import atomic_json, digest, file_digest
from external import selop_provenance
from suite import plan, summarize


@pytest.mark.parametrize("fold", FOLDS)
def test_same_cdf_loader_fold_local_training_index(tmp_path, fold):
    run = tmp_path / "archive"
    original = tmp_path / "metadata"
    rgb = tmp_path / "rgb"
    rgb.mkdir()
    (rgb / "frame.png").write_bytes(b"fixture")
    baseline = scope_dir(run, fold) / "baseline" / "1024"
    identity = "fixture-input"
    for phase in ("train", "eval"):
        atomic_json(baseline / f"{phase}.json", {"test_dataset": [VAL_DS], "manualSeed": SEED,
                                                 "e1205_input_identity": identity})
    for dataset in (TRAIN_DS, VAL_DS):
        atomic_json(original / f"{dataset}.json", {"example": dataset})
    clipped = run / "inputs" / fold
    atomic_json(clipped / f"{TRAIN_DS}.json", {m: [] for m in active(fold)})
    manifest = {"fold": fold, "methods": active(fold),
                "train_index_sha256": file_digest(clipped / f"{TRAIN_DS}.json"),
                "fit": [{"frames": [[{"frames": ["frame.png"]}]]}]}
    atomic_json(clipped / "manifest.json", manifest)
    registered = {"paths": {"metadata": str(original), "rgb": str(rgb), "clip": str(tmp_path)},
                  "dataset_json_sha256": {k: file_digest(original / f"{k}.json") for k in (TRAIN_DS, VAL_DS)},
                  "fold_manifests": {fold: digest(manifest)}, "clip_sha256": {},
                  "registry_version": "E1205-native-v1", "seed": SEED, "input_identity": identity}
    atomic_json(run / "inputs.json", registered)
    args = SimpleNamespace(registry=run, metadata=None, rgb=None, clip=None, arm="B00", fold=fold,
                           seed=SEED, bases=None)
    _, config, _ = setup(args)
    assert config["e1205_selection_protocol"] == SELECTION_PROTOCOL
    assert config["manualSeed"] == SEED
    assert config["e1201_selection"] == VAL_DS
    assert config["dataset_json_folder"] == str(original if fold == FULL else clipped)
    data = cdf_loader(config, lambda cfg: (cfg["test_dataset"], cfg["dataset_json_folder"]))
    assert data == ([VAL_DS], str(original))
    with pytest.raises(ValueError, match="only CDF"):
        cdf_loader({**config, "test_dataset": [VAL_DS, TRAIN_DS]}, lambda _: None)
    # CDF metadata must be checked even when the training index excludes the outer target.
    atomic_json(original / f"{VAL_DS}.json", {"wrong": True})
    with pytest.raises(ValueError, match="digest"):
        setup(args)


def test_native_best_matches_first_max_not_epoch_end(tmp_path):
    ckpt = tmp_path / "weight"
    ckpt.write_bytes(b"fixture")
    history = [dict(epoch=0, iteration=i, step=i, frame_auc=a) for i, a in [(5,.6),(10,.9),(15,.9),(20,.8)]]
    atomic_json(tmp_path / "cdf_history.json", history)
    def pick(row):
        atomic_json(tmp_path / "best.json", dict(checkpoint=str(ckpt), selection_dataset=VAL_DS, **row))
    pick(history[1])
    sel = native_best(tmp_path)
    assert sel["step"] == 10 and sel["checkpoint_sha256"] == file_digest(ckpt)
    good = {"primary": "cdf", "selection_protocol": SELECTION_PROTOCOL, "selections": {"cdf": sel}}
    assert selected_cdf(good) == sel
    for bad in ({**good, "primary":"ff"}, {**good,"selections":{"ff":sel,"cdf":sel}},
                {**good,"selections":{"cdf":dict(sel,selection_dataset="FF++/val")}},
                {k:v for k,v in good.items() if k != "selection_protocol"}):
        with pytest.raises(ValueError):
            selected_cdf(bad)
    pick(history[2])
    with pytest.raises(ValueError, match="maximum"):
        native_best(tmp_path)


def test_legacy_attempt_cannot_enter_summary(tmp_path):
    attempt = tmp_path / "ALL/B00/seed1024/attempt_old"
    atomic_json(attempt / "task.json", {"status":"OK"})
    atomic_json(attempt / "training.json", {"primary":"ff","selections":{"ff":{},"cdf":{}}})
    atomic_json(tmp_path/"inputs.json", {"registry_version":"E1205-native-v1", "seed":SEED,
                "input_identity":"fixture", "paths":{}, "dataset_json_sha256":{},
                "clip_sha256":{}, "fold_manifests":{}})
    assert summarize(SimpleNamespace(out=tmp_path, registry=tmp_path)) == []
    status = read(tmp_path/"cdf_v2_summary/suite_status.json")
    assert status["attempts"][0]["state"] == "EXCLUDED_PREVIOUS_SELECTION_PROTOCOL"
    assert plan("baseline-folds") == [(fold, "B00") for fold in FOLDS if fold != FULL]


def test_external_requires_explicit_cdf_frame_selection(tmp_path):
    original = {"input_identity": "data", "fold_manifests": {"FF-NT": "map"}}
    record = {"seed": 1024, "fold":"FF-NT", "input_identity":"data", "fold_manifest":"map",
              "author_commit":"rev", "checkpoint_sha256":"id", "selection_dataset":VAL_DS,
              "selection_metric":"frame_auc"}
    atomic_json(tmp_path / "provenance.json", record)
    assert selop_provenance(tmp_path, "FF-NT", original) == record
    for wrong in ({"selection_metric":"video_auc"}, {"selection_dataset":"FF++/val"}):
        atomic_json(tmp_path / "provenance.json", {**record, **wrong})
        with pytest.raises(ValueError,match="frame-AUC"):
            selop_provenance(tmp_path, "FF-NT", original)


def test_pre_cdf_low_loss_basis_rejected_before_use(tmp_path):
    from methods import get_bases
    registry = tmp_path / "registry"
    root = registry / "bases" / "FF-NT"
    root.mkdir(parents=True)
    manifest = registry / "inputs" / "FF-NT" / "manifest.json"
    atomic_json(manifest, {"fold": "FF-NT"})
    args = SimpleNamespace(arm="Easy-raw", bases=root, fold="FF-NT", registry=registry)
    inputs = {"input_identity": "fixture"}
    rec = {"manifest": file_digest(manifest), "fold":"FF-NT", "checkpoint_sha256":"0"*64,
           "e1205_input_identity": "fixture", "seed": SEED}
    atomic_json(root / "complete.json", rec)
    with pytest.raises(ValueError, match="CDF-selected"):
        get_bases(args, manifest, inputs)
    atomic_json(root / "complete.json", dict(rec, selection_protocol="other_protocol"))
    with pytest.raises(ValueError, match="CDF-selected"):
        get_bases(args, manifest, inputs)
