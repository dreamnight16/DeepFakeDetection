"""FF++ method supervision with a native two-class interface for detection metrics."""
import csv
from math import log

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import precision_recall_fscore_support

from e1201_protocol import FOLDS, METHODS, TRAIN_DS, active, canonical
from g21.io import atomic_json, digest


ARM = "GeneratorCE"
MODEL = "effort_e1205_generator"


def class_names(fold):
    if fold not in FOLDS:
        raise ValueError(f"Unregistered FF++ fold {fold}")
    return ("FF-real", *active(fold))


def training_targets(index, classes):
    if set(index) != set(classes):
        raise ValueError("Fold-local training index and output vocabulary disagree")
    targets = {}
    for target, name in enumerate(classes):
        for record in index[name]["train"]["c23"].values():
            if record["label"] != name:
                raise ValueError("Training record method disagrees with its index key")
            for raw in record["frames"]:
                path = canonical(raw)
                previous = targets.setdefault(path,target)
                if previous != target:
                    raise ValueError(f"Conflicting training labels for {path}")
    return targets


class GeneratorObjective:
    """Mixin for the native B00 detector. The backbone and binary metrics stay on their native paths."""
    def __init__(self, config):
        super().__init__(config)
        self.classes = class_names(config["e1201_fold"])
        if tuple(config["e1205_classes"]) != self.classes or config.get("multi_crop"):
            raise ValueError("Expected the registered method vocabulary and single-frame B00")
        head = self.head
        if type(head) is not nn.Linear or head.out_features != 2 or head.bias is None:
            raise ValueError("Expected the full linear B00 classification head")
        self.binary_head_sha256 = digest({k:v.detach().tolist() for k,v in head.state_dict().items()})
        # Split the initial fake mass equally. This consumes no RNG and leaves the initial
        # binary score (and its feature gradient) equal to the same-seed B00.
        count = len(self.classes) - 1
        with torch.no_grad():
            head.weight = nn.Parameter(torch.cat((head.weight[:1], head.weight[1:].expand(count,-1))))
            head.bias = nn.Parameter(torch.cat((head.bias[:1], head.bias[1:].expand(count) - log(count))))
            head.out_features = len(self.classes)

    def forward(self, data_dict, inference=False):
        if data_dict["image"].ndim != 4:
            raise ValueError("GeneratorCE requires single-frame input")
        features = self.features(data_dict)
        logits = self.head(features)
        binary = torch.stack((logits[:,0], torch.logsumexp(logits[:,1:], dim=1)), dim=1)
        return {"cls":binary, "prob":binary.softmax(dim=1)[:,1], "feat":features, "method_logits":logits}

    def get_losses(self, data_dict, pred_dict):
        if not self.training:
            return super().get_losses(data_dict, pred_dict)
        target = data_dict["method_target"]
        labels = data_dict["label"]
        if target.shape != labels.shape or not torch.equal(target.ne(0), labels.bool()):
            raise ValueError("Method target disagrees with the native binary training label")
        ce = F.cross_entropy(pred_dict["method_logits"], target, reduction="none")
        real = labels == 0
        fake = ~real
        return {"overall":ce.mean(),
                "real_loss":ce[real].sum() / real.sum().clamp_min(1),
                "fake_loss":ce[fake].sum() / fake.sum().clamp_min(1)}


def detector_type(base):
    class GeneratorDetector(GeneratorObjective, base):
        pass

    return GeneratorDetector


def build_for_eval(config, record, registry):
    base = registry[config["model_name"]]
    if record["arm"] != ARM:
        return base(config)
    names = class_names(record["fold"])
    if tuple(record["classes"]) != names:
        raise ValueError("Checkpoint class order differs from training protocol")
    return detector_type(base)({**config,"e1201_fold":record["fold"],"e1205_classes":names})


def aggregate_posteriors(frames, videos, probabilities):
    """Follow the native exporter: average probabilities in each full-path video."""
    if (probabilities.ndim != 2 or len(probabilities) != len(frames["path"]) or
        not np.isfinite(probabilities).all() or (probabilities < 0).any()):
        raise ValueError("Invalid frame method probabilities")
    np.testing.assert_allclose(probabilities.sum(1),1,atol=2e-6)
    np.testing.assert_allclose(probabilities[:,1:].sum(1),frames["cls_prob"],atol=2e-6)
    video_ids = videos["video_id"]
    index = {v:i for i,v in enumerate(video_ids)}
    if len(index) != len(video_ids):
        raise ValueError("Duplicate full video ID")
    inverse = np.asarray([index[v] for v in frames["video_id"]])
    n = np.bincount(inverse,minlength=len(video_ids))
    np.testing.assert_array_equal(n,videos["frame_count"])
    if (n == 0).any():
        raise ValueError("Empty video in posterior export")
    sums = np.zeros((len(video_ids),probabilities.shape[1]),dtype=np.float64)
    np.add.at(sums,inverse,probabilities)
    means = sums / n[:,None]
    np.testing.assert_allclose(means[:,1:].sum(1),videos["prob_fake"],atol=2e-6)
    return means


def method_report(truth, posteriors, classes, binary_scores):
    truth = np.asarray(truth)
    classes = np.asarray(classes)
    names = ("FF-real", *METHODS)
    if not np.isin(truth,names).all() or posteriors.shape != (len(truth),len(classes)):
        raise ValueError("Method labels and posterior dimensions disagree")
    pred = classes[posteriors.argmax(1)]
    counts = [[int(np.sum((truth == t) & (pred == p))) for p in classes] for t in names]
    known = np.isin(truth,classes)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth[known],pred[known],labels=classes,zero_division=0)
    if not support.all():
        raise ValueError("FF++ evaluation lacks a registered known class")
    fake = known & (truth != "FF-real")
    # A real class can win argmax even when the *sum* of fake probabilities exceeds 0.5.
    detected = binary_scores >= .5
    guessed_method = classes[1:][posteriors[:,1:].argmax(1)]
    detection = {}
    for name in METHODS:
        rows = truth == name
        detected_rows = rows & detected
        detection[name] = {"n":int(rows.sum()), "missed":int((rows & ~detected).sum()),
                           "detected":int(detected_rows.sum()),
                           "detected_attributed_to":{c:int((detected_rows & (guessed_method==c)).sum())
                                                      for c in classes[1:]},
                           "detected_wrong_method":int((detected_rows & (guessed_method != name)).sum())
                                                   if name in classes else None}
    return {"truth_rows":list(names),"prediction_columns":classes.tolist(),"counts":counts,
            "known_n":int(known.sum()),"unseen_n":int((~known).sum()),
            "known_accuracy":float(np.mean(pred[known] == truth[known])),
            "known_macro_f1":float(f1.mean()),"detection_and_attribution_by_method":detection,
            "known_fake_forced_method_accuracy":float(np.mean(classes[1:][posteriors[fake,1:].argmax(1)] == truth[fake])),
            "known_per_class":{c:{"precision":float(p),"recall":float(r),"f1":float(f),"n":int(n)}
                               for c,p,r,f,n in zip(classes,precision,recall,f1,support)}}


def archived_baseline(args):
    """Audit the fold label maps and measure binary B00 on matched FF++ test videos."""
    from collections import Counter
    from e1201_eval import binary_auc, ff_scores
    from e1201_protocol import fold_manifest, model_task, read
    from g21.io import file_digest
    from replay import csv_table, job, valid_reference
    run, dest = args.archive.resolve(), args.out.resolve()
    if dest.is_relative_to(run):
        raise ValueError("Write the E1205 baseline profile outside the archive")
    registered = read(run/"inputs.json")
    audit = {}
    for fold in FOLDS:
        names = class_names(fold)
        manifest = fold_manifest(run,fold)
        path = run/"inputs"/fold/(TRAIN_DS+".json")
        if (digest(manifest) != registered["fold_manifests"][fold] or
            file_digest(path) != manifest["train_index_sha256"]):
            raise ValueError(f"Fold input digest mismatch for {fold}")
        counts = Counter(training_targets(read(path)[TRAIN_DS],names).values())
        audit[fold] = {n:counts[i] for i,n in enumerate(names)}
        if not all(audit[fold].values()):
            raise ValueError(f"Missing class in {fold} training index")
    base = job(run,model_task("eval","ALL","B00"))
    provenance = read(job(run,model_task("train","ALL","B00"))/"training.json")
    from methods import cdf_record
    rec = cdf_record(provenance)
    if read(base/"checkpoint.json")["sha256"] != rec["checkpoint_sha256"]:
        raise ValueError("B00 selection and evaluation checkpoint differ")
    _, videos = valid_reference(base,TRAIN_DS,read(base/"evaluation.json"))
    _, scores = ff_scores(videos,fold_manifest(run,"ALL")["test"])
    real = scores["FF-real"]
    rows = []
    for name in METHODS:
        fake = scores[name]
        rows.append(dict(arm="B00",seed=provenance["seed"],selection="cdf",epoch=rec["epoch"],method=name,
                         real_n=len(real),fake_n=len(fake),video_auc=binary_auc(real,fake),
                         false_negatives_at_half=int((fake<.5).sum()),false_positives_at_half=int((real>=.5).sum()),
                         median_fake_score=float(np.median(fake)),checkpoint_sha256=rec["checkpoint_sha256"]))
    dest.mkdir(parents=True,exist_ok=True)
    csv_table(dest/"binary_by_method.csv",rows)
    atomic_json(dest/"baseline_status.json",{"archive":str(run),"train_index_frame_counts":audit,
                "selection":{"cdf":"verified"}})
    print(f"{len(rows)} CDF-selected baseline method rows")


class MethodPredictions:
    """Collect class posteriors during the same native export that computes binary AUC."""
    def __init__(self, folder, manifest, classes):
        self.folder, self.manifest, self.classes = folder, manifest, tuple(classes)
        self.batches = []

    def capture(self, model, args, output):
        self.batches.append(output["method_logits"].detach().float().softmax(1).cpu().numpy())

    def finish(self, dataset):
        from e1201_eval import load_rows
        from run_e1001 import save_npz
        dest = self.folder/dataset
        f, v = [load_rows(dest/(k+".npz")) for k in ("frames","videos")]
        probs = np.concatenate(self.batches)
        self.batches.clear()
        if probs.shape[1] != len(self.classes):
            raise ValueError("Different class count at export")
        vp = aggregate_posteriors(f,v,probs)
        data = {"classes":np.array(self.classes),"path":f["path"],"frame_prob":probs,
                "video_id":v["video_id"],"video_prob":vp}
        if dataset == TRAIN_DS:
            lookup = {r["video_id"]:method for method,rows in self.manifest["test"].items() for r in rows}
            if set(v["video_id"]) != set(lookup):
                raise ValueError("FF++ test rows do not match registered sources")
            data["video_truth"] = np.array([lookup[k] for k in v["video_id"]])
            data["frame_truth"] = np.array([lookup[k] for k in f["video_id"]])
            reports = {}
            for level, scores, labels in (("video",vp,v["label"]),("frame",probs,f["labels"])):
                truth = data[level+"_truth"]
                np.testing.assert_array_equal(truth != "FF-real", labels != 0)
                binary_scores = v["prob_fake"] if level == "video" else f["cls_prob"]
                result = reports[level] = method_report(truth,scores,self.classes,binary_scores)
                with (dest/(level+"_method_confusion.csv")).open("w",encoding="utf-8",newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["truth / prediction",*self.classes])
                    writer.writerows([name,*row] for name,row in zip(result["truth_rows"],result["counts"]))
            atomic_json(dest/"method_metrics.json",reports)
        save_npz(dest/"method_posteriors.npz",data)
