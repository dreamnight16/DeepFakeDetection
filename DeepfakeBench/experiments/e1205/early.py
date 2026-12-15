"""Replay one native B00 epoch and measure clean training-frame trajectories."""
import argparse
from collections import defaultdict
from html import escape
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from dynamics import CE, load_b00, read_npz, write_csv, write_npz
from e1201_protocol import FOLDS, SEED, TRAIN_DS, active, canonical, read
from g21.io import atomic_json, atomic_text, digest, file_digest
from method_generator import class_names, training_targets
from replay import BENCH, HERE, SPEC, cdf_source
from run_g25 import VAL_DS

STEPS = tuple(SPEC["early_steps"])


def collect(training, folder):
    """Replay in an isolated directory with the saved B00 configuration."""
    receipt = folder/"snapshots.json"
    if receipt.is_file():
        hashes = read(receipt)["sha256"]
        if all((folder/f"step_{n}.pt").is_file() and
               file_digest(folder/f"step_{n}.pt") == hashes.get(str(n)) for n in STEPS):
            return
    cfg = yaml.safe_load((training/"train.yaml").read_text(encoding="utf8"))
    if cfg["e1205_arm"] != "B00" or cfg["manualSeed"] != SEED:
        raise ValueError("Expected seed-1024 B00 configuration")
    atomic_json(folder/"baseline_train.json", read(training/"baseline_train.json"))
    config_path = folder/"train.yaml"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(HERE),str(HERE.parent),str(BENCH/"training"),
                                         env.get("PYTHONPATH","")])
    # Keep native CDF validation and the original trainer's save policy. Its full best
    # checkpoints are temporary; only the measured trainable weights are needed here.
    with TemporaryDirectory(dir=folder,prefix="native_") as scratch, (folder/"replay.log").open("w",encoding="utf8") as log:
        cfg.update(log_dir=scratch,e1119_record_dir=str(folder))
        config_path.write_text(yaml.safe_dump(cfg,allow_unicode=True),encoding="utf8")
        subprocess.run([sys.executable,str(HERE/"early_native.py"),"--detector_path",str(config_path),
                        "--train_dataset",TRAIN_DS,"--test_dataset",VAL_DS,
                        "--dataset_json_folder",cfg["dataset_json_folder"],"--data_root",cfg["rgb_root_override"]],
                       cwd=BENCH,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)


def verify(training, folder):
    original, replayed = [read(p/"training_protocol.json") for p in (training,folder)]
    for k in ("head_initial_sha256","loader_rng_sha256","train_list_order_sha256","steps_per_epoch",
              "real_per_batch","fake_per_batch","trainable","optimizer_groups"):
        if original[k] != replayed[k]:
            raise ValueError(f"B00 replay protocol differs: {k}")
    return {"same_first_batch":read(training/"train_input_epoch_0.json")==read(folder/"train_input_epoch_0.json"),
            "same_step_575_weights":read(training/"warm_state.json")==read(folder/"warm_state.json"),
            "training_gpu":original["device"],"replay_gpu":replayed["device"]}


def evaluate_steps(training, folder, fold, registry):
    import torch
    from e0924_export import strict_loader
    from e1119_model import blocks, bypass
    from experiment_utils import get_train_loader
    from run_e1021 import seed_everything

    seed_everything(SEED)
    cfg = read(training/"resolved_train_config.json")
    ds = get_train_loader(cfg).dataset
    names = class_names(fold)
    index = read(registry/"inputs"/fold/(TRAIN_DS+".json"))[TRAIN_DS]
    targets = training_targets(index,names)
    paths = np.asarray([canonical(p) for p in ds.image_list])
    methods = np.asarray([names[targets[p]] for p in paths])
    labels = (methods != "FF-real").astype(int)
    np.testing.assert_array_equal(labels,np.asarray(ds.label_list)!=0)
    loader = strict_loader(ds,cfg["test_batchSize"])
    model = load_b00(read(training/"eval_config.json"),training/"epoch_0.pth")
    parameters = {k:v for k,v in model.named_parameters() if v.requires_grad}
    device = next(model.parameters()).device
    snapshot_sha = read(folder/"snapshots.json")["sha256"]
    # The same frozen CLIP rows are shared by all eight observations.
    cache = folder/"clip.npz"
    if cache.is_file():
        data = read_npz(cache)
        np.testing.assert_array_equal(data["path"],paths)
        clip = data["z"]
    else:
        with torch.no_grad(), bypass(blocks(model)):
            clip = np.concatenate([model.features({"image":b["image"].to(device)}).cpu().numpy()
                                   for b in loader])
        write_npz(cache,path=paths,z=clip)
    series = []
    for step in STEPS:
        output = folder/f"observed_{step}.npz"
        if output.is_file():
            saved = read_npz(output)
            if str(saved["snapshot_sha"]) == snapshot_sha[str(step)] and np.array_equal(saved["path"],paths):
                series.append(saved)
                continue
        weights = torch.load(folder/f"step_{step}.pt",map_location="cpu",weights_only=True)
        if set(weights) != set(parameters):
            raise ValueError(f"Wrong adapter or head vocabulary at step {step}")
        with torch.no_grad():
            for k,p in parameters.items():
                p.copy_(weights[k])
            outputs = []
            for batch in loader:
                pred = model({"image":batch["image"].to(device)},inference=True)
                logits = pred["cls"][:,1]-pred["cls"][:,0]
                outputs.append((logits.cpu().numpy(),pred["feat"].cpu().numpy(),np.array(batch["path"])))
            logit,z,observed = [np.concatenate(values) for values in zip(*outputs)]
            np.testing.assert_array_equal(observed,paths)
            delta = z-clip
            w = (model.head.weight[1]-model.head.weight[0]).detach().cpu().numpy()
        data = dict(path=paths,logit=logit,ce=CE(logit,labels),delta_norm=np.linalg.norm(delta,axis=1),
                    delta_margin=delta@w,snapshot_sha=np.asarray(snapshot_sha[str(step)]))
        if not all(np.isfinite(data[k]).all() for k in ("ce","logit","delta_norm","delta_margin")):
            raise ValueError(f"Nonfinite early measurements at step {step}")
        write_npz(output,**data)
        series.append(data)
    return paths,methods,labels,series


def summarize(paths, methods, labels, series, out):
    video_frames = defaultdict(list)
    for i,p in enumerate(paths):
        video_frames[str(p).rsplit("/",1)[0]].append(i)
    videos = sorted(video_frames)
    membership = [video_frames[v] for v in videos]
    video_methods = np.array([methods[idx[0]] for idx in membership])
    ce = np.stack([s["ce"] for s in series],axis=1)
    correct = np.stack([(s["logit"]>=0)==labels for s in series],axis=1)
    video_loss = np.stack([ce[idx].mean(axis=0) for idx in membership])
    easy = np.zeros_like(video_loss,dtype=bool)
    hard = np.zeros_like(easy)
    for method in sorted(set(video_methods)):
        idx = np.flatnonzero(video_methods==method)
        count = len(idx)//4
        if count == 0:
            raise ValueError(f"Insufficient training videos for {method}")
        for t in range(len(STEPS)):
            ranked = idx[np.argsort(video_loss[idx,t],kind="stable")]
            easy[ranked[:count],t] = True
            hard[ranked[-count:],t] = True
    summaries = []
    for j,video in enumerate(videos):
        hits = np.flatnonzero(easy[j])
        summaries.append({"video_id":video,"method":video_methods[j],"frames":len(membership[j]),
                          "first_easy_step":STEPS[hits[0]] if len(hits) else "",
                          "persistent_easy":int(easy[j].all()),"persistent_hard":int(hard[j].all()),
                          "late_easy":int(easy[j,-1] and not easy[j,0]),
                          "easy_observations":int(easy[j].sum()),
                          **{f"ce_{s}":float(video_loss[j,t]) for t,s in enumerate(STEPS)},
                          **{f"easy_{s}":int(easy[j,t]) for t,s in enumerate(STEPS)}})
    write_csv(out/"videos.csv",summaries)

    def frame_rows():
        for j,idx in enumerate(membership):
            for i in idx:
                yield {"path":paths[i],"method":methods[i],"video_id":videos[j],"label":int(labels[i]),
                       "video_first_easy_step":summaries[j]["first_easy_step"],
                       "observed_forgetting":int((correct[i,:-1]&~correct[i,1:]).sum()),
                       **{f"{k}_{step}":float(series[t][k][i]) for t,step in enumerate(STEPS)
                          for k in ("ce","logit","delta_norm","delta_margin")}}
    write_csv(out/"frames.csv",frame_rows())
    return summaries,membership,ce


def gallery(out, fold, rgb, summary, videos, membership, ce, paths):
    from visual_cases import raw_image
    from visual_notes import describe

    note = "首批输入和第 575 步可训练参数均与原 B00 一致。" if (
        summary["same_first_batch"] and summary["same_step_575_weights"]) else (
        "本次重放与原 B00 的首批输入或首轮末权重有差异。以下 8 个点均来自同一次独立重放。")
    html = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>B00 首轮学习轨迹</title>',
            '<style>body{max-width:1080px;margin:auto;padding:24px;font:16px/1.6 system-ui;color:#173441}'
            'section{display:flex;gap:16px;flex-wrap:wrap}article{width:320px;overflow-wrap:anywhere}'
            'img{width:100%;max-width:320px}small{color:#53636d}</style>',
            f'<h1>{escape(fold)} · B00 首轮学习轨迹</h1><p>{note}</p>',
            '<p>按方法单独比较训练视频平均 CE。每类展示组内按固定散列选择的视频，画面取第 10 步帧损失最接近该视频均值的一帧。</p>',
            '<p>观测步数 '+ ' / '.join(map(str,STEPS))+'。下方曲线数值为视频平均 CE。</p>',
            '<p><a href="videos.csv">视频难度</a> · <a href="frames.csv">逐帧损失、遗忘与 LoRA 变化</a></p>']
    for method in active(fold):
        html.append(f"<h2>{escape(method)}</h2><section>")
        for label,flag in (("第 10 步已容易","easy_10"),("持续容易","persistent_easy"),
                           ("后期容易","late_easy"),("持续困难","persistent_hard")):
            choices = [j for j,v in enumerate(videos) if v["method"]==method and v[flag]]
            if not choices:
                html.append(f"<article><h3>{label}</h3>无符合条件的视频</article>")
                continue
            j = min(choices,key=lambda n:digest([SEED,videos[n]["video_id"]]))
            idx = membership[j]
            i = min(idx,key=lambda n:(abs(ce[n,0]-videos[j]["ce_10"]),paths[n]))
            image,status = raw_image(rgb,str(paths[i]))
            if image is None:
                raise ValueError(f"Missing training frame {paths[i]}: {status}")
            name = f"{method}_{flag}.png"
            image.save(out/name)
            curve = " → ".join(f'{videos[j][f"ce_{s}"]:.3g}' for s in STEPS)
            html.append(f'<article><h3>{label}</h3><a href="{name}"><img src="{name}"></a>'
                        f'<p>{curve}</p><p>{" ".join(map(escape,describe(image)))}</p>'
                        f'<small>{escape(str(paths[i]))}</small></article>')
        html.append("</section>")
    atomic_text(out/"index.html","".join(html)+"</html>")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry",type=Path,required=True)
    p.add_argument("--cdf-training",type=Path,required=True)
    p.add_argument("--fold",choices=FOLDS,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    training = args.cdf_training.resolve()
    record = cdf_source(args.registry,args.fold,training)
    out = (args.out/args.fold).resolve()
    if out.is_relative_to(args.registry.resolve()) or out.is_relative_to(training):
        p.error("Keep replay outputs separate from the registry and original training attempt")
    out.mkdir(parents=True,exist_ok=True)
    signature = digest([record,STEPS,read(training/"training.json")["signature"],
                        file_digest(training/"train.yaml"),file_digest(training/"warm_state.json"),
                        file_digest(__file__),file_digest(HERE/"early_native.py")])
    folder = out/"cache"/signature
    folder.mkdir(parents=True,exist_ok=True)
    collect(training,folder)
    verified = verify(training,folder)
    paths,methods,labels,series = evaluate_steps(training,folder,args.fold,args.registry)
    videos,membership,ce = summarize(paths,methods,labels,series,out)
    summary = {**verified,"fold":args.fold,"seed":SEED,"steps":STEPS,"frames":len(paths),"videos":len(videos),
               "e1205_input_identity":record["e1205_input_identity"],"checkpoint_sha256":record["checkpoint_sha256"],
               "signature":signature,"source":"isolated_epoch0_replay"}
    gallery(out,args.fold,Path(read(training/"eval_config.json")["rgb_root_override"]),
            summary,videos,membership,ce,paths)
    atomic_json(out/"summary.json",summary)
    print(summary,flush=True)


if __name__ == "__main__":
    main()
