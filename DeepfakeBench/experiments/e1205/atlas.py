"""Offline E1205 error atlas from registered E1201 native predictions."""
import argparse
import csv
import gzip
import hashlib
import html
import io
import json
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np

DATASETS = ("WDF", "DFDC", "FFIW", "DFDCP", "DeepFakeDetection", "DeeperForensics-1.0",
            "FaceForensics++", "Celeb-DF-v2")
FOLDS = ("ALL",)  # Only the historical all-method B00 used CDF-v2 selection.
RULES = ("H8-matched", "L8-matched", "H8-off", "L8-off")
ATTRS = ("luminance", "contrast", "mean_gradient")
esc = html.escape


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def npz(path):
    with np.load(path, allow_pickle=False) as raw:
        return dict(raw)


def available(path):
    return path.is_file() and path.stat().st_size > 0


def rank(scores, reference):
    """Tie-half fraction of the reference below each score; fake mean equals AUC."""
    ref = np.sort(reference)
    if not len(ref):
        raise ValueError("A rank reference requires observations")
    return (np.searchsorted(ref, scores) + np.searchsorted(ref, scores, side="right")) / (2 * len(ref))


def measures(rows, p, y):
    real_rank = rank(p, p[y == 0])
    within = np.empty(len(p))
    for label in (0, 1):
        within[y == label] = rank(p[y == label], p[y == label])
    return dict(id=rows, p=p, y=y, real_rank=real_rank, percentile=within,
                auc=float(real_rank[y == 1].mean()))


def load_dataset(folder):
    f = npz(folder / "frames.npz")
    vfile = folder / "videos.npz"
    if not np.isin(f["labels"], [0, 1]).all() or not np.all((0 <= f["cls_prob"]) & (f["cls_prob"] <= 1)):
        raise ValueError(f"Invalid frame export in {folder}")
    if not np.isfinite(f["global_log_odds"]).all():
        raise ValueError("Non-finite frame log odds")
    expected = 1 / (1 + np.exp(-f["global_log_odds"].astype(float)))
    np.testing.assert_allclose(expected, f["cls_prob"], atol=2e-6, rtol=1e-5)
    if len(set(f["path"].tolist())) != len(f["path"]):
        raise ValueError(f"Duplicate frame paths in {folder}")
    frames = defaultdict(list)
    for i, (video, path) in enumerate(zip(f["video_id"], f["path"], strict=True)):
        if path.rsplit("/", 1)[0] != video:
            raise ValueError("Frame/video identifiers disagree")
        frames[str(video)].append(i)
    ids = list(frames)
    indices = [np.asarray(frames[k]) for k in ids]
    labels = np.array([f["labels"][idx[0]] for idx in indices])
    scores = np.array([f["cls_prob"][idx].mean(dtype=float) for idx in indices])
    counts = np.array([len(idx) for idx in indices])
    if any(not np.all(f["labels"][idx] == label) for idx, label in zip(indices, labels)):
        raise ValueError("Mixed video labels")
    if available(vfile):
        v = npz(vfile)
        lookup = dict(zip(v["video_id"], range(len(v["label"])), strict=True))
        if len(v["video_id"]) != len(ids) or set(ids) != set(lookup):
            raise ValueError("Video identities disagree")
        order = [lookup[k] for k in ids]
        np.testing.assert_array_equal(v["label"][order], labels)
        np.testing.assert_array_equal(v["frame_count"][order], counts)
        np.testing.assert_allclose(v["prob_fake"][order], scores, rtol=1e-7, atol=1e-8)
    return f, np.array(ids), indices, scores, labels, counts


def registered(root, arm):
    with (root / "main_seed1024.csv").open(encoding="utf-8-sig", newline="") as stream:
        records = [r for r in csv.DictReader(stream) if r["arm"] == arm and r["evaluation_status"] == "OK"]
    if len(records) != 1:
        raise ValueError(f"Missing/ambiguous registered evaluation for {arm} in {root}")
    row = records[0]
    trained = read(root / "seed1024" / arm / "train" / PurePosixPath(row["train_dir"]).name / "training.json")
    if trained.get("selection_dataset") != "Celeb-DF-v2" or trained.get("checkpoint_sha256") != row["checkpoint_sha256"]:
        raise ValueError(f"{arm}: expected matching CDF-v2 training and prediction records")
    attempt = root / "seed1024" / arm / "eval" / PurePosixPath(row["eval_dir"]).name
    if not available(attempt / "checkpoint.json"):
        if any(available(attempt/ds/"frames.npz") or available(attempt/ds/"videos.npz") for ds in DATASETS):
            raise ValueError(f"Available predictions lack a checkpoint identity in {attempt}")
        return attempt, row["checkpoint_sha256"]
    digest = read(attempt / "checkpoint.json")["sha256"]
    if digest != row["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint mismatch in {attempt}")
    return attempt, digest


def alternatives(root, baseline_digest):
    result = {}
    folders = sorted((root / "analyses/mechanism/B00-input_1024").glob("attempt_*"))
    matching = [d for d in folders if available(d / "checkpoint.json")
                and read(d / "checkpoint.json")["sha256"] == baseline_digest
                and available(d / "task.json") and read(d / "task.json")["status"] == "OK"]
    if len(matching) > 1:
        raise ValueError("Ambiguous successful mechanism attempts")
    if matching:
        result.update({name: matching[0] / name for name in RULES})
    for arm in ("H8", "L8", "F-between", "F-perm"):
        result["train_" + arm] = registered(root, arm)[0]
    return result


def alternative_scores(attempts, dataset, ids, labels, counts):
    result = {}
    for name, base in attempts.items():
        path = base / dataset / "videos.npz"
        if not available(path):
            continue
        v = npz(path)
        ix = {str(k): i for i, k in enumerate(v["video_id"])}
        if len(ix) != len(v["video_id"]) or set(ix) != set(ids):
            raise ValueError(f"Unmatched intervention IDs in {path}")
        order = [ix[k] for k in ids]
        np.testing.assert_array_equal(v["label"][order], labels)
        np.testing.assert_array_equal(v["frame_count"][order], counts)
        p = v["prob_fake"][order]
        if not np.all((0 <= p) & (p <= 1)):
            raise ValueError(f"Invalid probability in {path}")
        result[name] = p
    return result


def ff_metadata(archive, fold):
    test = read(archive / "inputs" / fold / "manifest.json")["test"]
    methods, pairs = {}, {}
    for method, records in test.items():
        for real, row in zip(test["FF-real"], records, strict=True):
            vid = row["video_id"]
            methods[vid] = method
            if method == "FF-real":
                continue
            if real["group"] != row["group"] or vid.split("/")[-1].split("_")[0] != real["video_id"].split("/")[-1]:
                raise ValueError("Broken registered source pair")
            real_time = {int(PurePosixPath(s.replace(chr(92), "/")).stem): s.replace(chr(92), "/")
                         for s in real["frames"]}
            for s in row["frames"]:
                key = s.replace(chr(92), "/")
                if int(PurePosixPath(key).stem) in real_time:
                    pairs[key] = real_time[int(PurePosixPath(key).stem)]
    return methods, pairs


def groups(y, p):
    return {"高置信正确假": (y == 1) & (p >= .9), "边界附近假": (y == 1) & (abs(p-.5) <= .1),
            "漏检假": (y == 1) & (p < .5), "高置信漏检假": (y == 1) & (p <= .1),
            "正确真": (y == 0) & (p < .5), "误检真": (y == 0) & (p >= .5),
            "正确假": (y == 1) & (p >= .5)}


def sample(name, mask, rows, salt):
    ix = np.flatnonzero(mask)
    if not len(ix):
        return []
    p = rows["p"]
    extreme = ix[np.argmin(abs(p[ix] - (.5 if name == "边界附近假" else
                                          1. if name in ("高置信正确假", "正确假", "误检真") else 0.)))]
    median = ix[np.argmin(abs(p[ix] - np.median(p[ix])))]
    def key(i):
        return hashlib.sha256(f"{salt}/{name}/{rows['id'][i]}".encode()).digest()
    uniform = min(ix, key=key)
    chosen = {}
    for i, how in [(uniform, "固定种子抽样"), (median, "组内中位"), (extreme, "组内极端")]:
        chosen.setdefault(int(i), []).append(how)
    return [(i, "、".join(how)) for i, how in chosen.items()]


def media_path(root, raw):
    if not root:
        return None
    rel = PurePosixPath(str(raw).replace(chr(92), "/"))
    if rel.is_absolute():
        rel = rel.relative_to("/mnt/data2/effort/data")
    if ".." in rel.parts:
        raise ValueError(f"Invalid relative frame path {rel}")
    return root.joinpath(*rel.parts)


def image_data(root, raw):
    p = media_path(root, raw)
    if p is None or not p.is_file():
        return None
    from PIL import Image
    with Image.open(p) as im:
        return im.convert("RGB")


def image_attrs(im):
    x = np.asarray(im.convert("L"), dtype=np.float64)/255
    return [float(x.mean()), float(x.std()), float((abs(np.diff(x, axis=0)).mean() + abs(np.diff(x, axis=1)).mean())/2)]


def inline_img(im, desc):
    import base64
    im = im.copy()
    im.thumbnail((220, 180))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=86)
    enc = base64.b64encode(buf.getvalue()).decode()
    return f'<figure><img src="data:image/jpeg;base64,{enc}" alt="{esc(desc)}"><figcaption>{esc(desc)}</figcaption></figure>'


def observations(pred, baseline, y):
    return dict(real_delta=float((pred-baseline)[y == 0].mean()), fake_delta=float((pred-baseline)[y == 1].mean()),
                **{f"{key}_{group}": int(np.sum((y == label) & mask))
                   for group, label in (("real", 0), ("fake", 1))
                   for key, mask in (("repair", ((pred >= .5) == y) & ((baseline >= .5) != y)),
                                     ("harm", ((pred >= .5) != y) & ((baseline >= .5) == y)))})


def frac(x):
    return f"{x:.3f}"


def summary(rows):
    p, y = rows["p"], rows["y"]
    return dict(n=int(len(p)), real=int((y == 0).sum()), fake=int((y == 1).sum()), auc=rows["auc"],
                fn=int(np.sum((y == 1) & (p < .5))), fp=int(np.sum((y == 0) & (p >= .5))),
                groups={k:int(v.sum()) for k,v in groups(y,p).items()})


def feature_rows(path, checkpoint_sha256):
    if path is None:
        return {}
    out = {}
    files = sorted(path.rglob("atlas_features.csv")) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"No atlas_features.csv found under {path}")
    for file in files:
        with file.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {"fold", "dataset", "path"}
            if not required <= set(reader.fieldnames):
                raise ValueError(f"Expected columns {required}")
            receipt = read(file.parent / "report.json")
            for r in reader:
                if r["fold"] != "ALL":
                    continue
                if receipt.get("checkpoint") != checkpoint_sha256 or any(k.startswith("ffval_") for k in r):
                    raise ValueError(f"Frame features do not belong to this CDF-v2 B00: {file}")
                k = tuple(r.pop(s) for s in ("fold", "dataset", "path"))
                if k in out or not all(np.isfinite(float(v)) for v in r.values()):
                    raise ValueError("Duplicate observation or non-finite feature")
                out[k] = r
    return out


STYLE = """<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{max-width:1160px;margin:2em auto;padding:0 1em;font:16px/1.6 system-ui;color:#192d3a;background:#f8faf8}
h1,h2,h3{line-height:1.3}h1{color:#124c55}a{color:#00626c}header{border-bottom:3px solid #397e7f}
table{border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{padding:.3em .6em;border-bottom:1px solid #bdccca;text-align:left}
section,details{padding:.8em 1em;margin:.9em 0;background:white;border:1px solid #ccd9d9;border-radius:6px}
summary{cursor:pointer;font-weight:600}code,small{overflow-wrap:anywhere}figure{display:inline-block;margin:.3em}figcaption{font-size:13px}
code{font-size:13px}.scores{display:inline-flex;align-items:end;height:32px;border-bottom:1px solid #9db2b2;gap:3px}.scores b{width:10px;background:#276a73}
.note{color:#4c606a}.meta{font-size:14px}.scroll{overflow:auto}</style>"""


def card(i, level, group, rule, data):
    f, fi, vi, ix, vindex, variants, fold, dataset, methods, pairs, args, features = data
    if level == "视频":
        j = i
        ind = ix[j]
        k = int(ind[np.argmin(abs(f["cls_prob"][ind] - vi["p"][j]))])
        representative = "本视频离均分最近帧"
        selected = vi
    else:
        k = i
        j = vindex[str(f["video_id"][k])]
        ind = ix[j]
        representative = "入选帧"
        selected = fi
    def frame_order(n):
        stem = PurePosixPath(f["path"][n]).stem
        return (0, int(stem)) if stem.isdigit() else (1, stem)
    ind = sorted(ind, key=frame_order)
    path = str(f["path"][k])
    pair = pairs.get(path)
    im = image_data(args.rgb_root, path)
    photos, attrs = "", ""
    if im is not None:
        photos = inline_img(im, representative)
        attrs = " · ".join(f"{s} {frac(v)}" for s,v in zip(("平均灰度", "灰度标准差", "平均绝对梯度"), image_attrs(im)))
        if pair:
            ref = image_data(args.rgb_root, pair)
            if ref is not None:
                photos += inline_img(ref, "登记同来源、同帧号原片")
                if ref.size == im.size:
                    from PIL import ImageChops
                    photos += inline_img(ImageChops.difference(im, ref), "RGB 逐像素绝对差，原尺度")
    y = int(vi["y"][j])
    p = float(selected["p"][i])
    detail = [f"{esc(s)} {frac(vals[j])} ({vals[j]-vi['p'][j]:+.3f}，"
              f"{'修复' if (vals[j]>=.5)==y and (vi['p'][j]>=.5)!=y else '损伤' if (vals[j]>=.5)!=y and (vi['p'][j]>=.5)==y else '阈值分类相同'})"
              for s, vals in variants.items()]
    chart = "".join(f'<b title="{esc(str(f["path"][n]))} · {f["cls_prob"][n]:.4f}" style="height:{max(1,32*f["cls_prob"][n]):.1f}px"></b>' for n in ind)
    vals = " · ".join(f'{PurePosixPath(str(f["path"][n])).stem}={frac(f["cls_prob"][n])}' for n in ind)
    extra = features.get((fold, dataset, path))
    return (f"<section><strong>{esc(group)} · {esc(rule)}</strong>　{level}分数 {p:.4f}　"
            f"同类别百分位 {100*selected['percentile'][i]:.1f}%　超过库内真实{level} {100*selected['real_rank'][i]:.1f}%<br>"
            f"<small>{esc(methods.get(str(vi['id'][j]), '方法未标注' if y else '真实'))} · {representative}　"
            f"<code>{esc(path)}</code></small><br>{photos or '<span class=note>原始 RGB 未挂载</span>'} {attrs}"
            + (f"<br><small>配对原片　<code>{esc(pair)}</code></small>" if pair else "")
            + f"<p class=meta>视频均分 {frac(vi['p'][j])}，所示帧 {frac(f['cls_prob'][k])}，帧分类 logit 差 {f['global_log_odds'][k]:+.3f}<br>"
            + f"<span class=scores>{chart}</span>　{esc(vals)}</p>"
            + ("<p class=meta>视频干预与重训　" + " · ".join(detail) + "</p>" if detail else "")
            + ("<p>CDF-v2 所选 B00 的帧表征　" + esc(" · ".join(f"{a} {b}" for a,b in extra.items())) + "</p>" if extra else "")
            + "</section>"), im is not None


def run_slice(args, archive, fold, dataset, eval_dir, attempts, methods, pairs, features, dest):
    folder = eval_dir / dataset
    if not available(folder / "frames.npz"):
        return {"status":"missing", "reason": f"原始 B00 帧预测缺失或零字节　{folder / 'frames.npz'}"}
    f, ids, indices, scores, labels, counts = load_dataset(folder)
    variants = alternative_scores(attempts, dataset, ids, labels, counts)
    ind = np.arange(len(ids))
    if fold != "ALL":
        ind = np.asarray([j for j in ind if methods[ids[j]] in ("FF-real", fold)])
    frames_selected = np.sort(np.concatenate([indices[j] for j in ind]))
    fi = measures(f["path"][frames_selected], f["cls_prob"][frames_selected], f["labels"][frames_selected])
    vi = measures(ids[ind], scores[ind], labels[ind])
    if fold == "ALL":
        original = read(eval_dir / "evaluation.json")["datasets"][dataset]
        for rows, key in ((fi,"frame_auc"),(vi,"video_auc_fullpath")):
            np.testing.assert_allclose(rows["auc"], original[key], atol=1e-8, rtol=1e-8)
    else:
        with (archive / "ffpp_methods.csv").open(encoding="utf-8-sig") as stream:
            observed = [float(r["auc"]) for r in csv.DictReader(stream)
                        if (r["arm"],r["fold"],r["method"]) == ("B00",fold,fold)]
        if len(observed)!=1 or not np.isclose(observed[0],vi["auc"],rtol=1e-8,atol=1e-8):
            raise ValueError(f"{fold} held-out AUC differs from registered result")
    variants = {k:v[ind] for k,v in variants.items()}
    f = {k:v[frames_selected] for k,v in f.items()}
    pos = {str(k): i for i,k in enumerate(vi["id"])}
    ix = [[] for _ in ind]
    for i, k in enumerate(f["video_id"]):
        ix[pos[k]].append(i)
    ix = [np.asarray(a) for a in ix]
    std = np.array([np.std(fi["p"][a],dtype=float) for a in ix])
    result = {"status":"ok", "frame":summary(fi), "video":summary(vi),
              "video_source":"archived_and_verified" if available(folder / "videos.npz") else "rebuilt_from_frames",
              "compared":{name:observations(p,vi["p"],vi["y"]) for name,p in variants.items()},
              "unavailable_comparisons":sorted(set(attempts)-set(variants)),
              "frame_std":{}, "image_cards":0, "cards":0, "groups_attributes":{}}
    missed = (vi["y"] == 1) & (vi["p"] < .5)
    maxima = np.array([fi["p"][a].max() for a in ix])
    result["missed_video_profile"] = {
        "videos": int(missed.sum()),
        "all_frames_below_half": int((missed & (maxima < .5)).sum()),
        "some_frames_at_or_above_half": int((missed & (maxima >= .5)).sum()),
        "median_real_rank": float(np.median(vi["real_rank"][missed])) if missed.any() else None,
    }
    for label,outcome,mask in outcomes(vi):
        if mask.any():
            result["frame_std"][outcome] = {"n":int(mask.sum()),"median":float(np.median(std[mask])),
                                             "mean":float(std[mask].mean())}
    attrs = np.full((len(fi["p"]), len(ATTRS)), np.nan)
    if args.attributes:
        for i,path in enumerate(fi["id"]):
            im = image_data(args.rgb_root, path)
            if im is not None:
                attrs[i,:] = image_attrs(im)
        for label,outcome,mask in outcomes(vi):
            values = [attrs[a].mean(axis=0) for j,a in enumerate(ix) if mask[j] and np.isfinite(attrs[a]).all()]
            if values:
                result["groups_attributes"][outcome] = dict(complete_videos=len(values), total_videos=int(mask.sum()),
                                                             means=dict(zip(ATTRS,np.mean(values, axis=0).tolist())))
    dest.mkdir(parents=True,exist_ok=True)
    with gzip.open(dest/"frames.csv.gz","wt",encoding="utf-8",newline="",compresslevel=2) as g:
        w = csv.writer(g)
        w.writerow(["path","video_id","method","registered_real_frame","label","prob_fake","logit_margin","class_percentile","real_rank",*ATTRS])
        for i,path in enumerate(fi["id"]):
            vid = f["video_id"][i]
            w.writerow([path,vid,methods.get(vid,""),pairs.get(path,""),fi["y"][i],fi["p"][i],
                        f["global_log_odds"][i],fi["percentile"][i],fi["real_rank"][i],
                        *[v if np.isfinite(v) else "" for v in attrs[i]]])
    with gzip.open(dest/"videos.csv.gz","wt",encoding="utf-8",newline="",compresslevel=2) as g:
        w = csv.writer(g)
        w.writerow(["video_id","method","label","prob_fake","p_minus_half","class_percentile","real_rank","frame_count",
                    "frame_std","frame_min","frame_max",*variants])
        for i,vid in enumerate(vi["id"]):
            p = vi["p"][i]
            w.writerow([vid, methods.get(vid,""),vi["y"][i],p,p-.5,vi["percentile"][i],vi["real_rank"][i],
                        len(ix[i]),std[i],fi["p"][ix[i]].min(),fi["p"][ix[i]].max(),*[v[i] for v in variants.values()]])
    data = f,fi,vi,ix,pos,variants,fold,dataset,methods,pairs,args,features
    body = [f"<header><a href='../../index.html'>← 全部数据集</a><h1>{esc(dataset)} · {esc(fold)}</h1></header>",
            "<p>按组内固定散列抽样、中位分数、极端分数各取一例。同一样本可满足多个错误定义。概率 ≥0.5 判假。"
            "高置信使用 ≤0.1 或 ≥0.9，边界范围为 0.4–0.6。横条依帧号排列。</p>",
            "<p>H8/L8-off 为固定 B00 的直接关闭，matched 为匹配干预强度。train_ 表示独立重训后同协议选点。"
            "逐视频阈值翻转与 AUC 排序变化分别解释。</p>"]
    for level, rows in (("视频",vi),("帧",fi)):
        body.append(f"<h2>{level}案例</h2>")
        for name,mask in groups(rows["y"],rows["p"]).items():
            body.append(f"<details><summary>{name}　{int(mask.sum())} 个{level}</summary>")
            for i,reason in sample(name,mask,rows,f"1205/{dataset}/{fold}/{level}"):
                fragment, seen = card(i,level,name,reason,data)
                body.append(fragment)
                result["cards"] += 1
                result["image_cards"] += int(seen)
            body.append("</details>")
    (dest/"index.html").write_text(page(dataset, "".join(body)), encoding="utf-8")
    return result


def outcomes(vi):
    y,p=vi["y"],vi["p"]
    return [(0,"TN",(y==0)&(p<.5)),(0,"FP",(y==0)&(p>=.5)),
            (1,"FN",(y==1)&(p<.5)),(1,"TP",(y==1)&(p>=.5))]


def page(title,body):
    return f'<!doctype html><html lang="zh-CN"><head><title>{esc(title)} · E1205</title>{STYLE}</head><body>{body}</body></html>'


def overview(args, results):
    body = ["<header><h1>B00 判错了哪些样本？</h1><p>E1205 · 基线错误样本图册　种子 1024</p></header>",
            "<p>此页对应全四法 B00，按 Celeb-DF-v2 帧 AUC 选点。点开库名查看视频与帧的案例、"
            "配对信息、帧序列和干预前后分数。选点相关的 CDF 与源域 FF++ 各自单列。</p>",
            "<p>FN 为假判真，FP 为真判假。真实排名按同库同粒度计算，平局计半；假样本真实排名的均值等于 AUC。</p>"]
    rgb_total=sum(item.get("image_cards",0) for item in results.values())
    if args.features is not None:
        body.append("<p>附加的逐帧特征已与此报告的 B00 权重摘要核对。</p>")
    if not rgb_total:
        body.append("<p><strong>本次未读到与预测对应的 RGB。</strong>卡片显示真实帧路径、分数和干预记录。"
                    "在已挂载裁剪人脸的环境传入 --rgb-root 后可生成带缩略图的离线图册；加 --attributes 计算全样本视觉属性。</p>")
    body += ["<div class=scroll><table><tr><th>协议</th><th>库</th><th>视频 AUC</th><th>漏检 / 假视频</th>"
             "<th>误检 / 真视频</th><th>帧 AUC</th><th>帧数</th></tr>"]
    for key,r in results.items():
        fold,ds = key.split("/")
        if r["status"] != "ok":
            body.append(f"<tr><td>{fold}</td><td>{esc(ds)}</td><td colspan=5>{esc(r['reason'])}</td></tr>")
            continue
        v,f = r["video"],r["frame"]
        body.append(f"<tr><td>{fold}</td><td><a href='{key}/index.html'>{esc(ds)}</a></td>"
                    f"<td>{100*v['auc']:.2f}%</td><td>{v['fn']} / {v['fake']}</td><td>{v['fp']} / {v['real']}</td>"
                    f"<td>{100*f['auc']:.2f}%</td><td>{f['n']:,}</td></tr>")
    body.append("</table></div><h2>视频内部的帧分歧</h2><p>每个视频内先计算帧概率标准差，再分别取正确与漏检假视频的组中位数。"
                "标准差也受有界概率和视频均分影响。</p><table><tr><th>数据集 / 折</th><th>漏检假</th><th>正确假</th></tr>")
    for key,r in results.items():
        if r["status"]=="ok":
            cells = [frac(r["frame_std"][k]["median"]) if k in r["frame_std"] else "—" for k in ("FN","TP")]
            body.append(f"<tr><td>{esc(key)}</td><td>{cells[0]}</td><td>{cells[1]}</td></tr>")
    body.append("</table><h2>漏检视频中是否曾有帧判为假？</h2>"
                "<p>比较全部已评估帧。持续低分与同片帧分歧可用于确定人工核查对象。排名仍按同库真视频计算。</p>"
                "<table><tr><th>数据集 / 折</th><th>所有帧判真</th><th>至少一帧判假</th><th>漏检视频真实排名中位数</th></tr>")
    for key, r in results.items():
        if r["status"] == "ok":
            m = r["missed_video_profile"]
            pct = "—" if m["median_real_rank"] is None else f"{100*m['median_real_rank']:.1f}%"
            body.append(f"<tr><td>{esc(key)}</td><td>{m['all_frames_below_half']}</td>"
                        f"<td>{m['some_frames_at_or_above_half']}</td><td>{pct}</td></tr>")
    body.append("</table><p>每个分库目录附有 frames.csv.gz、videos.csv.gz，可按完整路径复查所有入组样本。"
                "<a href='summary.json'>查看统计、逐库修复和损伤数</a></p>")
    return page("错误样本图册","".join(body))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--rgb-root",type=Path,help="root containing FaceForensics++, WDF, etc.")
    parser.add_argument("--attributes",action="store_true",help="compute frame proxies and within-dataset group statistics")
    parser.add_argument("--features",type=Path,help="optional per-frame CSV keyed by fold,dataset,path plus numeric columns, or directory of atlas_features.csv files")
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.archive.resolve()):
        parser.error("Use an output directory outside the read-only E1201 archive")
    if args.rgb_root and not args.rgb_root.is_dir():
        parser.error("RGB root does not exist")
    if args.attributes and not args.rgb_root:
        parser.error("--attributes requires --rgb-root")
    features=feature_rows(args.features, registered(args.archive, "B00")[1])
    results={}
    args.out.mkdir(parents=True,exist_ok=True)
    for fold in FOLDS:
        root = args.archive if fold=="ALL" else args.archive/"leave_one_out"/fold
        ev,digest = registered(root,"B00")
        attempts = alternatives(root,digest) if any(available(ev/ds/"frames.npz") for ds in DATASETS) else {}
        methods,pairs = ff_metadata(args.archive,fold)
        for ds in DATASETS if fold=="ALL" else ["FaceForensics++"]:
            key=f"{fold}/{ds}"
            print(key,flush=True)
            result=run_slice(args,args.archive,fold,ds,ev,attempts,methods if ds=="FaceForensics++" else {},
                             pairs if ds=="FaceForensics++" else {},features,args.out/key)
            results[key]={**result,"checkpoint_sha256":digest,"evaluation":str(ev)}
    (args.out/"summary.json").write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding="utf-8")
    (args.out/"index.html").write_text(overview(args,results),encoding="utf-8")


if __name__=="__main__":
    main()
