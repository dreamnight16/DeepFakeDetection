"""Export a small, score-stratified set of native RGB cases after CDF-selected B00 evaluation."""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageOps

if __package__:
    from . import atlas
    from .visual_notes import describe
else:
    import atlas
    from visual_notes import describe

LABELS = {"FN":"漏检假帧", "TP":"正确假帧", "FP":"误检真帧", "TN":"正确真帧"}
ROLES = {"anchor":"入选帧", "other":"同视频另帧", "correct_fake":"同库另一视频的正确假帧",
         "original":"同原片、同帧号的真帧"}
DATASETS = ("WDF", "DFDC", "FFIW", "FaceForensics++", "DFDCP", "DeepFakeDetection",
            "DeeperForensics-1.0", "Celeb-DF-v2")
FIELDS = ("case", "dataset", "outcome", "rule", "role", "path", "video_id", "method", "label",
          "prob_fake", "video_mean", "real_rank", "file_status", "local_image")
NOTES = ("reviewer", "anchor_observation", "other_frame_observation", "pair_comparison", "alternative_explanation")
esc = html.escape


def checkpoint(archive, evaluation, fold):
    meta = atlas.read(evaluation/"checkpoint.json")
    if "checkpoint_sha256" in meta:
        training = atlas.read(evaluation.parent/"training.json")
        if (training.get("fold"),training.get("arm"),training.get("primary"),training.get("selection_protocol"),
            meta.get("selection_dataset")) != (fold,"B00","cdf","cdf_v2_native_frame_auc_v1","Celeb-DF-v2"):
            raise ValueError("Require the registered CDF-v2 B00 training/evaluation metadata for this fold")
        selection=training["selections"].get("cdf",{})
        if set(training["selections"]) != {"cdf"} or selection.get("selection_dataset") != "Celeb-DF-v2":
            raise ValueError("Expected a single CDF-v2 checkpoint in the training record")
        sha = selection["checkpoint_sha256"]
        if sha != meta["checkpoint_sha256"]:
            raise ValueError("Exported checkpoint and CDF selection differ")
    else:
        if fold != "ALL":
            raise ValueError("Historical leave-one-method-out exports used FF++ selection")
        primary, sha = atlas.registered(archive, "B00")
        if evaluation.resolve() != primary.resolve() or sha != meta["sha256"]:
            raise ValueError("Historical visual cases require the registered ALL B00 CDF-v2 export")
    if len(sha)!=64 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError("Invalid checkpoint SHA-256")
    return sha


def row_export(path, keys, rows):
    tmp = path.with_suffix(path.suffix+".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        w=csv.DictWriter(stream,keys,extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def json_export(path, data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf8")
    tmp.replace(path)


def choose(mask, paths, videos, scores, outcome, salt, limit):
    """Median, extreme, then hash draws. Each selected anchor comes from a different video in its stratum."""
    ix=np.flatnonzero(mask)
    if not len(ix):
        return []
    p=scores[ix]
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(salt.encode()).digest()[:8],"big"))
    # Shuffle canonical identities, making draws stable under NPZ row reordering.
    ordered=ix[np.argsort(paths[ix],kind="stable")]
    random_draw=rng.permutation(ordered)
    below=outcome in ("TN","FN")
    def ranked(d):
        return ix[np.lexsort((paths[ix],d))]
    criteria=[("组内中位分数",ranked(abs(p-np.median(p)))),
              ("组内极端分数",ranked(p if below else -p)),
              ("固定种子抽样",random_draw)]
    chosen=[]
    used=set()
    for rule,order in criteria:
        for i in order:
            if videos[i] not in used:
                used.add(videos[i])
                chosen.append((int(i),rule))
                if len(chosen)==limit:
                    return chosen
                if rule!="固定种子抽样":
                    break
    return chosen


def frame_plan(folder, dataset, fold, archive, seed, per_group):
    f, ids, indices, scores, y, _ = atlas.load_dataset(folder)
    methods,pairs=atlas.ff_metadata(archive,fold) if dataset=="FaceForensics++" else ({},{})
    keep=np.ones(len(ids),dtype=bool)
    if fold!="ALL":
        if dataset!="FaceForensics++" or fold not in set(methods.values()):
            raise ValueError(f"Missing evaluation manifest for {fold}")
        keep=np.array([methods[v] in (fold,"FF-real") for v in ids])
    if not set(y[keep])=={0,1}:
        raise ValueError(f"Expected both labels in {dataset}/{fold}")
    frame_ix=np.sort(np.concatenate([a for a,k in zip(indices,keep) if k]))
    path, vid, label, p = [f[k][frame_ix] for k in ("path","video_id","labels","cls_prob")]
    real_rank=atlas.rank(p,p[label==0])
    by_id={v:idx for idx,v in enumerate(ids)}
    source_idx={int(old):i for i,old in enumerate(frame_ix)}
    correct=np.flatnonzero((label==1)&(p>=.5))
    # Median-scoring correct fake is an unpaired control. Prefer matching the annotated method.
    middle=correct[np.lexsort((path[correct],abs(p[correct]-np.median(p[correct]))))] if len(correct) else []
    real_by_path={str(s):i for i,s in enumerate(path) if label[i]==0} if pairs else {}
    cases=[]
    for outcome in LABELS:
        mask=(label==int(outcome in ("FN","TP")))&((p>=.5)==(outcome in ("TP","FP")))
        for n,rule in choose(mask,path,vid,p,outcome,f"{seed}/{fold}/{dataset}/{outcome}",per_group):
            roles={"anchor":n}
            neighbors=[source_idx[int(j)] for j in indices[by_id[vid[n]]] if source_idx[int(j)]!=n]
            if neighbors:
                # For a missed fake this is the highest-scoring other frame, including those still below 0.5.
                roles["other"]=(max if p[n]<.5 else min)(neighbors,key=lambda j:(p[j],str(path[j])))
            if outcome=="FN":
                candidates=(j for j in middle if vid[j]!=vid[n] and methods.get(vid[j])==methods.get(vid[n]))
                m=next(candidates,None)
                if m is not None:
                    roles["correct_fake"]=m
            if path[n] in pairs:
                reference=pairs[path[n]]
                if reference not in real_by_path:
                    raise ValueError(f"Registered matching original missing in the evaluated FF++ rows: {reference}")
                roles["original"]=real_by_path[reference]
            rows=[]
            for role,j in roles.items():
                rows.append(dict(dataset=dataset,outcome=outcome,rule=rule,role=role,path=str(path[j]),
                                 video_id=str(vid[j]),method=methods.get(vid[j],""),label=int(label[j]),
                                 prob_fake=float(p[j]),video_mean=float(scores[by_id[vid[j]]]),real_rank=float(real_rank[j])))
            cases.append(rows)
    return cases


def raw_image(rgb_root,path):
    try:
        # A fresh run may record absolute paths under the current mount. Historical
        # absolute paths instead use /mnt/data2/effort/data and are relocated by atlas.
        if rgb_root is not None and Path(path).is_absolute():
            current=Path(path).resolve()
            if current.is_relative_to(rgb_root.resolve()):
                path=current.relative_to(rgb_root.resolve()).as_posix()
        img=atlas.image_data(rgb_root,path)
    except (OSError,ValueError) as exc:
        return None,f"unreadable: {exc}"
    return (img,"loaded") if img is not None else (None,"missing")


def zoom_box(img,other):
    """Choose one of nine equal tiles using paired RGB change, otherwise a prespecified centre tile."""
    w,h=img.size
    if min(w,h)<3:
        return (0,0,w,h),"整帧"
    boxes=[(x*w//3,y*h//3,(x+1)*w//3,(y+1)*h//3) for y in range(3) for x in range(3)]
    if other is None or img.size!=other.size:
        return boxes[4],"预设中心九宫格"
    difference=ImageChops.difference(img,other)
    box=max(boxes,key=lambda b:np.asarray(difference.crop(b)).mean())
    return box,"同源真／假帧平均绝对 RGB 差最大的九宫格"


def case_board(images, points):
    cols=2
    cell=(430,370)
    ordered=[key for key in [*points,"zoom","original_zoom","difference"] if key in images]
    board=Image.new("RGB",(cell[0]*cols,cell[1]*((len(ordered)+cols-1)//cols)),"#faf9f6")
    draw=ImageDraw.Draw(board)
    for j,key in enumerate(ordered):
        if key in points:
            title=f"{key}    p(fake)={points[key]['prob_fake']:.3f}"
        else:
            title=key
        x,y=j%cols*cell[0],j//cols*cell[1]
        draw.text((x+12,y+6),title,fill="#152f35")
        im=ImageOps.contain(images[key],(cell[0]-20,cell[1]-30),Image.Resampling.LANCZOS)
        board.paste(im,(x+(cell[0]-im.width)//2,y+24+(cell[1]-30-im.height)//2))
    return board


def render_case(out,rgb_root,sha,fold,rows,cache):
    anchor=rows[0]
    ident=hashlib.sha256(f"{sha}/{fold}/{anchor['dataset']}/{anchor['path']}".encode()).hexdigest()[:18]
    folder=out/"cases"/ident
    folder.mkdir(parents=True,exist_ok=True)
    imgs,points={},{}
    for row in rows:
        path=row["path"]
        if path not in cache:
            cache[path]=raw_image(rgb_root,path)
        im,status=cache[path]
        key=row["role"]
        row.update(case=ident,file_status=status,local_image="")
        if im is not None:
            imgs[key]=im
            im.save(folder/(key+".png"),format="PNG")
            row["local_image"]=f"cases/{ident}/{key}.png"
        points[key]=row
    if "anchor" not in imgs:
        return ident,""
    im=imgs["anchor"]
    ref=imgs.get("original")
    box,how=zoom_box(im,ref)
    imgs["zoom"]=im.crop(box)
    if ref is not None and ref.size==im.size:
        imgs["original_zoom"]=ref.crop(box)
        imgs["difference"]=ImageChops.difference(im,ref)
    for key in ("zoom","original_zoom","difference"):
        if key in imgs:
            imgs[key].save(folder/(key+".png"),format="PNG")
    case_board(imgs,points).save(folder/"contact.jpg",format="JPEG",quality=93,subsampling=0)
    base=f"cases/{ident}/"
    photos=[]
    for key,image in imgs.items():
        r=points.get(key)
        if r:
            caption=f"{ROLES[key]} · {'真' if r['label']==0 else '假'} · 假分 {r['prob_fake']:.3f} · 视频均分 {r['video_mean']:.3f}"
            if key=="other":
                caption+=f" · 假分减主图 {r['prob_fake']-anchor['prob_fake']:+.3f}"
            caption+=f"<br><small>{esc(r['path'])}</small>"
        else:
            caption={"zoom":"主图局部放大","original_zoom":"配对真帧同一局部","difference":"同尺寸 RGB 绝对差（原尺度）"}[key]
        photos.append(f'<figure class="{key}"><a href="{base}{key}.png"><img src="{base}{key}.png" alt="{esc(ROLES.get(key,key))}"></a><figcaption>{caption}</figcaption></figure>')
    attrs=atlas.image_attrs(im)
    desc=f"原始裁剪图 {im.width} × {im.height} px，平均灰度 {attrs[0]:.3f}、灰度标准差 {attrs[1]:.3f}、相邻像素平均绝对梯度 {attrs[2]:.3f}（灰度 0–1）。"
    if "other" in imgs:
        comparison=atlas.image_attrs(imgs["other"])
        desc+=f" 同视频另帧的平均灰度 {comparison[0]:.3f}、平均梯度 {comparison[2]:.3f}。"
    visual=" ".join(esc(line) for line in describe(im, imgs.get("other"), ref))
    unavailable=[ROLES[k] for k in points if k not in imgs]
    return ident,(f'<article id="c{ident}"><h3>{LABELS[anchor["outcome"]]} · {esc(anchor["rule"])} · {esc(anchor["method"] or anchor["dataset"])}</h3>'
                  + f'<p>主帧分数超过同库 {100*anchor["real_rank"]:.1f}% 的真帧（并列计半）。 '
                  + f'<a href="{base}contact.jpg">打开 JPEG 拼图预览</a></p><div class="photos">{"".join(photos)}</div>'
                  + f'<p><b>本例可核查的差异（按像素计算）</b>　{visual}</p><p><b>图像测量</b>　{desc}</p><p><b>局部位置</b>　{how}，原图像素边界 {box}。'
                  + (' 可比较成对局部的边缘、纹理、颜色或对齐变化，裁剪和姿态变化也会产生像素差。' if "difference" in imgs
                     else ' 可对照整图与另帧的光照、遮挡、运动模糊和面部轮廓，并在观察表写下具体区域。')
                  + ("</p><p>缺图角色　"+esc("、".join(unavailable)) if unavailable else "")
                  + f'</p><small>观察表案例编号　{ident}</small></article>')


STYLE = """<style>body{max-width:1100px;margin:2rem auto;padding:0 1rem;color:#17323b;background:#f6f8f7;font:16px/1.6 system-ui}
a{color:#00636b}article{border-top:2px solid #8ca7a4;background:white;margin:1rem 0;padding:1rem}figure{margin:0}
.photos{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem}.photos .anchor{grid-column:1/-1}
.photos img{display:block;max-width:100%;max-height:420px}.photos .anchor img{width:min(600px,100%);max-height:600px;object-fit:contain}
.photos figcaption{overflow-wrap:anywhere}small{color:#425b60}header{border-bottom:3px solid #217172}nav{display:flex;gap:1rem;flex-wrap:wrap}
@media(max-width:650px){.photos{grid-template-columns:1fr}}</style>"""


def write_notes(out, rows):
    # Keep human labels, including cases omitted by a later sampling configuration.
    path=out/"observations.csv"
    fields=("case","dataset","outcome","anchor_path",*NOTES)
    prior={}
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader=csv.DictReader(stream)
            if reader.fieldnames!=list(fields):
                raise ValueError(f"Unexpected columns in {path}; keeping the existing observation sheet")
            prior={r["case"]:r for r in reader}
    for row in rows:
        if row["role"]=="anchor":
            prior.setdefault(row["case"],dict(case=row["case"],dataset=row["dataset"],outcome=row["outcome"],anchor_path=row["path"]))
    row_export(path,fields,prior.values())


def generate(archive, eval_dir, fold, rgb_root, out, *, per_group=3, seed=1205):
    """Generate JPG/HTML cases from this fold's CDF-selected B00. summary.status describes actual coverage."""
    archive,eval_dir,out=[Path(p).resolve() for p in (archive,eval_dir,out)]
    if fold not in ("ALL","FF-NT","FF-FS","FF-DF","FF-F2F") or per_group<1:
        raise ValueError("Invalid fold or per-group case count")
    if out.is_relative_to(archive) or eval_dir==out or eval_dir.is_relative_to(out):
        raise ValueError("Output must preserve historical archive and evaluation inputs")
    rgb_root=Path(rgb_root) if rgb_root is not None else None
    sha=checkpoint(archive,eval_dir,fold)
    ev=atlas.read(eval_dir/"evaluation.json")
    datasets=DATASETS if fold=="ALL" else ("FaceForensics++",)
    out.mkdir(parents=True,exist_ok=True)
    summary={"status":"RUNNING","selection_dataset":"Celeb-DF-v2","checkpoint_sha256":sha,
             "fold":fold,"sampling_seed":seed,"per_group":per_group,"evaluation":str(eval_dir),"datasets":{},
             "case_count":0,"cases_with_anchor":0,"cover_image":None}
    json_export(out/"summary.json",summary)
    all_rows,content,nav=[],[],[]
    file_status={}
    for dataset in datasets:
        section="ds"+str(len(nav))
        nav.append(f'<a href="#{section}">{esc(dataset)}</a>')
        content.append(f'<h2 id="{section}">{esc(dataset)}</h2>')
        if (ev["datasets"].get(dataset,{}).get("status")!="OK"
                or not atlas.available(eval_dir/dataset/"frames.npz")):
            summary["datasets"][dataset]={"status":"missing_predictions"}
            content.append("<p>缺少成功评估记录或逐帧预测。</p>")
            continue
        cases=frame_plan(eval_dir/dataset,dataset,fold,archive,seed,per_group)
        cache={}
        visible=0
        for rows in cases:
            ident,fragment=render_case(out,rgb_root,sha,fold,rows,cache)
            anchor=rows[0]
            all_rows.extend(rows)
            if fragment:
                visible+=1
                content.append(fragment)
                if summary["cover_image"] is None and anchor["outcome"]=="FN":
                    summary["cover_image"]=anchor["local_image"]
            else:
                content.append(f"<p>{LABELS[anchor['outcome']]} · {esc(anchor['rule'])}　缺少主图 "
                               f"<small>{esc(anchor['path'])}</small></p>")
        file_status.update({k:v[1] for k,v in cache.items()})
        missing=sum(status!="loaded" for _,status in cache.values())
        summary["datasets"][dataset]={"status":"OK" if cases and missing==0 else "INCOMPLETE","case_count":len(cases),
                                      "cases_with_anchor":visible,"requested_frames":len(cache),"missing_frames":missing}
        summary["case_count"]+=len(cases)
        summary["cases_with_anchor"]+=visible
    missing=sum(s!="loaded" for s in file_status.values())
    summary.update(requested_frames=len(file_status),loaded_frames=len(file_status)-missing,missing_frames=missing)
    if summary["cover_image"] is None:
        summary["cover_image"]=next((r["local_image"] for r in all_rows if r["role"]=="anchor" and r["local_image"]),None)
    summary["status"]="COMPLETE" if all(d["status"]=="OK" for d in summary["datasets"].values()) else "INCOMPLETE"
    row_export(out/"manifest.csv",FIELDS,all_rows)
    write_notes(out,all_rows)
    body=(f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
          f'<title>{esc(fold)} · B00 原图案例</title>{STYLE}</head><body><header><h1>B00 原图案例 · {esc(fold)}</h1>'
          f'<p>CDF-v2 帧 AUC 选点　·　{summary["cases_with_anchor"]} / {summary["case_count"]} 个案例读到主图'
          f'　·　{summary["loaded_frames"]} / {summary["requested_frames"]} 张请求帧可读</p>'
          '<p>每组依次取中位、极端及固定种子抽样，组内每个视频最多入选一次。点击单图查看保留解码 RGB 像素的原尺寸 PNG。假分 ≥ 0.5 判假。'
          '亮度、对比度和梯度由像素计算。请把具体可见现象和其他可能解释记入观察表。</p>'
          '<p><a href="manifest.csv">案例与取图清单</a> · <a href="observations.csv">人工观察表</a> · '
          '<a href="summary.json">输入与覆盖记录</a></p><nav>'+ " ".join(nav)+'</nav></header>'
          +"".join(content)+'</body></html>')
    tmp=out/"index.html.tmp"
    tmp.write_text(body,encoding="utf8")
    tmp.replace(out/"index.html")
    json_export(out/"summary.json",summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--eval-dir",type=Path,help="new eval_cdf or registered historical ALL CDF evaluation")
    parser.add_argument("--fold",default="ALL",choices=("ALL","FF-DF","FF-F2F","FF-FS","FF-NT"))
    parser.add_argument("--rgb-root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--per-group",type=int,default=3)
    parser.add_argument("--seed",type=int,default=1205)
    args=parser.parse_args()
    if not args.eval_dir and args.fold!="ALL":
        parser.error("Pass a new CDF-selected eval-dir for held-out folds")
    ev=args.eval_dir or atlas.registered(args.archive,"B00")[0]
    report=generate(args.archive,ev,args.fold,args.rgb_root,args.out,per_group=args.per_group,seed=args.seed)
    print(json.dumps(report,indent=2))
    return 0 if report["status"]=="COMPLETE" else 2


if __name__=="__main__":
    raise SystemExit(main())
