"""Build the local batch index from completed CDF-v2 experiments."""
from html import escape
from pathlib import Path
from urllib.parse import quote

from g21.io import atomic_text
from e1201_protocol import read
from methods import SELECTION_PROTOCOL, selected_cdf


def generate_baseline_gallery(archive, attempt, fold):
    from visual_cases import generate
    record = read(attempt / "training.json")
    if record["arm"] != "B00" or record["fold"] != fold:
        raise ValueError("Expected the evaluated B00 of this fold")
    checkpoint = selected_cdf(record)
    evaluation = attempt / "eval_cdf"
    if read(evaluation/"checkpoint.json") != checkpoint:
        raise ValueError("B00 predictions and selected checkpoint disagree")
    rgb = Path(read(attempt/"eval_config.json")["rgb_root_override"])
    result = generate(archive, evaluation, fold, rgb, evaluation/"visual_cases")
    print(f"Visual cases: {result['status']}  {evaluation/'visual_cases/index.html'}", flush=True)


def write_index(out):
    def href(path):
        return escape(quote(path.relative_to(out).as_posix(),safe="/"),quote=True)

    cases, rows = [], []
    historical = out/"historical_B00"
    if (historical/"index.html").is_file() and (historical/"summary.json").is_file():
        summary = read(historical/"summary.json")
        if summary.get("selection_dataset") == "Celeb-DF-v2" and summary.get("status") in ("COMPLETE","INCOMPLETE"):
            preview = historical / (summary.get("cover_image") or "")
            thumb = f'<img alt="历史 B00 的原图预览" src="{href(preview)}">' if preview.is_file() else ""
            cases.append(f'<article><a href="{href(historical/"index.html")}">{thumb}历史 B00 · 全四法 · seed 1024　查看漏检原图与对照</a></article>')
    for train in sorted(out.glob("*/*/seed*/attempt_*/training.json")):
        rec = read(train)
        if rec.get("selection_protocol") != SELECTION_PROTOCOL:
            continue
        folder = train.parent
        if read(folder/"task.json")["status"] != "OK":
            continue
        evaluation = folder/"eval_cdf"
        state = evaluation/"checkpoint.json"
        if not state.is_file() or read(state) != selected_cdf(rec):
            continue
        ev = read(evaluation/"evaluation.json")
        rowname = escape(f"{rec['fold']} · {rec['arm']} · seed {rec['seed']}")
        v = ev.get("independent_video_auc_mean_fullpath")
        if rec["fold"] != "ALL" and (evaluation/"held_out.json").is_file():
            v = read(evaluation/"held_out.json")["video_auc"]
        measure = "六库平均" if rec["fold"] == "ALL" else "留出方法"
        value = f"{100*v:.2f}%" if v is not None else "—"
        details = [f'<a href="{href(evaluation/"evaluation.json")}">逐库评估</a>']
        confusion = evaluation/"FaceForensics++"/"video_method_confusion.csv"
        if confusion.is_file():
            details.append(f'<a href="{href(confusion)}">方法混淆矩阵</a>')
        rows.append(f"<tr><td>{rowname}</td><td>{measure} Video AUC</td><td>{value}</td>"
                    f"<td>{' · '.join(details)}</td></tr>")
        gallery = evaluation/"visual_cases"
        if rec["arm"] == "B00" and (gallery/"summary.json").is_file() and (gallery/"index.html").is_file():
            summary = read(gallery/"summary.json")
            preview = gallery / summary.get("cover_image","") if summary.get("cover_image") else None
            thumb = f'<img alt="漏检假帧原图预览" src="{href(preview)}">' if preview and preview.is_file() else ""
            cases.append(f'<article><a href="{href(gallery/"index.html")}">{thumb}{rowname}　查看原图和对照</a>'
                         f'<p>RGB 读取 {summary["loaded_frames"]}/{summary["requested_frames"]}</p></article>')
    paired = out/"cdf_v2_summary"/"paired_results.csv"
    link = f'<p><a href="{href(paired)}">下载同种子配对差值与置信区间</a></p>' if paired.is_file() else ""
    more = []
    for file,label in (("replay/epoch_replay.csv","同轮次回放"),("replay/capabilities.csv","跨方法读出"),
                       ("dynamics/ALL/difficulty.csv","训练样本学习难度"),("dynamics/ALL/fit.json","LoRA 表征与方向")):
        if (out.parent/file).is_file():
            more.append(f'<a href="../{quote(file)}">{label}</a>')
    if more:
        link += "<p>"+" · ".join(more)+"</p>"
    content = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
               '<title>E1205 实验结果</title><style>body{max-width:1080px;margin:2rem auto;padding:0 1rem;'
               'font:16px/1.6 system-ui;color:#162c37}a{color:#075d64}img{display:block;max-width:230px;'
               'max-height:180px;margin-bottom:.4rem}section{display:flex;flex-wrap:wrap;gap:1rem}'
               'article{border:1px solid #ccc;padding:1rem}td,th{text-align:left;padding:.4rem .8rem}'
               'table{border-collapse:collapse}td{border-top:1px solid #ddd}</style><main><h1>E1205 实验结果</h1>'
               '<h2>B00 漏检假图</h2><section>'+("".join(cases) or "等待 B00 原图导出。")+
               '</section><h2>CDF-v2 选点结果</h2><table><tr><th>实验</th><th>指标</th><th>结果</th><th>明细</th></tr>'+
               "".join(rows)+'</table>'+link+'</main></html>')
    atomic_text(out/"index.html",content)
