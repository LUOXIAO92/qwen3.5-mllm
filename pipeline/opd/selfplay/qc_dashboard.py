"""任务 #82：五类自博弈造题与双模式回答质检统计及离线单文件 HTML 抽检看板生成器（纯 CPU）。

输出指标：
1. 各池有效造题率；
2. 字符 5-gram Jaccard > 0.7 近似重复率；
3. 第 4 类防穿帮过滤命中率（题目与回答）；
4. 双模式思考闭合率（</think>）；
5. 三路循环触发率（exact / near / llm）；
6. 第 5 类时间段定位题在 makesense_ts.judge（τ = 0.15s）下非思考与思考模式的命中率（ok / leak / miss）。

看板含图像与视频关键帧 Base64 缩略图、第 5 类时间轴窗口高亮、双模式思考/回答折叠预览，可直接单文件离线打开。
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from pipeline.eval import makesense_ts, mm_media, mm_score
from pipeline.opd.selfplay import generate_questions, stem_meta
from pipeline.opd.store import read_jsonl


def compute_qc_metrics(
    pools_rows: list[dict],
    questions_rows: list[dict],
    rejected_rows: list[dict],
    answers_rows: list[dict],
) -> dict:
    """计算五类造题与双模式回答抽样的全套质检统计指标。"""
    pool_totals = Counter(int(row["pool"]) for row in pools_rows)
    q_by_pool = defaultdict(list)
    for row in questions_rows:
        q_by_pool[int(row["pool"])].append(row)
    rej_by_pool = defaultdict(list)
    for row in rejected_rows:
        rej_by_pool[int(row["pool"])].append(row)

    # 近似重复率（在保留与被拒题合并集合中检查字符 5-gram Jaccard > 0.7）
    dup_stats = {}
    for pid in range(1, 6):
        texts_by_topic: dict[str, list[str]] = defaultdict(list)
        dup_hits = 0
        checked = 0
        for row in q_by_pool[pid] + rej_by_pool[pid]:
            text = str(row.get("question") or row.get("text") or "")
            if not text.strip():
                continue
            checked += 1
            tkey = str(row.get("topic_id") or f"pool_{pid}")
            if any(stem_meta.char_ngram_jaccard(text_a = text, text_b = prev, n = 5) > 0.7 for prev in texts_by_topic[tkey]):
                dup_hits += 1
            texts_by_topic[tkey].append(text)
        dup_stats[pid] = {
            "checked": checked,
            "near_dup_hits": dup_hits,
            "near_dup_rate": round(number = dup_hits / checked, ndigits = 4) if checked else 0.0,
        }

    # 回答侧统计（思考闭合、三路循环、防穿帮、时间段定位）
    mode_stats = {}
    loop_stats = {}
    leak_ans_hits = 0
    leak_ans_total = 0
    ts_scores = {"nothink": Counter(), "think": Counter()}

    for mode in ("nothink", "think"):
        rows = [row for row in answers_rows if row.get("mode") == mode]
        closed = 0
        loop_counts = Counter()
        for row in rows:
            ans = str(row.get("answer_text") or "")
            if mode == "think":
                body, finished = mm_score.strip_think(text = ans)
                if finished:
                    closed += 1
            else:
                body = ans
            if row.get("loop_triggered"):
                loop_counts[str(row.get("loop_path") or "other")] += 1
            if int(row["pool"]) == 4:
                leak_ans_total += 1
                if generate_questions.has_transcript_leak(text = body):
                    leak_ans_hits += 1
            if int(row["pool"]) == 5 and row.get("q") and row["q"].get("tokens"):
                verdict = makesense_ts.judge(
                    q = row["q"],
                    lang = str(row["lang"]),
                    hypothesis = body,
                    tau = makesense_ts.BOUNDARY_TOLERANCE,
                )
                ts_scores[mode][verdict["outcome"]] += 1

        total = len(rows)
        mode_stats[mode] = {
            "total": total,
            "think_closed": closed if mode == "think" else total,
            "think_close_rate": round(number = (closed / total) if (mode == "think" and total) else (1.0 if total else 0.0), ndigits = 4),
        }
        loop_stats[mode] = {
            "total": total,
            "path_A_exact": loop_counts["A"],
            "path_B_near": loop_counts["B"],
            "path_C_llm": loop_counts["C"],
            "loop_rate": round(number = sum(loop_counts.values()) / total, ndigits = 4) if total else 0.0,
        }

    leak_q_hits = sum(1 for row in rej_by_pool[4] if row.get("reason") == "transcript_leak")
    leak_q_total = len(q_by_pool[4]) + len(rej_by_pool[4])

    pool_rates = {}
    for pid in range(1, 6):
        denom = pool_totals[pid]
        valid = len(q_by_pool[pid])
        pool_rates[f"pool_{pid}"] = {
            "pool_total": denom,
            "valid_questions": valid,
            "valid_rate": round(number = valid / denom, ndigits = 4) if denom else 0.0,
            **dup_stats[pid],
        }

    ts_summary = {}
    for mode in ("nothink", "think"):
        c = ts_scores[mode]
        n = sum(c.values())
        ts_summary[mode] = {
            "total": n,
            "ok": c["ok"],
            "leak": c["leak"],
            "miss": c["miss"],
            "ok_rate": round(number = c["ok"] / n, ndigits = 4) if n else 0.0,
        }

    return {
        "pools": pool_rates,
        "modes": mode_stats,
        "loops": loop_stats,
        "pool4_transcript_leak": {
            "question_hits": leak_q_hits,
            "question_total": leak_q_total,
            "question_leak_rate": round(number = leak_q_hits / leak_q_total, ndigits = 4) if leak_q_total else 0.0,
            "answer_hits": leak_ans_hits,
            "answer_total": leak_ans_total,
            "answer_leak_rate": round(number = leak_ans_hits / leak_ans_total, ndigits = 4) if leak_ans_total else 0.0,
        },
        "pool5_makesense_ts": ts_summary,
    }


def _thumbnail_data_uri(row: dict, max_size: int = 240) -> str | None:
    """从图片或预处理视频帧生成轻量 JPEG Base64 缩略图（离线 HTML 自包含）。"""
    from PIL import Image

    img = None
    img_path = row.get("image_path")
    frames_path = row.get("video_frames")
    try:
        if img_path and Path(img_path).exists():
            with Image.open(fp = img_path) as handle:
                img = handle.convert(mode = "RGB")
        elif frames_path and Path(frames_path).exists():
            arr = np.load(file = frames_path, mmap_mode = "r")
            if len(arr) > 0:
                mid = arr[len(arr) // 2]
                img = Image.fromarray(obj = np.asarray(a = mid, dtype = np.uint8)).convert(mode = "RGB")
    except Exception:
        return None
    if img is None:
        return None
    img.thumbnail(size = (max_size, max_size))
    buf = io.BytesIO()
    img.save(fp = buf, format = "JPEG", quality = 72)
    b64 = base64.b64encode(s = buf.getvalue()).decode(encoding = "ascii")
    return f"data:image/jpeg;base64,{b64}"


def _timeline_html(row: dict) -> str:
    """为第 5 类时间段定位题生成带窗口高亮的纯 HTML/CSS 时间轴条。"""
    q = row.get("q")
    if not q or not row.get("duration_s"):
        return ""
    dur = max(float(row["duration_s"]), 0.1)
    start = max(0.0, float(q.get("start", 0.0)))
    end = min(dur, float(q.get("end", 0.0)))
    left_pct = round(number = 100.0 * start / dur, ndigits = 2)
    width_pct = max(2.0, round(number = 100.0 * max(0.0, end - start) / dur, ndigits = 2))
    return (
        f'<div class="tl-wrap"><div class="tl-label">时间窗口 {start:.2f}s–{end:.2f}s / 总长 {dur:.1f}s</div>'
        f'<div class="tl-bar"><div class="tl-win" style="left:{left_pct}%;width:{width_pct}%"></div></div></div>'
    )


def render_html_dashboard(
    metrics: dict,
    pools_rows: list[dict],
    questions_rows: list[dict],
    answers_rows: list[dict],
    out_html: Path,
) -> Path:
    """生成单文件离线 HTML 质检看板。"""
    q_by_sid = {row["sample_id"]: row for row in questions_rows}
    ans_by_qid: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in answers_rows:
        ans_by_qid[row["question_id"]][row["mode"]] = row

    cards_html = []
    for base in pools_rows:
        sid = base["sample_id"]
        pid = int(base["pool"])
        q_row = q_by_sid.get(sid, base)
        q_text = q_row.get("question") or q_row.get("user_text") or q_row.get("meta_prompt") or ""
        thumb = _thumbnail_data_uri(row = q_row)
        thumb_html = f'<img class="thumb" src="{thumb}" alt="{html.escape(sid)}" />' if thumb else ""
        tl_html = _timeline_html(row = q_row)

        ans_blocks = []
        for mode in ("nothink", "think"):
            arow = ans_by_qid.get(sid, {}).get(mode)
            if arow is None:
                continue
            raw_ans = str(arow.get("answer_text") or "")
            ts_badge = ""
            if pid == 5 and q_row.get("q"):
                body = mm_score.strip_think(text = raw_ans)[0] if mode == "think" else raw_ans
                verdict = makesense_ts.judge(q = q_row["q"], lang = str(q_row["lang"]), hypothesis = body)
                ts_badge = f'<span class="badge ts-{verdict["outcome"]}">{verdict["outcome"]}</span>'
            loop_badge = f'<span class="badge loop">loop:{arow.get("loop_path")}</span>' if arow.get("loop_triggered") else ""
            ans_blocks.append(
                f'<details class="ans"><summary>{mode}（{arow.get("gen_tokens", 0)} tok）{ts_badge}{loop_badge}</summary>'
                f'<pre>{html.escape(raw_ans)}</pre></details>'
            )

        meta_badges = (
            f'<span class="badge pool">Pool {pid}</span>'
            f'<span class="badge lang">{html.escape(str(q_row.get("lang") or "-"))}</span>'
            f'<span class="badge kind">{html.escape(str(q_row.get("media_type") or q_row.get("source_kind") or "text"))}</span>'
        )
        cards_html.append(
            f'<div class="card" data-pool="{pid}">'
            f'<div class="card-head"><strong>{html.escape(sid)}</strong> {meta_badges}</div>'
            f'<div class="card-body">{thumb_html}<div class="card-text">{tl_html}'
            f'<div class="q-text">{html.escape(q_text)}</div>'
            f'{"".join(ans_blocks)}</div></div></div>'
        )

    pool_rows_html = "".join(
        f"<tr><td>{k}</td><td>{v['pool_total']}</td><td>{v['valid_questions']}</td>"
        f"<td>{v['valid_rate']:.1%}</td><td>{v['near_dup_rate']:.1%}</td></tr>"
        for k, v in sorted(metrics["pools"].items())
    )
    mode_rows_html = "".join(
        f"<tr><td>{m}</td><td>{metrics['modes'][m]['total']}</td>"
        f"<td>{metrics['modes'][m]['think_close_rate']:.1%}</td>"
        f"<td>{metrics['loops'][m]['loop_rate']:.1%} "
        f"(A:{metrics['loops'][m]['path_A_exact']}/B:{metrics['loops'][m]['path_B_near']}/C:{metrics['loops'][m]['path_C_llm']})</td>"
        f"<td>{metrics['pool5_makesense_ts'][m]['ok_rate']:.1%} "
        f"(ok:{metrics['pool5_makesense_ts'][m]['ok']}/leak:{metrics['pool5_makesense_ts'][m]['leak']}/miss:{metrics['pool5_makesense_ts'][m]['miss']})</td></tr>"
        for m in ("nothink", "think")
    )

    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>T82 五类自博弈造题与双模式回答质检看板（250 题）</title>
<style>
body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #f8fafc; color: #0f172a; }}
h1, h2 {{ margin-top: 0; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; margin-bottom: 20px; }}
.panel {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th, td {{ border-bottom: 1px solid #e2e8f0; padding: 6px 8px; text-align: left; }}
.filters {{ margin: 16px 0; display: flex; gap: 8px; flex-wrap: wrap; }}
button {{ padding: 6px 12px; border-radius: 6px; border: 1px solid #cbd5e1; background: #fff; cursor: pointer; }}
button.active {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
.card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px; margin-bottom: 12px; }}
.card-head {{ display: flex; align-items: center; gap: 8px; margin-bottom: 8px; flex-wrap: wrap; }}
.card-body {{ display: flex; gap: 14px; align-items: flex-start; }}
.card-text {{ flex: 1; min-width: 0; }}
.thumb {{ max-width: 220px; max-height: 160px; border-radius: 6px; border: 1px solid #cbd5e1; object-fit: contain; background: #000; }}
.q-text {{ white-space: pre-wrap; font-size: 14px; line-height: 1.5; margin-bottom: 8px; }}
.badge {{ font-size: 11px; padding: 2px 7px; border-radius: 999px; background: #e2e8f0; color: #334155; }}
.badge.pool {{ background: #dbeafe; color: #1e40af; }}
.badge.lang {{ background: #dcfce7; color: #166534; }}
.badge.ts-ok {{ background: #dcfce7; color: #166534; }}
.badge.ts-leak {{ background: #fef3c7; color: #92400e; }}
.badge.ts-miss {{ background: #fee2e2; color: #991b1b; }}
.badge.loop {{ background: #fae8ff; color: #86198f; }}
.tl-wrap {{ margin-bottom: 8px; }}
.tl-label {{ font-size: 12px; color: #475569; margin-bottom: 3px; }}
.tl-bar {{ position: relative; height: 10px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }}
.tl-win {{ position: absolute; top: 0; bottom: 0; background: #2563eb; border-radius: 999px; }}
details.ans {{ margin-top: 6px; border: 1px solid #e2e8f0; border-radius: 6px; padding: 6px 10px; background: #f8fafc; }}
details.ans pre {{ white-space: pre-wrap; font-size: 12px; max-height: 360px; overflow-y: auto; margin: 6px 0 0; }}
</style>
</head>
<body>
<h1>T82 五类自博弈造题与双模式回答质检看板</h1>
<div class="grid">
  <div class="panel">
    <h2>分池造题与去重统计</h2>
    <table><thead><tr><th>池</th><th>素材数</th><th>有效题</th><th>有效率</th><th>5-gram 重复率</th></tr></thead><tbody>{pool_rows_html}</tbody></table>
    <p style="font-size:12px;color:#475569;margin-top:8px;">第 4 类防穿帮命中：题目 {metrics['pool4_transcript_leak']['question_hits']}/{metrics['pool4_transcript_leak']['question_total']}（{metrics['pool4_transcript_leak']['question_leak_rate']:.1%}），回答 {metrics['pool4_transcript_leak']['answer_hits']}/{metrics['pool4_transcript_leak']['answer_total']}（{metrics['pool4_transcript_leak']['answer_leak_rate']:.1%}）</p>
  </div>
  <div class="panel">
    <h2>双模式闭合、循环与时间段定位</h2>
    <table><thead><tr><th>模式</th><th>回答数</th><th>思考闭合率</th><th>三路循环率</th><th>第 5 类时间段命中</th></tr></thead><tbody>{mode_rows_html}</tbody></table>
  </div>
</div>
<div class="filters">
  <button class="active" onclick="filterPool('all', this)">全部 ({len(pools_rows)})</button>
  <button onclick="filterPool('1', this)">Pool 1 文本/STEM</button>
  <button onclick="filterPool('2', this)">Pool 2 语音</button>
  <button onclick="filterPool('3', this)">Pool 3 裸图/静音视频</button>
  <button onclick="filterPool('4', this)">Pool 4 音画联合</button>
  <button onclick="filterPool('5', this)">Pool 5 时间段定位</button>
</div>
<div id="cards">{"".join(cards_html)}</div>
<script>
function filterPool(pid, btn) {{
  document.querySelectorAll('.filters button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.card').forEach(c => {{
    c.style.display = (pid === 'all' || c.dataset.pool === pid) ? 'block' : 'none';
  }});
}}
</script>
</body>
</html>"""

    out_html = Path(out_html)
    out_html.parent.mkdir(parents = True, exist_ok = True)
    temporary = out_html.with_name(out_html.name + ".tmp")
    temporary.write_text(data = page, encoding = "utf-8")
    temporary.replace(target = out_html)
    return out_html


def parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pools", required = True, type = Path, help = "prepare_pools.py 输出的 pools_all.jsonl")
    parser.add_argument("--questions", default = None, type = Path, help = "generate_questions.py 输出的 questions.jsonl")
    parser.add_argument("--rejected", default = None, type = Path, help = "generate_questions.py 输出的 questions_rejected.jsonl")
    parser.add_argument("--answers", default = None, type = Path, help = "sample_answers.py 输出的 answers.jsonl")
    parser.add_argument("--out-html", required = True, type = Path, help = "离线单文件 HTML 输出路径")
    parser.add_argument("--out-json", default = None, type = Path, help = "可选统计指标 JSON 输出路径")
    return parser.parse_args(args = argv)


def run_dashboard(args: argparse.Namespace) -> dict:
    pools_rows = read_jsonl(path = args.pools)
    questions_rows = read_jsonl(path = args.questions) if args.questions and args.questions.exists() else []
    rejected_rows = read_jsonl(path = args.rejected) if args.rejected and args.rejected.exists() else []
    answers_rows = read_jsonl(path = args.answers) if args.answers and args.answers.exists() else []

    metrics = compute_qc_metrics(
        pools_rows = pools_rows,
        questions_rows = questions_rows,
        rejected_rows = rejected_rows,
        answers_rows = answers_rows,
    )
    render_html_dashboard(
        metrics = metrics,
        pools_rows = pools_rows,
        questions_rows = questions_rows,
        answers_rows = answers_rows,
        out_html = args.out_html,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents = True, exist_ok = True)
        mm_media.write_json(path = args.out_json, data = metrics)
    print(json.dumps(obj = metrics, ensure_ascii = False, indent = 2))
    return metrics


def main(argv: list | None = None) -> int:
    args = parse_args(argv = argv)
    run_dashboard(args = args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
