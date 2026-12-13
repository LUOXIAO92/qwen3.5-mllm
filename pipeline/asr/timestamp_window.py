"""时间段窗口选取与边界容差判分封装（复用 pipeline/eval/makesense_ts.py）。

用法：
    # 1) 从打轴 JSONL 选取时间窗口，生成纯文本词级时间戳 JSON 与窗口内原话
    python -m pipeline.asr.timestamp_window select \
        --input aligned.jsonl --output windows.jsonl [--window 0.3,0.6] [--seed 1234]

    # 2) 按边界容差规则判分（τ = 0.15 秒）
    python -m pipeline.asr.timestamp_window judge \
        --windows windows.jsonl --predictions preds.jsonl [--output verdicts.jsonl] [--tau 0.15]
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from pipeline.asr.audio_io import read_jsonl, write_jsonl
from pipeline.eval import makesense_ts


def build_window_sample(
    tokens: list[dict],
    duration_s: float,
    lang: str,
    key: str,
    window_range: tuple[float, float] = makesense_ts.DEFAULT_WINDOW,
) -> dict:
    """在词级时间戳中选定时间窗口，输出纯文本 JSON 与窗口内原话（不插入时间标签）。"""
    if not tokens:
        raise ValueError(f"{key}：词级时间戳为空，无法选窗")
    win = makesense_ts.pick_window(
        tokens = tokens,
        duration = float(duration_s),
        low = window_range[0],
        high = window_range[1],
        key = key,
    )
    words = [str(tokens[idx]["word"]) for idx in range(win["first"], win["last"] + 1)]
    window_text = makesense_ts.join_words(words = words, lang = lang)
    ts_text = makesense_ts.timestamps_json(tokens = tokens)
    start_1dp = round(number = float(win["start"]), ndigits = 1)
    end_1dp = round(number = float(win["end"]), ndigits = 1)
    sample = {
        "lang": lang,
        "duration_s": round(number = float(duration_s), ndigits = 3),
        "first": win["first"],
        "last": win["last"],
        "start": win["start"],
        "end": win["end"],
        "start_1dp": start_1dp,
        "end_1dp": end_1dp,
        "coverage": win["coverage"],
        "in_range": win["in_range"],
        "proper": win["proper"],
        "overflows": makesense_ts.overflows(q = {"tokens": tokens}, duration = float(duration_s)),
        "window_text": window_text,
        "timestamps_json": ts_text,
        "tokens": tokens,
    }
    return sample


def verify_window_answer(
    sample: dict,
    lang: str,
    hypothesis: str,
    tau: float = makesense_ts.BOUNDARY_TOLERANCE,
) -> dict:
    """使用 makesense_ts.judge 的边界容差规则验证回答是否准确命中窗口且未越界泄漏。"""
    verdict = makesense_ts.judge(
        q = sample,
        lang = lang,
        hypothesis = hypothesis,
        tau = tau,
    )
    duration_s = sample.get("duration_s")
    excluded = (
        makesense_ts.overflows(q = sample, duration = float(duration_s))
        if duration_s is not None
        else bool(sample.get("overflows", False))
    )
    return {**verdict, "tau": tau, "excluded": excluded}


def _cmd_select(args: argparse.Namespace) -> None:
    window_range = makesense_ts.parse_window(text = args.window)
    rows = read_jsonl(path = Path(args.input))
    out_rows = []
    skipped = 0
    for row in rows:
        tokens = row.get("tokens") or []
        duration_s = row.get("duration_s")
        if not tokens or not duration_s:
            skipped += 1
            continue
        key = f"{args.seed}-{row['sample_id']}"
        try:
            sample = build_window_sample(
                tokens = tokens,
                duration_s = float(duration_s),
                lang = row["lang"],
                key = key,
                window_range = window_range,
            )
        except ValueError:
            skipped += 1
            continue
        out_rows.append({"sample_id": row["sample_id"], **sample})
    write_jsonl(path = Path(args.output), rows = out_rows)
    print(f"已选窗 {len(out_rows)} 条，跳过 {skipped} 条，写出到 {args.output}")


def _cmd_judge(args: argparse.Namespace) -> None:
    windows = {row["sample_id"]: row for row in read_jsonl(path = Path(args.windows))}
    if args.predictions:
        preds = read_jsonl(path = Path(args.predictions))
    else:
        if not args.sample_id or args.hypothesis is None:
            raise ValueError("未提供 --predictions 时，必须同时提供 --sample-id 与 --hypothesis")
        preds = [{"sample_id": args.sample_id, "hypothesis": args.hypothesis}]

    verdicts = []
    counts = collections.Counter()
    for pred in preds:
        sid = pred["sample_id"]
        if sid not in windows:
            raise KeyError(f"在窗口清单中找不到 sample_id={sid!r}")
        sample = windows[sid]
        res = verify_window_answer(
            sample = sample,
            lang = sample["lang"],
            hypothesis = pred.get("hypothesis", ""),
            tau = args.tau,
        )
        counts[res["outcome"]] += 1
        verdicts.append({"sample_id": sid, "lang": sample["lang"], **res})

    if args.output:
        write_jsonl(path = Path(args.output), rows = verdicts)

    summary = {
        "n": len(verdicts),
        "tau": args.tau,
        "counts": dict(counts),
        "excluded": sum(1 for v in verdicts if v["excluded"]),
    }
    print(json.dumps(obj = summary, ensure_ascii = False))


def main() -> None:
    parser = argparse.ArgumentParser(description = "时间段窗口选取与边界容差判分 CLI")
    sub = parser.add_subparsers(dest = "command", required = True)

    p_select = sub.add_parser(name = "select", help = "从打轴结果中选取时间窗口")
    p_select.add_argument("--input", required = True, help = "打轴输出 JSONL（含 sample_id、lang、duration_s、tokens）")
    p_select.add_argument("--output", required = True, help = "窗口输出 JSONL")
    p_select.add_argument("--window", default = "0.3,0.6", help = "窗口占片段时长比例范围，默认 0.3,0.6")
    p_select.add_argument("--seed", default = "1234", help = "固定随机种子")
    p_select.set_defaults(func = _cmd_select)

    p_judge = sub.add_parser(name = "judge", help = "按边界容差规则判定回答")
    p_judge.add_argument("--windows", required = True, help = "select 输出的窗口 JSONL")
    p_judge.add_argument("--predictions", default = None, help = "预测 JSONL（含 sample_id、hypothesis）")
    p_judge.add_argument("--sample-id", default = None, help = "单条测试时的 sample_id")
    p_judge.add_argument("--hypothesis", default = None, help = "单条测试时的回答文本")
    p_judge.add_argument("--output", default = None, help = "可选，逐条判定写出 JSONL")
    p_judge.add_argument("--tau", type = float, default = makesense_ts.BOUNDARY_TOLERANCE, help = "边界容差（秒）")
    p_judge.set_defaults(func = _cmd_judge)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
