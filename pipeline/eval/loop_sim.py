"""循环提前结束规则 C 的离线测算（任务 #72）：在已有的评测结果上按回答文字重新分词，模拟生成中的判定，比较不同的 N。

    python -m pipeline.eval.loop_sim --results-root <工作目录>/data/T72 --labels ref,c-frmix-kl32tail-lr1e-6-full@317483 \
        --model-dir qwen3.5-2b-mllm --out <输出 json>

只用 CPU、只读结果目录。读 <results-root>/<标签>/<评测集>/predictions.jsonl（第一轮的目录，模式由同目录 summary.json 的
thinking 定）与 <标签>/<评测集>@<模式>/predictions.jsonl。判定逻辑与在线相同（pipeline/eval/loop_stop.LoopJudge）：每个
判定点的量（原样循环、近似循环的起点与最新窗口是否达到阈值）只算一次，再对各个 N 走一遍决定；N = 0 即判出即停（方案 A）。

- 自己写完的回答（finish_reason 为 stop）：判定点为 every 的倍数中小于回答长度的位置；会被停下的记为误停，另记其中答对的条数。
- 写到上限的回答（length）：判定点为 every 的倍数，加上结束时的一次；在原来的上限以内会被停下的记为捕获。原来的上限比
  --cap 小时，回答写到原来的上限还在近似循环中（等待已开始、最新窗口仍达阈值）的，另按「循环一直持续」估计它在 --cap 以内
  会在哪里停下（延续估计）。
- 多生成的 token：每条被停下的回答，停下的位置减去 N = 0 时停下的位置。
- 省下的 token：捕获（含延续估计）的回答按写到 --cap 计，省下 --cap 减停下的位置。

分词与在线生成的 token 只差在回答末尾的结束符等少数位置，判定点的位置会有几个 token 的出入。
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from pipeline.eval.loop_stop import LoopJudge, features

_TOKENIZER = None


def check_points(length: int, every: int, capped: bool) -> list:
    """在线判定的位置：every 的倍数中小于 length 的；写到上限的回答另加结束时的一次。"""
    points = list(range(every, length, every))
    if capped:
        points.append(length)
    return points


def simulate(ids: list, near_waits: list, every: int, capped: bool, cap: int) -> dict:
    """{N: (类型, 停下的位置, 是否为延续估计)}；不停时为 (None, None, False)。"""
    rows = [(point, *features(ids = ids[:point])) for point in check_points(length = len(ids), every = every, capped = capped)]
    out = {}
    for near_wait in near_waits:
        judge = LoopJudge(near_wait = near_wait)
        result = (None, None, False)
        for point, exact, near, latest in rows:
            kind, _ = judge.decide(length = point, exact = exact, near = near, latest = latest)
            if kind is not None:
                result = (kind, point, False)
                break
        if result[0] is None and capped and len(ids) < cap and rows and judge.armed_at is not None and rows[-1][3]:
            # 写到原来的上限时还在近似循环中：假设循环一直持续，在等满 N 之后的第一个判定点停下
            stop = max(judge.armed_at + near_wait, len(ids) + 1)
            stop = -(-stop // every) * every
            if stop <= cap:
                result = ("near", stop, True)
        out[near_wait] = result
    return out


def init_worker(model_dir: str) -> None:
    global _TOKENIZER
    from transformers import AutoTokenizer

    from pipeline.tokenizer_fix import check_tokenizer

    _TOKENIZER = AutoTokenizer.from_pretrained(pretrained_model_name_or_path = model_dir, trust_remote_code = False)
    check_tokenizer(tokenizer = _TOKENIZER, source = model_dir)


def one(task: tuple) -> tuple:
    key, text, reason, correct, near_waits, every, cap = task
    ids = _TOKENIZER(text = text or "", add_special_tokens = False)["input_ids"]
    capped = reason == "length"
    if not capped and len(ids) <= every:
        return key, reason, correct, len(ids), {}
    return key, reason, correct, len(ids), simulate(ids = ids, near_waits = near_waits, every = every, capped = capped, cap = cap)


def result_files(root: Path, labels: list) -> list:
    """[(标签, 评测集, 模式, predictions.jsonl, summary)]。"""
    found = []
    for label in labels:
        for directory in sorted((root / label).iterdir()):
            path = directory / "predictions.jsonl"
            summary_path = directory / "summary.json"
            if not path.exists() or not summary_path.exists():
                continue
            summary = json.loads(s = summary_path.read_text(encoding = "utf-8"))
            name, _, mode = directory.name.partition("@")
            mode = mode or ("think" if summary.get("thinking") else "nothink")
            found.append((label, name, mode, path, summary))
    return found


def parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-root", required = True, type = Path)
    parser.add_argument("--labels", required = True, help = "逗号分隔的模型标签")
    parser.add_argument("--model-dir", required = True, type = Path, help = "取分词器的融合模型目录")
    parser.add_argument("--near-waits", default = "0,512,1024,2048,4096,8192,16384", help = "要比较的 N（逗号分隔）")
    parser.add_argument("--every", default = 512, type = int, help = "判定间隔")
    parser.add_argument("--cap", default = 81920, type = int, help = "现在的生成上限（延续估计与省下的 token 用）")
    parser.add_argument("--workers", default = 8, type = int)
    parser.add_argument("--out", required = True, type = Path, help = "输出 json")
    return parser.parse_args(args = argv)


def main(argv: list | None = None) -> int:
    args = parse_args(argv = argv)
    near_waits = [int(value) for value in args.near_waits.split(",")]
    if near_waits[0] != 0:
        raise SystemExit("--near-waits 的第一个值必须是 0（多生成的 token 相对 N = 0 计）")
    files = result_files(root = args.results_root, labels = [label for label in args.labels.split(",") if label])
    tasks = []
    meta = {}
    for label, name, mode, path, summary in files:
        key = (label, name, mode)
        meta[key] = {"old_cap": summary.get("max_tokens"), "sampling": (summary.get("sampling") or {}).get("preset")}
        with open(file = path, encoding = "utf-8") as handle:
            for line in handle:
                record = json.loads(s = line)
                tasks.append((key, record.get("response"), record.get("finish_reason"), bool(record.get("correct")), near_waits, args.every, args.cap))
    print(f"{len(files)} 个结果目录，{len(tasks)} 条回答", file = sys.stderr, flush = True)
    stats = collections.defaultdict(lambda: collections.defaultdict(int))
    extra = collections.defaultdict(list)
    with ProcessPoolExecutor(max_workers = args.workers, initializer = init_worker, initargs = (str(args.model_dir),)) as pool:
        for done, (key, reason, correct, length, result) in enumerate(pool.map(one, tasks, chunksize = 16), start = 1):
            group = stats[key]
            group[f"n_{reason}"] += 1
            if done % 5000 == 0:
                print(f"{done} / {len(tasks)}", file = sys.stderr, flush = True)
            if not result:
                continue
            base = result[0][1]
            for near_wait, (kind, point, extended) in result.items():
                if kind is None:
                    continue
                if reason == "stop":
                    group[f"false_stop@{near_wait}"] += 1
                    group[f"false_stop_correct@{near_wait}"] += int(correct)
                else:
                    group[f"{'captured_extended' if extended else 'captured'}@{near_wait}"] += 1
                    group[f"saved_tokens@{near_wait}"] += args.cap - point
                group[f"{kind}@{near_wait}"] += 1
                if base is not None:
                    extra[(key, near_wait)].append(point - base)
    rows = []
    for key in sorted(stats):
        label, name, mode = key
        group = stats[key]
        for near_wait in near_waits:
            values = extra.get((key, near_wait), [])
            rows.append({
                "label": label,
                "bench": name,
                "mode": mode,
                **meta[key],
                "n_stop": group["n_stop"],
                "n_length": group["n_length"],
                "near_wait": near_wait,
                "false_stop": group[f"false_stop@{near_wait}"],
                "false_stop_correct": group[f"false_stop_correct@{near_wait}"],
                "captured": group[f"captured@{near_wait}"],
                "captured_extended": group[f"captured_extended@{near_wait}"],
                "stopped_exact": group[f"exact@{near_wait}"],
                "stopped_near": group[f"near@{near_wait}"],
                "mean_extra_tokens": round(number = sum(values) / len(values), ndigits = 1) if values else None,
                "saved_tokens": group[f"saved_tokens@{near_wait}"],
            })
    args.out.parent.mkdir(parents = True, exist_ok = True)
    args.out.write_text(data = json.dumps(obj = rows, ensure_ascii = False, indent = 1) + "\n", encoding = "utf-8")
    print(f"写出 {args.out}（{len(rows)} 行）", file = sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
