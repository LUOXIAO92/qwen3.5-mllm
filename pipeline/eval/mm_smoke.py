"""#72 多模态评测正式开始前的 GPU 冒烟：逐项调用 mm_local，自动判定，全部通过时退出码 0，否则 1。

    python -m pipeline.eval.mm_smoke --model-dir <融合模型目录> --out-root <冒烟目录> --log <摘要文件>

由 <工作目录>/data/T72/smoke_mm.sh 在 gpu.lock 上排队后启动（外面的 gpu.lock 由它持有；各项 mm_local 的 GPU 锁换成冒烟目录中
的一个锁文件，免得自己等自己）。各项的结果、任务目录、导出目录都在 --out-root 中，结束时删除（--keep 时保留）；可读的摘要
写到 --log。

各项：
1. 吞吐：#80 最后一步 mmau@think 前 16 条，开、关循环检测各跑一次；开检测的生成吞吐低于关检测的 THROUGHPUT_RATIO 倍时只写警告，
   不算不通过（吞吐只影响用时，用户外出期间不因此阻止开测）。
2. 视频：#80 最后一步 videomme@think 前 4 条，带检测。
3. 音视频：#80 最后一步 dailyomni@think 前 4 条，带检测。
4. 近似循环 N = 1024：ref mmmu@think 前 MMMU_LIMIT 条；每条近似循环停下的回答，停下时的 token 数减去开始等待时的 token 数
   在 [N, N + 判定间隔) 之内。前 MMMU_LIMIT 条中没有出现近似循环时只写警告，不算不通过。
5. 语音基线：cpt-proj-2b 在 --cpt-proj-root 下最新的检查点（checkpoint-<7 位步数>/projector.safetensors 中步数最大的），
   mmau 前 8 条，非思考与思考。

每项共同的判定：mm_local 退出码 0；summary.json 的回答数等于请求的条数；vLLM 展开后的提示长度与准备时一致；采样设置是这种
输入、这种模式应有的；带检测的项目判定间隔与 N 为 mm_local 的设置，引擎记录中有循环检测的统计。最后确认没有留下 vllm-t72-
开头的容器。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from pipeline.eval import mm_bench, mm_local

REPO = Path(__file__).resolve().parents[2]
RUN = "c-frmix-kl32tail-lr1e-6-full@317483"
THROUGHPUT_RATIO = 0.8
THROUGHPUT_LIMIT = 16
MMMU_LIMIT = 40
MARKER = ".mm_smoke"


def latest_checkpoint(root: Path) -> int | None:
    """root 下有 projector.safetensors 的 checkpoint-<7 位步数> 中步数最大的；没有时为 None。"""
    steps = []
    for path in Path(root).glob("checkpoint-*/projector.safetensors"):
        match = re.fullmatch(pattern = r"checkpoint-(\d{7})", string = path.parent.name)
        if match:
            steps.append(int(match.group(1)))
    return max(steps) if steps else None


def run_item(args, name: str, plan: dict, limit: int, extra: list | None = None) -> tuple:
    """在 <out-root>/<name>/ 中运行一次 mm_local，返回 (退出码, 结果目录)。"""
    root = Path(args.out_root) / name
    root.mkdir(parents = True, exist_ok = True)
    plan_path = root / "plan.json"
    plan_path.write_text(data = json.dumps(obj = plan, ensure_ascii = False), encoding = "utf-8")
    command = [
        sys.executable, "-m", "pipeline.eval.mm_local",
        "--plan", str(plan_path),
        "--limit", str(limit),
        "--model-dir", str(args.model_dir),
        "--out-root", str(root / "out"),
        "--job-root", str(Path(args.out_root) / "jobs"),
        "--tmp-root", str(Path(args.out_root) / "tmp"),
        "--gpu-lock", str(Path(args.out_root) / "inner.lock"),
        "--cpt-proj-root", str(args.cpt_proj_root),
        "--skip-prepare",
        "--keep-export",
    ] + list(extra or [])
    with open(file = root / "mm_local.out", mode = "w", encoding = "utf-8") as handle:
        code = subprocess.run(args = command, cwd = REPO, stdin = subprocess.DEVNULL, stdout = handle, stderr = subprocess.STDOUT, check = False).returncode
    return code, root / "out"


def read_summary(out: Path, label: str, bench: str, mode: str) -> dict | None:
    path = mm_local.item_dir(out_root = out, label = label, name = bench, mode = mode) / "summary.json"
    return json.loads(s = path.read_text(encoding = "utf-8")) if path.exists() else None


def read_records(out: Path, label: str, bench: str, mode: str) -> list:
    path = mm_local.item_dir(out_root = out, label = label, name = bench, mode = mode) / "predictions.jsonl"
    if not path.exists():
        return []
    with open(file = path, encoding = "utf-8") as handle:
        return [json.loads(s = line) for line in handle if line.strip()]


def common_problems(summary: dict | None, code: int, bench: str, mode: str, limit: int, loop: bool) -> list:
    """每项共同的判定，返回不通过的原因（都通过时为空）。"""
    if code != 0:
        return [f"mm_local 退出码 {code}"]
    if summary is None:
        return ["没有 summary.json"]
    problems = []
    if summary.get("responses") != limit:
        problems.append(f"回答数 {summary.get('responses')}，应为 {limit}")
    if summary.get("prompt_len_mismatch") != 0:
        problems.append(f"{summary.get('prompt_len_mismatch')} 条提示长度与准备时不一致")
    expected = mm_bench.sampling_for(kind = mm_bench.BENCHES[bench].kind, mode = mode)
    if (summary.get("sampling") or {}).get("preset") != expected:
        problems.append(f"采样设置 {(summary.get('sampling') or {}).get('preset')}，应为 {expected}")
    if loop:
        if summary.get("loop_check_every") != mm_local.LOOP_CHECK_EVERY or summary.get("loop_near_wait") != mm_local.LOOP_NEAR_WAIT:
            problems.append(f"循环检测设置为间隔 {summary.get('loop_check_every')}、N {summary.get('loop_near_wait')}")
        if not (summary.get("engine") or {}).get("loop_check"):
            problems.append("引擎记录中没有循环检测的统计")
    elif (summary.get("engine") or {}).get("loop_check"):
        problems.append("关闭检测时引擎记录中仍有循环检测")
    return problems


def describe(summary: dict | None) -> str:
    if not summary:
        return ""
    engine = summary.get("engine") or {}
    return (
        f"score {summary.get('score')}，{summary.get('responses')} 条，生成 {engine.get('generated_tokens')} token、"
        f"{engine.get('seconds')} 秒、{engine.get('tokens_per_second')} token/s，循环停下 {summary.get('loop_stopped')} 条"
        f"（原样 {summary.get('loop_stopped_exact')}，近似 {summary.get('loop_stopped_near')}），用时 {summary.get('minutes')} 分钟"
    )


def parse_args(argv: list | None = None) -> argparse.Namespace:
    work = Path(os.environ.get("WORK_DIR", "/home/luoxiao/workspace/qwen3.5-asr-work"))
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", required = True, type = Path, help = "融合模型目录")
    parser.add_argument("--out-root", default = Path("/mnt/virtualDisk/tmp/T72/smoke-mm"), type = Path)
    parser.add_argument("--log", default = work / "data" / "T72" / "logs" / "smoke_mm.log", type = Path, help = "可读的摘要")
    parser.add_argument("--cpt-proj-root", default = work / "data" / "T72" / "v2b-2b-cpt77-projector-only-full", type = Path)
    parser.add_argument("--keep", action = "store_true", help = "结束时保留 --out-root")
    return parser.parse_args(args = argv)


def main(argv: list | None = None) -> int:
    args = parse_args(argv = argv)
    out_root = Path(args.out_root).resolve()
    if "data/T72" in str(out_root):
        raise SystemExit(f"--out-root {out_root} 不能在 data/T72 中")
    if out_root.exists() and any(out_root.iterdir()):
        # 上一次冒烟被中断时留下的目录（有标记文件）直接删除；别的非空目录不动
        if not (out_root / MARKER).exists():
            raise SystemExit(f"--out-root {out_root} 是非空目录，且不是冒烟留下的（没有 {MARKER}）")
        shutil.rmtree(path = out_root)
    out_root.mkdir(parents = True, exist_ok = True)
    (out_root / MARKER).write_text(data = "mm_smoke\n", encoding = "utf-8")
    lines = [f"# #72 多模态评测 GPU 冒烟（{time.strftime('%Y-%m-%d %H:%M:%S')} 开始）", ""]
    results = []

    def record(item: str, problems: list, detail: str) -> None:
        results.append((item, not problems))
        state = "通过" if not problems else "不通过：" + "；".join(problems)
        lines.append(f"- [{'通过' if not problems else '不通过'}] {item}：{detail}" + ("" if not problems else f"（{state}）"))
        print(lines[-1], flush = True)

    def tail(path: Path) -> str:
        if not path.exists():
            return ""
        return " | ".join(path.read_text(encoding = "utf-8", errors = "replace").splitlines()[-5:])

    try:
        # 1. 吞吐：开、关检测
        plan = {RUN: {"mmau": ["think"]}}
        code_on, out_on = run_item(args = args, name = "throughput-on", plan = plan, limit = THROUGHPUT_LIMIT)
        code_off, out_off = run_item(args = args, name = "throughput-off", plan = plan, limit = THROUGHPUT_LIMIT, extra = ["--loop-check-every", "0"])
        on = read_summary(out = out_on, label = RUN, bench = "mmau", mode = "think")
        off = read_summary(out = out_off, label = RUN, bench = "mmau", mode = "think")
        problems_on = common_problems(summary = on, code = code_on, bench = "mmau", mode = "think", limit = THROUGHPUT_LIMIT, loop = True)
        problems_off = common_problems(summary = off, code = code_off, bench = "mmau", mode = "think", limit = THROUGHPUT_LIMIT, loop = False)
        record(item = f"吞吐（开检测）{RUN} mmau@think 前 {THROUGHPUT_LIMIT} 条", problems = problems_on, detail = describe(summary = on) or tail(path = out_on.parent / "mm_local.out"))
        record(item = f"吞吐（关检测）{RUN} mmau@think 前 {THROUGHPUT_LIMIT} 条", problems = problems_off, detail = describe(summary = off) or tail(path = out_off.parent / "mm_local.out"))
        if on and off:
            speed_on = on["engine"]["tokens_per_second"]
            speed_off = off["engine"]["tokens_per_second"]
            ratio = speed_on / max(speed_off, 1e-9)
            same = sum(
                1 for a, b in zip(
                    read_records(out = out_on, label = RUN, bench = "mmau", mode = "think"),
                    read_records(out = out_off, label = RUN, bench = "mmau", mode = "think"),
                )
                if a.get("response") == b.get("response")
            )
            warning = "" if ratio >= THROUGHPUT_RATIO else f"；警告：开检测的吞吐只有关检测的 {ratio:.2f} 倍（低于 {THROUGHPUT_RATIO}），只记录，不阻止开测"
            record(
                item = "吞吐对比",
                problems = [],
                detail = f"开检测 {speed_on} token/s，关检测 {speed_off} token/s，开 / 关 = {ratio:.3f}；两次回答完全相同的 {same} / {THROUGHPUT_LIMIT} 条" + warning,
            )
        else:
            record(item = "吞吐对比", problems = ["开或关检测的一次没有结果"], detail = "")

        # 2、3. 视频、音视频
        for bench, limit in (("videomme", 4), ("dailyomni", 4)):
            code, out = run_item(args = args, name = f"{bench}-think", plan = {RUN: {bench: ["think"]}}, limit = limit)
            summary = read_summary(out = out, label = RUN, bench = bench, mode = "think")
            problems = common_problems(summary = summary, code = code, bench = bench, mode = "think", limit = limit, loop = True)
            record(item = f"{RUN} {bench}@think 前 {limit} 条（带检测）", problems = problems, detail = describe(summary = summary) or tail(path = out.parent / "mm_local.out"))

        # 4. 近似循环 N = 1024
        code, out = run_item(args = args, name = "mmmu-near", plan = {"ref": {"mmmu": ["think"]}}, limit = MMMU_LIMIT)
        summary = read_summary(out = out, label = "ref", bench = "mmmu", mode = "think")
        problems = common_problems(summary = summary, code = code, bench = "mmmu", mode = "think", limit = MMMU_LIMIT, loop = True)
        near = [record_ for record_ in read_records(out = out, label = "ref", bench = "mmmu", mode = "think") if record_.get("loop_kind") == "near"]
        waits = [record_["new_tokens"] - record_["loop_armed_at"] for record_ in near if record_.get("loop_armed_at") is not None]
        warning = ""
        if not near:
            warning = f"；警告：前 {MMMU_LIMIT} 条中没有因近似循环停下的回答，这一项没能确认 N = {mm_local.LOOP_NEAR_WAIT} 的停止位置（单元测试已覆盖），不阻止开测"
        elif len(waits) != len(near):
            problems.append("有近似循环停下的回答没有记下开始等待的位置")
        else:
            bad = [wait for wait in waits if not mm_local.LOOP_NEAR_WAIT <= wait < mm_local.LOOP_NEAR_WAIT + mm_local.LOOP_CHECK_EVERY]
            if bad:
                problems.append(f"等待的 token 数不在 [{mm_local.LOOP_NEAR_WAIT}, {mm_local.LOOP_NEAR_WAIT + mm_local.LOOP_CHECK_EVERY}) 之内：{bad}")
        detail = describe(summary = summary) or tail(path = out.parent / "mm_local.out")
        if near:
            detail += "；近似循环停下的各条：" + "，".join(
                f"判出后从第 {record_.get('loop_armed_at')} 个 token 开始等，在第 {record_['new_tokens']} 个停下" for record_ in near
            )
        record(item = f"近似循环 N = {mm_local.LOOP_NEAR_WAIT}：ref mmmu@think 前 {MMMU_LIMIT} 条", problems = problems, detail = detail + warning)

        # 5. 语音基线
        step = latest_checkpoint(root = args.cpt_proj_root)
        if step is None:
            record(item = "语音基线 cpt-proj-2b", problems = [f"{args.cpt_proj_root} 下没有检查点"], detail = "")
        else:
            label = f"{mm_local.CPT_PROJ_PREFIX}{step}"
            code, out = run_item(args = args, name = "baseline", plan = {label: {"mmau": ["nothink", "think"]}}, limit = 8)
            for mode in ("nothink", "think"):
                summary = read_summary(out = out, label = label, bench = "mmau", mode = mode)
                problems = common_problems(summary = summary, code = code, bench = "mmau", mode = mode, limit = 8, loop = True)
                record(item = f"语音基线 {label} mmau@{mode} 前 8 条", problems = problems, detail = describe(summary = summary) or tail(path = out.parent / "mm_local.out"))

        # 没有留下容器
        names = subprocess.run(args = ["docker", "ps", "--format", "{{.Names}}"], capture_output = True, text = True, check = False).stdout.split()
        left = [name for name in names if name.startswith("vllm-t72-")]
        record(item = "没有留下 vllm-t72 容器", problems = [f"还在运行：{left}"] if left else [], detail = "")
    finally:
        failed = [item for item, ok in results if not ok]
        lines += ["", f"结果：{'全部通过' if results and not failed else f'{len(failed)} 项不通过'}（共 {len(results)} 项，{time.strftime('%Y-%m-%d %H:%M:%S')} 结束）"]
        if not args.keep:
            shutil.rmtree(path = out_root, ignore_errors = True)
            lines.append(f"已删除 {out_root}")
        Path(args.log).parent.mkdir(parents = True, exist_ok = True)
        Path(args.log).write_text(data = "\n".join(lines) + "\n", encoding = "utf-8")
    return 0 if results and not failed else 1


if __name__ == "__main__":
    sys.exit(main())
