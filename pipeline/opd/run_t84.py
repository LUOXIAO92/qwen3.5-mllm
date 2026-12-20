"""任务 #84 8 小轮端到端可断点续跑训练驱动与 #75 180 题多语种 av 迁移评测器。

包含两个子命令：
- train-rounds：按 r = 1 .. 8 顺序循环 rollout -> teacher_score -> train（第 2..8 轮 --resume --new-round），
  DPO 参考对数概率始终锚定在 #80 起点（--ref-language-model / --ref-projector），第 200/400/600/800 步检查点
  同步归档至 --archive-run-dir 并校验文件大小。
- eval-av180：对指定检查点在 eval_av_180.jsonl 上运行思考 + 非思考双模式评测，按「域内 CJK vs 域外 en vs
  域外其他语种」输出 5A (makesense_ts)、5B (check_5b_coverage)、Pool 4 (级联参照词汇/ROUGE-L/有效率与可选判定)
  的汇总 JSON 与 Markdown 对比表。

外部重复判定或一致性判定模型的 URL、API Key 环境变量名与模型名仅通过命令行透传，仓库内不写任何默认服务商或模型名。
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from pipeline.eval import makesense_ts, mm_bench, mm_local, mm_media, mm_score, mm_vllm
from pipeline.eval.run_eval import clean_output
from pipeline.eval.vllm_host import stop_ids_of
from pipeline.opd import selfplay
from pipeline.opd.selfplay import causal_qc
from pipeline.opd.store import read_jsonl, write_jsonl
from pipeline.train.checkpoint import checkpoint_name
from pipeline.train.train import EXIT_STOPPED

ARCHIVE_STEPS = (200, 400, 600, 800)
ARCHIVE_FILES = ("projector.safetensors", "language_model.safetensors", "projector.json")
EVAL_SLICES = ("overall", "in_domain_cjk", "ood_en", "ood_other")

DEFAULT_WORK_DIR = Path("/home/luoxiao/workspace/qwen3.5-asr-work")
DEFAULT_DATA_DIR = DEFAULT_WORK_DIR / "data" / "T84"
DEFAULT_MODEL_DIR = Path("/home/luoxiao/workspace/qwen3.5-asr/qwen3.5-2b-mllm")
DEFAULT_INIT_CKPT = Path("/mnt/f/models/qwen3.5-asr/c71-runs/v2b-2b-cpt77-c-frmix-kl32tail-lr1e-6-full/checkpoint-0317483")
DEFAULT_ARCHIVE_DIR = Path("/mnt/f/models/qwen3.5-asr/c71-runs/v2b-2b-cpt77-opd84-cjk-av-rkl32-dpo-800")


def _run_subprocess_with_lock(
    cmd: list[str],
    gpu_lock: Path | None,
    allowed_codes: tuple[int, ...] = (0,),
    cwd: Path | None = None,
) -> int:
    """在 gpu.lock 排他锁下运行子进程并校验退出码，返回退出码。"""
    if gpu_lock is None:
        res = subprocess.run(args = cmd, cwd = cwd, check = False)
        if res.returncode not in allowed_codes:
            raise RuntimeError(f"子进程失败（退出码 {res.returncode}）：{' '.join(cmd)}")
        return res.returncode

    gpu_lock.parent.mkdir(parents = True, exist_ok = True)
    with open(file = gpu_lock, mode = "a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            res = subprocess.run(args = cmd, cwd = cwd, check = False)
            if res.returncode not in allowed_codes:
                raise RuntimeError(f"子进程失败（退出码 {res.returncode}）：{' '.join(cmd)}")
            return res.returncode
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _llm_cli_args(args: argparse.Namespace) -> list[str]:
    """透传外部重复判定 CLI 参数，绝不注入任何默认 URL 或模型名。"""
    if not getattr(args, "llm_repeat_detection", False):
        return []
    if not args.llm_base_url or not args.llm_model:
        raise SystemExit("--llm-repeat-detection 必须同时显式传入 --llm-base-url 与 --llm-model。")
    extra = [
        "--llm-repeat-detection",
        "--llm-base-url", str(args.llm_base_url),
        "--llm-model", str(args.llm_model),
        "--llm-start", str(args.llm_start),
        "--llm-every", str(args.llm_every),
        "--llm-workers", str(args.llm_workers),
    ]
    if getattr(args, "llm_api_key_env", None):
        extra.extend(["--llm-api-key-env", str(args.llm_api_key_env)])
    if getattr(args, "llm_reasoning_effort", None):
        extra.extend(["--llm-reasoning-effort", str(args.llm_reasoning_effort)])
    if getattr(args, "llm_prompt_version", None) is not None:
        extra.extend(["--llm-prompt-version", str(args.llm_prompt_version)])
    return extra


def sync_archive_checkpoint(ckpt_dir: Path, archive_run_dir: Path) -> dict:
    """将检查点的权重与配置原子复制到 --archive-run-dir 并逐文件核对字节数。"""
    ckpt_dir = Path(ckpt_dir)
    dst_dir = Path(archive_run_dir) / ckpt_dir.name
    dst_dir.mkdir(parents = True, exist_ok = True)
    sizes: dict[str, int] = {}
    for fname in ARCHIVE_FILES:
        src = ckpt_dir / fname
        if not src.is_file():
            raise FileNotFoundError(f"归档检查点缺少必需文件：{src}")
        dst = dst_dir / fname
        tmp = dst_dir / f".{fname}.tmp"
        shutil.copy2(src = src, dst = tmp)
        tmp.replace(target = dst)
        src_size = src.stat().st_size
        dst_size = dst.stat().st_size
        if src_size != dst_size:
            raise RuntimeError(f"归档校验大小不一致：{dst} ({dst_size}) != {src} ({src_size})")
        sizes[fname] = dst_size
    return {"checkpoint": ckpt_dir.name, "archive_dir": str(dst_dir), "sizes": sizes}


def _round_checkpoint_complete(output_dir: Path, round_idx: int) -> bool:
    """判断第 round_idx 小轮（目标步数 100 * round_idx）是否已完成并可跳过。"""
    step = 100 * round_idx
    ckpt = Path(output_dir) / checkpoint_name(step = step)
    if not (ckpt / "projector.safetensors").is_file() or not (ckpt / "projector.json").is_file():
        return False
    if (ckpt / "trainer_state.pt").is_file():
        return True
    # 若已被后续小轮推进并清理了旧 trainer_state.pt，确认存在更高步数检查点即视为已完成
    for k in range(round_idx + 1, 9):
        later = Path(output_dir) / checkpoint_name(step = 100 * k)
        if (later / "projector.json").is_file():
            return True
    return False


def _has_nonempty_dpo_pairs(rollout_dir: Path) -> bool:
    path = Path(rollout_dir) / "dpo_pairs.jsonl"
    if not path.is_file():
        return False
    with open(file = path, mode = "r", encoding = "utf-8") as handle:
        return any(line.strip() for line in handle)


def _teacher_score_complete(rollout_dir: Path) -> bool:
    traj_path = Path(rollout_dir) / "trajectories.jsonl"
    prog_path = Path(rollout_dir) / "teacher" / "progress.jsonl"
    if not traj_path.is_file() or not prog_path.is_file():
        return False
    n_traj = sum(1 for line in traj_path.read_text(encoding = "utf-8").splitlines() if line.strip())
    n_prog = sum(1 for line in prog_path.read_text(encoding = "utf-8").splitlines() if line.strip())
    return n_traj > 0 and n_prog == n_traj


def build_round_commands(
    round_idx: int,
    args: argparse.Namespace,
    has_dpo: bool = True,
) -> dict:
    """构造第 round_idx 小轮（1..8）的 rollout、teacher_score 与 train 命令列表。"""
    py = str(args.py_train)
    manifest = Path(args.rounds_dir) / f"round_{round_idx:02d}" / "manifest.jsonl"
    round_work = Path(args.work_rounds_dir) / f"round_{round_idx:02d}"
    rollout_dir = round_work / "rollout"
    output_dir = Path(args.output_dir)
    init_ckpt = Path(args.init_checkpoint)
    student_ckpt = init_ckpt if round_idx == 1 else (output_dir / checkpoint_name(step = (round_idx - 1) * 100))

    rollout_cmd = [
        py, "-m", "pipeline.opd.rollout",
        "--manifest", str(manifest),
        "--model-dir", str(args.model_dir),
        "--language-model", str(student_ckpt / "language_model.safetensors"),
        "--projector", str(student_ckpt / "projector.safetensors"),
        "--ref-language-model", str(init_ckpt / "language_model.safetensors"),
        "--ref-projector", str(init_ckpt / "projector.safetensors"),
        "--out-dir", str(rollout_dir),
        "--export-dir", str(Path(args.tmp_dir) / f"export_r{round_idx}"),
        "--job-dir", str(Path(args.tmp_dir) / f"job_r{round_idx}"),
        "--docker-home", str(args.docker_home),
        "--image", str(args.image),
        "--raw-policy-sampling",
        "--max-tokens", "81920",
        "--max-resamples", "2",
        "--rollback-tokens", "32",
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--max-inflight", str(args.max_inflight),
        *_llm_cli_args(args = args),
    ]

    teacher_cmd = [
        py, "-m", "pipeline.opd.teacher_score",
        "--teacher-model", str(args.model_dir),
        "--opd-dir", str(rollout_dir),
        "--head-chunk", "4096",
    ]

    train_cmd = [
        py, "-m", "pipeline.opd.train",
        "--model-dir", str(args.model_dir),
        *(["--init-checkpoint", str(init_ckpt)] if round_idx == 1 else ["--resume", "--new-round"]),
        "--opd-dir", str(rollout_dir),
        "--opd-loss", "rkl32",
        "--opd-kl-tail",
        "--opd-weight", "1.0",
        "--opd-batch-size", "4",
        *(
            [
                "--dpo-dir", str(rollout_dir),
                "--dpo-beta", "0.1",
                "--dpo-weight", "0.2",
                "--dpo-per-step", "1",
            ]
            if has_dpo
            else ["--dpo-per-step", "0"]
        ),
        "--output-dir", str(output_dir),
        "--lr", "5e-6",
        "--language-model-lr", "1e-6",
        "--warmup-steps", "40",
        "--max-steps", "800",
        "--min-lr-ratio", "0.1",
        "--weight-decay", "0.0",
        "--max-grad-norm", "1.0",
        "--language-model-master-weights", "fp32",
        "--language-model-grad-dtype", "fp32",
        "--language-model-rounding", "nearest",
        "--language-model-optimizer-states", "fp32",
        "--offload-optimizer",
        "--gradient-checkpointing",
        "--save-every", "100",
        "--keep-trainer-states", "1",
        "--keep-language-model-every", "200",
        "--stop-at-step", str(100 * round_idx),
    ]
    return {
        "round": round_idx,
        "student_checkpoint": str(student_ckpt),
        "target_checkpoint": str(output_dir / checkpoint_name(step = 100 * round_idx)),
        "rollout_dir": str(rollout_dir),
        "rollout_cmd": rollout_cmd,
        "teacher_cmd": teacher_cmd,
        "train_cmd": train_cmd,
    }


def run_train_rounds(args: argparse.Namespace) -> dict:
    """执行第 1..8 小轮连续在线蒸馏训练，支持断点续跑与关键检查点归档校验。"""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents = True, exist_ok = True)
    Path(args.work_rounds_dir).mkdir(parents = True, exist_ok = True)
    Path(args.tmp_dir).mkdir(parents = True, exist_ok = True)
    Path(args.docker_home).mkdir(parents = True, exist_ok = True)

    if args.dry_run:
        plan = [build_round_commands(round_idx = r, args = args, has_dpo = True) for r in range(1, 9)]
        out = {"dry_run": True, "rounds": plan}
        print(json.dumps(obj = out, ensure_ascii = False, indent = 2), flush = True)
        return out

    round_records = []
    for r in range(1, 9):
        target_step = 100 * r
        target_ckpt = output_dir / checkpoint_name(step = target_step)
        cmds = build_round_commands(round_idx = r, args = args, has_dpo = True)
        rollout_dir = Path(cmds["rollout_dir"])

        if not args.overwrite and _round_checkpoint_complete(output_dir = output_dir, round_idx = r):
            print(f"[round {r}/8] 跳过已完成检查点 {target_ckpt.name}", flush = True)
            archived = None
            if target_step in ARCHIVE_STEPS and args.archive_run_dir is not None:
                archived = sync_archive_checkpoint(ckpt_dir = target_ckpt, archive_run_dir = args.archive_run_dir)
            round_records.append({"round": r, "skipped": True, "archived": archived})
            continue

        # 1. rollout
        if args.overwrite or not ((rollout_dir / "rollout_summary.json").is_file() and (rollout_dir / "trajectories.jsonl").is_file()):
            print(f"[round {r}/8] 1/3 学生在线采样（rollout）...", flush = True)
            _run_subprocess_with_lock(
                cmd = cmds["rollout_cmd"],
                gpu_lock = args.gpu_lock,
                allowed_codes = (0,),
                cwd = Path.cwd(),
            )
        else:
            print(f"[round {r}/8] 1/3 复用已有 rollout 输出：{rollout_dir}", flush = True)

        # 2. teacher_score
        if args.overwrite or not _teacher_score_complete(rollout_dir = rollout_dir):
            print(f"[round {r}/8] 2/3 无音频特权教师打分（teacher_score）...", flush = True)
            _run_subprocess_with_lock(
                cmd = cmds["teacher_cmd"],
                gpu_lock = args.gpu_lock,
                allowed_codes = (0,),
                cwd = Path.cwd(),
            )
        else:
            print(f"[round {r}/8] 2/3 复用已有 teacher_score 输出：{rollout_dir / 'teacher'}", flush = True)

        # 3. train
        has_dpo = _has_nonempty_dpo_pairs(rollout_dir = rollout_dir)
        train_cmd = build_round_commands(round_idx = r, args = args, has_dpo = has_dpo)["train_cmd"]
        allowed = (0, EXIT_STOPPED) if r < 8 else (0,)
        print(f"[round {r}/8] 3/3 联合 OPD+DPO 训练至第 {target_step} 步（has_dpo={has_dpo}）...", flush = True)
        _run_subprocess_with_lock(
            cmd = train_cmd,
            gpu_lock = args.gpu_lock,
            allowed_codes = allowed,
            cwd = Path.cwd(),
        )

        archived = None
        if target_step in ARCHIVE_STEPS and args.archive_run_dir is not None:
            archived = sync_archive_checkpoint(ckpt_dir = target_ckpt, archive_run_dir = args.archive_run_dir)
            print(f"[round {r}/8] 已归档至 {archived['archive_dir']}", flush = True)

        round_records.append({"round": r, "skipped": False, "has_dpo": has_dpo, "archived": archived})

    summary = {"output_dir": str(output_dir), "rounds": round_records}
    mm_media.write_json(path = Path(args.work_rounds_dir) / "train_rounds_summary.json", data = summary)
    return summary


# ---------------------------------------------------------------- #75 180 题多语种 av 迁移评测


def slice_of_lang(lang: str) -> str:
    """将语言划分为域内中日韩（in_domain_cjk）、域外英语（ood_en）或域外其他语种（ood_other）。"""
    if lang in ("zh", "ja", "ko"):
        return "in_domain_cjk"
    if lang == "en":
        return "ood_en"
    return "ood_other"


def _rouge_l_f1(reference: list, hypothesis: list) -> float:
    """基于单位序列（makesense_ts.units）计算精确 ROUGE-L F1（0.0–1.0）。"""
    if not reference or not hypothesis:
        return 0.0
    m, n = len(reference), len(hypothesis)
    prev = [0] * (n + 1)
    for tok_r in reference:
        cur = [0] * (n + 1)
        for j, tok_h in enumerate(hypothesis, start = 1):
            if tok_r == tok_h:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = cur[j - 1] if cur[j - 1] >= prev[j] else prev[j]
        prev = cur
    lcs = prev[n]
    if lcs == 0:
        return 0.0
    prec = lcs / n
    rec = lcs / m
    return (2.0 * prec * rec) / (prec + rec)


def _token_overlap_f1(reference: list, hypothesis: list) -> tuple[float, float]:
    """计算多重集词汇/字重合 F1 与召回率。"""
    if not reference or not hypothesis:
        return 0.0, 0.0
    ref_cnt = Counter(reference)
    hyp_cnt = Counter(hypothesis)
    common = sum(min(ref_cnt[k], hyp_cnt[k]) for k in ref_cnt)
    if common == 0:
        return 0.0, 0.0
    prec = common / len(hypothesis)
    rec = common / len(reference)
    f1 = (2.0 * prec * rec) / (prec + rec)
    return f1, rec


def check_5b_coverage(
    item: dict,
    raw_text: str,
    answer_body: str,
    thinking: bool,
    is_loop: bool = False,
) -> dict:
    """5B 包络句覆盖率打分：思考模式直接调用 causal_qc.evaluate_5b_coverage，非思考模式核对正文有效性与包络词覆盖。"""
    if thinking:
        parsed = causal_qc.inspect_causal_think_format(raw_text = raw_text)
        return causal_qc.evaluate_5b_coverage(prompt_row = item, parsed = parsed)
    body_units = makesense_ts.units(text = answer_body, lang = str(item["lang"]))
    env_units = makesense_ts.units(text = str(item.get("envelope_text") or ""), lang = str(item["lang"]))
    overlap_ratio = 0.0
    if env_units and body_units:
        body_set = set(body_units)
        overlap_ratio = sum(1 for u in env_units if u in body_set) / len(env_units)
    summary_valid = (len(body_units) >= 8) and (not is_loop)
    return {
        "think_covers_envelope": False,
        "think_mentions_bounds": False,
        "body_units": len(body_units),
        "unit_overlap_ratio": round(number = overlap_ratio, ndigits = 3),
        "summary_valid": bool(summary_valid),
        "covered": bool(summary_valid and overlap_ratio >= 0.25),
    }


def _extract_answer_for_mode(raw_text: str, thinking: bool) -> tuple[str, bool]:
    """按模式提取用于打分的正文，并返回思考块是否闭合。"""
    if not thinking:
        return clean_output(text = raw_text), True
    ans, closed = mm_score.strip_think(text = raw_text)
    return (clean_output(text = ans) if closed else ""), bool(closed)


def _external_consistency_judge(
    base_url: str,
    model: str,
    api_key: str | None,
    question: str,
    reference: str,
    prediction: str,
) -> float | None:
    """可选通过用户命令行传入的外部判定接口评估第 4 类回答与级联参照回答的一致性（0.0 或 1.0）。"""
    if not prediction.strip() or not reference.strip():
        return 0.0
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "max_tokens": 16,
        "messages": [
            {
                "role": "system",
                "content": "Judge whether the candidate answer is consistent in core facts with the reference answer. Reply strictly with ONLY 'consistent: yes' or 'consistent: no'.",
            },
            {
                "role": "user",
                "content": f"Question:\n{question}\n\nReference answer:\n{reference}\n\nCandidate answer:\n{prediction}",
            },
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url = url,
        data = json.dumps(obj = payload).encode("utf-8"),
        headers = headers,
        method = "POST",
    )
    try:
        with urllib.request.urlopen(url = req, timeout = 30.0) as resp:
            data = json.loads(s = resp.read().decode("utf-8"))
        txt = str(data["choices"][0]["message"]["content"]).strip().lower()
        if "yes" in txt:
            return 1.0
        if "no" in txt:
            return 0.0
    except Exception:
        return None
    return None


def score_av180_predictions(
    items: list[dict],
    pred_rows: list[dict],
    mode: str,
    judge_fn = None,
) -> dict:
    """按 overall 与三大语种切片汇总 5A (makesense_ts)、5B (check_5b_coverage) 与 Pool 4 指标。"""
    thinking = mode == "think"
    pred_by_id = {row["sample_id"]: row for row in pred_rows}

    bucket_rows: dict[str, list[dict]] = {s: [] for s in EVAL_SLICES}
    for item in items:
        sid = item["sample_id"]
        prow = pred_by_id.get(sid) or {}
        raw_text = str(prow.get("raw_text") or "")
        finish_reason = prow.get("finish_reason")
        is_loop = finish_reason == "loop"
        answer_body, think_closed = _extract_answer_for_mode(raw_text = raw_text, thinking = thinking)
        lang = str(item["lang"])
        sl = slice_of_lang(lang = lang)

        rec = {
            "sample_id": sid,
            "pool": int(item["pool"]),
            "task_group": str(item.get("task_group") or item["pool"]),
            "lang": lang,
            "eval_slice": sl,
            "finish_reason": finish_reason,
            "is_loop": is_loop,
            "think_closed": think_closed,
            "new_tokens": int(prow.get("new_tokens") or 0),
        }
        tg = rec["task_group"]
        if tg == "5A":
            verdict = makesense_ts.judge(
                q = item["q"],
                lang = lang,
                hypothesis = answer_body,
                tau = makesense_ts.BOUNDARY_TOLERANCE,
            )
            rec["5a_outcome"] = verdict["outcome"]
        elif tg == "5B":
            ev5b = check_5b_coverage(
                item = item,
                raw_text = raw_text,
                answer_body = answer_body,
                thinking = thinking,
                is_loop = is_loop,
            )
            rec["5b_covered"] = bool(ev5b["covered"])
            rec["5b_overlap"] = float(ev5b["unit_overlap_ratio"])
        else:
            ref_text = ""
            if isinstance(item.get("cascade_ref"), dict):
                ref_text = str(item["cascade_ref"].get(mode) or "")
            if not ref_text:
                ref_text = str(item.get("cascade_ref_answer") or "")
            ref_units = makesense_ts.units(text = ref_text, lang = lang)
            hyp_units = makesense_ts.units(text = answer_body, lang = lang)
            f1, recall = _token_overlap_f1(reference = ref_units, hypothesis = hyp_units)
            rouge_l = _rouge_l_f1(reference = ref_units, hypothesis = hyp_units)
            valid = (not is_loop) and bool(answer_body.strip()) and (think_closed if thinking else True)
            rec["p4_valid"] = valid
            rec["p4_token_f1"] = f1
            rec["p4_token_recall"] = recall
            rec["p4_rouge_l"] = rouge_l
            if judge_fn is not None:
                rec["p4_judge"] = judge_fn(
                    question = str(item.get("question") or ""),
                    reference = ref_text,
                    prediction = answer_body,
                )

        bucket_rows["overall"].append(rec)
        bucket_rows[sl].append(rec)

    def summarize_slice(rows: list[dict]) -> dict:
        n = len(rows)
        if n == 0:
            return {"n": 0}
        r5a = [r for r in rows if r["task_group"] == "5A"]
        r5b = [r for r in rows if r["task_group"] == "5B"]
        rp4 = [r for r in rows if r["task_group"] not in ("5A", "5B")]
        p4_judge_vals = [r["p4_judge"] for r in rp4 if r.get("p4_judge") is not None]
        return {
            "n": n,
            "think_close_rate": round(number = sum(1 for r in rows if r["think_closed"]) / n, ndigits = 4),
            "loop_count": sum(1 for r in rows if r["is_loop"]),
            "loop_rate": round(number = sum(1 for r in rows if r["is_loop"]) / n, ndigits = 4),
            "p4": {
                "n": len(rp4),
                "valid_rate": round(number = sum(1 for r in rp4 if r["p4_valid"]) / len(rp4), ndigits = 4) if rp4 else 0.0,
                "token_f1": round(number = sum(r["p4_token_f1"] for r in rp4) / len(rp4), ndigits = 4) if rp4 else 0.0,
                "token_recall": round(number = sum(r["p4_token_recall"] for r in rp4) / len(rp4), ndigits = 4) if rp4 else 0.0,
                "rouge_l": round(number = sum(r["p4_rouge_l"] for r in rp4) / len(rp4), ndigits = 4) if rp4 else 0.0,
                "judge_consistency": round(number = sum(p4_judge_vals) / len(p4_judge_vals), ndigits = 4) if p4_judge_vals else None,
            },
            "5A": {
                "n": len(r5a),
                "ok": sum(1 for r in r5a if r["5a_outcome"] == "ok"),
                "leak": sum(1 for r in r5a if r["5a_outcome"] == "leak"),
                "miss": sum(1 for r in r5a if r["5a_outcome"] == "miss"),
                "ok_rate": round(number = sum(1 for r in r5a if r["5a_outcome"] == "ok") / len(r5a), ndigits = 4) if r5a else 0.0,
            },
            "5B": {
                "n": len(r5b),
                "covered": sum(1 for r in r5b if r["5b_covered"]),
                "coverage_rate": round(number = sum(1 for r in r5b if r["5b_covered"]) / len(r5b), ndigits = 4) if r5b else 0.0,
                "unit_overlap_mean": round(number = sum(r["5b_overlap"] for r in r5b) / len(r5b), ndigits = 4) if r5b else 0.0,
            },
        }

    return {sl: summarize_slice(rows = rows) for sl, rows in bucket_rows.items()}


def render_av180_markdown(summaries: dict[str, dict[str, dict]]) -> str:
    """渲染 eval_av_180 模型与切片对比 Markdown 表。"""
    lines = [
        "# #75 多语种 `av` 180 题迁移评测对比",
        "",
        "| 模型 | 模式 | 切片 | 样本数 | 闭环率 | 循环率 | P4 有效率 | P4 ROUGE-L | 5A 命中率 | 5B 覆盖率 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    slice_labels = {
        "overall": "全量 (180)",
        "in_domain_cjk": "域内 CJK (zh/ja/ko)",
        "ood_en": "域外英语 (en)",
        "ood_other": "域外其他语种",
    }
    for label, by_mode in summaries.items():
        for mode, by_slice in by_mode.items():
            for sl in EVAL_SLICES:
                s = by_slice.get(sl) or {}
                if not s.get("n"):
                    continue
                lines.append(
                    f"| {label} | {mode} | {slice_labels[sl]} | {s['n']} "
                    f"| {s['think_close_rate'] * 100:.1f}% | {s['loop_rate'] * 100:.1f}% "
                    f"| {s['p4']['valid_rate'] * 100:.1f}% | {s['p4']['rouge_l'] * 100:.1f}% "
                    f"| {s['5A']['ok_rate'] * 100:.1f}% | {s['5B']['coverage_rate'] * 100:.1f}% |"
                )
    return "\n".join(lines) + "\n"


def _parse_model_specs(specs: list[str]) -> list[tuple[str, Path]]:
    parsed: list[tuple[str, Path]] = []
    for raw in specs:
        for item in raw.split(","):
            item = item.strip()
            if not item:
                continue
            label, sep, ckpt = item.partition("=")
            if not sep:
                raise ValueError(f"模型格式应为 label=checkpoint_dir，实际：{item}")
            parsed.append((label.strip(), Path(ckpt.strip())))
    if not parsed:
        raise ValueError("必须至少传入一个 --model label=checkpoint_dir")
    return parsed


def _run_eval_av180_vllm(
    items: list[dict],
    label: str,
    ckpt_dir: Path,
    mode: str,
    args: argparse.Namespace,
    prompter: mm_local.Prompter,
) -> list[dict]:
    thinking = mode == "think"
    sampling_name = mm_bench.MODE_SAMPLING["av"][mode]
    sampling = mm_bench.SAMPLING[sampling_name]
    stop_ids = stop_ids_of(tokenizer = prompter.tokenizer)
    export_dir = Path(args.tmp_dir) / "eval_export" / label.replace("@", "-")
    job_dir = Path(args.tmp_dir) / "eval_jobs" / f"{label.replace('@', '-')}-{mode}"

    requests = []
    max_prompt = 0
    mounts = set()
    for idx, item in enumerate(items):
        content = item["student_content"]
        prompt_text = prompter.render(content = content, thinking = thinking, system = item.get("system"))
        ids = prompter.ids(text = prompt_text)
        av_part = next(p for p in content if p["type"] == "av")
        if av_part.get("tokens") is None and item.get("av_tokens") is not None:
            av_part = {**av_part, "tokens": int(item["av_tokens"])}
        exp_len = prompter.expected_len(
            ids = ids,
            content = [av_part if p["type"] == "av" else p for p in content],
            audio_timestamp_interval = getattr(args, "audio_timestamp_interval", None),
        )
        max_prompt = max(max_prompt, exp_len + 64)
        for key in ("frames", "audio"):
            if av_part.get("prep") and key in av_part["prep"]:
                mounts.add(Path(av_part["prep"][key]).resolve().parent)
        requests.append({
            "index": idx,
            "sample_id": item["sample_id"],
            "seed": mm_local.request_seed(rid = f"{item['sample_id']}@{mode}"),
            "prompt_token_ids": ids,
            "max_tokens": 81920,
            "av": dict(av_part["prep"]),
        })

    settings = {
        "max_tokens": 81920,
        "stop_token_ids": stop_ids,
        "gpu_memory_utilization": float(args.gpu_memory_utilization),
        "max_model_len": min(262144, max_prompt + 81920 + 32),
        "max_num_seqs": 128,
        "max_num_batched_tokens": 16384,
        "inflight_factor": 1.25,
        "max_inflight": int(args.max_inflight),
        "seed": mm_bench.SEED,
        "log_every": 30.0,
        "limit_mm_per_prompt": {"image": 0, "video": 1, "audio": 0, "av": 1},
        "mm_processor_kwargs": {},
        "skip_mm_profiling": True,
        "return_prompt_ids": False,
        "loop_check_every": int(args.loop_check_every),
        "loop_near_wait": int(args.loop_near_wait),
        **sampling,
    }
    llm_bridge = None
    if args.llm_repeat_detection:
        if not args.llm_base_url or not args.llm_model:
            raise SystemExit("--llm-repeat-detection 必须同时传入 --llm-base-url 与 --llm-model。")
        settings["llm_repeat"] = {"start": int(args.llm_start), "every": int(args.llm_every)}
        llm_bridge = {
            "base_url": args.llm_base_url,
            "model": args.llm_model,
            "api_key": os.environ.get(args.llm_api_key_env) if args.llm_api_key_env else None,
            "reasoning_effort": args.llm_reasoning_effort,
            "workers": int(args.llm_workers),
            **({"prompt_version": args.llm_prompt_version} if args.llm_prompt_version is not None else {}),
        }

    lm_path = ckpt_dir / "language_model.safetensors"
    proj_path = ckpt_dir / "projector.safetensors"
    Path(args.gpu_lock).parent.mkdir(parents = True, exist_ok = True)
    with open(file = args.gpu_lock, mode = "a") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            prepared_export = mm_vllm.prepare_export(
                model_dir = args.model_dir,
                export_dir = export_dir,
                language_model = lm_path if lm_path.is_file() else None,
                projector = proj_path if proj_path.is_file() else None,
                audio_timestamp_interval = getattr(args, "audio_timestamp_interval", None),
                log = print,
            )
            try:
                results, _ = mm_vllm.run_mm_job(
                    model_path = prepared_export,
                    requests = requests,
                    settings = settings,
                    job_dir = job_dir,
                    home = args.docker_home,
                    mounts = sorted(mounts),
                    kind = f"t84-eval-{mode}",
                    label = label,
                    log = print,
                    image = args.image,
                    llm_bridge = llm_bridge,
                    vllm_python = getattr(args, "vllm_python", None),
                )
            finally:
                if not args.keep_export and Path(prepared_export).exists():
                    mm_vllm.remove_export(export_dir = prepared_export, log = print)
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    pred_rows = []
    for idx, item in enumerate(items):
        row = results[idx]
        raw_text = prompter.tokenizer.decode(
            token_ids = row.get("token_ids") or [],
            skip_special_tokens = True,
        )
        pred_rows.append({
            "sample_id": item["sample_id"],
            "mode": mode,
            "raw_text": raw_text,
            "new_tokens": len(row.get("token_ids") or []),
            "finish_reason": row.get("finish_reason"),
            "loop_kind": row.get("loop_kind"),
            "loop_onset": row.get("loop_onset"),
        })
    return pred_rows


def run_eval_av180(args: argparse.Namespace) -> dict:
    """运行 eval_av_180 双模式推理并按三大切片输出对比报告。"""
    items = read_jsonl(path = args.eval_manifest)
    models = _parse_model_specs(specs = args.model)
    modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents = True, exist_ok = True)

    prompter = (
        None
        if args.summary_only
        else mm_local.Prompter(
            model_dir = args.model_dir,
            audio_timestamp_interval = getattr(args, "audio_timestamp_interval", None),
        )
    )
    judge_fn = None
    if args.judge_base_url and args.judge_model:
        api_key = os.environ.get(args.judge_api_key_env) if args.judge_api_key_env else None
        judge_fn = lambda question, reference, prediction: _external_consistency_judge(
            base_url = args.judge_base_url,
            model = args.judge_model,
            api_key = api_key,
            question = question,
            reference = reference,
            prediction = prediction,
        )

    summaries: dict[str, dict[str, dict]] = {}
    for label, ckpt_dir in models:
        summaries[label] = {}
        for mode in modes:
            pred_path = out_dir / label.replace("@", "_") / f"{mode}_predictions.jsonl"
            if args.summary_only or (not args.overwrite and pred_path.is_file()):
                pred_rows = read_jsonl(path = pred_path)
            else:
                pred_rows = _run_eval_av180_vllm(
                    items = items,
                    label = label,
                    ckpt_dir = ckpt_dir,
                    mode = mode,
                    args = args,
                    prompter = prompter,
                )
                write_jsonl(path = pred_path, rows = pred_rows)

            summaries[label][mode] = score_av180_predictions(
                items = items,
                pred_rows = pred_rows,
                mode = mode,
                judge_fn = judge_fn,
            )

    summary_json_path = out_dir / "eval_av180_summary.json"
    summary_md_path = out_dir / "eval_av180_comparison.md"
    mm_media.write_json(path = summary_json_path, data = summaries)
    md_text = render_av180_markdown(summaries = summaries)
    summary_md_path.write_text(data = md_text, encoding = "utf-8")
    print(md_text, flush = True)
    return summaries


def _add_llm_repeat_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--llm-repeat-detection", action = "store_true")
    parser.add_argument("--llm-base-url", default = None)
    parser.add_argument("--llm-api-key-env", default = None)
    parser.add_argument("--llm-model", default = None)
    parser.add_argument("--llm-reasoning-effort", default = None)
    parser.add_argument("--llm-prompt-version", type = int, default = None)
    parser.add_argument("--llm-start", type = int, default = 32768)
    parser.add_argument("--llm-every", type = int, default = 16384)
    parser.add_argument("--llm-workers", type = int, default = 8)


def parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest = "cmd", required = True)

    p_train = sub.add_parser(name = "train-rounds", help = "8 小轮端到端可断点续跑 OPD+DPO 训练驱动")
    p_train.add_argument("--rounds-dir", default = DEFAULT_DATA_DIR / "rounds", type = Path)
    p_train.add_argument("--work-rounds-dir", default = DEFAULT_DATA_DIR / "work_rounds", type = Path)
    p_train.add_argument("--model-dir", default = DEFAULT_MODEL_DIR, type = Path)
    p_train.add_argument("--init-checkpoint", default = DEFAULT_INIT_CKPT, type = Path)
    p_train.add_argument("--output-dir", default = DEFAULT_DATA_DIR / "runs" / "v2b-2b-cpt77-opd84-cjk-av-rkl32-dpo-800", type = Path)
    p_train.add_argument("--archive-run-dir", default = DEFAULT_ARCHIVE_DIR, type = Path)
    p_train.add_argument("--tmp-dir", default = DEFAULT_WORK_DIR / "tmp" / "T84", type = Path)
    p_train.add_argument("--docker-home", default = DEFAULT_WORK_DIR / "tmp" / "T84" / "docker_home", type = Path)
    p_train.add_argument("--gpu-lock", default = DEFAULT_WORK_DIR / "gpu.lock", type = Path)
    p_train.add_argument("--py-train", default = DEFAULT_WORK_DIR / "envs" / "mllm-train" / "bin" / "python", type = Path)
    p_train.add_argument("--image", default = "vllm/vllm-openai:nightly-x86_64")
    p_train.add_argument("--gpu-memory-utilization", default = 0.8, type = float)
    p_train.add_argument("--max-inflight", default = 16, type = int)
    p_train.add_argument("--dry-run", action = "store_true")
    p_train.add_argument("--overwrite", action = "store_true")
    _add_llm_repeat_arguments(parser = p_train)

    p_eval = sub.add_parser(name = "eval-av180", help = "#75 180 题多语种 av 双模式迁移评测")
    p_eval.add_argument("--eval-manifest", default = DEFAULT_DATA_DIR / "eval_av_180.jsonl", type = Path)
    p_eval.add_argument("--model", action = "append", required = True, help = "label=checkpoint_dir（可重复或逗号分隔）")
    p_eval.add_argument("--modes", default = "nothink,think")
    p_eval.add_argument("--model-dir", default = DEFAULT_MODEL_DIR, type = Path)
    p_eval.add_argument("--out-dir", default = DEFAULT_DATA_DIR / "eval_av180", type = Path)
    p_eval.add_argument("--tmp-dir", default = DEFAULT_WORK_DIR / "tmp" / "T84", type = Path)
    p_eval.add_argument("--docker-home", default = DEFAULT_WORK_DIR / "tmp" / "T84" / "docker_home", type = Path)
    p_eval.add_argument("--gpu-lock", default = DEFAULT_WORK_DIR / "gpu.lock", type = Path)
    p_eval.add_argument("--image", default = "vllm/vllm-openai:nightly-x86_64")
    p_eval.add_argument("--gpu-memory-utilization", default = 0.8, type = float)
    p_eval.add_argument("--max-inflight", default = 16, type = int)
    p_eval.add_argument("--loop-check-every", default = 512, type = int)
    p_eval.add_argument("--loop-near-wait", default = 1024, type = int)
    p_eval.add_argument("--keep-export", action = "store_true")
    p_eval.add_argument("--summary-only", action = "store_true")
    p_eval.add_argument("--overwrite", action = "store_true")
    p_eval.add_argument("--audio-timestamp-interval", default = None, type = float)
    p_eval.add_argument("--vllm-python", default = None, type = Path)
    p_eval.add_argument("--judge-base-url", default = None)
    p_eval.add_argument("--judge-model", default = None)
    p_eval.add_argument("--judge-api-key-env", default = None)
    _add_llm_repeat_arguments(parser = p_eval)

    return parser.parse_args(args = argv)


def main(argv: list | None = None) -> int:
    args = parse_args(argv = argv)
    if args.cmd == "train-rounds":
        run_train_rounds(args = args)
    elif args.cmd == "eval-av180":
        run_eval_av180(args = args)
    else:
        raise ValueError(f"未知子命令：{args.cmd}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
