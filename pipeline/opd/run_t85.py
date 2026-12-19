"""任务 #85：1.0s 时间锚点下离线自回放硬标签 CE + 同输入在线 Top-64 OPD + 三路抗循环 DPO 混合小轮训练驱动。

核心特性：
- prepare-rounds：将 3,838 条同输入在线 OPD 提示池按 (modality, thinking) 六桶分层无放回切片为多小轮清单，
  确保每小轮模态与思考模式比例均衡、跨轮次遍历完整一轮后才进入下一轮洗牌；
- train-rounds：按小轮顺序循环执行：
  1. rollout（当前学生检查点在未截断原始策略分布 T=1.0 下采样，三路抗循环重采并提取 DPO 对，DPO 参考分布锚定起点检查点）；
  2. teacher_score（无音频参考模型单次前向计算 Top-64 + 全词表归一化统计）；
  3. train（每步混合在线 OPD rkl64 带尾部桶 + 离线零穿帮 CE ntp + 抗循环 DPO，离线 CE 游标跨小轮连续无放回遍历，
     按 --eval-every 在分层验证集 replay_eval 上评估 ce_eval_loss）；
  4. 清理本小轮已消费的 Top-64 临时二进制分片、同步日志与里程碑检查点到 Google Drive 归档目录（只保留最新一份远端
     trainer_state.pt，保留全部里程碑 language_model.safetensors 与 projector.safetensors），并在达到最小步数后按
     验证集 ce_eval_loss 连续上升判据执行防过拟合早停。

外部重复判定接口的 URL、API Key 环境变量名与模型名仅通过命令行参数透传，仓库内不写任何默认服务商或模型名。
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pipeline.opd import OPD_LOSSES, OPD_LOSS_TO_TOPK
from pipeline.opd.store import read_jsonl, write_jsonl
from pipeline.train.checkpoint import STATE_FILE, checkpoint_name
from pipeline.train.train import EXIT_STOPPED

ARCHIVE_WEIGHT_FILES = ("projector.safetensors", "language_model.safetensors", "projector.json")
LIGHT_SYNC_FILES = ("train_config.json", "train_log.jsonl", "eval_log.jsonl", "progress.json", "summary.json")


def _utc_now_iso() -> str:
    return datetime.now(tz = timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json_atomic(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    tmp = path.with_name(name = path.name + ".tmp")
    tmp.write_text(
        data = json.dumps(obj = data, ensure_ascii = False, indent = 2) + "\n",
        encoding = "utf-8",
    )
    tmp.replace(target = path)


def _copy_file_verified(src: Path, dst: Path) -> int:
    dst.parent.mkdir(parents = True, exist_ok = True)
    tmp = dst.parent / f".{dst.name}.tmp"
    shutil.copy2(src = src, dst = tmp)
    tmp.replace(target = dst)
    src_size = int(src.stat().st_size)
    dst_size = int(dst.stat().st_size)
    if src_size != dst_size:
        raise RuntimeError(f"文件同步大小不一致：{dst} ({dst_size}) != {src} ({src_size})")
    return dst_size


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


def _run_subprocess_with_lock(
    cmd: list[str],
    gpu_lock: Path | None,
    allowed_codes: tuple[int, ...] = (0,),
    cwd: Path | None = None,
) -> int:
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


def _detect_should_offload(mode: str, threshold_gib: float = 60.0) -> bool:
    if mode == "on":
        return True
    if mode == "off":
        return False
    try:
        import torch

        if torch.cuda.is_available():
            total_gib = torch.cuda.get_device_properties(device = 0).total_memory / (2 ** 30)
            return bool(total_gib < float(threshold_gib))
    except Exception:
        pass
    return True


def _allocate_bucket_quotas(bucket_sizes: dict[str, int], total_target: int) -> dict[str, int]:
    total_pool = sum(bucket_sizes.values())
    if total_pool <= 0 or total_target <= 0:
        return {k: 0 for k in bucket_sizes}
    raw = {k: (bucket_sizes[k] * total_target) / total_pool for k in sorted(bucket_sizes)}
    floored = {k: int(math.floor(raw[k])) for k in raw}
    remainder = int(total_target) - sum(floored.values())
    order = sorted(raw.keys(), key = lambda k: (-(raw[k] - floored[k]), k))
    for idx in range(remainder):
        floored[order[idx % len(order)]] += 1
    return floored


def _build_stratified_epoch_stream(
    buckets: dict[str, list[dict]],
    epoch_idx: int,
    seed: int,
) -> list[dict]:
    """将一整轮各 (modality, thinking) 桶分别洗牌后按比例均匀交错合并，确保任意定长切片比例均衡且整轮 100% 无放回。"""
    bucket_keys = sorted(buckets.keys())
    total_n = sum(len(buckets[k]) for k in bucket_keys)
    shuffled: dict[str, list[dict]] = {}
    for b_idx, bkey in enumerate(bucket_keys):
        items = buckets[bkey]
        rng = np.random.default_rng(seed = [int(seed), b_idx + 1, int(epoch_idx)])
        perm = rng.permutation(len(items)).tolist()
        shuffled[bkey] = [items[i] for i in perm]

    # 按各桶元素的均匀分位点 (k + 0.5) / len(bucket) 排序交错，严格消耗完每桶全部元素
    tagged: list[tuple[float, int, dict]] = []
    for b_idx, bkey in enumerate(bucket_keys):
        seq = shuffled[bkey]
        b_len = len(seq)
        for pos, row in enumerate(seq):
            frac = (pos + 0.5) / float(b_len)
            tagged.append((frac, b_idx, row))
    tagged.sort(key = lambda item: (item[0], item[1]))
    assert len(tagged) == total_n
    return [item[2] for item in tagged]


def prepare_opd_rounds(
    opd_pool_jsonl: Path,
    rounds_dir: Path,
    num_rounds: int,
    prompts_per_round: int,
    seed: int = 85,
    overwrite: bool = False,
) -> dict:
    """按 (modality, thinking) 分层交错无放回循环切片生成 round_01 .. round_NN 清单。"""
    rounds_dir = Path(rounds_dir)
    summary_path = rounds_dir / "rounds_summary.json"
    if summary_path.is_file() and not overwrite:
        existing = json.loads(s = summary_path.read_text(encoding = "utf-8"))
        if (
            int(existing.get("num_rounds", 0)) == int(num_rounds)
            and int(existing.get("prompts_per_round", 0)) == int(prompts_per_round)
        ):
            all_present = all(
                (rounds_dir / f"round_{r:02d}" / "manifest.jsonl").is_file()
                for r in range(1, int(num_rounds) + 1)
            )
            if all_present:
                return existing

    raw_rows = read_jsonl(path = Path(opd_pool_jsonl))
    if not raw_rows:
        raise ValueError(f"OPD 提示池为空：{opd_pool_jsonl}")

    # 按 sample_id 去重（剔除历史拼接可能带入的完全重复条目），保证提示池内 sample_id 100% 唯一
    seen_sids: set[str] = set()
    rows: list[dict] = []
    dropped_dups = 0
    for row in raw_rows:
        sid = str(row.get("sample_id") or "")
        if not sid or sid in seen_sids:
            dropped_dups += 1
            continue
        seen_sids.add(sid)
        rows.append(row)
    if not rows:
        raise ValueError(f"OPD 提示池去重后为空：{opd_pool_jsonl}")

    buckets: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        mod = str(row.get("modality") or "text")
        mode = "think" if bool(row.get("thinking", False)) else "nothink"
        buckets[f"{mod}|{mode}"].append(row)

    bucket_keys = sorted(buckets.keys())
    bucket_sizes = {k: len(buckets[k]) for k in bucket_keys}
    quotas = _allocate_bucket_quotas(
        bucket_sizes = bucket_sizes,
        total_target = int(prompts_per_round),
    )

    stream: list[dict] = []
    cursor = 0
    epoch_idx = 0

    def _draw_slice(count: int) -> list[dict]:
        nonlocal stream, cursor, epoch_idx
        picked: list[dict] = []
        while len(picked) < count:
            if cursor >= len(stream):
                stream = _build_stratified_epoch_stream(
                    buckets = buckets,
                    epoch_idx = epoch_idx,
                    seed = int(seed),
                )
                cursor = 0
                epoch_idx += 1
            take = min(count - len(picked), len(stream) - cursor)
            picked.extend(stream[cursor : cursor + take])
            cursor += take
        return picked

    round_stats: list[dict] = []
    for r_idx in range(1, int(num_rounds) + 1):
        drawn_rows = _draw_slice(count = int(prompts_per_round))
        # 单小轮内确保 sample_id 严格唯一（仅当单轮抽取数超过总池大小时附加轮内序号后缀）
        round_seen: Counter = Counter()
        round_rows: list[dict] = []
        for item in drawn_rows:
            base_sid = str(item["sample_id"])
            round_seen[base_sid] += 1
            if round_seen[base_sid] == 1:
                round_rows.append(item)
            else:
                copied = dict(item)
                copied["sample_id"] = f"{base_sid}__dup{round_seen[base_sid]}"
                round_rows.append(copied)
        round_rng = random.Random(x = int(seed) * 1009 + r_idx)
        round_rng.shuffle(x = round_rows)
        mpath = rounds_dir / f"round_{r_idx:02d}" / "manifest.jsonl"
        write_jsonl(path = mpath, rows = round_rows)
        round_stats.append({
            "round": r_idx,
            "rows": len(round_rows),
            "by_bucket": dict(
                sorted(
                    Counter(
                        f"{r.get('modality')}|{'think' if bool(r.get('thinking', False)) else 'nothink'}"
                        for r in round_rows
                    ).items()
                )
            ),
        })

    summary = {
        "opd_pool": str(opd_pool_jsonl),
        "raw_pool_rows": len(raw_rows),
        "dropped_duplicate_rows": dropped_dups,
        "total_pool_rows": len(rows),
        "num_rounds": int(num_rounds),
        "prompts_per_round": int(prompts_per_round),
        "quotas_per_round": quotas,
        "rounds": round_stats,
        "created_at": _utc_now_iso(),
    }
    _write_json_atomic(path = summary_path, data = summary)
    return summary


def evaluate_early_stop(
    eval_records: list[dict],
    patience: int,
    min_step: int,
    min_delta: float,
) -> dict:
    """根据 eval_log.jsonl 中的 ce_eval_loss 序列判定是否触发防过拟合早停。"""
    valid = [
        r for r in eval_records
        if r.get("ce_eval_loss") is not None and r.get("step") is not None
    ]
    if not valid:
        return {"should_stop": False, "best_step": None, "best_loss": None, "consecutive_rises": 0}

    # 按 step 去重（取最后一次记录）并升序排列
    by_step = {int(r["step"]): r for r in valid}
    ordered = [by_step[s] for s in sorted(by_step)]
    best_rec = min(ordered, key = lambda r: float(r["ce_eval_loss"]))
    best_loss = float(best_rec["ce_eval_loss"])
    best_step = int(best_rec["step"])
    latest_step = int(ordered[-1]["step"])
    latest_loss = float(ordered[-1]["ce_eval_loss"])

    consecutive_rises = 0
    for idx in range(len(ordered) - 1, 0, -1):
        curr_l = float(ordered[idx]["ce_eval_loss"])
        prev_l = float(ordered[idx - 1]["ce_eval_loss"])
        if curr_l > prev_l:
            consecutive_rises += 1
        else:
            break

    should_stop = (
        int(patience) > 0
        and latest_step >= int(min_step)
        and consecutive_rises >= int(patience)
        and (latest_loss - best_loss) >= float(min_delta)
    )
    return {
        "should_stop": bool(should_stop),
        "latest_step": latest_step,
        "latest_loss": latest_loss,
        "best_step": best_step,
        "best_loss": best_loss,
        "consecutive_rises": consecutive_rises,
    }


def _find_latest_resumable_ckpt(run_dir: Path) -> tuple[int, Path] | None:
    if not run_dir.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for sub in run_dir.iterdir():
        if not sub.is_dir() or not sub.name.startswith("checkpoint-"):
            continue
        try:
            step_num = int(sub.name.split("-", 1)[1])
        except (IndexError, ValueError):
            continue
        if (sub / STATE_FILE).is_file() and (sub / "projector.safetensors").is_file():
            candidates.append((step_num, sub))
    if not candidates:
        return None
    candidates.sort(key = lambda pair: pair[0])
    return candidates[-1]


def restore_from_archive_if_needed(output_dir: Path, archive_run_dir: Path | None) -> dict | None:
    """当本地 output_dir 尚无断点（如新开 Colab 会话）而 Drive 归档目录已有 trainer_state.pt 时自动拉回续训。"""
    if archive_run_dir is None or not Path(archive_run_dir).is_dir():
        return None
    if _find_latest_resumable_ckpt(run_dir = output_dir) is not None:
        return None

    remote_found = _find_latest_resumable_ckpt(run_dir = Path(archive_run_dir))
    if remote_found is None:
        return None

    step_num, remote_ckpt = remote_found
    output_dir.mkdir(parents = True, exist_ok = True)
    local_ckpt = output_dir / remote_ckpt.name
    local_ckpt.mkdir(parents = True, exist_ok = True)
    copied_files: dict[str, int] = {}
    for item in sorted(remote_ckpt.iterdir()):
        if item.is_file():
            copied_files[item.name] = _copy_file_verified(
                src = item,
                dst = local_ckpt / item.name,
            )
    (output_dir / "latest").write_text(data = remote_ckpt.name + "\n", encoding = "utf-8")

    for fname in LIGHT_SYNC_FILES:
        rfile = Path(archive_run_dir) / fname
        if rfile.is_file():
            _copy_file_verified(src = rfile, dst = output_dir / fname)

    return {
        "restored_checkpoint": remote_ckpt.name,
        "restored_step": step_num,
        "copied_files": copied_files,
    }


def sync_round_to_archive(
    output_dir: Path,
    archive_run_dir: Path | None,
    step_num: int,
    archive_weights: bool,
    sync_trainer_state: bool,
) -> dict | None:
    """将本小轮日志及可选里程碑权重与单个滚动 trainer_state.pt 原子同步到 Google Drive。"""
    if archive_run_dir is None:
        return None
    archive_root = Path(archive_run_dir)
    archive_root.mkdir(parents = True, exist_ok = True)

    for fname in LIGHT_SYNC_FILES:
        sfile = output_dir / fname
        if sfile.is_file():
            _copy_file_verified(src = sfile, dst = archive_root / fname)

    ckpt_name = checkpoint_name(step = step_num)
    local_ckpt = output_dir / ckpt_name
    synced_sizes: dict[str, int] = {}

    if archive_weights and local_ckpt.is_dir():
        dst_ckpt = archive_root / ckpt_name
        dst_ckpt.mkdir(parents = True, exist_ok = True)
        for wname in ARCHIVE_WEIGHT_FILES:
            wsrc = local_ckpt / wname
            if not wsrc.is_file():
                raise FileNotFoundError(f"里程碑检查点缺少权重文件：{wsrc}")
            synced_sizes[wname] = _copy_file_verified(src = wsrc, dst = dst_ckpt / wname)

    if sync_trainer_state and (local_ckpt / STATE_FILE).is_file():
        dst_ckpt = archive_root / ckpt_name
        dst_ckpt.mkdir(parents = True, exist_ok = True)
        synced_sizes[STATE_FILE] = _copy_file_verified(
            src = local_ckpt / STATE_FILE,
            dst = dst_ckpt / STATE_FILE,
        )
        (archive_root / "latest").write_text(data = ckpt_name + "\n", encoding = "utf-8")
        # 清理 Drive 上旧检查点的 trainer_state.pt，保留全部已归档的 language_model.safetensors 与 projector.safetensors
        for old_sub in sorted(archive_root.glob(pattern = "checkpoint-*")):
            if old_sub.is_dir() and old_sub.name != ckpt_name:
                (old_sub / STATE_FILE).unlink(missing_ok = True)

    return {
        "checkpoint": ckpt_name,
        "archive_dir": str(archive_root),
        "archived_weights": bool(archive_weights),
        "synced_trainer_state": bool(sync_trainer_state),
        "sizes": synced_sizes,
    }


def _round_checkpoint_done(output_dir: Path, target_step: int, max_steps: int, step_stride: int) -> bool:
    ckpt = Path(output_dir) / checkpoint_name(step = target_step)
    if (ckpt / "projector.safetensors").is_file() and (ckpt / "projector.json").is_file():
        if (ckpt / STATE_FILE).is_file():
            return True
        for later_step in range(target_step + step_stride, max_steps + step_stride, step_stride):
            later = Path(output_dir) / checkpoint_name(step = later_step)
            if (later / "projector.json").is_file():
                return True
    return False


def _has_nonempty_dpo_pairs(rollout_dir: Path) -> bool:
    path = Path(rollout_dir) / "dpo_pairs.jsonl"
    if not path.is_file():
        return False
    with open(file = path, mode = "r", encoding = "utf-8") as handle:
        return any(line.strip() for line in handle)


def _teacher_score_complete(rollout_dir: Path, expected_top_k: int) -> bool:
    traj_path = Path(rollout_dir) / "trajectories.jsonl"
    prog_path = Path(rollout_dir) / "teacher" / "progress.jsonl"
    meta_path = Path(rollout_dir) / "teacher" / "meta.json"
    if not (traj_path.is_file() and prog_path.is_file() and meta_path.is_file()):
        return False
    meta = json.loads(s = meta_path.read_text(encoding = "utf-8"))
    if int(meta.get("top_k") or 0) != int(expected_top_k):
        return False
    n_traj = sum(1 for line in traj_path.read_text(encoding = "utf-8").splitlines() if line.strip())
    n_prog = sum(1 for line in prog_path.read_text(encoding = "utf-8").splitlines() if line.strip())
    return n_traj > 0 and n_prog == n_traj


def _cleanup_consumed_rollout_shards(rollout_dir: Path) -> None:
    for sub_name in ("teacher", "raw", "dpo"):
        sub_dir = Path(rollout_dir) / sub_name
        if sub_dir.is_dir():
            shutil.rmtree(path = sub_dir)


def build_t85_round_commands(
    round_idx: int,
    args: argparse.Namespace,
    use_offload_optimizer: bool,
    has_dpo: bool = True,
) -> dict:
    """构造第 round_idx 小轮的 rollout、teacher_score (Top-64) 与双流 train 命令。"""
    py = str(args.py_train)
    stride = int(args.steps_per_round)
    prev_step = (round_idx - 1) * stride
    target_step = min(int(args.max_steps), round_idx * stride)
    manifest = Path(args.rounds_dir) / f"round_{round_idx:02d}" / "manifest.jsonl"
    round_work = Path(args.work_rounds_dir) / f"round_{round_idx:02d}"
    rollout_dir = round_work / "rollout"
    output_dir = Path(args.output_dir)
    init_ckpt = Path(args.init_checkpoint)
    student_ckpt = init_ckpt if round_idx == 1 else (output_dir / checkpoint_name(step = prev_step))

    rollout_cmd = [
        py, "-m", "pipeline.opd.rollout",
        "--manifest", str(manifest),
        "--model-dir", str(args.model_dir),
        "--language-model", str(student_ckpt / "language_model.safetensors"),
        "--projector", str(student_ckpt / "projector.safetensors"),
        "--ref-language-model", str(init_ckpt / "language_model.safetensors"),
        "--ref-projector", str(init_ckpt / "projector.safetensors"),
        "--out-dir", str(rollout_dir),
        "--export-dir", str(Path(args.tmp_dir) / f"export_r{round_idx:02d}"),
        "--job-dir", str(Path(args.tmp_dir) / f"job_r{round_idx:02d}"),
        "--docker-home", str(Path(args.docker_home)),
        "--image", str(args.image),
        "--audio-timestamp-interval", str(args.audio_timestamp_interval),
        "--raw-policy-sampling",
        "--max-tokens", str(args.max_tokens),
        "--max-resamples", str(args.max_resamples),
        "--rollback-tokens", str(args.rollback_tokens),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--max-inflight", str(args.max_inflight),
        *_llm_cli_args(args = args),
    ]
    if args.vllm_python is not None:
        rollout_cmd.extend(["--vllm-python", str(args.vllm_python)])

    req_top_k = int(OPD_LOSS_TO_TOPK.get(args.opd_loss, args.teacher_top_k))
    teacher_cmd = [
        py, "-m", "pipeline.opd.teacher_score",
        "--teacher-model", str(args.model_dir),
        "--opd-dir", str(rollout_dir),
        "--top-k", str(req_top_k),
        "--head-chunk", "4096",
    ]

    dpo_count = int(args.dpo_per_step) if has_dpo else 0
    train_cmd = [
        py, "-m", "pipeline.opd.train",
        "--model-dir", str(args.model_dir),
        *(["--init-checkpoint", str(init_ckpt)] if round_idx == 1 else ["--resume", "--new-round"]),
        "--opd-dir", str(rollout_dir),
        "--opd-loss", str(args.opd_loss),
        "--opd-kl-tail" if args.opd_kl_tail else "--no-opd-kl-tail",
        "--opd-weight", str(args.opd_weight),
        "--opd-batch-size", str(args.opd_batch_size),
        "--ce-dir", str(args.ce_train),
        "--ce-weight", str(args.ce_weight),
        "--ce-batch-size", str(args.ce_batch_size),
        *(
            ["--ce-eval-dir", str(args.ce_eval), "--eval-every", str(args.eval_every)]
            if args.ce_eval is not None and int(args.eval_every) > 0
            else []
        ),
        *(
            [
                "--dpo-dir", str(rollout_dir),
                "--dpo-beta", str(args.dpo_beta),
                "--dpo-weight", str(args.dpo_weight),
                "--dpo-per-step", str(dpo_count),
            ]
            if dpo_count > 0
            else ["--dpo-per-step", "0"]
        ),
        "--audio-timestamp-interval", str(args.audio_timestamp_interval),
        "--output-dir", str(output_dir),
        "--lr", str(args.lr),
        "--language-model-lr", str(args.language_model_lr),
        "--warmup-steps", str(args.warmup_steps),
        "--max-steps", str(args.max_steps),
        "--min-lr-ratio", str(args.min_lr_ratio),
        "--weight-decay", str(args.weight_decay),
        "--max-grad-norm", str(args.max_grad_norm),
        "--language-model-master-weights", "fp32",
        "--language-model-grad-dtype", "fp32",
        "--language-model-rounding", "nearest",
        "--language-model-optimizer-states", "fp32",
        *(["--offload-optimizer"] if use_offload_optimizer else []),
        *(["--gradient-checkpointing"] if args.gradient_checkpointing else []),
        "--save-every", str(stride),
        "--keep-trainer-states", "1",
        "--keep-language-model-every", str(stride),
        "--seed", str(args.seed),
        "--stop-at-step", str(target_step),
    ]

    return {
        "round": round_idx,
        "prev_step": prev_step,
        "target_step": target_step,
        "student_checkpoint": str(student_ckpt),
        "target_checkpoint": str(output_dir / checkpoint_name(step = target_step)),
        "rollout_dir": str(rollout_dir),
        "use_offload_optimizer": bool(use_offload_optimizer),
        "rollout_cmd": rollout_cmd,
        "teacher_cmd": teacher_cmd,
        "train_cmd": train_cmd,
    }


def run_train_rounds(args: argparse.Namespace) -> dict:
    """执行多小轮在线 OPD (Top-64) + 离线 CE + DPO 混合训练、Drive 里程碑同步与验证早停。"""
    stride = int(args.steps_per_round)
    max_steps = int(args.max_steps)
    num_rounds = int(math.ceil(max_steps / stride))
    prompts_per_round = stride * int(args.opd_batch_size)
    use_offload = _detect_should_offload(mode = str(args.offload_mode))

    rounds_summary = prepare_opd_rounds(
        opd_pool_jsonl = Path(args.opd_pool),
        rounds_dir = Path(args.rounds_dir),
        num_rounds = num_rounds,
        prompts_per_round = prompts_per_round,
        seed = int(args.seed),
        overwrite = bool(args.overwrite),
    )

    if args.dry_run:
        plan = {
            "dry_run": True,
            "num_rounds": num_rounds,
            "prompts_per_round": prompts_per_round,
            "use_offload_optimizer": use_offload,
            "rounds_summary": {
                "total_pool_rows": rounds_summary["total_pool_rows"],
                "quotas_per_round": rounds_summary["quotas_per_round"],
            },
            "rounds": [
                build_t85_round_commands(
                    round_idx = r,
                    args = args,
                    use_offload_optimizer = use_offload,
                    has_dpo = True,
                )
                for r in range(1, num_rounds + 1)
            ],
        }
        print(json.dumps(obj = plan, ensure_ascii = False, indent = 2), flush = True)
        return plan

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents = True, exist_ok = True)
    Path(args.work_rounds_dir).mkdir(parents = True, exist_ok = True)
    Path(args.tmp_dir).mkdir(parents = True, exist_ok = True)

    restored = None
    if not args.overwrite:
        restored = restore_from_archive_if_needed(
            output_dir = output_dir,
            archive_run_dir = args.archive_run_dir,
        )
        if restored is not None:
            print(
                f"[t85] 已从归档目录恢复断点：{restored['restored_checkpoint']}（step = {restored['restored_step']}）",
                flush = True,
            )

    status_local = output_dir / "t85_status.json"
    gpu_lock = None if args.no_gpu_lock else Path(args.gpu_lock)
    req_top_k = int(OPD_LOSS_TO_TOPK.get(args.opd_loss, args.teacher_top_k))
    completed_rounds = []
    early_stop_info: dict | None = None

    def _update_status(phase: str, extra: dict | None = None) -> None:
        doc = {
            "phase": phase,
            "updated_at": _utc_now_iso(),
            "use_offload_optimizer": use_offload,
            "completed_rounds": list(completed_rounds),
            **(extra or {}),
        }
        _write_json_atomic(path = status_local, data = doc)
        if args.archive_run_dir is not None:
            _write_json_atomic(path = Path(args.archive_run_dir) / "t85_status.json", data = doc)

    for round_idx in range(1, num_rounds + 1):
        target_step = min(max_steps, round_idx * stride)
        if not args.overwrite and _round_checkpoint_done(
            output_dir = output_dir,
            target_step = target_step,
            max_steps = max_steps,
            step_stride = stride,
        ):
            print(f"[t85 round {round_idx}/{num_rounds}] step {target_step} 已存在，跳过。", flush = True)
            completed_rounds.append(round_idx)
            continue

        base_cmds = build_t85_round_commands(
            round_idx = round_idx,
            args = args,
            use_offload_optimizer = use_offload,
            has_dpo = True,
        )
        rollout_dir = Path(base_cmds["rollout_dir"])
        rollout_done = (rollout_dir / "rollout_summary.json").is_file() and (
            rollout_dir / "trajectories.jsonl"
        ).is_file()

        _update_status(
            phase = f"round_{round_idx:02d}_rollout",
            extra = {"current_round": round_idx, "target_step": target_step},
        )
        if args.overwrite or not rollout_done:
            print(f"[t85 round {round_idx}/{num_rounds}] 1/3 学生在线采样与三路重采...", flush = True)
            _run_subprocess_with_lock(
                cmd = base_cmds["rollout_cmd"],
                gpu_lock = gpu_lock,
                allowed_codes = (0,),
            )

        _update_status(
            phase = f"round_{round_idx:02d}_teacher_top{req_top_k}",
            extra = {"current_round": round_idx, "target_step": target_step},
        )
        if args.overwrite or not _teacher_score_complete(
            rollout_dir = rollout_dir,
            expected_top_k = req_top_k,
        ):
            print(f"[t85 round {round_idx}/{num_rounds}] 2/3 参考教师 Top-{req_top_k} 打分...", flush = True)
            _run_subprocess_with_lock(
                cmd = base_cmds["teacher_cmd"],
                gpu_lock = gpu_lock,
                allowed_codes = (0,),
            )

        has_dpo = _has_nonempty_dpo_pairs(rollout_dir = rollout_dir)
        final_cmds = build_t85_round_commands(
            round_idx = round_idx,
            args = args,
            use_offload_optimizer = use_offload,
            has_dpo = has_dpo,
        )
        _update_status(
            phase = f"round_{round_idx:02d}_train",
            extra = {"current_round": round_idx, "target_step": target_step, "has_dpo": has_dpo},
        )
        print(
            f"[t85 round {round_idx}/{num_rounds}] 3/3 双流训练 -> step {target_step}（has_dpo = {has_dpo}）...",
            flush = True,
        )
        allowed = (0,) if target_step >= max_steps else (0, EXIT_STOPPED)
        _run_subprocess_with_lock(
            cmd = final_cmds["train_cmd"],
            gpu_lock = gpu_lock,
            allowed_codes = allowed,
        )

        # 判断是否需要归档本步完整权重及滚动 trainer_state.pt
        is_milestone = (
            int(args.archive_every) > 0 and target_step % int(args.archive_every) == 0
        ) or (target_step >= max_steps)

        eval_records = read_jsonl(path = output_dir / "eval_log.jsonl")
        es_check = evaluate_early_stop(
            eval_records = eval_records,
            patience = int(args.early_stop_patience),
            min_step = int(args.early_stop_min_step),
            min_delta = float(args.early_stop_min_delta),
        )
        if es_check["should_stop"]:
            is_milestone = True

        sync_report = sync_round_to_archive(
            output_dir = output_dir,
            archive_run_dir = args.archive_run_dir,
            step_num = target_step,
            archive_weights = is_milestone,
            sync_trainer_state = is_milestone,
        )
        if sync_report is not None and is_milestone:
            print(
                f"[t85 round {round_idx}/{num_rounds}] 已归档里程碑 {sync_report['checkpoint']} -> {sync_report['archive_dir']}",
                flush = True,
            )

        # 清理本小轮已消费完的 Top-64 / raw / dpo 大分片，防止 20 小轮撑满本地 SSD
        if not args.keep_rollout_shards:
            _cleanup_consumed_rollout_shards(rollout_dir = rollout_dir)

        completed_rounds.append(round_idx)
        _update_status(
            phase = f"round_{round_idx:02d}_done",
            extra = {"last_step": target_step, "early_stop_check": es_check},
        )

        if es_check["should_stop"]:
            early_stop_info = es_check
            print(
                f"[t85] 触发防过拟合早停：step = {es_check['latest_step']}，"
                f"ce_eval_loss = {es_check['latest_loss']:.6f}（最佳 step = {es_check['best_step']}，"
                f"best_loss = {es_check['best_loss']:.6f}，连续上升 {es_check['consecutive_rises']} 次）",
                flush = True,
            )
            break

    final_eval_records = read_jsonl(path = output_dir / "eval_log.jsonl")
    final_es = evaluate_early_stop(
        eval_records = final_eval_records,
        patience = int(args.early_stop_patience),
        min_step = int(args.early_stop_min_step),
        min_delta = float(args.early_stop_min_delta),
    )
    final_report = {
        "completed_rounds": completed_rounds,
        "early_stopped": early_stop_info is not None,
        "eval_summary": final_es,
        "output_dir": str(output_dir),
        "archive_run_dir": str(args.archive_run_dir) if args.archive_run_dir is not None else None,
    }
    _update_status(phase = "finished", extra = final_report)
    print(json.dumps(obj = final_report, ensure_ascii = False, indent = 2), flush = True)
    return final_report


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
    parser = argparse.ArgumentParser(
        description = __doc__,
        formatter_class = argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest = "cmd", required = True)

    p_prep = sub.add_parser(name = "prepare-rounds", help = "按模态与思考模式分层生成 OPD 小轮清单")
    p_prep.add_argument("--opd-pool", required = True, type = Path)
    p_prep.add_argument("--rounds-dir", required = True, type = Path)
    p_prep.add_argument("--num-rounds", required = True, type = int)
    p_prep.add_argument("--prompts-per-round", required = True, type = int)
    p_prep.add_argument("--seed", default = 85, type = int)
    p_prep.add_argument("--overwrite", action = "store_true")

    p_train = sub.add_parser(name = "train-rounds", help = "运行 #85 在线 Top-64 OPD + 离线 CE + DPO 多小轮混合训练")
    p_train.add_argument("--model-dir", required = True, type = Path)
    p_train.add_argument("--init-checkpoint", required = True, type = Path)
    p_train.add_argument("--opd-pool", required = True, type = Path)
    p_train.add_argument("--ce-train", required = True, type = Path)
    p_train.add_argument("--ce-eval", default = None, type = Path)
    p_train.add_argument("--rounds-dir", required = True, type = Path)
    p_train.add_argument("--work-rounds-dir", required = True, type = Path)
    p_train.add_argument("--output-dir", required = True, type = Path)
    p_train.add_argument("--archive-run-dir", default = None, type = Path)
    p_train.add_argument("--tmp-dir", required = True, type = Path)
    p_train.add_argument("--docker-home", default = Path("/tmp/t85-vllm-home"), type = Path)
    p_train.add_argument("--gpu-lock", default = Path("/tmp/t85-gpu.lock"), type = Path)
    p_train.add_argument("--no-gpu-lock", action = "store_true")
    p_train.add_argument("--py-train", default = Path(sys.executable), type = Path)
    p_train.add_argument("--vllm-python", default = None, type = Path)
    p_train.add_argument("--image", default = "vllm/vllm-openai:nightly-x86_64")

    # 显式传入全部实验超参数
    p_train.add_argument("--steps-per-round", required = True, type = int)
    p_train.add_argument("--max-steps", required = True, type = int)
    p_train.add_argument("--opd-batch-size", required = True, type = int)
    p_train.add_argument("--ce-batch-size", required = True, type = int)
    p_train.add_argument("--dpo-per-step", required = True, type = int)
    p_train.add_argument("--opd-loss", choices = OPD_LOSSES, required = True)
    p_train.add_argument("--teacher-top-k", default = 64, type = int)
    p_train.add_argument("--opd-kl-tail", action = argparse.BooleanOptionalAction, default = True)
    p_train.add_argument("--opd-weight", default = 1.0, type = float)
    p_train.add_argument("--ce-weight", default = 1.0, type = float)
    p_train.add_argument("--dpo-beta", default = 0.1, type = float)
    p_train.add_argument("--dpo-weight", default = 0.2, type = float)
    p_train.add_argument("--lr", required = True, type = float)
    p_train.add_argument("--language-model-lr", required = True, type = float)
    p_train.add_argument("--warmup-steps", required = True, type = int)
    p_train.add_argument("--min-lr-ratio", default = 0.1, type = float)
    p_train.add_argument("--weight-decay", default = 0.0, type = float)
    p_train.add_argument("--max-grad-norm", default = 1.0, type = float)
    p_train.add_argument("--audio-timestamp-interval", required = True, type = float)
    p_train.add_argument("--max-tokens", default = 81920, type = int)
    p_train.add_argument("--max-resamples", default = 2, type = int)
    p_train.add_argument("--rollback-tokens", default = 32, type = int)
    p_train.add_argument("--eval-every", default = 300, type = int)
    p_train.add_argument("--archive-every", default = 300, type = int)
    p_train.add_argument("--early-stop-patience", default = 2, type = int)
    p_train.add_argument("--early-stop-min-step", default = 1500, type = int)
    p_train.add_argument("--early-stop-min-delta", default = 0.005, type = float)
    p_train.add_argument("--offload-mode", choices = ("auto", "on", "off"), default = "auto")
    p_train.add_argument("--gradient-checkpointing", action = argparse.BooleanOptionalAction, default = True)
    p_train.add_argument("--gpu-memory-utilization", default = 0.85, type = float)
    p_train.add_argument("--max-inflight", default = 32, type = int)
    p_train.add_argument("--seed", default = 85, type = int)
    p_train.add_argument("--keep-rollout-shards", action = "store_true")
    p_train.add_argument("--dry-run", action = "store_true")
    p_train.add_argument("--overwrite", action = "store_true")
    _add_llm_repeat_arguments(parser = p_train)

    return parser.parse_args(args = argv)


def main(argv: list | None = None) -> int:
    args = parse_args(argv = argv)
    if args.cmd == "prepare-rounds":
        summary = prepare_opd_rounds(
            opd_pool_jsonl = args.opd_pool,
            rounds_dir = args.rounds_dir,
            num_rounds = int(args.num_rounds),
            prompts_per_round = int(args.prompts_per_round),
            seed = int(args.seed),
            overwrite = bool(args.overwrite),
        )
        print(json.dumps(obj = summary, ensure_ascii = False, indent = 2), flush = True)
        return 0
    if args.cmd == "train-rounds":
        run_train_rounds(args = args)
        return 0
    raise SystemExit(f"未知子命令：{args.cmd}")


if __name__ == "__main__":
    sys.exit(main())
