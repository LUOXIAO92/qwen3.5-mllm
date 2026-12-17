"""任务 #88：1.0 秒音频时间锚点下纯音频特权教师自回放、严格穿帮过滤与硬标签 CE 端到端编排器。

串联五步：
1. prepare-prompts：复用 #84 纯音频题池（可选剔除脏样本、注入额外纯音频题、补加 5A nothink 与 v2b cpt 续写锚点）并构造 clean_v3/clean_v2/v2 教师提示；
2. sample-teacher：GPU 锁保护下用原始 Qwen3.5-2B（无音频）采样 K 份候选；
3. filter-replay：四道闸门筛选（循环/闭合、三层穿帮过滤 + 两级原话豁免、外部验证器、首条过关入选），产出零 teacher logits 的 rollout.jsonl；
4. train：调用 pipeline.opd.train（--opd-loss ntp --dpo-per-step 0 --dpo-weight 0.0 --audio-timestamp-interval <间隔>）执行硬标签 CE 训练；
5. eval：生成双模式 makesense_ts、FLEURS 18 语种、Speech-IFEval 双模式及可选 MMAU/音频扩展/sysprompt 的评测计划与完整命令行。

所有重要实验参数均通过显式 CLI 参数传入，支持纯 CPU --dry-run 打印完整 JSON 执行计划与命令行而不启动外部进程。
外部重复判定接口的 URL、API Key 环境变量名与模型名仅通过命令行透传，仓库内不写任何默认服务商或模型名。
"""

from __future__ import annotations

import argparse
import fcntl
import json
import subprocess
import sys
from pathlib import Path

from pipeline.opd import selfplay
from pipeline.opd.selfplay.prepare_t88 import DEFAULT_GPU_LOCK, TEACHER_PROMPT_STYLES_T88
from pipeline.train.checkpoint import checkpoint_name

DEFAULT_RUN_NAME = "sft88-audio-ce-1s"
DEFAULT_FLEURS_DIR = Path("/home/luoxiao/workspace/qwen3.5-asr-work/data/T02")
OPTIONAL_EVAL_SUITES = ("mmau", "airbench", "sysprompt")


def _run_subprocess(
    cmd: list[str],
    gpu_lock: Path | None = None,
    cwd: Path | None = None,
) -> int:
    """运行子进程（可选在 gpu.lock 排他锁下执行）并校验返回码为 0。"""
    if gpu_lock is None:
        res = subprocess.run(args = cmd, cwd = cwd, check = False)
        if res.returncode != 0:
            raise RuntimeError(f"子进程失败（退出码 {res.returncode}）：{' '.join(cmd)}")
        return res.returncode

    gpu_lock.parent.mkdir(parents = True, exist_ok = True)
    with open(file = gpu_lock, mode = "a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            res = subprocess.run(args = cmd, cwd = cwd, check = False)
            if res.returncode != 0:
                raise RuntimeError(f"子进程失败（退出码 {res.returncode}）：{' '.join(cmd)}")
            return res.returncode
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _llm_cli_args(args: argparse.Namespace) -> list[str]:
    """透传可选外部重复判定 CLI 参数，绝不注入任何默认地址或模型名。"""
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


def _parse_optional_suites(spec: str) -> list[str]:
    suites = [tok.strip().lower() for tok in str(spec or "").split(",") if tok.strip()]
    unknown = [tok for tok in suites if tok not in OPTIONAL_EVAL_SUITES]
    if unknown:
        raise SystemExit(f"--eval-optional 包含未知项：{unknown}，可选 {OPTIONAL_EVAL_SUITES}")
    return suites


def build_t88_plan(args: argparse.Namespace) -> dict:
    """根据显式 CLI 参数构造 #88 五步完整执行计划与每一步命令行列表（纯 CPU，无副作用）。"""
    work_dir = Path(args.work_dir)
    output_dir = Path(args.output_dir)
    tmp_dir = Path(args.tmp_dir) if args.tmp_dir is not None else (work_dir / "tmp")
    docker_home = Path(args.docker_home) if args.docker_home is not None else (work_dir / "vllm-home")
    prompts_dir = work_dir / "prompts"
    candidates_dir = work_dir / "candidates"
    replay_dir = work_dir / "replay"
    eval_out_root = Path(args.eval_out_root) if args.eval_out_root is not None else (work_dir / "eval")
    eval_runs_root = Path(args.eval_runs_root) if args.eval_runs_root is not None else output_dir.parent
    eval_step = int(args.eval_step) if args.eval_step is not None else int(args.max_steps)
    eval_label = f"{args.run_name}@{eval_step}"
    ckpt_dir = output_dir / checkpoint_name(step = eval_step)
    py_train = str(args.py_train)
    py_eval = str(args.py_eval)

    # 1. prepare-prompts
    prepare_cmd = [
        py_train, "-m", "pipeline.opd.selfplay.prepare_t88", "prepare-prompts",
        "--reuse-t84-rounds", str(args.reuse_t84_rounds),
        "--out-dir", str(prompts_dir),
        "--teacher-prompt-style", str(args.teacher_prompt_style),
        "--seed-5ab-think" if args.seed_5ab_think else "--no-seed-5ab-think",
        "--model-dir", str(args.model_dir),
        "--seed", str(args.seed),
    ]
    if args.add_5a_nothink:
        prepare_cmd.append("--add-5a-nothink")
    if args.rounds:
        prepare_cmd.extend(["--rounds", str(args.rounds)])
    if getattr(args, "exclude_sample_ids", None) is not None:
        prepare_cmd.extend(["--exclude-sample-ids", str(args.exclude_sample_ids)])
    if getattr(args, "extra_audio_manifest", None) is not None:
        prepare_cmd.extend(["--extra-audio-manifest", str(args.extra_audio_manifest)])
    if args.cpt_manifest is not None and int(args.cpt_count) > 0:
        prepare_cmd.extend([
            "--cpt-manifest", str(args.cpt_manifest),
            "--cpt-count", str(args.cpt_count),
            "--cpt-target", str(args.cpt_target),
        ])
        if args.cpt_audio_root is not None:
            prepare_cmd.extend(["--cpt-audio-root", str(args.cpt_audio_root)])
        if args.v2b_shard_dir is not None:
            prepare_cmd.extend(["--v2b-shard-dir", str(args.v2b_shard_dir)])

    # 2. sample-teacher
    sample_cmd = [
        py_train, "-m", "pipeline.opd.selfplay.prepare_t88", "sample-teacher",
        "--prompts", str(prompts_dir / "prompts.jsonl"),
        "--out-dir", str(candidates_dir),
        "--model-dir", str(args.model_dir),
        "--export-dir", str(tmp_dir / "teacher_export"),
        "--job-dir", str(tmp_dir / "teacher_job"),
        "--docker-home", str(docker_home),
        "--image", str(args.image),
        "--candidates-per-prompt", str(args.candidates_per_prompt),
        "--temperature", str(args.temperature),
        "--top-p", str(args.top_p),
        "--top-k", str(args.top_k),
        "--min-p", str(args.min_p),
        "--presence-penalty", str(args.presence_penalty),
        "--repetition-penalty", str(args.repetition_penalty),
        "--max-tokens", str(args.max_tokens),
        "--seed", str(args.seed),
        "--loop-check-every", str(args.loop_check_every),
        "--loop-near-wait", str(args.loop_near_wait),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--max-inflight", str(args.max_inflight),
        *_llm_cli_args(args = args),
    ]
    if args.nothink_temperature is not None:
        sample_cmd.extend(["--nothink-temperature", str(args.nothink_temperature)])
    if args.nothink_top_p is not None:
        sample_cmd.extend(["--nothink-top-p", str(args.nothink_top_p)])
    if args.nothink_presence_penalty is not None:
        sample_cmd.extend(["--nothink-presence-penalty", str(args.nothink_presence_penalty)])
    if args.vllm_python is not None:
        sample_cmd.extend(["--vllm-python", str(args.vllm_python)])
    if args.no_gpu_lock:
        sample_cmd.append("--no-gpu-lock")
    elif args.gpu_lock is not None:
        sample_cmd.extend(["--gpu-lock", str(args.gpu_lock)])
    if args.overwrite:
        sample_cmd.append("--overwrite")

    # 3. filter-replay
    filter_cmd = [
        py_train, "-m", "pipeline.opd.selfplay.prepare_t88", "filter-replay",
        "--prompts", str(prompts_dir / "prompts.jsonl"),
        "--candidates", str(candidates_dir / "teacher_candidates.jsonl"),
        "--out-dir", str(replay_dir),
        "--reject-meta-in-think" if args.reject_meta_in_think else "--allow-meta-in-think",
        "--tau", str(args.tau),
    ]
    if args.allow_visual_subtitles:
        filter_cmd.append("--allow-visual-subtitles")

    # 4. train (纯硬标签 CE，零 teacher logits，零 DPO，启用 audio_timestamp_interval)
    train_cmd = [
        py_train, "-m", "pipeline.opd.train",
        "--model-dir", str(args.model_dir),
        "--init-checkpoint", str(args.init_checkpoint),
        "--opd-dir", str(replay_dir),
        "--opd-loss", "ntp",
        "--opd-weight", "1.0",
        "--opd-batch-size", str(args.batch_size),
        "--dpo-per-step", "0",
        "--dpo-weight", "0.0",
        "--audio-timestamp-interval", str(args.audio_timestamp_interval),
        "--output-dir", str(output_dir),
        "--lr", str(args.lr),
        "--language-model-lr", str(args.language_model_lr),
        "--min-lr-ratio", str(args.min_lr_ratio),
        "--warmup-steps", str(args.warmup_steps),
        "--max-steps", str(args.max_steps),
        "--weight-decay", str(args.weight_decay),
        "--max-grad-norm", str(args.max_grad_norm),
        "--save-every", str(args.save_every),
        "--keep-language-model-every", str(args.keep_language_model_every),
        "--seed", str(args.seed),
        "--device", str(args.device),
        "--language-model-master-weights", str(args.language_model_master_weights),
        "--language-model-grad-dtype", str(args.language_model_grad_dtype),
        "--language-model-rounding", str(args.language_model_rounding),
        "--language-model-optimizer-states", str(args.language_model_optimizer_states),
    ]
    if args.offload_optimizer:
        train_cmd.append("--offload-optimizer")
    if args.gradient_checkpointing:
        train_cmd.append("--gradient-checkpointing")
    if args.device == "cpu":
        train_cmd.extend(["--audio-attention", "sdpa"])

    # 5. eval commands (makesense_ts 双模式、FLEURS 18 语种、Speech-IFEval 双模式、可选 MMAU / AIR-Bench / sysprompt)
    eval_plan_path = Path(args.eval_plan_out) if args.eval_plan_out is not None else (eval_out_root / "mm_plan_t88.json")
    mm_benches = ["makesense_ts", "speech_ifeval"]
    optional_suites = _parse_optional_suites(spec = args.eval_optional)
    if "mmau" in optional_suites:
        mm_benches.append("mmau")
    if "airbench" in optional_suites:
        for bench in ("mmar", "mmsu"):
            if bench not in mm_benches:
                mm_benches.append(bench)

    mm_plan_obj = {eval_label: {bench: ["nothink", "think"] for bench in mm_benches}}
    use_skip_prepare = (
        bool(args.eval_skip_prepare)
        if args.eval_skip_prepare is not None
        else (args.prep_root is not None)
    )

    def _mm_cmd(benches: list[str], out_subdir: str) -> list[str]:
        cmd = [
            py_eval, "-m", "pipeline.eval.mm_local",
            "--plan", str(eval_plan_path),
            "--models", eval_label,
            "--benches", ",".join(benches),
            "--modes", "nothink,think",
            "--model-dir", str(args.model_dir),
            "--runs-root", str(eval_runs_root),
            "--out-root", str(eval_out_root / out_subdir),
            "--audio-timestamp-interval", str(args.audio_timestamp_interval),
        ]
        if args.prep_root is not None:
            cmd.extend(["--prep-root", str(args.prep_root)])
        if use_skip_prepare:
            cmd.append("--skip-prepare")
        if args.vllm_python is not None:
            mm_lock = work_dir / "gpu.lock" if (args.no_gpu_lock or args.gpu_lock == DEFAULT_GPU_LOCK) else args.gpu_lock
            cmd.extend([
                "--vllm-python", str(args.vllm_python),
                "--tmp-root", str(tmp_dir / "mm_tmp"),
                "--job-root", str(tmp_dir / "mm_jobs"),
                "--gpu-lock", str(mm_lock),
            ])
        if args.py_ifeval is not None:
            cmd.extend(["--py-ifeval", str(args.py_ifeval)])
        return cmd

    eval_commands: dict[str, list[str]] = {
        "makesense_ts": _mm_cmd(benches = ["makesense_ts"], out_subdir = "mm"),
        "speech_ifeval": _mm_cmd(benches = ["speech_ifeval"], out_subdir = "mm"),
        "fleurs_18": [
            py_eval, "-m", "pipeline.eval.run_eval",
            "--model-dir", str(args.model_dir),
            "--projector", str(ckpt_dir / "projector.safetensors"),
            "--language-model", str(ckpt_dir / "language_model.safetensors"),
            "--manifest-dir", str(args.fleurs_dir),
            "--output-dir", str(eval_out_root / "fleurs"),
            "--prompt-format", "cpt",
            "--audio-timestamp-interval", str(args.audio_timestamp_interval),
            "--batch-size", str(args.fleurs_batch_size),
            "--engine", "hf",
        ],
    }
    if "mmau" in optional_suites:
        eval_commands["mmau"] = _mm_cmd(benches = ["mmau"], out_subdir = "mm")
    if "airbench" in optional_suites:
        eval_commands["airbench_audio_suites"] = _mm_cmd(benches = ["mmar", "mmsu"], out_subdir = "mm")
    if "sysprompt" in optional_suites:
        eval_commands["sysprompt"] = [
            py_eval, "-m", "pipeline.eval.sysprompt_local",
            "--model-dir", str(args.model_dir),
            "--runs-root", str(eval_runs_root),
            "--runs", eval_label,
            "--no-ref",
            "--out-dir", str(eval_out_root / "sysprompt"),
        ]

    return {
        "dry_run": bool(args.dry_run),
        "run_name": args.run_name,
        "eval_label": eval_label,
        "target_checkpoint": str(ckpt_dir),
        "paths": {
            "work_dir": str(work_dir),
            "prompts_dir": str(prompts_dir),
            "candidates_dir": str(candidates_dir),
            "replay_dir": str(replay_dir),
            "output_dir": str(output_dir),
            "eval_out_root": str(eval_out_root),
            "eval_plan_path": str(eval_plan_path),
            "prep_root": str(args.prep_root) if args.prep_root is not None else None,
        },
        "parameters": {
            "model_dir": str(args.model_dir),
            "init_checkpoint": str(args.init_checkpoint),
            "reuse_t84_rounds": str(args.reuse_t84_rounds),
            "teacher_prompt_style": args.teacher_prompt_style,
            "add_5a_nothink": bool(args.add_5a_nothink),
            "seed_5ab_think": bool(args.seed_5ab_think),
            "exclude_sample_ids": str(args.exclude_sample_ids) if getattr(args, "exclude_sample_ids", None) is not None else None,
            "extra_audio_manifest": str(args.extra_audio_manifest) if getattr(args, "extra_audio_manifest", None) is not None else None,
            "cpt_manifest": str(args.cpt_manifest) if args.cpt_manifest is not None else None,
            "cpt_count": int(args.cpt_count),
            "cpt_target": args.cpt_target,
            "candidates_per_prompt": int(args.candidates_per_prompt),
            "sampling": {
                "temperature": float(args.temperature),
                "top_p": float(args.top_p),
                "top_k": int(args.top_k),
                "min_p": float(args.min_p),
                "presence_penalty": float(args.presence_penalty),
                "repetition_penalty": float(args.repetition_penalty),
                "nothink_temperature": args.nothink_temperature,
                "nothink_top_p": args.nothink_top_p,
                "nothink_presence_penalty": args.nothink_presence_penalty,
                "max_tokens": int(args.max_tokens),
                "loop_check_every": int(args.loop_check_every),
                "loop_near_wait": int(args.loop_near_wait),
            },
            "filter": {
                "reject_meta_in_think": bool(args.reject_meta_in_think),
                "allow_visual_subtitles": bool(args.allow_visual_subtitles),
                "tau": float(args.tau),
            },
            "train": {
                "opd_loss": "ntp",
                "dpo_per_step": 0,
                "dpo_weight": 0.0,
                "lr": float(args.lr),
                "language_model_lr": float(args.language_model_lr),
                "min_lr_ratio": float(args.min_lr_ratio),
                "warmup_steps": int(args.warmup_steps),
                "max_steps": int(args.max_steps),
                "batch_size": int(args.batch_size),
                "save_every": int(args.save_every),
                "keep_language_model_every": int(args.keep_language_model_every),
                "weight_decay": float(args.weight_decay),
                "max_grad_norm": float(args.max_grad_norm),
                "audio_timestamp_interval": float(args.audio_timestamp_interval),
                "offload_optimizer": bool(args.offload_optimizer),
                "gradient_checkpointing": bool(args.gradient_checkpointing),
                "seed": int(args.seed),
                "device": args.device,
            },
            "vllm_python": str(args.vllm_python) if args.vllm_python is not None else None,
            "py_ifeval": str(args.py_ifeval) if args.py_ifeval is not None else None,
            "fleurs_batch_size": int(args.fleurs_batch_size),
            "eval_optional": optional_suites,
        },
        "eval_plan": mm_plan_obj,
        "stages": {
            "1_prepare_prompts": prepare_cmd,
            "2_sample_teacher": sample_cmd,
            "3_filter_replay": filter_cmd,
            "4_train_ce": train_cmd,
            "5_eval_commands": eval_commands,
        },
    }


def run_pipeline(args: argparse.Namespace) -> dict:
    """按五步顺序执行 #88 流水线（--dry-run 模式下纯 CPU 输出完整 JSON 计划并退出）。"""
    plan = build_t88_plan(args = args)
    if args.dry_run:
        print(json.dumps(obj = plan, ensure_ascii = False, indent = 2), flush = True)
        return plan

    paths = plan["paths"]
    for key in ("work_dir", "prompts_dir", "candidates_dir", "replay_dir", "output_dir", "eval_out_root"):
        Path(paths[key]).mkdir(parents = True, exist_ok = True)

    gpu_lock = None if args.no_gpu_lock else args.gpu_lock
    stages = plan["stages"]

    # 1. prepare-prompts (CPU)
    prompts_file = Path(paths["prompts_dir"]) / "prompts.jsonl"
    if args.overwrite or not prompts_file.is_file():
        _run_subprocess(cmd = stages["1_prepare_prompts"], gpu_lock = None)

    # 2. sample-teacher (内部自带 gpu_lock)
    cand_file = Path(paths["candidates_dir"]) / "teacher_candidates.jsonl"
    if args.overwrite or not cand_file.is_file():
        _run_subprocess(cmd = stages["2_sample_teacher"], gpu_lock = None)

    # 3. filter-replay (CPU)
    rollout_file = Path(paths["replay_dir"]) / "rollout.jsonl"
    if args.overwrite or not rollout_file.is_file():
        _run_subprocess(cmd = stages["3_filter_replay"], gpu_lock = None)

    # 4. train (GPU 锁保护)
    target_ckpt = Path(plan["target_checkpoint"])
    if args.overwrite or not (target_ckpt / "projector.safetensors").is_file():
        _run_subprocess(cmd = stages["4_train_ce"], gpu_lock = gpu_lock)

    # 5. 写出评测计划与评测命令清单（可选立即执行）
    eval_plan_path = Path(paths["eval_plan_path"])
    eval_plan_path.parent.mkdir(parents = True, exist_ok = True)
    eval_plan_path.write_text(
        data = json.dumps(obj = plan["eval_plan"], ensure_ascii = False, indent = 2) + "\n",
        encoding = "utf-8",
    )
    eval_cmds_path = Path(paths["eval_out_root"]) / "eval_commands.json"
    eval_cmds_path.write_text(
        data = json.dumps(obj = stages["5_eval_commands"], ensure_ascii = False, indent = 2) + "\n",
        encoding = "utf-8",
    )
    if args.run_eval:
        for _, cmd in stages["5_eval_commands"].items():
            _run_subprocess(cmd = cmd, gpu_lock = None)

    return plan


def parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description = __doc__,
        formatter_class = argparse.RawDescriptionHelpFormatter,
    )
    # 路径与标识
    parser.add_argument("--run-name", default = DEFAULT_RUN_NAME, help = "运行短名（用于评测标签 <run-name>@<step>）")
    parser.add_argument(
        "--model-dir",
        required = True,
        type = Path,
        help = "阶段 1 融合模型目录",
    )
    parser.add_argument(
        "--init-checkpoint",
        required = True,
        type = Path,
        help = "学生起点检查点目录（如 #80 checkpoint-0317483）",
    )
    parser.add_argument(
        "--reuse-t84-rounds",
        required = True,
        type = Path,
        help = "复用的 T84 rounds 目录或单份清单",
    )
    parser.add_argument(
        "--work-dir",
        required = True,
        type = Path,
        help = "流水线中间产出目录",
    )
    parser.add_argument(
        "--output-dir",
        required = True,
        type = Path,
        help = "硬标签 CE 检查点输出目录",
    )
    parser.add_argument("--tmp-dir", default = None, type = Path)
    parser.add_argument("--docker-home", default = None, type = Path)
    parser.add_argument("--image", default = "vllm/vllm-openai:nightly-x86_64")
    parser.add_argument(
        "--vllm-python",
        default = None,
        type = Path,
        help = "在无 Docker 的环境（如 Colab GPU）上用本地 vLLM 虚拟环境 Python 直跑 mm_vllm_worker，自动透传给 sample-teacher 与 mm_local",
    )
    parser.add_argument("--gpu-lock", default = DEFAULT_GPU_LOCK, type = Path)
    parser.add_argument("--no-gpu-lock", action = "store_true")
    parser.add_argument("--py-train", default = sys.executable)
    parser.add_argument("--py-eval", default = sys.executable)
    parser.add_argument(
        "--py-ifeval",
        default = None,
        type = Path,
        help = "IFEval / Speech-IFEval 规则打分的 Python 路径（传入时自动透传给 mm_local --py-ifeval）",
    )

    # 题池与提示参数
    parser.add_argument("--teacher-prompt-style", choices = TEACHER_PROMPT_STYLES_T88, default = "clean_v3")
    parser.add_argument("--add-5a-nothink", action = "store_true")
    parser.add_argument("--seed-5ab-think", action = argparse.BooleanOptionalAction, default = True)
    parser.add_argument("--rounds", default = None)
    parser.add_argument("--exclude-sample-ids", default = None, type = Path)
    parser.add_argument("--extra-audio-manifest", default = None, type = Path)
    parser.add_argument("--cpt-manifest", default = None, type = Path)
    parser.add_argument("--cpt-count", type = int, default = 0)
    parser.add_argument("--cpt-target", choices = ("original", "script"), default = "original")
    parser.add_argument("--cpt-audio-root", default = None, type = Path)
    parser.add_argument("--v2b-shard-dir", default = None, type = Path)

    # 教师采样参数（全部显式传入）
    parser.add_argument(
        "--candidates-per-prompt",
        required = True,
        type = int,
        help = "每题独立候选数 K",
    )
    parser.add_argument("--temperature", required = True, type = float)
    parser.add_argument("--top-p", required = True, type = float)
    parser.add_argument("--top-k", required = True, type = int)
    parser.add_argument("--min-p", type = float, default = 0.0)
    parser.add_argument("--presence-penalty", required = True, type = float)
    parser.add_argument("--repetition-penalty", type = float, default = 1.0)
    parser.add_argument("--nothink-temperature", type = float, default = None)
    parser.add_argument("--nothink-top-p", type = float, default = None)
    parser.add_argument("--nothink-presence-penalty", type = float, default = None)
    parser.add_argument("--max-tokens", required = True, type = int)
    parser.add_argument("--loop-check-every", type = int, default = selfplay.LOOP_CHECK_EVERY)
    parser.add_argument("--loop-near-wait", type = int, default = selfplay.LOOP_NEAR_WAIT)
    parser.add_argument("--gpu-memory-utilization", type = float, default = 0.8)
    parser.add_argument("--max-inflight", type = int, default = 16)
    parser.add_argument("--llm-repeat-detection", action = "store_true")
    parser.add_argument("--llm-base-url", default = None)
    parser.add_argument("--llm-api-key-env", default = None)
    parser.add_argument("--llm-model", default = None)
    parser.add_argument("--llm-reasoning-effort", default = None)
    parser.add_argument("--llm-prompt-version", type = int, default = None)
    parser.add_argument("--llm-start", type = int, default = selfplay.LLM_REPEAT_START)
    parser.add_argument("--llm-every", type = int, default = selfplay.LLM_REPEAT_EVERY)
    parser.add_argument("--llm-workers", type = int, default = 8)

    # 过滤参数
    parser.add_argument(
        "--reject-meta-in-think",
        dest = "reject_meta_in_think",
        action = argparse.BooleanOptionalAction,
        default = True,
    )
    parser.add_argument(
        "--allow-meta-in-think",
        dest = "reject_meta_in_think",
        action = "store_false",
    )
    parser.add_argument("--allow-visual-subtitles", action = "store_true")
    parser.add_argument("--tau", type = float, default = 0.15)

    # 训练参数（全部显式传入）
    parser.add_argument(
        "--lr",
        required = True,
        type = float,
        help = "projector 参数组峰值学习率",
    )
    parser.add_argument(
        "--language-model-lr",
        required = True,
        type = float,
        help = "语言模型参数组峰值学习率",
    )
    parser.add_argument("--min-lr-ratio", type = float, default = 0.1)
    parser.add_argument("--warmup-steps", required = True, type = int)
    parser.add_argument("--max-steps", required = True, type = int)
    parser.add_argument("--batch-size", required = True, type = int)
    parser.add_argument("--save-every", required = True, type = int)
    parser.add_argument("--keep-language-model-every", type = int, default = 0)
    parser.add_argument("--weight-decay", type = float, default = 0.0)
    parser.add_argument("--max-grad-norm", type = float, default = 1.0)
    parser.add_argument(
        "--audio-timestamp-interval",
        required = True,
        type = float,
        help = "音频时间锚点间隔（秒），例如 1.0",
    )
    parser.add_argument("--language-model-master-weights", default = "fp32")
    parser.add_argument("--language-model-grad-dtype", default = "fp32")
    parser.add_argument("--language-model-rounding", default = "nearest")
    parser.add_argument("--language-model-optimizer-states", default = "fp32")
    parser.add_argument(
        "--offload-optimizer",
        action = argparse.BooleanOptionalAction,
        default = True,
        help = "是否将优化器状态卸载到主机内存（默认开启；80–96 GB 显存可传 --no-offload-optimizer 关闭提速）",
    )
    parser.add_argument("--gradient-checkpointing", action = argparse.BooleanOptionalAction, default = True)
    parser.add_argument("--seed", type = int, default = selfplay.SEED)
    parser.add_argument("--device", default = "cuda", choices = ("cuda", "cpu"))

    # 评测命令生成参数
    parser.add_argument("--eval-step", type = int, default = None)
    parser.add_argument("--eval-runs-root", default = None, type = Path)
    parser.add_argument("--eval-out-root", default = None, type = Path)
    parser.add_argument(
        "--eval-plan-out",
        default = None,
        type = Path,
        help = "可选评测计划 JSON 输出路径（默认 <eval-out-root>/mm_plan_t88.json）",
    )
    parser.add_argument(
        "--prep-root",
        default = None,
        type = Path,
        help = "可选多模态评测准备目录（传入时自动透传给 mm_local --prep-root）",
    )
    parser.add_argument(
        "--eval-skip-prepare",
        action = argparse.BooleanOptionalAction,
        default = None,
        help = "是否向 mm_local 透传 --skip-prepare（默认：传入 --prep-root 时自动开启）",
    )
    parser.add_argument("--fleurs-dir", default = DEFAULT_FLEURS_DIR, type = Path)
    parser.add_argument(
        "--fleurs-batch-size",
        default = 16,
        type = int,
        help = "FLEURS 18 语种评测批量大小（透传给 run_eval --batch-size，默认 16，大显存可显式传 32/64）",
    )
    parser.add_argument("--eval-optional", default = "", help = "可选逗号分隔附加评测项：mmau,airbench,sysprompt")
    parser.add_argument("--run-eval", action = "store_true", help = "在训练完成后直接依次执行生成的评测命令")

    parser.add_argument("--overwrite", action = "store_true")
    parser.add_argument("--dry-run", action = "store_true", help = "纯 CPU 打印完整 JSON 执行计划与每一步命令行，不启动外部进程")
    return parser.parse_args(args = argv)


def main(argv: list | None = None) -> int:
    args = parse_args(argv = argv)
    run_pipeline(args = args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
