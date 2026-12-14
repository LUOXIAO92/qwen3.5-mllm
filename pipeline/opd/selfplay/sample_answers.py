"""任务 #82：250 题双模式（nothink + think，共 500 条）特权/学生回答抽样驱动（GPU 阶段入口，支持纯 CPU --dry-run）。

严格使用用户确认的原始 Qwen3.5-2B 模型卡参数：
- max_tokens = 81920
- loop_check_every = 512, loop_near_wait = 1024
- 可选启用外部 LLM 重复判定（--llm-repeat-detection，32,768 起每 16,384 判定一次），URL/API Key 环境变量/模型名仅通过命令行传入
- 纯文本思考：1.0 / 0.95 / presence 1.5；纯文本非思考：1.0 / 1.0 / presence 2.0
- 多模态（图/视频/音视频/音频）思考：1.0 / 0.95 / presence 1.5；非思考：0.7 / 0.8 / presence 1.5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from pipeline.eval import mm_local, mm_media, mm_vllm
from pipeline.eval.vllm_generate import RAW_POLICY_SAMPLING
from pipeline.eval.vllm_host import stop_ids_of
from pipeline.opd import selfplay
from pipeline.opd.store import read_jsonl, write_jsonl


def sampling_key_for(item: dict, thinking: bool) -> str:
    """按特权教师输入是否包含视觉模态（image/video）与是否思考，映射到模型卡采样预设键名。"""
    content = item.get("teacher_content") or item.get("student_content") or []
    modalities = {part.get("type") for part in content if part.get("type") != "text"}
    forbidden = modalities & {"audio", "av"}
    if forbidden:
        raise ValueError(f"特权教师输入不允许包含音频或音视频模态：{sorted(forbidden)}")
    has_vision = bool(modalities & {"image", "video"})
    if has_vision:
        return "mm_think" if thinking else "mm_nothink"
    return "text_think" if thinking else "text_nothink"


def build_teacher_view(items: list[dict]) -> list[dict]:
    """构造无音频特权教师视角清单副本，严禁把含 audio/av 的 student_content 送给原始 Qwen3.5-2B。"""
    view = []
    for item in items:
        teacher_content = item["teacher_content"]
        modalities = {part.get("type") for part in teacher_content if part.get("type") != "text"}
        forbidden = modalities & {"audio", "av"}
        if forbidden:
            raise ValueError(f"{item.get('sample_id')} 的 teacher_content 含禁止模态：{sorted(forbidden)}")
        view.append({
            **item,
            "student_content": teacher_content,
            "system": item.get("teacher_system", item.get("system")),
        })
    return view


def build_answer_manifest(questions: list[dict], modes: tuple = ("nothink", "think")) -> list[dict]:
    """把 250 道题目展开为双模式共 500 条待采样清单，并标注每条的采样参数与教师/学生上下文。"""
    rows = []
    for item in questions:
        modality = str(item.get("modality") or "text")
        for mode in modes:
            thinking = mode == "think"
            preset = selfplay.ANSWER_SAMPLING[sampling_key_for(item = item, thinking = thinking)]
            rows.append({
                "sample_id": f"{item['sample_id']}@{mode}",
                "question_id": item["sample_id"],
                "pool": item["pool"],
                "lang": item.get("lang"),
                "mode": mode,
                "thinking": thinking,
                "modality": modality,
                "system": item.get("system"),
                "teacher_system": item.get("teacher_system", item.get("system")),
                "student_content": item["student_content"],
                "teacher_content": item["teacher_content"],
                "sampling": dict(preset),
                "q": item.get("q"),
                "question": item.get("question"),
            })
    return rows


def group_manifest_by_sampling(manifest_rows: list[dict]) -> dict[str, list[dict]]:
    """按 (modality_group, mode) 拆分批次，确保每批在 vLLM 中严格使用对应的模型卡采样超参数。"""
    groups: dict[str, list[dict]] = {}
    for row in manifest_rows:
        key = sampling_key_for(item = row, thinking = bool(row["thinking"]))
        groups.setdefault(key, []).append(row)
    return groups


def parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", required = True, type = Path, help = "generate_questions.py 输出的 questions.jsonl")
    parser.add_argument("--out-dir", required = True, type = Path, help = "输出目录（写出 answers.jsonl 与汇总）")
    parser.add_argument("--model-dir", default = Path("qwen3.5-2b-mllm"), type = Path, help = "原始 Qwen3.5-2B 融合模型目录")
    parser.add_argument("--export-dir", default = None, type = Path)
    parser.add_argument("--job-dir", default = None, type = Path)
    parser.add_argument("--docker-home", default = None, type = Path)
    parser.add_argument("--max-resamples", type = int, default = 2)
    parser.add_argument("--rollback-tokens", type = int, default = 32)
    parser.add_argument("--llm-repeat-detection", action = "store_true")
    parser.add_argument("--llm-base-url", default = None, help = "外部重复判定服务 OpenAI 兼容 URL")
    parser.add_argument("--llm-api-key-env", default = None, help = "外部重复判定 API Key 环境变量名")
    parser.add_argument("--llm-model", default = None, help = "外部重复判定模型名称")
    parser.add_argument("--llm-reasoning-effort", default = None, help = "外部重复判定可选推理强度")
    parser.add_argument("--llm-prompt-version", type = int, default = None)
    parser.add_argument(
        "--raw-policy-sampling",
        action = "store_true",
        help = "覆盖模型卡采样参数，改用原始策略分布（T=1.0, top_p=1.0, top_k=-1, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0）",
    )
    parser.add_argument("--dry-run", action = "store_true", help = "仅在 CPU 上验证 500 条双模式请求展开与采样配置")
    return parser.parse_args(args = argv)


def run_sample_answers(args: argparse.Namespace) -> dict:
    if args.llm_repeat_detection and (not args.llm_base_url or not args.llm_model):
        raise SystemExit("--llm-repeat-detection 必须通过命令行传入 --llm-base-url 与 --llm-model。")

    questions = read_jsonl(path = args.questions)
    manifest = build_answer_manifest(questions = questions)
    groups = group_manifest_by_sampling(manifest_rows = manifest)

    if args.dry_run:
        summary = {
            "dry_run": True,
            "questions": len(questions),
            "requests_total": len(manifest),
            "groups": {key: len(rows) for key, rows in groups.items()},
            "sampling_presets": selfplay.ANSWER_SAMPLING,
            "loop_check_every": selfplay.LOOP_CHECK_EVERY,
            "loop_near_wait": selfplay.LOOP_NEAR_WAIT,
            "llm_repeat_start": selfplay.LLM_REPEAT_START,
            "llm_repeat_every": selfplay.LLM_REPEAT_EVERY,
        }
        args.out_dir.mkdir(parents = True, exist_ok = True)
        mm_media.write_json(path = args.out_dir / "answers_dry_run.json", data = summary)
        print(json.dumps(obj = summary, ensure_ascii = False, indent = 2))
        return summary

    if args.export_dir is None or args.job_dir is None or args.docker_home is None:
        raise SystemExit("非 --dry-run 模式需要传入 --export-dir、--job-dir 与 --docker-home。")

    from pipeline.opd.media import render_messages
    from pipeline.opd.rollout import RolloutStateMachine, collect_mounts, expected_prompt_len, rollout_mm_limits

    prompter = mm_local.Prompter(model_dir = args.model_dir)
    stop_ids = stop_ids_of(tokenizer = prompter.tokenizer)
    export_dir = mm_vllm.prepare_export(
        model_dir = args.model_dir,
        export_dir = args.export_dir,
        language_model = None,
        projector = None,
        log = print,
    )
    llm_bridge = None
    if args.llm_repeat_detection:
        api_key = os.environ.get(args.llm_api_key_env) if args.llm_api_key_env else None
        llm_bridge = {
            "base_url": args.llm_base_url,
            "model": args.llm_model,
            "api_key": api_key,
            "reasoning_effort": args.llm_reasoning_effort,
            "workers": 8,
            **({"prompt_version": args.llm_prompt_version} if args.llm_prompt_version is not None else {}),
        }

    answer_rows = []
    try:
        for group_name, items in groups.items():
            base_preset = selfplay.ANSWER_SAMPLING[group_name]
            preset = (
                {**base_preset, **RAW_POLICY_SAMPLING}
                if getattr(args, "raw_policy_sampling", False)
                else dict(base_preset)
            )
            teacher_items = build_teacher_view(items = items)
            base_prompts = {
                t_item["sample_id"]: prompter.ids(
                    text = render_messages(
                        processor = prompter.processor,
                        content = t_item["student_content"],
                        thinking = bool(t_item["thinking"]),
                        system = t_item.get("system"),
                    )
                )
                for t_item in teacher_items
            }
            sm = RolloutStateMachine(
                items = teacher_items,
                base_prompt_ids = base_prompts,
                max_tokens = preset["max_tokens"],
                max_resamples = args.max_resamples,
                rollback_tokens = args.rollback_tokens,
                seed_base = selfplay.SEED,
                seed_step = 10000,
                temperature = preset["temperature"],
                top_p = preset["top_p"],
            )
            teacher_by_id = {t_item["sample_id"]: t_item for t_item in teacher_items}
            limits = rollout_mm_limits(items = teacher_items)
            mounts = collect_mounts(items = teacher_items)
            round_idx = 0
            while sm.has_pending():
                requests = sm.current_requests()
                max_prompt = max(
                    expected_prompt_len(
                        prompter = prompter,
                        ids = req["prompt_token_ids"],
                        content = teacher_by_id[req["sample_id"]]["student_content"],
                    )
                    for req in requests
                )
                settings = {
                    "max_tokens": preset["max_tokens"],
                    "stop_token_ids": stop_ids,
                    "gpu_memory_utilization": 0.8,
                    "max_model_len": min(262144, max_prompt + preset["max_tokens"] + 32),
                    "max_num_seqs": 128,
                    "max_num_batched_tokens": 16384,
                    "inflight_factor": 1.25,
                    "max_inflight": 16,
                    "seed": selfplay.SEED,
                    "log_every": 30.0,
                    "limit_mm_per_prompt": limits,
                    "mm_processor_kwargs": {"cap_pixels_per_frame": True} if limits["video"] > 0 else {},
                    "skip_mm_profiling": limits["audio"] > 0 or limits["av"] > 0,
                    "return_prompt_ids": False,
                    "loop_check_every": selfplay.LOOP_CHECK_EVERY,
                    "loop_near_wait": selfplay.LOOP_NEAR_WAIT,
                    "temperature": preset["temperature"],
                    "top_p": preset["top_p"],
                    "top_k": preset["top_k"],
                    "min_p": preset["min_p"],
                    "presence_penalty": preset["presence_penalty"],
                    "repetition_penalty": preset["repetition_penalty"],
                }
                if args.llm_repeat_detection:
                    settings["llm_repeat"] = {
                        "start": selfplay.LLM_REPEAT_START,
                        "every": selfplay.LLM_REPEAT_EVERY,
                    }
                results, _ = mm_vllm.run_mm_job(
                    model_path = export_dir,
                    requests = requests,
                    settings = settings,
                    job_dir = args.job_dir / f"ans-{group_name}-r{round_idx}",
                    home = args.docker_home,
                    mounts = mounts,
                    kind = f"ans-{group_name}-r{round_idx}",
                    label = "ref",
                    log = print,
                    llm_bridge = llm_bridge,
                )
                by_sid = {req["sample_id"]: results[req["index"]] for req in requests}
                sm.step(results_by_sample_id = by_sid)
                round_idx += 1

            for item in items:
                sid = item["sample_id"]
                clean = sm.clean.get(sid)
                neg = sm.active_neg.get(sid)
                gen_ids = clean["gen_ids"] if clean else (neg["neg_ids"] if neg else [])
                text = prompter.tokenizer.decode(token_ids = gen_ids, skip_special_tokens = True)
                answer_rows.append({
                    **item,
                    "answer_text": text,
                    "gen_tokens": len(gen_ids),
                    "status": "clean" if clean else "dropped",
                    "attempts": clean["attempts"] if clean else (args.max_resamples + 1),
                    "loop_triggered": neg is not None,
                    "loop_path": neg["path"] if neg else None,
                    "drop_reason": sm.dropped.get(sid),
                })
    finally:
        if Path(export_dir).exists():
            mm_vllm.remove_export(export_dir = export_dir, log = print)

    write_jsonl(path = args.out_dir / "answers.jsonl", rows = answer_rows)
    return {"total": len(answer_rows), "clean": sum(1 for r in answer_rows if r["status"] == "clean")}


def main(argv: list | None = None) -> int:
    args = parse_args(argv = argv)
    run_sample_answers(args = args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
