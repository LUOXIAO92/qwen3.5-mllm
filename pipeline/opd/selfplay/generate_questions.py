"""任务 #82：五类自博弈造题驱动与防穿帮/重复过滤（GPU 阶段入口，支持纯 CPU --dry-run）。

严格使用用户确认的原始 Qwen3.5-2B 模型卡非思考参数（enable_thinking = False, max_tokens = 1024）：
- 纯文本造题：temperature = 1.0, top_p = 1.0, top_k = 20, min_p = 0.0, presence_penalty = 2.0, repetition_penalty = 1.0
- 图/视频造题：temperature = 0.7, top_p = 0.8, top_k = 20, min_p = 0.0, presence_penalty = 1.5, repetition_penalty = 1.0

绝不在音频或视频 token 之间插入 <X.X seconds> 时间标签；词级时间戳一律以纯 JSON 文字附加在文本提示中。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from pipeline.eval import makesense_ts, mm_local, mm_media, mm_vllm
from pipeline.eval.vllm_host import stop_ids_of
from pipeline.opd import selfplay
from pipeline.opd.selfplay import stem_meta
from pipeline.opd.store import read_jsonl, write_jsonl

# 防穿帮关键词/正则：第 4 类音画联合题与回答绝不能暴露“看了转写/字幕/JSON”
TRANSCRIPT_LEAK_PATTERNS = (
    re.compile(pattern = r"根据(?:所给|提供的|上面|上述|这段)?(?:转写|字幕|文本|文字稿|音频转写|记录)"),
    re.compile(pattern = r"(?:转写|字幕|文本|文字稿|时间戳)\s*(?:中|里|显示|提到|记录|给出)"),
    re.compile(pattern = r"according\s+to\s+the\s+(?:provided\s+)?(?:transcript|transcription|subtitle|caption|json|text)", flags = re.IGNORECASE),
    re.compile(pattern = r"\b(?:transcript|transcription|subtitles?|captions?|json)\b", flags = re.IGNORECASE),
    re.compile(pattern = r"(?:字幕|文字起こし|トランスクリプト|대본|자막|транскрипт|субтитр|transcrição|transcripción|trascrizione|transkrip|บทถอดความ|bản chép|نصوص|متن|altyazı)", flags = re.IGNORECASE),
)

IMAGE_META_PROMPTS = {
    "natural": (
        "请仔细观察这张图片，提出一个需要认真看清图像细节、空间关系、物体状态或场景常识才能回答的具体问题。"
        "只输出问题本身，不要写出答案、提示或“问题：”前缀。"
    ),
    "ocr": (
        "请仔细阅读这张图片中的文字、表格、数字或图表内容，提出一个考察精准识字、数据读取或结构理解的具体问题。"
        "只输出问题本身，不要写出答案、提示或“问题：”前缀。"
    ),
    "stem": (
        "请仔细分析这张科学插图、曲线图、几何图形或工程原理图，提出一个结合图中信息与理工学科原理才能求解或解释的问题。"
        "只输出问题本身，不要写出答案、提示或“问题：”前缀。"
    ),
}

VIDEO_SILENT_META_PROMPT = (
    "请仔细观察这段无声视频的画面变化、动作顺序与场景细节，提出一个必须结合视频前后多帧视觉线索才能回答的具体问题。"
    "只输出问题本身，不要写出答案、提示或“问题：”前缀。"
)

AV_JOINT_META_PROMPT = (
    "下面是一段视频画面以及对应时间轴的词级语音内容 JSON。"
    "请结合画面动作/场景与语音内容，设计一个必须同时依赖视觉画面与听觉语音信息才能完整回答的问题。"
    "提问时请直接针对视频里的内容发问，绝对不要提及“转写”“字幕”“文本”“JSON”或“时间戳文件”等字眼。"
    "只输出问题本身，不要写出答案或解释。\n\n"
    "{timestamps_json}"
)

AUDIO_TRANSCRIPT_META_PROMPT = (
    "下面是一段语音的转写文本（语言：{lang}）。请用同一语言为这段语音设计一条自然、具体的听后提问或改写/总结指令。"
    "不要提及“转写”或“文本”，就像听完这段录音后直接向助手提问一样。只输出提问或指令本身。\n\n"
    "{transcript}"
)

TIME_WINDOW_TEMPLATES = {
    "zh": "在 {x:.1f} 秒到 {y:.1f} 秒之间，这段内容说了什么？请原样写出这一段的话。",
    "en": "What is said between {x:.1f} and {y:.1f} seconds? Quote the exact words spoken in that segment.",
    "ja": "{x:.1f}秒から{y:.1f}秒の間で何と話していますか。その区間の言葉をそのまま書き出してください。",
    "ko": "{x:.1f}초부터 {y:.1f}초 사이에 어떤 말이 나오나요? 해당 구간의 말을 그대로 적어 주세요.",
    "de": "Was wird zwischen {x:.1f} und {y:.1f} Sekunden gesagt? Gib den genauen Wortlaut dieses Abschnitts wieder.",
    "fr": "Que dit-on entre {x:.1f} et {y:.1f} secondes ? Reproduis exactement les paroles de ce passage.",
    "ru": "Что говорится в промежутке с {x:.1f} по {y:.1f} секунды? Приведи точные слова из этого фрагмента.",
    "pt": "O que é dito entre {x:.1f} e {y:.1f} segundos? Transcreva exatamente as palavras desse trecho.",
    "es": "¿Qué se dice entre los {x:.1f} y los {y:.1f} segundos? Escribe exactamente las palabras de ese fragmento.",
    "it": "Cosa viene detto tra {x:.1f} e {y:.1f} secondi? Riporta esattamente le parole pronunciate in quel tratto.",
}


def has_transcript_leak(text: str) -> bool:
    """检查题目或回答中是否出现引用转写/字幕/JSON 的穿帮表达。"""
    content = str(text or "")
    return any(pattern.search(string = content) is not None for pattern in TRANSCRIPT_LEAK_PATTERNS)


def format_time_window_question(lang: str, start_s: float, end_s: float) -> str:
    """按语言格式化第 5 类时间段定位题干（起止时间取一位小数）。"""
    template = TIME_WINDOW_TEMPLATES.get(lang, TIME_WINDOW_TEMPLATES["en"])
    return template.format(x = round(number = float(start_s), ndigits = 1), y = round(number = float(end_s), ndigits = 1))


def validate_generated_question(pool_id: int, row: dict, text: str) -> str | None:
    """按所属类别对自博弈生成的问题做 CPU 质检；通过返回 None。"""
    qtype = row.get("question_type")
    problem = stem_meta.question_problem(text = text, question_type = qtype)
    if problem is not None:
        return problem
    if pool_id == 4 and has_transcript_leak(text = text):
        return "transcript_leak"
    return None


def build_generation_jobs(
    pools_rows: list[dict],
    aligned_by_id: dict[str, dict] | None = None,
    windows_by_id: dict[str, dict] | None = None,
) -> tuple[list[dict], list[dict]]:
    """把 5 类原始素材拆分为：已自带题目的直通样本 + 需调用原始 Qwen3.5-2B 造题的请求列表。"""
    direct_items = []
    gen_jobs = []
    aligned = aligned_by_id or {}
    windows = windows_by_id or {}

    for row in pools_rows:
        pool_id = int(row["pool"])
        sid = row["sample_id"]
        if pool_id == 1:
            if row["source_kind"] == "replay":
                question = row["user_text"]
                direct_items.append({
                    **row,
                    "question": question,
                    "modality": "text",
                    "student_content": [{"type": "text", "text": question}],
                    "teacher_content": [{"type": "text", "text": question}],
                    "teacher_system": row.get("system_text"),
                    "system": row.get("system_text"),
                })
            else:
                gen_jobs.append({
                    "row": row,
                    "mode": "text",
                    "content": [{"type": "text", "text": row["meta_prompt"]}],
                })
        elif pool_id == 2:
            if row["source_kind"] == "tts_free_chat":
                direct_items.append({**row, "question": row["user_text"], "needs_tts": True})
            elif row["source_kind"] == "tts_stem_oral":
                gen_jobs.append({
                    "row": row,
                    "mode": "text",
                    "content": [{"type": "text", "text": row["meta_prompt"]}],
                    "needs_tts": True,
                })
            else:
                prompt = AUDIO_TRANSCRIPT_META_PROMPT.format(
                    lang = row["lang"],
                    transcript = row["transcript"],
                )
                gen_jobs.append({
                    "row": row,
                    "mode": "text",
                    "content": [{"type": "text", "text": prompt}],
                })
        elif pool_id == 3:
            if row["media_type"] == "image":
                meta_prompt = IMAGE_META_PROMPTS[row["image_domain"]]
                img_part = {"type": "image", "path": row["image_path"], "tokens": int(row.get("tokens") or 1024)}
                gen_jobs.append({
                    "row": row,
                    "mode": "mm",
                    "content": [img_part, {"type": "text", "text": meta_prompt}],
                })
            else:
                gen_jobs.append({
                    "row": row,
                    "mode": "mm",
                    "content": [
                        {"type": "video", "frames": row["video_frames"], "meta": row["video_meta"]},
                        {"type": "text", "text": VIDEO_SILENT_META_PROMPT},
                    ],
                })
        elif pool_id == 4:
            align = aligned.get(sid)
            tokens = align["tokens"] if align and align.get("tokens") else []
            ts_json = makesense_ts.timestamps_json(tokens = tokens)
            prompt = AV_JOINT_META_PROMPT.format(timestamps_json = ts_json)
            gen_jobs.append({
                "row": {**row, "tokens": tokens, "timestamps_json": ts_json},
                "mode": "mm",
                "content": [
                    {"type": "video", "frames": row["video_frames"], "meta": row["video_meta"]},
                    {"type": "text", "text": prompt},
                ],
            })
        elif pool_id == 5:
            win_sample = windows.get(sid)
            if win_sample is None:
                align = aligned.get(sid)
                if not align or not align.get("tokens"):
                    continue
                try:
                    from pipeline.asr import timestamp_window

                    win_sample = timestamp_window.build_window_sample(
                        tokens = align["tokens"],
                        duration_s = float(row["duration_s"]),
                        lang = row["lang"],
                        key = f"{selfplay.SEED}-{sid}",
                    )
                except ImportError:
                    win = makesense_ts.pick_window(
                        tokens = align["tokens"],
                        duration = float(row["duration_s"]),
                        low = 0.3,
                        high = 0.6,
                        key = f"{selfplay.SEED}-{sid}",
                    )
                    win_sample = {**win, "tokens": align["tokens"]}
            tokens = win_sample["tokens"]
            duration = float(row["duration_s"])
            question = format_time_window_question(
                lang = row["lang"],
                start_s = win_sample["start"],
                end_s = win_sample["end"],
            )
            window_text = win_sample.get("window_text") or makesense_ts.join_words(
                words = [str(tokens[i]["word"]) for i in range(win_sample["first"], win_sample["last"] + 1)],
                lang = row["lang"],
            )
            q_obj = {
                "first": win_sample["first"],
                "last": win_sample["last"],
                "start": win_sample["start"],
                "end": win_sample["end"],
                "coverage": win_sample.get("coverage"),
                "in_range": win_sample.get("in_range"),
                "proper": win_sample.get("proper"),
                "window_text": window_text,
                "tokens": tokens,
                "duration": duration,
            }
            ts_json = win_sample.get("timestamps_json") or makesense_ts.timestamps_json(tokens = tokens)
            ref_answer = f"参考答案：{window_text}" if row["lang"] == "zh" else f"Reference answer: {window_text}"
            teacher_text = f"{ts_json}\n\n{question}\n\n{ref_answer}"
            if row["media_type"] == "audio":
                student_content = [{"type": "audio", "path": row["audio_path"]}, {"type": "text", "text": question}]
                teacher_content = [{"type": "text", "text": teacher_text}]
                modality = "audio"
            else:
                student_content = [
                    {"type": "av", "path": row["av_source_path"], "prep": row["av_prep"]},
                    {"type": "text", "text": question},
                ]
                teacher_content = [
                    {"type": "video", "frames": row["video_frames"], "meta": row["video_meta"]},
                    {"type": "text", "text": teacher_text},
                ]
                modality = "av"
            direct_items.append({
                **row,
                "question": question,
                "q": q_obj,
                "timestamps_json": ts_json,
                "modality": modality,
                "student_content": student_content,
                "teacher_content": teacher_content,
            })
    return direct_items, gen_jobs


def build_vllm_settings(mode: str, stop_ids: list, max_prompt: int) -> dict:
    """构造完整的 mm_vllm_worker job 设置（含资源参数与固定模型卡非思考采样参数）。"""
    preset = selfplay.QUESTION_GEN_SAMPLING[mode]
    return {
        "max_tokens": preset["max_tokens"],
        "stop_token_ids": stop_ids,
        "gpu_memory_utilization": 0.8,
        "max_model_len": min(262144, max_prompt + preset["max_tokens"] + 32),
        "max_num_seqs": 128,
        "max_num_batched_tokens": 16384,
        "inflight_factor": 1.25,
        "max_inflight": 16,
        "seed": selfplay.SEED,
        "temperature": preset["temperature"],
        "top_p": preset["top_p"],
        "top_k": preset["top_k"],
        "min_p": preset["min_p"],
        "presence_penalty": preset["presence_penalty"],
        "repetition_penalty": preset["repetition_penalty"],
        "limit_mm_per_prompt": {"image": 1, "video": 1, "audio": 0, "av": 0} if mode == "mm" else {"image": 0, "video": 0, "audio": 1, "av": 0},
        "mm_processor_kwargs": {"cap_pixels_per_frame": True} if mode == "mm" else {},
        "loop_check_every": selfplay.LOOP_CHECK_EVERY,
        "loop_near_wait": selfplay.LOOP_NEAR_WAIT,
        "return_prompt_ids": False,
        "skip_mm_profiling": mode != "mm",
        "log_every": 30.0,
    }


def _collect_mounts(jobs: list[dict]) -> list[Path]:
    mounts = set()
    for job in jobs:
        for part in job["content"]:
            if part["type"] == "image":
                mounts.add(Path(part["path"]).resolve().parent)
            elif part["type"] == "video":
                mounts.add(Path(part["frames"]).resolve().parent)
    return sorted(mounts)


def _finalize_generated_item(job: dict, text: str) -> dict:
    row = job["row"]
    pool_id = int(row["pool"])
    if pool_id == 1:
        return {
            **row,
            "question": text,
            "modality": "text",
            "student_content": [{"type": "text", "text": text}],
            "teacher_content": [{"type": "text", "text": text}],
        }
    if pool_id == 2:
        if row["source_kind"] == "tts_stem_oral":
            return {**row, "question": text, "needs_tts": True}
        return {
            **row,
            "question": text,
            "modality": "audio",
            "student_content": [{"type": "audio", "path": row["audio_path"]}, {"type": "text", "text": text}],
            "teacher_content": [{"type": "text", "text": f"{row['transcript']}\n\n{text}"}],
        }
    if pool_id == 3:
        if row["media_type"] == "image":
            content = [
                {"type": "image", "path": row["image_path"], "tokens": int(row.get("tokens") or 1024)},
                {"type": "text", "text": text},
            ]
            modality = "image"
        else:
            content = [
                {"type": "video", "frames": row["video_frames"], "meta": row["video_meta"]},
                {"type": "text", "text": text},
            ]
            modality = "video"
        return {
            **row,
            "question": text,
            "modality": modality,
            "student_content": content,
            "teacher_content": list(content),
        }
    if pool_id == 4:
        return {
            **row,
            "question": text,
            "modality": "av",
            "student_content": [
                {"type": "av", "path": row["av_source_path"], "prep": row["av_prep"]},
                {"type": "text", "text": text},
            ],
            "teacher_content": [
                {"type": "video", "frames": row["video_frames"], "meta": row["video_meta"]},
                {"type": "text", "text": f"{row['timestamps_json']}\n\n{text}"},
            ],
        }
    raise ValueError(f"未预期造题类别：{pool_id}")


def attach_tts_audio(items: list[dict], tts_results_path: Path) -> list[dict]:
    """把第 2 类 TTS 合成结果的 16 kHz FLAC 路径挂载到 student_content/teacher_content。"""
    by_sid = {row["sample_id"]: row for row in read_jsonl(path = tts_results_path) if row.get("status") == "ok"}
    out = []
    for item in items:
        if not item.get("needs_tts"):
            out.append(item)
            continue
        tts = by_sid.get(item["sample_id"])
        if tts is None:
            continue
        out.append({
            **item,
            "audio_path": tts["audio_path"],
            "duration_s": tts.get("duration_s"),
            "modality": "audio",
            "student_content": [{"type": "audio", "path": tts["audio_path"]}],
            "teacher_content": [{"type": "text", "text": item["question"]}],
        })
    return out


def parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pools", required = True, type = Path, help = "prepare_pools.py 写出的 pools_all.jsonl")
    parser.add_argument("--out-dir", required = True, type = Path, help = "输出目录")
    parser.add_argument("--model-dir", default = Path("qwen3.5-2b-mllm"), type = Path, help = "原始 Qwen3.5-2B 融合模型目录")
    parser.add_argument("--aligned-jsonl", default = None, type = Path, help = "#81 产出的第 4/5 类词级时间戳 JSONL")
    parser.add_argument("--windows-jsonl", default = None, type = Path, help = "pipeline.asr.timestamp_window select 输出的第 5 类窗口 JSONL")
    parser.add_argument("--tts-results", default = None, type = Path, help = "第 2 类前 25 条的 TTS 合成结果 results.jsonl")
    parser.add_argument("--attach-tts-only", action = "store_true", help = "仅将 --tts-results 挂载到已生成的 out-dir/questions.jsonl")
    parser.add_argument("--export-dir", default = None, type = Path)
    parser.add_argument("--job-dir", default = None, type = Path)
    parser.add_argument("--docker-home", default = None, type = Path)
    parser.add_argument("--max-resamples", type = int, default = 4)
    parser.add_argument("--dry-run", action = "store_true", help = "仅在 CPU 上验证造题请求构造与参数")
    return parser.parse_args(args = argv)


def run_generate_questions(args: argparse.Namespace) -> dict:
    if args.attach_tts_only:
        if args.tts_results is None or not args.tts_results.exists():
            raise SystemExit("--attach-tts-only 需要有效的 --tts-results。")
        q_path = args.out_dir / "questions.jsonl"
        items = attach_tts_audio(items = read_jsonl(path = q_path), tts_results_path = args.tts_results)
        write_jsonl(path = q_path, rows = items)
        return {"total": len(items), "attached_tts": sum(1 for r in items if r.get("needs_tts"))}

    pools_rows = read_jsonl(path = args.pools)
    aligned_by_id = {}
    if args.aligned_jsonl is not None and args.aligned_jsonl.exists():
        for row in read_jsonl(path = args.aligned_jsonl):
            aligned_by_id[row["sample_id"]] = row
    windows_by_id = {}
    if args.windows_jsonl is not None and args.windows_jsonl.exists():
        for row in read_jsonl(path = args.windows_jsonl):
            windows_by_id[row["sample_id"]] = row

    direct_items, gen_jobs = build_generation_jobs(
        pools_rows = pools_rows,
        aligned_by_id = aligned_by_id,
        windows_by_id = windows_by_id,
    )
    if args.dry_run:
        summary = {
            "dry_run": True,
            "pools_total": len(pools_rows),
            "direct_items": len(direct_items),
            "gen_jobs_text": sum(1 for j in gen_jobs if j["mode"] == "text"),
            "gen_jobs_mm": sum(1 for j in gen_jobs if j["mode"] == "mm"),
            "sampling_text": selfplay.QUESTION_GEN_SAMPLING["text"],
            "sampling_mm": selfplay.QUESTION_GEN_SAMPLING["mm"],
        }
        args.out_dir.mkdir(parents = True, exist_ok = True)
        mm_media.write_json(path = args.out_dir / "questions_dry_run.json", data = summary)
        print(json.dumps(obj = summary, ensure_ascii = False, indent = 2))
        return summary

    if args.export_dir is None or args.job_dir is None or args.docker_home is None:
        raise SystemExit("非 --dry-run 模式需要传入 --export-dir、--job-dir 与 --docker-home。")

    prompter = mm_local.Prompter(model_dir = args.model_dir)
    stop_ids = stop_ids_of(tokenizer = prompter.tokenizer)
    export_dir = mm_vllm.prepare_export(
        model_dir = args.model_dir,
        export_dir = args.export_dir,
        language_model = None,
        projector = None,
        log = print,
    )

    accepted_by_sid = {}
    rejected_rows = []
    seen_by_topic: dict[str, list[str]] = {}
    try:
        for mode in ("text", "mm"):
            mode_jobs = [job for job in gen_jobs if job["mode"] == mode]
            if not mode_jobs:
                continue
            pending = list(mode_jobs)
            mounts = _collect_mounts(jobs = mode_jobs)
            for attempt in range(args.max_resamples + 1):
                if not pending:
                    break
                requests = []
                max_prompt = 0
                for idx, job in enumerate(pending):
                    prompt_text = prompter.render(content = job["content"], thinking = False)
                    ids = prompter.ids(text = prompt_text)
                    expanded_len = prompter.expected_len(ids = ids, content = job["content"])
                    max_prompt = max(max_prompt, expanded_len + 64)
                    requests.append({
                        "index": idx,
                        "sample_id": job["row"]["sample_id"],
                        "seed": mm_local.request_seed(rid = f"{job['row']['sample_id']}@q@{attempt}"),
                        "prompt_token_ids": ids,
                        **(
                            {"images": [part["path"] for part in job["content"] if part["type"] == "image"]}
                            if any(part["type"] == "image" for part in job["content"])
                            else {}
                        ),
                        **(
                            next(
                                {"video": {"frames": part["frames"], "meta": mm_media.vllm_video_metadata(meta = part["meta"])}}
                                for part in job["content"]
                                if part["type"] == "video"
                            )
                            if any(part["type"] == "video" for part in job["content"])
                            else {}
                        ),
                    })
                settings = build_vllm_settings(mode = mode, stop_ids = stop_ids, max_prompt = max_prompt)
                results, _ = mm_vllm.run_mm_job(
                    model_path = export_dir,
                    requests = requests,
                    settings = settings,
                    job_dir = args.job_dir / f"qgen-{mode}-{attempt}",
                    home = args.docker_home,
                    mounts = mounts,
                    kind = f"qgen-{mode}-{attempt}",
                    label = "ref",
                    log = print,
                )
                next_pending = []
                for idx, job in enumerate(pending):
                    row = job["row"]
                    sid = row["sample_id"]
                    raw_text = prompter.tokenizer.decode(
                        token_ids = results[idx].get("token_ids") or [],
                        skip_special_tokens = True,
                    ).strip()
                    reason = validate_generated_question(pool_id = int(row["pool"]), row = row, text = raw_text)
                    if reason is None:
                        topic_key = str(row.get("topic_id") or f"pool_{row['pool']}")
                        for prev in seen_by_topic.get(topic_key, []):
                            if stem_meta.char_ngram_jaccard(text_a = raw_text, text_b = prev, n = 5) > 0.7:
                                reason = "near_duplicate_5gram"
                                break
                    if reason is None:
                        topic_key = str(row.get("topic_id") or f"pool_{row['pool']}")
                        seen_by_topic.setdefault(topic_key, []).append(raw_text)
                        accepted_by_sid[sid] = _finalize_generated_item(job = job, text = raw_text)
                    else:
                        rejected_rows.append({"sample_id": sid, "pool": row["pool"], "attempt": attempt, "reason": reason, "text": raw_text})
                        if attempt < args.max_resamples:
                            next_pending.append(job)
                pending = next_pending
    finally:
        if Path(export_dir).exists():
            mm_vllm.remove_export(export_dir = export_dir, log = print)

    all_items = direct_items + list(accepted_by_sid.values())
    all_items.sort(key = lambda item: str(item["sample_id"]))
    tts_jobs = [
        {
            "sample_id": item["sample_id"],
            "lang": item["lang"],
            "text": item["question"],
            "seed": mm_local.request_seed(rid = item["sample_id"]),
        }
        for item in all_items
        if item.get("needs_tts")
    ]
    write_jsonl(path = args.out_dir / "tts_jobs.jsonl", rows = tts_jobs)
    if args.tts_results is not None and args.tts_results.exists():
        all_items = attach_tts_audio(items = all_items, tts_results_path = args.tts_results)
    write_jsonl(path = args.out_dir / "questions.jsonl", rows = all_items)
    write_jsonl(path = args.out_dir / "questions_rejected.jsonl", rows = rejected_rows)
    return {"total": len(all_items), "tts_jobs": len(tts_jobs), "rejected": len(rejected_rows)}


def main(argv: list | None = None) -> int:
    args = parse_args(argv = argv)
    run_generate_questions(args = args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
