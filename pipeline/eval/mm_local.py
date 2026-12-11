"""多模态评测（任务 #72）的本机驱动程序：识图、视频、音频问答与指令、音视频混合，按「评测集 × 模型」排队。

    python -m pipeline.eval.mm_local --models ref,c-frmix-kl32tail-lr1e-6-full@317483 [--benches ...] [--dry-run]
    python -m pipeline.eval.mm_local --models ref --benches mmmu --limit 20 --out-root <冒烟测试目录>   # 冒烟测试
    python -m pipeline.eval.mm_local --models ref --benches mmmu --check 4 --out-root <核对目录>      # 与 transformers 核对

流程：
1. 准备（只用 CPU、不拿 GPU 锁）：还没准备好的评测集交给一个后台的 pipeline/eval/mm_prepare.py 进程，把题目和媒体
   整理到 --prep-root（两个模型共用，已准备的跳过），日志 <out-root>/prepare.log；GPU 先做已经准备好的评测集。
2. 评测：评测集在外层、模型在内层（做完一个评测集，两个模型就可以比较），结果目录 <out-root>/<模型标签>/<评测集>/
   已有 summary.json 时跳过（可续跑），单项失败记下原因、继续下一项。每一项开始前在 <工作目录>/gpu.lock 上排队（与 flock
   命令同一种锁），拿到锁后等上一个任务的显存降到 --busy-mib 以下，结束后释放。四类评测（image、video、audio、av）都用 vLLM：载入完整的融合模型（树外模型 pipeline/eval/vllm_mllm.py，语言
   模型与视觉塔是 vLLM 原生的 Qwen3.5，音频塔、projector 与音频 / 音视频的预处理用融合模型目录自己的代码），语言模型与
   projector 换成要评测的那一份（导出见 pipeline/eval/mm_vllm.py）。音频与音视频的任务不做 vLLM 的多模态内存估计
   （skip_mm_profiling），显存占用比例用 --gpu-memory-utilization-unprofiled。
3. 汇总：<out-root>/summary.md、summary.json，每个评测集一行，各模型一列，识图与视频另加模型卡数值；每做完一个评测集
   重写一次。

每一项的输出：summary.json（主指标 score 与分项、生成设置、推理引擎与用时、提示长度核对）、summary.md、
predictions.jsonl（逐条：题号、答案、回答原文、抽出的答案、是否答对）、run.log。

模型标签：ref 为参考模型（融合模型自带的原始语言模型，projector 用只训练 projector 时第 2,700 步的检查点）；<运行>@<步数>
为 --runs-root/v2b-2b-cpt77-<运行>/checkpoint-<7 位步数>/ 中的 language_model.safetensors 与 projector.safetensors；
proj-only-2b@<步数> 为只训练 projector 的整轮 2B（#61，--proj-only-root/checkpoint-<7 位步数>/projector.safetensors，
语言模型为原版），只评测语音、音视频（识图、视频不经过 projector，与原始 Qwen3.5-2B 相同，跳过）。汇总表分识图与视频、
语音与音视频两张，列名写明各标签是什么模型（原版 Qwen3.5-2B 不能接收音频，ref 在两张表中名称不同），见 model_name。

--check K：对每个评测集取前 K 条，同一份提示与媒体分别用 vLLM（贪心、首步 logits）与 transformers（融合模型自己的
forward / generate，pipeline/eval/mm_hf.py，贪心、首步 logits）生成，比较展开后的提示 token、首步 logits 最大的 5 个 token
与生成结果，写 <out-root>/<模型标签>/<评测集>/check.json。transformers 一侧：纯音频用 --py-audio（有 soundfile），其余用
--py-hf（有 flash-linear-attention，长序列的线性注意力层需要它）；音视频直接读视频文件（融合 processor 自己解码）。

--redo：整项重跑。按评测集判断：指定的模型中只要有一个的结果有回答写到了旧的生成上限（summary.json 的 capped 大于 0，
且 max_tokens 与现在的设置不同），或题数范围（limit）与现在的不同，这个评测集各模型还不是现在设置的结果都先把整个结果
目录改名另存为 <评测集>.cap<旧上限>（例如 mmmu.cap16384），再照常评测，模型之间设置相同；另存的目录汇总时不读。另存目录
已经存在时报错退出，不覆盖。各模型都没有回答写到旧上限的评测集与按现在的上限运行在统计上相同，不重跑；已是现在设置的
结果照常跳过，所以重跑中断后再运行同一条命令只做剩下的项目。

    python -m pipeline.eval.mm_local --models ref,c-frmix-kl32tail-lr1e-6-full@317483 --redo
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import traceback
import zlib
from pathlib import Path

from pipeline.eval import mm_bench, mm_media, mm_prepare
from pipeline.eval.gpqa_vllm import Stop
from pipeline.eval.mm_bench import BENCHES, CARD, SAMPLING, SEED

REPO = Path(__file__).resolve().parents[2]
# 只训练 projector 的整轮 2B（#61 v2b-2b）的模型标签前缀：proj-only-2b@<步数>
PROJ_ONLY_PREFIX = "proj-only-2b@"
BUSY_POLL_SECONDS = 300
RELEASE_WAIT_SECONDS = 180
PREP_RANK = {"belebele": -1, "videomme": 1, "dailyomni": 2, "worldsense": 3}
# 每个模型每个评测集的 GPU 时间估计（分钟，含约 1 分钟的载入），只用于 --dry-run：按 2026-12-11 冒烟测试（每项 6–24 条，
# RTX 5090）的生成用时与题数外推，长回答的尾部与视频的中长片段另留余量。MMMU、MathVista、Video-MME 按生成上限 81,920
# 重新估计：以正式评测（上限 16,384 / 32,768，2026-12-11）的用时为底，加上写到上限的题（多为循环）多写到 81,920 的 token
# （按约 2,200–7,000 token/s 的整体吞吐），再加最后几条长回答单独写完的尾部（单条约 200–290 token/s，81,920 个 token
# 约 5–7 分钟）。其余评测集的回答很短，上限提高只在出现循环时多一段同样的尾部。
MINUTES = {
    "mmmu": 18, "mmbench": 12, "ocrbench": 5, "mathvista": 15,
    "videomme": 100, "videomme_nothink": 60,
    "mmau": 4, "mmar": 4, "mmsu": 6, "vb_openbookqa": 5, "vb_mmsu": 12, "vb_ifeval": 5, "belebele": 15,
    "dailyomni": 40, "worldsense": 120,
}
METRIC = {
    "mmmu": "acc（validation）",
    "mmbench": "CircularEval acc（dev v1.1）",
    "ocrbench": "答对题数 / 10",
    "mathvista": "acc（规则抽取）",
    "videomme": "acc（思考，全部题目为分母）",
    "videomme_nothink": "acc（不思考）",
    "mmau": "acc（string_match）",
    "mmar": "acc（string_match）",
    "mmsu": "acc（官方：格式错误不计）",
    "vb_openbookqa": "acc",
    "vb_mmsu": "acc",
    "vb_ifeval": "四项平均（VoiceBench final）",
    "belebele": "各语言 acc 平均",
    "dailyomni": "acc",
    "worldsense": "acc",
}


def log_to(path: Path | None):
    def log(message):
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush = True)
        if path is not None:
            with open(file = path, mode = "a", encoding = "utf-8") as handle:
                handle.write(line + "\n")

    return log


def write_json(path: Path, data) -> None:
    mm_media.write_json(path = path, data = data)


def request_seed(rid: str) -> int:
    """每条请求的种子：由请求编号算出，与顺序、条数无关（两个模型同一题用同一个种子）。"""
    return SEED + zlib.crc32(rid.encode("utf-8")) % (1 << 30)


# ---------------------------------------------------------------- 模型


def resolve_model(label: str, args) -> dict:
    """模型标签对应的 projector、language_model（语言模型为原版时为 None）与导出目录。"""
    export = Path(args.tmp_root) / "vllm-full" / label.replace("@", "-")
    if label == "ref":
        return {"label": label, "projector": Path(args.ref_projector), "language_model": None, "export": export}
    run, _, step = label.partition("@")
    if not step:
        raise ValueError(f"模型标签 {label} 不是 ref、{PROJ_ONLY_PREFIX}<步数> 或 <运行>@<步数>")
    if label.startswith(PROJ_ONLY_PREFIX):
        projector = Path(args.proj_only_root) / f"checkpoint-{int(step):07d}" / "projector.safetensors"
        return {"label": label, "projector": projector, "language_model": None, "export": export}
    checkpoint = Path(args.runs_root) / f"v2b-2b-cpt77-{run}" / f"checkpoint-{int(step):07d}"
    return {
        "label": label,
        "projector": checkpoint / "projector.safetensors",
        "language_model": checkpoint / "language_model.safetensors",
        "export": export,
    }


# ---------------------------------------------------------------- 提示


class Prompter:
    """用融合模型目录的 processor 展开 chat template、分词（与 transformers 版相同的提示）。"""

    def __init__(self, model_dir: Path):
        from pipeline.eval.run_eval import load_processor

        self.processor = load_processor(model_dir = model_dir)
        self.tokenizer = self.processor.tokenizer
        self.stamp_cache = {}

    def render(self, content: list, thinking: bool) -> str:
        parts = []
        for part in content:
            if part["type"] == "text":
                parts.append({"type": "text", "text": part["text"]})
            elif part["type"] == "image":
                parts.append({"type": "image"})
            elif part["type"] in ("video", "av"):
                parts.append({"type": "video"})
            elif part["type"] == "audio":
                parts.append({"type": "audio", "audio": part["path"]})
        text = self.processor.apply_chat_template(
            conversation = [{"role": "user", "content": parts}],
            tokenize = False,
            add_generation_prompt = True,
            enable_thinking = thinking,
        )
        if any(part["type"] == "video" for part in content):
            # Qwen3.5 / Qwen3-VL 原始的视频写法：每帧自带 <|vision_start|>…<|vision_end|>，外面不再包一层（transformers 5.10
            # 以后只替换 <|video_pad|>、保留外层标记，与原始写法不同；只留 <|video_pad|> 时两种引擎都得到原始写法）。
            # 音视频（av）保持融合 processor 的写法，外层标记保留。
            text = text.replace("<|vision_start|><|video_pad|><|vision_end|>", "<|video_pad|>")
        return text

    def ids(self, text: str) -> list:
        return list(self.tokenizer(text = text, add_special_tokens = False)["input_ids"])

    def stamp_tokens(self, seconds: float) -> int:
        label = f"<{seconds:.1f} seconds>"
        if label not in self.stamp_cache:
            self.stamp_cache[label] = len(self.tokenizer.encode(text = label, add_special_tokens = False))
        return self.stamp_cache[label]

    def expected_len(self, ids: list, content: list) -> int:
        """vLLM 展开占位符后的提示长度（按准备好的尺寸、时长算），用来核对 vLLM 的预处理与准备时一致。"""
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import _get_feat_extract_output_lengths

        length = len(ids)
        for part in content:
            if part["type"] == "image":
                length += part["tokens"] - 1
            elif part["type"] == "video":
                meta = part["meta"]
                groups = mm_media.frame_timestamps(indices = meta["frames_indices"], fps = meta["fps"])
                per_frame = (meta["height"] // mm_media.PATCH_FACTOR) * (meta["width"] // mm_media.PATCH_FACTOR)
                length += sum(self.stamp_tokens(seconds = stamp) + 2 + per_frame for stamp in groups) - 1
            elif part["type"] == "audio":
                samples = round(float(part["duration"]) * mm_media.SAMPLING_RATE)
                tokens = int(_get_feat_extract_output_lengths(input_lengths = samples // 160, n_window = 50))
                length += tokens - 1
            elif part["type"] == "av":
                # prepare_av 记下的长度含外层 <|vision_start|>、<|vision_end|>，提示中已有这两个与一个 <|video_pad|>
                length += part["tokens"] - 3
        return length


# ---------------------------------------------------------------- GPU 锁


class GpuLock:
    """持有 <工作目录>/gpu.lock（与 flock 命令同一种锁，阻塞等待，即在锁上排队）。拿到锁后等上一个任务的显存释放：
    已用显存在 RELEASE_WAIT_SECONDS 内降到 busy_mib 以下就开始；一直降不下来（锁外的程序占着 GPU，例如 ComfyUI）时放开锁，
    每 5 分钟再来。"""

    def __init__(self, path: Path, busy_mib: int, log):
        self.path = Path(path)
        self.busy_mib = busy_mib
        self.log = log
        self.handle = None

    def __enter__(self):
        from pipeline.eval.c71_local import gpu_used_mib

        while True:
            handle = open(file = self.path, mode = "a")
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self.log("gpu.lock 被其他任务持有，排队等待")
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            deadline = time.monotonic() + RELEASE_WAIT_SECONDS
            while True:
                used = gpu_used_mib()
                if used is None or used <= self.busy_mib:
                    self.handle = handle
                    return self
                if time.monotonic() > deadline:
                    break
                time.sleep(10)
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()
            self.log(f"拿到 gpu.lock 后已用显存仍有 {used} MiB（超过 {self.busy_mib} MiB，锁外的程序占着 GPU），{BUSY_POLL_SECONDS // 60} 分钟后再来")
            time.sleep(BUSY_POLL_SECONDS)

    def __exit__(self, *exc):
        if self.handle is not None:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
            self.handle.close()
            self.handle = None
        return False


# ---------------------------------------------------------------- 推理


def mm_limits(bench) -> dict:
    """每条请求最多几张图、几段视频 / 音频 / 音视频。av 需要视觉塔，video 至少为 1（vLLM 在 image、video 都为 0 时不建视觉塔）。"""
    limits = {"image": 0, "video": 0, "audio": 0, "av": 0}
    if bench.kind == "image":
        limits["image"] = int(bench.limit_mm.get("image", 1))
    elif bench.kind == "video":
        limits["video"] = 1
    elif bench.kind == "audio":
        limits["audio"] = 1
    else:
        limits["video"] = 1
        limits["av"] = 1
    return limits


def worker_request(request: dict, index: int, prompter: Prompter, bench, max_tokens: int, check: bool) -> tuple:
    """一条请求交给容器的写法（提示 token、媒体文件）与预期的展开长度。"""
    text = prompter.render(content = request["content"], thinking = bench.thinking)
    ids = prompter.ids(text = text)
    row = {
        "index": index,
        "seed": request_seed(rid = request["rid"]),
        "prompt_token_ids": ids,
        "max_tokens": max_tokens,
    }
    content = request["content"]
    images = [part["path"] for part in content if part["type"] == "image"]
    videos = [part for part in content if part["type"] == "video"]
    audios = [part["path"] for part in content if part["type"] == "audio"]
    avs = [part["prep"] for part in content if part["type"] == "av"]
    if images:
        row["images"] = images
    if videos:
        row["video"] = {"frames": videos[0]["frames"], "meta": mm_media.vllm_video_metadata(meta = videos[0]["meta"])}
    if audios:
        row["audio"] = audios[0]
    if avs:
        row["av"] = dict(avs[0])
    if check:
        row["logprobs"] = 5
    return row, prompter.expected_len(ids = ids, content = content)


def run_vllm(args, model: dict, bench, requests: list, prompter: Prompter, job_dir: Path, log, check: bool = False) -> tuple:
    """返回 ({rid: 结果行}, engine 记录, 提示长度与准备时不一致的条数)。"""
    from pipeline.eval import mm_vllm
    from pipeline.eval.vllm_host import stop_ids_of

    export = mm_vllm.prepare_export(
        model_dir = args.model_dir,
        export_dir = model["export"],
        language_model = model["language_model"],
        projector = model["projector"],
        log = log,
    )
    sampling = SAMPLING["greedy"] if check else SAMPLING[bench.sampling]
    max_tokens = min(bench.max_tokens, args.check_max_tokens) if check else bench.max_tokens
    job_requests = []
    expected = {}
    for index, request in enumerate(requests):
        row, expected[index] = worker_request(
            request = request,
            index = index,
            prompter = prompter,
            bench = bench,
            max_tokens = max_tokens,
            check = check,
        )
        job_requests.append(row)
    profiled = bench.kind in ("image", "video")
    settings = {
        "max_tokens": max_tokens,
        "stop_token_ids": stop_ids_of(tokenizer = prompter.tokenizer),
        "gpu_memory_utilization": args.gpu_memory_utilization if profiled else args.gpu_memory_utilization_unprofiled,
        "max_model_len": max(expected.values()) + max_tokens + 16,
        "max_num_seqs": 256,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "inflight_factor": 1.25,
        "max_inflight": {"image": args.max_inflight_image, "video": args.max_inflight_video, "audio": args.max_inflight_audio, "av": args.max_inflight_av}[bench.kind],
        "seed": SEED,
        "log_every": 60.0,
        "limit_mm_per_prompt": mm_limits(bench = bench),
        "mm_processor_kwargs": {"cap_pixels_per_frame": True} if bench.kind == "video" else {},
        "skip_mm_profiling": not profiled,
        "return_prompt_ids": check,
        **sampling,
    }
    if check:
        settings.update(max_logprobs = 5, logprobs_mode = "raw_logits", logprob_steps = 1)
    results, engine = mm_vllm.run_mm_job(
        model_path = export,
        requests = job_requests,
        settings = settings,
        job_dir = job_dir,
        home = Path(args.tmp_root) / "vllm-home",
        mounts = [Path(args.prep_root)],
        kind = bench.name,
        label = model["label"],
        log = log,
        image = args.image,
        keep_job = args.keep_job,
    )
    engine.update({key: settings[key] for key in ("gpu_memory_utilization", "max_model_len", "max_num_batched_tokens", "max_inflight", "skip_mm_profiling")})
    outputs = {}
    mismatch = 0
    for index, request in enumerate(requests):
        row = results[index]
        if row.get("prompt_len") != expected[index]:
            mismatch += 1
            if mismatch <= 5:
                log(f"{request['rid']}：vLLM 展开后的提示 {row.get('prompt_len')} 个 token，按准备的尺寸应为 {expected[index]}")
        outputs[request["rid"]] = row
    return outputs, engine, mismatch


def run_hf(args, model: dict, bench, requests: list, prompter: Prompter, work_dir: Path, log, check: bool = True) -> tuple:
    """transformers（融合模型自己的 forward / generate）：在单独的进程中运行 mm_hf，返回 ({rid: 结果行}, 记录)。只做贪心。"""
    work_dir.mkdir(parents = True, exist_ok = True)
    max_tokens = min(bench.max_tokens, args.check_max_tokens) if check else bench.max_tokens
    rows = []
    for request in requests:
        media = {}
        content = request["content"]
        images = [part["path"] for part in content if part["type"] == "image"]
        videos = [part for part in content if part["type"] == "video"]
        audios = [part["path"] for part in content if part["type"] == "audio"]
        avs = [part["path"] for part in content if part["type"] == "av"]
        if images:
            media["images"] = images
        if videos:
            media["video"] = {"frames": videos[0]["frames"], "meta": videos[0]["meta"]}
        if audios:
            media["audio_paths"] = audios
        if avs:
            media["av"] = avs[0]
        rows.append({
            "rid": request["rid"],
            "prompt": prompter.render(content = content, thinking = bench.thinking),
            "media": media,
            "max_tokens": max_tokens,
            "first_logits": 5 if check else 0,
        })
    requests_path = work_dir / "hf-requests.jsonl"
    out_path = work_dir / "hf-results.jsonl"
    requests_path.write_text(data = "\n".join(mm_bench.dumps(record = row) for row in rows) + "\n", encoding = "utf-8")
    out_path.unlink(missing_ok = True)
    python = args.py_audio if bench.kind == "audio" else args.py_hf
    command = [
        str(python), "-m", "pipeline.eval.mm_hf",
        "--model-dir", str(args.model_dir),
        "--projector", str(model["projector"]),
        "--requests", str(requests_path),
        "--out", str(out_path),
    ]
    if model["language_model"] is not None:
        command += ["--language-model", str(model["language_model"])]
    if check:
        command.append("--keep-prompt-ids")
    log(f"transformers：{len(rows)} 条（{python}）")
    start = time.perf_counter()
    with open(file = work_dir / "hf.log", mode = "a", encoding = "utf-8") as handle:
        code = subprocess.run(args = command, cwd = REPO, stdin = subprocess.DEVNULL, stdout = handle, stderr = subprocess.STDOUT, check = False).returncode
    if code != 0:
        raise RuntimeError(f"transformers 进程退出码 {code}，日志 {work_dir / 'hf.log'}")
    from pipeline.eval.mm_hf import read_jsonl

    results = {row["rid"]: row for row in read_jsonl(path = out_path)}
    missing = [row["rid"] for row in rows if row["rid"] not in results]
    if missing:
        raise RuntimeError(f"transformers 有 {len(missing)} 条没有结果：{missing[:5]}")
    return results, {"engine": "transformers", "python": str(python), "seconds": round(number = time.perf_counter() - start, ndigits = 1)}


# ---------------------------------------------------------------- 一项评测


def decode(prompter: Prompter, ids: list) -> str:
    return prompter.tokenizer.decode(token_ids = ids, skip_special_tokens = True)


def response_text(bench, raw: str) -> str:
    """打分用的回答：思考模式保留原文（打分时只看 </think> 之后），非思考模式去掉残留的思考块与特殊标记。"""
    from pipeline.eval.run_eval import clean_output

    return raw if bench.thinking else clean_output(text = raw)


def bench_requests(args, name: str, limit: int | None) -> list:
    bench = BENCHES[name]
    items = mm_prepare.read_items(prep_dir = Path(args.prep_root) / mm_bench.prep_name(bench = name))
    requests = bench.requests(items = items)
    return requests if limit is None else requests[:limit]


def evaluate(args, model: dict, name: str, prompter: Prompter, log) -> dict:
    bench = BENCHES[name]
    out_dir = Path(args.out_root) / model["label"] / name
    out_dir.mkdir(parents = True, exist_ok = True)
    requests = bench_requests(args = args, name = name, limit = args.limit)
    log(f"{model['label']} {name}：{len(requests)} 条请求（{bench.kind}，{'思考' if bench.thinking else '不思考'}，{bench.sampling}）")
    start = time.perf_counter()
    outputs, engine, mismatch = run_vllm(
        args = args,
        model = model,
        bench = bench,
        requests = requests,
        prompter = prompter,
        job_dir = Path(args.job_root) / f"{model['label']}-{name}".replace("@", "-"),
        log = log,
    )
    records = []
    texts = {}
    for request in requests:
        row = outputs[request["rid"]]
        raw = decode(prompter = prompter, ids = row["token_ids"])
        texts[request["rid"]] = response_text(bench = bench, raw = raw)
        extra = {"new_tokens": len(row.get("token_ids") or []), "finish_reason": row.get("finish_reason")}
        records.append(mm_bench.record_of(
            bench = bench,
            request = request,
            text = texts[request["rid"]],
            raw = raw,
            extra = extra,
        ))
    with open(file = out_dir / "predictions.jsonl", mode = "w", encoding = "utf-8") as handle:
        for record in records:
            handle.write(mm_bench.dumps(record = record) + "\n")
    summary = {"bench": name, "model": model["label"], **bench.summarize(records = records)}
    if name == "vb_ifeval":
        summary.update(score_ifeval(args = args, requests = requests, records = records, texts = texts, out_dir = out_dir))
    tokens = [record["new_tokens"] for record in records]
    summary.update({
        "kind": bench.kind,
        "thinking": bench.thinking,
        "sampling": {"preset": bench.sampling, **SAMPLING[bench.sampling], "seed": "1234 + crc32(请求编号)"},
        "max_tokens": bench.max_tokens,
        "limit": args.limit,
        "capped": sum(1 for record in records if record.get("finish_reason") == "length"),
        "mean_new_tokens": round(number = sum(tokens) / max(len(tokens), 1), ndigits = 1),
        "max_new_tokens": max(tokens, default = 0),
        "prompt_len_mismatch": mismatch,
        "engine": engine,
        "minutes": round(number = (time.perf_counter() - start) / 60, ndigits = 1),
        "card": CARD.get(name),
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    write_json(path = out_dir / "summary.json", data = summary)
    (out_dir / "summary.md").write_text(data = bench_markdown(summary = summary), encoding = "utf-8")
    log(f"{model['label']} {name}：score {summary['score']}（n {summary['n']}），{summary['minutes']} 分钟")
    return summary


def score_ifeval(args, requests: list, records: list, texts: dict, out_dir: Path) -> dict:
    """VoiceBench ifeval：用 pipeline.eval.ifeval.score（--py-ifeval，装有 langdetect、nltk）判定，主指标为 strict / loose 的
    prompt 级、instruction 级四个比例的平均（VoiceBench 的 final）。kwargs 去掉取值为假的项（与 VoiceBench 相同）。"""
    inputs = []
    responses = []
    for request, record in zip(requests, records):
        q = request["item"]["q"]
        inputs.append({
            "key": q["key"],
            "prompt": q["prompt"],
            "instruction_id_list": q["instruction_id_list"],
            "kwargs": [{key: value for key, value in kwargs.items() if value} for kwargs in q["kwargs"]],
        })
        responses.append({
            "key": q["key"],
            "prompt": q["prompt"],
            "response": texts[request["rid"]],
            "n_new_tokens": record["new_tokens"],
            "capped": record.get("finish_reason") == "length",
        })
    input_path = out_dir / "ifeval_input.jsonl"
    responses_path = out_dir / "ifeval.responses.jsonl"
    input_path.write_text(data = "\n".join(json.dumps(obj = row, ensure_ascii = False) for row in inputs) + "\n", encoding = "utf-8")
    responses_path.write_text(data = "\n".join(json.dumps(obj = row, ensure_ascii = False) for row in responses) + "\n", encoding = "utf-8")
    command = [
        str(args.py_ifeval), "-m", "pipeline.eval.ifeval.score",
        "--input", str(input_path),
        "--responses", str(responses_path),
        "--output", str(out_dir / "ifeval.json"),
    ]
    with open(file = out_dir / "ifeval_score.log", mode = "a", encoding = "utf-8") as handle:
        code = subprocess.run(args = command, cwd = REPO, stdin = subprocess.DEVNULL, stdout = handle, stderr = subprocess.STDOUT, check = False).returncode
    if code != 0:
        raise RuntimeError(f"IFEval 打分退出码 {code}，日志 {out_dir / 'ifeval_score.log'}")
    result = json.loads(s = (out_dir / "ifeval.json").read_text(encoding = "utf-8"))
    keys = ("prompt_strict", "inst_strict", "prompt_loose", "inst_loose")
    return {
        "score": round(number = 100 * sum(result[key] for key in keys) / 4, ndigits = 2),
        "ifeval": {key: result[key] for key in keys},
    }


def bench_markdown(summary: dict) -> str:
    lines = [f"# {summary['model']} — {summary['bench']}", "", f"主指标 score：{summary['score']}（n = {summary['n']}）", ""]
    for key, value in summary.items():
        if key in ("bench", "model", "score", "n") or isinstance(value, dict):
            continue
        lines.append(f"- {key}：{value}")
    for key, value in summary.items():
        if isinstance(value, dict) and key not in ("card",):
            lines += ["", f"## {key}", "", "```json", json.dumps(obj = value, ensure_ascii = False, indent = 1), "```"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- 核对


def compare_logits(a: list | None, b: list | None) -> dict:
    """两组首步 [token, logit]：最大的是否同一个、前 5 个是否同一组、共同 token 上 logit 的最大差。"""
    if not a or not b:
        return {"available": False}
    ids_a = [int(token) for token, _ in sorted(a, key = lambda pair: -pair[1])]
    ids_b = [int(token) for token, _ in sorted(b, key = lambda pair: -pair[1])]
    values_a = {int(token): float(value) for token, value in a}
    values_b = {int(token): float(value) for token, value in b}
    shared = sorted(set(values_a) & set(values_b))
    return {
        "available": True,
        "top1_same": ids_a[0] == ids_b[0],
        "top5_same_set": set(ids_a) == set(ids_b),
        "max_abs_diff": round(number = max((abs(values_a[token] - values_b[token]) for token in shared), default = float("nan")), ndigits = 4),
    }


def vllm_first_logits(row: dict) -> list | None:
    """vLLM 结果行的首步 [token, logit]（vllm_generate.logprob_rows 的写法）。"""
    entries = row.get("logprobs")
    if not entries:
        return None
    first = entries[0]
    if isinstance(first, dict):
        return [[int(token), float(value)] for token, value in first.items()]
    return [[int(pair[0]), float(pair[1])] for pair in first]


def check(args, model: dict, name: str, prompter: Prompter, log) -> dict:
    """同一批请求分别用 vLLM 与 transformers 贪心生成，比较展开后的提示、首步 logits 与生成结果。"""
    bench = BENCHES[name]
    out_dir = Path(args.out_root) / model["label"] / name
    out_dir.mkdir(parents = True, exist_ok = True)
    requests = bench_requests(args = args, name = name, limit = args.check)
    vllm_rows, engine, mismatch = run_vllm(
        args = args,
        model = model,
        bench = bench,
        requests = requests,
        prompter = prompter,
        job_dir = Path(args.job_root) / f"check-{model['label']}-{name}".replace("@", "-"),
        log = log,
        check = True,
    )
    hf_rows, _ = run_hf(
        args = args,
        model = model,
        bench = bench,
        requests = requests,
        prompter = prompter,
        work_dir = out_dir,
        log = log,
        check = True,
    )
    rows = []
    for request in requests:
        v = vllm_rows[request["rid"]]
        h = hf_rows[request["rid"]]
        if h.get("error"):
            rows.append({"rid": request["rid"], "error": h["error"]})
            continue
        v_ids = [int(token) for token in v["token_ids"]]
        h_ids = [int(token) for token in h["token_ids"]]
        common = 0
        for a, b in zip(v_ids, h_ids):
            if a != b:
                break
            common += 1
        rows.append({
            "rid": request["rid"],
            "prompt_ids_same": v.get("prompt_token_ids") == h.get("prompt_token_ids"),
            "prompt_len": [v.get("prompt_len"), len(h.get("prompt_token_ids") or [])],
            "output_same": v_ids == h_ids,
            "common_prefix": common,
            "lengths": [len(v_ids), len(h_ids)],
            "first_logits": compare_logits(a = vllm_first_logits(row = v), b = h.get("first_logits")),
            "vllm": decode(prompter = prompter, ids = v_ids)[:300],
            "hf": decode(prompter = prompter, ids = h_ids)[:300],
        })
    ok = [row for row in rows if "error" not in row]
    summary = {
        "bench": name,
        "model": model["label"],
        "n": len(rows),
        "prompt_ids_same": sum(1 for row in ok if row["prompt_ids_same"]),
        "output_same": sum(1 for row in ok if row["output_same"]),
        "top1_same": sum(1 for row in ok if row["first_logits"].get("top1_same")),
        "top5_same_set": sum(1 for row in ok if row["first_logits"].get("top5_same_set")),
        "max_first_logit_diff": max((row["first_logits"]["max_abs_diff"] for row in ok if row["first_logits"]["available"]), default = None),
        "prompt_len_mismatch_vs_prepared": mismatch,
        "vllm_engine": engine,
        "rows": rows,
    }
    write_json(path = out_dir / "check.json", data = summary)
    log(
        f"核对 {model['label']} {name}：{len(ok)} 条，提示相同 {summary['prompt_ids_same']}，输出相同 {summary['output_same']}，"
        f"首步 top1 相同 {summary['top1_same']}、top5 同组 {summary['top5_same_set']}，首步 logits 最大差 {summary['max_first_logit_diff']}"
    )
    return summary


# ---------------------------------------------------------------- 汇总表


# 汇总表中另列的分项（summary.json 有这个字段时才列）：评测集 → [(字段, 行名, 指标说明)]
EXTRA_ROWS = {
    "mmmu": [("final_first_acc", "mmmu（结尾答案）", "acc（选择题先取回答结尾明确写出的答案，找不到时用官方规则；开放题同官方）")],
}


def cap_note(name: str, summaries: dict) -> str:
    """汇总表的生成上限说明。各模型的结果都用现在的上限时写「生成上限 81,920（模型卡建议）」；有结果按旧上限运行时注明：
    没有回答写到旧上限的，与按现在的上限运行在统计上相同；有回答写到旧上限的，注明条数（要用 --redo 整项重跑）。"""
    bench = BENCHES[name]
    current = f"生成上限 {bench.max_tokens:,}（{bench.max_tokens_source}）" if bench.max_tokens_source else f"生成上限 {bench.max_tokens:,}"
    old = []
    for label, summary in summaries.items():
        value = summary.get("max_tokens")
        if value == bench.max_tokens:
            continue
        capped = summary.get("capped")
        if value is None:
            old.append(f"{label} 未记录上限")
        elif capped == 0:
            old.append(f"{label} 按旧上限 {value:,} 运行，没有回答写到上限")
        else:
            count = "写到上限的条数未记录" if capped is None else f"{capped} 条写到上限"
            old.append(f"{label} 按旧上限 {value:,} 运行，{count}，待重跑")
    return current + (f"（{'；'.join(old)}）" if old else "")


# 汇总表分两张：识图与视频（输入不经过 projector）、语音与音视频。原版 Qwen3.5-2B 不能接收音频，ref 在两张表中是不同的
# 模型，名称分开写清楚；标签名与目录名不变。
VISION_KINDS = ("image", "video")
AUDIO_KINDS = ("audio", "av")
# 已知运行的说明：运行名 → (名称, 说明)
KNOWN_RUNS = {
    "c-frmix-kl32tail-lr1e-6-full": (
        "#80（c-frmix 回放，语言模型峰值学习率 1e-6）",
        "从 #80 起点出发放开语言模型，混入 c-frmix 回放（KL损失（top-32，replay）加尾部项），语言模型峰值学习率 1e-6，"
        "在 v2b 训练清单上训练一整轮（317,483 步）",
    ),
}


def audio_only(label: str) -> bool:
    """只评测语音、音视频的模型标签：语言模型为原版、只换 projector 的模型在识图、视频上与原始 Qwen3.5-2B 相同。"""
    return label.startswith(PROJ_ONLY_PREFIX)


def model_name(label: str, group: str) -> tuple:
    """(汇总表中的名称, 表下的说明)。group 为 vision（识图、视频）或 audio（语音、音视频）。"""
    if label == "ref":
        if group == "vision":
            return "原始 Qwen3.5-2B", "原始的 Qwen3.5-2B（语言模型与视觉塔都是原版；识图、视频的输入不经过 projector）"
        return (
            "#80 起点（原始语言模型 + 只训练 2,700 步的 projector）",
            "原始 Qwen3.5-2B 的语言模型（冻结），加上以续写格式只训练 projector 2,700 步的检查点（#71 的 v2b-2b-cpt77-projector），"
            "即 #80 放开语言模型时的起点",
        )
    run, _, step = label.partition("@")
    if label.startswith(PROJ_ONLY_PREFIX):
        return (
            f"只训练 projector 的整轮 2B（#61 v2b-2b 第 {int(step):,} 步，语言模型冻结）",
            f"原始 Qwen3.5-2B 的语言模型（冻结，不换），projector 为 #61 用 v2b 训练清单只训练 projector 一整轮的第 {int(step):,} 步"
            "（对话格式：用户回合为音频加指令 \"Transcribe the audio.\"，助手回合为转写）",
        )
    name, description = KNOWN_RUNS.get(run, (run, f"--runs-root 下 v2b-2b-cpt77-{run} 的运行"))
    name = f"{name}第 {int(step):,} 步" if name.endswith("）") else f"{name} 第 {int(step):,} 步"
    if group == "vision":
        return name, f"{description}，取第 {int(step):,} 步的检查点；语言模型换成该检查点（识图、视频的输入不经过 projector）"
    return name, f"{description}，取第 {int(step):,} 步的检查点；语言模型与 projector 都换成该检查点"


def bench_table(out_root: Path, labels: list, benches: list, group: str) -> tuple:
    """一张表：每个评测集一行，各模型一列（列名为 model_name 的名称），识图与视频另加模型卡一列；返回 (文字, 分数)。"""
    vision = group == "vision"
    names = [model_name(label = label, group = group)[0] for label in labels]
    header = "| 评测集 | 主指标 | " + " | ".join(names) + " |" + (" 模型卡（思考 / 非思考） |" if vision else "")
    lines = [header, "|" + " --- |" * (len(labels) + 2 + (1 if vision else 0))]
    data = {}
    for name in benches:
        summaries = {}
        for label in labels:
            path = Path(out_root) / label / name / "summary.json"
            if path.exists():
                summaries[label] = json.loads(s = path.read_text(encoding = "utf-8"))
        cells = []
        for label in labels:
            if label in summaries:
                summary = summaries[label]
                data.setdefault(name, {})[label] = summary["score"]
                cells.append("" if summary["score"] is None else f"{summary['score']}")
            else:
                cells.append("—")
        card = CARD.get(name)
        card_text = "" if card is None else f"{card['thinking']} / {card['nothink'] if card['nothink'] is not None else '--'}"
        metric = f"{METRIC.get(name, 'acc')}；{cap_note(name = name, summaries = summaries)}"
        lines.append(f"| {name} | {metric} | " + " | ".join(cells) + " |" + (f" {card_text} |" if vision else ""))
        for key, row_name, row_metric in EXTRA_ROWS.get(name, []):
            if any(key in summary for summary in summaries.values()):
                values = [summaries[label].get(key) if label in summaries else None for label in labels]
                for label, value in zip(labels, values):
                    if value is not None:
                        data.setdefault(f"{name}:{key}", {})[label] = value
                cells = ["—" if value is None else f"{value}" for value in values]
                lines.append(f"| {row_name} | {row_metric} | " + " | ".join(cells) + " |" + ("  |" if vision else ""))
    notes = []
    for label in labels:
        name, description = model_name(label = label, group = group)
        notes.append(f"- {name}（标签 {label}）：{description}。")
    return "\n".join(lines) + "\n\n" + "\n".join(notes) + "\n", data


def summary_table(out_root: Path, labels: list, benches: list) -> tuple:
    """两张表：识图与视频（只测语音、音视频的标签不列），语音与音视频（表前注明原版 Qwen3.5-2B 不能接收音频）。"""
    parts = []
    data = {}
    vision = [name for name in benches if BENCHES[name].kind in VISION_KINDS]
    audio = [name for name in benches if BENCHES[name].kind in AUDIO_KINDS]
    if vision:
        vision_labels = [label for label in labels if not audio_only(label = label)]
        text, scores = bench_table(out_root = out_root, labels = vision_labels, benches = vision, group = "vision")
        parts.append("## 识图与视频\n\n" + text)
        data.update(scores)
    if audio:
        text, scores = bench_table(out_root = out_root, labels = labels, benches = audio, group = "audio")
        parts.append("## 语音与音视频\n\n原版 Qwen3.5-2B 不能接收音频。\n\n" + text)
        data.update(scores)
    return "\n".join(parts), data


def discovered(out_root: Path, labels: list, benches: list) -> tuple:
    """汇总用的模型与评测集：本次指定的，加上结果目录中已有 <标签>/<评测集>/summary.json 的（另存的 <评测集>.cap<上限>
    目录不读）。模型的顺序为 ref、其他运行、只训练 projector 的模型（同一类中本次指定的在前，其余按名称），与本次指定的
    顺序无关，单独评测一个模型后汇总表的列不变；评测集按 BENCHES 的顺序。"""
    found_labels = []
    found_benches = set()
    root = Path(out_root)
    if root.exists():
        for directory in sorted(root.iterdir()):
            if not directory.is_dir():
                continue
            names = [name for name in BENCHES if (directory / name / "summary.json").exists()]
            if names:
                found_labels.append(directory.name)
                found_benches.update(names)
    all_labels = list(labels) + [label for label in found_labels if label not in labels]
    all_labels.sort(key = lambda label: 0 if label == "ref" else 2 if audio_only(label = label) else 1)
    all_benches = [name for name in BENCHES if name in benches or name in found_benches]
    return all_labels, all_benches


def write_summary(args, labels: list, benches: list) -> None:
    labels, benches = discovered(out_root = args.out_root, labels = labels, benches = benches)
    table, data = summary_table(out_root = args.out_root, labels = labels, benches = benches)
    Path(args.out_root).mkdir(parents = True, exist_ok = True)
    (Path(args.out_root) / "summary.md").write_text(data = "# 多模态评测汇总（任务 #72）\n\n" + table, encoding = "utf-8")
    models = {}
    for group in ("vision", "audio"):
        shown = [label for label in labels if group == "audio" or not audio_only(label = label)]
        models[group] = {label: model_name(label = label, group = group)[0] for label in shown}
    write_json(
        path = Path(args.out_root) / "summary.json",
        data = {"labels": labels, "benches": benches, "models": models, "scores": data, "card": CARD},
    )


# ---------------------------------------------------------------- 入口


def parse_args(argv: list | None = None) -> argparse.Namespace:
    work = Path(os.environ.get("WORK_DIR", "/home/luoxiao/workspace/qwen3.5-asr-work"))
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", required = True, help = "逗号分隔的模型标签：ref、<运行>@<步数>、proj-only-2b@<步数>")
    parser.add_argument("--benches", default = ",".join(mm_bench.DEFAULT_ORDER), help = "逗号分隔：" + ",".join(BENCHES))
    parser.add_argument("--model-dir", default = REPO / "qwen3.5-2b-mllm", type = Path, help = "融合模型目录")
    parser.add_argument("--runs-root", default = Path("/mnt/f/models/qwen3.5-asr/c71-runs"), type = Path)
    parser.add_argument(
        "--proj-only-root",
        default = work / "data" / "T61" / "v2b-2b",
        type = Path,
        help = "proj-only-2b@<步数> 的检查点目录（#61 只训练 projector 的整轮 2B）",
    )
    parser.add_argument("--ref-projector", default = work / "data" / "T71l" / "init" / "v2b-2b-cpt77-projector" / "checkpoint-0002700" / "projector.safetensors", type = Path)
    parser.add_argument("--data-root", default = Path("/mnt/f/models/qwen3.5-asr/dataset/eval"), type = Path, help = "评测集镜像目录（只读）")
    parser.add_argument("--prep-root", default = Path("/mnt/virtualDisk/tmp/T72/prep"), type = Path)
    parser.add_argument("--raw-root", default = Path("/mnt/virtualDisk/tmp/T72/raw"), type = Path)
    parser.add_argument("--job-root", default = Path("/mnt/virtualDisk/tmp/T72/jobs"), type = Path, help = "vLLM 任务目录")
    parser.add_argument("--tmp-root", default = work / "tmp" / "T72", type = Path, help = "导出的模型目录（vllm-full/）与容器 HOME（vllm-home/）")
    parser.add_argument("--out-root", default = work / "data" / "T72", type = Path)
    parser.add_argument("--gpu-lock", default = work / "gpu.lock", type = Path)
    parser.add_argument("--busy-mib", default = 3000, type = int, help = "已用显存超过这么多 MiB 时等待（其他程序占着 GPU）")
    parser.add_argument("--py-hf", default = work / "envs" / "mllm-train" / "bin" / "python", type = Path, help = "核对时 transformers 一侧的 python（有 flash-linear-attention）")
    parser.add_argument("--py-audio", default = work / "envs" / "mllm-eval" / "bin" / "python", type = Path, help = "纯音频核对时 transformers 一侧的 python（有 soundfile）")
    parser.add_argument("--py-ifeval", default = Path("/home/luoxiao/.miniconda3/envs/py3.12/bin/python"), type = Path, help = "IFEval 打分的 python（langdetect、nltk）")
    parser.add_argument("--image", default = "vllm/vllm-openai:nightly-x86_64")
    parser.add_argument("--gpu-memory-utilization", default = 0.9, type = float, help = "识图、视频（vLLM 做多模态内存估计）")
    parser.add_argument("--gpu-memory-utilization-unprofiled", default = 0.8, type = float, help = "音频、音视频（不做多模态内存估计，给编码器留出余量）")
    parser.add_argument("--max-num-batched-tokens", default = 16384, type = int)
    parser.add_argument("--max-inflight-image", default = 128, type = int)
    parser.add_argument("--max-inflight-video", default = 24, type = int, help = "视频请求同时交给 vLLM 的条数（每条的像素张量在内存中约 0.6 GB）")
    parser.add_argument("--max-inflight-audio", default = 128, type = int)
    parser.add_argument("--max-inflight-av", default = 16, type = int)
    parser.add_argument("--workers", default = 12, type = int, help = "准备数据的进程数")
    parser.add_argument("--limit", default = None, type = int, help = "每个评测集只做前这么多条请求（冒烟测试）")
    parser.add_argument("--check", default = 0, type = int, help = "大于 0 时只做 vLLM 与 transformers 的核对（每个评测集前这么多条）")
    parser.add_argument("--check-max-tokens", default = 64, type = int)
    parser.add_argument("--keep-job", action = "store_true")
    parser.add_argument("--keep-export", action = "store_true", help = "做完一个模型后保留导出的模型目录")
    parser.add_argument("--prepare-only", action = "store_true")
    parser.add_argument("--skip-prepare", action = "store_true")
    parser.add_argument("--summary-only", action = "store_true")
    parser.add_argument("--dry-run", action = "store_true")
    parser.add_argument(
        "--redo",
        action = "store_true",
        help = "整项重跑：已有结果中有回答写到旧的生成上限，或题数范围与现在的不同时，先把结果目录另存为 <评测集>.cap<旧上限> 再评测",
    )
    return parser.parse_args(args = argv)


# ---------------------------------------------------------------- 整项重跑（--redo）


def read_summary(out_dir: Path) -> dict | None:
    path = Path(out_dir) / "summary.json"
    return json.loads(s = path.read_text(encoding = "utf-8")) if path.exists() else None


def needs_redo(summary: dict, name: str, limit: int | None) -> bool:
    """一项结果要不要整项重跑：题数范围（limit）与现在的不同，或者生成上限（max_tokens）与现在的不同、且有回答写到了旧上限
    （capped 大于 0）。没有回答写到旧上限的结果与按现在的上限运行在统计上相同。"""
    if summary.get("limit") != limit:
        return True
    return summary.get("max_tokens") != BENCHES[name].max_tokens and summary.get("capped") != 0


def bench_needs_redo(out_root: Path, labels: list, name: str, limit: int | None) -> bool:
    """按评测集判断：本次指定的模型中只要有一个的结果要重跑，这个评测集的各模型都按现在的上限重跑，模型之间设置相同。"""
    for label in labels:
        summary = read_summary(out_dir = Path(out_root) / label / name)
        if summary is not None and needs_redo(summary = summary, name = name, limit = limit):
            return True
    return False


def redo_backup(out_dir: Path, name: str, limit: int | None, bench_wide: bool) -> Path | None:
    """已有结果要整项重跑时返回另存的目录 <评测集>.cap<旧上限>，否则返回 None。bench_wide 为 bench_needs_redo 的结果：为真
    时这一项只要还不是现在的设置就重跑。没有结果、已是现在设置的结果都返回 None（重跑中断后再运行同一条命令，已经重跑完的
    项目跳过）。"""
    summary = read_summary(out_dir = out_dir)
    if summary is None:
        return None
    old = summary.get("max_tokens")
    if old == BENCHES[name].max_tokens and summary.get("limit") == limit:
        return None
    if not (bench_wide or needs_redo(summary = summary, name = name, limit = limit)):
        return None
    return Path(out_dir).with_name(f"{name}.cap{old if old is not None else 'unknown'}")


def redo_targets(args, labels: list, benches: list) -> dict:
    """{(模型, 评测集): 另存目录}：--redo 要另存后重跑的项目。"""
    limit = args.check or args.limit
    targets = {}
    for name in benches:
        bench_wide = bench_needs_redo(out_root = args.out_root, labels = labels, name = name, limit = limit)
        for label in labels:
            target = redo_backup(out_dir = Path(args.out_root) / label / name, name = name, limit = limit, bench_wide = bench_wide)
            if target is not None:
                targets[(label, name)] = target
    return targets


def redo_conflicts(args, labels: list, benches: list) -> list:
    """要另存的目录已经存在的项目（开始前检查，有就报错退出，不覆盖）。"""
    return [str(target) for target in redo_targets(args = args, labels = labels, benches = benches).values() if target.exists()]


def move_for_redo(out_dir: Path, target: Path | None, log) -> None:
    """把要整项重跑的结果目录整个改名另存为 target（不复制、不删除）；target 为 None 时不动。"""
    if target is None:
        return
    if target.exists():
        raise RuntimeError(f"另存目录 {target} 已经存在，不覆盖")
    Path(out_dir).rename(target = target)
    name = Path(out_dir).name
    log(f"{Path(out_dir).parent.name} {name}：原结果另存为 {target}，按生成上限 {BENCHES[name].max_tokens:,} 整项重跑")


def plan_text(args, labels: list, benches: list) -> str:
    skip = (
        "有模型的回答写到旧上限（或题数范围不同）的评测集，各模型的结果另存后重跑，其余已有 summary.json 的跳过"
        if getattr(args, "redo", False)
        else "已有 summary.json 的跳过"
    )
    lines = [f"计划（评测集 × 模型，按此顺序，还在准备的评测集往后排；{skip}；四类都用 vLLM 树外模型）："]
    redo = redo_targets(args = args, labels = labels, benches = benches) if getattr(args, "redo", False) else {}
    total = 0
    for name in benches:
        for label in labels:
            if audio_only(label = label) and BENCHES[name].kind in VISION_KINDS:
                lines.append(f"  {label:<40} {name:<16} {BENCHES[name].kind:<6} 不评测（只测语音、音视频）")
                continue
            out_dir = Path(args.out_root) / label / name
            done = (out_dir / "summary.json").exists()
            if done and (label, name) in redo:
                done = False
            minutes = 0 if done else MINUTES.get(name, 30)
            total += minutes
            lines.append(f"  {label:<40} {name:<16} {BENCHES[name].kind:<6} {'已完成' if done else f'约 {minutes} 分钟'}")
    lines.append(f"合计约 {total / 60:.1f} 小时（GPU；不含准备数据）")
    for prep in dict.fromkeys(mm_bench.prep_name(bench = name) for name in benches):
        prep_dir = Path(args.prep_root) / prep
        state = "未准备"
        if mm_prepare.is_done(prep_dir = prep_dir):
            done = json.loads(s = (prep_dir / mm_prepare.DONE).read_text(encoding = "utf-8"))
            state = "已准备（全部）" if done.get("limit") is None else f"只准备了前 {done['limit']} 题，会补齐"
        lines.append(f"  准备 {prep:<12} {state}")
    return "\n".join(lines)


def prepared(args, prep: str, limit: int | None) -> bool:
    """准备目录已经写完、且覆盖要做的范围（limit 为 None 时要求完整准备过）。"""
    prep_dir = Path(args.prep_root) / prep
    if not mm_prepare.is_done(prep_dir = prep_dir):
        return False
    done = json.loads(s = (prep_dir / mm_prepare.DONE).read_text(encoding = "utf-8"))
    return done.get("limit") is None or (limit is not None and limit <= done["limit"])


def start_prepare(args, preps: list, limit: int | None, log):
    """还没准备好的评测集交给一个后台的 mm_prepare 进程（只用 CPU），按评测顺序准备；GPU 先做已经准备好的。"""
    todo = [prep for prep in preps if not prepared(args = args, prep = prep, limit = limit)]
    if not todo:
        return None
    # 准备得快的先做（Belebele 几分钟；视频与音视频要解码上千段视频）
    todo.sort(key = lambda prep: PREP_RANK.get(prep, 0))
    command = [
        sys.executable, "-m", "pipeline.eval.mm_prepare",
        "--data-root", str(args.data_root),
        "--prep-root", str(args.prep_root),
        "--raw-root", str(args.raw_root),
        "--benches", ",".join(todo),
        "--workers", str(args.workers),
        "--model-dir", str(args.model_dir),
    ]
    if limit is not None:
        command += ["--limit", str(limit)]
    log_path = Path(args.out_root) / "prepare.log"
    log(f"后台准备 {','.join(todo)}（日志 {log_path}）")
    handle = open(file = log_path, mode = "a", encoding = "utf-8")
    return subprocess.Popen(args = command, cwd = REPO, stdin = subprocess.DEVNULL, stdout = handle, stderr = subprocess.STDOUT)


def next_bench(args, pending: list, limit: int | None, process, log) -> str:
    """按顺序取第一个已经准备好的评测集，GPU 不必等排在前面、还在准备的评测集。都没准备好时等后台准备；准备进程已经
    结束时按顺序取第一个（由 wait_prepared 报错，记为失败）。"""
    announced = False
    while True:
        for name in pending:
            if args.skip_prepare or prepared(args = args, prep = mm_bench.prep_name(bench = name), limit = limit):
                return name
        if process is None or process.poll() is not None:
            return pending[0]
        if not announced:
            log(f"等后台准备（还没准备好：{','.join(dict.fromkeys(mm_bench.prep_name(bench = name) for name in pending))}）")
            announced = True
        time.sleep(30)


def wait_prepared(args, prep: str, limit: int | None, process, log) -> None:
    """等后台准备写完 prep；准备进程已经结束而 prep 仍没有写完时报错（这一项记为失败）。"""
    announced = False
    while not prepared(args = args, prep = prep, limit = limit):
        if process is None or process.poll() is not None:
            raise RuntimeError(f"{prep} 没有准备好（后台准备进程已结束，见 {Path(args.out_root) / 'prepare.log'}）")
        if not announced:
            log(f"等后台准备 {prep}")
            announced = True
        time.sleep(30)


def main(argv: list | None = None) -> int:
    args = parse_args(argv = argv)
    labels = [label for label in args.models.split(",") if label]
    benches = [name for name in args.benches.split(",") if name]
    unknown = [name for name in benches if name not in BENCHES]
    if unknown:
        raise SystemExit(f"未知的评测集：{unknown}")
    if args.redo:
        if args.check:
            raise SystemExit("--redo 不能与 --check 同用")
        conflicts = redo_conflicts(args = args, labels = labels, benches = benches)
        if conflicts:
            raise SystemExit(f"另存目录已经存在，不覆盖：{conflicts}")
    if args.dry_run:
        print(plan_text(args = args, labels = labels, benches = benches))
        return 0
    Path(args.out_root).mkdir(parents = True, exist_ok = True)
    log = log_to(path = Path(args.out_root) / "mm_local.log")
    if args.summary_only:
        write_summary(args = args, labels = labels, benches = benches)
        return 0
    limit = args.check or args.limit
    preps = list(dict.fromkeys(mm_bench.prep_name(bench = name) for name in benches))
    process = None if args.skip_prepare else start_prepare(args = args, preps = preps, limit = limit, log = log)
    if args.prepare_only:
        return 0 if process is None else process.wait()
    try:
        return run_all(args = args, labels = labels, benches = benches, limit = limit, process = process, log = log)
    except Stop as stop:
        log(f"{stop}，停止（已完成的项目保留，下次运行时跳过）")
        if process is not None and process.poll() is None:
            process.terminate()
        return 128 + stop.signum


def run_all(args, labels: list, benches: list, limit: int | None, process, log) -> int:
    def on_signal(signum, frame):
        raise Stop(signum = signum)

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, on_signal)
    prompter = Prompter(model_dir = args.model_dir)
    models = {label: resolve_model(label = label, args = args) for label in labels}
    # 启动时已经存在的导出目录可能是另一个同时运行的驱动程序在用（例如正式评测旁的冒烟测试），结束时只删除本次新导出的
    existing = {label for label, model in models.items() if Path(model["export"]).exists()}
    failures = []
    # --redo 要另存后重跑的项目，开始时一次定下（某个模型重跑完之后不影响同一评测集其他模型的判断）
    redo = redo_targets(args = args, labels = labels, benches = benches) if args.redo else {}
    # 评测集在外层、模型在内层：每做完一个评测集，两个模型的结果就可以比较
    pending = list(benches)
    while pending:
        name = next_bench(args = args, pending = pending, limit = limit, process = process, log = log)
        pending.remove(name)
        for label in labels:
            model = models[label]
            out_dir = Path(args.out_root) / label / name
            if audio_only(label = label) and BENCHES[name].kind in VISION_KINDS:
                log(f"{label} {name}：只训练 projector 的模型只评测语音、音视频，跳过")
                continue
            if args.redo:
                move_for_redo(out_dir = out_dir, target = redo.get((label, name)), log = log)
            marker = out_dir / ("check.json" if args.check else "summary.json")
            if marker.exists():
                log(f"{label} {name}：已有 {marker.name}，跳过")
                continue
            out_dir.mkdir(parents = True, exist_ok = True)
            item_log = log_to(path = out_dir / "run.log")
            try:
                if not args.skip_prepare:
                    wait_prepared(args = args, prep = mm_bench.prep_name(bench = name), limit = limit, process = process, log = item_log)
                with GpuLock(path = args.gpu_lock, busy_mib = args.busy_mib, log = item_log):
                    if args.check:
                        check(args = args, model = model, name = name, prompter = prompter, log = item_log)
                    else:
                        evaluate(args = args, model = model, name = name, prompter = prompter, log = item_log)
            except Stop:
                raise
            except Exception as error:  # 单项失败不影响其他项
                failures.append((label, name, f"{type(error).__name__}: {error}"))
                item_log(f"失败：{type(error).__name__}: {error}\n{traceback.format_exc()}")
        if not args.check:
            write_summary(args = args, labels = labels, benches = benches)
    if not args.keep_export:
        from pipeline.eval import mm_vllm

        for label, model in models.items():
            if label in existing:
                log(f"{model['export']} 在启动时已经存在，保留（可能有其他驱动程序在用）")
            elif Path(model["export"]).exists():
                mm_vllm.remove_export(export_dir = model["export"], log = log)
    if process is not None and process.poll() is None:
        log("等后台准备进程结束")
        process.wait()
    for label, name, error in failures:
        log(f"失败的项目：{label} {name}：{error[:300]}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
