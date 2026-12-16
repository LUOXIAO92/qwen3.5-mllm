"""在 vLLM 容器中运行的多模态生成程序（任务 #72，由 pipeline/eval/mm_vllm.py 启动）。

    python3 -m pipeline.eval.mm_vllm_worker --job-dir <任务目录>

载入完整的融合模型（架构 Qwen3_5MLLMForConditionalGeneration，树外模型 pipeline/eval/vllm_mllm.py，以 vLLM general
plugin 登记；trust_remote_code 用于载入融合模型的配置与 processor）。每条请求除了提示的 token id 之外还带图片、视频、
音频或音视频，由 vLLM 的多模态处理完成预处理、编码与位置计算。采样、同时生成的条数、结果的写法都沿用
vllm_generate 的函数（sampling_params、generate_all、inflight_limit）。

任务目录（mm_vllm 写好）：
- job.json：vllm_generate 的各项设置，另有 limit_mm_per_prompt（每条最多几张图、几段视频 / 音频 / 音视频）、
  mm_processor_kwargs（交给预处理的参数，例如 cap_pixels_per_frame）、skip_mm_profiling（音频与音视频为真）、
  return_prompt_ids（结果中写出 vLLM 展开后的提示 token id，用来与 transformers 核对）、loop_check_every（大于 0 时生成中
  检测循环并提前结束，每条每多生成这么多 token 判定一次，见 pipeline/eval/loop_stop.py；不给或为 0 时不检测）、
  loop_near_wait（检测循环时必须给：近似循环判出后再等的 token 数 N，由用户确定）、llm_repeat（可选，{"start", "every"}：
  检测循环时另加 LLM 重复判定，请求写到 <任务目录>/llm/requests/，由宿主机转发，见 pipeline/eval/llm_repeat.py）；
- requests.jsonl：每行 {"index", "seed", "prompt_token_ids", "max_tokens"，可选 "images"（图片文件路径的列表，按提示中
  <|image_pad|> 的顺序）、"video"（{"frames": .npy 路径, "meta": 元数据}）、"audio"（16 kHz 单声道 FLAC 路径）、
  "av"（{"frames", "audio", "meta"}，mm_media.prepare_av 写出的文件）、"logprobs"}。图片和视频文件已经缩放好
  （pipeline/eval/mm_media.py），预处理不再改变它们的尺寸；视频已经取好帧（do_sample_frames = False）。音频优先用 torchcodec
  解码，缺少 torchcodec 或解码失败时回退到 soundfile（与宿主机读出的 16 kHz 单声道 float32 波形一致）。

输出：results.jsonl（每行 {"index", "token_ids", "finish_reason", "prompt_len"，可选 "prompt_token_ids"、"logprobs"、
"loop_kind"、"loop_onset"、"loop_armed_at"}；检测循环时 finish_reason 可以是 "loop"）与 engine.json（最后写，有它表示
全部完成；检测循环时另有 loop_check：判定间隔、N、判定次数、判定用时、原样循环与近似循环各停了几条）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from pipeline.eval.vllm_generate import (
    STOP_TOKENS,
    generate_all,
    inflight_limit,
    logprob_rows,
    read_job,
    sampling_params,
    write_atomic,
)


def check_model_tokenizer(model: str, stop_ids: list) -> None:
    """与 vllm_generate.check_model_tokenizer 相同（#77 的分词检查与结束符编号），只是显式 trust_remote_code = False：
    融合模型目录的 tokenizer_config.json 带 auto_map（processor 的 remote code），不写时 transformers 会停下来询问。"""
    from transformers import AutoTokenizer

    from pipeline.tokenizer_fix import check_tokenizer

    tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path = model, trust_remote_code = False)
    check_tokenizer(tokenizer = tokenizer, source = model)
    found = [tokenizer.convert_tokens_to_ids(token) for token in STOP_TOKENS]
    if list(found) != list(stop_ids):
        raise RuntimeError(f"{model} 的结束符 {found} 与任务的 stop_token_ids {stop_ids} 不同")


def load_images(paths: list) -> list:
    from PIL import Image

    images = []
    for path in paths:
        with Image.open(fp = path) as handle:
            images.append(handle.convert(mode = "RGB"))
    return images


def load_video(video: dict) -> tuple:
    """(帧数组（帧数, 高, 宽, 3）uint8, 元数据)：vLLM 对 Qwen3-VL 视频接受 (数组, 元数据) 的二元组。"""
    import numpy as np

    frames = np.load(file = video["frames"])
    return frames, dict(video["meta"])


TARGET_SAMPLE_RATE = 16000


def _resample_audio(waveform, orig_sr: int, target_sr: int, path: str):
    """将 1D float32 波形从 orig_sr 重采样到 target_sr（优先 scipy，其次 torchaudio）。"""
    import math

    import numpy as np

    try:
        from scipy.signal import resample_poly

        divisor = math.gcd(orig_sr, target_sr)
        resampled = resample_poly(
            x = waveform,
            up = target_sr // divisor,
            down = orig_sr // divisor,
        )
        return np.ascontiguousarray(a = resampled, dtype = np.float32)
    except ImportError:
        pass
    try:
        import torch
        import torchaudio.functional as torchaudio_f

        tensor = torch.from_numpy(np.ascontiguousarray(a = waveform, dtype = np.float32))
        resampled = torchaudio_f.resample(
            waveform = tensor,
            orig_freq = int(orig_sr),
            new_freq = int(target_sr),
        )
        return np.ascontiguousarray(a = resampled.numpy(), dtype = np.float32)
    except ImportError as error:
        raise RuntimeError(
            f"{path} 采样率为 {orig_sr} Hz（需要 {target_sr} Hz），但缺少 scipy 与 torchaudio 无法重采样",
        ) from error


def load_audio(path: str):
    """读取音频为 16 kHz 单声道 1D contiguous float32 numpy 波形。

    优先使用 torchcodec.decoders.AudioDecoder；若未安装 torchcodec 或解码失败，则回退到
    soundfile.read（多声道取均值单声道；非 16 kHz 时尝试用 scipy 或 torchaudio 重采样）。
    """
    import numpy as np

    torchcodec_error: Exception | None = None
    try:
        from torchcodec.decoders import AudioDecoder

        samples = AudioDecoder(
            source = path,
            sample_rate = TARGET_SAMPLE_RATE,
            num_channels = 1,
        ).get_all_samples()
        waveform = samples.data.squeeze(dim = 0).contiguous().numpy()
        result = np.ascontiguousarray(a = waveform, dtype = np.float32)
        return result.reshape(-1) if result.ndim > 1 else result
    except Exception as error:
        torchcodec_error = error

    try:
        import soundfile as sf
    except ImportError as sf_error:
        raise RuntimeError(
            f"读取音频 {path} 失败：torchcodec 不可用或解码出错（{torchcodec_error}），且未安装 soundfile",
        ) from sf_error

    waveform, sample_rate = sf.read(file = path, dtype = "float32", always_2d = True)
    if waveform.shape[1] > 1:
        mono = waveform.mean(axis = 1, dtype = np.float32)
    else:
        mono = waveform[:, 0]
    if int(sample_rate) != TARGET_SAMPLE_RATE:
        mono = _resample_audio(
            waveform = mono,
            orig_sr = int(sample_rate),
            target_sr = TARGET_SAMPLE_RATE,
            path = path,
        )
    result = np.ascontiguousarray(a = mono, dtype = np.float32)
    return result.reshape(-1) if result.ndim > 1 else result


def make_prompt(request: dict, mm_processor_kwargs: dict) -> dict:
    prompt = {"prompt_token_ids": list(request["prompt_token_ids"])}
    data = {}
    if request.get("images"):
        data["image"] = load_images(paths = request["images"])
    if request.get("video"):
        data["video"] = [load_video(video = request["video"])]
    if request.get("audio"):
        data["audio"] = [load_audio(path = request["audio"])]
    if request.get("av"):
        data["av"] = [dict(request["av"])]
    if data:
        prompt["multi_modal_data"] = data
        if mm_processor_kwargs:
            prompt["mm_processor_kwargs"] = dict(mm_processor_kwargs)
    return prompt


def run(job_dir: Path, log) -> None:
    job, requests = read_job(job_dir = job_dir)
    check_model_tokenizer(model = job["model"], stop_ids = job["stop_token_ids"])
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    options = {}
    if job.get("max_logprobs") is not None:
        options["max_logprobs"] = int(job["max_logprobs"])
    if job.get("logprobs_mode"):
        options["logprobs_mode"] = job["logprobs_mode"]
    start = time.perf_counter()
    # 推理精度 bfloat16（用户 12-11 确认）
    llm = LLM(
        model = job["model"],
        dtype = "bfloat16",
        gpu_memory_utilization = job["gpu_memory_utilization"],
        max_model_len = job["max_model_len"],
        max_num_seqs = job["max_num_seqs"],
        max_num_batched_tokens = job["max_num_batched_tokens"],
        enable_prefix_caching = False,
        generation_config = "vllm",
        seed = job["seed"],
        disable_log_stats = False,
        limit_mm_per_prompt = dict(job["limit_mm_per_prompt"]),
        mm_processor_cache_gb = 0,
        skip_mm_profiling = bool(job.get("skip_mm_profiling", False)),
        trust_remote_code = True,
        **options,
    )
    load_seconds = round(number = time.perf_counter() - start, ndigits = 1)
    cache = llm.llm_engine.vllm_config.cache_config
    kv_tokens = getattr(cache, "kv_cache_size_tokens", None)
    concurrency = getattr(cache, "kv_cache_max_concurrency", None)
    if concurrency is None:
        concurrency = (kv_tokens or job["max_model_len"]) / job["max_model_len"]
    max_inflight = inflight_limit(
        concurrency = concurrency,
        factor = job["inflight_factor"],
        explicit = job["max_inflight"],
        max_num_seqs = job["max_num_seqs"],
        count = len(requests),
    )
    log(
        f"vLLM {vllm.__version__} 载入 {load_seconds} 秒：KV 缓存 {kv_tokens} token，每条 {job['max_model_len']:,} token 时"
        f"同时放得下 {concurrency:.1f} 条；同时生成最多 {max_inflight} 条，共 {len(requests)} 条"
    )
    mm_processor_kwargs = job.get("mm_processor_kwargs") or {}
    loop_every = int(job.get("loop_check_every") or 0)
    generator = llm.llm_engine
    if loop_every > 0:
        from pipeline.eval.loop_stop import LoopStopEngine

        if job.get("loop_near_wait") is None:
            raise RuntimeError("job.json 没有 loop_near_wait（近似循环判出后再等的 token 数 N，由用户确定）")
        tokenizer = llm.get_tokenizer()

        def decode(ids):
            return tokenizer.decode(ids)

        llm_side = None
        if job.get("llm_repeat"):
            from pipeline.eval.llm_repeat import WorkerSide

            llm_side = WorkerSide(llm_dir = job_dir / "llm", start = int(job["llm_repeat"]["start"]), every = int(job["llm_repeat"]["every"]))
            log(f"LLM 重复判定：生成到 {llm_side.start} 个 token 起，每多 {llm_side.every} 个 token 判定一次（宿主机转发）")
        generator = LoopStopEngine(
            engine = llm.llm_engine,
            every = loop_every,
            near_wait = int(job["loop_near_wait"]),
            delta = RequestOutputKind.DELTA,
            llm = llm_side,
            decode = decode,
        )
        log(f"生成中检测循环：每多生成 {loop_every} 个 token 判定一次，近似循环判出后再等 {job['loop_near_wait']} 个 token")
    output_kind = RequestOutputKind.DELTA if loop_every > 0 else RequestOutputKind.FINAL_ONLY

    def make_params(request):
        return sampling_params(
            SamplingParams = SamplingParams,
            final_only = output_kind,
            job = job,
            seed = request["seed"],
            request = request,
        )

    def prompt_of(request):
        return make_prompt(request = request, mm_processor_kwargs = mm_processor_kwargs)

    by_index = {request["index"]: request for request in requests}
    extras = {}
    steps = int(job.get("logprob_steps", 1))
    return_ids = bool(job.get("return_prompt_ids"))

    def collect(index, output):
        request = by_index[index]
        ids = [int(token) for token in (output.prompt_token_ids or [])]
        extra = {"prompt_len": len(ids)}
        if return_ids:
            extra["prompt_token_ids"] = ids
        if getattr(output, "loop_kind", None) is not None:
            extra["loop_kind"] = output.loop_kind
            extra["loop_onset"] = int(output.loop_onset)
            if output.loop_armed_at is not None:
                extra["loop_armed_at"] = int(output.loop_armed_at)
        if getattr(output, "near_loop_exemptions", 0):
            extra["near_loop_exemptions"] = int(output.near_loop_exemptions)
        if getattr(output, "llm_checks", None):
            extra["llm_checks"] = output.llm_checks
        if request.get("logprobs") is not None:
            extra["logprobs"] = logprob_rows(entries = output.outputs[0].logprobs, steps = steps)
        extras[index] = extra

    start = time.perf_counter()
    results = generate_all(
        engine = generator,
        requests = requests,
        make_params = make_params,
        max_inflight = max_inflight,
        log = log,
        log_every = job.get("log_every", 60.0),
        make_prompt = prompt_of,
        collect = collect,
    )
    seconds = round(number = time.perf_counter() - start, ndigits = 1)
    lines = [
        json.dumps(obj = {"index": index, "token_ids": ids, "finish_reason": reason, **extras.get(index, {})})
        for index, (ids, reason) in sorted(results.items())
    ]
    write_atomic(path = job_dir / "results.jsonl", text = "\n".join(lines) + "\n")
    tokens = sum(len(ids) for ids, _ in results.values())
    prompt_tokens = sum(extra.get("prompt_len", 0) for extra in extras.values())
    engine = {
        "version": vllm.__version__,
        "kv_cache_tokens": kv_tokens,
        "max_concurrency": round(number = float(concurrency), ndigits = 2),
        "max_inflight": max_inflight,
        "flashinfer_sampler": os.environ.get("VLLM_USE_FLASHINFER_SAMPLER") != "0",
        "multimodal": True,
        "load_seconds": load_seconds,
        "seconds": seconds,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": tokens,
        "tokens_per_second": round(number = tokens / max(seconds, 1e-9), ndigits = 1),
    }
    if loop_every > 0:
        engine["loop_check"] = generator.stats()
    write_atomic(path = job_dir / "engine.json", text = json.dumps(obj = engine, indent = 1) + "\n")
    log(f"生成 {len(results)} 条，提示 {prompt_tokens} 个 token，生成 {tokens} 个 token，{seconds} 秒")


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job-dir", required = True, type = Path, help = "任务目录（job.json 与 requests.jsonl）")
    args = parser.parse_args(args = argv)

    def log(message):
        print(f"{time.strftime('%H:%M:%S')} {message}", flush = True)

    run(job_dir = args.job_dir, log = log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
