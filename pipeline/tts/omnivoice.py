"""OmniVoice（k2-fsa/OmniVoice）TTS 封装：读取合成任务，支持声音克隆、声学设计与自动音色，输出 16 kHz 单声道 FLAC。

用法（在 envs/tts-omnivoice 环境中运行，GPU 命令需通过 flock 排队）::

    flock <工作目录>/gpu.lock python -m pipeline.tts.omnivoice \\
        --input jobs.jsonl --output-dir out/ --batch-size 16

支持的语言代码（项目语言代码 -> OmniVoice 语言 ID）::

    zh en ja ko de fr ru pt es it id ms th vi fil tr fa 与 OmniVoice 的 ID 相同；
    ar -> arb（OmniVoice 中的 Standard Arabic，直接传 ar 会不被识别而退化为不指定语言）

输入 JSONL，每行一个对象：

    - ``sample_id``：必填，输出文件名为 ``<sample_id>.flac``
    - ``text``：必填，已规范化的朗读稿，原样送入模型
    - ``lang``：必填，上述语言代码
    - ``ref_audio``、``ref_text``：克隆模式必填（参考音频路径与其文本），结果中 ``mode`` 记为 ``clone``
    - ``instruct``：可选，非空字符串，走 OmniVoice 声学设计模式（与 ``ref_audio`` 互斥），结果中 ``mode`` 记为 ``voice_design``
    - ``ref_audio`` 与 ``instruct`` 均缺省时走自动音色（随机音色），结果中 ``mode`` 记为 ``auto``
    - ``speed``：可选，正浮点数（如 ``0.72``、``0.82``、``1.35``）
    - ``seed``：可选，整数。同一批内取第一条的种子，批与批之间互不影响
    - 其余字段（``entry_id``、``voice_id``、``ref_lang`` 等）原样带入结果

输出：``<output-dir>/<sample_id>.flac`` 和 ``<output-dir>/results.jsonl``。
结果行包含输入的全部字段，另加 ``audio_path``、``duration_s``、``tts_model``、``mode``、
``status``（``ok`` 或 ``failed``）、``error``。吞吐统计以一行 JSON 写到标准错误。

文本规范化：OmniVoice 的 ``generate`` 默认 ``normalize_text = False``，本封装在
``synthesize_batch`` 中仍显式传入 ``normalize_text = False``，保证模型不再改动朗读稿。

环境：Python 3.11，torch 2.8.0+cu128（RTX 5090 / sm_120 可用），omnivoice 0.2.1
（上游仓库 ``uv pip install`` 安装，transformers >= 5.3）。
显存与吞吐（RTX 5090，fp16，num_step = 32，36 条冒烟句）：批量 16 时实时倍率约 10.8，显存峰值 3.4 GB；批量 36 时约 9.0，5.2 GB。
权重许可：CC-BY-NC（非商用，训练数据含 Emilia）；代码为 Apache-2.0。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torchaudio

try:
    import soundfile as sf
except ImportError:
    sf = None

from pipeline.text.langs import CHARS_PER_SECOND

MODEL_NAME = "k2-fsa/OmniVoice"
TARGET_SR = 16000
MODE_ORDER = ("clone", "voice_design", "auto")

SUPPORTED_LANGS = {
    "zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es",
    "it", "id", "ms", "th", "vi", "fil", "ar", "tr", "fa",
}


# 项目语言代码到 OmniVoice 语言 ID 的映射，只有阿拉伯语不同
LANG_MAP = {"ar": "arb"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description = "OmniVoice 批量克隆与声学设计合成")
    parser.add_argument("--input", required = True, help = "合成任务 JSONL")
    parser.add_argument("--output-dir", required = True, help = "FLAC 与 results.jsonl 的输出目录")
    parser.add_argument(
        "--batch-size",
        type = int,
        default = 16,
        help = "每批条数",
    )
    parser.add_argument(
        "--num-step",
        type = int,
        default = 32,
        help = "扩散步数（上游默认 32）",
    )
    parser.add_argument(
        "--seed",
        type = int,
        default = 0,
        help = "任务行没有 seed 时使用",
    )
    parser.add_argument("--model", default = MODEL_NAME, help = "模型名或本地路径")
    parser.add_argument("--device", default = "cuda:0")
    return parser.parse_args(args = argv)


def load_jobs(path: str) -> list[dict]:
    jobs = []
    with open(file = path, encoding = "utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                jobs.append(json.loads(s = line))
    return jobs


def resolve_job_mode(job: dict) -> str:
    """判定任务行所属的三种模式：clone / voice_design / auto。"""
    if job.get("ref_audio"):
        return "clone"
    instruct = job.get("instruct")
    if isinstance(instruct, str) and instruct.strip():
        return "voice_design"
    return "auto"


def validate_job(job: dict) -> str:
    """校验单条任务行；合法返回空串，否则返回错误原因。"""
    if job.get("lang") not in SUPPORTED_LANGS:
        return f"不支持的语言代码：{job.get('lang')}"
    ref_audio = job.get("ref_audio")
    ref_text = job.get("ref_text")
    instruct = job.get("instruct")
    if instruct is not None and not isinstance(instruct, str):
        return f"instruct 必须为字符串：{instruct!r}"
    has_instruct = isinstance(instruct, str) and bool(instruct.strip())
    if ref_audio and has_instruct:
        return "ref_audio 与 instruct 互斥，不能同时给出"
    if bool(ref_audio) != bool(ref_text):
        return "ref_audio 与 ref_text 必须同时给出"
    speed = job.get("speed")
    if speed is not None:
        if isinstance(speed, bool) or not isinstance(speed, (int, float)):
            return f"speed 必须为正数：{speed!r}"
        if not math.isfinite(float(speed)) or float(speed) <= 0.0:
            return f"speed 必须大于 0：{speed}"
    return ""


def build_mode_batches(jobs: list[dict], batch_size: int) -> list[list[dict]]:
    """严格按三种模式（clone / voice_design / auto）分组、组内按估计时长排序并切批。"""
    batches: list[list[dict]] = []
    for mode in MODE_ORDER:
        group = [job for job in jobs if resolve_job_mode(job = job) == mode]
        group.sort(key = lambda j: len(j["text"]) / CHARS_PER_SECOND.get(j["lang"], 10.0))
        for i in range(0, len(group), batch_size):
            batches.append(group[i : i + batch_size])
    return batches


def to_flac_16k(wave, sr: int, path: Path) -> float:
    """将模型输出转成 16 kHz 单声道 FLAC，返回时长（秒）。"""
    if sf is None:
        raise ImportError("缺少 soundfile，无法写出 FLAC 音频")
    tensor = torch.as_tensor(data = wave, dtype = torch.float32).reshape(1, -1)
    if sr != TARGET_SR:
        tensor = torchaudio.functional.resample(
            waveform = tensor,
            orig_freq = sr,
            new_freq = TARGET_SR,
        )
    audio = tensor.squeeze(dim = 0).clamp(min = -1.0, max = 1.0).numpy()
    sf.write(
        file = str(path),
        data = audio,
        samplerate = TARGET_SR,
        format = "FLAC",
        subtype = "PCM_16",
    )
    return len(audio) / TARGET_SR


def synthesize_batch(
    model,
    batch: list[dict],
    prompts: dict,
    num_step: int,
    seed: int,
) -> list:
    """合成一批同模式任务。clone 用缓存音色 prompt，voice_design 传 instruct，auto 走自动音色。"""
    modes = {resolve_job_mode(job = job) for job in batch}
    if len(modes) != 1:
        raise ValueError(f"同批任务不能混入不同模式：{sorted(modes)}")
    mode = next(iter(modes))
    texts = [job["text"] for job in batch]
    langs = [LANG_MAP.get(job["lang"], job["lang"]) for job in batch]
    torch.manual_seed(seed = seed)
    # 一批内不同模式不能混用同一次调用，调用方已按三种模式严格分批
    kwargs: dict = dict(
        text = texts,
        language = langs,
        num_step = num_step,
        # 关闭模型自带的文本规范化：朗读稿已由我们自己规范化，模型不得再改动
        normalize_text = False,
    )
    if mode == "clone":
        clone_prompts = [prompts.get((job.get("ref_audio"), job.get("ref_text"))) for job in batch]
        if all(p is not None for p in clone_prompts):
            kwargs["voice_clone_prompt"] = clone_prompts
    elif mode == "voice_design":
        kwargs["instruct"] = [job["instruct"] for job in batch]
    if any(job.get("speed") is not None for job in batch):
        kwargs["speed"] = [
            float(job["speed"]) if job.get("speed") is not None else None
            for job in batch
        ]
    return model.generate(**kwargs)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv = argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents = True, exist_ok = True)
    jobs = load_jobs(path = args.input)

    from omnivoice import OmniVoice

    model = OmniVoice.from_pretrained(
        pretrained_model_name_or_path = args.model,
        device_map = args.device,
        dtype = torch.float16,
    )
    sr = model.sampling_rate
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # 每个不同的（参考音频，参考文本）只编码一次
    prompts: dict = {}
    results: dict[str, dict] = {}
    todo = []
    for job in jobs:
        result = dict(job)
        result.update(
            tts_model = "omnivoice",
            audio_path = None,
            duration_s = None,
            status = "failed",
            error = None,
        )
        results[job["sample_id"]] = result
        err = validate_job(job = job)
        if err:
            result["error"] = err
            continue
        mode = resolve_job_mode(job = job)
        result["mode"] = mode
        ref_audio, ref_text = job.get("ref_audio"), job.get("ref_text")
        if mode == "clone" and (ref_audio, ref_text) not in prompts:
            try:
                prompts[(ref_audio, ref_text)] = model.create_voice_clone_prompt(
                    ref_audio = ref_audio,
                    ref_text = ref_text,
                )
            except Exception as exc:
                result["error"] = f"参考音频处理失败：{exc}"
                continue
        todo.append(job)

    # 严格按三种模式（clone / voice_design / auto）分别排序并切批
    batches = build_mode_batches(jobs = todo, batch_size = args.batch_size)

    audio_seconds = 0.0
    start = time.time()
    for group in batches:
        raw_seed = group[0].get("seed")
        seed = raw_seed if isinstance(raw_seed, int) and not isinstance(raw_seed, bool) else args.seed
        try:
            waves = synthesize_batch(
                model = model,
                batch = group,
                prompts = prompts,
                num_step = args.num_step,
                seed = seed,
            )
        except Exception as exc:
            for job in group:
                results[job["sample_id"]]["error"] = f"合成失败：{exc}"
            continue
        for job, wave in zip(group, waves):
            path = out_dir / f"{job['sample_id']}.flac"
            duration = to_flac_16k(wave = wave, sr = sr, path = path)
            result = results[job["sample_id"]]
            result.update(
                audio_path = str(path),
                duration_s = round(number = duration, ndigits = 3),
                status = "ok",
            )
            audio_seconds += duration
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.time() - start

    with open(file = out_dir / "results.jsonl", mode = "w", encoding = "utf-8") as f:
        for job in jobs:
            f.write(json.dumps(obj = results[job["sample_id"]], ensure_ascii = False) + "\n")

    peak_vram_gb = (
        round(number = torch.cuda.max_memory_allocated() / 2**30, ndigits = 2)
        if torch.cuda.is_available()
        else 0.0
    )
    stats = dict(
        n_jobs = len(jobs),
        n_ok = sum(r["status"] == "ok" for r in results.values()),
        batch_size = args.batch_size,
        num_step = args.num_step,
        audio_seconds = round(number = audio_seconds, ndigits = 2),
        gen_seconds = round(number = elapsed, ndigits = 2),
        realtime_factor = round(number = audio_seconds / elapsed, ndigits = 2) if elapsed > 0 else None,
        peak_vram_gb = peak_vram_gb,
    )
    print(json.dumps(obj = stats, ensure_ascii = False), file = sys.stderr)


if __name__ == "__main__":
    main()
