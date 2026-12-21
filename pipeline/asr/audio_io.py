"""音频与视频音轨读取、文本清理与通用批处理工具（CPU）。"""

import io
import json
import resource
import unicodedata
from pathlib import Path

import numpy as np
import torch

SAMPLE_RATE = 16000
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v"}


def raise_nofile(target: int = 65536) -> None:
    """将当前进程可打开文件描述符软上限提升至 65536，防止多线程并发读 16,384 条音频触发 Errno 24。"""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        wanted = target if hard == resource.RLIM_INFINITY else min(hard, target)
        if soft != resource.RLIM_INFINITY and soft < wanted:
            resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))
    except (ValueError, OSError):
        pass


def read_jsonl(path: Path) -> list[dict]:
    """读取 UTF-8 JSONL 文件，跳过空行。"""
    with open(file = path, mode = "r", encoding = "utf-8") as f:
        return [json.loads(s = line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """写出 UTF-8 JSONL 文件，自动创建父目录。"""
    path.parent.mkdir(parents = True, exist_ok = True)
    with open(file = path, mode = "w", encoding = "utf-8") as f:
        for row in rows:
            f.write(json.dumps(obj = row, ensure_ascii = False) + "\n")


def resolve_audio_path(audio_path: str, audio_root: Path) -> Path:
    """将相对 audio_path 解析到 audio_root 下，绝对路径保持不变。"""
    p = Path(audio_path)
    return p if p.is_absolute() else audio_root / p


def duration_batches(order: list, seconds: dict | list, max_items: int, max_seconds: float) -> list:
    """按补零后的时长把升序下标切成批。

    每批不超过 max_items 条；max_seconds 大于 0 时，批内「条数 × 最长时长」也不超过它。
    """
    batches, current = [], []
    for idx in order:
        if current and (
            len(current) >= max_items
            or (max_seconds > 0 and (len(current) + 1) * seconds[idx] > max_seconds)
        ):
            batches.append(current)
            current = []
        current.append(idx)
    if current:
        batches.append(current)
    return batches


def clean_text_for_alignment(text: str) -> str:
    """去掉标点、符号与控制字符，保留字母、组合音标、数字、CJK 与单词内撇号。"""
    chars = []
    for ch in str(text):
        cat = unicodedata.category(ch)
        if ch == "'" or not (cat.startswith("P") or cat.startswith("S") or cat.startswith("C")):
            chars.append(ch)
        else:
            chars.append(" ")
    return " ".join("".join(chars).split())


def _load_with_torchcodec(
    path: Path,
    offset_s: float | None,
    duration_s: float | None,
    sample_rate: int,
) -> np.ndarray:
    from torchcodec.decoders import AudioDecoder

    decoder = AudioDecoder(
        source = str(path),
        sample_rate = sample_rate,
        num_channels = 1,
    )
    if offset_s is None:
        samples = decoder.get_all_samples()
        data = samples.data.squeeze(dim = 0).numpy()
        if duration_s is not None:
            data = data[: round(float(duration_s) * sample_rate)]
    else:
        start = float(offset_s)
        stop = start + float(duration_s)
        samples = decoder.get_samples_played_in_range(
            start_seconds = start,
            stop_seconds = stop,
        )
        data = samples.data.squeeze(dim = 0).numpy()
    return data.astype(dtype = np.float32, copy = False)


def load_audio(
    path: str | Path,
    offset_s: float | None = None,
    duration_s: float | None = None,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """读取音频或视频音轨，转为单声道 float32；支持 offset_s / duration_s 内存虚拟截取。

    对常规音频先用 read_bytes 一次性整块读入内存再交给 soundfile 解码，避免 WSL 9P/NTFS 上
    libsndfile 逐帧随机寻址导致的十倍延迟。
    """
    path = Path(path)
    if offset_s is not None and duration_s is None:
        raise ValueError(f"提供 offset_s ({offset_s}) 时必须同时提供 duration_s")

    if path.suffix.lower() in VIDEO_EXTENSIONS:
        return _load_with_torchcodec(
            path = path,
            offset_s = offset_s,
            duration_s = duration_s,
            sample_rate = sample_rate,
        )

    try:
        import soundfile as sf

        buf = io.BytesIO(path.read_bytes())
        if offset_s is None:
            data, sr = sf.read(file = buf, dtype = "float32", always_2d = True)
            if duration_s is not None:
                data = data[: round(float(duration_s) * sr)]
        else:
            sr = sf.info(file = buf).samplerate
            buf.seek(0)
            data, sr = sf.read(
                file = buf,
                start = round(float(offset_s) * sr),
                frames = round(float(duration_s) * sr),
                dtype = "float32",
                always_2d = True,
            )
    except FileNotFoundError:
        raise
    except Exception:
        return _load_with_torchcodec(
            path = path,
            offset_s = offset_s,
            duration_s = duration_s,
            sample_rate = sample_rate,
        )

    mono = data.mean(axis = 1)
    if sr != sample_rate:
        try:
            import soxr

            mono = soxr.resample(mono, sr, sample_rate)
        except ImportError:
            try:
                import torchaudio

                wave = torch.from_numpy(mono).unsqueeze(dim = 0)
                wave = torchaudio.functional.resample(
                    waveform = wave,
                    orig_freq = sr,
                    new_freq = sample_rate,
                )
                mono = wave.squeeze(dim = 0).numpy()
            except ImportError:
                import librosa

                mono = librosa.resample(y = mono, orig_sr = sr, target_sr = sample_rate)
    return np.ascontiguousarray(mono, dtype = np.float32)
