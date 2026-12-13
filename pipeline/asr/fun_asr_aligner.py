"""FunASR 强制打轴封装：支持 Fun-ASR-Nano/MLT CTC、SenseVoiceSmall CTC 与 fa-zh CIF 模式。

模型与模式：
- `--mode nano-ctc`：加载 ModelScope `FunAudioLLM/Fun-ASR-Nano-2512`（需 `--funasr-src` 指向 `src/Fun-ASR`），
  计算 50 层 SANM 编码器 + 5 层 `ctc_decoder` + `ctc.log_softmax`（帧移 60 ms），再用 `torchaudio.functional.forced_align`
  对齐给定参考文本，支持 `zh en ja` 3 种语言。
- `--mode mlt-ctc`：加载 `FunAudioLLM/Fun-ASR-MLT-Nano-2512`（需 `--funasr-src` 指向 `src/Fun-ASR`），
  同样以 60 ms CTC 对齐给定参考文本，支持 `zh en ja ko pt id ms th vi fil ar` 11 种项目语言。
- `--mode sensevoice-ctc`：加载 ModelScope `iic/SenseVoiceSmall`，在编码前拼接 4 个查询前缀帧，编码后切去
  前 4 帧（`encoder_out[:, 4:, :]` 与 `encoder_out_lens - 4`）消除 `0.24s` 右偏，再用 `ctc.log_softmax`（帧移 60 ms）
  和 `torchaudio.functional.forced_align` 对齐，支持 `zh en ja ko` 4 种项目语言。
- `--mode fa-zh`：加载 ModelScope `fa-zh`（`iic/speech_timestamp_prediction-v1-16k-offline`，`float32`），
  使用 `MonotonicAligner`（30 层 SANM + 3 倍升采样 `CifPredictorV3`，时间分辨率 20 ms）对中文音频与已知文本打轴，
  仅支持 `zh`。

环境：envs/asr-funasr-mlt（funasr 1.4.24、modelscope 1.40.2、torch 2.13.0、torchaudio 2.11.0）。

用法：
    python -m pipeline.asr.fun_asr_aligner --mode nano-ctc --input samples.jsonl --output aligned.jsonl \
        [--funasr-src /path/to/src/Fun-ASR] [--batch-size 16] [--max-batch-seconds 480] [--stats-json stats.json]

    python -m pipeline.asr.fun_asr_aligner --mode sensevoice-ctc --input samples.jsonl --output aligned.jsonl \
        [--batch-size 16] [--max-batch-seconds 480] [--stats-json stats.json]

    python -m pipeline.asr.fun_asr_aligner --mode fa-zh --input samples.jsonl --output aligned.jsonl \
        [--stats-json stats.json]
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from itertools import groupby
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torchaudio.functional as TAF
from torch.nn.utils.rnn import pad_sequence

from pipeline.asr.audio_io import (
    SAMPLE_RATE,
    clean_text_for_alignment,
    duration_batches,
    load_audio,
    read_jsonl,
    resolve_audio_path,
    write_jsonl,
)

DEFAULT_NANO_MODEL = "FunAudioLLM/Fun-ASR-Nano-2512"
DEFAULT_MLT_MODEL = "FunAudioLLM/Fun-ASR-MLT-Nano-2512"
DEFAULT_SENSEVOICE_MODEL = "iic/SenseVoiceSmall"
DEFAULT_FA_ZH_MODEL = "fa-zh"

ALIGNER_NAME_NANO = "fun-asr-nano-2512-ctc"
ALIGNER_NAME_MLT = "fun-asr-mlt-nano-2512-ctc"
ALIGNER_NAME_SENSEVOICE = "sensevoice-small-ctc"
ALIGNER_NAME_FA_ZH = "funasr-fa-zh"

CTC_FRAME_SECONDS = 0.06  # Fun-ASR-Nano/MLT 与 SenseVoiceSmall frontend frame_shift=10ms, lfr_n=6 -> 60ms
SENSEVOICE_PREFIX_FRAMES = 4

NANO_SUPPORTED_LANGS = {"zh", "en", "ja"}
SENSEVOICE_SUPPORTED_LANGS = {"zh", "en", "ja", "ko"}
MLT_SUPPORTED_LANGS = {
    "zh",
    "en",
    "ja",
    "ko",
    "pt",
    "id",
    "ms",
    "th",
    "vi",
    "fil",
    "ar",
}


def default_funasr_src() -> Path:
    """按 WORK_DIR 或仓库并列目录定位 src/Fun-ASR。"""
    work_dir = os.environ.get("WORK_DIR")
    if work_dir:
        return Path(work_dir) / "src" / "Fun-ASR"
    return Path(__file__).resolve().parents[3] / "qwen3.5-asr-work" / "src" / "Fun-ASR"


def resolve_cached_ms_dir(repo_subpath: str, fallback: str) -> str:
    """优先使用本地 ModelScope 缓存目录，否则返回模型 ID 或别名。"""
    local_cache = Path.home() / ".cache" / "modelscope" / "hub" / "models" / repo_subpath
    if local_cache.exists() and (local_cache / "model.pt").exists():
        return str(local_cache)
    return fallback


def pick_text(row: dict, text_field: str | None) -> str:
    """按指定字段或默认优先级提取参考文本。"""
    if text_field:
        return str(row.get(text_field) or "").strip()
    for field in ("text", "hypothesis", "original", "script"):
        val = row.get(field)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def merge_utf8_ctc_tokens(raw_items: list[tuple[int, float, float]], tokenizer) -> list[dict]:
    """合并因字节级 BPE 拆开的 UTF-8 不完整 token（解码含 U+FFFD），输出有效词/字级时间戳。"""
    tokens: list[dict] = []
    pending_ids: list[int] = []
    pending_start = 0.0
    pending_end = 0.0

    for tok_id, start_s, end_s in raw_items:
        if not pending_ids:
            pending_start = start_s
        pending_ids.append(tok_id)
        pending_end = end_s
        decoded = tokenizer.decode(pending_ids)
        if "\ufffd" in decoded:
            continue
        word = decoded.strip()
        if word:
            tokens.append(
                {
                    "word": word,
                    "start": round(number = float(pending_start), ndigits = 3),
                    "end": round(number = float(pending_end), ndigits = 3),
                }
            )
        pending_ids = []

    if pending_ids:
        word = tokenizer.decode(pending_ids).replace("\ufffd", "").strip()
        if word:
            tokens.append(
                {
                    "word": word,
                    "start": round(number = float(pending_start), ndigits = 3),
                    "end": round(number = float(pending_end), ndigits = 3),
                }
            )
    return tokens


def _spm_piece(tokenizer, tok_id: int) -> str:
    """读取 SentencePiece 原始词元（兼容带 sp 属性的真分词器与单测桩）。"""
    if hasattr(tokenizer, "_build_sentence_piece_processor") and getattr(tokenizer, "sp", None) is None:
        tokenizer._build_sentence_piece_processor()
    sp = getattr(tokenizer, "sp", None)
    if sp is not None:
        return str(sp.id_to_piece(int(tok_id)))
    res = tokenizer.ids2tokens([int(tok_id)])
    if isinstance(res, list):
        return str(res[0]) if res else ""
    return str(res)


def merge_spm_ctc_tokens(raw_items: list[tuple[int, float, float]], tokenizer) -> list[dict]:
    """合并 SenseVoiceSmall SentencePiece 子词（按 ▁ 分词，并合并连续英文 ASCII 字母子词）。"""
    tokens: list[dict] = []
    prev_ascii = False
    for tok_id, start_s, end_s in raw_items:
        piece = _spm_piece(tokenizer = tokenizer, tok_id = tok_id)
        if piece in ("<unk>", "<s>", "</s>", "▁", ""):
            prev_ascii = False
            continue
        has_prefix = piece.startswith("▁")
        clean = piece[1:] if has_prefix else piece
        if not clean:
            prev_ascii = False
            continue
        is_ascii_alpha = clean.isascii() and clean.isalpha()
        if not has_prefix and prev_ascii and is_ascii_alpha and tokens:
            tokens[-1]["word"] += clean
            tokens[-1]["end"] = round(number = float(end_s), ndigits = 3)
        else:
            tokens.append(
                {
                    "word": clean,
                    "start": round(number = float(start_s), ndigits = 3),
                    "end": round(number = float(end_s), ndigits = 3),
                }
            )
        prev_ascii = is_ascii_alpha
    return tokens


def align_ctc_logits(
    log_probs: torch.Tensor,
    text: str,
    tokenizer,
    blank_id: int,
    frame_seconds: float = CTC_FRAME_SECONDS,
    merge_fn: Callable[[list[tuple[int, float, float]], object], list[dict]] = merge_utf8_ctc_tokens,
) -> tuple[list[dict], str | None]:
    """用 torchaudio.functional.forced_align 将 CTC 帧对数概率对齐到给定文本。"""
    cleaned = clean_text_for_alignment(text = text)
    if not cleaned:
        return [], "empty_text"
    target_ids = [tid for tid in tokenizer.encode(cleaned) if tid != blank_id]
    if not target_ids:
        return [], "empty_target_ids"
    if log_probs.shape[0] < len(target_ids):
        return [], f"ctc_frames_too_short: {log_probs.shape[0]} < {len(target_ids)}"

    targets = torch.tensor(data = target_ids, dtype = torch.int64).unsqueeze(dim = 0)
    alignments, _ = TAF.forced_align(
        log_probs = log_probs.unsqueeze(dim = 0).cpu(),
        targets = targets,
        blank = blank_id,
    )
    raw_items: list[tuple[int, float, float]] = []
    for tok, group in groupby(iterable = enumerate(alignments[0].tolist()), key = lambda item: item[1]):
        if tok == blank_id:
            continue
        frames = [pos for pos, _ in group]
        start_s = frames[0] * frame_seconds
        end_s = (frames[-1] + 1) * frame_seconds
        raw_items.append((int(tok), start_s, end_s))

    tokens = merge_fn(raw_items, tokenizer)
    if not tokens:
        return [], "empty_alignment"
    return tokens, None


def encode_sensevoice_speech(
    model,
    speech: torch.Tensor,
    speech_lengths: torch.Tensor,
    langs: list[str],
    use_itn: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按 SenseVoiceSmall.inference 在特征前拼接 4 个查询帧，并在编码后切掉前 4 帧。"""
    device = speech.device
    batch_size = speech.shape[0]
    if len(langs) != batch_size:
        raise ValueError(f"langs 长度 ({len(langs)}) 与 batch_size ({batch_size}) 不一致")

    lid_ids = [[model.lid_dict.get(lang, 0)] for lang in langs]
    language_query = model.embed(torch.tensor(data = lid_ids, dtype = torch.long, device = device))
    textnorm_key = "withitn" if use_itn else "woitn"
    textnorm_query = model.embed(
        torch.tensor(data = [[model.textnorm_dict[textnorm_key]]], dtype = torch.long, device = device)
    ).repeat(batch_size, 1, 1)
    event_emo_query = model.embed(
        torch.tensor(data = [[1, 2]], dtype = torch.long, device = device)
    ).repeat(batch_size, 1, 1)

    prefixed = torch.cat(
        tensors = (language_query, event_emo_query, textnorm_query, speech),
        dim = 1,
    )
    prefixed_lengths = speech_lengths + SENSEVOICE_PREFIX_FRAMES

    encoder_out, encoder_out_lens = model.encoder(prefixed, prefixed_lengths)
    if isinstance(encoder_out, tuple):
        encoder_out = encoder_out[0]

    # 切掉开头 4 个查询前缀帧（language + event_emo(2) + textnorm），避免时间戳整体右偏 0.24s
    trimmed_out = encoder_out[:, SENSEVOICE_PREFIX_FRAMES:, :]
    trimmed_lens = encoder_out_lens - SENSEVOICE_PREFIX_FRAMES
    return trimmed_out, trimmed_lens


def merge_fazh_subwords(token_strs: list[str], timestamps_ms: list[list[int]]) -> list[dict]:
    """合并 fa-zh CharTokenizer 中的 @@ 英文子词并保留中文单字与数字时间戳。"""
    if len(token_strs) != len(timestamps_ms):
        raise ValueError(f"fa-zh token 数 ({len(token_strs)}) 与时间戳数 ({len(timestamps_ms)}) 不一致")

    tokens: list[dict] = []
    buf_text = ""
    buf_start: int | None = None

    for raw_tok, span in zip(token_strs, timestamps_ms):
        start_ms, end_ms = int(span[0]), int(span[1])
        if raw_tok in ("<s>", "</s>", "<unk>", "<OOV>"):
            if buf_text and buf_start is not None:
                tokens.append(
                    {
                        "word": buf_text,
                        "start": round(number = buf_start / 1000.0, ndigits = 3),
                        "end": round(number = end_ms / 1000.0, ndigits = 3),
                    }
                )
                buf_text = ""
                buf_start = None
            continue
        if raw_tok.endswith("@@"):
            if buf_start is None:
                buf_start = start_ms
            buf_text += raw_tok[:-2]
        else:
            word = f"{buf_text}{raw_tok}"
            start = buf_start if buf_start is not None else start_ms
            tokens.append(
                {
                    "word": word,
                    "start": round(number = start / 1000.0, ndigits = 3),
                    "end": round(number = end_ms / 1000.0, ndigits = 3),
                }
            )
            buf_text = ""
            buf_start = None

    if buf_text and buf_start is not None and timestamps_ms:
        tokens.append(
            {
                "word": buf_text,
                "start": round(number = buf_start / 1000.0, ndigits = 3),
                "end": round(number = int(timestamps_ms[-1][1]) / 1000.0, ndigits = 3),
            }
        )
    return tokens


def _prepare_fbank_inputs(
    rows: list[dict],
    supported_langs: set[str],
    audio_root: Path,
    text_field: str | None,
    frontend,
) -> tuple[dict[int, torch.Tensor], dict[int, str], dict[int, float], dict[int, str]]:
    from funasr.utils.load_utils import extract_fbank

    feats: dict[int, torch.Tensor] = {}
    texts: dict[int, str] = {}
    durations: dict[int, float] = {}
    errors: dict[int, str] = {}

    for i, row in enumerate(rows):
        lang = row["lang"]
        if lang not in supported_langs:
            errors[i] = f"unsupported_lang: {lang}"
            continue
        text = pick_text(row = row, text_field = text_field)
        texts[i] = text
        if not text:
            errors[i] = "empty_text"
            continue
        try:
            wav = load_audio(
                path = resolve_audio_path(audio_path = row["audio_path"], audio_root = audio_root),
                offset_s = row.get("offset_s"),
                duration_s = row.get("duration_s"),
            )
            durations[i] = len(wav) / SAMPLE_RATE
            speech, _ = extract_fbank(
                data = torch.from_numpy(wav),
                data_type = "sound",
                frontend = frontend,
                is_final = True,
            )
            feats[i] = speech[0]
        except Exception as exc:
            errors[i] = f"load_failed: {exc}"
    return feats, texts, durations, errors


def _run_funasr_nano_ctc(
    args: argparse.Namespace,
    rows: list[dict],
    audio_root: Path,
    default_model: str,
    default_hub: str,
    supported_langs: set[str],
) -> tuple[dict, dict, dict, dict, float, float]:
    src = Path(args.funasr_src).resolve() if args.funasr_src else default_funasr_src().resolve()
    if not (src / "model.py").exists():
        raise FileNotFoundError(f"找不到 Fun-ASR model.py：{src / 'model.py'}")
    sys.path.insert(0, str(src))

    from funasr import AutoModel

    model_name = args.model or default_model
    model_kwargs = dict(
        model = model_name,
        trust_remote_code = True,
        remote_code = str(src / "model.py"),
        device = "cuda:0",
        disable_update = True,
    )
    if not Path(model_name).exists():
        hub = default_hub if args.hub == "auto" else args.hub
        model_kwargs["hub"] = hub
    auto = AutoModel(**model_kwargs)
    asr = auto.model
    frontend = auto.kwargs["frontend"]
    if asr.ctc_decoder is None or asr.ctc is None:
        raise RuntimeError(f"模型 {model_name} 未加载 ctc_decoder / ctc 权重，无法执行 CTC 打轴")

    feats, texts, durations, errors = _prepare_fbank_inputs(
        rows = rows,
        supported_langs = supported_langs,
        audio_root = audio_root,
        text_field = args.text_field,
        frontend = frontend,
    )

    order = sorted(feats, key = lambda i: durations[i])
    batches = duration_batches(
        order = order,
        seconds = durations,
        max_items = args.batch_size,
        max_seconds = args.max_batch_seconds,
    )

    tokens_by_idx: dict[int, list[dict]] = {}
    device = next(asr.parameters()).device
    audio_seconds = 0.0
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()

    with torch.inference_mode():
        for chunk in batches:
            try:
                batch_feats = [feats[i] for i in chunk]
                lengths = torch.tensor(
                    data = [f.shape[0] for f in batch_feats],
                    dtype = torch.int32,
                    device = device,
                )
                speech = pad_sequence(
                    sequences = batch_feats,
                    batch_first = True,
                    padding_value = 0.0,
                ).to(device = device)
                encoder_out, encoder_out_lens = asr.encode(speech = speech, speech_lengths = lengths)
                decoder_out, _ = asr.ctc_decoder(encoder_out, encoder_out_lens)
                ctc_logits = asr.ctc.log_softmax(decoder_out)

                for pos, idx in enumerate(chunk):
                    try:
                        valid_len = int(encoder_out_lens[pos].item())
                        toks, err = align_ctc_logits(
                            log_probs = ctc_logits[pos, :valid_len, :],
                            text = texts[idx],
                            tokenizer = asr.ctc_tokenizer,
                            blank_id = asr.blank_id,
                        )
                        tokens_by_idx[idx] = toks
                        if err is not None:
                            errors[idx] = err
                    except Exception as item_exc:
                        tokens_by_idx[idx] = []
                        errors[idx] = f"align_failed: {item_exc}"
                audio_seconds += sum(durations[i] for i in chunk)
            except Exception as exc:
                for idx in chunk:
                    errors[idx] = f"align_failed: {exc}"

    torch.cuda.synchronize()
    wall = time.time() - t0
    return tokens_by_idx, texts, durations, errors, audio_seconds, wall


def _run_sensevoice_ctc(
    args: argparse.Namespace,
    rows: list[dict],
    audio_root: Path,
) -> tuple[dict, dict, dict, dict, float, float]:
    from funasr import AutoModel

    model_name = args.model or resolve_cached_ms_dir(
        repo_subpath = "iic/SenseVoiceSmall",
        fallback = DEFAULT_SENSEVOICE_MODEL,
    )
    model_kwargs = dict(
        model = model_name,
        device = "cuda:0",
        disable_update = True,
    )
    if not Path(model_name).exists():
        model_kwargs["hub"] = "ms" if args.hub == "auto" else args.hub
    auto = AutoModel(**model_kwargs)
    model = auto.model
    frontend = auto.kwargs["frontend"]
    tokenizer = auto.kwargs["tokenizer"]

    feats, texts, durations, errors = _prepare_fbank_inputs(
        rows = rows,
        supported_langs = SENSEVOICE_SUPPORTED_LANGS,
        audio_root = audio_root,
        text_field = args.text_field,
        frontend = frontend,
    )

    order = sorted(feats, key = lambda i: durations[i])
    batches = duration_batches(
        order = order,
        seconds = durations,
        max_items = args.batch_size,
        max_seconds = args.max_batch_seconds,
    )

    tokens_by_idx: dict[int, list[dict]] = {}
    device = next(model.parameters()).device
    audio_seconds = 0.0
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()

    with torch.inference_mode():
        for chunk in batches:
            try:
                batch_feats = [feats[i] for i in chunk]
                lengths = torch.tensor(
                    data = [f.shape[0] for f in batch_feats],
                    dtype = torch.int32,
                    device = device,
                )
                speech = pad_sequence(
                    sequences = batch_feats,
                    batch_first = True,
                    padding_value = 0.0,
                ).to(device = device)
                encoder_out, encoder_out_lens = encode_sensevoice_speech(
                    model = model,
                    speech = speech,
                    speech_lengths = lengths,
                    langs = [rows[i]["lang"] for i in chunk],
                )
                ctc_logits = model.ctc.log_softmax(encoder_out)

                for pos, idx in enumerate(chunk):
                    try:
                        valid_len = int(encoder_out_lens[pos].item())
                        toks, err = align_ctc_logits(
                            log_probs = ctc_logits[pos, :valid_len, :],
                            text = texts[idx],
                            tokenizer = tokenizer,
                            blank_id = model.blank_id,
                            merge_fn = merge_spm_ctc_tokens,
                        )
                        tokens_by_idx[idx] = toks
                        if err is not None:
                            errors[idx] = err
                    except Exception as item_exc:
                        tokens_by_idx[idx] = []
                        errors[idx] = f"align_failed: {item_exc}"
                audio_seconds += sum(durations[i] for i in chunk)
            except Exception as exc:
                for idx in chunk:
                    errors[idx] = f"align_failed: {exc}"

    torch.cuda.synchronize()
    wall = time.time() - t0
    return tokens_by_idx, texts, durations, errors, audio_seconds, wall


def _run_fa_zh(args: argparse.Namespace, rows: list[dict], audio_root: Path) -> tuple[dict, dict, dict, dict, float, float]:
    from funasr import AutoModel
    from funasr.utils.load_utils import extract_fbank
    from funasr.utils.timestamp_tools import ts_prediction_lfr6_standard

    model_name = args.model or resolve_cached_ms_dir(
        repo_subpath = "iic/speech_timestamp_prediction-v1-16k-offline",
        fallback = DEFAULT_FA_ZH_MODEL,
    )
    auto = AutoModel(
        model = model_name,
        model_revision = "v2.0.4",
        device = "cuda:0",
        disable_update = True,
    )
    model = auto.model
    frontend = auto.kwargs["frontend"]
    tokenizer = auto.kwargs["tokenizer"]

    wavs: dict[int, np.ndarray] = {}
    texts: dict[int, str] = {}
    durations: dict[int, float] = {}
    errors: dict[int, str] = {}

    for i, row in enumerate(rows):
        lang = row["lang"]
        if lang != "zh":
            errors[i] = f"unsupported_lang: {lang}"
            continue
        text = pick_text(row = row, text_field = args.text_field)
        texts[i] = text
        if not clean_text_for_alignment(text = text):
            errors[i] = "empty_text"
            continue
        try:
            wav = load_audio(
                path = resolve_audio_path(audio_path = row["audio_path"], audio_root = audio_root),
                offset_s = row.get("offset_s"),
                duration_s = row.get("duration_s"),
            )
            wavs[i] = wav
            durations[i] = len(wav) / SAMPLE_RATE
        except Exception as exc:
            errors[i] = f"load_failed: {exc}"

    tokens_by_idx: dict[int, list[dict]] = {}
    device = next(model.parameters()).device
    audio_seconds = 0.0
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()

    with torch.inference_mode():
        for idx in sorted(wavs):
            try:
                cleaned = clean_text_for_alignment(text = texts[idx])
                token_int = tokenizer.encode(cleaned)
                if not token_int:
                    errors[idx] = "empty_target_ids"
                    continue
                speech, speech_lengths = extract_fbank(
                    data = [torch.from_numpy(wavs[idx])],
                    data_type = "sound",
                    frontend = frontend,
                )
                speech = speech.to(device = device)
                speech_lengths = speech_lengths.to(device = device)
                encoder_out, encoder_out_lens = model.encode(
                    speech = speech,
                    speech_lengths = speech_lengths,
                )
                text_lengths = torch.tensor(
                    data = [len(token_int) + 1],
                    dtype = torch.long,
                    device = encoder_out.device,
                )
                _, _, us_alphas, us_peaks = model.calc_predictor_timestamp(
                    encoder_out = encoder_out,
                    encoder_out_lens = encoder_out_lens,
                    token_num = text_lengths,
                )
                token_strs = tokenizer.ids2tokens(token_int)
                up_len = int(encoder_out_lens[0].item()) * 3
                _, timestamps_ms = ts_prediction_lfr6_standard(
                    us_alphas = us_alphas[0, :up_len],
                    us_peaks = us_peaks[0, :up_len],
                    char_list = copy.copy(x = token_strs),
                )
                tokens_by_idx[idx] = merge_fazh_subwords(
                    token_strs = token_strs,
                    timestamps_ms = timestamps_ms,
                )
                if not tokens_by_idx[idx]:
                    errors[idx] = "empty_alignment"
                audio_seconds += durations[idx]
            except Exception as exc:
                errors[idx] = f"align_failed: {exc}"

    torch.cuda.synchronize()
    wall = time.time() - t0
    return tokens_by_idx, texts, durations, errors, audio_seconds, wall


def main() -> None:
    parser = argparse.ArgumentParser(description = "FunASR 批量强制打轴（nano-ctc / mlt-ctc / sensevoice-ctc / fa-zh）")
    parser.add_argument(
        "--mode",
        required = True,
        choices = ("nano-ctc", "mlt-ctc", "sensevoice-ctc", "fa-zh"),
        help = "打轴后端模式",
    )
    parser.add_argument("--input", required = True, help = "含 sample_id、audio_path、lang 与文本的 JSONL")
    parser.add_argument("--output", required = True, help = "打轴结果 JSONL")
    parser.add_argument("--batch-size", type = int, default = 16, help = "CTC 模式每批条数上限")
    parser.add_argument(
        "--max-batch-seconds",
        type = float,
        default = 480.0,
        help = "CTC 模式按补零总时长组批上限（秒）",
    )
    parser.add_argument("--model", default = None, help = "模型 ID 或本地目录（默认随模式选择）")
    parser.add_argument("--hub", default = "auto", choices = ("auto", "ms", "hf"), help = "模型下载源")
    parser.add_argument("--funasr-src", default = None, help = "nano-ctc / mlt-ctc 使用的 Fun-ASR 上游目录")
    parser.add_argument("--audio-root", default = None, help = "相对 audio_path 的根目录，默认为输入文件所在目录")
    parser.add_argument("--text-field", default = None, help = "参考文本字段名，默认依次读取 text/hypothesis/original")
    parser.add_argument("--stats-json", default = None, help = "可选，保存耗时、吞吐与显存统计 JSON")
    args = parser.parse_args()

    input_path = Path(args.input)
    audio_root = Path(args.audio_root) if args.audio_root else input_path.resolve().parent
    rows = read_jsonl(path = input_path)

    if args.mode == "nano-ctc":
        aligner_name = ALIGNER_NAME_NANO
        nano_default = resolve_cached_ms_dir(
            repo_subpath = "FunAudioLLM/Fun-ASR-Nano-2512",
            fallback = DEFAULT_NANO_MODEL,
        )
        tokens_by_idx, texts, durations, errors, audio_seconds, wall = _run_funasr_nano_ctc(
            args = args,
            rows = rows,
            audio_root = audio_root,
            default_model = nano_default,
            default_hub = "ms",
            supported_langs = NANO_SUPPORTED_LANGS,
        )
    elif args.mode == "mlt-ctc":
        aligner_name = ALIGNER_NAME_MLT
        tokens_by_idx, texts, durations, errors, audio_seconds, wall = _run_funasr_nano_ctc(
            args = args,
            rows = rows,
            audio_root = audio_root,
            default_model = DEFAULT_MLT_MODEL,
            default_hub = "hf",
            supported_langs = MLT_SUPPORTED_LANGS,
        )
    elif args.mode == "sensevoice-ctc":
        aligner_name = ALIGNER_NAME_SENSEVOICE
        tokens_by_idx, texts, durations, errors, audio_seconds, wall = _run_sensevoice_ctc(
            args = args,
            rows = rows,
            audio_root = audio_root,
        )
    else:
        aligner_name = ALIGNER_NAME_FA_ZH
        tokens_by_idx, texts, durations, errors, audio_seconds, wall = _run_fa_zh(
            args = args,
            rows = rows,
            audio_root = audio_root,
        )

    out_rows = []
    for i, row in enumerate(rows):
        rec = {
            "sample_id": row["sample_id"],
            "lang": row["lang"],
            "aligner_model": aligner_name,
            "duration_s": round(number = durations.get(i, float(row.get("duration_s") or 0.0)), ndigits = 3),
            "text": texts.get(i, pick_text(row = row, text_field = args.text_field)),
            "tokens": tokens_by_idx.get(i, []),
        }
        if i in errors:
            rec["error"] = errors[i]
        out_rows.append(rec)

    write_jsonl(path = Path(args.output), rows = out_rows)
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
    throughput = audio_seconds / max(wall, 1e-9)
    stats = {
        "aligner_model": aligner_name,
        "mode": args.mode,
        "total": len(rows),
        "ok": len(rows) - len(errors),
        "failed": len(errors),
        "audio_seconds": round(number = audio_seconds, ndigits = 3),
        "wall_seconds": round(number = wall, ndigits = 3),
        "throughput_audio_s_per_wall_s": round(number = throughput, ndigits = 2),
        "peak_vram_gb": round(number = peak_gb, ndigits = 3),
    }
    if args.stats_json:
        stats_path = Path(args.stats_json)
        stats_path.parent.mkdir(parents = True, exist_ok = True)
        with open(file = stats_path, mode = "w", encoding = "utf-8") as f:
            json.dump(obj = stats, fp = f, ensure_ascii = False, indent = 2)

    print(
        f"[{aligner_name}] 样本 {stats['total']} 条，成功 {stats['ok']} 条，失败 {stats['failed']} 条，"
        f"音频 {audio_seconds:.1f} 秒，墙钟 {wall:.1f} 秒，吞吐 {throughput:.1f} 音频秒/墙钟秒，"
        f"显存峰值 {peak_gb:.2f} GB"
    )


if __name__ == "__main__":
    main()
