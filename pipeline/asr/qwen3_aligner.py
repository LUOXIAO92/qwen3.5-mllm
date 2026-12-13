"""Qwen3-ForcedAligner-0.6B 封装：按已知文本对语音强制打轴，输出词/字级时间戳 JSONL。

模型：Qwen/Qwen3-ForcedAligner-0.6B（AuT 音频编码器 + Qwen3-0.6B 非自回归时间桶分类，80 ms/桶，最多 5 分钟）。
支持的语言代码（项目语言码）：zh yue en de es fr it pt ru ko ja（共 11 种）。
环境：envs/asr-qwen3（transformers 5.16.1 + nagisa + soynlp）。

加载兼容说明：
本地 Hugging Face 缓存中的原版 `Qwen/Qwen3-ForcedAligner-0.6B` 采用嵌套 `thinker_config` 与
`thinker.*` / `thinker.lm_head.weight` 权重命名；本模块在加载时将其无损映射到 `transformers` 原生的
`Qwen3ASRForTokenClassification`（`score.weight`、`num_labels = 5000`、`token_classification_bias = False`），
并用与原版 `encode_timestamp` 一致的 `<|audio_start|><|audio_pad|><|audio_end|>` + `<timestamp><timestamp>`
输入格式调用 `Qwen3ASRProcessor` 进行单次前向推理与 LIS 单调修正。

用法：
    python -m pipeline.asr.qwen3_aligner --input samples.jsonl --output aligned.jsonl \
        [--batch-size 8] [--max-batch-seconds 240] [--model Qwen/Qwen3-ForcedAligner-0.6B] \
        [--audio-root 音频根目录] [--text-field text] [--stats-json stats.json]
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import (
    AutoProcessor,
    Qwen3ASRConfig,
    Qwen3ASRFeatureExtractor,
    Qwen3ASRForTokenClassification,
)

from pipeline.asr.audio_io import (
    SAMPLE_RATE,
    duration_batches,
    load_audio,
    read_jsonl,
    resolve_audio_path,
    write_jsonl,
)

DEFAULT_MODEL = "Qwen/Qwen3-ForcedAligner-0.6B"
ALIGNER_MODEL_NAME = "qwen3-forced-aligner-0.6b"
MAX_AUDIO_SECONDS = 300.0
DEFAULT_TIMESTAMP_TOKEN_ID = 151705
DEFAULT_TIMESTAMP_SEGMENT_MS = 80

LANG_TO_NAME = {
    "zh": "Chinese",
    "yue": "Cantonese",
    "en": "English",
    "de": "German",
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "ko": "Korean",
    "ja": "Japanese",
}


def resolve_model_dir(model_id_or_path: str) -> Path:
    """解析本地模型目录；若传入 Hugging Face 仓库 ID 则优先从本地缓存定位。"""
    local = Path(model_id_or_path)
    if local.exists():
        return local
    from huggingface_hub import snapshot_download

    try:
        cached = snapshot_download(repo_id = model_id_or_path, local_files_only = True)
    except Exception:
        cached = snapshot_download(repo_id = model_id_or_path, local_files_only = False)
    return Path(cached)


def build_hf_config_from_thinker(raw_cfg: dict) -> Qwen3ASRConfig:
    """将原版嵌套 thinker_config 转换为 transformers Qwen3ASRConfig。"""
    tc = raw_cfg["thinker_config"]
    audio_cfg = dict(tc["audio_config"])
    if audio_cfg.get("model_type") == "qwen3_asr_audio_encoder":
        audio_cfg["model_type"] = "qwen3_asr_encoder"

    text_cfg = dict(tc["text_config"])
    if "rope_scaling" in text_cfg:
        rope_scaling = text_cfg.pop("rope_scaling") or {}
        if "rope_parameters" not in text_cfg:
            text_cfg["rope_parameters"] = {
                "rope_theta": text_cfg.get("rope_theta", 1000000),
                "rope_type": rope_scaling.get("rope_type", "default"),
            }

    return Qwen3ASRConfig(
        audio_config = audio_cfg,
        text_config = text_cfg,
        audio_token_id = tc["audio_token_id"],
        timestamp_token_id = raw_cfg.get("timestamp_token_id", DEFAULT_TIMESTAMP_TOKEN_ID),
        num_labels = tc["classify_num"],
        token_classification_bias = False,
    )


def map_thinker_state_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """将原版 thinker.* 权重键名映射为 Qwen3ASRForTokenClassification 键名。"""
    mapped: dict[str, torch.Tensor] = {}
    for key, tensor in state.items():
        if key == "thinker.lm_head.weight":
            mapped["score.weight"] = tensor
        elif key.startswith("thinker.audio_tower.proj1."):
            suffix = key.split(sep = "proj1.", maxsplit = 1)[1]
            mapped[f"model.multi_modal_projector.linear_1.{suffix}"] = tensor
        elif key.startswith("thinker.audio_tower.proj2."):
            suffix = key.split(sep = "proj2.", maxsplit = 1)[1]
            mapped[f"model.multi_modal_projector.linear_2.{suffix}"] = tensor
        elif key.startswith("thinker.audio_tower."):
            suffix = key[len("thinker.audio_tower.") :]
            mapped[f"model.audio_tower.{suffix}"] = tensor
        elif key.startswith("thinker.model."):
            suffix = key[len("thinker.model.") :]
            mapped[f"model.language_model.{suffix}"] = tensor
        else:
            mapped[key] = tensor
    return mapped


def _load_safetensors_state(model_dir: Path) -> dict[str, torch.Tensor]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        with open(file = index_path, mode = "r", encoding = "utf-8") as f:
            weight_map = json.load(fp = f)["weight_map"]
        shard_files = sorted({model_dir / fname for fname in weight_map.values()})
    else:
        shard_files = sorted(model_dir.glob(pattern = "*.safetensors"))
    if not shard_files:
        raise FileNotFoundError(f"在 {model_dir} 中未找到 safetensors 权重文件")

    state: dict[str, torch.Tensor] = {}
    for shard_path in shard_files:
        with safe_open(filename = str(shard_path), framework = "pt", device = "cpu") as shard:
            for key in shard.keys():
                state[key] = shard.get_tensor(key)
    return state


def build_qwen3_feature_extractor(n_window: int = 50) -> Qwen3ASRFeatureExtractor:
    """构造将 mel 帧右补齐到 2 * n_window 整数倍的 Qwen3ASRFeatureExtractor。"""
    return Qwen3ASRFeatureExtractor(
        feature_size = 128,
        sampling_rate = SAMPLE_RATE,
        hop_length = 160,
        n_fft = 400,
        dither = 0.0,
        n_window = n_window,
    )


def load_qwen3_aligner(
    model_id_or_path: str,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple:
    """加载 Qwen3-ForcedAligner-0.6B（自动兼容原版 thinker 格式与 -hf 格式）。"""
    model_dir = resolve_model_dir(model_id_or_path = model_id_or_path)
    with open(file = model_dir / "config.json", mode = "r", encoding = "utf-8") as f:
        raw_cfg = json.load(fp = f)

    processor = AutoProcessor.from_pretrained(
        pretrained_model_name_or_path = str(model_dir),
        local_files_only = True,
    )
    segment_ms = float(raw_cfg.get("timestamp_segment_time", DEFAULT_TIMESTAMP_SEGMENT_MS))
    processor.timestamp_segment_time = segment_ms

    if "thinker_config" in raw_cfg:
        n_window = int(raw_cfg["thinker_config"]["audio_config"].get("n_window", 50))
        processor.feature_extractor = build_qwen3_feature_extractor(n_window = n_window)
        cfg = build_hf_config_from_thinker(raw_cfg = raw_cfg)
        model = Qwen3ASRForTokenClassification(config = cfg).to(dtype = dtype)
        raw_state = _load_safetensors_state(model_dir = model_dir)
        mapped_state = map_thinker_state_dict(state = raw_state)
        model.load_state_dict(state_dict = mapped_state, strict = True)
        model = model.to(device = device).eval()
        ts_token_id = int(raw_cfg.get("timestamp_token_id", DEFAULT_TIMESTAMP_TOKEN_ID))
    else:
        n_window = int(raw_cfg.get("audio_config", {}).get("n_window", 50))
        if not isinstance(processor.feature_extractor, Qwen3ASRFeatureExtractor):
            processor.feature_extractor = build_qwen3_feature_extractor(n_window = n_window)
        model = Qwen3ASRForTokenClassification.from_pretrained(
            pretrained_model_name_or_path = str(model_dir),
            dtype = dtype,
            device_map = device,
            local_files_only = True,
        ).eval()
        ts_token_id = int(getattr(model.config, "timestamp_token_id", DEFAULT_TIMESTAMP_TOKEN_ID))

    return model, processor, ts_token_id, segment_ms


def build_align_prompt(word_list: list[str]) -> str:
    """构造与原版 encode_timestamp 一致的强制对齐序列（音频槽 + 双 timestamp 槽）。"""
    body = "<timestamp><timestamp>".join(word_list) + "<timestamp><timestamp>"
    return f"<|audio_start|><|audio_pad|><|audio_end|>{body}"


def pick_text(row: dict, text_field: str | None) -> str:
    """按指定字段或默认优先级提取参考文本。"""
    if text_field:
        return str(row.get(text_field) or "").strip()
    for field in ("text", "hypothesis", "original", "script"):
        val = row.get(field)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def align_batch(
    model,
    processor,
    audios: list[np.ndarray],
    texts: list[str],
    langs: list[str],
    timestamp_token_id: int,
    timestamp_segment_time: float,
) -> list[list[dict]]:
    """对同一批（语言均受支持、文本非空）的音频与参考文本执行单次前向打轴。"""
    word_lists: list[list[str]] = []
    prompts: list[str] = []
    with warnings.catch_warnings():
        warnings.simplefilter(action = "ignore", category = SyntaxWarning)
        for text, lang in zip(texts, langs):
            lang_name = LANG_TO_NAME[lang]
            words = processor.split_words_for_alignment(text = text, language = lang_name)
            word_lists.append(words)
            prompts.append(build_align_prompt(word_list = words))

    non_empty = [idx for idx, wl in enumerate(word_lists) if wl]
    batch_tokens: list[list[dict]] = [[] for _ in texts]
    if not non_empty:
        return batch_tokens

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    inputs = processor(
        text = [prompts[idx] for idx in non_empty],
        audio = [audios[idx] for idx in non_empty],
    ).to(device = device, dtype = dtype)

    with torch.inference_mode():
        outputs = model(**inputs)

    decoded = processor.decode_forced_alignment(
        logits = outputs.logits,
        input_ids = inputs["input_ids"],
        word_lists = [word_lists[idx] for idx in non_empty],
        timestamp_token_id = timestamp_token_id,
        timestamp_segment_time = timestamp_segment_time,
    )
    for out_idx, raw_items in zip(non_empty, decoded):
        batch_tokens[out_idx] = [
            {
                "word": item["text"],
                "start": round(number = float(item["start_time"]), ndigits = 3),
                "end": round(number = float(item["end_time"]), ndigits = 3),
            }
            for item in raw_items
        ]
    return batch_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description = "Qwen3-ForcedAligner-0.6B 批量强制打轴")
    parser.add_argument("--input", required = True, help = "含 sample_id、audio_path、lang 与文本的 JSONL")
    parser.add_argument("--output", required = True, help = "打轴结果 JSONL")
    parser.add_argument("--batch-size", type = int, default = 8, help = "每批条数上限")
    parser.add_argument(
        "--max-batch-seconds",
        type = float,
        default = 240.0,
        help = "大于 0 时按补零后的总时长组批，--batch-size 为每批条数上限",
    )
    parser.add_argument("--model", default = DEFAULT_MODEL, help = "模型 ID 或本地目录")
    parser.add_argument("--audio-root", default = None, help = "相对 audio_path 的根目录，默认为输入文件所在目录")
    parser.add_argument("--text-field", default = None, help = "参考文本字段名，默认依次读取 text/hypothesis/original")
    parser.add_argument("--stats-json", default = None, help = "可选，保存耗时、吞吐与显存统计 JSON")
    args = parser.parse_args()

    input_path = Path(args.input)
    audio_root = Path(args.audio_root) if args.audio_root else input_path.resolve().parent
    rows = read_jsonl(path = input_path)

    model, processor, ts_token_id, segment_ms = load_qwen3_aligner(
        model_id_or_path = args.model,
        device = "cuda",
        dtype = torch.bfloat16,
    )

    audios: dict[int, np.ndarray] = {}
    texts: dict[int, str] = {}
    durations: dict[int, float] = {}
    errors: dict[int, str] = {}

    for i, row in enumerate(rows):
        lang = row["lang"]
        if lang not in LANG_TO_NAME:
            errors[i] = f"unsupported_lang: {lang}"
            continue
        text = pick_text(row = row, text_field = args.text_field)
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
            dur = len(wav) / SAMPLE_RATE
            durations[i] = dur
            if dur > MAX_AUDIO_SECONDS:
                errors[i] = f"duration_exceeds_limit: {dur:.2f}s > {MAX_AUDIO_SECONDS}s"
                continue
            audios[i] = wav
        except Exception as exc:
            errors[i] = f"load_failed: {exc}"

    order = sorted(audios, key = lambda i: durations[i])
    batches = duration_batches(
        order = order,
        seconds = durations,
        max_items = args.batch_size,
        max_seconds = args.max_batch_seconds,
    )

    tokens_by_idx: dict[int, list[dict]] = {}
    audio_seconds = 0.0
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()
    for chunk in batches:
        try:
            res = align_batch(
                model = model,
                processor = processor,
                audios = [audios[i] for i in chunk],
                texts = [texts[i] for i in chunk],
                langs = [rows[i]["lang"] for i in chunk],
                timestamp_token_id = ts_token_id,
                timestamp_segment_time = segment_ms,
            )
            for idx, tok_list in zip(chunk, res):
                tokens_by_idx[idx] = tok_list
                if not tok_list:
                    errors[idx] = "empty_alignment"
            audio_seconds += sum(durations[i] for i in chunk)
        except Exception as batch_exc:
            # 某批发生异常时退回逐条运行，避免整批丢失
            for idx in chunk:
                try:
                    single = align_batch(
                        model = model,
                        processor = processor,
                        audios = [audios[idx]],
                        texts = [texts[idx]],
                        langs = [rows[idx]["lang"]],
                        timestamp_token_id = ts_token_id,
                        timestamp_segment_time = segment_ms,
                    )
                    tokens_by_idx[idx] = single[0]
                    if not single[0]:
                        errors[idx] = "empty_alignment"
                    audio_seconds += durations[idx]
                except Exception as item_exc:
                    errors[idx] = f"align_failed: {item_exc} (batch: {batch_exc})"
    torch.cuda.synchronize()
    wall = time.time() - t0

    out_rows = []
    for i, row in enumerate(rows):
        rec = {
            "sample_id": row["sample_id"],
            "lang": row["lang"],
            "aligner_model": ALIGNER_MODEL_NAME,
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
        "aligner_model": ALIGNER_MODEL_NAME,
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
        f"[{ALIGNER_MODEL_NAME}] 样本 {stats['total']} 条，成功 {stats['ok']} 条，失败 {stats['failed']} 条，"
        f"音频 {audio_seconds:.1f} 秒，墙钟 {wall:.1f} 秒，吞吐 {throughput:.1f} 音频秒/墙钟秒，"
        f"显存峰值 {peak_gb:.2f} GB"
    )


if __name__ == "__main__":
    main()
