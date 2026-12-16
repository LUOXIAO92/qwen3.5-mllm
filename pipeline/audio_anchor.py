"""音频时间锚点（audio_timestamp_interval）的配置解析、导出写入与 token 长度估算（任务 #87）。

集中管理全链路（processor、vLLM 导出、评测、OPD 采样与训练）对 audio_timestamp_interval 的读取与透传：
- 历史模型（#80、#84）与基础模型目录（qwen3.5-{0.8b,2b,4b}-mllm）默认未设置该字段，解析为 None，行为零改动；
- 新训练或导出的检查点可通过 checkpoint/processor_config.json、checkpoint/projector.json、
  run_dir/train_config.json、model_dir/processor_config.json 或显式 --audio-timestamp-interval 启用。
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
AUDIO_TIMESTAMP_INTERVAL_KEY = "audio_timestamp_interval"
DEFAULT_AUDIO_N_WINDOW = 50
DEFAULT_HOP_LENGTH = 160
DEFAULT_SAMPLING_RATE = 16000

_FALLBACK_UTILS = None


def validate_interval(value) -> float | None:
    """校验音频时间锚点间隔：None 表示关闭，否则必须是有限正浮点数（秒）。"""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{AUDIO_TIMESTAMP_INTERVAL_KEY} 必须是大于 0 的数字或 None，实际为 {value!r}。")
    interval = float(value)
    if not math.isfinite(interval) or interval <= 0.0:
        raise ValueError(f"{AUDIO_TIMESTAMP_INTERVAL_KEY} 必须大于 0，实际为 {value!r}。")
    return interval


def _read_json_dict(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(s = path.read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _checkpoint_dir_from(path: Path | str | None) -> Path | None:
    if path is None:
        return None
    candidate = Path(path)
    if candidate.is_dir():
        return candidate
    if candidate.name.startswith("checkpoint-") and not candidate.suffix:
        return candidate
    return candidate.parent


def _dedup_paths(paths: list[Path | None]) -> list[Path]:
    seen = set()
    ordered = []
    for path in paths:
        if path is None:
            continue
        key = str(path)
        if key not in seen:
            seen.add(key)
            ordered.append(path)
    return ordered


def resolve_audio_timestamp_interval(
    explicit: float | None = None,
    model_dir: Path | str | None = None,
    checkpoint_dir: Path | str | None = None,
    run_dir: Path | str | None = None,
    language_model: Path | str | None = None,
    projector: Path | str | None = None,
) -> float | None:
    """按优先级解析音频时间锚点间隔（秒）：
    1. 显式传入的 explicit（如 CLI --audio-timestamp-interval）；
    2. 检查点目录下的 processor_config.json 或 projector.json（config.audio_timestamp_interval）；
    3. 运行目录下的 train_config.json；
    4. 基础模型目录下的 processor_config.json；
    5. 全部未指定时返回 None（向后兼容历史模型）。
    """
    if explicit is not None:
        return validate_interval(value = explicit)

    ckpt_dirs = _dedup_paths(paths = [
        _checkpoint_dir_from(path = checkpoint_dir),
        _checkpoint_dir_from(path = language_model),
        _checkpoint_dir_from(path = projector),
    ])
    for ckpt in ckpt_dirs:
        proc_cfg = _read_json_dict(path = ckpt / "processor_config.json")
        if proc_cfg is not None and AUDIO_TIMESTAMP_INTERVAL_KEY in proc_cfg:
            return validate_interval(value = proc_cfg[AUDIO_TIMESTAMP_INTERVAL_KEY])
        proj_info = _read_json_dict(path = ckpt / "projector.json")
        if proj_info is not None:
            nested = proj_info.get("config")
            if isinstance(nested, dict) and AUDIO_TIMESTAMP_INTERVAL_KEY in nested:
                return validate_interval(value = nested[AUDIO_TIMESTAMP_INTERVAL_KEY])
            if AUDIO_TIMESTAMP_INTERVAL_KEY in proj_info:
                return validate_interval(value = proj_info[AUDIO_TIMESTAMP_INTERVAL_KEY])

    run_candidates: list[Path | None] = [Path(run_dir) if run_dir is not None else None]
    for ckpt in ckpt_dirs:
        run_candidates.append(ckpt)
        run_candidates.append(ckpt.parent)
    for rdir in _dedup_paths(paths = run_candidates):
        train_cfg = _read_json_dict(path = rdir / "train_config.json")
        if train_cfg is not None and AUDIO_TIMESTAMP_INTERVAL_KEY in train_cfg:
            return validate_interval(value = train_cfg[AUDIO_TIMESTAMP_INTERVAL_KEY])

    if model_dir is not None:
        model_proc_cfg = _read_json_dict(path = Path(model_dir) / "processor_config.json")
        if model_proc_cfg is not None and AUDIO_TIMESTAMP_INTERVAL_KEY in model_proc_cfg:
            return validate_interval(value = model_proc_cfg[AUDIO_TIMESTAMP_INTERVAL_KEY])
    return None


def apply_audio_timestamp_interval(processor, audio_timestamp_interval: float | None = None):
    """若给定正间隔，则在已加载的融合 processor 上启用对应的 audio_timestamp_interval。"""
    interval = validate_interval(value = audio_timestamp_interval)
    if interval is not None:
        if not hasattr(processor, AUDIO_TIMESTAMP_INTERVAL_KEY):
            raise ValueError(
                "当前 processor 不支持 audio_timestamp_interval，"
                "请先同步更新融合模型目录中的 processing_qwen3_5_mllm.py 与 audio_video_utils.py。",
            )
        processor.audio_timestamp_interval = interval
    return processor


def write_processor_config_interval(
    out_dir: Path | str,
    audio_timestamp_interval: float | None,
) -> Path | None:
    """在导出目录的 processor_config.json 中写入 audio_timestamp_interval。

    audio_timestamp_interval 为 None 且文件原本不含该字段时保持文件不变；若文件原本含有该字段则改写为 None。
    """
    interval = validate_interval(value = audio_timestamp_interval)
    config_path = Path(out_dir) / "processor_config.json"
    if not config_path.is_file():
        return None
    config = json.loads(s = config_path.read_text(encoding = "utf-8"))
    if interval is None and AUDIO_TIMESTAMP_INTERVAL_KEY not in config:
        return config_path
    config[AUDIO_TIMESTAMP_INTERVAL_KEY] = interval
    temporary = config_path.with_name(config_path.name + ".tmp")
    temporary.write_text(
        data = json.dumps(obj = config, ensure_ascii = False, indent = 2) + "\n",
        encoding = "utf-8",
    )
    temporary.replace(target = config_path)
    return config_path


def load_audio_video_utils(processor = None):
    """返回包含纯函数占位排布逻辑的 audio_video_utils 模块。"""
    global _FALLBACK_UTILS

    if processor is not None:
        module = sys.modules.get(type(processor).__module__)
        package = getattr(module, "__package__", None)
        if package:
            try:
                loaded = importlib.import_module(name = f"{package}.audio_video_utils")
                if hasattr(loaded, "collect_audio_timestamp_labels"):
                    return loaded
            except ImportError:
                pass
    if _FALLBACK_UTILS is None:
        path = REPO / "qwen3.5-0.8b-mllm" / "audio_video_utils.py"
        spec = importlib.util.spec_from_file_location(name = "_qwen3_5_audio_video_utils", location = path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"无法从 {path} 加载 audio_video_utils.py")
        module = importlib.util.module_from_spec(spec = spec)
        spec.loader.exec_module(module)
        _FALLBACK_UTILS = module
    return _FALLBACK_UTILS


def estimate_audio_tokens(
    feature_length: int,
    stamp_tokens_fn,
    n_window: int = DEFAULT_AUDIO_N_WINDOW,
    hop_length: int = DEFAULT_HOP_LENGTH,
    sampling_rate: int = DEFAULT_SAMPLING_RATE,
    audio_timestamp_interval: float | None = None,
    processor = None,
) -> int:
    """估算展开单个 <|audio_pad|> 后的总 token 数（含 <|audio_pad|> 与全部 <k.0 seconds> 锚点文字）。"""
    interval = validate_interval(value = audio_timestamp_interval)
    if interval is None:
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
            _get_feat_extract_output_lengths,
        )

        return int(_get_feat_extract_output_lengths(
            input_lengths = int(feature_length),
            n_window = int(n_window),
        ))
    utils = load_audio_video_utils(processor = processor)
    audio_times = utils.get_audio_token_timestamps(
        feature_length = int(feature_length),
        n_window = int(n_window),
        hop_length = int(hop_length),
        sampling_rate = int(sampling_rate),
    )
    labels = utils.collect_audio_timestamp_labels(
        audio_times = audio_times,
        audio_timestamp_interval = interval,
    )
    return len(audio_times) + sum(int(stamp_tokens_fn(label)) for label in labels)


def has_av_timing_metadata(meta: dict | None) -> bool:
    """判断 av 元数据是否具备按时间轴精确重算 av_tokens 所需的字段。"""
    if not isinstance(meta, dict):
        return False
    has_video = bool(meta.get("video_timestamps") or meta.get("frames_indices"))
    has_audio = bool(meta.get("audio_samples") or meta.get("duration"))
    return has_video and has_audio


def estimate_av_tokens(
    meta: dict,
    stamp_tokens_fn,
    audio_path: Path | str | None = None,
    n_window: int = DEFAULT_AUDIO_N_WINDOW,
    hop_length: int = DEFAULT_HOP_LENGTH,
    sampling_rate: int = DEFAULT_SAMPLING_RATE,
    audio_timestamp_interval: float | None = None,
    processor = None,
) -> int:
    """按音视频时间轴与帧网格计算完整 av 序列 token 数（含外层 <|vision_start|>、<|vision_end|> 与 <|audio_start|>、<|audio_end|>）。"""
    import numpy as np

    from pipeline.eval import mm_media

    interval = validate_interval(value = audio_timestamp_interval)
    audio_samples = int(meta.get("audio_samples") or 0)
    if audio_samples <= 0 and audio_path is not None and Path(audio_path).exists():
        audio_samples = int(np.load(file = audio_path, mmap_mode = "r").shape[0])
    if audio_samples <= 0:
        audio_samples = max(1, int(round(float(meta.get("duration") or 1.0) * sampling_rate)))
    feature_length = int(audio_samples) // int(hop_length)
    origin_shift = float(meta.get("audio_start_seconds") or 0.0)
    utils = load_audio_video_utils(processor = processor)
    audio_times = [
        timestamp + origin_shift
        for timestamp in utils.get_audio_token_timestamps(
            feature_length = feature_length,
            n_window = int(n_window),
            hop_length = int(hop_length),
            sampling_rate = int(sampling_rate),
        )
    ]

    v_ts = meta.get("video_timestamps")
    if v_ts:
        video_times = mm_media.frame_timestamps(indices = list(v_ts), fps = 1.0)
    else:
        video_times = mm_media.frame_timestamps(
            indices = list(meta.get("frames_indices") or []),
            fps = float(meta.get("fps") or 2.0),
        )

    per_frame = (
        (int(meta.get("height") or mm_media.PATCH_FACTOR) // mm_media.PATCH_FACTOR)
        * (int(meta.get("width") or mm_media.PATCH_FACTOR) // mm_media.PATCH_FACTOR)
    )
    labels = utils.collect_av_timestamp_labels(
        audio_times = audio_times,
        video_times = video_times,
        audio_timestamp_interval = interval,
    )
    # 外层 <|vision_start|> + <|vision_end|>（2）以及内部 <|audio_start|> + <|audio_end|>（2）
    return (
        4
        + len(video_times) * (2 + per_frame)
        + len(audio_times)
        + sum(int(stamp_tokens_fn(label)) for label in labels)
    )
