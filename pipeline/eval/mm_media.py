"""多模态评测（任务 #72）的媒体准备：把评测集中的图片、视频、音频整理成两种推理引擎读入后结果完全相同的文件。

识图和视频的评测由 vLLM 与 transformers 两种引擎处理（pipeline/eval/mm_vllm.py、mm_hf.py），两边各自调用一份
transformers 的图像、视频预处理（vLLM 镜像中是 transformers 5.23，宿主机是 5.16）。为了让两边看到完全相同的像素，
缩放在这里事先做好：按融合模型目录的预处理配置（processor_config.json）算出目标尺寸，用与 transformers 的
torchvision 后端相同的 `torchvision.transforms.v2.functional.resize`（双三次、antialias）缩放 uint8 像素。预处理再
遇到这些文件时，算出的目标尺寸等于现有尺寸，torchvision 的 resize 在尺寸相同时原样返回，于是两边的输入都只是这里
缩放好的像素。

- 图片：转成 RGB（与 transformers 的 convert_to_rgb 相同），按 Qwen2-VL 的 smart_resize（因子 32，最少 65,536、
  最多 16,777,216 像素）缩放，存成 PNG。
- 视频：按 Qwen3-VL 视频预处理的默认规则取帧（每秒 2 帧、最少 4 帧、最多 768 帧，在整段视频上等距取帧并四舍五入到
  帧号），按 qwen-vl-utils 的每帧像素上限（transformers 的 cap_pixels_per_frame = True：每帧不超过 768 个视觉
  token 的像素，也不超过总预算 25,165,824 像素平均到每帧的份额）算出统一的目标尺寸，分块解码、缩放，存成
  （帧数, 高, 宽, 3）的 uint8 数组（.npy），另存帧号、原始帧率等元数据（.json）。推理时把数组和元数据交给预处理，
  不再取帧（do_sample_frames = False），时间标签按帧号与帧率计算，与预处理自己取帧时相同。
- 音频：用 ffmpeg 转成 16 kHz 单声道 FLAC（音频塔的输入采样率）。
- 带时间标签的纯音频（时间段提问 makesense_ts_tsaudio）：音频文件与纯音频相同，提示中的音频写成融合 processor 联合音视频时的
  交错写法、只是没有视频帧（timed_audio_ids：每个音频 token 位置前写 "<{t:.1f} seconds>"，相邻同标签共用）。
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

# 融合模型目录 processor_config.json 中的取值（Qwen3.5 的视觉塔：patch 16、合并 2 × 2、时间方向 2 帧一组）
PATCH_FACTOR = 32
TEMPORAL_FACTOR = 2
IMAGE_MIN_PIXELS = 65536
IMAGE_MAX_PIXELS = 16777216
VIDEO_MIN_PIXELS = 4096
VIDEO_MAX_PIXELS = 25165824
VIDEO_FPS = 2.0
VIDEO_MIN_FRAMES = 4
VIDEO_MAX_FRAMES = 768
# qwen-vl-utils 的每帧视觉 token 上限（transformers 的 max_video_tokens）
VIDEO_MAX_TOKENS_PER_FRAME = 768
SAMPLING_RATE = 16000
DECODE_CHUNK = 32


def image_target_size(height: int, width: int) -> tuple:
    """图片缩放后的 (高, 宽)：transformers 中 Qwen2-VL 图像预处理的 smart_resize。"""
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    return smart_resize(
        height = height,
        width = width,
        factor = PATCH_FACTOR,
        min_pixels = IMAGE_MIN_PIXELS,
        max_pixels = IMAGE_MAX_PIXELS,
    )


def resize_uint8(frames, height: int, width: int):
    """（N, 3, H, W）的 uint8 张量缩放到 (height, width)，与 transformers torchvision 后端的 resize 相同。"""
    from torchvision.transforms.v2 import functional as tvF

    return tvF.resize(
        inpt = frames,
        size = [height, width],
        interpolation = tvF.InterpolationMode.BICUBIC,
        antialias = True,
    )


def prepare_image(image, out_path: Path) -> dict:
    """PIL 图片转 RGB、缩放到目标尺寸、存成 PNG，返回 {"path", "height", "width", "tokens"}。"""
    import numpy as np
    import torch
    from PIL import Image

    if image.mode != "RGB":
        image = image.convert(mode = "RGB")
    height, width = image.height, image.width
    target_height, target_width = image_target_size(height = height, width = width)
    if (target_height, target_width) != (height, width):
        array = torch.from_numpy(np.asarray(a = image)).permute(2, 0, 1).unsqueeze(dim = 0).contiguous()
        array = resize_uint8(frames = array, height = target_height, width = target_width)
        image = Image.fromarray(obj = array[0].permute(1, 2, 0).numpy())
    out_path = Path(out_path)
    out_path.parent.mkdir(parents = True, exist_ok = True)
    temporary = out_path.with_name(out_path.name + ".tmp.png")
    image.save(fp = temporary, format = "PNG")
    temporary.replace(target = out_path)
    return {
        "path": str(out_path),
        "height": target_height,
        "width": target_width,
        "tokens": image_tokens(height = target_height, width = target_width),
    }


def image_tokens(height: int, width: int) -> int:
    """一张缩放好的图片在语言模型中占的 token 数（合并后的网格大小）。"""
    return (height // PATCH_FACTOR) * (width // PATCH_FACTOR)


def sample_frame_indices(total_frames: int, fps: float) -> list:
    """Qwen3-VL 视频预处理 sample_frames 的默认取帧：按每秒 2 帧算帧数，限制在 [4, 768] 且不超过总帧数，在
    [0, 总帧数 - 1] 上等距取点并四舍五入。"""
    import numpy as np

    count = int(total_frames / fps * VIDEO_FPS)
    count = min(max(count, VIDEO_MIN_FRAMES), VIDEO_MAX_FRAMES, total_frames)
    return np.linspace(0, total_frames - 1, count).round().astype(int).tolist()


def video_target_size(frame_count: int, height: int, width: int) -> tuple:
    """视频帧缩放后的 (高, 宽)：每帧像素上限按 qwen-vl-utils（cap_pixels_per_frame = True），再用 Qwen3-VL 视频
    预处理的 smart_resize。"""
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize

    frame_cap = VIDEO_MAX_TOKENS_PER_FRAME * PATCH_FACTOR * PATCH_FACTOR
    per_frame = max(min(frame_cap, VIDEO_MAX_PIXELS // frame_count), int(VIDEO_MIN_PIXELS * 1.05))
    return smart_resize(
        num_frames = frame_count,
        height = height,
        width = width,
        temporal_factor = TEMPORAL_FACTOR,
        factor = PATCH_FACTOR,
        min_pixels = VIDEO_MIN_PIXELS,
        max_pixels = per_frame * frame_count,
    )


def video_tokens(frame_count: int, height: int, width: int) -> int:
    """视频在语言模型中的视觉 token 数（不含时间标签）：两帧一组，每组 (高/32) × (宽/32)。"""
    groups = math.ceil(frame_count / TEMPORAL_FACTOR)
    return groups * (height // PATCH_FACTOR) * (width // PATCH_FACTOR)


def frame_timestamps(indices: list, fps: float) -> list:
    """每组帧的时间（秒），与 transformers Qwen3VLProcessor._calculate_timestamps 相同：帧数补到偶数（重复最后一帧），
    每组取首尾两帧时间的平均。"""
    indices = list(indices)
    if len(indices) % TEMPORAL_FACTOR != 0:
        indices.extend(indices[-1] for _ in range(TEMPORAL_FACTOR - len(indices) % TEMPORAL_FACTOR))
    times = [index / fps for index in indices]
    return [(times[i] + times[i + TEMPORAL_FACTOR - 1]) / 2 for i in range(0, len(times), TEMPORAL_FACTOR)]


def prepare_video(video_path: Path, out_stem: Path) -> dict:
    """取帧、缩放视频，写 <out_stem>.npy（帧数, 高, 宽, 3）与 <out_stem>.json（元数据），返回元数据。"""
    import numpy as np
    from torchcodec.decoders import VideoDecoder

    decoder = VideoDecoder(source = str(video_path), dimension_order = "NCHW")
    total = int(decoder.metadata.num_frames)
    fps = float(decoder.metadata.average_fps)
    height, width = int(decoder.metadata.height), int(decoder.metadata.width)
    indices = sample_frame_indices(total_frames = total, fps = fps)
    target_height, target_width = video_target_size(frame_count = len(indices), height = height, width = width)
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents = True, exist_ok = True)
    temporary = out_stem.with_name(out_stem.name + ".tmp.npy")
    frames = np.lib.format.open_memmap(
        filename = str(temporary),
        mode = "w+",
        dtype = np.uint8,
        shape = (len(indices), target_height, target_width, 3),
    )
    for start in range(0, len(indices), DECODE_CHUNK):
        chunk = decoder.get_frames_at(indices = indices[start: start + DECODE_CHUNK]).data
        chunk = resize_uint8(frames = chunk, height = target_height, width = target_width)
        frames[start: start + chunk.shape[0]] = chunk.permute(0, 2, 3, 1).numpy()
    frames.flush()
    del frames
    temporary.replace(target = out_stem.with_suffix(".npy"))
    meta = {
        "total_num_frames": total,
        "fps": fps,
        "duration": float(decoder.metadata.duration_seconds) if decoder.metadata.duration_seconds else total / fps,
        "source_height": height,
        "source_width": width,
        "height": target_height,
        "width": target_width,
        "frames_indices": [int(index) for index in indices],
        "tokens": video_tokens(frame_count = len(indices), height = target_height, width = target_width),
    }
    write_json(path = out_stem.with_suffix(".json"), data = meta)
    return meta


_PROCESSORS = {}


def fused_processor(model_dir: Path):
    """融合模型目录的 processor（trust_remote_code；每个进程载入一次）。"""
    key = str(Path(model_dir).resolve())
    if key not in _PROCESSORS:
        from transformers import AutoProcessor

        _PROCESSORS[key] = AutoProcessor.from_pretrained(pretrained_model_name_or_path = key, trust_remote_code = True)
    return _PROCESSORS[key]


def fused_module(processor, name: str):
    """融合 processor 所在的动态模块（name 为 None）或同一包中的模块（例如 "media_io"）。"""
    import importlib
    import sys

    module = sys.modules[type(processor).__module__]
    if name is None:
        return module
    return importlib.import_module(name = f"{module.__package__}.{name}")


def prepare_av(video_path: Path, out_stem: Path, model_dir: Path) -> dict:
    """音视频混合：按融合模型 media_io.load_audio_video 的规则从同一个文件读出画面与音轨，帧缩放后存盘。

    与 load_audio_video 相同的部分：torchcodec 解码（视频 NHWC、音频 16 kHz 单声道）、先用 _check_audio_timeline 检查音轨
    时间连续（不连续时抛 ValueError，与融合模型相同）、取帧用融合 processor 的 video_processor.sample_frames（每秒 2 帧）、
    音频取整段（从音轨起点开始）、两路时间以较早的起点为 0。不同之处只有两点：帧分块解码后立即缩放（目标尺寸与融合
    processor 的视频预处理在 cap_pixels_per_frame = True 时相同，见 video_target_size），以及结果写成文件：
    <out_stem>.frames.npy（帧数, 高, 宽, 3）uint8、<out_stem>.audio.npy float32 波形、<out_stem>.json（元数据、每帧
    时间、音频起点、交错后的 token 数）。读回见 load_av，交给融合 processor 见 fused_av_inputs。
    """
    import numpy as np
    from torchcodec.decoders import AudioDecoder, VideoDecoder
    from transformers.video_utils import VideoMetadata

    processor = fused_processor(model_dir = model_dir)
    media_io = fused_module(processor = processor, name = "media_io")
    video_path = Path(video_path)
    video_decoder = VideoDecoder(source = video_path, dimension_order = "NHWC")
    audio_decoder = AudioDecoder(source = video_path, sample_rate = SAMPLING_RATE, num_channels = 1)
    media_io._check_audio_timeline(video_path = video_path, stream_index = audio_decoder.stream_index)
    metadata = VideoMetadata(
        total_num_frames = video_decoder.metadata.num_frames,
        fps = video_decoder.metadata.average_fps,
        width = video_decoder.metadata.width,
        height = video_decoder.metadata.height,
        duration = video_decoder.metadata.duration_seconds,
        video_backend = "torchcodec",
    )
    indices = [int(index) for index in processor.video_processor.sample_frames(metadata = metadata, fps = None, num_frames = None)]
    height, width = int(metadata.height), int(metadata.width)
    target_height, target_width = video_target_size(frame_count = len(indices), height = height, width = width)
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents = True, exist_ok = True)
    frames_path = out_stem.with_name(out_stem.name + ".frames.npy")
    audio_path = out_stem.with_name(out_stem.name + ".audio.npy")
    temporary = frames_path.with_name(frames_path.name + ".tmp.npy")
    frames = np.lib.format.open_memmap(
        filename = str(temporary),
        mode = "w+",
        dtype = np.uint8,
        shape = (len(indices), target_height, target_width, 3),
    )
    pts = []
    for start in range(0, len(indices), DECODE_CHUNK):
        batch = video_decoder.get_frames_at(indices = indices[start: start + DECODE_CHUNK])
        chunk = resize_uint8(frames = batch.data.permute(0, 3, 1, 2), height = target_height, width = target_width)
        frames[start: start + chunk.shape[0]] = chunk.permute(0, 2, 3, 1).numpy()
        pts.extend(float(value) for value in batch.pts_seconds)
    frames.flush()
    del frames
    temporary.replace(target = frames_path)
    samples = audio_decoder.get_samples_played_in_range(start_seconds = audio_decoder.metadata.begin_stream_seconds)
    if len(indices) == 0 or samples.data.shape[-1] == 0:
        raise ValueError("联合输入的视频轨道和音频轨道都需要包含有效数据。")
    wave = samples.data.squeeze(dim = 0).contiguous().numpy().astype(np.float32, copy = False)
    temporary = audio_path.with_name(audio_path.name + ".tmp.npy")
    np.save(file = temporary, arr = wave)
    temporary.replace(target = audio_path)
    origin = min(pts[0], float(samples.pts_seconds))
    meta = {
        "total_num_frames": int(metadata.total_num_frames),
        "fps": float(metadata.fps),
        "duration": float(metadata.duration) if metadata.duration else None,
        "source_height": height,
        "source_width": width,
        "height": target_height,
        "width": target_width,
        "frames_indices": indices,
        "video_timestamps": [value - origin for value in pts],
        "audio_start_seconds": float(samples.pts_seconds) - origin,
        "audio_samples": int(wave.shape[0]),
        "frames": str(frames_path),
        "audio": str(audio_path),
    }
    write_json(path = out_stem.with_suffix(".json"), data = meta)
    decoded = load_av(prepared = {"frames": str(frames_path), "audio": str(audio_path), "meta": meta})
    ids = fused_av_inputs(processor = processor, decoded = decoded, text = "<|vision_start|><|video_pad|><|vision_end|>")["input_ids"][0]
    meta["av_tokens"] = int(ids.shape[0])
    write_json(path = out_stem.with_suffix(".json"), data = meta)
    return meta


def load_av(prepared: dict) -> dict:
    """读回 prepare_av 的文件，返回与融合模型 media_io.load_audio_video 相同结构的字典。prepared 为
    {"frames", "audio", "meta"}，meta 可以是 .json 路径或已读出的字典。"""
    import numpy as np
    import torch
    from transformers.video_utils import VideoMetadata

    meta = prepared["meta"]
    if not isinstance(meta, dict):
        meta = json.loads(s = Path(meta).read_text(encoding = "utf-8"))
    metadata = VideoMetadata(
        total_num_frames = meta["total_num_frames"],
        fps = meta["fps"],
        width = meta["source_width"],
        height = meta["source_height"],
        duration = meta["duration"],
        video_backend = "torchcodec",
    )
    metadata.frames_indices = list(meta["frames_indices"])
    return {
        "video": torch.from_numpy(np.load(file = prepared["frames"])).contiguous(),
        "audio": np.load(file = prepared["audio"]),
        "metadata": metadata,
        "video_timestamps": list(meta["video_timestamps"]),
        "audio_start_seconds": float(meta["audio_start_seconds"]),
    }


def fused_av_inputs(processor, decoded: dict, text: str, video_kwargs: dict | None = None):
    """用融合 processor 的 use_audio_in_video 模式处理一段音视频，只把读文件（media_io.load_audio_video）换成返回
    decoded；其余（取特征、按时间交错、时间标签、帧的预处理）都是融合 processor 自己的代码。视频预处理带
    cap_pixels_per_frame = True（与 mm_hf 中直接读文件时相同）。video_kwargs 原样交给视频预处理（vLLM 插件用它传入
    do_rescale = False、do_normalize = False，与 vLLM 自己的视频路径相同，归一化在 GPU 上做）。"""
    module = fused_module(processor = processor, name = None)
    original = module.load_audio_video
    module.load_audio_video = lambda **_: decoded
    try:
        return processor(
            text = [text],
            videos = ["prepared"],
            use_audio_in_video = True,
            return_tensors = "pt",
            cap_pixels_per_frame = True,
            **(video_kwargs or {}),
        )
    finally:
        module.load_audio_video = original


def audio_time_labels(processor, samples: int) -> list:
    """一段纯音频（samples 个 16 kHz 采样点）每个音频 token 位置的时间标签 "<{t:.1f} seconds>"。秒数由融合模型目录
    audio_video_utils.py 的 get_audio_token_timestamps 算出（按音频塔的分块与三层卷积，每个输出位置对应的秒数），参数与
    融合 processor 联合音视频时相同：特征帧数为采样点数整除 hop_length，n_window 为 processor 的 audio_n_window。纯音频
    从 0 秒开始，标签的写法与融合 processor 的 _Qwen3_5AudioVideoProcessor.replace_video_token 相同。"""
    utils = fused_module(processor = processor, name = "audio_video_utils")
    extractor = processor.feature_extractor
    seconds = utils.get_audio_token_timestamps(
        feature_length = int(samples) // extractor.hop_length,
        n_window = processor.audio_n_window,
        hop_length = extractor.hop_length,
        sampling_rate = extractor.sampling_rate,
    )
    return [f"<{value:.1f} seconds>" for value in seconds]


def timed_audio_text(labels: list, audio_token: str = "<|audio_pad|>") -> str:
    """带时间标签的音频序列（文字写法，不含首尾的 <|audio_start|>、<|audio_end|>）：每个音频位置前写它的时间标签，与前一个
    位置的标签相同时共用（不再写），再写一个音频标记。规则与融合 processor 联合音视频时的 replace_video_token 相同，只是
    没有视频帧。"""
    parts = []
    previous = None
    for label in labels:
        if label != previous:
            parts.append(label)
            previous = label
        parts.append(audio_token)
    return "".join(parts)


def timed_audio_ids(processor, samples: int) -> list:
    """带时间标签的音频序列的 token id（不含首尾的 <|audio_start|>、<|audio_end|>）：时间标签按文字分词，音频位置为
    <|audio_pad|> 的 id，<|audio_pad|> 的个数等于这段音频的音频 token 数。<|audio_pad|> 是特殊标记，分词时文字在它两侧
    分开处理，所以逐个标签分词再拼接与整串文字一起分词的结果相同（--check 中与 transformers 一侧整串分词的结果核对）。"""
    tokenizer = processor.tokenizer
    audio_id = tokenizer.convert_tokens_to_ids(tokens = processor.audio_token)
    cache = {}
    ids = []
    previous = None
    for label in audio_time_labels(processor = processor, samples = samples):
        if label != previous:
            if label not in cache:
                cache[label] = list(tokenizer.encode(text = label, add_special_tokens = False))
            ids.extend(cache[label])
            previous = label
        ids.append(audio_id)
    return ids


def vllm_video_metadata(meta: dict) -> dict:
    """交给 vLLM 的视频元数据（transformers VideoMetadata 的字段）：帧号、原始帧率与总帧数，已经取好帧。"""
    return {
        "total_num_frames": meta["total_num_frames"],
        "fps": meta["fps"],
        "duration": meta["duration"],
        "width": meta["width"],
        "height": meta["height"],
        "frames_indices": list(meta["frames_indices"]),
        "video_backend": "torchcodec",
        "do_sample_frames": False,
    }


def convert_audio(source, out_path: Path) -> float:
    """用 ffmpeg 把音频（文件路径或字节）转成 16 kHz 单声道 FLAC，返回时长（秒）。"""
    import soundfile as sf

    out_path = Path(out_path)
    out_path.parent.mkdir(parents = True, exist_ok = True)
    temporary = out_path.with_name(out_path.name + ".tmp.flac")
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y"]
    if isinstance(source, (bytes, bytearray)):
        command += ["-i", "pipe:0"]
        data = bytes(source)
    else:
        command += ["-i", str(source)]
        data = None
    command += ["-ac", "1", "-ar", str(SAMPLING_RATE), "-c:a", "flac", "-f", "flac", str(temporary)]
    result = subprocess.run(args = command, input = data, capture_output = True, check = False)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg 转换失败：{result.stderr.decode(errors = 'replace')[:300]}")
    temporary.replace(target = out_path)
    return float(sf.info(file = str(out_path)).duration)


def resample(wave, sample_rate: int):
    """浮点波形用 ffmpeg 转成 16 kHz（与 convert_audio 相同的重采样），返回 float32 数组。"""
    import numpy as np

    wave = np.asarray(a = wave, dtype = np.float32)
    if int(sample_rate) == SAMPLING_RATE:
        return wave
    command = [
        "ffmpeg", "-nostdin", "-v", "error",
        "-f", "f32le", "-ar", str(int(sample_rate)), "-ac", "1", "-i", "pipe:0",
        "-f", "f32le", "-ar", str(SAMPLING_RATE), "-ac", "1", "pipe:1",
    ]
    result = subprocess.run(args = command, input = wave.tobytes(), capture_output = True, check = False)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg 重采样失败：{result.stderr.decode(errors = 'replace')[:300]}")
    return np.frombuffer(buffer = result.stdout, dtype = np.float32).copy()


def write_waveform(wave, sample_rate: int, out_path: Path) -> float:
    """浮点波形写成 16 kHz 单声道 FLAC（采样率不同时先写临时 WAV 再用 ffmpeg 转换），返回时长（秒）。"""
    import numpy as np
    import soundfile as sf

    out_path = Path(out_path)
    out_path.parent.mkdir(parents = True, exist_ok = True)
    wave = np.asarray(a = wave, dtype = np.float32)
    if int(sample_rate) == SAMPLING_RATE:
        temporary = out_path.with_name(out_path.name + ".tmp.flac")
        sf.write(file = str(temporary), data = wave, samplerate = SAMPLING_RATE, format = "FLAC")
        temporary.replace(target = out_path)
        return len(wave) / SAMPLING_RATE
    temporary = out_path.with_name(out_path.name + ".tmp.wav")
    sf.write(file = str(temporary), data = wave, samplerate = int(sample_rate), format = "WAV", subtype = "FLOAT")
    try:
        return convert_audio(source = temporary, out_path = out_path)
    finally:
        temporary.unlink(missing_ok = True)


def write_json(path: Path, data) -> None:
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(data = json.dumps(obj = data, ensure_ascii = False) + "\n", encoding = "utf-8")
    temporary.replace(target = path)
