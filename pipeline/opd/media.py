"""全模态学生输入构造与特权教师提示嫁接（任务 #83）。

学生输入支持五种模态组合：text、audio、image、video、av。
教师输入只允许 text、image、video，严禁包含音频或音视频原始轨。
学生生成出的助手轮 token ID 直接拼在提示 token ID 之后，不经过解码再重分词。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from pipeline.opd import SAMPLING_RATE, STUDENT_MODALITIES, TEACHER_MODALITIES
from pipeline.train.data import IGNORE_INDEX, PROMPT_FORMATS, load_audio


def content_modalities(content: list) -> set:
    """提取一条消息内容中包含的媒体模态集合（不含纯 text）。"""
    return {part["type"] for part in content if part["type"] != "text"}


def content_has_vision(content: list) -> bool:
    """判断内容中是否包含需要视觉塔的模态（image、video、av）。"""
    return bool(content_modalities(content = content) & {"image", "video", "av"})


def validate_student_content(content: list, modality: str | None = None) -> None:
    """核对学生消息内容仅使用支持的模态。"""
    if modality is not None and modality not in STUDENT_MODALITIES:
        raise ValueError(f"未知学生模态：{modality}，可选 {STUDENT_MODALITIES}")
    found = content_modalities(content = content)
    unknown = found - {"image", "video", "audio", "av"}
    if unknown:
        raise ValueError(f"学生消息包含不支持的模态：{sorted(unknown)}")


def validate_teacher_content(content: list) -> None:
    """核对特权教师消息绝不含音频或音视频轨（只能是 text / image / video）。"""
    found = content_modalities(content = content)
    forbidden = found - set(TEACHER_MODALITIES)
    if forbidden:
        raise ValueError(f"特权教师提示不允许包含音频/音视频模态：{sorted(forbidden)}")


def render_messages(
    processor,
    content: list,
    thinking: bool,
    system: str | None = None,
) -> str:
    """按融合模型 chat template 渲染对话提示（结尾带生成提示头）。"""
    parts = []
    for part in content:
        kind = part["type"]
        if kind == "text":
            parts.append({"type": "text", "text": part["text"]})
        elif kind == "image":
            parts.append({"type": "image"})
        elif kind in ("video", "av"):
            parts.append({"type": "video"})
        elif kind == "audio":
            parts.append({"type": "audio", "audio": str(part["path"])})
        else:
            raise ValueError(f"未知消息片段类型：{kind}")
    conversation = [{"role": "user", "content": parts}]
    if system is not None:
        conversation.insert(0, {"role": "system", "content": system})
    text = processor.apply_chat_template(
        conversation = conversation,
        tokenize = False,
        add_generation_prompt = True,
        enable_thinking = bool(thinking),
    )
    if any(part["type"] == "video" for part in content) and not any(part["type"] == "av" for part in content):
        text = text.replace("<|vision_start|><|video_pad|><|vision_end|>", "<|video_pad|>")
    return text


def _load_pil_images(paths: list) -> list:
    from PIL import Image

    images = []
    for path in paths:
        with Image.open(fp = path) as handle:
            images.append(handle.convert(mode = "RGB"))
    return images


def _video_metadata_from_dict(meta: dict):
    from transformers.video_utils import VideoMetadata

    return VideoMetadata(
        total_num_frames = meta["total_num_frames"],
        fps = meta["fps"],
        width = meta["width"],
        height = meta["height"],
        duration = meta["duration"],
        video_backend = "torchcodec",
        frames_indices = list(meta["frames_indices"]),
    )


def _concat_generated_tokens(inputs: dict, gen_ids: list) -> dict:
    """把保存的学生生成 token ID 直接拼接到已展开多模态占位的 prompt_inputs 末尾，不重分词。"""
    if not gen_ids:
        return dict(inputs)
    gen = torch.tensor(data = [gen_ids], dtype = inputs["input_ids"].dtype)
    out = dict(inputs)
    out["input_ids"] = torch.cat(tensors = [inputs["input_ids"], gen], dim = 1)
    out["attention_mask"] = torch.cat(
        tensors = [inputs["attention_mask"], torch.ones_like(input = gen, dtype = inputs["attention_mask"].dtype)],
        dim = 1,
    )
    if "mm_token_type_ids" in inputs:
        out["mm_token_type_ids"] = torch.cat(
            tensors = [inputs["mm_token_type_ids"], torch.zeros_like(input = gen, dtype = inputs["mm_token_type_ids"].dtype)],
            dim = 1,
        )
    return out


def build_prompt_inputs(
    processor,
    content: list,
    thinking: bool,
    system: str | None = None,
    prompt_format: str = "chat",
) -> dict:
    """构造仅包含提示部分的 transformers 模型输入（已完成图像/视频/音频占位符展开）。

    prompt_format 支持：
    - "chat"（默认）：按对话模板 apply_chat_template 渲染；
    - "cpt"：纯音频续写格式（不套对话模板，仅允许 audio 与可选 text 前后缀），按
      audio_start_token + audio_token + audio_end_token 交由 processor 展开（自动插入 1.0s 时间锚点）。
    """
    if prompt_format not in PROMPT_FORMATS:
        raise ValueError(f"未知的样本格式：{prompt_format}，可选 {PROMPT_FORMATS}")

    if prompt_format == "cpt":
        modalities = content_modalities(content = content)
        forbidden = modalities - {"audio"}
        if forbidden:
            raise ValueError(f"cpt 续写格式仅支持 audio（可附带可选 text），不支持模态：{sorted(forbidden)}")
        if "audio" not in modalities:
            raise ValueError("cpt 续写格式必须包含至少一段 audio 内容")
        audio_marker = processor.audio_start_token + processor.audio_token + processor.audio_end_token
        prompt_pieces = []
        waves = []
        for part in content:
            kind = part["type"]
            if kind == "text":
                prompt_pieces.append(str(part["text"]))
            elif kind == "audio":
                prompt_pieces.append(audio_marker)
                if part.get("waveform") is not None:
                    waves.append(np.asarray(a = part["waveform"], dtype = np.float32))
                else:
                    waves.append(load_audio(path = part["path"]))
            else:
                raise ValueError(f"cpt 续写格式不支持消息片段类型：{kind}")
        prompt_text = "".join(prompt_pieces)
        return dict(
            processor(
                text = [prompt_text],
                audio = waves,
                sampling_rate = SAMPLING_RATE,
                return_tensors = "pt",
            )
        )

    prompt_text = render_messages(
        processor = processor,
        content = content,
        thinking = thinking,
        system = system,
    )
    images = [part["path"] for part in content if part["type"] == "image"]
    videos = [part for part in content if part["type"] == "video"]
    audios = [part for part in content if part["type"] == "audio"]
    avs = [part for part in content if part["type"] == "av"]

    if avs:
        if images or videos or audios:
            raise ValueError("av 模态不能与单独的 image/video/audio 混在同一条样本中")
        av_part = avs[0]
        if av_part.get("prep") is not None:
            from pipeline.eval.mm_media import fused_av_inputs, load_av

            decoded = load_av(prepared = av_part["prep"])
            inputs = fused_av_inputs(
                processor = processor,
                decoded = decoded,
                text = prompt_text,
            )
            return dict(inputs)
        inputs = processor(
            text = [prompt_text],
            videos = [str(av_part["path"])],
            use_audio_in_video = True,
            cap_pixels_per_frame = True,
            return_tensors = "pt",
        )
        return dict(inputs)

    kwargs = {"text": [prompt_text], "return_tensors": "pt"}
    if images:
        kwargs["images"] = _load_pil_images(paths = images)
    if videos:
        video = videos[0]
        kwargs["videos"] = [np.load(file = video["frames"])]
        kwargs["video_metadata"] = [_video_metadata_from_dict(meta = video["meta"])]
        kwargs["do_sample_frames"] = False
        kwargs["cap_pixels_per_frame"] = True
    if audios:
        waves = []
        for part in audios:
            if part.get("waveform") is not None:
                waves.append(np.asarray(a = part["waveform"], dtype = np.float32))
            else:
                waves.append(load_audio(path = part["path"]))
        kwargs["audio"] = waves
        kwargs["sampling_rate"] = SAMPLING_RATE
    return dict(processor(**kwargs))


def build_student_inputs(
    processor,
    content: list,
    thinking: bool,
    gen_ids: list,
    system: str | None = None,
    prompt_format: str = "chat",
) -> tuple:
    """构造学生前向的完整输入，直接拼接 gen_ids。返回 (inputs_dict, prompt_len)。"""
    validate_student_content(content = content)
    prompt_inputs = build_prompt_inputs(
        processor = processor,
        content = content,
        thinking = thinking,
        system = system,
        prompt_format = prompt_format,
    )
    prompt_len = int(prompt_inputs["input_ids"].shape[1])
    full_inputs = _concat_generated_tokens(inputs = prompt_inputs, gen_ids = gen_ids)
    return full_inputs, prompt_len


def build_teacher_inputs(
    processor,
    content: list,
    thinking: bool,
    gen_ids: list,
    system: str | None = None,
) -> tuple:
    """将学生生成 token ID 直接嫁接到特权教师提示（无音频），返回 (inputs_dict, prompt_len, loss_index, loss_targets)。"""
    validate_teacher_content(content = content)
    prompt_inputs = build_prompt_inputs(
        processor = processor,
        content = content,
        thinking = thinking,
        system = system,
    )
    if "input_features" in prompt_inputs or "feature_attention_mask" in prompt_inputs:
        raise ValueError("教师输入不应包含音频特征")
    prompt_len = int(prompt_inputs["input_ids"].shape[1])
    if prompt_len < 1:
        raise ValueError("教师提示长度必须至少为 1")
    full_inputs = _concat_generated_tokens(inputs = prompt_inputs, gen_ids = gen_ids)
    labels = torch.full(
        size = (1, prompt_len + len(gen_ids)),
        fill_value = IGNORE_INDEX,
        dtype = torch.long,
    )
    if gen_ids:
        labels[0, prompt_len:] = torch.tensor(data = gen_ids, dtype = torch.long)
    targets = (labels[0] != IGNORE_INDEX).nonzero(as_tuple = True)[0]
    loss_index = targets - 1
    loss_targets = full_inputs["input_ids"][0, targets]
    return full_inputs, prompt_len, loss_index, loss_targets


def move_multimodal_inputs(inputs: dict, device, float_dtype: torch.dtype) -> dict:
    """把单条多模态输入张量搬到目标设备；浮点视觉/音频特征转为模型计算精度。"""
    float_keys = {"input_features", "pixel_values", "pixel_values_videos"}
    keep_keys = (
        "input_ids",
        "attention_mask",
        "mm_token_type_ids",
        "input_features",
        "feature_attention_mask",
        "pixel_values",
        "image_grid_thw",
        "pixel_values_videos",
        "video_grid_thw",
    )
    moved = {}
    for key in keep_keys:
        if key not in inputs or inputs[key] is None:
            continue
        tensor = inputs[key].to(device = device, non_blocking = True)
        if key in float_keys:
            tensor = tensor.to(dtype = float_dtype)
        moved[key] = tensor
    return moved


def model_hidden_states(model, inputs: dict) -> torch.Tensor:
    """对单条全模态输入前向一次，返回语言模型最后一层隐状态 [L, H]。"""
    call_kwargs = {
        "input_ids": inputs["input_ids"],
        "attention_mask": inputs.get("attention_mask"),
        "mm_token_type_ids": inputs.get("mm_token_type_ids"),
        "use_cache": False,
    }
    for key in (
        "input_features",
        "feature_attention_mask",
        "pixel_values",
        "image_grid_thw",
        "pixel_values_videos",
        "video_grid_thw",
    ):
        if key in inputs:
            call_kwargs[key] = inputs[key]
    outputs = model.model(**call_kwargs)
    return outputs.last_hidden_state[0]
