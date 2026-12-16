# Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team.
# Licensed under the Apache License, Version 2.0.
# You may obtain a copy at https://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
#
# merge_audio_video_order adapts the two-pointer merge in Transformers:
# models/qwen3_omni_moe/processing_qwen3_omni_moe.py,
# Qwen3OmniMoeProcessor.replace_multimodal_special_tokens.
# It compares unrounded timestamps in seconds and returns modality/index pairs.

import math

import numpy as np


def validate_audio_timestamp_interval(audio_timestamp_interval):
    """校验音频时间锚点间隔：None 表示关闭，否则必须是有限正数（秒）。"""
    if audio_timestamp_interval is None:
        return None
    if isinstance(audio_timestamp_interval, bool):
        raise ValueError(
            f"audio_timestamp_interval 必须是大于 0 的数字或 None，实际为 {audio_timestamp_interval!r}。",
        )
    interval = float(audio_timestamp_interval)
    if not math.isfinite(interval) or interval <= 0.0:
        raise ValueError(
            f"audio_timestamp_interval 必须大于 0，实际为 {audio_timestamp_interval!r}。",
        )
    return interval


def get_audio_token_timestamps(
    feature_length,
    n_window,
    hop_length,
    sampling_rate,
):
    """按原音频塔的分块和三层卷积，计算输出位置对应的秒数。"""
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        _get_feat_extract_output_lengths,
    )

    chunk_frames = n_window * 2
    timestamps = []
    for chunk_start in range(0, int(feature_length), chunk_frames):
        chunk_length = min(chunk_frames, int(feature_length) - chunk_start)
        output_length = int(_get_feat_extract_output_lengths(
            input_lengths = chunk_length,
            n_window = n_window,
        ))
        frame_indices = chunk_start + np.arange(stop = output_length) * (2 ** 3)
        timestamps.extend((frame_indices * hop_length / sampling_rate).tolist())
    return timestamps


def merge_audio_video_order(audio_times, video_times):
    """按未舍入的秒数归并两路位置，时间相等时视频先放。"""
    video_index = 0
    audio_index = 0
    order = []
    while video_index < len(video_times) and audio_index < len(audio_times):
        if video_times[video_index] <= audio_times[audio_index]:
            order.append(("video", video_index))
            video_index += 1
        else:
            order.append(("audio", audio_index))
            audio_index += 1
    order.extend(("video", index) for index in range(video_index, len(video_times)))
    order.extend(("audio", index) for index in range(audio_index, len(audio_times)))
    return order


def collect_audio_timestamp_labels(audio_times, audio_timestamp_interval = None):
    """返回纯音频展开时插入的全部时间锚点文字列表；关闭锚点时返回空列表。"""
    interval = validate_audio_timestamp_interval(
        audio_timestamp_interval = audio_timestamp_interval,
    )
    if interval is None:
        return []
    labels = []
    prev_bucket = None
    for timestamp in audio_times:
        bucket = int(math.floor((float(timestamp) + 1e-9) / interval))
        if bucket != prev_bucket:
            labels.append(f"<{bucket * interval:.1f} seconds>")
            prev_bucket = bucket
    return labels


def build_audio_placeholder_sequence(
    audio_times,
    audio_token = "<|audio_pad|>",
    audio_timestamp_interval = None,
):
    """构造一段纯音频内部的占位序列（不含外层 <|audio_start|> 与 <|audio_end|>）。"""
    interval = validate_audio_timestamp_interval(
        audio_timestamp_interval = audio_timestamp_interval,
    )
    if interval is None:
        return audio_token * len(audio_times)
    parts = []
    prev_bucket = None
    for timestamp in audio_times:
        bucket = int(math.floor((float(timestamp) + 1e-9) / interval))
        if bucket != prev_bucket:
            parts.append(f"<{bucket * interval:.1f} seconds>")
            prev_bucket = bucket
        parts.append(audio_token)
    return "".join(parts)


def _iter_av_sequence_events(
    audio_times,
    video_times,
    audio_timestamp_interval = None,
):
    """生成音视频交错序列中的事件流：("label", text) / ("video", idx) / ("audio", idx)。

    audio_timestamp_interval 为 None 时保持原 0.1s 全量时间标签（相邻同标签去重）；
    大于 0 时视频帧组保留原生 <t:.1f seconds> 标签（相邻去重），纯音频空档仅在跨度超过
    interval 时按 interval 整数倍块首补插整秒锚点。
    """
    interval = validate_audio_timestamp_interval(
        audio_timestamp_interval = audio_timestamp_interval,
    )
    order = merge_audio_video_order(
        audio_times = audio_times,
        video_times = video_times,
    )
    if interval is None:
        timestamps = {"video": video_times, "audio": audio_times}
        previous_label = None
        for modality, index in order:
            label = f"<{timestamps[modality][index]:.1f} seconds>"
            if label != previous_label:
                yield ("label", label)
                previous_label = label
            yield (modality, index)
        return

    next_video_times = [None] * len(order)
    upcoming_video_time = None
    for pos in range(len(order) - 1, -1, -1):
        modality, index = order[pos]
        if modality == "video":
            upcoming_video_time = float(video_times[index])
        else:
            next_video_times[pos] = upcoming_video_time

    last_anchor_time = None
    previous_label = None
    last_audio_time = float(audio_times[-1]) if audio_times else None
    for pos, (modality, index) in enumerate(order):
        if modality == "video":
            timestamp = float(video_times[index])
            label = f"<{timestamp:.1f} seconds>"
            if label != previous_label:
                yield ("label", label)
                previous_label = label
                last_anchor_time = timestamp
            yield ("video", index)
            continue

        timestamp = float(audio_times[index])
        bucket = int(math.floor((timestamp + 1e-9) / interval))
        bucket_time = bucket * interval
        if last_anchor_time is None:
            label = f"<{bucket_time:.1f} seconds>"
            if label != previous_label:
                yield ("label", label)
                previous_label = label
            last_anchor_time = bucket_time
        else:
            target_time = next_video_times[pos]
            if target_time is None:
                target_time = last_audio_time
            if (
                target_time is not None
                and target_time - last_anchor_time > interval + 1e-6
                and bucket_time > last_anchor_time + 1e-6
            ):
                label = f"<{bucket_time:.1f} seconds>"
                if label != previous_label:
                    yield ("label", label)
                    previous_label = label
                    last_anchor_time = bucket_time
        yield ("audio", index)


def collect_av_timestamp_labels(
    audio_times,
    video_times,
    audio_timestamp_interval = None,
):
    """返回音视频交错序列中实际写入的全部时间锚点文字列表。"""
    return [
        payload
        for kind, payload in _iter_av_sequence_events(
            audio_times = audio_times,
            video_times = video_times,
            audio_timestamp_interval = audio_timestamp_interval,
        )
        if kind == "label"
    ]


def build_av_placeholder_sequence(
    audio_times,
    video_times,
    frame_length,
    audio_start_token = "<|audio_start|>",
    audio_end_token = "<|audio_end|>",
    audio_token = "<|audio_pad|>",
    vision_start_token = "<|vision_start|>",
    vision_end_token = "<|vision_end|>",
    video_token = "<|video_pad|>",
    audio_timestamp_interval = None,
):
    """构造联合音视频占位序列（含 <|audio_start|> 与 <|audio_end|>）。"""
    video_block = vision_start_token + video_token * int(frame_length) + vision_end_token
    parts = [audio_start_token]
    for kind, payload in _iter_av_sequence_events(
        audio_times = audio_times,
        video_times = video_times,
        audio_timestamp_interval = audio_timestamp_interval,
    ):
        if kind == "label":
            parts.append(payload)
        elif kind == "video":
            parts.append(video_block)
        else:
            parts.append(audio_token)
    parts.append(audio_end_token)
    return "".join(parts)
