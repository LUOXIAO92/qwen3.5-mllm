"""融合模型（Qwen3.5 视觉塔与语言模型 + Qwen3-Omni 音频塔 + projector）的 vLLM 树外模型（任务 #72）。只在 vLLM 容器中
导入（镜像 vllm/vllm-openai:nightly-x86_64，vLLM 0.34、transformers 5.23）。

注册：pipeline/eval/mm_vllm.py 在任务目录中写一个只有入口点的 dist-info（vllm.general_plugins → register），容器的
PYTHONPATH 包含它，vLLM 在每个进程（前端、EngineCore、worker）启动时调用 register()，把融合模型 config.json 中的
架构名 Qwen3_5MLLMForConditionalGeneration 登记到这个类。

模型：继承 vLLM 原生的 Qwen3_5ForConditionalGeneration，语言模型（线性注意力与全注意力混合，递推状态由 vLLM 管理）
与视觉塔都用 vLLM 的实现；另外挂上融合模型自己的音频塔与 projector：音频塔是融合模型代码所用的 transformers
Qwen3OmniMoeAudioEncoder，projector 是融合模型目录 modeling_qwen3_5_mllm.py 中的 Qwen3_5MLLMAudioProjector，音频向量
由同一文件中 Qwen3_5MLLMModel.get_audio_features 算出（直接调用这个函数，self 换成本模型）。音频塔不走 KV 缓存，
在 embed_multimodal 中按普通 PyTorch 模块调用。权重：model.visual.*、model.language_model.* 按 vLLM 原生的映射载入，
model.audio_tower.*、model.audio_projector.* 去掉 "model." 后按名字复制；音频塔的正弦位置表不在权重文件中，载入后按
transformers 的 compute_default_singular_positional_embedding 重算（与融合模型 _init_weights 相同）。

输入（多模态处理器）：
- image、video：vLLM 原生的 Qwen3-VL 处理（预处理用融合模型 processor 中的 Qwen3VLProcessor，即 processor.vision_processor）；
- audio：一段 16 kHz 单声道波形（float32 数组）。用融合模型的 processor（processing_qwen3_5_mllm.py，trust_remote_code
  载入）算 log-mel 特征与音频 token 数，提示中的 <|audio_pad|> 换成同样多个；
- tsaudio（带时间标签的纯音频，新加的模态，时间段提问 makesense_ts_tsaudio 用）：同样的波形与特征，提示中的一个
  <|audio_pad|> 换成融合 processor 联合音视频时的交错写法、只是没有视频帧：每个音频 token 位置前写它的时间标签
  "<{t:.1f} seconds>"（与前一个位置相同时共用），再写 <|audio_pad|>（mm_media.timed_audio_ids；秒数由融合模型目录
  audio_video_utils.py 的 get_audio_token_timestamps 算出）。只有 <|audio_pad|> 的位置填入音频向量，时间标签用词嵌入；
- av（音视频混合，新加的模态）：{"frames", "audio", "meta"} 三个文件（pipeline/eval/mm_media.prepare_av 由融合模型的
  解码规则写出）。用融合模型 processor 的 use_audio_in_video 模式处理（只把读文件那一步换成读这三个文件，见
  mm_media.fused_av_inputs），得到按时间交错的序列：<|audio_start|>、时间标签、每组帧的
  <|vision_start|><|video_pad|>…<|vision_end|> 与 <|audio_pad|>、<|audio_end|>；提示中 <|vision_start|> 与 <|vision_end|>
  之间的 <|video_pad|> 换成这个序列，其中视频 token 与音频 token 两种位置填入向量（视频向量来自视觉塔，音频向量来自
  音频塔与 projector，按序列中的先后顺序交错），时间标签等文字仍用词嵌入。帧的像素与 vLLM 自己的视频路径一样在
  GPU 上归一化：vLLM 默认开启 mm_device_do_normalize，这时预处理传入 do_rescale = False、do_normalize = False，得到
  0–255 的 uint8 像素，由视觉塔前的 input_norm 缩放与归一化（若预处理已经归一化，会再归一化一次）。

位置（M-RoPE）：图片与视频帧按 vLLM 原生的 Qwen3-VL 规则（每组帧一个 (高, 宽) 网格）；音频 token（audio 与 tsaudio）与
文字一样排一维位置（融合模型 get_rope_index 把音频类型记为 0）；av 中的每组帧按同一规则（从占位区起点逐个找 <|vision_start|>），中间的
音频 token 与时间标签按文字计数。与 transformers 中 Qwen3.5 的 get_rope_index 相同。

使用限制：av 需要视觉塔，任务的 limit_mm_per_prompt 中 video 至少为 1（否则 vLLM 不建视觉塔）；av 没有做内存估计用的
假输入，音频与 av 任务用 skip_mm_profiling。
"""

from __future__ import annotations

import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence

import numpy as np
import torch

ARCHITECTURE = "Qwen3_5MLLMForConditionalGeneration"
AUDIO_PREFIXES = ("model.audio_tower.", "model.audio_projector.")
AUDIO_MARKER = "<|audio_start|><|audio_pad|><|audio_end|>"
VIDEO_MARKER = "<|vision_start|><|video_pad|><|vision_end|>"
SAMPLING_RATE = 16000


def register() -> None:
    """vLLM general plugin 入口：登记融合模型的架构名（可重复调用）。"""
    from vllm import ModelRegistry

    if ARCHITECTURE not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(ARCHITECTURE, "pipeline.eval.vllm_mllm:Qwen3_5MLLMForConditionalGeneration")


from vllm.model_executor.models.qwen3_5 import Qwen3_5ForConditionalGeneration, Qwen3_5ProcessingInfo  # noqa: E402
from vllm.model_executor.models.qwen3_vl import (  # noqa: E402
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalDataParser,
    Qwen3VLMultiModalProcessor,
)
from vllm.model_executor.models.utils import StageMissingLayer  # noqa: E402
from vllm.multimodal import MULTIMODAL_REGISTRY  # noqa: E402
from vllm.multimodal.inputs import MultiModalFieldConfig  # noqa: E402
from vllm.multimodal.parse import MultiModalDataItems, ProcessorBatchItems  # noqa: E402
from vllm.multimodal.processing import PromptReplacement, PromptUpdateDetails  # noqa: E402


def fused_modules(model_dir: str):
    """融合模型目录中的 modeling 模块（trust_remote_code 的动态模块）。"""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    model_class = get_class_from_dynamic_module(
        class_reference = "modeling_qwen3_5_mllm.Qwen3_5MLLMModel",
        pretrained_model_name_or_path = model_dir,
    )
    return sys.modules[model_class.__module__]


def output_lengths(feature_lens, n_window: int):
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import _get_feat_extract_output_lengths

    return _get_feat_extract_output_lengths(input_lengths = feature_lens, n_window = n_window)


# ---------------------------------------------------------------- 多模态处理


class AVItems(ProcessorBatchItems):
    def __init__(self, data):
        super().__init__(data, "av")


class TimedAudioItems(ProcessorBatchItems):
    def __init__(self, data):
        super().__init__(data = data, modality = "tsaudio")


class MLLMDataParser(Qwen3VLMultiModalDataParser):
    def _get_subparsers(self):
        return {**super()._get_subparsers(), "av": self._parse_av_data, "tsaudio": self._parse_tsaudio_data}

    def _parse_av_data(self, data):
        if data is None:
            return None
        if isinstance(data, dict):
            data = [data]
        return AVItems(list(data))

    def _parse_tsaudio_data(self, data):
        """一段或几段 16 kHz 单声道波形（与 audio 相同，不重采样）。"""
        if data is None:
            return None
        if isinstance(data, np.ndarray) and data.ndim == 1:
            data = [data]
        return TimedAudioItems(data = [np.asarray(a = wave, dtype = np.float32) for wave in data])


class MLLMProcessingInfo(Qwen3_5ProcessingInfo):
    def get_fused_processor(self, **kwargs):
        """融合模型目录的 processor（Qwen3_5MLLMProcessor）。"""
        return self.ctx.get_hf_processor(**kwargs)

    def get_hf_processor(self, **kwargs):
        """图像与视频用融合 processor 中的 Qwen3VLProcessor（vision_processor），与 vLLM 原生的 Qwen3-VL 处理相同。"""
        fused = self.get_fused_processor(**kwargs)
        vision = fused.__dict__.get("_t72_vision_processor")
        if vision is None:
            vision = fused.vision_processor
            fused.__dict__["_t72_vision_processor"] = vision
        return vision

    def get_supported_mm_limits(self):
        return {"image": None, "video": None, "audio": None, "av": None, "tsaudio": None}

    def get_mm_max_tokens_per_item(self, seq_len, mm_counts):
        vision = {modality: count for modality, count in mm_counts.items() if modality in ("image", "video")}
        out = dict(super().get_mm_max_tokens_per_item(seq_len, vision) or {}) if vision else {}
        for modality in ("audio", "av", "tsaudio"):
            if modality in mm_counts:
                out[modality] = seq_len
        return out

    def get_data_parser(self):
        return MLLMDataParser(
            self.get_hf_config().vision_config.spatial_merge_size,
            video_needs_metadata = True,
            expected_hidden_size = self._get_expected_hidden_size(),
            allow_missing_mm_embeddings = self.allow_missing_mm_embeddings,
        )


class MLLMDummyInputsBuilder(Qwen3VLDummyInputsBuilder):
    def get_dummy_text(self, mm_counts):
        return (
            super().get_dummy_text(mm_counts)
            + AUDIO_MARKER * mm_counts.get("audio", 0)
            + VIDEO_MARKER * mm_counts.get("av", 0)
            + AUDIO_MARKER * mm_counts.get("tsaudio", 0)
        )

    def get_dummy_mm_data(self, seq_len, mm_counts, mm_options):
        if mm_counts.get("av", 0):
            raise NotImplementedError("av 没有内存估计用的假输入，请在 LLM(...) 中设 skip_mm_profiling = True")
        data = dict(super().get_dummy_mm_data(seq_len, mm_counts, mm_options))
        for modality in ("audio", "tsaudio"):
            if mm_counts.get(modality, 0):
                data[modality] = [np.zeros(shape = SAMPLING_RATE * 30, dtype = np.float32)] * mm_counts[modality]
        return data


class MLLMMultiModalProcessor(Qwen3VLMultiModalProcessor):
    OWN = ("audio", "av", "tsaudio")

    def _apply_hf_processor_main(self, mm_items, hf_kwargs):
        rest = MultiModalDataItems({modality: items for modality, items in mm_items.items() if modality not in self.OWN})
        processed = super()._apply_hf_processor_main(rest, hf_kwargs)
        if mm_items.get("audio"):
            processed.update(self._process_audio(waves = mm_items["audio"].get_all()))
        if mm_items.get("tsaudio"):
            processed.update(self._process_timed_audio(waves = mm_items["tsaudio"].get_all()))
        if mm_items.get("av"):
            # vLLM 默认在 GPU 上归一化像素（mm_device_do_normalize）：调用 processor 时 do_rescale、do_normalize 为 False，
            # 视觉塔前的 input_norm 再做缩放与归一化（MultiModalConfig.merge_mm_processor_kwargs）。音视频的帧照此处理
            video_kwargs = {}
            if self.info.ctx.model_config.get_multimodal_config().mm_device_do_normalize:
                video_kwargs = {"do_rescale": False, "do_normalize": False}
            processed.update(self._process_av(items = mm_items["av"].get_all(), video_kwargs = video_kwargs))
        return processed

    def _audio_token_id(self) -> int:
        return int(self.info.get_hf_config().audio_token_id)

    def _process_audio(self, waves: list) -> dict:
        """每段波形单独交给融合 processor（与 transformers 中一次一条相同），取有效帧的特征与音频 token 数。"""
        fused = self.info.get_fused_processor()
        audio_id = self._audio_token_id()
        features = []
        lengths = []
        counts = []
        for wave in waves:
            out = fused(text = [AUDIO_MARKER], audio = [np.asarray(a = wave, dtype = np.float32)], sampling_rate = SAMPLING_RATE, return_tensors = "pt")
            mask = out["feature_attention_mask"][0].bool()
            features.append(out["input_features"][0][:, mask])
            lengths.append(int(mask.sum()))
            counts.append(int((out["input_ids"][0] == audio_id).sum()))
        return {
            "audio_input_features": torch.cat(tensors = features, dim = 1),
            "audio_feature_lens": torch.tensor(data = lengths, dtype = torch.long),
            "audio_token_counts": torch.tensor(data = counts, dtype = torch.long),
        }

    def _process_timed_audio(self, waves: list) -> dict:
        """带时间标签的纯音频：特征与 _process_audio 相同（同一个融合 processor），另给出每段音频在提示中的序列（时间标签与
        <|audio_pad|> 交错，mm_media.timed_audio_ids），其中 <|audio_pad|> 的个数必须等于融合 processor 算出的音频 token 数。"""
        from pipeline.eval.mm_media import timed_audio_ids

        fused = self.info.get_fused_processor()
        audio_id = self._audio_token_id()
        plain = self._process_audio(waves = waves)
        sequences = []
        for wave, count in zip(waves, plain["audio_token_counts"].tolist()):
            ids = timed_audio_ids(processor = fused, samples = int(np.asarray(a = wave).shape[-1]))
            pads = sum(1 for token in ids if token == audio_id)
            if pads != int(count):
                raise ValueError(f"带时间标签的音频序列中 <|audio_pad|> 有 {pads} 个，音频 token 数为 {count}")
            sequences.append(torch.tensor(data = ids, dtype = torch.long))
        return {
            "tsaudio_input_features": plain["audio_input_features"],
            "tsaudio_feature_lens": plain["audio_feature_lens"],
            "tsaudio_token_ids": sequences,
        }

    def _process_av(self, items: list, video_kwargs: dict) -> dict:
        from pipeline.eval.mm_media import fused_av_inputs, load_av

        fused = self.info.get_fused_processor()
        config = self.info.get_hf_config()
        pixels = []
        grids = []
        features = []
        lengths = []
        sequences = []
        for item in items:
            out = fused_av_inputs(processor = fused, decoded = load_av(prepared = item), text = VIDEO_MARKER, video_kwargs = video_kwargs)
            ids = out["input_ids"][0]
            if int(ids[0]) != config.vision_start_token_id or int(ids[-1]) != config.vision_end_token_id:
                raise ValueError("融合 processor 的音视频序列没有以 <|vision_start|> 开头、<|vision_end|> 结尾")
            mask = out["feature_attention_mask"][0].bool()
            pixels.append(raw_pixels(pixels = out["pixel_values_videos"], video_kwargs = video_kwargs))
            grids.append(out["video_grid_thw"])
            features.append(out["input_features"][0][:, mask])
            lengths.append(int(mask.sum()))
            sequences.append(ids[1:-1].clone())
        return {
            "av_pixel_values": torch.cat(tensors = pixels, dim = 0),
            "av_grid_thw": torch.cat(tensors = grids, dim = 0),
            "av_input_features": torch.cat(tensors = features, dim = 1),
            "av_feature_lens": torch.tensor(data = lengths, dtype = torch.long),
            "av_token_ids": sequences,
        }

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        fields = dict(super()._get_mm_fields_config(hf_inputs, hf_processor_mm_kwargs))
        empty = torch.empty(size = (0,), dtype = torch.long)
        av_grid = hf_inputs.get("av_grid_thw", torch.empty(size = (0, 3), dtype = torch.long))
        fields.update(
            audio_input_features = MultiModalFieldConfig.flat_from_sizes("audio", hf_inputs.get("audio_feature_lens", empty), dim = 1),
            audio_feature_lens = MultiModalFieldConfig.batched("audio", keep_on_cpu = True),
            audio_token_counts = MultiModalFieldConfig.batched("audio", keep_on_cpu = True),
            av_pixel_values = MultiModalFieldConfig.flat_from_sizes("av", av_grid.prod(-1)),
            av_grid_thw = MultiModalFieldConfig.batched("av", keep_on_cpu = True),
            av_input_features = MultiModalFieldConfig.flat_from_sizes("av", hf_inputs.get("av_feature_lens", empty), dim = 1),
            av_feature_lens = MultiModalFieldConfig.batched("av", keep_on_cpu = True),
            av_token_ids = MultiModalFieldConfig.batched("av", keep_on_cpu = True),
            tsaudio_input_features = MultiModalFieldConfig.flat_from_sizes(
                modality = "tsaudio",
                size_per_item = hf_inputs.get("tsaudio_feature_lens", empty),
                dim = 1,
            ),
            tsaudio_feature_lens = MultiModalFieldConfig.batched(modality = "tsaudio", keep_on_cpu = True),
            tsaudio_token_ids = MultiModalFieldConfig.batched(modality = "tsaudio", keep_on_cpu = True),
        )
        return fields

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        updates = list(super()._get_prompt_updates(mm_items, hf_processor_mm_kwargs, out_mm_kwargs))
        config = self.info.get_hf_config()
        audio_id = int(config.audio_token_id)
        video_id = int(config.video_token_id)

        def audio_replacement(item_idx: int):
            count = int(out_mm_kwargs["audio"][item_idx]["audio_token_counts"].data)
            return PromptUpdateDetails.select_token_id([audio_id] * count, audio_id)

        def av_replacement(item_idx: int):
            ids = out_mm_kwargs["av"][item_idx]["av_token_ids"].data
            return PromptUpdateDetails.select_token_ids([int(token) for token in ids], [video_id, audio_id])

        def tsaudio_replacement(item_idx: int):
            ids = out_mm_kwargs["tsaudio"][item_idx]["tsaudio_token_ids"].data
            return PromptUpdateDetails.select_token_id(seq = [int(token) for token in ids], embed_token_id = audio_id)

        updates.append(PromptReplacement(modality = "audio", target = [audio_id], replacement = audio_replacement))
        updates.append(PromptReplacement(modality = "av", target = [video_id], replacement = av_replacement))
        updates.append(PromptReplacement(modality = "tsaudio", target = [audio_id], replacement = tsaudio_replacement))
        return updates


# ---------------------------------------------------------------- 模型


def raw_pixels(pixels: torch.Tensor, video_kwargs: dict) -> torch.Tensor:
    """不做缩放与归一化时（GPU 归一化），帧的像素应为 0–255 的整数，转成 uint8（视觉塔 input_norm 的输入类型）。"""
    if video_kwargs.get("do_rescale", True) or video_kwargs.get("do_normalize", True) or pixels.dtype == torch.uint8:
        return pixels
    rounded = pixels.round()
    if float((pixels - rounded).abs().max()) > 1e-3 or float(rounded.min()) < 0 or float(rounded.max()) > 255:
        raise ValueError("音视频帧没有缩放与归一化时应为 0–255 的整数像素")
    return rounded.to(dtype = torch.uint8)


def as_list(value) -> list:
    if isinstance(value, torch.Tensor):
        return [row for row in value] if value.ndim > 1 else [value]
    return list(value)


@MULTIMODAL_REGISTRY.register_processor(
    MLLMMultiModalProcessor,
    info = MLLMProcessingInfo,
    dummy_inputs = MLLMDummyInputsBuilder,
)
class Qwen3_5MLLMForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    @classmethod
    def get_placeholder_str(cls, modality: str, i: int):
        if modality.startswith("audio") or modality == "tsaudio":
            return AUDIO_MARKER
        if modality == "av":
            return VIDEO_MARKER
        return super().get_placeholder_str(modality, i)

    def __init__(self, *, vllm_config, prefix: str = "model"):
        super().__init__(vllm_config = vllm_config, prefix = prefix)
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

        config = self.config
        fused = fused_modules(model_dir = vllm_config.model_config.model)
        # 融合模型的 get_audio_features 只用到 self.audio_tower 与 self.audio_projector，直接拿来调用
        self._fused_get_audio_features = fused.Qwen3_5MLLMModel.get_audio_features
        audio_config = config.audio_config
        # 与 transformers 参考（run_eval.load_model 的默认注意力实现）相同
        audio_config._attn_implementation = "sdpa"
        with self._mark_tower_model(vllm_config, {"audio", "av", "tsaudio"}):
            self.audio_tower = Qwen3OmniMoeAudioEncoder(config = audio_config)
            self.audio_projector = fused.Qwen3_5MLLMAudioProjector(
                audio_output_dim = audio_config.output_dim,
                text_hidden_size = config.text_config.hidden_size,
            )

    # ------------------------------------------------ 权重

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        audio = []

        def others():
            for name, tensor in weights:
                if name.startswith(AUDIO_PREFIXES):
                    audio.append((name[len("model."):], tensor))
                else:
                    yield name, tensor

        loaded = set(super().load_weights(others()))
        if isinstance(self.audio_tower, StageMissingLayer):
            return loaded
        params = dict(self.named_parameters())
        expected = {name for name in params if name.startswith(("audio_tower.", "audio_projector."))}
        for name, tensor in audio:
            if name not in params:
                raise KeyError(f"权重 model.{name} 在模型中没有对应的参数")
            with torch.no_grad():
                params[name].copy_(tensor.to(dtype = params[name].dtype))
            loaded.add(name)
        missing = expected - loaded
        if missing:
            raise KeyError(f"音频塔或 projector 缺少权重：{sorted(missing)[:5]}")
        table = self.audio_tower.positional_embedding
        with torch.no_grad():
            table.positional_embedding.copy_(table.compute_default_singular_positional_embedding())
        return loaded

    # ------------------------------------------------ 多模态向量

    def _audio_embeddings(self, features: torch.Tensor, lens) -> list:
        """packed 的 log-mel 特征（128, 总帧数）与每段帧数 → 每段的音频向量（融合模型 get_audio_features）。"""
        if isinstance(lens, torch.Tensor):
            lengths = [int(length) for length in lens.reshape(-1).tolist()]
        else:
            lengths = [int(torch.as_tensor(data = length)) for length in lens]
        device = self.audio_projector.linear_1.weight.device
        features = features.to(device = device)
        padded = features.new_zeros(size = (len(lengths), features.shape[0], max(lengths)))
        mask = torch.zeros(size = (len(lengths), max(lengths)), dtype = torch.long, device = device)
        start = 0
        for index, length in enumerate(lengths):
            padded[index, :, :length] = features[:, start: start + length]
            mask[index, :length] = 1
            start += length
        embeddings = self._fused_get_audio_features(self, input_features = padded, feature_attention_mask = mask)
        counts = output_lengths(feature_lens = torch.tensor(data = lengths), n_window = self.config.audio_config.n_window)
        return list(embeddings.split(split_size = [int(count) for count in counts]))

    def _av_embeddings(self, kwargs: dict) -> list:
        grids = kwargs["av_grid_thw"]
        grids = torch.stack(tensors = [torch.as_tensor(data = grid) for grid in as_list(value = grids)]) if not isinstance(grids, torch.Tensor) else grids.reshape(-1, 3)
        pixels = kwargs["av_pixel_values"]
        video = self.visual(pixels, grid_thw = grids)
        merge = self.visual.spatial_merge_size
        video = video.split(split_size = (grids.prod(dim = -1) // merge // merge).tolist())
        audio = self._audio_embeddings(features = kwargs["av_input_features"], lens = kwargs["av_feature_lens"])
        sequences = as_list(value = kwargs["av_token_ids"])
        video_id = int(self.config.video_token_id)
        audio_id = int(self.config.audio_token_id)
        out = []
        for index, sequence in enumerate(sequences):
            sequence = torch.as_tensor(data = sequence).reshape(-1)
            kinds = sequence[(sequence == video_id) | (sequence == audio_id)].to(device = video[index].device)
            if int((kinds == video_id).sum()) != video[index].shape[0] or int((kinds == audio_id).sum()) != audio[index].shape[0]:
                raise ValueError(
                    f"音视频第 {index} 段：序列中视频 token {int((kinds == video_id).sum())} 个、音频 token {int((kinds == audio_id).sum())} 个，"
                    f"向量为视频 {video[index].shape[0]}、音频 {audio[index].shape[0]}"
                )
            merged = video[index].new_empty(size = (kinds.shape[0], video[index].shape[1]))
            merged[kinds == video_id] = video[index]
            merged[kinds == audio_id] = audio[index].to(dtype = merged.dtype)
            out.append(merged)
        return out

    def embed_multimodal(self, **kwargs):
        if "audio_input_features" in kwargs:
            return tuple(self._audio_embeddings(features = kwargs["audio_input_features"], lens = kwargs["audio_feature_lens"]))
        if "tsaudio_input_features" in kwargs:
            # 只有序列中 <|audio_pad|> 的位置填入向量（select_token_id），个数在 _process_timed_audio 中已核对
            return tuple(self._audio_embeddings(features = kwargs["tsaudio_input_features"], lens = kwargs["tsaudio_feature_lens"]))
        if "av_pixel_values" in kwargs:
            return tuple(self._av_embeddings(kwargs = kwargs))
        return super().embed_multimodal(**kwargs)

    # ------------------------------------------------ 位置

    def _iter_grids(self, input_tokens: list, mm_features: list) -> Iterator[tuple]:
        """与 vLLM Qwen3VLForConditionalGeneration._iter_mm_grid_hw 相同（不含视频剪枝），另外把 av 按视频处理、跳过 audio 与
        tsaudio（其中的时间标签与音频 token 都按文字排位置）。"""
        config = self.config
        merge = config.vision_config.spatial_merge_size
        for feature in sorted(mm_features, key = lambda feature: feature.mm_position.offset):
            offset = feature.mm_position.offset
            if feature.modality in ("audio", "tsaudio"):
                continue
            if feature.modality == "image":
                t, h, w = feature.data["image_grid_thw"].data.tolist()
                yield offset, h // merge, w // merge, (h // merge) * (w // merge)
                continue
            if feature.modality == "video":
                grid = feature.data["video_grid_thw"].data
            elif feature.modality == "av":
                grid = feature.data["av_grid_thw"].data
            else:
                raise ValueError(f"不支持的模态：{feature.modality}")
            t, h, w = torch.as_tensor(data = grid).reshape(-1).tolist()
            for _ in range(t):
                offset = input_tokens.index(config.vision_start_token_id, offset)
                end = input_tokens.index(config.vision_end_token_id, offset)
                start = input_tokens.index(config.video_token_id, offset, end)
                yield start, h // merge, w // merge, end - start
                offset = end + 1

    def get_mrope_input_positions(self, input_tokens: list, mm_features: list) -> tuple:
        pieces = []
        st = 0
        st_idx = 0
        for offset, grid_h, grid_w, count in self._iter_grids(input_tokens = input_tokens, mm_features = mm_features):
            text_len = offset - st
            pieces.append(np.broadcast_to(array = np.arange(text_len), shape = (3, text_len)) + st_idx)
            st_idx += text_len
            if count != grid_h * grid_w:
                raise ValueError(f"一组帧 / 一张图的 token 数 {count} 与网格 {grid_h} × {grid_w} 不符")
            pieces.append(np.indices(dimensions = (1, grid_h, grid_w)).reshape(3, -1) + st_idx)
            st_idx += max(grid_h, grid_w)
            st = offset + count
        text_len = len(input_tokens) - st
        pieces.append(np.broadcast_to(array = np.arange(text_len), shape = (3, text_len)) + st_idx)
        positions = np.concatenate(pieces, axis = 1).reshape(3, -1)
        delta = int(positions.max() + 1 - len(input_tokens))
        return torch.from_numpy(positions), delta
