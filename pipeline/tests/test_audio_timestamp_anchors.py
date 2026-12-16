"""1.0 秒音频时间锚点（任务 #87）纯 CPU 单元测试：
CUDA_VISIBLE_DEVICES="" python -m unittest pipeline.tests.test_audio_timestamp_anchors

覆盖：
- PureAudioPlaceholderTest：纯音频 build_audio_placeholder_sequence 与真实 Qwen3_5MLLMProcessor
  （audio_timestamp_interval = None / 1.0、短音频 / 整秒 / 2.5s / 600s、批量左右填充与单条逐 token 对齐、
  save_pretrained/from_pretrained 序列化、2B 配置目录校验）；
- AudioVideoPlaceholderTest：有声视频 build_av_placeholder_sequence 与 _Qwen3_5AudioVideoProcessor
  （None 保留 0.1s、1.0 下 2 fps / 16 fps / 降采样长视频 + 末尾拖尾纯音频、真实 fused_av_inputs 校验）；
- RopeAndTrainingDataTest：Qwen3_5MLLMModel.get_rope_index 与 pipeline/train/data.py
  （chat / cpt 两种格式下 batch_metadata 与 pack_batch、锚点后第 k 个音频 token 的 RoPE 偏移恒为 k）；
- VllmAndConfigPropagationTest：vllm_mllm 纯音频 audio_token_ids 替换与 M-RoPE 逐位对齐（轻量 mock，不启 Docker）、
  vllm_generate.mixed_prompt 分散非连续音频占位符填入、Prompter / rollout token 长度精确估算、
  checkpoint / train_config.json / CLI 配置自动透传与导出缓存失效。
"""

from __future__ import annotations

import importlib
import json
import os
import re
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from safetensors.torch import save_file

from pipeline.audio_anchor import (
    AUDIO_TIMESTAMP_INTERVAL_KEY,
    apply_audio_timestamp_interval,
    estimate_audio_tokens,
    estimate_av_tokens,
    load_audio_video_utils,
    resolve_audio_timestamp_interval,
    validate_interval,
    write_processor_config_interval,
)
from pipeline.eval import audio_embeds, c71_local, mm_local, mm_media, mm_vllm, sysprompt_local, vllm_generate
from pipeline.opd import rollout
from pipeline.train.checkpoint import export_full_model
from pipeline.train.data import IGNORE_INDEX, SAMPLING_RATE, TrainCollator, batch_metadata, pack_batch
from pipeline.train.tests.test_offload import MODEL_DIR as TRAIN_MODEL_DIR
from pipeline.train.tests.test_offload import tiny_model

REPO = Path(__file__).resolve().parents[2]
MODEL_DIR_08B = REPO / "qwen3.5-0.8b-mllm"
MAIN_MODEL_DIR_2B = Path("/home/luoxiao/workspace/qwen3.5-asr/qwen3.5-2b-mllm")
HAS_08B = (MODEL_DIR_08B / "processor_config.json").exists()
HAS_2B_CONFIG = (MAIN_MODEL_DIR_2B / "processor_config.json").exists()

_ANCHOR_RE = re.compile(pattern = r"<([0-9]+\.[0-9]) seconds>")


def _make_wave(seconds: float, freq: float = 220.0) -> np.ndarray:
    samples = int(round(seconds * SAMPLING_RATE))
    t = np.arange(samples, dtype = np.float32) / float(SAMPLING_RATE)
    return (0.1 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def _prepare_2b_processor_copy(target: Path) -> Path:
    """在临时目录中复刻 2B 的 processor/tokenizer 配置并覆盖当前分支的自定义代码，不改动主仓库。"""
    shutil.copytree(
        src = MAIN_MODEL_DIR_2B,
        dst = target,
        ignore = shutil.ignore_patterns("*.safetensors", "*.before-77", "__pycache__"),
    )
    for code_name in ("audio_video_utils.py", "processing_qwen3_5_mllm.py"):
        shutil.copy2(src = MODEL_DIR_08B / code_name, dst = target / code_name)
    return target


def _make_vllm_stubs() -> dict:
    """构造仅用于 CPU 单元测试的轻量 vllm 模块替身（不启动容器、不依赖 GPU）。"""
    vllm_mod = types.ModuleType(name = "vllm")
    model_exec_mod = types.ModuleType(name = "vllm.model_executor")
    models_mod = types.ModuleType(name = "vllm.model_executor.models")
    qwen3_5_mod = types.ModuleType(name = "vllm.model_executor.models.qwen3_5")
    qwen3_vl_mod = types.ModuleType(name = "vllm.model_executor.models.qwen3_vl")
    utils_mod = types.ModuleType(name = "vllm.model_executor.models.utils")
    mm_mod = types.ModuleType(name = "vllm.multimodal")
    mm_inputs_mod = types.ModuleType(name = "vllm.multimodal.inputs")
    mm_parse_mod = types.ModuleType(name = "vllm.multimodal.parse")
    mm_proc_mod = types.ModuleType(name = "vllm.multimodal.processing")

    class _BaseModel:
        @classmethod
        def get_placeholder_str(cls, modality, i):
            return f"<{modality}>"

        def embed_multimodal(self, **kwargs):
            return ()

    class _BaseInfo:
        pass

    class _BaseDummy:
        def get_dummy_text(self, mm_counts):
            return ""

        def get_dummy_mm_data(self, seq_len, mm_counts, mm_options):
            return {}

    class _BaseParser:
        def _get_subparsers(self):
            return {}

    class _BaseProcessor:
        def __init__(self, info):
            self.info = info

        def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
            return {}

        def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
            return []

    class _FieldConfig:
        def __init__(self, kind, modality, extra = None):
            self.kind = kind
            self.modality = modality
            self.extra = extra or {}

        @classmethod
        def flat_from_sizes(cls, modality, sizes, dim = 0):
            return cls(kind = "flat_from_sizes", modality = modality, extra = {"sizes": sizes, "dim": dim})

        @classmethod
        def batched(cls, modality, keep_on_cpu = False):
            return cls(kind = "batched", modality = modality, extra = {"keep_on_cpu": keep_on_cpu})

    class _PromptUpdateDetails:
        def __init__(self, full, is_embed):
            self.full = list(full)
            self.is_embed = list(is_embed)

        @classmethod
        def select_token_id(cls, seq, embed_token_id):
            full = list(seq)
            return cls(full = full, is_embed = [token == embed_token_id for token in full])

        @classmethod
        def select_token_ids(cls, seq, embed_token_ids):
            allowed = set(embed_token_ids)
            full = list(seq)
            return cls(full = full, is_embed = [token in allowed for token in full])

    class _PromptReplacement:
        def __init__(self, modality, target, replacement):
            self.modality = modality
            self.target = list(target)
            self.replacement = replacement

    class _Registry:
        @staticmethod
        def register_processor(processor_cls, info = None, dummy_inputs = None):
            def decorator(cls):
                cls._registered_processor = processor_cls
                cls._registered_info = info
                cls._registered_dummy = dummy_inputs
                return cls

            return decorator

    qwen3_5_mod.Qwen3_5ForConditionalGeneration = _BaseModel
    qwen3_5_mod.Qwen3_5ProcessingInfo = _BaseInfo
    qwen3_vl_mod.Qwen3VLDummyInputsBuilder = _BaseDummy
    qwen3_vl_mod.Qwen3VLMultiModalDataParser = _BaseParser
    qwen3_vl_mod.Qwen3VLMultiModalProcessor = _BaseProcessor
    utils_mod.StageMissingLayer = type("StageMissingLayer", (), {})
    mm_mod.MULTIMODAL_REGISTRY = _Registry()
    mm_inputs_mod.MultiModalFieldConfig = _FieldConfig
    mm_parse_mod.MultiModalDataItems = dict
    mm_parse_mod.ProcessorBatchItems = type("ProcessorBatchItems", (), {"__init__": lambda self, data, modality: None})
    mm_proc_mod.PromptReplacement = _PromptReplacement
    mm_proc_mod.PromptUpdateDetails = _PromptUpdateDetails

    return {
        "vllm": vllm_mod,
        "vllm.model_executor": model_exec_mod,
        "vllm.model_executor.models": models_mod,
        "vllm.model_executor.models.qwen3_5": qwen3_5_mod,
        "vllm.model_executor.models.qwen3_vl": qwen3_vl_mod,
        "vllm.model_executor.models.utils": utils_mod,
        "vllm.multimodal": mm_mod,
        "vllm.multimodal.inputs": mm_inputs_mod,
        "vllm.multimodal.parse": mm_parse_mod,
        "vllm.multimodal.processing": mm_proc_mod,
    }


@unittest.skipUnless(HAS_08B, f"没有找到融合模型目录 {MODEL_DIR_08B}")
class PureAudioPlaceholderTest(unittest.TestCase):
    """纯音频占位序列纯函数与真实 Qwen3_5MLLMProcessor 测试。"""

    @classmethod
    def setUpClass(cls):
        from transformers import AutoProcessor

        cls.utils = load_audio_video_utils()
        cls.tmp_2b = None
        if HAS_2B_CONFIG:
            cls.tmp_2b = tempfile.TemporaryDirectory()
            cls.model_dir = _prepare_2b_processor_copy(target = Path(cls.tmp_2b.name) / "qwen3.5-2b-mllm")
        else:
            cls.model_dir = MODEL_DIR_08B

        cls.proc_default = AutoProcessor.from_pretrained(
            pretrained_model_name_or_path = str(cls.model_dir),
            trust_remote_code = True,
        )
        cls.proc_1s = AutoProcessor.from_pretrained(
            pretrained_model_name_or_path = str(cls.model_dir),
            trust_remote_code = True,
            audio_timestamp_interval = 1.0,
        )
        cls.audio_token_id = cls.proc_default.tokenizer.convert_tokens_to_ids(tokens = "<|audio_pad|>")

    @classmethod
    def tearDownClass(cls):
        if cls.tmp_2b is not None:
            cls.tmp_2b.cleanup()

    def test_base_dir_default_is_none_and_validation(self):
        # 基础模型目录 processor_config.json 不启用 audio_timestamp_interval，保持历史模型零改动
        cfg_08b = json.loads(s = (MODEL_DIR_08B / "processor_config.json").read_text(encoding = "utf-8"))
        self.assertIsNone(cfg_08b.get(AUDIO_TIMESTAMP_INTERVAL_KEY))
        self.assertIsNone(self.proc_default.audio_timestamp_interval)
        self.assertEqual(self.proc_1s.audio_timestamp_interval, 1.0)

        for bad in (0, 0.0, -1.0, float("nan"), float("inf"), True, False):
            with self.assertRaises(ValueError, msg = f"非法间隔 {bad!r} 未报错"):
                self.utils.validate_audio_timestamp_interval(audio_timestamp_interval = bad)
            with self.assertRaises(ValueError, msg = f"非法间隔 {bad!r} 未报错"):
                validate_interval(value = bad)

    def test_pure_function_durations_none_and_1s(self):
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
            _get_feat_extract_output_lengths,
        )

        # 2.5s = 250 帧 -> 13 + 13 + 7 = 33 个音频 token
        times_25 = self.utils.get_audio_token_timestamps(
            feature_length = 250,
            n_window = 50,
            hop_length = 160,
            sampling_rate = 16000,
        )
        self.assertEqual(len(times_25), 33)
        self.assertEqual(
            self.utils.build_audio_placeholder_sequence(
                audio_times = times_25,
                audio_token = "<|audio_pad|>",
                audio_timestamp_interval = None,
            ),
            "<|audio_pad|>" * 33,
        )
        self.assertEqual(
            self.utils.build_audio_placeholder_sequence(
                audio_times = times_25,
                audio_token = "<|audio_pad|>",
                audio_timestamp_interval = 1.0,
            ),
            "<0.0 seconds>" + "<|audio_pad|>" * 13
            + "<1.0 seconds>" + "<|audio_pad|>" * 13
            + "<2.0 seconds>" + "<|audio_pad|>" * 7,
        )

        # 短音频 0.4s、精确整秒 1.0s / 2.0s / 3.0s、长音频 600.0s
        cases = [
            (40, [5], ["<0.0 seconds>"]),
            (100, [13], ["<0.0 seconds>"]),
            (200, [13, 13], ["<0.0 seconds>", "<1.0 seconds>"]),
            (300, [13, 13, 13], ["<0.0 seconds>", "<1.0 seconds>", "<2.0 seconds>"]),
            (60000, [13] * 600, [f"<{k:.1f} seconds>" for k in range(600)]),
        ]
        for feature_len, expected_blocks, expected_labels in cases:
            times = self.utils.get_audio_token_timestamps(
                feature_length = feature_len,
                n_window = 50,
                hop_length = 160,
                sampling_rate = 16000,
            )
            expected_total = int(_get_feat_extract_output_lengths(input_lengths = feature_len, n_window = 50))
            self.assertEqual(len(times), expected_total)
            seq = self.utils.build_audio_placeholder_sequence(
                audio_times = times,
                audio_token = "<|audio_pad|>",
                audio_timestamp_interval = 1.0,
            )
            labels = [f"<{m} seconds>" for m in _ANCHOR_RE.findall(string = seq)]
            self.assertEqual(labels, expected_labels)
            segments = _ANCHOR_RE.split(string = seq)
            # segments 形如 ["", "0.0", "<|audio_pad|>*13", "1.0", ...]
            counts = [seg.count("<|audio_pad|>") for seg in segments[2::2]]
            self.assertEqual(counts, expected_blocks)
            self.assertEqual(sum(counts), expected_total)

    def test_real_processor_default_vs_1s_and_long_600s(self):
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
            _get_feat_extract_output_lengths,
        )

        marker = "<|audio_start|><|audio_pad|><|audio_end|>"
        wave_25 = _make_wave(seconds = 2.5)

        out_none = self.proc_default(
            text = [marker],
            audio = [wave_25],
            sampling_rate = SAMPLING_RATE,
            return_tensors = "pt",
        )
        decoded_none = self.proc_default.tokenizer.decode(
            token_ids = out_none["input_ids"][0].tolist(),
            skip_special_tokens = False,
        )
        self.assertNotIn("seconds>", decoded_none)
        self.assertEqual(decoded_none, "<|audio_start|>" + "<|audio_pad|>" * 33 + "<|audio_end|>")
        self.assertEqual(int((out_none["mm_token_type_ids"][0] == 3).sum()), 33)

        out_1s = self.proc_1s(
            text = [marker],
            audio = [wave_25],
            sampling_rate = SAMPLING_RATE,
            return_tensors = "pt",
        )
        decoded_1s = self.proc_1s.tokenizer.decode(
            token_ids = out_1s["input_ids"][0].tolist(),
            skip_special_tokens = False,
        )
        self.assertEqual(
            decoded_1s,
            "<|audio_start|><0.0 seconds>" + "<|audio_pad|>" * 13
            + "<1.0 seconds>" + "<|audio_pad|>" * 13
            + "<2.0 seconds>" + "<|audio_pad|>" * 7 + "<|audio_end|>",
        )
        ids_1s = out_1s["input_ids"][0]
        types_1s = out_1s["mm_token_type_ids"][0]
        audio_mask = ids_1s == self.audio_token_id
        self.assertEqual(int(audio_mask.sum()), 33)
        self.assertTrue(torch.equal(input = types_1s == 3, other = audio_mask))
        # 所有非 <|audio_pad|> 的 token（包括 <k.0 seconds> 与起止符）模态类型均为 0
        self.assertTrue(bool((types_1s[~audio_mask] == 0).all()))

        # 600 秒长音频端到端验证：每整秒严格 13 个音频 token，总计 7,800 个
        wave_600 = np.zeros(shape = 600 * SAMPLING_RATE, dtype = np.float32)
        out_600 = self.proc_1s(
            text = [marker],
            audio = [wave_600],
            sampling_rate = SAMPLING_RATE,
            return_tensors = "pt",
        )
        expected_600 = int(_get_feat_extract_output_lengths(input_lengths = 60000, n_window = 50))
        self.assertEqual(expected_600, 7800)
        ids_600 = out_600["input_ids"][0]
        types_600 = out_600["mm_token_type_ids"][0]
        self.assertEqual(int((ids_600 == self.audio_token_id).sum()), 7800)
        self.assertTrue(torch.equal(input = types_600 == 3, other = ids_600 == self.audio_token_id))
        decoded_600 = self.proc_1s.tokenizer.decode(token_ids = ids_600.tolist(), skip_special_tokens = False)
        self.assertTrue(decoded_600.startswith("<|audio_start|><0.0 seconds>"))
        self.assertTrue(decoded_600.endswith("<|audio_end|>"))
        segments_600 = _ANCHOR_RE.split(string = decoded_600[len("<|audio_start|>"): -len("<|audio_end|>")])
        self.assertEqual(len(segments_600[1::2]), 600)
        self.assertEqual([seg.count("<|audio_pad|>") for seg in segments_600[2::2]], [13] * 600)

    def test_batch_padding_matches_single_token_for_token(self):
        marker = "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|>Transcribe.<|im_end|>\n"
        waves = [
            _make_wave(seconds = 0.4, freq = 200.0),
            _make_wave(seconds = 2.5, freq = 300.0),
            _make_wave(seconds = 3.0, freq = 400.0),
        ]
        singles = [
            self.proc_1s(
                text = [marker],
                audio = [wave],
                sampling_rate = SAMPLING_RATE,
                return_tensors = "pt",
            )
            for wave in waves
        ]
        original_side = self.proc_1s.tokenizer.padding_side
        try:
            for side in ("right", "left"):
                self.proc_1s.tokenizer.padding_side = side
                batched = self.proc_1s(
                    text = [marker] * len(waves),
                    audio = waves,
                    sampling_rate = SAMPLING_RATE,
                    padding = True,
                    return_tensors = "pt",
                )
                for row, single in enumerate(singles):
                    valid = batched["attention_mask"][row].bool()
                    self.assertTrue(
                        torch.equal(input = batched["input_ids"][row][valid], other = single["input_ids"][0]),
                        msg = f"padding_side={side}, row={row}",
                    )
                    self.assertTrue(
                        torch.equal(
                            input = batched["mm_token_type_ids"][row][valid],
                            other = single["mm_token_type_ids"][0],
                        ),
                        msg = f"padding_side={side}, row={row}",
                    )
                    fmask = batched["feature_attention_mask"][row].bool()
                    self.assertEqual(int(fmask.sum()), int(single["feature_attention_mask"][0].sum()))
        finally:
            self.proc_1s.tokenizer.padding_side = original_side

    def test_save_and_reload_processor_config(self):
        from transformers import AutoProcessor

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "saved"
            self.proc_1s.save_pretrained(save_directory = str(out_dir))
            cfg = json.loads(s = (out_dir / "processor_config.json").read_text(encoding = "utf-8"))
            self.assertEqual(cfg.get(AUDIO_TIMESTAMP_INTERVAL_KEY), 1.0)
            reloaded = AutoProcessor.from_pretrained(
                pretrained_model_name_or_path = str(out_dir),
                trust_remote_code = True,
            )
            self.assertEqual(reloaded.audio_timestamp_interval, 1.0)


@unittest.skipUnless(HAS_08B, f"没有找到融合模型目录 {MODEL_DIR_08B}")
class AudioVideoPlaceholderTest(unittest.TestCase):
    """有声视频（av）锚点排布规则与真实 _Qwen3_5AudioVideoProcessor 测试。"""

    @classmethod
    def setUpClass(cls):
        from transformers import AutoProcessor

        cls.utils = load_audio_video_utils()
        cls.proc_default = AutoProcessor.from_pretrained(
            pretrained_model_name_or_path = str(MODEL_DIR_08B),
            trust_remote_code = True,
        )
        cls.proc_1s = AutoProcessor.from_pretrained(
            pretrained_model_name_or_path = str(MODEL_DIR_08B),
            trust_remote_code = True,
            audio_timestamp_interval = 1.0,
        )

    def _audio_times_for_seconds(self, seconds: float) -> list[float]:
        return self.utils.get_audio_token_timestamps(
            feature_length = int(round(seconds * 100)),
            n_window = 50,
            hop_length = 160,
            sampling_rate = 16000,
        )

    def test_av_none_preserves_legacy_01s_behavior(self):
        audio_times = self._audio_times_for_seconds(seconds = 3.0)
        video_times = [0.25, 1.25, 2.25]
        seq = self.utils.build_av_placeholder_sequence(
            audio_times = audio_times,
            video_times = video_times,
            frame_length = 2,
            audio_timestamp_interval = None,
        )
        labels = [f"<{m} seconds>" for m in _ANCHOR_RE.findall(string = seq)]
        # 原 0.1s 逻辑在 3.0s 音视频上几乎每 0.1s 写一个标签（约 30 个）
        self.assertGreaterEqual(len(labels), 28)
        self.assertIn("<0.1 seconds>", labels)
        self.assertIn("<0.4 seconds>", labels)
        self.assertEqual(seq.count("<|audio_pad|>"), len(audio_times))
        self.assertEqual(seq.count("<|video_pad|>"), len(video_times) * 2)

    def test_av_1s_default_2fps_zero_extra_audio_labels(self):
        audio_times = self._audio_times_for_seconds(seconds = 10.0)
        video_times = [0.25 + k for k in range(10)]

        seq_old = self.utils.build_av_placeholder_sequence(
            audio_times = audio_times,
            video_times = video_times,
            frame_length = 2,
            audio_timestamp_interval = None,
        )
        seq_new = self.utils.build_av_placeholder_sequence(
            audio_times = audio_times,
            video_times = video_times,
            frame_length = 2,
            audio_timestamp_interval = 1.0,
        )
        labels_old = [f"<{m} seconds>" for m in _ANCHOR_RE.findall(string = seq_old)]
        labels_new = [f"<{m} seconds>" for m in _ANCHOR_RE.findall(string = seq_new)]
        expected_labels = ["<0.0 seconds>"] + [f"<{t:.1f} seconds>" for t in video_times]
        self.assertEqual(labels_new, expected_labels)
        # 10 秒 2 fps：原 0.1s 约 100 个标签，1.0s 仅 11 个标签，缩减 ~89%
        reduction = 1.0 - len(labels_new) / len(labels_old)
        self.assertGreater(reduction, 0.85)
        # 校验精确开头形态：<0.0 seconds>[A0..A3]<0.2 seconds>[V0][A4..A16]<1.2 seconds>[V1]...
        vblk = "<|vision_start|><|video_pad|><|video_pad|><|vision_end|>"
        expected_prefix = (
            "<|audio_start|><0.0 seconds>" + "<|audio_pad|>" * 4
            + "<0.2 seconds>" + vblk + "<|audio_pad|>" * 13
            + "<1.2 seconds>" + vblk
        )
        self.assertTrue(seq_new.startswith(expected_prefix), msg = seq_new[:300])

    def test_av_1s_high_fps_16fps_follows_video_frames(self):
        # 16 fps -> 帧组均时为 0.03125, 0.15625, 0.28125, 0.40625, 0.53125, ...
        audio_times = self._audio_times_for_seconds(seconds = 1.0)
        video_times = [(2 * k + 0.5) / 16.0 for k in range(8)]
        seq = self.utils.build_av_placeholder_sequence(
            audio_times = audio_times,
            video_times = video_times,
            frame_length = 1,
            audio_timestamp_interval = 1.0,
        )
        vblk = "<|vision_start|><|video_pad|><|vision_end|>"
        # A0(0.00) -> V0(0.03125 合并到 <0.0 seconds>) -> A1(0.08) -> <0.2 seconds> V1(0.15625)
        expected_prefix = (
            "<|audio_start|><0.0 seconds><|audio_pad|>" + vblk + "<|audio_pad|><0.2 seconds>" + vblk
        )
        self.assertTrue(seq.startswith(expected_prefix), msg = seq[:240])
        labels = [f"<{m} seconds>" for m in _ANCHOR_RE.findall(string = seq)]
        # 每个标签都来自首锚点 <0.0 seconds> 或去重后的视频帧组时间
        dedup_video = []
        for t in video_times:
            lbl = f"<{t:.1f} seconds>"
            if not dedup_video or dedup_video[-1] != lbl:
                dedup_video.append(lbl)
        self.assertEqual(labels, dedup_video)

    def test_av_1s_downsampled_long_video_and_trailing_audio(self):
        # 降采样长视频 V0 = 0.25s, V1 = 3.25s，音频长 5.0s（含 1.75s 末尾拖尾纯音频）
        audio_times = self._audio_times_for_seconds(seconds = 5.0)
        video_times = [0.25, 3.25]
        seq = self.utils.build_av_placeholder_sequence(
            audio_times = audio_times,
            video_times = video_times,
            frame_length = 1,
            audio_timestamp_interval = 1.0,
        )
        labels = [f"<{m} seconds>" for m in _ANCHOR_RE.findall(string = seq)]
        self.assertEqual(
            labels,
            [
                "<0.0 seconds>",
                "<0.2 seconds>",
                "<1.0 seconds>",
                "<2.0 seconds>",
                "<3.0 seconds>",
                "<3.2 seconds>",
                "<4.0 seconds>",
            ],
        )
        # 校验任意相邻两个锚点之间的纯音频跨度 <= 1.0s 且连续音频 token <= 13
        events = list(self.utils._iter_av_sequence_events(
            audio_times = audio_times,
            video_times = video_times,
            audio_timestamp_interval = 1.0,
        ))
        run_audio_times: list[float] = []
        for kind, payload in events:
            if kind == "label":
                if run_audio_times:
                    self.assertLessEqual(len(run_audio_times), 13)
                    self.assertLessEqual(run_audio_times[-1] - run_audio_times[0], 1.0 + 1e-6)
                    run_audio_times = []
            elif kind == "audio":
                run_audio_times.append(audio_times[payload])
        if run_audio_times:
            self.assertLessEqual(len(run_audio_times), 13)
            self.assertLessEqual(run_audio_times[-1] - run_audio_times[0], 1.0 + 1e-6)

    def test_real_fused_av_processor_and_exact_token_estimator(self):
        from transformers.video_utils import VideoMetadata

        # 构造 4 帧（2 帧组：0.25s, 3.25s）+ 5.0s 音频的模拟解码对象，走真实 fused_av_inputs
        frames = torch.zeros(size = (4, 64, 64, 3), dtype = torch.uint8)
        wave = _make_wave(seconds = 5.0)
        v_ts = [0.0, 0.5, 3.0, 3.5]
        metadata = VideoMetadata(
            total_num_frames = 100,
            fps = 20.0,
            width = 64,
            height = 64,
            duration = 5.0,
            video_backend = "torchcodec",
        )
        metadata.frames_indices = [0, 10, 60, 70]
        decoded = {
            "video": frames,
            "audio": wave,
            "metadata": metadata,
            "video_timestamps": v_ts,
            "audio_start_seconds": 0.0,
        }
        meta_dict = {
            "total_num_frames": 100,
            "fps": 20.0,
            "duration": 5.0,
            "height": 64,
            "width": 64,
            "frames_indices": [0, 10, 60, 70],
            "video_timestamps": v_ts,
            "audio_start_seconds": 0.0,
            "audio_samples": int(wave.shape[0]),
        }
        marker = "<|vision_start|><|video_pad|><|vision_end|>"
        for interval, proc in ((None, self.proc_default), (1.0, self.proc_1s)):
            out = mm_media.fused_av_inputs(processor = proc, decoded = decoded, text = marker)
            ids = out["input_ids"][0]
            types = out["mm_token_type_ids"][0]
            audio_id = proc.tokenizer.convert_tokens_to_ids(tokens = "<|audio_pad|>")
            video_id = proc.tokenizer.convert_tokens_to_ids(tokens = "<|video_pad|>")
            self.assertEqual(int((ids == audio_id).sum()), 65)
            self.assertTrue(torch.equal(input = types == 3, other = ids == audio_id))
            self.assertTrue(torch.equal(input = types == 2, other = ids == video_id))
            # 估算函数必须与真实融合 processor 展开长度逐 token 相等
            est = estimate_av_tokens(
                meta = meta_dict,
                stamp_tokens_fn = lambda label: len(proc.tokenizer.encode(text = label, add_special_tokens = False)),
                audio_timestamp_interval = interval,
                processor = proc,
            )
            self.assertEqual(est, int(ids.shape[0]), msg = f"interval={interval}")


@unittest.skipUnless((TRAIN_MODEL_DIR / "config.json").exists(), f"需要阶段 1 模型目录 {TRAIN_MODEL_DIR}")
class RopeAndTrainingDataTest(unittest.TestCase):
    """验证 Qwen3_5MLLMModel.get_rope_index 与 pipeline/train/data.py 对 1.0s 锚点纯音频完全兼容。"""

    @classmethod
    def setUpClass(cls):
        from transformers import AutoProcessor

        cls.processor = AutoProcessor.from_pretrained(
            pretrained_model_name_or_path = str(MODEL_DIR_08B),
            trust_remote_code = True,
            audio_timestamp_interval = 1.0,
        )
        cls.tokenizer = cls.processor.tokenizer
        cls.audio_token_id = cls.tokenizer.convert_tokens_to_ids(tokens = "<|audio_pad|>")
        cls.model = tiny_model(device = "cpu", dtype = torch.float32)

    def _make_items(self) -> list[dict]:
        return [
            {
                "sample_id": "s-short",
                "lang": "en",
                "audio_path": "s-short.flac",
                "duration_s": 1.5,
                "waveform": _make_wave(seconds = 1.5, freq = 220.0),
                "target": "Hello world.",
                "empty": False,
                "mix": None,
            },
            {
                "sample_id": "s-long",
                "lang": "zh",
                "audio_path": "s-long.flac",
                "duration_s": 3.4,
                "waveform": _make_wave(seconds = 3.4, freq = 330.0),
                "target": "测试音频时间锚点。",
                "empty": False,
                "mix": None,
            },
            {
                "sample_id": "s-empty",
                "lang": "zxx",
                "audio_path": "s-empty.flac",
                "duration_s": 2.0,
                "waveform": np.zeros(shape = 2 * SAMPLING_RATE, dtype = np.float32),
                "target": "",
                "empty": True,
                "mix": None,
            },
        ]

    def test_rope_offsets_and_batch_metadata_and_packing(self):
        items = self._make_items()
        for prompt_format in ("chat", "cpt"):
            with self.subTest(prompt_format = prompt_format):
                collator = TrainCollator(
                    processor = self.processor,
                    audio_windows = (50, 800),
                    prompt_format = prompt_format,
                )
                padded = collator(items = items)
                pos_rope, _ = self.model.model.get_rope_index(
                    input_ids = padded["input_ids"],
                    mm_token_type_ids = padded["mm_token_type_ids"],
                    attention_mask = padded["attention_mask"],
                )
                # batch_metadata 算出的 position_ids 与 get_rope_index 逐位一致
                self.assertTrue(torch.equal(input = padded["position_ids"], other = pos_rope))
                # 三路 RoPE 相同且有效位置连续递增
                self.assertTrue(torch.equal(input = pos_rope[0], other = pos_rope[1]))
                self.assertTrue(torch.equal(input = pos_rope[0], other = pos_rope[2]))

                # 验证每个 <k.0 seconds> 锚点之后的第 j 个音频 token 的 RoPE 偏移恒为 j（1..13）
                for row in range(len(items)):
                    valid = padded["attention_mask"][row].bool()
                    row_ids = padded["input_ids"][row][valid].tolist()
                    row_pos = pos_rope[0, row][valid].tolist()
                    self.assertEqual(row_pos, list(range(len(row_ids))))
                    # 找到所有连续 <|audio_pad|> 块，确认块长 <= 13 且块内相对锚点尾 token 的 RoPE 偏移为 1..len
                    idx = 0
                    blocks = []
                    while idx < len(row_ids):
                        if row_ids[idx] == self.audio_token_id:
                            start = idx
                            while idx < len(row_ids) and row_ids[idx] == self.audio_token_id:
                                idx += 1
                            blocks.append((start, idx))
                        else:
                            idx += 1
                    self.assertGreaterEqual(len(blocks), 2)
                    for b_idx, (start, end) in enumerate(blocks):
                        block_len = end - start
                        self.assertLessEqual(block_len, 13)
                        if b_idx < len(blocks) - 1:
                            self.assertEqual(block_len, 13)
                        anchor_end_pos = row_pos[start - 1]
                        offsets = [row_pos[p] - anchor_end_pos for p in range(start, end)]
                        self.assertEqual(offsets, list(range(1, block_len + 1)))

                # pack_batch 逐位对应
                packed = pack_batch(batch = dict(padded))
                mask = padded["attention_mask"].bool()
                self.assertTrue(torch.equal(input = packed["input_ids"][0], other = padded["input_ids"][mask]))
                self.assertTrue(torch.equal(input = packed["audio_mask"][0], other = padded["audio_mask"][mask]))
                self.assertTrue(torch.equal(input = packed["mm_token_type_ids"][0], other = padded["mm_token_type_ids"][mask]))
                self.assertTrue(torch.equal(input = packed["loss_targets"], other = padded["loss_targets"]))
                self.assertTrue(torch.equal(input = packed["loss_rows"], other = padded["loss_rows"]))
                self.assertEqual(int((packed["labels"][:, 1:] != IGNORE_INDEX).sum()), int(packed["loss_targets"].numel()))


@unittest.skipUnless(HAS_08B, f"没有找到融合模型目录 {MODEL_DIR_08B}")
class VllmAndConfigPropagationTest(unittest.TestCase):
    """验证 vllm_mllm 纯音频替换与 M-RoPE、vllm_generate 分散音频嵌入、长度估算与配置透传导出。"""

    @classmethod
    def setUpClass(cls):
        from transformers import AutoProcessor

        cls.proc_default = AutoProcessor.from_pretrained(
            pretrained_model_name_or_path = str(MODEL_DIR_08B),
            trust_remote_code = True,
        )
        cls.proc_1s = AutoProcessor.from_pretrained(
            pretrained_model_name_or_path = str(MODEL_DIR_08B),
            trust_remote_code = True,
            audio_timestamp_interval = 1.0,
        )
        cls.config_json = json.loads(s = (MODEL_DIR_08B / "config.json").read_text(encoding = "utf-8"))
        cls.model_cpu = tiny_model(device = "cpu", dtype = torch.float32)

    def _import_vllm_mllm_mocked(self):
        stubs = _make_vllm_stubs()
        with mock.patch.dict(in_dict = sys.modules, values = stubs):
            sys.modules.pop("pipeline.eval.vllm_mllm", None)
            return importlib.import_module(name = "pipeline.eval.vllm_mllm")

    def test_vllm_mllm_audio_replacement_and_mrope_match_transformers(self):
        vllm_mllm = self._import_vllm_mllm_mocked()
        audio_id = int(self.config_json["audio_token_id"])
        video_id = int(self.config_json["video_token_id"])
        start_id = int(self.config_json["audio_start_token_id"])
        end_id = int(self.config_json["audio_end_token_id"])
        vis_start_id = int(self.config_json["vision_start_token_id"])
        vis_end_id = int(self.config_json["vision_end_token_id"])

        for has_start_end_in_cfg in (True, False):
            for interval, proc in ((None, self.proc_default), (1.0, self.proc_1s)):
                with self.subTest(interval = interval, has_cfg_ids = has_start_end_in_cfg):
                    cfg_fields = {
                        "audio_token_id": audio_id,
                        "video_token_id": video_id,
                        "vision_start_token_id": vis_start_id,
                        "vision_end_token_id": vis_end_id,
                        "vision_config": SimpleNamespace(spatial_merge_size = 2),
                    }
                    if has_start_end_in_cfg:
                        cfg_fields["audio_start_token_id"] = start_id
                        cfg_fields["audio_end_token_id"] = end_id
                    fake_cfg = SimpleNamespace(**cfg_fields)

                    class _FakeInfo:
                        def get_fused_processor(self):
                            return proc

                        def get_hf_config(self):
                            return fake_cfg

                    mm_proc = vllm_mllm.MLLMMultiModalProcessor(info = _FakeInfo())
                    waves = [_make_wave(seconds = 0.4), _make_wave(seconds = 2.5)]
                    processed = mm_proc._process_audio(waves = waves)
                    self.assertEqual(len(processed["audio_token_ids"]), 2)
                    self.assertEqual(processed["audio_token_counts"].tolist(), [5, 33])

                    fields = mm_proc._get_mm_fields_config(hf_inputs = processed, hf_processor_mm_kwargs = {})
                    self.assertIn("audio_token_ids", fields)
                    self.assertEqual(fields["audio_token_ids"].kind, "batched")
                    self.assertEqual(fields["audio_token_ids"].modality, "audio")
                    self.assertTrue(fields["audio_token_ids"].extra["keep_on_cpu"])

                    out_mm_kwargs = {
                        "audio": [
                            {"audio_token_ids": SimpleNamespace(data = seq)}
                            for seq in processed["audio_token_ids"]
                        ],
                    }
                    updates = mm_proc._get_prompt_updates(
                        mm_items = {},
                        hf_processor_mm_kwargs = {},
                        out_mm_kwargs = out_mm_kwargs,
                    )
                    audio_update = next(u for u in updates if u.modality == "audio")
                    self.assertEqual(audio_update.target, [audio_id])

                    # 用 audio_replacement 展开提示，与 transformers processor 输出逐 token 核对
                    prompt_str = "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|>What did you hear?<|im_end|>\n"
                    base_ids = proc.tokenizer(text = prompt_str, add_special_tokens = False)["input_ids"]
                    pos = base_ids.index(audio_id)
                    for idx, wave in enumerate(waves):
                        details = audio_update.replacement(item_idx = idx)
                        expanded_vllm = base_ids[:pos] + details.full + base_ids[pos + 1:]
                        hf_out = proc(
                            text = [prompt_str],
                            audio = [wave],
                            sampling_rate = SAMPLING_RATE,
                            return_tensors = "pt",
                        )
                        self.assertEqual(expanded_vllm, hf_out["input_ids"][0].tolist())
                        # 仅 <|audio_pad|> 位置为 is_embed = True，<k.0 seconds> 为 False（查词嵌入）
                        expected_embed = [tok == audio_id for tok in details.full]
                        self.assertEqual(details.is_embed, expected_embed)
                        self.assertEqual(sum(details.is_embed), int(processed["audio_token_counts"][idx]))
                        if interval is not None:
                            self.assertGreater(len(details.full), sum(details.is_embed))

                        # M-RoPE 位置核对：vllm_mllm.get_mrope_input_positions 与 Qwen3_5MLLMModel.get_rope_index 逐位一致
                        dummy_model = vllm_mllm.Qwen3_5MLLMForConditionalGeneration.__new__(
                            vllm_mllm.Qwen3_5MLLMForConditionalGeneration,
                        )
                        dummy_model.config = fake_cfg
                        mm_feat = SimpleNamespace(
                            modality = "audio",
                            mm_position = SimpleNamespace(offset = pos),
                            data = {},
                        )
                        vllm_pos, vllm_delta = dummy_model.get_mrope_input_positions(
                            input_tokens = expanded_vllm,
                            mm_features = [mm_feat],
                        )
                        hf_pos, hf_delta = self.model_cpu.model.get_rope_index(
                            input_ids = hf_out["input_ids"],
                            mm_token_type_ids = hf_out["mm_token_type_ids"],
                            attention_mask = hf_out["attention_mask"],
                        )
                        self.assertTrue(torch.equal(input = vllm_pos, other = hf_pos[:, 0, :]))
                        self.assertEqual(vllm_delta, int(hf_delta.item()))

    def test_vllm_mllm_av_mrope_matches_transformers_with_1s_anchors(self):
        from transformers.video_utils import VideoMetadata

        vllm_mllm = self._import_vllm_mllm_mocked()
        frames = torch.zeros(size = (4, 64, 64, 3), dtype = torch.uint8)
        wave = _make_wave(seconds = 5.0)
        metadata = VideoMetadata(
            total_num_frames = 100,
            fps = 20.0,
            width = 64,
            height = 64,
            duration = 5.0,
            video_backend = "torchcodec",
        )
        metadata.frames_indices = [0, 10, 60, 70]
        decoded = {
            "video": frames,
            "audio": wave,
            "metadata": metadata,
            "video_timestamps": [0.0, 0.5, 3.0, 3.5],
            "audio_start_seconds": 0.0,
        }
        prompt = "<|im_start|>user\n<|vision_start|><|video_pad|><|vision_end|>Describe.<|im_end|>\n"
        hf_out = mm_media.fused_av_inputs(processor = self.proc_1s, decoded = decoded, text = prompt)
        expanded_ids = hf_out["input_ids"][0].tolist()
        vis_start_id = int(self.config_json["vision_start_token_id"])
        vis_end_id = int(self.config_json["vision_end_token_id"])
        video_id = int(self.config_json["video_token_id"])
        first_vis = expanded_ids.index(vis_start_id)

        dummy_model = vllm_mllm.Qwen3_5MLLMForConditionalGeneration.__new__(
            vllm_mllm.Qwen3_5MLLMForConditionalGeneration,
        )
        dummy_model.config = SimpleNamespace(
            vision_start_token_id = vis_start_id,
            vision_end_token_id = vis_end_id,
            video_token_id = video_id,
            vision_config = SimpleNamespace(spatial_merge_size = 2),
        )
        av_feat = SimpleNamespace(
            modality = "av",
            mm_position = SimpleNamespace(offset = first_vis + 1),
            data = {"av_grid_thw": SimpleNamespace(data = hf_out["video_grid_thw"][0])},
        )
        vllm_pos, vllm_delta = dummy_model.get_mrope_input_positions(
            input_tokens = expanded_ids,
            mm_features = [av_feat],
        )
        hf_pos, hf_delta = self.model_cpu.model.get_rope_index(
            input_ids = hf_out["input_ids"],
            mm_token_type_ids = hf_out["mm_token_type_ids"],
            video_grid_thw = hf_out["video_grid_thw"],
            attention_mask = hf_out["attention_mask"],
        )
        self.assertTrue(torch.equal(input = vllm_pos, other = hf_pos[:, 0, :]))
        self.assertEqual(vllm_delta, int(hf_delta.item()))

    def test_vllm_generate_mixed_prompt_non_contiguous_audio_positions(self):
        audio_id = int(self.config_json["audio_token_id"])
        out = self.proc_1s(
            text = ["<|audio_start|><|audio_pad|><|audio_end|>Hi"],
            audio = [_make_wave(seconds = 2.5)],
            sampling_rate = SAMPLING_RATE,
            return_tensors = "pt",
        )
        token_ids = out["input_ids"][0].tolist()
        audio_positions = [idx for idx, tok in enumerate(token_ids) if tok == audio_id]
        self.assertEqual(len(audio_positions), 33)
        # 确认 <|audio_pad|> 确实被 <1.0 seconds> / <2.0 seconds> 隔开成非连续三段
        gaps = [audio_positions[i + 1] - audio_positions[i] for i in range(len(audio_positions) - 1)]
        self.assertEqual(sum(1 for g in gaps if g > 1), 2)

        rows = torch.arange(33 * 8, dtype = torch.float32).reshape(33, 8) + 1.0
        mixed = vllm_generate.mixed_prompt(token_ids = token_ids, rows = rows, token_id = audio_id)
        self.assertEqual(mixed["prompt_token_ids"], token_ids)
        self.assertEqual(mixed["prompt_is_token_ids"], [tok != audio_id for tok in token_ids])
        embeds = mixed["prompt_embeds"]
        self.assertEqual(tuple(embeds.shape), (len(token_ids), 8))
        # 每个分散的音频位置按顺序填入对应行，其余位置（含 <k.0 seconds>）保持全 0
        for row_idx, pos in enumerate(audio_positions):
            self.assertTrue(torch.equal(input = embeds[pos], other = rows[row_idx]))
        non_audio_positions = [idx for idx, tok in enumerate(token_ids) if tok != audio_id]
        self.assertTrue(bool((embeds[non_audio_positions] == 0).all()))

        with self.assertRaises(ValueError):
            vllm_generate.mixed_prompt(token_ids = token_ids, rows = rows[:-1], token_id = audio_id)

    def test_prompter_and_rollout_expected_len_exact_with_1s_anchors(self):
        prompter_none = mm_local.Prompter(model_dir = MODEL_DIR_08B)
        prompter_1s = mm_local.Prompter(model_dir = MODEL_DIR_08B, audio_timestamp_interval = 1.0)

        # 1. 纯音频：0.4s、2.5s、10.0s 逐 token 核对
        for dur in (0.4, 2.5, 10.0):
            wave = _make_wave(seconds = dur)
            content = [{"type": "audio", "path": "/tmp/a.flac", "duration": dur}, {"type": "text", "text": "Transcribe."}]
            text = prompter_1s.render(content = content, thinking = False)
            ids = prompter_1s.ids(text = text)
            actual_none = int(prompter_none.processor(
                text = [text],
                audio = [wave],
                sampling_rate = SAMPLING_RATE,
                return_tensors = "pt",
            )["input_ids"].shape[1])
            actual_1s = int(prompter_1s.processor(
                text = [text],
                audio = [wave],
                sampling_rate = SAMPLING_RATE,
                return_tensors = "pt",
            )["input_ids"].shape[1])
            self.assertEqual(prompter_none.expected_len(ids = ids, content = content), actual_none)
            self.assertEqual(prompter_1s.expected_len(ids = ids, content = content), actual_1s)
            # 在 default prompter 上显式传 audio_timestamp_interval = 1.0 也能精确算对（混评多模型场景）
            self.assertEqual(
                prompter_none.expected_len(ids = ids, content = content, audio_timestamp_interval = 1.0),
                actual_1s,
            )
            self.assertEqual(
                rollout.expected_prompt_len(prompter = prompter_1s, ids = ids, content = content),
                actual_1s,
            )
            self.assertGreater(actual_1s, actual_none)

        # 2. av：prep.meta 中存着旧 0.1s 的 av_tokens，启用 1.0s 时自动按新规则重算且逐 token 相等
        meta_av = {
            "total_num_frames": 200,
            "fps": 20.0,
            "duration": 10.0,
            "height": 64,
            "width": 64,
            "frames_indices": [k * 10 for k in range(20)],
            "video_timestamps": [k * 0.5 for k in range(20)],
            "audio_start_seconds": 0.0,
            "audio_samples": 10 * SAMPLING_RATE,
        }
        est_01 = estimate_av_tokens(
            meta = meta_av,
            stamp_tokens_fn = prompter_none.label_tokens,
            audio_timestamp_interval = None,
            processor = prompter_none.processor,
        )
        est_10 = estimate_av_tokens(
            meta = meta_av,
            stamp_tokens_fn = prompter_1s.label_tokens,
            audio_timestamp_interval = 1.0,
            processor = prompter_1s.processor,
        )
        self.assertLess(est_10, est_01)
        av_content = [
            {"type": "av", "path": "/tmp/v.mp4", "prep": {"meta": {**meta_av, "av_tokens": est_01}}, "tokens": est_01},
            {"type": "text", "text": "What happened?"},
        ]
        av_text = prompter_1s.render(content = av_content, thinking = True)
        av_ids = prompter_1s.ids(text = av_text)
        self.assertEqual(prompter_none.expected_len(ids = av_ids, content = av_content), len(av_ids) + est_01 - 3)
        self.assertEqual(prompter_1s.expected_len(ids = av_ids, content = av_content), len(av_ids) + est_10 - 3)
        self.assertEqual(
            rollout.expected_prompt_len(
                prompter = prompter_none,
                ids = av_ids,
                content = av_content,
                audio_timestamp_interval = 1.0,
            ),
            len(av_ids) + est_10 - 3,
        )

    def test_config_resolution_export_and_cli_propagation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. 构造迷你融合模型目录（含 model.safetensors 与 processor_config.json）
            base_model = root / "base_mllm"
            shutil.copytree(
                src = MODEL_DIR_08B,
                dst = base_model,
                ignore = shutil.ignore_patterns("*.safetensors", "__pycache__"),
            )
            fake_weights = {
                "model.language_model.embed_tokens.weight": torch.zeros(size = (4, 4), dtype = torch.bfloat16),
                "model.audio_projector.linear_1.weight": torch.zeros(size = (4, 4), dtype = torch.float32),
            }
            save_file(tensors = fake_weights, filename = str(base_model / "model.safetensors"))

            # 2. 构造历史检查点（无 audio_timestamp_interval）与新检查点（train_config.json / processor_config.json = 1.0）
            runs_root = root / "runs"
            legacy_ckpt = runs_root / "v2b-2b-cpt77-c0" / "checkpoint-0030000"
            legacy_ckpt.mkdir(parents = True)
            save_file(
                tensors = {"model.language_model.embed_tokens.weight": torch.ones(size = (4, 4), dtype = torch.bfloat16)},
                filename = str(legacy_ckpt / "language_model.safetensors"),
            )
            save_file(
                tensors = {"model.audio_projector.linear_1.weight": torch.ones(size = (4, 4), dtype = torch.float32)},
                filename = str(legacy_ckpt / "projector.safetensors"),
            )
            (legacy_ckpt.parent / "train_config.json").write_text(
                data = json.dumps(obj = {"lr": 1e-4}),
                encoding = "utf-8",
            )

            anchor_run = runs_root / "v2b-2b-cpt77-c-frmix-kl32tail-lr1e-6-full"
            anchor_ckpt = anchor_run / "checkpoint-0000100"
            anchor_ckpt.mkdir(parents = True)
            save_file(
                tensors = {"model.language_model.embed_tokens.weight": torch.ones(size = (4, 4), dtype = torch.bfloat16)},
                filename = str(anchor_ckpt / "language_model.safetensors"),
            )
            save_file(
                tensors = {"model.audio_projector.linear_1.weight": torch.ones(size = (4, 4), dtype = torch.float32)},
                filename = str(anchor_ckpt / "projector.safetensors"),
            )
            (anchor_run / "train_config.json").write_text(
                data = json.dumps(obj = {"audio_timestamp_interval": 1.0}),
                encoding = "utf-8",
            )

            ckpt_override = runs_root / "v2b-2b-cpt77-opd84-cjk-av-rkl32-dpo-800" / "checkpoint-0000200"
            ckpt_override.mkdir(parents = True)
            (ckpt_override / "processor_config.json").write_text(
                data = json.dumps(obj = {"audio_timestamp_interval": 1.0}),
                encoding = "utf-8",
            )

            # 自动解析优先级核对
            self.assertIsNone(resolve_audio_timestamp_interval(
                model_dir = base_model,
                language_model = legacy_ckpt / "language_model.safetensors",
                projector = legacy_ckpt / "projector.safetensors",
            ))
            self.assertEqual(
                resolve_audio_timestamp_interval(
                    model_dir = base_model,
                    language_model = anchor_ckpt / "language_model.safetensors",
                    projector = anchor_ckpt / "projector.safetensors",
                ),
                1.0,
            )
            self.assertEqual(
                resolve_audio_timestamp_interval(
                    model_dir = base_model,
                    checkpoint_dir = ckpt_override,
                ),
                1.0,
            )
            self.assertEqual(
                resolve_audio_timestamp_interval(
                    explicit = 2.0,
                    model_dir = base_model,
                    checkpoint_dir = ckpt_override,
                ),
                2.0,
            )

            # mm_vllm.prepare_export：历史导出不写字段，1.0s 导出写 "audio_timestamp_interval": 1.0 且刷新缓存
            export_dir = root / "vllm_export"
            logs: list[str] = []
            mm_vllm.prepare_export(
                model_dir = base_model,
                export_dir = export_dir,
                language_model = legacy_ckpt / "language_model.safetensors",
                projector = legacy_ckpt / "projector.safetensors",
                log = logs.append,
            )
            cfg_legacy = json.loads(s = (export_dir / "processor_config.json").read_text(encoding = "utf-8"))
            self.assertNotIn(AUDIO_TIMESTAMP_INTERVAL_KEY, cfg_legacy)

            # 同一个 export_dir 切到 1.0s 检查点必须检测到来源变化并重写 processor_config.json
            mm_vllm.prepare_export(
                model_dir = base_model,
                export_dir = export_dir,
                language_model = anchor_ckpt / "language_model.safetensors",
                projector = anchor_ckpt / "projector.safetensors",
                log = logs.append,
            )
            cfg_anchor = json.loads(s = (export_dir / "processor_config.json").read_text(encoding = "utf-8"))
            self.assertEqual(cfg_anchor.get(AUDIO_TIMESTAMP_INTERVAL_KEY), 1.0)
            export_meta = json.loads(s = (export_dir / "export.json").read_text(encoding = "utf-8"))
            self.assertEqual(export_meta["source"].get(AUDIO_TIMESTAMP_INTERVAL_KEY), 1.0)

            # checkpoint.export_full_model 同样透传 1.0s
            full_export = root / "full_export"
            export_full_model(
                model_dir = base_model,
                projector_path = anchor_ckpt / "projector.safetensors",
                output_dir = full_export,
            )
            full_cfg = json.loads(s = (full_export / "processor_config.json").read_text(encoding = "utf-8"))
            self.assertEqual(full_cfg.get(AUDIO_TIMESTAMP_INTERVAL_KEY), 1.0)

            # mm_local.resolve_model 按模型自动解析
            mm_args = SimpleNamespace(
                model_dir = base_model,
                tmp_root = root / "tmp",
                ref_projector = legacy_ckpt / "projector.safetensors",
                runs_root = runs_root,
                cpt_proj_root = root / "cpt",
                audio_timestamp_interval = None,
            )
            self.assertIsNone(mm_local.resolve_model(label = "ref", args = mm_args)["audio_timestamp_interval"])
            self.assertEqual(
                mm_local.resolve_model(label = "c-frmix-kl32tail-lr1e-6-full@100", args = mm_args)["audio_timestamp_interval"],
                1.0,
            )
            mm_args_override = SimpleNamespace(**{**vars(mm_args), "audio_timestamp_interval": 1.5})
            self.assertEqual(
                mm_local.resolve_model(label = "ref", args = mm_args_override)["audio_timestamp_interval"],
                1.5,
            )

            # c71_local.label_items：历史运行不加参数；1.0s 运行只给 audio 项（fleurs/probe/probe_strict）加参数
            paths = {
                "model_dir": base_model,
                "eval_root": root / "eval",
                "fleurs": root / "fleurs",
                "replay": root / "replay",
                "python_audio": Path("/py/audio"),
                "python_text": Path("/py/text"),
                "think_max_new": 16384,
                "engine": "vllm",
                "ref_lm": root / "ref_lm",
                "vllm_image": "img",
                "vllm_export_root": root / "vllm_exp",
                "vllm_job_root": root / "vllm_job",
                "vllm_home": root / "vllm_home",
                "gpu_memory_utilization": 0.9,
                "audio_timestamp_interval": None,
            }
            legacy_items = c71_local.label_items(
                label = "c0",
                run = {"dir": legacy_ckpt.parent, "checkpoint": legacy_ckpt},
                paths = paths,
            )
            for entry in legacy_items:
                self.assertNotIn("--audio-timestamp-interval", entry["command"])

            anchor_items = c71_local.label_items(
                label = "c-frmix-kl32tail-lr1e-6-full@100",
                run = {"dir": anchor_run, "checkpoint": anchor_ckpt},
                paths = paths,
            )
            for entry in anchor_items:
                if entry["item"] in ("fleurs", "probe", "probe_strict"):
                    self.assertIn("--audio-timestamp-interval", entry["command"])
                    idx = entry["command"].index("--audio-timestamp-interval")
                    self.assertEqual(entry["command"][idx + 1], "1.0")
                else:
                    self.assertNotIn("--audio-timestamp-interval", entry["command"])

            # sysprompt_local.label_entries：只给 audio 项追加 --audio-timestamp-interval
            sp_paths = {
                **paths,
                "out_dir": root / "sysprompt",
                "ref_projector": legacy_ckpt / "projector.safetensors",
            }
            sp_entries = sysprompt_local.label_entries(
                label = "c-frmix-kl32tail-lr1e-6-full@100",
                run = {"dir": anchor_run, "checkpoint": anchor_ckpt},
                paths = sp_paths,
            )
            by_item = {e["item"]: e["command"] for e in sp_entries}
            self.assertNotIn("--audio-timestamp-interval", by_item["text"])
            self.assertIn("--audio-timestamp-interval", by_item["audio_system"])
            self.assertEqual(
                by_item["audio_system"][by_item["audio_system"].index("--audio-timestamp-interval") + 1],
                "1.0",
            )

            # audio_embeds.run_encoder 透传 --audio-timestamp-interval
            captured_cmds: list[list[str]] = []

            def fake_subproc_run(args, **kwargs):
                del kwargs
                captured_cmds.append(list(args))
                out_dir = Path(args[args.index("--out-dir") + 1])
                (out_dir / audio_embeds.OUTPUT).write_text(
                    data = json.dumps(obj = {"index": 0, "prompt_token_ids": [1], "file": "e.safetensors", "key": "r0", "audio_tokens": 1, "samples": 16000}) + "\n",
                    encoding = "utf-8",
                )
                return SimpleNamespace(returncode = 0)

            job_dir = root / "ae_job"
            job_dir.mkdir()
            with mock.patch("subprocess.run", side_effect = fake_subproc_run):
                audio_embeds.run_encoder(
                    model_dir = base_model,
                    projector = anchor_ckpt / "projector.safetensors",
                    items = [{"index": 0, "batch": 0, "prompt": "p", "audio_paths": ["/a.flac"]}],
                    job_dir = job_dir,
                    log = lambda msg: None,
                    audio_timestamp_interval = 1.0,
                )
            self.assertIn("--audio-timestamp-interval", captured_cmds[-1])
            self.assertEqual(
                captured_cmds[-1][captured_cmds[-1].index("--audio-timestamp-interval") + 1],
                "1.0",
            )

            # write_processor_config_interval 与 apply_audio_timestamp_interval 边界检查
            write_processor_config_interval(out_dir = export_dir, audio_timestamp_interval = None)
            cfg_cleared = json.loads(s = (export_dir / "processor_config.json").read_text(encoding = "utf-8"))
            self.assertIsNone(cfg_cleared.get(AUDIO_TIMESTAMP_INTERVAL_KEY))
            with self.assertRaises(ValueError):
                apply_audio_timestamp_interval(processor = SimpleNamespace(), audio_timestamp_interval = 1.0)


if __name__ == "__main__":
    unittest.main()
