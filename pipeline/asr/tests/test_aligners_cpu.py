"""CPU 单元测试：权重映射、FunASR CTC/CIF 后处理、跨分词误差统计与 timestamp_window 选窗判分。"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from transformers import AutoProcessor, Qwen3ASRFeatureExtractor

from pipeline.asr.align_compare import (
    align_char_spans,
    compare_pair,
    expand_tokens_to_chars,
    summarize_deltas,
    zero_duration_stats,
)
from pipeline.asr.audio_io import clean_text_for_alignment
from pipeline.asr.fun_asr_aligner import (
    align_ctc_logits,
    encode_sensevoice_speech,
    merge_fazh_subwords,
    merge_spm_ctc_tokens,
    merge_utf8_ctc_tokens,
)
from pipeline.asr.qwen3_aligner import (
    build_align_prompt,
    build_hf_config_from_thinker,
    build_qwen3_feature_extractor,
    map_thinker_state_dict,
    resolve_model_dir,
)
from pipeline.asr.timestamp_window import build_window_sample, verify_window_answer


class _DummySpmTokenizer:
    def __init__(self) -> None:
        self._vocab = {1: "▁hello", 2: "▁wo", 3: "rld", 4: "今", 5: "天"}

    def ids2tokens(self, ids: list[int]) -> list[str]:
        return [self._vocab[i] for i in ids]


class _DummySenseVoiceModel:
    """模拟 SenseVoiceSmall：编码器输出每帧值等于帧下标，验证切去 4 个查询前缀帧。"""

    def __init__(self) -> None:
        self.lid_dict = {"auto": 0, "zh": 3, "en": 4, "ja": 11, "ko": 12}
        self.textnorm_dict = {"withitn": 14, "woitn": 15}
        self.embed = torch.nn.Embedding(num_embeddings = 20, embedding_dim = 8)

    def encoder(self, speech: torch.Tensor, speech_lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, total_t, dim = speech.shape
        pos = torch.arange(end = total_t, dtype = speech.dtype, device = speech.device)
        out = pos.view(1, total_t, 1).expand(bsz, total_t, dim).clone()
        return out, speech_lengths


class _DummyByteTokenizer:
    """模拟可能把多字节 UTF-8 拆进两个 BPE id 的 tiktoken 分词器。"""

    def __init__(self) -> None:
        # 1 -> b'\xec\x95', 2 -> b'\x88' ("안"), 3 -> b'hello', 4 -> b' world'
        self._bytes = {
            1: b"\xec\x95",
            2: b"\x88",
            3: b"hello",
            4: b" world",
        }

    def encode(self, text: str) -> list[int]:
        if text == "안 hello world":
            return [1, 2, 3, 4]
        return [3, 4]

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self._bytes[i] for i in ids)
        return raw.decode(encoding = "utf-8", errors = "replace")


class TestAlignersCPU(unittest.TestCase):
    def test_qwen3_config_and_state_dict_mapping(self) -> None:
        raw_cfg = {
            "timestamp_token_id": 151705,
            "timestamp_segment_time": 80,
            "thinker_config": {
                "classify_num": 5000,
                "audio_token_id": 151676,
                "audio_config": {
                    "model_type": "qwen3_asr_audio_encoder",
                    "d_model": 1024,
                    "output_dim": 1024,
                    "encoder_layers": 2,
                    "encoder_attention_heads": 8,
                    "encoder_ffn_dim": 2048,
                },
                "text_config": {
                    "model_type": "qwen3",
                    "hidden_size": 1024,
                    "intermediate_size": 3072,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                    "vocab_size": 152064,
                    "rope_theta": 1000000,
                    "rope_scaling": {"rope_type": "default"},
                },
            },
        }
        cfg = build_hf_config_from_thinker(raw_cfg = raw_cfg)
        self.assertEqual(cfg.num_labels, 5000)
        self.assertFalse(cfg.token_classification_bias)
        self.assertEqual(cfg.audio_config.model_type, "qwen3_asr_encoder")
        self.assertEqual(cfg.text_config.hidden_size, 1024)
        self.assertEqual(cfg.timestamp_token_id, 151705)

        src = {
            "thinker.lm_head.weight": torch.zeros(5000, 1024),
            "thinker.audio_tower.proj1.weight": torch.zeros(1024, 1024),
            "thinker.audio_tower.proj2.bias": torch.zeros(1024),
            "thinker.audio_tower.ln_post.weight": torch.zeros(1024),
            "thinker.model.embed_tokens.weight": torch.zeros(152064, 1024),
        }
        mapped = map_thinker_state_dict(state = src)
        self.assertIn("score.weight", mapped)
        self.assertIn("model.multi_modal_projector.linear_1.weight", mapped)
        self.assertIn("model.multi_modal_projector.linear_2.bias", mapped)
        self.assertIn("model.audio_tower.ln_post.weight", mapped)
        self.assertIn("model.language_model.embed_tokens.weight", mapped)
        self.assertNotIn("thinker.lm_head.weight", mapped)

        prompt = build_align_prompt(word_list = ["你好", "世界"])
        self.assertEqual(
            prompt,
            "<|audio_start|><|audio_pad|><|audio_end|>你好<timestamp><timestamp>世界<timestamp><timestamp>",
        )

    def test_qwen3_feature_extractor_pads_to_100_frames(self) -> None:
        model_dir = resolve_model_dir(model_id_or_path = "Qwen/Qwen3-ForcedAligner-0.6B")
        processor = AutoProcessor.from_pretrained(
            pretrained_model_name_or_path = str(model_dir),
            local_files_only = True,
        )
        processor.feature_extractor = build_qwen3_feature_extractor(n_window = 50)
        self.assertIsInstance(processor.feature_extractor, Qwen3ASRFeatureExtractor)

        # 2.816s -> 45056 采样点 -> 281 mel 帧（非整秒、非 100 整数倍），应右补齐到 300 帧
        wav = np.zeros(shape = int(2.816 * 16000), dtype = np.float32)
        prompt = build_align_prompt(word_list = ["hello", "world"])
        inputs = processor(text = [prompt], audio = [wav])
        self.assertEqual(inputs["input_features"].shape[-1] % 100, 0)
        self.assertEqual(inputs["input_features"].shape[-1], 300)
        self.assertEqual(inputs["input_features_mask"].shape[-1], 300)
        self.assertEqual(int(inputs["input_features_mask"].sum().item()), 281)

    def test_clean_text_and_funasr_postprocess(self) -> None:
        cleaned = clean_text_for_alignment(text = "Olá, it's 100%! 今天天气很好。")
        self.assertEqual(cleaned, "Olá it's 100 今天天气很好")

        tok = _DummyByteTokenizer()
        merged = merge_utf8_ctc_tokens(
            raw_items = [(1, 0.06, 0.12), (2, 0.12, 0.18), (3, 0.24, 0.48), (4, 0.54, 0.84)],
            tokenizer = tok,
        )
        self.assertEqual(
            merged,
            [
                {"word": "안", "start": 0.06, "end": 0.18},
                {"word": "hello", "start": 0.24, "end": 0.48},
                {"word": "world", "start": 0.54, "end": 0.84},
            ],
        )

        # 合成 10 帧 CTC log_probs，blank = 0，目标 [3, 4] ("hello world")
        log_probs = torch.full(size = (10, 5), fill_value = -5.0)
        for frame in range(10):
            log_probs[frame, 0] = -0.1
        log_probs[2, 3] = 0.0
        log_probs[3, 3] = 0.0
        log_probs[6, 4] = 0.0
        log_probs[7, 4] = 0.0
        ctc_toks, err = align_ctc_logits(
            log_probs = log_probs,
            text = "hello world",
            tokenizer = tok,
            blank_id = 0,
            frame_seconds = 0.06,
        )
        self.assertIsNone(err)
        self.assertEqual(len(ctc_toks), 2)
        self.assertEqual(ctc_toks[0]["word"], "hello")
        self.assertAlmostEqual(ctc_toks[0]["start"], 0.12, places = 3)
        self.assertAlmostEqual(ctc_toks[0]["end"], 0.24, places = 3)

        fazh = merge_fazh_subwords(
            token_strs = ["今", "天", "hel@@", "lo", "2", "<unk>"],
            timestamps_ms = [[100, 260], [260, 420], [500, 620], [620, 780], [800, 920], [920, 960]],
        )
        self.assertEqual(
            fazh,
            [
                {"word": "今", "start": 0.1, "end": 0.26},
                {"word": "天", "start": 0.26, "end": 0.42},
                {"word": "hello", "start": 0.5, "end": 0.78},
                {"word": "2", "start": 0.8, "end": 0.92},
            ],
        )

    def test_sensevoice_prefix_frames_trimmed_and_spm_merge(self) -> None:
        sv_model = _DummySenseVoiceModel()
        speech = torch.zeros(size = (2, 10, 8), dtype = torch.float32)
        speech_lengths = torch.tensor(data = [10, 6], dtype = torch.int32)
        enc_out, enc_lens = encode_sensevoice_speech(
            model = sv_model,
            speech = speech,
            speech_lengths = speech_lengths,
            langs = ["zh", "en"],
        )
        # 确认切除了开头 4 个前缀帧，且输出帧长与输入语音帧长一致
        self.assertEqual(tuple(enc_out.shape), (2, 10, 8))
        self.assertEqual(enc_lens.tolist(), [10, 6])
        self.assertEqual(float(enc_out[0, 0, 0].item()), 4.0)
        self.assertEqual(float(enc_out[1, 5, 0].item()), 9.0)

        spm_tok = _DummySpmTokenizer()
        merged = merge_spm_ctc_tokens(
            raw_items = [
                (1, 0.06, 0.24),
                (2, 0.30, 0.42),
                (3, 0.42, 0.60),
                (4, 0.66, 0.78),
                (5, 0.78, 0.90),
            ],
            tokenizer = spm_tok,
        )
        self.assertEqual(
            merged,
            [
                {"word": "hello", "start": 0.06, "end": 0.24},
                {"word": "world", "start": 0.30, "end": 0.60},
                {"word": "今", "start": 0.66, "end": 0.78},
                {"word": "天", "start": 0.78, "end": 0.90},
            ],
        )

        # 若环境中装有 funasr 与本地 SenseVoiceSmall 分词器，用真分词器验证中英日韩混合词完整还原
        sv_bpe = Path("/home/luoxiao/.cache/modelscope/hub/models/iic/SenseVoiceSmall/chn_jpn_yue_eng_ko_spectok.bpe.model")
        if sv_bpe.exists():
            try:
                from funasr.tokenizer.sentencepiece_tokenizer import SentencepiecesTokenizer
            except ImportError:
                SentencepiecesTokenizer = None
            if SentencepiecesTokenizer is not None:
                real_tok = SentencepiecesTokenizer(bpemodel = str(sv_bpe))
                mixed = "今天我们测试 SenseVoiceSmall alignment 今日は良い天気です 안녕하세요 반갑습니다"
                sp_ids = real_tok.encode(mixed)
                raw_items = [(tid, 0.06 * i, 0.06 * (i + 1)) for i, tid in enumerate(sp_ids)]
                reconstructed = merge_spm_ctc_tokens(raw_items = raw_items, tokenizer = real_tok)
                joined = "".join(item["word"] for item in reconstructed)
                self.assertEqual(joined, mixed.replace(" ", ""))
                self.assertTrue(any(item["word"] == "SenseVoiceSmall" for item in reconstructed))
                self.assertTrue(any(item["word"] == "alignment" for item in reconstructed))

    def test_cross_tokenizer_compare_metrics(self) -> None:
        tokens_qwen = [
            {"word": "hello", "start": 0.0, "end": 0.5},
            {"word": "world", "start": 0.6, "end": 1.0},
            {"word": "today", "start": 1.2, "end": 1.2},  # 零时长词
            {"word": "test", "start": 1.3, "end": 1.8},
        ]
        tokens_ctc = [
            {"word": "he", "start": 0.02, "end": 0.22},
            {"word": "llo", "start": 0.22, "end": 0.52},
            {"word": "world", "start": 0.58, "end": 1.02},
            {"word": "today", "start": 1.14, "end": 1.26},
            {"word": "test", "start": 1.32, "end": 1.80},
        ]
        chars_a = expand_tokens_to_chars(tokens = tokens_qwen)
        chars_b = expand_tokens_to_chars(tokens = tokens_ctc)
        pairs = align_char_spans(chars_a = chars_a, chars_b = chars_b)
        self.assertEqual(len(pairs), 19)  # hello(5)+world(5)+today(5)+test(4)

        ds = summarize_deltas(values = [abs(sa.start - sb.start) for _, _, sa, sb in pairs])
        self.assertEqual(ds["count"], 19)
        self.assertLess(ds["median"], 0.1)

        zstats = zero_duration_stats(
            rows = [{"sample_id": "s1", "split_group": "short_v2b", "tokens": tokens_qwen}]
        )
        self.assertEqual(zstats["zero_tokens"], 1)
        self.assertAlmostEqual(zstats["zero_rate"], 0.25, places = 4)

        pair_summary = compare_pair(
            ref_rows = {
                "s1": {"sample_id": "s1", "lang": "en", "duration_s": 2.0, "tokens": tokens_qwen},
                "s_zero": {
                    "sample_id": "s_zero",
                    "lang": "en",
                    "duration_s": 2.0,
                    "tokens": [{"word": "Oh", "start": 1.0, "end": 1.0}],
                },
            },
            other_rows = {
                "s1": {"sample_id": "s1", "lang": "en", "duration_s": 2.0, "tokens": tokens_ctc},
                "s_zero": {
                    "sample_id": "s_zero",
                    "lang": "en",
                    "duration_s": 2.0,
                    "tokens": [{"word": "Oh", "start": 0.96, "end": 1.02}],
                },
            },
            meta_by_id = {
                "s1": {"sample_id": "s1", "split_group": "short_v2b", "duration_s": 2.0},
                "s_zero": {"sample_id": "s_zero", "split_group": "long_video_75", "duration_s": 2.0},
            },
        )
        self.assertEqual(pair_summary["n_samples"], 2)
        self.assertEqual(pair_summary["window_agreement"]["n_windows"], 1)
        self.assertEqual(pair_summary["window_agreement"]["window_skipped"], 1)
        self.assertGreaterEqual(pair_summary["window_agreement"]["mean_edit_similarity"], 0.5)

    def test_timestamp_window_select_and_judge_cli(self) -> None:
        tokens = [
            {"word": "We", "start": 0.0, "end": 0.3},
            {"word": "are", "start": 0.3, "end": 0.6},
            {"word": "going", "start": 0.6, "end": 1.0},
            {"word": "to", "start": 1.0, "end": 1.2},
            {"word": "Beijing", "start": 1.2, "end": 1.8},
            {"word": "tomorrow", "start": 1.8, "end": 2.4},
            {"word": "morning", "start": 2.4, "end": 3.0},
            {"word": "early", "start": 3.0, "end": 3.5},
        ]
        sample = build_window_sample(
            tokens = tokens,
            duration_s = 3.6,
            lang = "en",
            key = "1234-s1",
        )
        # 确认 timestamps_json 为纯 JSON 数组，不含多模态特殊时间标签
        parsed_ts = json.loads(s = sample["timestamps_json"])
        self.assertEqual(len(parsed_ts), len(tokens))
        self.assertNotIn("<timestamp>", sample["timestamps_json"])
        self.assertNotIn("<|audio_pad|>", sample["timestamps_json"])

        ok_res = verify_window_answer(
            sample = sample,
            lang = "en",
            hypothesis = f"The speaker said: {sample['window_text']}",
        )
        self.assertEqual(ok_res["outcome"], "ok")

        miss_res = verify_window_answer(sample = sample, lang = "en", hypothesis = "unrelated words")
        self.assertEqual(miss_res["outcome"], "miss")

        leak_res = verify_window_answer(
            sample = sample,
            lang = "en",
            hypothesis = "We are going to Beijing tomorrow morning early",
        )
        self.assertEqual(leak_res["outcome"], "leak")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            in_path = tmp_dir / "aligned.jsonl"
            win_path = tmp_dir / "windows.jsonl"
            pred_path = tmp_dir / "preds.jsonl"
            zero_span_row = {
                "sample_id": "s_zero_span",
                "lang": "ru",
                "duration_s": 30.0,
                "tokens": [{"word": f"w{i}", "start": 1.0, "end": 1.0} for i in range(9)],
            }
            # 确认全词落入同一极窄桶（pos_spans == 0）时 select 跳过而不崩溃
            in_path.write_text(
                data = "\n".join([
                    json.dumps(
                        obj = {"sample_id": "s1", "lang": "en", "duration_s": 3.6, "tokens": tokens},
                        ensure_ascii = False,
                    ),
                    json.dumps(obj = zero_span_row, ensure_ascii = False),
                ]) + "\n",
                encoding = "utf-8",
            )
            sel_proc = subprocess.run(
                args = [
                    sys.executable,
                    "-m",
                    "pipeline.asr.timestamp_window",
                    "select",
                    "--input",
                    str(in_path),
                    "--output",
                    str(win_path),
                ],
                check = True,
                capture_output = True,
                text = True,
            )
            self.assertIn("已选窗 1 条，跳过 1 条", sel_proc.stdout)
            win_rows = [json.loads(s = line) for line in win_path.read_text(encoding = "utf-8").splitlines() if line.strip()]
            self.assertEqual(len(win_rows), 1)
            win_row = win_rows[0]
            pred_path.write_text(
                data = json.dumps(
                    obj = {"sample_id": "s1", "hypothesis": win_row["window_text"]},
                    ensure_ascii = False,
                ) + "\n",
                encoding = "utf-8",
            )
            proc = subprocess.run(
                args = [
                    sys.executable,
                    "-m",
                    "pipeline.asr.timestamp_window",
                    "judge",
                    "--windows",
                    str(win_path),
                    "--predictions",
                    str(pred_path),
                ],
                check = True,
                capture_output = True,
                text = True,
            )
            summary = json.loads(s = proc.stdout.strip())
            self.assertEqual(summary["counts"].get("ok"), 1)


if __name__ == "__main__":
    unittest.main()
