"""Qwen3-TTS（VoiceDesign / CustomVoice instruct）与 OmniVoice（三模式分批 / instruct / speed）纯 CPU 单元测试：

CUDA_VISIBLE_DEVICES="" /home/luoxiao/workspace/qwen3.5-asr-work/envs/mllm-train/bin/pytest -q \\
    pipeline/tts/tests/test_tts_voice_design.py
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from pipeline.text.langs import CHARS_PER_SECOND
from pipeline.tts import omnivoice, qwen3_tts


class _FakeSoundFile:
    """记录写出 FLAC 的调用参数并创建占位文件，供无 soundfile 的纯 CPU 环境测试。"""

    def __init__(self) -> None:
        self.writes: list[dict] = []

    def write(
        self,
        file: str,
        data: np.ndarray,
        samplerate: int,
        format: str = "FLAC",
        subtype: str | None = None,
    ) -> None:
        arr = np.asarray(a = data, dtype = np.float32)
        self.writes.append({
            "file": str(file),
            "shape": arr.shape,
            "ndim": arr.ndim,
            "samplerate": int(samplerate),
            "format": format,
            "subtype": subtype,
        })
        Path(file).write_bytes(data = b"fLaCmock")


class Qwen3TTSVoiceDesignTest(unittest.TestCase):
    """覆盖 Qwen3-TTS VoiceDesign 模型加载、校验、上限、批处理、分句字段保留与端到端写出。"""

    def test_load_models_supports_voice_design_and_skips_unused(self):
        loaded_calls: list[dict] = []

        class _FakeQwen3TTSModel:
            @classmethod
            def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs):
                loaded_calls.append({
                    "pretrained_model_name_or_path": pretrained_model_name_or_path,
                    **kwargs,
                })
                return SimpleNamespace(model_id = pretrained_model_name_or_path)

        fake_pkg = SimpleNamespace(Qwen3TTSModel = _FakeQwen3TTSModel)
        with mock.patch.dict(in_dict = sys.modules, values = {"qwen_tts": fake_pkg}):
            models = qwen3_tts.load_models(
                modes = {"voice_design", "builtin"},
                device = "cpu",
            )

        self.assertEqual(set(models.keys()), {"voice_design", "builtin"})
        self.assertEqual(qwen3_tts.VOICE_DESIGN_ID, "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
        self.assertEqual(models["voice_design"].model_id, qwen3_tts.VOICE_DESIGN_ID)
        self.assertEqual(models["builtin"].model_id, qwen3_tts.CUSTOM_VOICE_ID)
        self.assertEqual(len(loaded_calls), 2)
        for call in loaded_calls:
            self.assertEqual(call["device_map"], "cpu")
            self.assertEqual(call["dtype"], torch.bfloat16)
            self.assertEqual(call["attn_implementation"], "sdpa")

    def test_validate_job_voice_design_and_existing_modes(self):
        ok_vd = {
            "sample_id": "vd-1",
            "lang": "zh",
            "text": "夜深了，记得早点休息。",
            "mode": "voice_design",
            "instruct": "轻声细语的温柔耳语，略带气声，语速舒缓",
        }
        self.assertEqual(qwen3_tts.validate_job(job = ok_vd), "")

        for bad_instruct in (None, "", "   ", 123):
            err = qwen3_tts.validate_job(job = {**ok_vd, "instruct": bad_instruct})
            self.assertNotEqual(err, "", msg = f"非法 instruct 未拦截：{bad_instruct!r}")

        self.assertEqual(
            qwen3_tts.validate_job(
                job = {
                    "sample_id": "bi-1",
                    "lang": "en",
                    "text": "Good evening.",
                    "mode": "builtin",
                    "builtin_name": "Ryan",
                }
            ),
            "",
        )
        self.assertNotEqual(
            qwen3_tts.validate_job(
                job = {
                    "sample_id": "bad-lang",
                    "lang": "th",
                    "text": "สวัสดี",
                    "mode": "voice_design",
                    "instruct": "soft voice",
                }
            ),
            "",
        )

    def test_max_new_tokens_for_voice_design_more_generous(self):
        text = "今晚的风很轻，别担心，慢慢闭上眼睛休息一会儿吧。"
        longest = len(text) / CHARS_PER_SECOND["zh"]
        vd_batch = [{"mode": "voice_design", "lang": "zh", "text": text}]
        bi_batch = [{"mode": "builtin", "lang": "zh", "text": text}]

        vd_limit = qwen3_tts.max_new_tokens_for(batch = vd_batch)
        bi_limit = qwen3_tts.max_new_tokens_for(batch = bi_batch)
        self.assertEqual(
            vd_limit,
            int(math.ceil(qwen3_tts.CODEC_TOKENS_PER_SECOND * (3.0 * longest + 6.0))),
        )
        self.assertEqual(
            bi_limit,
            int(math.ceil(qwen3_tts.CODEC_TOKENS_PER_SECOND * (2.0 * longest + 3.0))),
        )
        self.assertGreater(vd_limit, bi_limit)

    def test_synthesize_batch_voice_design_builtin_instruct_and_seed(self):
        vd_calls: list[dict] = []
        bi_calls: list[dict] = []

        class _FakeVDModel:
            def generate_voice_design(self, **kwargs):
                vd_calls.append(kwargs)
                return ([np.zeros(shape = 2400, dtype = np.float32) for _ in kwargs["text"]], 24000)

        class _FakeBIModel:
            def generate_custom_voice(self, **kwargs):
                bi_calls.append(kwargs)
                return ([np.zeros(shape = 2400, dtype = np.float32) for _ in kwargs["text"]], 24000)

        models = {"voice_design": _FakeVDModel(), "builtin": _FakeBIModel()}

        # 1. voice_design + 任务级 seed 覆盖 CLI seed
        vd_batch = [
            {
                "mode": "voice_design",
                "lang": "en",
                "text": "Take a deep breath and relax.",
                "instruct": "Soft breathy ASMR whisper, slow and soothing.",
                "seed": 777,
            },
            {
                "mode": "voice_design",
                "lang": "ja",
                "text": "ゆっくり休んでね。",
                "instruct": "優しいささやき声",
                "seed": 888,
            },
        ]
        with mock.patch.object(target = torch, attribute = "manual_seed") as mocked_seed:
            wavs, sr = qwen3_tts.synthesize_batch(
                models = models,
                batch = vd_batch,
                clone_prompts = {},
                seed = 12,
            )
        self.assertEqual(sr, 24000)
        self.assertEqual(len(wavs), 2)
        mocked_seed.assert_called_once_with(seed = 777)
        self.assertEqual(vd_calls[0]["text"], ["Take a deep breath and relax.", "ゆっくり休んでね。"])
        self.assertEqual(vd_calls[0]["language"], ["English", "Japanese"])
        self.assertEqual(
            vd_calls[0]["instruct"],
            ["Soft breathy ASMR whisper, slow and soothing.", "優しいささやき声"],
        )
        self.assertEqual(vd_calls[0]["max_new_tokens"], qwen3_tts.max_new_tokens_for(batch = vd_batch))

        # 2. builtin 无 instruct 时保持旧行为（不传 instruct），回落 CLI seed
        bi_plain = [
            {"mode": "builtin", "lang": "en", "text": "Hello there.", "builtin_name": "Ryan"},
        ]
        with mock.patch.object(target = torch, attribute = "manual_seed") as mocked_seed:
            qwen3_tts.synthesize_batch(
                models = models,
                batch = bi_plain,
                clone_prompts = {},
                seed = 42,
            )
        mocked_seed.assert_called_once_with(seed = 42)
        self.assertNotIn("instruct", bi_calls[0])

        # 3. builtin 批内任一条有非空 instruct 时透传完整列表（缺失条填空串）
        bi_mixed = [
            {
                "mode": "builtin",
                "lang": "zh",
                "text": "别担心。",
                "builtin_name": "Vivian",
                "instruct": "轻柔安抚",
            },
            {
                "mode": "builtin",
                "lang": "zh",
                "text": "明天见。",
                "builtin_name": "Serena",
            },
        ]
        qwen3_tts.synthesize_batch(
            models = models,
            batch = bi_mixed,
            clone_prompts = {},
            seed = None,
        )
        self.assertEqual(bi_calls[1]["instruct"], ["轻柔安抚", ""])

    def test_build_job_segments_and_main_e2e_mocked(self):
        long_job = {
            "sample_id": "para-zh-001",
            "slot_id": "slot-001",
            "source_kind": "tts_paralinguistic",
            "lang": "zh",
            "text": "夜色很安静，窗外只有微风。慢慢闭上眼睛，不用再想白天的烦心事。",
            "mode": "voice_design",
            "instruct": "轻柔的耳语声，语速极慢，带轻微气声",
            "seed": 2026,
        }
        segs = qwen3_tts.build_job_segments(job = long_job, job_index = 0)
        # voice_design 在 MAX_VOICE_DESIGN_CHARS 内整段一次合成，避免句间切换音色
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0]["text"], long_job["text"])
        self.assertEqual(segs[0]["instruct"], long_job["instruct"])
        self.assertEqual(segs[0]["seed"], 2026)
        self.assertEqual(segs[0]["part_index"], 0)

        # builtin 模式仍按句切分，且保留 instruct / seed
        bi_multi = {
            "sample_id": "bi-zh-multi",
            "lang": "zh",
            "text": "第一句话结束了。第二句话也紧接着开始。",
            "mode": "builtin",
            "builtin_name": "Vivian",
            "instruct": "温和自然",
            "seed": 123,
        }
        bi_segs = qwen3_tts.build_job_segments(job = bi_multi, job_index = 1)
        self.assertEqual(len(bi_segs), 2)
        for idx, seg in enumerate(bi_segs):
            self.assertEqual(seg["instruct"], "温和自然")
            self.assertEqual(seg["seed"], 123)
            self.assertEqual(seg["part_index"], idx)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs_path = root / "jobs.jsonl"
            out_dir = root / "out"
            jobs = [
                long_job,
                {
                    "sample_id": "bi-en-002",
                    "lang": "en",
                    "text": "Welcome back.",
                    "mode": "builtin",
                    "builtin_name": "Ryan",
                    "instruct": "warm and calm",
                    "seed": 99,
                },
                {
                    "sample_id": "bad-vd-003",
                    "lang": "en",
                    "text": "Missing instruct.",
                    "mode": "voice_design",
                    "instruct": "   ",
                },
            ]
            jobs_path.write_text(
                data = "\n".join(json.dumps(obj = j, ensure_ascii = False) for j in jobs) + "\n",
                encoding = "utf-8",
            )

            vd_batches: list[list[str]] = []
            bi_batches: list[list[str]] = []

            class _MockVD:
                def generate_voice_design(self, text, language, instruct, max_new_tokens):
                    vd_batches.append(list(text))
                    return ([np.full(shape = 24000, fill_value = 0.05, dtype = np.float32) for _ in text], 24000)

            class _MockBI:
                def generate_custom_voice(self, text, language, speaker, max_new_tokens, instruct = None):
                    bi_batches.append(list(text))
                    return ([np.full(shape = 24000, fill_value = 0.05, dtype = np.float32) for _ in text], 24000)

            fake_sf = _FakeSoundFile()
            with (
                mock.patch.object(
                    target = qwen3_tts,
                    attribute = "load_models",
                    return_value = {"voice_design": _MockVD(), "builtin": _MockBI()},
                ),
                mock.patch.object(target = qwen3_tts, attribute = "sf", new = fake_sf),
                mock.patch.object(target = torch.cuda, attribute = "is_available", return_value = False),
            ):
                qwen3_tts.main(
                    argv = [
                        "--input", str(jobs_path),
                        "--output-dir", str(out_dir),
                        "--batch-size", "4",
                        "--seed", "7",
                        "--device", "cpu",
                    ]
                )

            self.assertEqual(len(vd_batches), 1)
            self.assertEqual(len(vd_batches[0]), 1)
            self.assertEqual(len(bi_batches), 1)
            self.assertEqual(len(fake_sf.writes), 2)
            for write_rec in fake_sf.writes:
                self.assertEqual(write_rec["samplerate"], 16000)
                self.assertEqual(write_rec["format"], "FLAC")
                self.assertEqual(write_rec["ndim"], 1)

            res_rows = [
                json.loads(s = line)
                for line in (out_dir / "results.jsonl").read_text(encoding = "utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(res_rows), 3)
            by_id = {r["sample_id"]: r for r in res_rows}
            self.assertEqual(by_id["para-zh-001"]["status"], "ok")
            self.assertEqual(by_id["para-zh-001"]["tts_model"], "qwen3_tts")
            self.assertEqual(by_id["para-zh-001"]["instruct"], long_job["instruct"])
            self.assertEqual(by_id["para-zh-001"]["slot_id"], "slot-001")
            # voice_design 整段一次生成 1.0s
            self.assertAlmostEqual(by_id["para-zh-001"]["duration_s"], 1.0, places = 2)
            self.assertEqual(by_id["bi-en-002"]["status"], "ok")
            self.assertEqual(by_id["bi-en-002"]["tts_model"], "qwen3_tts")
            self.assertEqual(by_id["bad-vd-003"]["status"], "failed")
            self.assertEqual(by_id["bad-vd-003"]["tts_model"], "qwen3_tts")
            self.assertIsNotNone(by_id["bad-vd-003"]["error"])


class OmniVoiceThreeModeTest(unittest.TestCase):
    """覆盖 OmniVoice 三模式校验、分组排序切批、instruct/speed 透传与端到端写出。"""

    def test_validate_and_resolve_mode(self):
        clone_job = {
            "sample_id": "c1",
            "lang": "en",
            "text": "Hello",
            "ref_audio": "ref.wav",
            "ref_text": "Reference text",
        }
        vd_job = {
            "sample_id": "v1",
            "lang": "zh",
            "text": "晚安，好好休息。",
            "instruct": "温柔轻声耳语",
            "speed": 0.72,
        }
        auto_job = {"sample_id": "a1", "lang": "ar", "text": "مرحبا"}

        self.assertEqual(omnivoice.validate_job(job = clone_job), "")
        self.assertEqual(omnivoice.resolve_job_mode(job = clone_job), "clone")
        self.assertEqual(omnivoice.validate_job(job = vd_job), "")
        self.assertEqual(omnivoice.resolve_job_mode(job = vd_job), "voice_design")
        self.assertEqual(omnivoice.validate_job(job = auto_job), "")
        self.assertEqual(omnivoice.resolve_job_mode(job = auto_job), "auto")

        # ref_audio 与非空 instruct 互斥
        both_err = omnivoice.validate_job(
            job = {**clone_job, "instruct": "soft voice"},
        )
        self.assertIn("互斥", both_err)

        # speed <= 0 / NaN / bool 均判失败
        for bad_speed in (0, 0.0, -0.5, float("nan"), float("inf"), False, "fast"):
            err = omnivoice.validate_job(job = {**vd_job, "speed": bad_speed})
            self.assertNotEqual(err, "", msg = f"非法 speed 未拦截：{bad_speed!r}")

    def test_build_mode_batches_never_mixes_modes(self):
        jobs = [
            {"sample_id": "a1", "lang": "en", "text": "Longer auto utterance here."},
            {"sample_id": "v1", "lang": "en", "text": "Whisper softly.", "instruct": "soft whisper", "speed": 0.72},
            {"sample_id": "c1", "lang": "en", "text": "Clone one.", "ref_audio": "r.wav", "ref_text": "ref"},
            {"sample_id": "v2", "lang": "en", "text": "A bit longer whispered sentence.", "instruct": "calm tone"},
            {"sample_id": "a2", "lang": "en", "text": "Short."},
            {"sample_id": "c2", "lang": "en", "text": "Clone two longer text.", "ref_audio": "r.wav", "ref_text": "ref"},
            {"sample_id": "v3", "lang": "en", "text": "Hi.", "instruct": "gentle"},
        ]
        batches = omnivoice.build_mode_batches(jobs = jobs, batch_size = 2)
        for batch in batches:
            modes = {omnivoice.resolve_job_mode(job = j) for j in batch}
            self.assertEqual(len(modes), 1, msg = f"同一批混入多个模式：{batch}")
            self.assertLessEqual(len(batch), 2)
        # 校验组顺序：clone -> voice_design -> auto，且每组内按估算时长升序
        batch_modes = [omnivoice.resolve_job_mode(job = b[0]) for b in batches]
        self.assertEqual(batch_modes, ["clone", "voice_design", "voice_design", "auto"])
        vd_ids = [j["sample_id"] for b in batches if omnivoice.resolve_job_mode(job = b[0]) == "voice_design" for j in b]
        self.assertEqual(vd_ids, ["v3", "v1", "v2"])

    def test_synthesize_batch_forwards_instruct_speed_and_preserves_legacy_kwargs(self):
        calls: list[dict] = []

        class _FakeOmni:
            def generate(self, **kwargs):
                calls.append(kwargs)
                return [np.zeros(shape = 2400, dtype = np.float32) for _ in kwargs["text"]]

        model = _FakeOmni()

        # 1. voice_design + 部分带 speed -> 透传 instruct 与 list[Optional[float]] speed
        omnivoice.synthesize_batch(
            model = model,
            batch = [
                {"sample_id": "v1", "lang": "zh", "text": "轻轻说", "instruct": "温柔耳语", "speed": 0.72},
                {"sample_id": "v2", "lang": "ar", "text": "مرحبا", "instruct": "calm gentle voice"},
            ],
            prompts = {},
            num_step = 32,
            seed = 11,
        )
        self.assertEqual(calls[0]["language"], ["zh", "arb"])
        self.assertEqual(calls[0]["instruct"], ["温柔耳语", "calm gentle voice"])
        self.assertEqual(calls[0]["speed"], [0.72, None])
        self.assertFalse(calls[0]["normalize_text"])
        self.assertNotIn("voice_clone_prompt", calls[0])

        # 2. auto 无 instruct/speed -> 严禁传入 instruct、speed、voice_clone_prompt
        omnivoice.synthesize_batch(
            model = model,
            batch = [{"sample_id": "a1", "lang": "en", "text": "Plain question."}],
            prompts = {},
            num_step = 32,
            seed = 12,
        )
        self.assertEqual(set(calls[1].keys()), {"text", "language", "num_step", "normalize_text"})

        # 3. clone 无 speed -> 只传 voice_clone_prompt
        omnivoice.synthesize_batch(
            model = model,
            batch = [{"sample_id": "c1", "lang": "en", "text": "Cloned.", "ref_audio": "r.wav", "ref_text": "r"}],
            prompts = {("r.wav", "r"): "PROMPT_OBJ"},
            num_step = 32,
            seed = 13,
        )
        self.assertEqual(calls[2]["voice_clone_prompt"], ["PROMPT_OBJ"])
        self.assertNotIn("instruct", calls[2])
        self.assertNotIn("speed", calls[2])

        # 4. 强行混入不同模式直接报 ValueError
        with self.assertRaises(ValueError):
            omnivoice.synthesize_batch(
                model = model,
                batch = [
                    {"sample_id": "a1", "lang": "en", "text": "Auto."},
                    {"sample_id": "v1", "lang": "en", "text": "VD.", "instruct": "soft"},
                ],
                prompts = {},
                num_step = 32,
                seed = 0,
            )

    def test_omnivoice_main_e2e_three_modes_and_validation_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs_path = root / "omni_jobs.jsonl"
            out_dir = root / "omni_out"
            jobs = [
                {
                    "sample_id": "c1",
                    "lang": "en",
                    "text": "Clone test.",
                    "ref_audio": "ref.wav",
                    "ref_text": "hello",
                    "seed": 101,
                },
                {
                    "sample_id": "v1",
                    "lang": "zh",
                    "text": "别急，慢慢来。",
                    "instruct": "温柔轻柔耳语",
                    "speed": 0.82,
                    "seed": 102,
                },
                {
                    "sample_id": "a1",
                    "lang": "en",
                    "text": "Standard auto prompt.",
                    "seed": 103,
                },
                {
                    "sample_id": "bad-both",
                    "lang": "en",
                    "text": "Conflict.",
                    "ref_audio": "ref.wav",
                    "ref_text": "hello",
                    "instruct": "whisper",
                },
                {
                    "sample_id": "bad-speed",
                    "lang": "en",
                    "text": "Bad speed.",
                    "instruct": "whisper",
                    "speed": -0.2,
                },
            ]
            jobs_path.write_text(
                data = "\n".join(json.dumps(obj = j, ensure_ascii = False) for j in jobs) + "\n",
                encoding = "utf-8",
            )

            gen_calls: list[dict] = []

            class _FakeOmniVoiceModel:
                sampling_rate = 24000

                @classmethod
                def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs):
                    return cls()

                def create_voice_clone_prompt(self, ref_audio: str, ref_text: str):
                    return f"prompt:{ref_audio}:{ref_text}"

                def generate(self, **kwargs):
                    gen_calls.append(kwargs)
                    return [np.full(shape = 24000, fill_value = 0.05, dtype = np.float32) for _ in kwargs["text"]]

            fake_pkg = SimpleNamespace(OmniVoice = _FakeOmniVoiceModel)
            fake_sf = _FakeSoundFile()
            with (
                mock.patch.dict(in_dict = sys.modules, values = {"omnivoice": fake_pkg}),
                mock.patch.object(target = omnivoice, attribute = "sf", new = fake_sf),
                mock.patch.object(target = torch.cuda, attribute = "is_available", return_value = False),
            ):
                omnivoice.main(
                    argv = [
                        "--input", str(jobs_path),
                        "--output-dir", str(out_dir),
                        "--batch-size", "8",
                        "--num-step", "32",
                        "--device", "cpu",
                    ]
                )

            # 三种模式必须拆成三次互不混杂的 model.generate 调用
            self.assertEqual(len(gen_calls), 3)
            self.assertIn("voice_clone_prompt", gen_calls[0])
            self.assertNotIn("instruct", gen_calls[0])
            self.assertEqual(gen_calls[1]["instruct"], ["温柔轻柔耳语"])
            self.assertEqual(gen_calls[1]["speed"], [0.82])
            self.assertNotIn("voice_clone_prompt", gen_calls[1])
            self.assertNotIn("instruct", gen_calls[2])
            self.assertNotIn("speed", gen_calls[2])
            self.assertNotIn("voice_clone_prompt", gen_calls[2])

            res_rows = [
                json.loads(s = line)
                for line in (out_dir / "results.jsonl").read_text(encoding = "utf-8").splitlines()
                if line.strip()
            ]
            by_id = {r["sample_id"]: r for r in res_rows}
            self.assertEqual(by_id["c1"]["status"], "ok")
            self.assertEqual(by_id["c1"]["mode"], "clone")
            self.assertEqual(by_id["v1"]["status"], "ok")
            self.assertEqual(by_id["v1"]["mode"], "voice_design")
            self.assertEqual(by_id["a1"]["status"], "ok")
            self.assertEqual(by_id["a1"]["mode"], "auto")
            self.assertEqual(by_id["bad-both"]["status"], "failed")
            self.assertIn("互斥", by_id["bad-both"]["error"])
            self.assertEqual(by_id["bad-speed"]["status"], "failed")
            self.assertIn("speed", by_id["bad-speed"]["error"])


if __name__ == "__main__":
    unittest.main()
