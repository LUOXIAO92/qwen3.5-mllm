"""v2c 数据清洗新增组件的单元测试（CPU）。"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from pipeline.asr import (
    audio_io,
    cohere_transcribe,
    gigaam,
    jais_asr,
    nemotron_farsi,
    parakeet_v3,
    typhoon,
)
from pipeline.realspeech.audio_lid import judge_audio_lang
from pipeline.realspeech.join_short import coalesce_items, join_transcripts
from pipeline.realspeech.post_adopt_filter import (
    check_adopted_text,
    is_repetitive_hallucination,
)
from pipeline.realspeech.sources import SOURCES, aishell3, jsut, magicdata_ramc, yodas2
from pipeline.realspeech.materialize import write_group
from pipeline.realspeech.v2c_local_stage import stage_worldspeech_dual
from pipeline.realspeech.video75_extract import is_video_blocked


class FakeIdentifier:
    def __init__(self, mapping: dict[str, tuple[str, float]]):
        self.mapping = mapping

    def predict(self, text: str) -> tuple[str, float]:
        for key, val in self.mapping.items():
            if key in text:
                return val
        return ("eng_Latn", 0.99)


class TestV2cTools(unittest.TestCase):
    def test_asr_wrappers_offset_slicing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            flac = Path(tmp) / "tone.flac"
            sr = 16000
            # 前 1 秒全 0.1，第 1–2.5 秒全 0.5，第 2.5–4 秒全 -0.3
            wave = np.concatenate([
                np.full(shape = sr, fill_value = 0.1, dtype = np.float32),
                np.full(shape = int(1.5 * sr), fill_value = 0.5, dtype = np.float32),
                np.full(shape = int(1.5 * sr), fill_value = -0.3, dtype = np.float32),
            ])
            sf.write(file = str(flac), data = wave, samplerate = sr, format = "FLAC", subtype = "PCM_16")

            for loader, as_str in [
                (audio_io.load_audio, False),
                (cohere_transcribe.load_audio, False),
                (parakeet_v3.load_audio, False),
                (nemotron_farsi.load_audio, False),
                (gigaam.load_audio, True),
                (typhoon.load_audio, True),
                (jais_asr.load_audio, True),
            ]:
                sliced = loader(
                    path = str(flac) if as_str else flac,
                    offset_s = 1.0,
                    duration_s = 1.5,
                )
                self.assertEqual(len(sliced), int(1.5 * sr))
                self.assertAlmostEqual(float(np.mean(sliced)), 0.5, places = 2)

    def test_audio_lid_judgment(self) -> None:
        ok_fa, reason_fa, _, _, _ = judge_audio_lang(
            expected_lang = "fa",
            lang_probs = {"fa": 0.91, "en": 0.05, "ar": 0.04},
        )
        self.assertTrue(ok_fa)
        self.assertEqual(reason_fa, "")

        # YODAS2 fa000 中混入英语录音：声学 LID 直接拦截，防止波斯语单语 ASR 音译成波斯字母
        bad_fa, reason_bad_fa, _, _, _ = judge_audio_lang(
            expected_lang = "fa",
            lang_probs = {"en": 0.88, "fa": 0.07, "ar": 0.05},
        )
        self.assertFalse(bad_fa)
        self.assertTrue(reason_bad_fa.startswith("audio_lid:en:"))

        # 粤语录音混入普通话 zh 时拦截
        bad_zh, reason_bad_zh, _, _, _ = judge_audio_lang(
            expected_lang = "zh",
            lang_probs = {"yue": 0.82, "zh": 0.15, "en": 0.03},
        )
        self.assertFalse(bad_zh)
        self.assertTrue(reason_bad_zh.startswith("audio_lid:yue:"))

        # 马来语：拒绝英语和强印尼语，接受标准马来语
        ok_ms, _, _, _, _ = judge_audio_lang(
            expected_lang = "ms",
            lang_probs = {"ms": 0.72, "id": 0.20, "en": 0.08},
        )
        self.assertTrue(ok_ms)
        bad_ms_id, _, _, _, _ = judge_audio_lang(
            expected_lang = "ms",
            lang_probs = {"id": 0.90, "ms": 0.06, "en": 0.04},
        )
        self.assertFalse(bad_ms_id)

    def test_post_adopt_filter(self) -> None:
        lid = FakeIdentifier(mapping = {
            "Dewan Rakyat": ("zsm_Latn", 0.92),
            "karena pemerintah indonesia": ("ind_Latn", 0.96),
            "hari ini kita": ("ind_Latn", 0.80),
        })
        exclusion = {"en": {"fleursexactmatch"}}

        self.assertTrue(is_repetitive_hallucination(text = "موسيقى موسيقى موسيقى", lang = "ar"))
        self.assertTrue(is_repetitive_hallucination(text = "la la la la la la la la", lang = "es"))
        self.assertFalse(is_repetitive_hallucination(text = "This is a clean natural speech segment.", lang = "en"))

        self.assertEqual(
            check_adopted_text(text = "Thank you [Music] everyone", lang = "en", identifier = lid, exclusion = exclusion),
            "noise_or_watermark",
        )
        self.assertEqual(
            check_adopted_text(
                text = "karena pemerintah indonesia sudah mengumumkan kebijakan baru",
                lang = "ms",
                identifier = lid,
                exclusion = exclusion,
            ),
            "ms_indonesian_lexical",
        )
        self.assertEqual(
            check_adopted_text(
                text = "hari ini kita akan membincangkan perkara tersebut dengan teliti",
                lang = "ms",
                identifier = lid,
                exclusion = exclusion,
            ),
            "",
        )
        self.assertEqual(
            check_adopted_text(
                text = "Ahli Dewan Rakyat telah meluluskan rang undang-undang ini.",
                lang = "ms",
                identifier = lid,
                exclusion = exclusion,
            ),
            "",
        )

    def test_coalesce_short_utterances(self) -> None:
        items = [
            {
                "uid": f"u{i}",
                "sample_id": f"real-pho-vi-u{i}",
                "lang": "vi",
                "transcript": f"câu thứ {i}.",
                "speaker": "spk1",
                "duration_s": 4.2,
                "source": "PhoAudiobook",
                "source_license": "no-redist",
                "source_ref": f"p0:{i}",
                "audio": {"kind": "parquet", "path": "/tmp/a.parquet", "row": i},
                "extra": {},
            }
            for i in range(4)
        ]
        merged = coalesce_items(items = items, target_min_s = 10.0, target_max_s = 20.0, pause_s = 0.2)
        # 前 3 条 4.2*3 + 0.4 = 13.0s 合成一条，第 4 条单独保留
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0]["audio"]["kind"], "joined")
        self.assertEqual(len(merged[0]["audio"]["items"]), 3)
        self.assertAlmostEqual(merged[0]["duration_s"], 13.0, places = 2)
        self.assertEqual(join_transcripts(texts = ["你好", "世界。"], lang = "zh"), "你好，世界。")

    def test_video_blocklist_matching(self) -> None:
        blocked = {"5OTUDZMY48s", "dumiVJ8DmHI_86.567_90.000"}
        self.assertTrue(is_video_blocked(
            row = {"clip_id": "abc", "video_path": "vi/5OTUDZMY48s.mp4"},
            blocked = blocked,
        ))
        self.assertTrue(is_video_blocked(
            row = {"clip_id": "x", "audio_path": "clips/ko/dumiVJ8DmHI_86.567_90.000.audio.mp4"},
            blocked = blocked,
        ))
        self.assertFalse(is_video_blocked(
            row = {"clip_id": "clean_id_999", "video_path": "vi/clean_id_999.mp4"},
            blocked = blocked,
        ))

    def test_v2c_sources_registered_and_ramc_aishell_jsut(self) -> None:
        expected = {
            "vimd", "viet_bud500", "vietmed", "vivos", "neyshekar", "manatts_fa",
            "sada22", "voxpopuli", "zeroth_korean", "porjai_th", "fsc_fil",
            "tsc_tr", "yodas2", "jsut", "aishell3", "magicdata_ramc", "malaya_stt",
        }
        self.assertTrue(expected.issubset(set(SOURCES)))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # AISHELL-3: 去掉拼音保留汉字
            spk_dir = root / "aishell" / "wav" / "SSB0005"
            spk_dir.mkdir(parents = True)
            (spk_dir / "SSB00050001.wav").write_bytes(data = b"RIFF")
            (root / "aishell" / "content.txt").write_text(
                data = "SSB00050001.wav\t广 guang3 州 zhou1 大 da4 学 xue2\n",
                encoding = "utf-8",
            )
            rows = list(aishell3(paths = [root / "aishell"], lang = "zh"))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["transcript"], "广州大学")

            # JSUT: 子集 transcript_utf8.txt
            jsut_wav = root / "jsut" / "basic5000" / "wav"
            jsut_wav.mkdir(parents = True)
            (jsut_wav / "BASIC5000_0001.wav").write_bytes(data = b"RIFF")
            (root / "jsut" / "basic5000" / "transcript_utf8.txt").write_text(
                data = "BASIC5000_0001:水をマレーシアから買わなくてはならないのです。\n",
                encoding = "utf-8",
            )
            jrows = list(jsut(paths = [root / "jsut"], lang = "ja"))
            self.assertEqual(len(jrows), 1)
            self.assertIn("マレーシア", jrows[0]["transcript"])

            # MagicData-RAMC: 跳过重叠与 [*] 噪声，合并相邻同说话人短句
            ramc_dir = root / "ramc"
            ramc_dir.mkdir()
            (ramc_dir / "CTS-CN-F2F-2019-11-15-001.wav").write_bytes(data = b"RIFF")
            (ramc_dir / "CTS-CN-F2F-2019-11-15-001.txt").write_text(
                data = (
                    "[1.00,4.00]\tG0001\tM\t今天天气真不错\n"
                    "[4.30,8.50]\tG0001\tM\t我们下午去公园走走吧\n"
                    "[9.00,12.00]\tG0002\tF\t好的呀[*]\n"
                    "[13.00,17.00]\tG0001\tM\t那两点出发\n"
                    "[14.00,16.50]\tG0002\tF\t好我现在准备\n"
                ),
                encoding = "utf-8",
            )
            rrows = list(magicdata_ramc(paths = [ramc_dir], lang = "zh"))
            self.assertEqual(len(rrows), 1)
            self.assertEqual(rrows[0]["transcript"], "今天天气真不错，我们下午去公园走走吧")
            self.assertAlmostEqual(rrows[0]["duration_s"], 7.5, places = 2)

            # YODAS2: ./<audio_id>.wav 整段视频音轨 + text/00000000.json 起止厘秒切片与相邻合并
            import io
            import tarfile

            y_audio_dir = root / "yodas" / "audio"
            y_text_dir = root / "yodas" / "text"
            y_audio_dir.mkdir(parents = True)
            y_text_dir.mkdir(parents = True)
            sr = 16000
            full_wav = np.concatenate([
                np.full(shape = 2 * sr, fill_value = 0.05, dtype = np.float32),
                np.full(shape = 4 * sr, fill_value = 0.35, dtype = np.float32),
                np.full(shape = 4 * sr, fill_value = -0.25, dtype = np.float32),
            ])
            wav_buf = io.BytesIO()
            sf.write(file = wav_buf, data = full_wav, samplerate = sr, format = "WAV", subtype = "PCM_16")
            wav_bytes = wav_buf.getvalue()
            tar_gz = y_audio_dir / "00000000.tar.gz"
            with tarfile.open(name = tar_gz, mode = "w:gz") as tf:
                ti = tarfile.TarInfo(name = "./TESTVID1234.wav")
                ti.size = len(wav_bytes)
                tf.addfile(tarinfo = ti, fileobj = io.BytesIO(wav_bytes))
            (y_text_dir / "00000000.json").write_text(
                data = json.dumps([{
                    "audio_id": "TESTVID1234",
                    "text": {
                        "TESTVID1234-00000-00000000-00000180": "Music playing..",
                        "TESTVID1234-00001-00000200-00000550": "Hari ini kita berbincang",
                        "TESTVID1234-00002-00000580-00000950": "mengenai teknologi baharu di Malaysia.",
                    },
                }]),
                encoding = "utf-8",
            )
            yrows = list(yodas2(paths = [tar_gz], lang = "ms"))
            self.assertEqual(len(yrows), 1)
            self.assertAlmostEqual(yrows[0]["duration_s"], 7.5, places = 2)
            yrows[0]["sample_id"] = "real-yodas2-ms-test0"
            out_aud = root / "yodas_out"
            out_aud.mkdir()
            res = write_group(job = ("tar", str(tar_gz), yrows, str(out_aud), 0.0))
            self.assertIsNone(res[0][2])
            self.assertEqual(len(res[0][1]), 1)
            self.assertAlmostEqual(res[0][1][0][1], 7.5, places = 1)

    def test_stage_worldspeech_dual_exclude_dirs(self) -> None:
        import io
        import tarfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            batch_dir = root / "batch"
            batch_dir.mkdir()
            tasks = [
                {"sample_id": f"ws-ko-{i}", "lang": "ko", "text": f"원문 {i}", "original": f"원문 {i}"}
                for i in range(3)
            ]
            synths = [
                {"sample_id": f"ws-ko-{i}", "audio_path": f"audio/ko_{i}.flac", "duration_s": 10.0, "status": "ok"}
                for i in range(3)
            ]
            prims = [
                {"sample_id": f"ws-ko-{i}", "lang": "ko", "asr_model": "qwen3", "hypothesis": f"전사 {i}"}
                for i in range(3)
            ]
            (batch_dir / "tasks.jsonl").write_text(
                data = "\n".join(json.dumps(r, ensure_ascii = False) for r in tasks) + "\n",
                encoding = "utf-8",
            )
            (batch_dir / "synth_results.jsonl").write_text(
                data = "\n".join(json.dumps(r, ensure_ascii = False) for r in synths) + "\n",
                encoding = "utf-8",
            )
            (batch_dir / "asr_primary.jsonl").write_text(
                data = "\n".join(json.dumps(r, ensure_ascii = False) for r in prims) + "\n",
                encoding = "utf-8",
            )
            tar_path = root / "surplus.tar"
            with tarfile.open(name = tar_path, mode = "w") as tf:
                for i in range(3):
                    data = f"flac-{i}".encode()
                    ti = tarfile.TarInfo(name = f"audio/ko_{i}.flac")
                    ti.size = len(data)
                    tf.addfile(tarinfo = ti, fileobj = io.BytesIO(data))

            out1 = root / "out1"
            r1 = stage_worldspeech_dual(
                batch_dir = batch_dir,
                surplus_tar = tar_path,
                out_dir = out1,
                max_hours = 15.0 / 3600.0,
            )
            self.assertEqual(r1["samples"], 2)

            out2 = root / "out2"
            r2 = stage_worldspeech_dual(
                batch_dir = batch_dir,
                surplus_tar = tar_path,
                out_dir = out2,
                max_hours = 1.0,
                exclude_dirs = [out1],
            )
            self.assertEqual(r2["samples"], 1)
            ids1 = {json.loads(l)["sample_id"] for l in (out1 / "tasks.jsonl").read_text().splitlines() if l}
            ids2 = {json.loads(l)["sample_id"] for l in (out2 / "tasks.jsonl").read_text().splitlines() if l}
            self.assertEqual(ids1 & ids2, set())
            self.assertEqual(ids2, {"ws-ko-2"})


if __name__ == "__main__":
    unittest.main()
