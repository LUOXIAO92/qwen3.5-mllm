"""纯 CPU 单元测试：0.1s processor 因果包络时间戳量化、标点回贴、5A/5B 选窗与子窗偏移打轴。"""

from __future__ import annotations

import unittest

import numpy as np

from pipeline.asr import causal_timestamps, qwen3_aligner


class CausalTimestampsTest(unittest.TestCase):
    """验证与融合模型 processor 完全一致的时间网格与 5A/5B 分段逻辑。"""

    def test_audio_token_grid_and_origin_shift(self):
        # 1.0 秒（16,000 samples -> 100 帧）应产生 13 个 token，0.00..0.96
        grid_1s = causal_timestamps.audio_token_grid(num_samples = 16000, origin_shift_s = 0.0)
        self.assertEqual(len(grid_1s), 13)
        self.assertAlmostEqual(grid_1s[0]["tau"], 0.0, places = 6)
        self.assertAlmostEqual(grid_1s[-1]["tau"], 0.96, places = 6)
        self.assertEqual(grid_1s[-1]["bucket"], 1.0)

        # 2.08 秒（208 帧 = 100 + 100 + 8）应产生 13 + 13 + 1 = 27 个 token
        grid_tail = causal_timestamps.audio_token_grid(num_samples = 208 * 160, origin_shift_s = 0.0)
        self.assertEqual(len(grid_tail), 27)

        # origin_shift_s 从 video_meta["audio_start_seconds"] 提取并平移桶时间
        shift = causal_timestamps.extract_origin_shift_s(video_meta = {"audio_start_seconds": 0.4})
        self.assertAlmostEqual(shift, 0.4, places = 6)
        grid_shift = causal_timestamps.audio_token_grid(num_samples = 16000, origin_shift_s = shift)
        self.assertAlmostEqual(grid_shift[0]["tau"], 0.4, places = 6)
        self.assertEqual(grid_shift[0]["bucket"], 0.4)

    def test_causal_envelope_adds_0_1_upper_bound(self):
        # e = 1.60 落在 chunk=1, k=7 (tau=1.56, bucket=1.6) 上，半开上界必须为 1.7
        tokens = [{"word": "alpha", "start": 1.52, "end": 1.60}]
        mapped = causal_timestamps.map_words_to_causal_buckets(
            tokens = tokens,
            num_samples = 3 * 16000,
            origin_shift_s = 0.0,
        )
        self.assertEqual(mapped[0]["causal_start"], 1.5)
        self.assertEqual(mapped[0]["causal_end"], 1.7)

    def test_reattach_punctuation_and_silence_midpoint(self):
        raw_en = "Hello, world! How are you today?"
        toks_en = [
            {"word": "Hello", "start": 0.1, "end": 0.5},
            {"word": "world", "start": 0.6, "end": 1.0},
            {"word": "How", "start": 2.2, "end": 2.5},
            {"word": "are", "start": 2.6, "end": 2.8},
            {"word": "you", "start": 2.9, "end": 3.1},
            {"word": "today", "start": 3.2, "end": 3.6},
        ]
        reattached = causal_timestamps.reattach_punctuation(tokens = toks_en, raw_text = raw_en, lang = "en")
        self.assertTrue(reattached[1]["has_sentence_end"])
        self.assertEqual(reattached[0]["punct_after"], ",")
        self.assertEqual(reattached[1]["punct_after"], "!")
        self.assertEqual(
            causal_timestamps.segment_text_from_tokens(tokens = reattached, first = 0, last = 1, raw_text = raw_en, lang = "en"),
            "Hello, world!",
        )

        # 验证中文标点回贴
        raw_zh = "今天天气很好，适合散步。"
        toks_zh = [{"word": ch, "start": 0.2 * i, "end": 0.2 * i + 0.15} for i, ch in enumerate("今天天气很好适合散步")]
        zh_ret = causal_timestamps.reattach_punctuation(tokens = toks_zh, raw_text = raw_zh, lang = "zh")
        self.assertEqual(zh_ret[5]["punct_after"], "，")
        self.assertTrue(zh_ret[9]["has_sentence_end"])

    def test_build_5a_clauses_and_makesense_compatibility(self):
        raw_text = (
            "First, calibrate the pressure sensor carefully. "
            "Second, record the baseline voltage across the resistor. "
            "Third, increase the current until the relay trips. "
            "Finally, verify that every reading stays within tolerance."
        )
        words = [
            ("First", 0.2, 0.8), ("calibrate", 0.9, 1.5), ("the", 1.6, 1.8), ("pressure", 1.9, 2.5),
            ("sensor", 2.6, 3.1), ("carefully", 3.2, 3.8),
            ("Second", 4.6, 5.2), ("record", 5.3, 5.8), ("the", 5.9, 6.1), ("baseline", 6.2, 6.8),
            ("voltage", 6.9, 7.5), ("across", 7.6, 8.0), ("the", 8.1, 8.3), ("resistor", 8.4, 9.0),
            ("Third", 9.8, 10.3), ("increase", 10.4, 11.0), ("the", 11.1, 11.3), ("current", 11.4, 11.9),
            ("until", 12.0, 12.4), ("the", 12.5, 12.7), ("relay", 12.8, 13.3), ("trips", 13.4, 13.9),
            ("Finally", 14.7, 15.2), ("verify", 15.3, 15.8), ("that", 15.9, 16.2), ("every", 16.3, 16.7),
            ("reading", 16.8, 17.3), ("stays", 17.4, 17.8), ("within", 17.9, 18.3), ("tolerance", 18.4, 19.0),
        ]
        toks = [{"word": w, "start": s, "end": e} for w, s, e in words]
        res = causal_timestamps.build_5a_clauses_and_window(
            tokens = toks,
            total_dur = 20.0,
            lang = "en",
            num_samples = 20 * 16000,
            raw_text = raw_text,
            key = "unit-5a",
        )
        self.assertGreaterEqual(len(res["segments"]), 3)
        self.assertEqual(res["verdict_selfcheck"]["outcome"], "ok")
        self.assertLess(res["tx"], res["ty"])
        self.assertGreater(res["tx"], 0.0)
        self.assertTrue(2.5 <= (res["ty"] - res["tx"]) <= 18.0)
        self.assertIn("1. [0.0,", res["table_text"])

    def test_build_5b_sentences_and_cross_boundary_envelope(self):
        # 构造总长 135s 的 5 句测试数据，确保 60~100s 附近有跨边界句子
        sentences_spec = [
            (0.4, 24.0, "Intro sentence covers early history of coastal lighthouses in northern Europe."),
            (25.0, 50.0, "Second sentence explains how Fresnel lenses concentrated lamp beams across foggy straits."),
            (51.4, 78.0, "Third sentence begins before minute one and describes automated solar beacon retrofits during winter storms."),
            (79.2, 105.0, "Fourth sentence outlines radio telemetry checks run by harbor engineers each month."),
            (106.0, 132.0, "Fifth sentence wraps up after minute two by comparing maintenance costs across remote island stations."),
        ]
        toks = []
        raw_parts = []
        for s_t, e_t, sent in sentences_spec:
            raw_parts.append(sent)
            w_list = [w.strip(".,?!") for w in sent.split()]
            step = (e_t - s_t) / len(w_list)
            for idx, w in enumerate(w_list):
                toks.append({
                    "word": w,
                    "start": round(number = s_t + idx * step, ndigits = 3),
                    "end": round(number = s_t + (idx + 0.85) * step, ndigits = 3),
                })
        raw_text = " ".join(raw_parts)
        res = causal_timestamps.build_5b_sentences_and_query(
            tokens = toks,
            total_dur = 135.0,
            lang = "en",
            num_samples = 135 * 16000,
            raw_text = raw_text,
            key = "unit-5b",
        )
        self.assertEqual(len(res["sentences"]), 5)
        self.assertLessEqual(res["t_a"], res["query_start"])
        self.assertGreaterEqual(res["t_b"], res["query_end"])
        self.assertGreaterEqual(max(res["left_cross_s"], res["right_cross_s"]), 2.0)

        # 单句无句末标点且超过 28s 时应在逗号+停顿处二次切分
        long_raw = (
            "First clause runs steadily for twenty seconds without any period, "
            "and second clause continues for twenty more seconds without ending punctuation"
        )
        w_long = [w.strip(",") for w in long_raw.split()]
        long_toks = [
            {
                "word": w,
                "start": round(number = idx * 2.1 + (0.6 if idx >= 10 else 0.0), ndigits = 3),
                "end": round(number = idx * 2.1 + 1.5 + (0.6 if idx >= 10 else 0.0), ndigits = 3),
            }
            for idx, w in enumerate(w_long)
        ]
        long_re = causal_timestamps.reattach_punctuation(tokens = long_toks, raw_text = long_raw, lang = "en")
        long_mapped = causal_timestamps.map_words_to_causal_buckets(tokens = long_re, num_samples = 50 * 16000)
        long_spans = causal_timestamps._split_sentences_5b(tokens = long_mapped)
        self.assertGreaterEqual(len(long_spans), 2)

        # 验证 5B 外扩对齐到真正句末标点边界，不停在超长无句号段落的内部逗号切分点
        alpha_words = ["Alpha0"] + [f"alpha{i}" for i in range(1, 14)]
        env_raw = (
            "Opening context ends cleanly here. "
            + " ".join(alpha_words)
            + ", "
            + " ".join(f"beta{i}" for i in range(14))
            + ". Closing sentence wraps up."
        )
        # 构造 4 段：0..25s（真句），26..65s（逗号前半段，39s > 28s 会触发逗号切分），66..100s（逗号后半段），101..130s（末句）
        t_open = [{"word": w.strip(".,"), "start": 1.0 + i * 4.5, "end": 3.0 + i * 4.5} for i, w in enumerate(["Opening", "context", "ends", "cleanly", "here"])]
        t_alpha = [{"word": w, "start": 26.0 + i * 2.5, "end": 27.5 + i * 2.5} for i, w in enumerate(alpha_words)]
        t_beta = [{"word": f"beta{i}", "start": 66.0 + i * 2.4, "end": 67.5 + i * 2.4} for i in range(14)]
        t_close = [{"word": w.strip("."), "start": 102.0 + i * 5.0, "end": 104.0 + i * 5.0} for i, w in enumerate(["Closing", "sentence", "wraps", "up"])]
        env_res = causal_timestamps.build_5b_sentences_and_query(
            tokens = t_open + t_alpha + t_beta + t_close,
            total_dur = 130.0,
            lang = "en",
            num_samples = 130 * 16000,
            raw_text = env_raw,
            key = "unit-5b-comma-expand",
        )
        # 确保无论选中哪个提问窗口，envelope_text 都完整起始于大写句首且终止于句号（不从 beta0 逗号后开始）
        self.assertFalse(env_res["envelope_text"].startswith("beta"))
        self.assertTrue(env_res["envelope_text"][0].isupper())
        self.assertTrue(env_res["envelope_text"].endswith("."))

    def test_minimal_causal_units_and_5a_arbitrary_word(self):
        # 相邻词 0.1s 桶不重叠时各自独立成行（即使 gap == 0.000s 也不合并），有停顿时保留时间跳变
        raw_text = "Alpha bravo charlie, delta echo foxtrot."
        toks = [
            {"word": "Alpha", "start": 0.10, "end": 0.30},
            {"word": "bravo", "start": 0.28, "end": 0.55},   # 碰撞重叠 (0.28 落在 0.2 桶 < 0.3) -> 与 Alpha 合并成 [0.1, 0.6)
            {"word": "charlie", "start": 0.64, "end": 0.90}, # 与 0.6 不重叠 (hat_s=0.6 == hat_e=0.6) -> 独立 [0.6, 1.0)
            {"word": "delta", "start": 1.00, "end": 1.25},   # gap=0.10s, hat_s=1.0 == 1.0 -> 独立 [1.0, 1.3)
            {"word": "echo", "start": 3.00, "end": 3.20},    # 长停顿跳变 -> [3.0, 3.3)
            {"word": "foxtrot", "start": 4.20, "end": 4.30}, # 长停顿跳变 -> [4.2, 4.4)
        ]
        re = causal_timestamps.reattach_punctuation(tokens = toks, raw_text = raw_text, lang = "en")
        mapped = causal_timestamps.map_words_to_causal_buckets(tokens = re, num_samples = 6 * 16000)
        units = causal_timestamps.build_minimal_causal_units(
            mapped_tokens = mapped,
            total_dur = 6.0,
            raw_text = raw_text,
            lang = "en",
        )
        self.assertEqual(len(units), 5)
        self.assertEqual(units[0]["t0"], 0.0)
        self.assertEqual(units[0]["t1"], 0.6)
        self.assertEqual(units[0]["text"], "Alpha bravo")
        self.assertEqual(units[1]["text"], "charlie,")
        self.assertEqual(units[3]["t0"], 3.0)
        self.assertEqual(units[4]["t0"], 4.2)
        self.assertGreater(units[4]["t0"], units[3]["t1"])

        # 5A arbitrary_word 模式：能在无停顿连续语流内部选出任意词窗口（至少一端不落子句边界）且通过 makesense_ts
        long_raw = (
            "First alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo. "
            "Second lima mike november oscar papa quebec romeo sierra tango uniform victor."
        )
        words = [w.strip(".") for w in long_raw.split()]
        cont_toks = []
        for idx, w in enumerate(words):
            pause = 0.4 if idx >= 12 else 0.0
            s = round(number = 0.2 + idx * 0.50 + pause, ndigits = 3)
            e = round(number = s + 0.44, ndigits = 3)
            cont_toks.append({"word": w, "start": s, "end": e})
        res_arb = causal_timestamps.build_5a_clauses_and_window(
            tokens = cont_toks,
            total_dur = 14.0,
            lang = "en",
            num_samples = 14 * 16000,
            raw_text = long_raw,
            key = "unit-5a-arb",
            split_mode = "arbitrary_word",
        )
        self.assertEqual(res_arb["split_mode_used"], "arbitrary_word")
        self.assertEqual(res_arb["verdict_selfcheck"]["outcome"], "ok")
        self.assertTrue(2.5 <= (res_arb["ty"] - res_arb["tx"]) <= 18.0)
        clause_starts = {seg["first"] for seg in res_arb["segments"]}
        clause_ends = {seg["last"] for seg in res_arb["segments"]}
        self.assertTrue(res_arb["first"] not in clause_starts or res_arb["last"] not in clause_ends)
        self.assertIn("1. [", res_arb["minimal_table_text"])

    def test_subwindow_chunking_offset_and_long_bisect(self):
        entries = [
            {"start": f"00:{i // 2:02d}:{(i % 2) * 30:02d}.000", "end": f"00:{(i + 1) // 2:02d}:{((i + 1) % 2) * 30:02d}.000", "text": f"Sentence number {i} ends cleanly."}
            for i in range(14)  # 420 秒
        ]
        chunks = causal_timestamps.chunk_timecoded_segments(entries = entries, total_duration_s = 420.0, max_chunk_s = 160.0)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(all(ch["duration_s"] <= 160.0 for ch in chunks))
        self.assertTrue(all(ch["add_offset"] for ch in chunks))

        shifted = qwen3_aligner.shift_alignment_tokens(
            tokens = [{"word": "hello", "start": 1.2, "end": 1.8}],
            offset_s = 150.0,
        )
        self.assertEqual((shifted[0]["start"], shifted[0]["end"]), (151.2, 151.8))

        # 构造估算 token > 200 的预算测试，触发句末标点 + 静音中点二分
        sr = qwen3_aligner.SAMPLE_RATE
        wav = np.full(shape = (20 * sr,), fill_value = 0.05, dtype = np.float32)
        wav[9 * sr : 11 * sr] = 0.0001  # 9–11s 插入明显静音
        long_text = " ".join(f"word{i}" for i in range(40)) + ". " + " ".join(f"next{i}" for i in range(40)) + "."
        split_chunks = qwen3_aligner.split_long_alignment_chunks(
            wav = wav,
            text = long_text,
            lang = "en",
            split_words_fn = lambda text, language: [w.strip(".") for w in text.split()],
            base_offset_s = 10.0,
            max_tokens_budget = 300,
        )
        self.assertGreaterEqual(len(split_chunks), 2)
        self.assertAlmostEqual(split_chunks[0]["offset_s"], 10.0, places = 2)
        self.assertGreater(split_chunks[1]["offset_s"], 18.0)


if __name__ == "__main__":
    unittest.main()
