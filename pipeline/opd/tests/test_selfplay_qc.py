"""任务 #82 纯 CPU 单元测试：
CUDA_VISIBLE_DEVICES="" python -m unittest pipeline.opd.tests.test_selfplay_qc
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from pipeline.opd import selfplay
from pipeline.opd.selfplay import generate_questions, prepare_pools, qc_dashboard, sample_answers, stem_meta
from pipeline.opd.store import write_jsonl


class StemMetaTest(unittest.TestCase):
    """验证五维正交 STEM 元指令空间与 CPU 过滤。"""

    def test_orthogonal_dimensions_and_rendering(self):
        topics = stem_meta.all_topics()
        self.assertEqual(len(stem_meta.LANGS), 18)
        self.assertEqual(len(stem_meta.SUBJECT_CATALOG), 12)
        self.assertGreaterEqual(len(topics), 220)
        self.assertLessEqual(len(topics), 240)
        self.assertEqual(len(stem_meta.QUESTION_TYPES), 7)
        self.assertEqual(len(stem_meta.DIFFICULTIES), 3)
        self.assertGreaterEqual(stem_meta.total_combinations(), 85000)

        for lang in stem_meta.LANGS:
            text = stem_meta.render_stem_meta(
                lang = lang,
                subject = "mathematics",
                topic_id = "math_euler_lagrange",
                question_type = "oral_conceptual",
                difficulty = "undergrad_core",
            )
            self.assertTrue(len(text) > 40)

        specs = stem_meta.sample_stem_specs(count = 126, seed = 1234)
        self.assertEqual(len(specs), 126)
        self.assertEqual({s["lang"] for s in specs}, set(stem_meta.LANGS))
        self.assertEqual({s["subject"] for s in specs}, set(stem_meta.SUBJECT_CATALOG.keys()))
        self.assertEqual({s["question_type"] for s in specs}, set(stem_meta.QUESTION_TYPES))
        self.assertEqual({s["difficulty"] for s in specs}, set(stem_meta.DIFFICULTIES))

    def test_cpu_filters_and_jaccard_dedup(self):
        self.assertEqual(stem_meta.question_problem(text = ""), "empty_question")
        self.assertEqual(stem_meta.question_problem(text = "<think>abc</think> Solve x=1."), "think_tag")
        self.assertEqual(stem_meta.question_problem(text = "```python\nprint(1)\n```"), "code_fence")
        self.assertEqual(stem_meta.question_problem(text = "题目：请计算单摆的周期并说明误差。"), "meta_label")
        self.assertEqual(
            stem_meta.question_problem(text = "求电阻并联总阻值。\n答案：R1*R2/(R1+R2)。"),
            "leaked_answer",
        )
        self.assertEqual(
            stem_meta.question_problem(
                text = "解释量子隧穿概率为何随势垒宽度呈指数衰减：$$T \\approx e^{-2\\kappa a}$$？",
                question_type = "oral_conceptual",
            ),
            "oral_complex_formula",
        )

        rows = [
            {
                "sample_id": "a",
                "topic_id": "t1",
                "question_type": "quantitative",
                "question": "Calculate the critical Euler buckling load of a pinned steel column of length 2.5 m.",
            },
            {
                "sample_id": "b",
                "topic_id": "t1",
                "question_type": "quantitative",
                "question": "Calculate the critical Euler buckling load of a pinned steel column of length 2.6 m.",
            },
            {
                "sample_id": "c",
                "topic_id": "t2",
                "question_type": "quantitative",
                "question": "Calculate the critical Euler buckling load of a pinned steel column of length 2.6 m.",
            },
        ]
        res = stem_meta.filter_questions(rows = rows, jaccard_threshold = 0.7)
        self.assertEqual([r["sample_id"] for r in res["kept"]], ["a", "c"])
        self.assertEqual(res["rejected"][0]["reject_reason"], "near_duplicate_5gram")


class PreparePoolsTest(unittest.TestCase):
    """验证排除集合、分层抽样与 TTS 覆盖检查逻辑。"""

    def test_exclusions_and_stratified_pick(self):
        exclusions = {
            "t72_uids": {"ZH_B00041_W0001"},
            "v2b_ids": {"real-demo-en-001"},
            "video_keys": {("src", "clip1")},
        }
        self.assertTrue(
            prepare_pools.is_excluded_v2b(
                row = {"sample_id": "real-makesense_emilia-zh-ZH_B00041_W0001"},
                exclusions = exclusions,
            )
        )
        self.assertTrue(
            prepare_pools.is_excluded_v2b(
                row = {"sample_id": "real-demo-en-001"},
                exclusions = exclusions,
            )
        )
        self.assertFalse(
            prepare_pools.is_excluded_v2b(
                row = {"sample_id": "real-demo-en-002"},
                exclusions = exclusions,
            )
        )

    def test_scan_replay_rows_filters_fragments_and_script_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "samples.jsonl"
            rows = [
                # 短碎片段 (< 20 字符)
                {"sample_id": "r1", "keep": True, "lang": "th", "user_lang": "th", "user_text": "ขยาย"},
                # 含思考标签
                {
                    "sample_id": "r2",
                    "keep": True,
                    "lang": "en",
                    "user_lang": "en",
                    "user_text": "Consider<think>reasoning here</think> this question carefully.",
                },
                # user_lang 与 lang 不一致
                {
                    "sample_id": "r3",
                    "keep": True,
                    "lang": "fil",
                    "user_lang": "ps",
                    "user_text": "Assertion: ټيغه (teige) example phrase.",
                },
                # 非法混入阿拉伯字符到 fil
                {
                    "sample_id": "r4",
                    "keep": True,
                    "lang": "fil",
                    "user_lang": "fil",
                    "user_text": "Ano ang kahulugan ng ټيغه sa pangungusap?",
                },
                # 德语混入 CJK
                {
                    "sample_id": "r5",
                    "keep": True,
                    "lang": "de",
                    "user_lang": "de",
                    "user_text": "Welche Musik方向 gefällt dir heute Abend?",
                },
                # 抄写系统提示
                {
                    "sample_id": "r6",
                    "keep": True,
                    "lang": "en",
                    "user_lang": "en",
                    "system_lang": "en",
                    "system_text": "You are a helpful marine biologist answering concise ocean questions.",
                    "user_text": "You are a helpful marine biologist answering concise ocean questions.",
                },
                # 正常带零宽字符的波斯语与正常英语（short_spoken 应清除零宽字符并保留）
                {
                    "sample_id": "r7",
                    "keep": True,
                    "lang": "fa",
                    "user_lang": "fa",
                    "system_lang": "fa",
                    "system_text": "شما یک راهنمای دقیق و صبور در حوزه تاریخ علم هستید.",
                    "user_text": "چرا آسمان در طول\u200c روز به رنگ آبی دیده می‌شود؟",
                },
                {
                    "sample_id": "r8",
                    "keep": True,
                    "lang": "en",
                    "user_lang": "en",
                    "system_lang": "en",
                    "system_text": "Answer clearly in two sentences without jargon.",
                    "user_text": "Why do coastal winds change direction between day and night?",
                },
            ]
            write_jsonl(path = p, rows = rows)
            spoken = prepare_pools._scan_replay_rows(
                path = p,
                langs = {"th", "en", "fil", "de", "fa"},
                require_system = False,
                short_spoken = True,
            )
            self.assertEqual([r["source_sample_id"] for r in spoken.get("fa", [])], ["r7"])
            self.assertNotIn("\u200c", spoken["fa"][0]["user_text"])
            self.assertEqual([r["source_sample_id"] for r in spoken.get("en", [])], ["r6", "r8"])
            self.assertEqual(spoken.get("th", []), [])
            self.assertEqual(spoken.get("fil", []), [])
            self.assertEqual(spoken.get("de", []), [])

            sys_rows = prepare_pools._scan_replay_rows(
                path = p,
                langs = {"en", "fa"},
                require_system = True,
                short_spoken = False,
            )
            self.assertEqual([r["source_sample_id"] for r in sys_rows.get("en", [])], ["r8"])
            self.assertEqual([r["source_sample_id"] for r in sys_rows.get("fa", [])], ["r7"])


class GenerateAndSampleTest(unittest.TestCase):
    """验证采样参数、防穿帮、无时间标签与 --dry-run 流程。"""

    def test_sampling_constants_and_leak_filter(self):
        self.assertEqual(selfplay.QUESTION_GEN_SAMPLING["text"]["temperature"], 1.0)
        self.assertEqual(selfplay.QUESTION_GEN_SAMPLING["text"]["presence_penalty"], 2.0)
        self.assertEqual(selfplay.QUESTION_GEN_SAMPLING["mm"]["temperature"], 0.7)
        self.assertEqual(selfplay.QUESTION_GEN_SAMPLING["mm"]["presence_penalty"], 1.5)
        self.assertEqual(selfplay.ANSWER_SAMPLING["text_think"]["max_tokens"], 81920)
        self.assertEqual(selfplay.LOOP_CHECK_EVERY, 512)
        self.assertEqual(selfplay.LOOP_NEAR_WAIT, 1024)
        self.assertEqual(selfplay.LLM_REPEAT_START, 32768)
        self.assertEqual(selfplay.LLM_REPEAT_EVERY, 16384)

        self.assertTrue(generate_questions.has_transcript_leak(text = "根据转写文本，说话人提到了北京。"))
        self.assertTrue(generate_questions.has_transcript_leak(text = "According to the JSON transcript, he agreed."))
        self.assertFalse(generate_questions.has_transcript_leak(text = "视频中主讲人为什么在演示后换了另一把扳手？"))

    def test_pool5_no_time_tag_and_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pools_path = root / "pools_all.jsonl"
            aligned_path = root / "aligned.jsonl"
            pools_rows = [
                {
                    "sample_id": "p1-replay-00",
                    "pool": 1,
                    "source_kind": "replay",
                    "lang": "zh",
                    "system_text": "简短回答",
                    "user_text": "解释伯努利方程。",
                },
                {
                    "sample_id": "p1-stem-00",
                    "pool": 1,
                    "source_kind": "stem_meta",
                    "lang": "en",
                    "topic_id": "math_euler_lagrange",
                    "question_type": "quantitative",
                    "meta_prompt": "Subject: Mathematics\nWrite a problem.",
                },
                {
                    "sample_id": "p5-aud-00",
                    "pool": 5,
                    "media_type": "audio",
                    "lang": "en",
                    "audio_path": str(root / "a.flac"),
                    "duration_s": 10.0,
                },
            ]
            aligned_rows = [
                {
                    "sample_id": "p5-aud-00",
                    "tokens": [
                        {"word": "hello", "start": 0.2, "end": 0.8},
                        {"word": "world", "start": 1.0, "end": 2.5},
                        {"word": "today", "start": 3.0, "end": 4.5},
                        {"word": "is", "start": 5.0, "end": 6.0},
                        {"word": "fine", "start": 6.5, "end": 8.5},
                    ],
                }
            ]
            write_jsonl(path = pools_path, rows = pools_rows)
            write_jsonl(path = aligned_path, rows = aligned_rows)

            direct, gen_jobs = generate_questions.build_generation_jobs(
                pools_rows = pools_rows,
                aligned_by_id = {r["sample_id"]: r for r in aligned_rows},
            )
            self.assertEqual(len(direct), 2)
            self.assertEqual(len(gen_jobs), 1)
            p5_item = [d for d in direct if d["sample_id"] == "p5-aud-00"][0]
            student_text = p5_item["student_content"][-1]["text"]
            teacher_text = p5_item["teacher_content"][-1]["text"]
            self.assertNotIn("seconds>", student_text)
            self.assertNotIn("seconds>", teacher_text)
            self.assertIn('[{"word":', teacher_text)
            self.assertIn("\n\nReference answer: ", teacher_text)
            self.assertIn(p5_item["q"]["window_text"], teacher_text)

            # 中文第 5 类样本须包含「参考答案：{window_text}」
            p5_zh_pool = [
                {
                    "sample_id": "p5-av-zh-00",
                    "pool": 5,
                    "media_type": "av",
                    "lang": "zh",
                    "av_source_path": str(root / "v.mp4"),
                    "av_prep": {"frames": "f.npy", "audio": "a.npy", "meta": "m.json"},
                    "video_frames": str(root / "f.npy"),
                    "video_meta": {
                        "total_num_frames": 60,
                        "fps": 2.0,
                        "duration": 30.0,
                        "width": 640,
                        "height": 360,
                        "frames_indices": list(range(0, 60, 1)),
                    },
                    "duration_s": 30.0,
                }
            ]
            p5_zh_aligned = {
                "p5-av-zh-00": {
                    "sample_id": "p5-av-zh-00",
                    "tokens": [
                        {"word": "今天", "start": 1.0, "end": 3.0},
                        {"word": "天气", "start": 4.0, "end": 8.0},
                        {"word": "很好", "start": 10.0, "end": 16.0},
                        {"word": "适合", "start": 18.0, "end": 22.0},
                        {"word": "散步", "start": 24.0, "end": 28.0},
                    ],
                }
            }
            p5_zh_direct, _ = generate_questions.build_generation_jobs(
                pools_rows = p5_zh_pool,
                aligned_by_id = p5_zh_aligned,
            )
            zh_teacher = p5_zh_direct[0]["teacher_content"][-1]["text"]
            self.assertIn("\n\n参考答案：", zh_teacher)
            self.assertIn(p5_zh_direct[0]["q"]["window_text"], zh_teacher)

            # 视频造题 max_model_len 必须大于展开后的视觉 token 长度
            from pipeline.eval import mm_local

            fake_prompter = mm_local.Prompter.__new__(mm_local.Prompter)
            fake_prompter.stamp_cache = {}
            fake_prompter.tokenizer = type(
                "FakeTok",
                (),
                {"encode": staticmethod(lambda text, add_special_tokens = False: list(range(5)))},
            )()
            video_meta = {
                "total_num_frames": 120,
                "fps": 2.0,
                "duration": 60.0,
                "width": 640,
                "height": 480,
                "frames_indices": list(range(120)),
            }
            video_content = [{"type": "video", "frames": "v.npy", "meta": video_meta}, {"type": "text", "text": "Q?"}]
            expanded_len = fake_prompter.expected_len(ids = list(range(40)), content = video_content)
            self.assertGreater(expanded_len, 10000)
            v_settings = generate_questions.build_vllm_settings(
                mode = "mm",
                stop_ids = [248044, 248046],
                max_prompt = expanded_len + 64,
            )
            self.assertGreater(v_settings["max_model_len"], expanded_len)

            # sample_answers 构造教师视图与采样分组绝不能包含 audio/av
            p2_audio_item = {
                "sample_id": "p2-v2b-00",
                "pool": 2,
                "lang": "zh",
                "modality": "audio",
                "student_content": [{"type": "audio", "path": str(root / "a.flac")}],
                "teacher_content": [{"type": "text", "text": "转写内容\n\n请总结"}],
            }
            manifest_rows = sample_answers.build_answer_manifest(questions = [p2_audio_item, p5_zh_direct[0]])
            self.assertEqual(sample_answers.sampling_key_for(item = p2_audio_item, thinking = True), "text_think")
            self.assertEqual(sample_answers.sampling_key_for(item = p5_zh_direct[0], thinking = False), "mm_nothink")
            teacher_view = sample_answers.build_teacher_view(items = manifest_rows)
            for row in teacher_view:
                modalities = {p["type"] for p in row["student_content"]}
                self.assertFalse(modalities & {"audio", "av"})
                with self.assertRaises(ValueError):
                    sample_answers.build_teacher_view(items = [{**row, "teacher_content": [{"type": "audio", "path": "x.flac"}]}])

            q_out = root / "q_out"
            q_summary = generate_questions.run_generate_questions(
                args = generate_questions.parse_args(
                    argv = ["--pools", str(pools_path), "--aligned-jsonl", str(aligned_path), "--out-dir", str(q_out), "--dry-run"]
                )
            )
            self.assertTrue(q_summary["dry_run"])

            for mode in ("text", "mm"):
                settings = generate_questions.build_vllm_settings(mode = mode, stop_ids = [248044, 248046], max_prompt = 1024)
                for req_key in (
                    "gpu_memory_utilization",
                    "max_num_seqs",
                    "max_num_batched_tokens",
                    "inflight_factor",
                    "max_inflight",
                    "limit_mm_per_prompt",
                    "seed",
                ):
                    self.assertIn(req_key, settings)

            questions_path = root / "questions.jsonl"
            write_jsonl(path = questions_path, rows = direct)
            a_summary = sample_answers.run_sample_answers(
                args = sample_answers.parse_args(
                    argv = ["--questions", str(questions_path), "--out-dir", str(root / "a_out"), "--dry-run"]
                )
            )
            self.assertEqual(a_summary["requests_total"], 4)


class QcDashboardTest(unittest.TestCase):
    """验证质检指标统计与单文件离线 HTML 看板渲染。"""

    def test_metrics_and_html_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_path = root / "img.png"
            Image.new(mode = "RGB", size = (64, 64), color = (10, 120, 200)).save(fp = img_path)

            pools = [
                {"sample_id": "p3-img-00", "pool": 3, "media_type": "image", "lang": "zh", "image_path": str(img_path)},
                {"sample_id": "p4-av-00", "pool": 4, "media_type": "av", "lang": "en"},
                {"sample_id": "p5-aud-00", "pool": 5, "media_type": "audio", "lang": "en", "duration_s": 10.0},
            ]
            q_obj = {
                "first": 1,
                "last": 2,
                "start": 2.0,
                "end": 5.0,
                "tokens": [
                    {"word": "alpha", "start": 0.2, "end": 1.0},
                    {"word": "bravo", "start": 2.2, "end": 3.4},
                    {"word": "charlie", "start": 3.6, "end": 4.8},
                    {"word": "delta", "start": 6.0, "end": 7.0},
                    {"word": "echo", "start": 7.2, "end": 8.0},
                    {"word": "foxtrot", "start": 8.2, "end": 9.0},
                ],
            }
            questions = [
                {"sample_id": "p3-img-00", "pool": 3, "media_type": "image", "lang": "zh", "image_path": str(img_path), "question": "图中主色是什么？"},
                {"sample_id": "p4-av-00", "pool": 4, "media_type": "av", "lang": "en", "question": "What tool is used?"},
                {"sample_id": "p5-aud-00", "pool": 5, "media_type": "audio", "lang": "en", "duration_s": 10.0, "q": q_obj, "question": "Quote 2.0s to 5.0s."},
            ]
            rejected = [{"sample_id": "p4-av-99", "pool": 4, "reason": "transcript_leak", "text": "According to the transcript..."}]
            answers = [
                {"sample_id": "p5-aud-00@nothink", "question_id": "p5-aud-00", "pool": 5, "lang": "en", "mode": "nothink", "answer_text": "bravo charlie", "q": q_obj, "loop_triggered": False, "gen_tokens": 3},
                {"sample_id": "p5-aud-00@think", "question_id": "p5-aud-00", "pool": 5, "lang": "en", "mode": "think", "answer_text": "<think>checking</think>bravo charlie", "q": q_obj, "loop_triggered": True, "loop_path": "A", "gen_tokens": 10},
            ]
            metrics = qc_dashboard.compute_qc_metrics(
                pools_rows = pools,
                questions_rows = questions,
                rejected_rows = rejected,
                answers_rows = answers,
            )
            self.assertEqual(metrics["pool4_transcript_leak"]["question_hits"], 1)
            self.assertEqual(metrics["pool5_makesense_ts"]["nothink"]["ok"], 1)
            self.assertEqual(metrics["pool5_makesense_ts"]["think"]["ok"], 1)
            self.assertEqual(metrics["loops"]["think"]["path_A_exact"], 1)

            html_path = root / "dash.html"
            qc_dashboard.render_html_dashboard(
                metrics = metrics,
                pools_rows = pools,
                questions_rows = questions,
                answers_rows = answers,
                out_html = html_path,
            )
            content = html_path.read_text(encoding = "utf-8")
            self.assertIn("data:image/jpeg;base64,", content)
            self.assertIn("tl-win", content)
            self.assertIn("<details class=\"ans\">", content)


if __name__ == "__main__":
    unittest.main()
