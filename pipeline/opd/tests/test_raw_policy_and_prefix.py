"""纯 CPU 单元测试：原始策略分布采样（top_k = -1）、<think> 首行前缀引导保留与 #86 质检看板。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pipeline.eval import vllm_generate
from pipeline.opd import rollout
from pipeline.opd.dpo import build_dpo_labels
from pipeline.opd.media import _concat_generated_tokens
from pipeline.opd.selfplay import causal_qc


class RawPolicyAndPrefixTest(unittest.TestCase):
    """验证 top_k = -1 透传、rollout 前缀保留且不标 IGNORE_INDEX，以及 causal_qc 构造与看板。"""

    def test_vllm_generate_preserves_top_k_minus_one(self):
        class FakeSamplingParams:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        job = {
            "max_tokens": 81920,
            "stop_token_ids": [248044, 248046],
            **vllm_generate.RAW_POLICY_SAMPLING,
        }
        sp = vllm_generate.sampling_params(
            SamplingParams = FakeSamplingParams,
            final_only = "DELTA",
            job = job,
            seed = 2026,
            request = {"temperature": 1.0, "top_p": 1.0},
        )
        self.assertEqual(sp.kwargs["top_k"], -1)
        self.assertEqual(sp.kwargs["temperature"], 1.0)
        self.assertEqual(sp.kwargs["top_p"], 1.0)
        self.assertEqual(sp.kwargs["presence_penalty"], 0.0)
        self.assertEqual(sp.kwargs["repetition_penalty"], 1.0)

        # request 显式设 None 时不应把 job["top_k"] = -1 覆盖掉
        sp_none = vllm_generate.sampling_params(
            SamplingParams = FakeSamplingParams,
            final_only = "DELTA",
            job = job,
            seed = 2026,
            request = {"top_k": None},
        )
        self.assertEqual(sp_none.kwargs["top_k"], -1)

    def test_rollout_raw_policy_cli_and_prefix_retention(self):
        args = rollout.parse_args(argv = [
            "--manifest", "m.jsonl",
            "--model-dir", "md",
            "--out-dir", "out",
            "--export-dir", "exp",
            "--job-dir", "job",
            "--docker-home", "home",
            "--max-tokens", "81920",
            "--raw-policy-sampling",
        ])
        resolved = rollout.resolve_rollout_sampling(args = args)
        self.assertEqual(resolved, vllm_generate.RAW_POLICY_SAMPLING)

        # 验证 10 种语言均可解析前缀
        for lang in ("zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es", "it"):
            p = rollout.resolve_think_prefix(item = {"lang": lang, "thinking": True, "seed_think_prefix": True})
            self.assertTrue(p.endswith("\n1. ["), f"{lang}: {p!r}")
        self.assertEqual(rollout.resolve_think_prefix(item = {"lang": "zh", "thinking": True, "seed_think_prefix": False}), "")
        self.assertEqual(rollout.resolve_think_prefix(item = {"lang": "zh", "thinking": False, "seed_think_prefix": True}), "")

        # 验证状态机在首轮、Path A 与 Path B 重采后始终保留引导前缀在助手序列开头
        items = [
            {
                "sample_id": "s-pref",
                "student_content": [{"type": "text", "text": "q1"}],
                "teacher_content": [{"type": "text", "text": "q1"}],
                "thinking": True,
                "seed_think_prefix": True,
            },
            {
                "sample_id": "s-bare",
                "student_content": [{"type": "text", "text": "q2"}],
                "teacher_content": [{"type": "text", "text": "q2"}],
                "thinking": True,
                "seed_think_prefix": False,
            },
        ]
        seed_ids = [901, 902, 903]
        sm = rollout.RolloutStateMachine(
            items = items,
            base_prompt_ids = {"s-pref": [10, 11], "s-bare": [20, 21]},
            max_tokens = 128,
            max_resamples = 2,
            rollback_tokens = 2,
            seed_base = 2026,
            seed_step = 100,
            temperature = 1.0,
            top_p = 1.0,
            seed_prefixes = {"s-pref": seed_ids, "s-bare": []},
        )
        reqs0 = {r["sample_id"]: r for r in sm.current_requests()}
        self.assertEqual(reqs0["s-pref"]["prompt_token_ids"], [10, 11, 901, 902, 903])
        self.assertEqual(reqs0["s-pref"]["max_tokens"], 125)
        self.assertEqual(reqs0["s-bare"]["prompt_token_ids"], [20, 21])

        # s-pref 触发 Path B 近似循环后，下轮 prompt 仍须包含引导前缀；s-bare 直接完成
        sm.step(results_by_sample_id = {
            "s-pref": {"token_ids": [501, 502, 503], "finish_reason": "loop", "loop_kind": "near", "loop_onset": 1},
            "s-bare": {"token_ids": [601, 248046], "finish_reason": "stop"},
        })
        reqs1 = {r["sample_id"]: r for r in sm.current_requests()}
        self.assertEqual(reqs1["s-pref"]["prompt_token_ids"], [10, 11, 901, 902, 903])

        sm.step(results_by_sample_id = {
            "s-pref": {"token_ids": [701, 702, 248046], "finish_reason": "stop"},
        })
        self.assertEqual(sm.clean["s-pref"]["gen_ids"], [901, 902, 903, 701, 702, 248046])
        self.assertEqual(sm.clean["s-pref"]["seed_prefix_len"], 3)

        # 验证训练阶段拼回学生输入时，seed_ids 全部进入 targets 且没有任何 IGNORE_INDEX 掩码
        import torch

        prompt_len = 2
        student_inputs = _concat_generated_tokens(
            inputs = {
                "input_ids": torch.tensor(data = [[10, 11]], dtype = torch.long),
                "attention_mask": torch.tensor(data = [[1, 1]], dtype = torch.long),
            },
            gen_ids = sm.clean["s-pref"]["gen_ids"],
        )
        _, loss_index, targets = build_dpo_labels(
            prompt_len = prompt_len,
            gen_ids = sm.clean["s-pref"]["gen_ids"],
            mask_prefix = 0,
        )
        self.assertEqual(targets.tolist(), [901, 902, 903, 701, 702, 248046])
        self.assertEqual(loss_index.tolist(), [1, 2, 3, 4, 5, 6])

    def test_causal_qc_prompts_metrics_and_dashboard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pools_path = root / "pools.jsonl"
            aligned_path = root / "aligned.jsonl"
            prompts_path = root / "prompts.jsonl"

            pools_rows = [
                {
                    "sample_id": "t86-5a-00",
                    "task_group": "5A",
                    "modality": "audio",
                    "lang": "en",
                    "duration_s": 12.0,
                    "audio_path": str(root / "a.flac"),
                    "source": "v2b",
                    "question_style": "verbatim_explicit",
                    "source_transcript": "First check the dial. Then open the main valve.",
                },
                {
                    "sample_id": "t86-5b-00",
                    "task_group": "5B",
                    "modality": "audio",
                    "lang": "zh",
                    "duration_s": 140.0,
                    "audio_path": str(root / "b.flac"),
                    "source": "MultiVENT2.0",
                    "clip_id": "demo_clip",
                    "source_transcript": (
                        "第一句介绍海岸风力发电机的选址原则。"
                        "第二句跨过第一分钟说明海上桩基的防腐涂层工艺。"
                        "第三句进一步补充维护船只的调度周期。"
                    ),
                },
            ]
            aligned_rows = [
                {
                    "sample_id": "t86-5a-00",
                    "lang": "en",
                    "tokens": [
                        {"word": "First", "start": 0.4, "end": 0.9},
                        {"word": "check", "start": 1.0, "end": 1.4},
                        {"word": "the", "start": 1.5, "end": 1.7},
                        {"word": "dial", "start": 1.8, "end": 2.3},
                        {"word": "Then", "start": 5.2, "end": 5.7},
                        {"word": "open", "start": 5.8, "end": 6.2},
                        {"word": "the", "start": 6.3, "end": 6.5},
                        {"word": "main", "start": 6.6, "end": 7.0},
                        {"word": "valve", "start": 7.1, "end": 7.7},
                    ],
                },
                {
                    "sample_id": "t86-5b-00",
                    "lang": "zh",
                    "tokens": (
                        [{"word": ch, "start": 2.0 + i * 2.5, "end": 3.5 + i * 2.5} for i, ch in enumerate("第一句介绍海岸风力发电机的选址原则")]
                        + [{"word": ch, "start": 52.0 + i * 2.2, "end": 53.5 + i * 2.2} for i, ch in enumerate("第二句跨过第一分钟说明海上桩基的防腐涂层工艺")]
                        + [{"word": ch, "start": 105.0 + i * 1.8, "end": 106.2 + i * 1.8} for i, ch in enumerate("第三句进一步补充维护船只的调度周期")]
                    ),
                },
            ]
            for p, rows in ((pools_path, pools_rows), (aligned_path, aligned_rows)):
                p.write_text(data = "\n".join(json.dumps(obj = r, ensure_ascii = False) for r in rows) + "\n", encoding = "utf-8")

            summary = causal_qc._cmd_build_prompts(args = SimpleNamespace(
                pools = pools_path,
                aligned = aligned_path,
                out_prompts = prompts_path,
                seed = 2026,
            ))
            self.assertEqual(summary["total"], 2)
            prompts = [json.loads(s = line) for line in prompts_path.read_text(encoding = "utf-8").splitlines() if line.strip()]
            # 教师输入绝不含 audio 或 av，且绝不含字面 <think>/<\/think> 控制符或负向禁词（防止粉红大象效应）
            for prow in prompts:
                self.assertEqual([part["type"] for part in prow["teacher_content"]], ["text"])
                sys_txt = prow["teacher_system"]
                usr_txt = prow["teacher_content"][0]["text"]
                for txt in (sys_txt, usr_txt):
                    self.assertNotIn("<think>", txt)
                    self.assertNotIn("</think>", txt)
                self.assertIsNone(causal_qc._TEACHER_LEAK_RE.search(string = usr_txt))

            p5a, p5b = prompts
            teacher_answers = [
                {
                    "sample_id": "t86-5a-00",
                    "task_group": "5A",
                    "answer_text": f"<think>\n1. [0.0, 3.8): First check the dial.\n2. [3.8, 12.0): Then open the main valve.\n</think>\n\n{p5a['window_text']}",
                    "gen_tokens": 30,
                    "status": "clean",
                    "loop_triggered": False,
                },
                {
                    "sample_id": "t86-5b-00",
                    "task_group": "5B",
                    "answer_text": (
                        f"<think>\n1. [0.0, 48.0): 介绍海岸风力发电机选址。\n"
                        f"2. [48.0, 102.0): 跨边界说明海上桩基防腐工艺，涵盖 [{p5b['t_a']:.1f}, {p5b['t_b']:.1f})。\n"
                        f"3. [102.0, 140.0): 补充维护船只调度周期。\n</think>\n\n"
                        f"该段落主要说明了海岸风力发电机的选址原则、海上桩基防腐工艺以及维护船只的调度周期。"
                    ),
                    "gen_tokens": 48,
                    "status": "clean",
                    "loop_triggered": False,
                },
            ]
            teacher_unseeded_answers = [
                {
                    "sample_id": "t86-5a-00",
                    "task_group": "5A",
                    "answer_text": f"<think>\n1. [0.0, 3.8): 转写里的 First check the dial.\n2. [3.8, 12.0): Then open the main valve.\n</think>\n\n{p5a['window_text']}",
                    "gen_tokens": 32,
                    "status": "clean",
                    "loop_triggered": False,
                },
                {
                    "sample_id": "t86-5b-00",
                    "task_group": "5B",
                    "answer_text": (
                        f"<think>\n1. [0.0, 48.0): 根据这段文字描述，介绍海岸风力发电机选址。\n"
                        f"2. [48.0, 102.0): 跨边界说明海上桩基防腐工艺，涵盖 [{p5b['t_a']:.1f}, {p5b['t_b']:.1f})。\n"
                        f"</think>\n\n"
                        f"根据这段text description，该段落主要说明了海岸风力发电机的选址原则与海上桩基防腐工艺。"
                    ),
                    "gen_tokens": 44,
                    "status": "clean",
                    "loop_triggered": False,
                },
            ]
            metrics = causal_qc.compute_t86_metrics(
                prompt_rows = prompts,
                teacher_rows = teacher_answers,
                teacher_unseeded_rows = teacher_unseeded_answers,
                student_rows = [],
            )
            self.assertEqual(metrics["teacher"]["format_rate"], 1.0)
            self.assertEqual(metrics["teacher"]["monotonic_rate"], 1.0)
            self.assertEqual(metrics["teacher"]["answer_leak_hits"], 0)
            self.assertEqual(metrics["teacher"]["think_leak_hits"], 0)
            self.assertEqual(metrics["teacher"]["strict_break_hits"], 0)
            self.assertEqual(metrics["teacher"]["5A_makesense_ts"]["ok"], 1)
            self.assertEqual(metrics["teacher"]["5B_envelope_coverage"]["covered"], 1)
            self.assertEqual(metrics["teacher_unseeded"]["answer_leak_hits"], 0)
            self.assertEqual(metrics["teacher_unseeded"]["think_leak_hits"], 1)
            self.assertEqual(metrics["teacher_unseeded"]["strict_answer_break_hits"], 1)
            self.assertEqual(metrics["teacher_unseeded"]["strict_think_break_hits"], 2)
            self.assertIn("文字描述", metrics["teacher_unseeded"]["strict_break_matched_terms"])
            self.assertIn("text description", metrics["teacher_unseeded"]["strict_break_matched_terms"])

            # 验证 _cmd_report 自动探测 V1/V2 对比表，并把完整输入与高亮标签渲染到 HTML 看板
            t_ans_path = root / "answers_teacher.jsonl"
            tu_ans_path = root / "answers_teacher_unseeded.jsonl"
            t_ans_path.write_text(
                data = "\n".join(json.dumps(obj = r, ensure_ascii = False) for r in teacher_answers) + "\n",
                encoding = "utf-8",
            )
            tu_ans_path.write_text(
                data = "\n".join(json.dumps(obj = r, ensure_ascii = False) for r in teacher_unseeded_answers) + "\n",
                encoding = "utf-8",
            )
            pub_only = {k: v for k, v in metrics.items() if not k.startswith("_")}
            (root / "qc_causal_30_metrics_v1.json").write_text(data = json.dumps(obj = pub_only), encoding = "utf-8")
            (root / "qc_causal_30_metrics_v2.json").write_text(data = json.dumps(obj = pub_only), encoding = "utf-8")

            html_path = root / "qc.html"
            out_json_path = root / "qc_metrics.json"
            causal_qc._cmd_report(args = SimpleNamespace(
                prompts = prompts_path,
                teacher_answers = t_ans_path,
                teacher_unseeded = tu_ans_path,
                teacher_nothink = None,
                student_answers = None,
                out_html = html_path,
                out_json = out_json_path,
            ))
            rendered = html_path.read_text(encoding = "utf-8")
            self.assertIn("T86 现状 A 下 0.1s 因果", rendered)
            self.assertIn("V1（Heard segments） vs V2（直白你听到的内容） vs V3（角色扮演）", rendered)
            self.assertIn("特权教师对照（无前缀自由思考", rendered)
            self.assertIn(p5a["teacher_system"][:30], rendered)
            self.assertIn(p5a["teacher_content"][0]["text"][:20], rendered)
            self.assertIn(p5b["teacher_system"][:20], rendered)
            self.assertIn('<mark class="leak-mark">文字描述</mark>', rendered)
            self.assertIn('<mark class="leak-mark">text description</mark>', rendered)
            self.assertNotIn("不是", rendered)

    def test_build_teacher_prompt_texts_ten_languages_both_styles(self):
        expected_heard_prefixes = {
            "zh": "你听到的内容：",
            "en": "What you heard:",
            "ja": "あなたが聞いた内容：",
            "ko": "당신이 들은 내용:",
            "de": "Was du gehört hast:",
            "fr": "Ce que tu as entendu :",
            "ru": "То, что вы услышали:",
            "pt": "O que você ouviu:",
            "es": "Lo que escuchaste:",
            "it": "Ciò che hai sentito:",
        }
        expected_roleplay_prefixes = {
            "zh": "你听到的声音：",
            "en": "The sound you heard:",
            "ja": "あなたが聞いた音声：",
            "ko": "당신이 들은 소리:",
            "de": "Der Klang, den du gehört hast:",
            "fr": "Le son que tu as entendu :",
            "ru": "Звук, который вы услышали:",
            "pt": "O som que você ouviu:",
            "es": "El sonido que escuchaste:",
            "it": "Il suono che hai sentito:",
        }
        expected_sys_markers = {
            "zh": "扮演",
            "en": "play the role",
            "ja": "演じて",
            "ko": "역할",
            "de": "spielst die Rolle",
            "fr": "incarner",
            "ru": "играть роль",
            "pt": "assumirá o papel",
            "es": "desempeñarás el papel",
            "it": "interpreterai il ruolo",
        }
        for lang, rp_prefix in expected_roleplay_prefixes.items():
            for group in ("5A", "5B"):
                row = {"lang": lang, "task_group": group, "question": "Test question?"}
                info = {
                    "table_text": "1. [0.0, 2.5): hello\n2. [2.5, 5.0): world",
                    "tx": 1.0,
                    "ty": 4.0,
                    "window_text": "hello world",
                    "t_a": 0.0,
                    "t_b": 5.0,
                    "envelope_text": "hello world",
                }
                # 1) 默认 what_you_heard（V2 直白既成事实 + 正式回答不重抄 1. [t0, t1)）
                sys_w, usr_w = causal_qc.build_teacher_prompt_texts(
                    row = row,
                    info = info,
                    teacher_prompt_style = "what_you_heard",
                )
                self.assertIn("1. [t0, t1)", sys_w)
                self.assertTrue(usr_w.startswith(expected_heard_prefixes[lang]))
                self.assertTrue(usr_w.endswith("\n\nTest question?"))
                for txt in (sys_w, usr_w):
                    self.assertNotIn("<think>", txt)
                    self.assertNotIn("</think>", txt)
                    self.assertIsNone(causal_qc._STRICT_ROLEPLAY_BREAK_RE.search(string = txt))

                # 2) roleplay（V3 角色扮演）
                sys_r, usr_r = causal_qc.build_teacher_prompt_texts(
                    row = row,
                    info = info,
                    teacher_prompt_style = "roleplay",
                )
                self.assertIn(expected_sys_markers[lang], sys_r)
                self.assertIn("1. [t0, t1)", sys_r)
                self.assertTrue(
                    expr = usr_r.startswith(rp_prefix),
                    msg = f"{lang}/{group} user prompt did not start with {rp_prefix!r}: {usr_r!r}",
                )
                self.assertTrue(usr_r.endswith("\n\nTest question?"))
                for txt in (sys_r, usr_r):
                    self.assertNotIn("<think>", txt)
                    self.assertNotIn("</think>", txt)
                self.assertIsNone(causal_qc._TEACHER_LEAK_RE.search(string = usr_r))

        parsed_default = causal_qc.parse_args(argv = ["build-prompts", "--pools", "p.jsonl", "--aligned", "a.jsonl", "--out-prompts", "o.jsonl"])
        self.assertEqual(parsed_default.teacher_prompt_style, "what_you_heard")
        parsed_rp = causal_qc.parse_args(argv = ["build-prompts", "--pools", "p.jsonl", "--aligned", "a.jsonl", "--out-prompts", "o.jsonl", "--teacher-prompt-style", "roleplay"])
        self.assertEqual(parsed_rp.teacher_prompt_style, "roleplay")

    def test_transcript_quality_gate_filters_noise_and_mislabeled_langs(self):
        # 丹麦语歌词误标 es
        da_tx = "Hvad er det, du gør, når du ikke kan få øje på noget, men vi skal også videre til byen sammen nu. " * 4
        self.assertIsNotNone(causal_qc.transcript_quality_problem(text = da_tx, lang = "es", duration_s = 25.0, is_5a = True))

        # 法语新闻误标 es（高语速）
        fr_tx = "A cette occasion, le président a déclaré dans son discours que les relations entre les deux pays sont très importantes pour nous. " * 8
        self.assertIsNotNone(causal_qc.transcript_quality_problem(text = fr_tx, lang = "es", duration_s = 80.0, is_5a = False))

        # 稀疏台词 / 大段 BGM
        sparse_it = "Buongiorno a tutti, come va oggi? Bene grazie, ci vediamo domani."
        self.assertEqual(
            causal_qc.transcript_quality_problem(text = sparse_it, lang = "it", duration_s = 64.0, is_5a = True),
            "low_word_density",
        )

        # Whisper 静音幻觉与乱码西里尔字符
        zh_halluc = "欢迎收看今天的新闻节目，请不吝点赞 订阅 转发支持我们的频道。 " * 3
        self.assertEqual(
            causal_qc.transcript_quality_problem(text = zh_halluc, lang = "zh", duration_s = 20.0, is_5a = True),
            "hallucination_or_abuse",
        )
        zh_cyr = "今天沿海地区出现大风降温天气，请注意防范 игла 出行安全。 " * 3
        self.assertEqual(
            causal_qc.transcript_quality_problem(text = zh_cyr, lang = "zh", duration_s = 20.0, is_5a = True),
            "foreign_script_in_zh",
        )

        # 德语粗口刷屏
        de_abuse = "Du Hurensohn! Ich werde dich einfach abknallen und alles zerstören hier! " * 3
        self.assertEqual(
            causal_qc.transcript_quality_problem(text = de_abuse, lang = "de", duration_s = 20.0, is_5a = True),
            "hallucination_or_abuse",
        )

        # 正常高质量西语、中文均应通过
        good_es = "En esta conferencia vamos a explicar cómo funciona el sistema de energía solar para las viviendas modernas y sus ventajas principales."
        self.assertIsNone(causal_qc.transcript_quality_problem(text = good_es, lang = "es", duration_s = 10.0, is_5a = True))
        good_zh = "今天下午我们一起来讨论海洋工程中关于风力发电桩基防腐涂层的具体实验方案与施工注意事项。"
        self.assertIsNone(causal_qc.transcript_quality_problem(text = good_zh, lang = "zh", duration_s = 12.0, is_5a = True))

    def test_expected_prompt_len_handles_missing_av_and_image_tokens(self):
        from PIL import Image
        from pipeline.eval import mm_local

        fake_prompter = mm_local.Prompter.__new__(mm_local.Prompter)
        fake_prompter.stamp_cache = {}
        fake_prompter.tokenizer = type(
            "FakeTok",
            (),
            {"encode": staticmethod(lambda text, add_special_tokens = False: list(range(5)))},
        )()

        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "sample.png"
            Image.new(mode = "RGB", size = (256, 256), color = (10, 20, 30)).save(fp = img_path)

            # 1) prep.meta.av_tokens 存在且无顶层 tokens
            av_with_meta = {
                "type": "av",
                "path": str(Path(tmp) / "v.mp4"),
                "prep": {"frames": "f.npy", "audio": "a.npy", "meta": {"av_tokens": 350}},
            }
            # 2) prep.meta.av_tokens 缺失时兜底估算
            av_fallback = {
                "type": "av",
                "path": str(Path(tmp) / "v2.mp4"),
                "prep": {
                    "meta": {
                        "duration": 2.0,
                        "audio_samples": 32000,
                        "audio_start_seconds": 0.0,
                        "frames_indices": [0, 10, 20, 30],
                        "video_timestamps": [0.0, 0.5, 1.0, 1.5],
                        "fps": 2.0,
                        "height": 64,
                        "width": 64,
                    },
                },
            }
            img_part = {"type": "image", "path": str(img_path)}

            total_len_meta = rollout.expected_prompt_len(
                prompter = fake_prompter,
                ids = list(range(20)),
                content = [av_with_meta, img_part, {"type": "text", "text": "hello"}],
            )
            # 20 + (350 - 3) + (64 - 1) = 430
            self.assertEqual(total_len_meta, 430)

            total_len_fb = rollout.expected_prompt_len(
                prompter = fake_prompter,
                ids = list(range(20)),
                content = [av_fallback],
            )
            self.assertGreater(total_len_fb, 20)


if __name__ == "__main__":
    unittest.main()
