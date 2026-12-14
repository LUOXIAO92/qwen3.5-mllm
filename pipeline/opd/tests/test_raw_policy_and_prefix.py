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
            # 教师输入绝不含 audio 或 av
            for prow in prompts:
                self.assertEqual([part["type"] for part in prow["teacher_content"]], ["text"])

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
            metrics = causal_qc.compute_t86_metrics(
                prompt_rows = prompts,
                teacher_rows = teacher_answers,
                student_rows = [],
            )
            self.assertEqual(metrics["teacher"]["format_rate"], 1.0)
            self.assertEqual(metrics["teacher"]["monotonic_rate"], 1.0)
            self.assertEqual(metrics["teacher"]["leak_hits"], 0)
            self.assertEqual(metrics["teacher"]["5A_makesense_ts"]["ok"], 1)
            self.assertEqual(metrics["teacher"]["5B_envelope_coverage"]["covered"], 1)

            html_path = root / "qc.html"
            causal_qc.render_t86_html_dashboard(
                metrics = metrics,
                prompt_rows = prompts,
                teacher_rows = teacher_answers,
                student_rows = [],
                out_html = html_path,
            )
            rendered = html_path.read_text(encoding = "utf-8")
            self.assertIn("T86 现状 A 下 0.1s 因果", rendered)
            self.assertNotIn("不是", rendered)


if __name__ == "__main__":
    unittest.main()
