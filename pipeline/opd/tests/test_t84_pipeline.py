"""任务 #84 纯 CPU 单元测试：
CUDA_VISIBLE_DEVICES="" python -m unittest pipeline.opd.tests.test_t84_pipeline
"""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from pipeline.opd import rollout, run_t84, train
from pipeline.opd.selfplay import causal_qc, prepare_t84
from pipeline.opd.store import ArrayShardWriter, write_jsonl
from pipeline.train.checkpoint import LANGUAGE_MODEL_FILE, PROJECTOR_FILE, STATE_FILE, save_checkpoint
from pipeline.train.model import LANGUAGE_MODEL_PREFIXES, language_model_parameters, projector_parameters
from pipeline.train.placement import LanguageModelUpdate
from pipeline.train.tests.test_offload import MODEL_DIR, tiny_model
from pipeline.train.train import EXIT_STOPPED, lr_lambda_factory


class TrainNewRoundAndCheckpointTest(unittest.TestCase):
    """验证 train.py --new-round 校验放行、游标重置、LR 连续性、主权重同步与 200/400/600/800 检查点保留策略。"""

    def test_resume_keys_new_round_and_sampler_reset(self):
        base_args = train.parse_args(argv = [
            "--model-dir", "m",
            "--opd-dir", "/tmp/r1",
            "--dpo-dir", "/tmp/r1",
            "--output-dir", "/tmp/out",
            "--max-steps", "800",
            "--lr", "5e-6",
            "--language-model-lr", "1e-6",
            "--warmup-steps", "40",
            "--min-lr-ratio", "0.1",
            "--opd-batch-size", "4",
            "--dpo-per-step", "1",
        ])
        saved_cfg = train._config_dict(args = base_args)
        self.assertNotIn("new_round", saved_cfg)

        # 新小轮修改 opd_dir、dpo_dir 与 dpo_per_step 应被放行
        r2_args = train.parse_args(argv = [
            "--model-dir", "m",
            "--opd-dir", "/tmp/r2",
            "--dpo-dir", "/tmp/r2",
            "--output-dir", "/tmp/out",
            "--max-steps", "800",
            "--lr", "5e-6",
            "--language-model-lr", "1e-6",
            "--warmup-steps", "40",
            "--min-lr-ratio", "0.1",
            "--opd-batch-size", "4",
            "--dpo-per-step", "0",
            "--resume",
            "--new-round",
        ])
        r2_cfg = train._config_dict(args = r2_args)
        self.assertEqual(
            train.validate_resume_config(saved_cfg = saved_cfg, config = r2_cfg, new_round = True),
            [],
        )
        # 未开启 --new-round 时必须拦截三项差异
        self.assertEqual(
            set(train.validate_resume_config(saved_cfg = saved_cfg, config = r2_cfg, new_round = False)),
            {"opd_dir", "dpo_dir", "dpo_per_step"},
        )

        # 其余关键配置（学习率、精度、opd_loss、dpo_beta）改动即使带 --new-round 也必须报错
        bad_args = train.parse_args(argv = [
            "--model-dir", "m",
            "--opd-dir", "/tmp/r2",
            "--output-dir", "/tmp/out",
            "--max-steps", "800",
            "--lr", "1e-5",
            "--language-model-lr", "1e-6",
            "--warmup-steps", "40",
            "--opd-loss", "kl32",
            "--dpo-beta", "0.2",
            "--opd-batch-size", "4",
            "--dpo-per-step", "0",
            "--resume",
            "--new-round",
        ])
        mismatches = train.validate_resume_config(
            saved_cfg = saved_cfg,
            config = train._config_dict(args = bad_args),
            new_round = True,
        )
        self.assertEqual(set(mismatches), {"lr", "opd_loss", "dpo_beta"})

        # 游标重置与 831+step / 832+step 打乱验证（含 DPO 数量变化 10 -> 0 -> 5）
        opd_s, dpo_s = train.build_round_samplers(
            opd_size = 400,
            dpo_size = 0,
            seed = 1234,
            step = 100,
            new_round = True,
            trainer_state = {"opd_sampler": {"size": 380, "epoch": 1, "cursor": 20}, "dpo_sampler": {"size": 10, "epoch": 0, "cursor": 3}},
        )
        self.assertEqual(opd_s.cursor, 0)
        self.assertEqual(opd_s.stream_id, 931)
        self.assertEqual(dpo_s.size, 0)
        self.assertEqual(dpo_s.stream_id, 932)
        self.assertEqual(dpo_s.next_indices(count = 1), [])

        opd_s2, dpo_s2 = train.build_round_samplers(
            opd_size = 400,
            dpo_size = 5,
            seed = 1234,
            step = 200,
            new_round = True,
            trainer_state = {"opd_sampler": {"size": 400, "epoch": 0, "cursor": 400}, "dpo_sampler": {"size": 0, "epoch": 0, "cursor": 0}},
        )
        self.assertEqual(opd_s2.stream_id, 1031)
        self.assertEqual(dpo_s2.stream_id, 1032)
        self.assertEqual(len(dpo_s2.next_indices(count = 2)), 2)

    def test_lr_schedule_continuity_across_new_round(self):
        opt_full = torch.optim.SGD(params = [torch.nn.Parameter(data = torch.zeros(1))], lr = 5e-6)
        sched_full = torch.optim.lr_scheduler.LambdaLR(
            optimizer = opt_full,
            lr_lambda = lr_lambda_factory(warmup_steps = 40, total_steps = 800, min_lr_ratio = 0.1),
        )
        for _ in range(100):
            opt_full.step()
            sched_full.step()
        saved = sched_full.state_dict()
        for _ in range(50):
            opt_full.step()
            sched_full.step()
        expected_lr = sched_full.get_last_lr()[0]

        opt_resumed = torch.optim.SGD(params = [torch.nn.Parameter(data = torch.zeros(1))], lr = 5e-6)
        sched_resumed = torch.optim.lr_scheduler.LambdaLR(
            optimizer = opt_resumed,
            lr_lambda = lr_lambda_factory(warmup_steps = 40, total_steps = 800, min_lr_ratio = 0.1),
        )
        sched_resumed.load_state_dict(state_dict = saved)
        for _ in range(50):
            opt_resumed.step()
            sched_resumed.step()
        self.assertAlmostEqual(sched_resumed.get_last_lr()[0], expected_lr, places = 15)

    def test_save_checkpoint_retains_200_400_600_800_lm_and_800_state(self):
        if not (MODEL_DIR / "config.json").exists():
            self.skipTest("需要阶段 1 模型目录中的代码与配置")
        model = tiny_model(device = "cpu", dtype = torch.bfloat16)
        for name, param in model.named_parameters():
            param.requires_grad_(requires_grad = True)
        lm_state = {name: param.detach().cpu() for name, param in language_model_parameters(model = model)}
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            for step in range(100, 801, 100):
                save_checkpoint(
                    output_dir = out_dir,
                    step = step,
                    model = model,
                    info = {"target": "opd-dpo"},
                    trainer_state = {"step": step},
                    keep_trainer_states = 1,
                    language_model = lm_state,
                    keep_language_model_every = 200,
                )
            with_lm = sorted(
                p.name for p in out_dir.glob(pattern = "checkpoint-*")
                if (p / LANGUAGE_MODEL_FILE).is_file()
            )
            with_state = sorted(
                p.name for p in out_dir.glob(pattern = "checkpoint-*")
                if (p / STATE_FILE).is_file()
            )
            with_proj = sorted(
                p.name for p in out_dir.glob(pattern = "checkpoint-*")
                if (p / PROJECTOR_FILE).is_file() and (p / "projector.json").is_file()
            )
            self.assertEqual(with_lm, [
                "checkpoint-0000200",
                "checkpoint-0000400",
                "checkpoint-0000600",
                "checkpoint-0000800",
            ])
            self.assertEqual(with_state, ["checkpoint-0000800"])
            self.assertEqual(len(with_proj), 8)

    def test_language_model_update_syncs_master_to_bf16_on_resume(self):
        if not (MODEL_DIR / "config.json").exists():
            self.skipTest("需要阶段 1 模型目录中的代码与配置")
        model = tiny_model(device = "cpu", dtype = torch.bfloat16)
        for name, param in model.named_parameters():
            param.requires_grad_(requires_grad = True)
        lm_named = language_model_parameters(model = model)
        saved_master = {
            name: (param.detach().to(dtype = torch.float32) + 0.125)
            for name, param in lm_named
        }
        # 故意把模型参数清零，验证 LanguageModelUpdate(..., state = saved_master) 与 copy_to_model() 写回 bf16
        with torch.no_grad():
            for _, param in lm_named:
                param.zero_()
        update = LanguageModelUpdate(
            named_parameters = lm_named,
            projector_params = projector_parameters(model = model),
            options = {
                "language_model_master_weights": "fp32",
                "language_model_grad_dtype": "fp32",
                "language_model_rounding": "nearest",
                "language_model_optimizer_states": "fp32",
            },
            lr = 5e-6,
            language_model_lr = 1e-6,
            weight_decay = 0.0,
            applied = None,
            offload_optimizer = False,
            seed = 1234,
            state = saved_master,
        )
        update.copy_to_model()
        for name, param in lm_named:
            expected = saved_master[name].to(dtype = torch.bfloat16)
            self.assertTrue(torch.equal(input = param.detach(), other = expected), msg = f"{name} 未同步")

    def test_train_main_two_rounds_new_round_cpu(self):
        if not (MODEL_DIR / "config.json").exists():
            self.skipTest("需要阶段 1 模型目录中的代码与配置")
        from transformers import AutoProcessor

        from pipeline.train.check_packing import reference_linear_attention

        with reference_linear_attention(), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processor = AutoProcessor.from_pretrained(pretrained_model_name_or_path = str(MODEL_DIR), trust_remote_code = True)
            model = tiny_model(device = "cpu", dtype = torch.bfloat16)
            for name, param in model.named_parameters():
                trainable = name.startswith("model.audio_projector.") or name.startswith(LANGUAGE_MODEL_PREFIXES)
                param.requires_grad_(requires_grad = trainable)

            def make_opd_dir(sub: str, texts: list[str]) -> Path:
                d = root / sub
                rows = []
                with ArrayShardWriter(directory = d / "raw", suffix = ".ids.i32", dtype = np.int32) as writer:
                    for i, txt in enumerate(texts):
                        gen_ids = [10, 11, 12, 13]
                        shard, offset, length = writer.append(values = gen_ids)
                        rows.append({
                            "sample_id": f"{sub}-{i}",
                            "modality": "text",
                            "thinking": False,
                            "student_content": [{"type": "text", "text": txt}],
                            "teacher_content": [{"type": "text", "text": txt}],
                            "shard": shard,
                            "offset": offset,
                            "length": length,
                        })
                write_jsonl(path = d / "trajectories.jsonl", rows = rows)
                return d

            r1_dir = make_opd_dir(sub = "r1", texts = ["Hello round one.", "Second item one."])
            r2_dir = make_opd_dir(sub = "r2", texts = ["Hello round two.", "Second item two.", "Third item two."])
            out_dir = root / "runs"

            with mock.patch.object(train, "load_model", return_value = (model, processor)):
                code1 = train.main(argv = [
                    "--model-dir", str(MODEL_DIR),
                    "--opd-dir", str(r1_dir),
                    "--opd-loss", "ntp",
                    "--opd-batch-size", "1",
                    "--dpo-per-step", "0",
                    "--output-dir", str(out_dir),
                    "--lr", "5e-6",
                    "--language-model-lr", "1e-6",
                    "--warmup-steps", "2",
                    "--max-steps", "4",
                    "--save-every", "2",
                    "--stop-at-step", "2",
                    "--loss-impl", "chunked",
                    "--no-frozen-check",
                    "--device", "cpu",
                ])
                self.assertEqual(code1, EXIT_STOPPED)
                self.assertTrue((out_dir / "checkpoint-0000002" / STATE_FILE).is_file())

                # 换用全新模型实例与 r2_dir，通过 --resume --new-round 完成第 3..4 步
                model2 = tiny_model(device = "cpu", dtype = torch.bfloat16)
                for name, param in model2.named_parameters():
                    trainable = name.startswith("model.audio_projector.") or name.startswith(LANGUAGE_MODEL_PREFIXES)
                    param.requires_grad_(requires_grad = trainable)
                with mock.patch.object(train, "load_model", return_value = (model2, processor)):
                    code2 = train.main(argv = [
                        "--model-dir", str(MODEL_DIR),
                        "--resume",
                        "--new-round",
                        "--opd-dir", str(r2_dir),
                        "--opd-loss", "ntp",
                        "--opd-batch-size", "1",
                        "--dpo-per-step", "0",
                        "--output-dir", str(out_dir),
                        "--lr", "5e-6",
                        "--language-model-lr", "1e-6",
                        "--warmup-steps", "2",
                        "--max-steps", "4",
                        "--save-every", "2",
                        "--stop-at-step", "4",
                        "--loss-impl", "chunked",
                        "--no-frozen-check",
                        "--device", "cpu",
                    ])
                self.assertEqual(code2, 0)
                self.assertTrue((out_dir / "checkpoint-0000004" / STATE_FILE).is_file())
                log_rows = [json.loads(s = line) for line in (out_dir / "train_log.jsonl").read_text(encoding = "utf-8").splitlines() if line.strip()]
                self.assertEqual([r["step"] for r in log_rows], [1, 2, 3, 4])


class RolloutRefAndUnseededStatsTest(unittest.TestCase):
    """验证 rollout.py 的 --ref-language-model / --ref-projector 解析与 unseeded_timeline 统计。"""

    def test_ref_weight_args_and_unseeded_timeline_stats(self):
        args = rollout.parse_args(argv = [
            "--manifest", "m.jsonl",
            "--model-dir", "md",
            "--language-model", "cur_lm.safetensors",
            "--projector", "cur_proj.safetensors",
            "--ref-language-model", "ref_lm.safetensors",
            "--ref-projector", "ref_proj.safetensors",
            "--out-dir", "out",
            "--export-dir", "exp",
            "--job-dir", "job",
            "--docker-home", "home",
            "--max-tokens", "81920",
            "--raw-policy-sampling",
        ])
        self.assertEqual(args.ref_language_model, Path("ref_lm.safetensors"))
        self.assertEqual(args.ref_projector, Path("ref_proj.safetensors"))

        class DummyTokenizer:
            def decode(self, token_ids, skip_special_tokens = True):
                del skip_special_tokens
                return "".join(chr(t) for t in token_ids)

        def encode(text: str) -> list[int]:
            return [ord(ch) for ch in text]

        items = [
            {"sample_id": "p5-seeded", "pool": 5, "task_group": "5A", "seed_think_prefix": True},
            {"sample_id": "p5-unseeded-hit", "pool": 5, "task_group": "5A", "seed_think_prefix": False},
            {"sample_id": "p5-unseeded-miss", "pool": 5, "task_group": "5B", "seed_think_prefix": False},
            {"sample_id": "p5-unseeded-hit2", "task_group": "5B", "seed_think_prefix": False},
            {"sample_id": "p4-other", "pool": 4, "seed_think_prefix": False},
        ]
        items_by_id = {r["sample_id"]: r for r in items}
        traj_rows = [{"sample_id": r["sample_id"]} for r in items]
        clean_by_id = {
            "p5-seeded": {"gen_ids": encode("1. [0.0, 1.0): ok</think>ans")},
            "p5-unseeded-hit": {"gen_ids": encode("1. [0.0, 2.0): hello</think>hello")},
            "p5-unseeded-miss": {"gen_ids": encode("Wait, let me summarize directly.</think>summary")},
            # 正文中含 1. [ 但 <think> 内不含时，只看 <think> 部分应判为未触发
            "p5-unseeded-hit2": {"gen_ids": encode("First I hear speech.</think>1. [0.0, 1.0): leaked")},
            "p4-other": {"gen_ids": encode("1. [0.0, 1.0): p4</think>ans")},
        }
        stats = rollout.compute_unseeded_timeline_stats(
            traj_rows = traj_rows,
            items_by_id = items_by_id,
            clean_by_id = clean_by_id,
            tokenizer = DummyTokenizer(),
        )
        self.assertEqual(stats, {"total": 3, "triggered": 1, "rate": 0.3333})

    def test_run_rollout_uses_ref_weights_for_dpo_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.jsonl"
            out_dir = root / "out"
            write_jsonl(path = manifest, rows = [{
                "sample_id": "s1",
                "pool": 5,
                "task_group": "5A",
                "modality": "text",
                "thinking": True,
                "seed_think_prefix": False,
                "student_content": [{"type": "text", "text": "q"}],
                "teacher_content": [{"type": "text", "text": "q"}],
            }])

            class FakeTokenizer:
                def decode(self, token_ids, skip_special_tokens = True):
                    del skip_special_tokens
                    return "1. [0.0, 1.0): ok</think>done" if token_ids[-1] == 2 else "loop"

            class FakePrompter:
                def __init__(self, model_dir):
                    del model_dir
                    self.tokenizer = FakeTokenizer()
                    self.processor = SimpleNamespace(apply_chat_template = lambda **kw: "prompt")

                def render(self, content, thinking, system = None):
                    del content, thinking, system
                    return "prompt"

                def ids(self, text):
                    del text
                    return [10, 11]

                def expected_len(self, ids, content):
                    del content
                    return len(ids)

            call_idx = {"n": 0}

            def fake_run_mm_job(**kwargs):
                del kwargs
                call_idx["n"] += 1
                if call_idx["n"] == 1:
                    return ({0: {"token_ids": [1, 2, 3, 4], "finish_reason": "loop", "loop_kind": "near", "loop_onset": 1}}, {})
                return ({0: {"token_ids": [1, 2], "finish_reason": "stop"}}, {})

            captured = {}

            def fake_score_dpo_ref_lp(**kwargs):
                captured.update(kwargs)
                return [{"sample_id": "s1"}]

            args = rollout.parse_args(argv = [
                "--manifest", str(manifest),
                "--model-dir", "md",
                "--language-model", "cur_lm.safetensors",
                "--projector", "cur_proj.safetensors",
                "--ref-language-model", "anchor_lm.safetensors",
                "--ref-projector", "anchor_proj.safetensors",
                "--out-dir", str(out_dir),
                "--export-dir", str(root / "exp"),
                "--job-dir", str(root / "job"),
                "--docker-home", str(root / "home"),
                "--max-tokens", "128",
                "--raw-policy-sampling",
            ])
            with (
                mock.patch.object(rollout.mm_local, "Prompter", FakePrompter),
                mock.patch.object(rollout.mm_vllm, "prepare_export", return_value = root / "exp"),
                mock.patch.object(rollout.mm_vllm, "remove_export"),
                mock.patch.object(rollout, "stop_ids_of", return_value = [248046]),
                mock.patch.object(rollout.mm_vllm, "run_mm_job", side_effect = fake_run_mm_job),
                mock.patch.object(rollout, "score_dpo_ref_lp", side_effect = fake_score_dpo_ref_lp),
            ):
                summary = rollout.run_rollout(args = args, log = lambda msg: None)

            self.assertEqual(captured["language_model"], Path("anchor_lm.safetensors"))
            self.assertEqual(captured["projector"], Path("anchor_proj.safetensors"))
            self.assertEqual(summary["unseeded_timeline"], {"total": 1, "triggered": 1, "rate": 1.0})


class PrepareT84InvariantsTest(unittest.TestCase):
    """验证 prepare_t84.py 的 3,200 题 8 小轮分层拆分、CJK 纯度、80%/20% 退火与零视频重合不变量。"""

    def _synthetic_eval_180(self) -> list[dict]:
        rows = []
        idx = 0
        # CJK 60
        for lang in ("zh", "ja", "ko"):
            for _ in range(12):
                idx += 1
                rows.append({"sample_id": f"e-{idx}", "pool": 4, "task_group": "4", "lang": lang, "media_type": "av", "source_dir": "vript", "clip_id": f"eval_c_{idx}"})
            for j in range(5):
                idx += 1
                rows.append({"sample_id": f"e-{idx}", "pool": 5, "task_group": "5A", "lang": lang, "media_type": "av", "source_dir": "vript", "clip_id": f"eval_c_{idx}"})
            for _ in range(3):
                idx += 1
                rows.append({"sample_id": f"e-{idx}", "pool": 5, "task_group": "5B", "lang": lang, "media_type": "av", "source_dir": "multivent", "clip_id": f"eval_c_{idx}"})
        # en 30
        for _ in range(18):
            idx += 1
            rows.append({"sample_id": f"e-{idx}", "pool": 4, "task_group": "4", "lang": "en", "media_type": "av", "source_dir": "finevideo", "clip_id": f"eval_e_{idx}"})
        for _ in range(6):
            idx += 1
            rows.append({"sample_id": f"e-{idx}", "pool": 5, "task_group": "5A", "lang": "en", "media_type": "av", "source_dir": "finevideo", "clip_id": f"eval_e_{idx}"})
        for _ in range(6):
            idx += 1
            rows.append({"sample_id": f"e-{idx}", "pool": 5, "task_group": "5B", "lang": "en", "media_type": "av", "source_dir": "finevideo", "clip_id": f"eval_e_{idx}"})
        # other 90
        for lang in ("ru", "es", "pt", "de", "fr", "it"):
            for _ in range(4):
                idx += 1
                rows.append({"sample_id": f"e-{idx}", "pool": 5, "task_group": "5A", "lang": lang, "media_type": "av", "source_dir": "avspeech", "clip_id": f"eval_o_{idx}"})
        for _ in range(12):
            idx += 1
            rows.append({"sample_id": f"e-{idx}", "pool": 5, "task_group": "5B", "lang": "ru", "media_type": "av", "source_dir": "multivent", "clip_id": f"eval_o_{idx}"})
        for j in range(54):
            idx += 1
            lang = ("ru", "es", "ar", "de", "vi", "fr")[j % 6]
            rows.append({"sample_id": f"e-{idx}", "pool": 4, "task_group": "4", "lang": lang, "media_type": "av", "source_dir": "multivent", "clip_id": f"eval_o_{idx}"})
        return rows

    def _synthetic_train_3200(self) -> list[dict]:
        langs18 = ("zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es", "it", "id", "ms", "th", "vi", "fil", "ar", "tr", "fa")
        langs10 = ("zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es", "it")
        cjk = ("zh", "ja", "ko")
        rows = []
        # Pool 1: 640
        for i in range(640):
            rows.append({
                "sample_id": f"p1-{i:04d}",
                "pool": 1,
                "source_kind": "stem_meta" if i < 320 else "replay",
                "lang": langs18[i % 18],
                "thinking": (i % 2 == 0),
                "modality": "text",
            })
        # Pool 2: 640
        for i in range(640):
            sk = "v2b_real" if i < 320 else ("tts_free_chat" if i < 480 else "tts_stem_oral")
            rows.append({
                "sample_id": f"p2-{i:04d}",
                "pool": 2,
                "source_kind": sk,
                "lang": langs18[i % 18],
                "thinking": (i % 2 == 0),
                "modality": "audio",
            })
        # Pool 3: 480 (336 image + 144 silent video)
        for i in range(336):
            dom = ("natural", "ocr", "stem")[i % 3]
            rows.append({
                "sample_id": f"p3-img-{i:04d}",
                "pool": 3,
                "media_type": "image",
                "image_domain": dom,
                "lang": langs18[i % 18],
                "thinking": (i % 2 == 0),
                "modality": "image",
            })
        for i in range(144):
            rows.append({
                "sample_id": f"p3-vid-{i:04d}",
                "pool": 3,
                "media_type": "video",
                "lang": langs18[i % 18],
                "thinking": (i % 2 == 0),
                "modality": "video",
                "source_dir": "vript",
                "clip_id": f"train_p3_{i}",
            })
        # Pool 4: 640 strictly CJK
        for i in range(640):
            rows.append({
                "sample_id": f"p4-{i:04d}",
                "pool": 4,
                "task_group": "4",
                "media_type": "av",
                "lang": cjk[i % 3],
                "thinking": (i % 2 == 0),
                "modality": "av",
                "source_dir": "vript",
                "clip_id": f"train_p4_{i}",
            })
        # Pool 5A: 240 audio + 240 CJK av
        for i in range(240):
            rows.append({
                "sample_id": f"p5a-aud-{i:04d}",
                "pool": 5,
                "task_group": "5A",
                "media_type": "audio",
                "lang": langs10[i % 10],
                "thinking": True,
                "split_mode": "pause_clause" if i % 2 == 0 else "arbitrary_word",
                "modality": "audio",
            })
        for i in range(240):
            rows.append({
                "sample_id": f"p5a-av-{i:04d}",
                "pool": 5,
                "task_group": "5A",
                "media_type": "av",
                "lang": cjk[i % 3],
                "thinking": True,
                "split_mode": "pause_clause" if i % 2 == 0 else "arbitrary_word",
                "modality": "av",
                "source_dir": "vript",
                "clip_id": f"train_5a_{i}",
            })
        # Pool 5B: 160 audio + 160 CJK av
        p5b_aud_langs = ("en", "ko", "ru", "zh", "ja", "es")
        for i in range(160):
            rows.append({
                "sample_id": f"p5b-aud-{i:04d}",
                "pool": 5,
                "task_group": "5B",
                "media_type": "audio",
                "lang": p5b_aud_langs[i % 6],
                "thinking": True,
                "modality": "audio",
                "source_dir": "multivent",
                "clip_id": f"train_5b_aud_{i}",
            })
        for i in range(160):
            lang = "zh" if i < 54 else ("ko" if i < 108 else "ja")
            rows.append({
                "sample_id": f"p5b-av-{i:04d}",
                "pool": 5,
                "task_group": "5B",
                "media_type": "av",
                "lang": lang,
                "thinking": True,
                "modality": "av",
                "source_dir": "vript",
                "clip_id": f"train_5b_av_{i}",
            })
        return rows

    def test_stratified_8_rounds_cjk_only_and_zero_overlap(self):
        eval_rows = self._synthetic_eval_180()
        train_rows = self._synthetic_train_3200()
        inv = prepare_t84.verify_t84_raw_invariants(eval_rows = eval_rows, train_rows = train_rows)
        self.assertEqual(inv["overlap"], 0)

        rounds = prepare_t84.split_into_8_rounds(items_3200 = train_rows, seed = 1234)
        self.assertEqual(len(rounds), 8)

        total_p5_true = 0
        total_p5_false = 0
        for r_idx, r_rows in enumerate(rounds, start = 1):
            self.assertEqual(len(r_rows), 400)
            self.assertEqual(sum(1 for r in r_rows if r["pool"] == 1), 80)
            self.assertEqual(sum(1 for r in r_rows if r["pool"] == 2), 80)
            self.assertEqual(sum(1 for r in r_rows if r["pool"] == 3), 60)
            self.assertEqual(sum(1 for r in r_rows if r["pool"] == 4), 80)
            self.assertEqual(sum(1 for r in r_rows if r.get("task_group") == "5A"), 60)
            self.assertEqual(sum(1 for r in r_rows if r.get("task_group") == "5B"), 40)

            for r in r_rows:
                if r["pool"] in (1, 2, 3, 4):
                    self.assertFalse(r["seed_think_prefix"])
                if r["pool"] == 4:
                    self.assertIn(r["lang"], ("zh", "ja", "ko"))
                if r["pool"] == 5 and r["media_type"] == "av":
                    self.assertIn(r["lang"], ("zh", "ja", "ko"))

            p5 = [r for r in r_rows if r["pool"] == 5]
            if r_idx <= 6:
                self.assertTrue(all(r["seed_think_prefix"] for r in p5))
            elif r_idx == 7:
                self.assertEqual(sum(1 for r in p5[:40] if r["seed_think_prefix"]), 40)
                self.assertEqual(sum(1 for r in p5[:40] if r["task_group"] == "5A"), 24)
                self.assertEqual(sum(1 for r in p5[:40] if r["task_group"] == "5B"), 16)
                self.assertEqual(sum(1 for r in p5[40:] if not r["seed_think_prefix"]), 60)
                self.assertEqual(sum(1 for r in p5[40:] if r["task_group"] == "5A"), 36)
                self.assertEqual(sum(1 for r in p5[40:] if r["task_group"] == "5B"), 24)
            else:
                self.assertTrue(all(not r["seed_think_prefix"] for r in p5))

            total_p5_true += sum(1 for r in p5 if r["seed_think_prefix"])
            total_p5_false += sum(1 for r in p5 if not r["seed_think_prefix"])

        self.assertEqual(total_p5_true, 640)
        self.assertEqual(total_p5_false, 160)

        # 验证重合或非 CJK 混入必抛 AssertionError
        bad_overlap = list(train_rows)
        bad_overlap[-1] = {**bad_overlap[-1], "source_dir": eval_rows[0]["source_dir"], "clip_id": eval_rows[0]["clip_id"]}
        with self.assertRaises(AssertionError):
            prepare_t84.verify_t84_raw_invariants(eval_rows = eval_rows, train_rows = bad_overlap)

        bad_lang = list(train_rows)
        p4_pos = next(i for i, r in enumerate(bad_lang) if r["pool"] == 4)
        bad_lang[p4_pos] = {**bad_lang[p4_pos], "lang": "en"}
        with self.assertRaises(AssertionError):
            prepare_t84.verify_t84_raw_invariants(eval_rows = eval_rows, train_rows = bad_lang)

    def test_build_pool5_item_granularities_and_v2_prompt(self):
        row_5a = {
            "sample_id": "t84-5a-demo",
            "pool": 5,
            "task_group": "5A",
            "media_type": "audio",
            "lang": "en",
            "duration_s": 10.0,
            "num_samples": 160000,
            "audio_path": "/tmp/a.flac",
            "split_mode": "pause_clause",
            "question_style": "verbatim_explicit",
            "source_transcript": "First check the dial. Then open the main valve.",
        }
        aligned_5a = {
            "tokens": [
                {"word": "First", "start": 0.4, "end": 0.8},
                {"word": "check", "start": 0.9, "end": 1.3},
                {"word": "the", "start": 1.4, "end": 1.6},
                {"word": "dial", "start": 1.7, "end": 2.2},
                {"word": "Then", "start": 5.0, "end": 5.4},
                {"word": "open", "start": 5.5, "end": 5.9},
                {"word": "the", "start": 6.0, "end": 6.2},
                {"word": "main", "start": 6.3, "end": 6.7},
                {"word": "valve", "start": 6.8, "end": 7.3},
            ],
        }
        built_5a = prepare_t84.build_pool5_item(row = row_5a, aligned = aligned_5a, seed = 1234)
        self.assertEqual(built_5a["granularity"], "B_word")
        self.assertIn("What you heard:", built_5a["teacher_content"][0]["text"])
        self.assertIsNone(built_5a["system"])

        row_5b = {
            "sample_id": "t84-5b-demo",
            "pool": 5,
            "task_group": "5B",
            "media_type": "av",
            "lang": "zh",
            "duration_s": 140.0,
            "num_samples": 2240000,
            "av_source_path": "/tmp/v.mp4",
            "av_prep": {"frames": "/tmp/f.npy", "audio": "/tmp/a.npy", "meta": "/tmp/m.json"},
            "av_tokens": 300,
            "video_frames": "/tmp/f.npy",
            "video_meta": {"total_num_frames": 280, "fps": 2.0, "duration": 140.0, "width": 320, "height": 240, "frames_indices": [0, 1]},
            "source_transcript": "第一句介绍风力发电机选址原则。第二句跨过第一分钟说明海上桩基防腐涂层工艺。第三句补充维护船只调度周期。",
        }
        aligned_5b = {
            "tokens": (
                [{"word": ch, "start": 2.0 + i * 2.5, "end": 3.5 + i * 2.5} for i, ch in enumerate("第一句介绍风力发电机选址原则")]
                + [{"word": ch, "start": 52.0 + i * 2.2, "end": 53.5 + i * 2.2} for i, ch in enumerate("第二句跨过第一分钟说明海上桩基防腐涂层工艺")]
                + [{"word": ch, "start": 105.0 + i * 1.8, "end": 106.2 + i * 1.8} for i, ch in enumerate("第三句补充维护船只调度周期")]
            ),
        }
        built_5b = prepare_t84.build_pool5_item(row = row_5b, aligned = aligned_5b, seed = 1234)
        self.assertEqual(built_5b["granularity"], "A_clause")
        self.assertIn("你听到的内容：", built_5b["teacher_content"][1]["text"])
        self.assertEqual([p["type"] for p in built_5b["teacher_content"]], ["video", "text"])

    def test_5b_av_adaptive_quota_when_ja_is_scarce(self):
        cands_5b = {
            "ja": [
                {"source_dir": "s", "source": "s", "clip_id": f"ja-{i}", "lang": "ja", "duration": 150.0, "transcript": "ja tx"}
                for i in range(20)
            ],
            "zh": [
                {"source_dir": "s", "source": "s", "clip_id": f"zh-{i}", "lang": "zh", "duration": 150.0, "transcript": "zh tx"}
                for i in range(120)
            ],
            "ko": [
                {"source_dir": "s", "source": "s", "clip_id": f"ko-{i}", "lang": "ko", "duration": 150.0, "transcript": "ko tx"}
                for i in range(120)
            ],
            # 非 CJK 语种绝对不能被 5B av 抽走
            "en": [
                {"source_dir": "s", "source": "s", "clip_id": f"en-{i}", "lang": "en", "duration": 150.0, "transcript": "en tx"}
                for i in range(50)
            ],
        }

        def make_fake_mat(fail_ids: set[str]):
            def _fn(cand: dict) -> dict | None:
                if cand["clip_id"] in fail_ids:
                    return None
                return {
                    "sample_id": f"5b-av-{cand['clip_id']}",
                    "pool": 5,
                    "task_group": "5B",
                    "media_type": "av",
                    "lang": cand["lang"],
                    "clip_id": cand["clip_id"],
                    "source_dir": cand["source_dir"],
                }
            return _fn

        # 场景 1：20 条 ja 全部可解码时取 int(20 * 0.85) = 17 条，留 3 条备用，缺口 143 分给 zh=72, ko=71
        used_vkeys_1: set[tuple[str, str]] = set()
        used_cids_1: set[str] = set()
        picked_1 = prepare_t84.select_5b_av_adaptive(
            cands_5b = cands_5b,
            used_video_keys = used_vkeys_1,
            used_clip_ids = used_cids_1,
            rng = random.Random(x = 1234),
            materialize_fn = make_fake_mat(fail_ids = set()),
            workers = 2,
            target_total = 160,
        )
        self.assertEqual(len(picked_1), 160)
        by_lang_1 = Counter(r["lang"] for r in picked_1)
        self.assertEqual(dict(by_lang_1), {"zh": 72, "ko": 71, "ja": 17})
        unused_ja_1 = [c for c in cands_5b["ja"] if c["clip_id"] not in used_cids_1]
        self.assertEqual(len(unused_ja_1), 3)

        # 场景 2：20 条 ja 中 6 条解码失败（只够产出 14 < 17），自动将 146 缺口平分为 zh=73, ko=73 且不抛异常
        used_vkeys_2: set[tuple[str, str]] = set()
        used_cids_2: set[str] = set()
        picked_2 = prepare_t84.select_5b_av_adaptive(
            cands_5b = cands_5b,
            used_video_keys = used_vkeys_2,
            used_clip_ids = used_cids_2,
            rng = random.Random(x = 1234),
            materialize_fn = make_fake_mat(fail_ids = {f"ja-{i}" for i in range(6)}),
            workers = 2,
            target_total = 160,
        )
        self.assertEqual(len(picked_2), 160)
        by_lang_2 = Counter(r["lang"] for r in picked_2)
        self.assertEqual(dict(by_lang_2), {"zh": 73, "ko": 73, "ja": 14})

    def test_pool4_upper_bound_excludes_exact_90s(self):
        # 构造 exact 90.0s 的稀缺 CJK 视频（应被 Pool 4 < 90.0 排除），其余均为 40.0s
        video_rows = []
        for lang, n_40 in (("zh", 240), ("ja", 240), ("ko", 240)):
            if lang == "zh":
                tx_body = "这是一段清晰的中文视频对白测试转写内容，用于检查时长边界条件。" * 4
            elif lang == "ja":
                tx_body = "これは音声と映像の境界条件を確認するための明確な日本語字幕テストです。" * 4
            else:
                tx_body = "이것은 오디오 및 비디오 길이 경계 조건을 확인하기 위한 명확한 한국어 테스트 문장입니다. " * 4
            video_rows.append({
                "source_dir": "s",
                "source": "s",
                "clip_id": f"{lang}-exact-90",
                "lang": lang,
                "duration": 90.0,
                "transcript": tx_body,
                "video_path": Path("/tmp/v.mp4"),
                "audio_path": Path("/tmp/a.mp4"),
            })
            for i in range(n_40):
                video_rows.append({
                    "source_dir": "s",
                    "source": "s",
                    "clip_id": f"{lang}-ok-{i}",
                    "lang": lang,
                    "duration": 40.0,
                    "transcript": tx_body,
                    "video_path": Path("/tmp/v.mp4"),
                    "audio_path": Path("/tmp/a.mp4"),
                })

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def fake_mat(cand, sid, pool, task_group, thinking, out_dir, model_dir, tmp_dir, extra = None):
                del out_dir, model_dir, tmp_dir
                return {
                    "sample_id": sid,
                    "pool": pool,
                    "task_group": task_group,
                    "media_type": "av",
                    "lang": cand["lang"],
                    "thinking": thinking,
                    "source_dir": cand["source_dir"],
                    "source": cand["source"],
                    "clip_id": cand["clip_id"],
                    "duration_s": cand["duration"],
                    **(extra or {}),
                }

            with mock.patch.object(prepare_t84, "_materialize_av_record", side_effect = fake_mat):
                main_rows, res_rows = prepare_t84._prepare_train_pool_4(
                    video_rows = video_rows,
                    media_dir = root,
                    model_dir = Path("m"),
                    tmp_dir = root,
                    rng = random.Random(x = 1),
                    used_video_keys = set(),
                    used_clip_ids = set(),
                    workers = 2,
                )
        self.assertEqual(len(main_rows), 640)
        self.assertGreaterEqual(len(res_rows), 64)
        all_cids = {r["clip_id"] for r in main_rows + res_rows}
        self.assertNotIn("zh-exact-90", all_cids)
        self.assertNotIn("ja-exact-90", all_cids)
        self.assertNotIn("ko-exact-90", all_cids)

    def test_substitute_failed_items_exact_5a_5b_buckets_and_split_rounds(self):
        full_train = self._synthetic_train_3200()
        drop_sids = {
            "p1-0000", "p1-0001", "p1-0320",
            "p2-0000", "p2-0321", "p2-0480",
            "p3-img-0000", "p3-img-0001", "p3-vid-0000",
            "p4-0000", "p4-0001", "p4-0002",
            "p5a-aud-0000", "p5a-aud-0001", "p5a-av-0000", "p5a-av-0001",
            "p5b-aud-0000", "p5b-aud-0001", "p5b-av-0000",
        }
        partial_built = [r for r in full_train if r["sample_id"] not in drop_sids]

        # 构造覆盖 1, 2, 3, 4, 5A, 5B 全部细分桶及多种 media_type 的备用池（故意使 5A 备用多于 5B，验证绝不串桶）
        reserves = []
        for idx in range(10):
            reserves.append({"sample_id": f"res-p1-{idx}", "pool": 1, "source_kind": "stem_meta", "lang": "en", "thinking": (idx % 2 == 0), "modality": "text", "is_reserve": True})
            reserves.append({"sample_id": f"res-p2-{idx}", "pool": 2, "source_kind": "v2b_real" if idx < 5 else "tts_stem_oral", "lang": "en", "thinking": (idx % 2 == 0), "modality": "audio", "is_reserve": True})
            reserves.append({
                "sample_id": f"res-p3-{idx}",
                "pool": 3,
                "media_type": "image" if idx < 6 else "video",
                "image_domain": "natural" if idx < 6 else None,
                "lang": "en",
                "thinking": (idx % 2 == 0),
                "modality": "image" if idx < 6 else "video",
                "source_dir": "vript",
                "clip_id": f"res_p3_{idx}",
                "is_reserve": True,
            })
            reserves.append({
                "sample_id": f"res-p4-{idx}",
                "pool": 4,
                "task_group": "4",
                "media_type": "av",
                "lang": ("zh", "ja", "ko")[idx % 3],
                "thinking": (idx % 2 == 0),
                "modality": "av",
                "source_dir": "vript",
                "clip_id": f"res_p4_{idx}",
                "is_reserve": True,
            })
        for idx in range(12):
            reserves.append({
                "sample_id": f"res-5a-{idx}",
                "pool": 5,
                "task_group": "5A",
                "media_type": "audio" if idx < 6 else "av",
                "lang": "en" if idx < 6 else ("zh", "ja", "ko")[idx % 3],
                "thinking": True,
                "split_mode": "pause_clause",
                "modality": "audio" if idx < 6 else "av",
                "source_dir": "vript",
                "clip_id": f"res_5a_{idx}",
                "is_reserve": True,
            })
        for idx in range(6):
            reserves.append({
                "sample_id": f"res-5b-{idx}",
                "pool": 5,
                "task_group": "5B",
                "media_type": "audio" if idx < 3 else "av",
                "lang": "ru" if idx < 3 else ("zh", "ko")[idx % 2],
                "thinking": True,
                "modality": "audio" if idx < 3 else "av",
                "source_dir": "multivent",
                "clip_id": f"res_5b_{idx}",
                "is_reserve": True,
            })

        repaired = prepare_t84._substitute_failed_items(
            built_items = partial_built,
            expected_counts = prepare_t84.TRAIN_EXPECTED_BUCKETS,
            reserve_built = reserves,
            raw_items = full_train,
        )
        bucket_counts = Counter(prepare_t84.bucket_key_of(item = r) for r in repaired)
        self.assertEqual(dict(bucket_counts), prepare_t84.TRAIN_EXPECTED_BUCKETS)
        self.assertEqual(sum(1 for r in repaired if r.get("task_group") == "5A" and r["media_type"] == "audio"), 240)
        self.assertEqual(sum(1 for r in repaired if r.get("task_group") == "5A" and r["media_type"] == "av"), 240)
        self.assertEqual(sum(1 for r in repaired if r.get("task_group") == "5B" and r["media_type"] == "audio"), 160)
        self.assertEqual(sum(1 for r in repaired if r.get("task_group") == "5B" and r["media_type"] == "av"), 160)
        rounds = prepare_t84.split_into_8_rounds(items_3200 = repaired, seed = 1234)
        self.assertEqual(len(rounds), 8)
        self.assertEqual(sum(len(r) for r in rounds), 3200)

        # 同时验证 eval_av_180 按 (eval_slice, task_group) 精确替补
        eval_180 = self._synthetic_eval_180()
        for row in eval_180:
            if row["lang"] in ("zh", "ja", "ko"):
                row["eval_slice"] = "in_domain_cjk"
            elif row["lang"] == "en":
                row["eval_slice"] = "ood_en"
            else:
                row["eval_slice"] = "ood_other"
        eval_partial = [r for r in eval_180 if r["sample_id"] not in (eval_180[0]["sample_id"], eval_180[-1]["sample_id"])]
        eval_reserves = [
            {**eval_180[0], "sample_id": "e-res-0", "clip_id": "e_res_0", "is_reserve": True},
            {**eval_180[-1], "sample_id": "e-res-1", "clip_id": "e_res_1", "is_reserve": True},
        ]
        eval_repaired = prepare_t84._substitute_failed_items(
            built_items = eval_partial,
            expected_counts = prepare_t84.EVAL_EXPECTED_BUCKETS,
            reserve_built = eval_reserves,
            raw_items = eval_180,
        )
        self.assertEqual(
            dict(Counter(prepare_t84.eval_bucket_key_of(item = r) for r in eval_repaired)),
            prepare_t84.EVAL_EXPECTED_BUCKETS,
        )

    def test_prepare_raw_per_pool_cache_and_eval_reserve_topup(self):
        eval_rows = self._synthetic_eval_180()
        for r in eval_rows:
            if r["lang"] in ("zh", "ja", "ko"):
                r["eval_slice"] = "in_domain_cjk"
            elif r["lang"] == "en":
                r["eval_slice"] = "ood_en"
            else:
                r["eval_slice"] = "ood_other"
        train_rows = self._synthetic_train_3200()

        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp)
            raw_dir = out_root / "raw"
            raw_dir.mkdir(parents = True, exist_ok = True)
            write_jsonl(path = raw_dir / "eval_av_180_raw.jsonl", rows = eval_rows)
            # 模拟旧缓存：eval_av_180_reserve 只有 Pool 4，缺少 5A/5B
            write_jsonl(
                path = raw_dir / "eval_av_180_reserve.jsonl",
                rows = [{"sample_id": "e-res-p4-1", "pool": 4, "task_group": "4", "eval_slice": "in_domain_cjk", "lang": "zh", "clip_id": "er1", "source_dir": "vript"}],
            )
            for pid in (1, 2, 3, 4):
                p_main = [r for r in train_rows if r["pool"] == pid]
                write_jsonl(path = raw_dir / f"pool_{pid}_raw.jsonl", rows = p_main)
                write_jsonl(path = raw_dir / f"pool_{pid}_reserve.jsonl", rows = [])

            p5_main = [r for r in train_rows if r["pool"] == 5]
            topup_calls = {"n": 0}
            p14_calls = {"n": 0}

            def fake_topup(**kwargs):
                topup_calls["n"] += 1
                res = list(kwargs["existing_reserve"])
                for sl, tg in prepare_t84.EVAL_RESERVE_TARGETS:
                    need = prepare_t84.EVAL_RESERVE_TARGETS[(sl, tg)] - sum(1 for r in res if r.get("eval_slice") == sl and str(r.get("task_group")) == tg)
                    for i in range(max(0, need)):
                        res.append({
                            "sample_id": f"e-topup-{sl}-{tg}-{i}",
                            "pool": 4 if tg == "4" else 5,
                            "task_group": tg,
                            "eval_slice": sl,
                            "lang": "zh" if sl == "in_domain_cjk" else ("en" if sl == "ood_en" else "ru"),
                            "clip_id": f"topup_{sl}_{tg}_{i}",
                            "source_dir": "vript",
                            "is_reserve": True,
                        })
                return res

            def fail_if_called(**kwargs):
                del kwargs
                p14_calls["n"] += 1
                raise AssertionError("已缓存分池不应重跑")

            empty_excl = {"replay_ids": set(), "v2b_ids": set(), "video_keys": set(), "clip_ids": set(), "stem_keys": set()}
            args = prepare_t84.parse_args(argv = ["prepare-raw", "--out-root", str(out_root)])
            with (
                mock.patch.object(prepare_t84, "load_t84_exclusions", return_value = empty_excl),
                mock.patch.object(prepare_t84, "_collect_all_video_rows", return_value = []),
                mock.patch.object(prepare_t84.prepare_pools, "_collect_v2b_buckets", return_value = {}),
                mock.patch.object(prepare_t84, "_top_up_eval_reserve", side_effect = fake_topup),
                mock.patch.object(prepare_t84, "_prepare_train_pool_1", side_effect = fail_if_called),
                mock.patch.object(prepare_t84, "_prepare_train_pool_2", side_effect = fail_if_called),
                mock.patch.object(prepare_t84, "_prepare_train_pool_3", side_effect = fail_if_called),
                mock.patch.object(prepare_t84, "_prepare_train_pool_4", side_effect = fail_if_called),
                mock.patch.object(prepare_t84, "_prepare_train_pool_5", return_value = (p5_main, [])),
            ):
                summary = prepare_t84._cmd_prepare_raw(args = args)

            self.assertEqual(topup_calls["n"], 1)
            self.assertEqual(p14_calls["n"], 0)
            self.assertEqual(summary["invariants"]["train_total"], 3200)
            self.assertTrue((raw_dir / "pool_5_raw.jsonl").is_file())
            self.assertTrue((raw_dir / "pools_3200_raw.jsonl").is_file())
            self.assertTrue((raw_dir / "raw_summary.json").is_file())


class RunT84DriverAndEvalTest(unittest.TestCase):
    """验证 run_t84.py 8 轮指令构造、归档校验与 eval_av_180 打分切片。"""

    def test_train_rounds_dry_run_commands_and_archive(self):
        args = run_t84.parse_args(argv = [
            "train-rounds",
            "--rounds-dir", "/tmp/rounds",
            "--work-rounds-dir", "/tmp/work_rounds",
            "--output-dir", "/tmp/out",
            "--archive-run-dir", "/tmp/archive",
            "--dry-run",
        ])
        res = run_t84.run_train_rounds(args = args)
        self.assertEqual(len(res["rounds"]), 8)
        r1 = res["rounds"][0]
        r2 = res["rounds"][1]
        self.assertIn("--init-checkpoint", r1["train_cmd"])
        self.assertNotIn("--new-round", r1["train_cmd"])
        self.assertIn("--resume", r2["train_cmd"])
        self.assertIn("--new-round", r2["train_cmd"])
        self.assertIn("--stop-at-step", r2["train_cmd"])
        self.assertEqual(r2["train_cmd"][r2["train_cmd"].index("--stop-at-step") + 1], "200")
        self.assertIn("--ref-language-model", r2["rollout_cmd"])
        self.assertIn("--ref-projector", r2["rollout_cmd"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "runs" / "checkpoint-0000200"
            ckpt.mkdir(parents = True)
            for fname in run_t84.ARCHIVE_FILES:
                (ckpt / fname).write_bytes(data = f"data-{fname}".encode("utf-8"))
            arch = root / "archive"
            synced = run_t84.sync_archive_checkpoint(ckpt_dir = ckpt, archive_run_dir = arch)
            for fname in run_t84.ARCHIVE_FILES:
                self.assertEqual(synced["sizes"][fname], (arch / "checkpoint-0000200" / fname).stat().st_size)

    def test_eval_av180_scoring_and_markdown(self):
        items = [
            {
                "sample_id": "cjk-p4",
                "pool": 4,
                "task_group": "4",
                "lang": "zh",
                "question": "画面中发生了什么？",
                "cascade_ref": {"think": "他拿起了桌上的扳手", "nothink": "他拿起了桌上的扳手"},
            },
            {
                "sample_id": "en-5a",
                "pool": 5,
                "task_group": "5A",
                "lang": "en",
                "q": {
                    "first": 1,
                    "last": 3,
                    "start": 1.0,
                    "end": 3.0,
                    "tokens": [
                        {"word": "Before", "start": 0.1, "end": 0.5},
                        {"word": "open", "start": 1.2, "end": 1.6},
                        {"word": "main", "start": 1.7, "end": 2.1},
                        {"word": "valve", "start": 2.2, "end": 2.8},
                        {"word": "now", "start": 3.5, "end": 3.9},
                    ],
                },
            },
            {
                "sample_id": "other-5b",
                "pool": 5,
                "task_group": "5B",
                "lang": "ru",
                "t_a": 10.0,
                "t_b": 40.0,
                "envelope_text": "Он подробно рассказал о новом проекте и важных деталях",
            },
        ]
        preds = [
            {"sample_id": "cjk-p4", "raw_text": "<think>\n思考过程\n</think>\n他拿起了桌上的扳手", "finish_reason": "stop", "new_tokens": 20},
            {"sample_id": "en-5a", "raw_text": "<think>\n1. [0.0, 3.0): open main valve\n</think>\nopen main valve", "finish_reason": "stop", "new_tokens": 20},
            {"sample_id": "other-5b", "raw_text": "<think>\n1. [10.0, 40.0): проект\n</think>\nОн подробно рассказал о новом проекте и важных деталях", "finish_reason": "stop", "new_tokens": 30},
        ]
        res = run_t84.score_av180_predictions(items = items, pred_rows = preds, mode = "think")
        self.assertEqual(res["overall"]["n"], 3)
        self.assertEqual(res["in_domain_cjk"]["p4"]["rouge_l"], 1.0)
        self.assertEqual(res["ood_en"]["5A"]["ok_rate"], 1.0)
        self.assertEqual(res["ood_other"]["5B"]["coverage_rate"], 1.0)
        md = run_t84.render_av180_markdown(summaries = {"opd84@800": {"think": res}})
        self.assertIn("域内 CJK", md)
        self.assertIn("域外英语", md)
        self.assertIn("域外其他语种", md)

    def test_build_t84_align_jobs_str_audio_path_and_long_split(self):
        from pipeline.asr import audio_io

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # audio_io.load_audio 应兼容传入 str 路径，不再触发 AttributeError: 'str' object has no attribute 'suffix'
            with mock.patch.object(
                audio_io,
                "_load_with_torchcodec",
                return_value = np.zeros(shape = (audio_io.SAMPLE_RATE,), dtype = np.float32),
            ) as mocked_tc:
                loaded = audio_io.load_audio(path = str(root / "tiny.mp4"))
            self.assertEqual(loaded.shape[0], audio_io.SAMPLE_RATE)
            self.assertIsInstance(mocked_tc.call_args.kwargs["path"], Path)

            # 构造 >290s 无 timecoded_segments 样本且 audio_path 为 str，验证 _build_t84_align_jobs 切出 <=240s 子窗
            long_wave = np.zeros(shape = (340 * audio_io.SAMPLE_RATE,), dtype = np.float32)
            row_long = {
                "sample_id": "t84-5b-long-str",
                "pool": 5,
                "task_group": "5B",
                "lang": "en",
                "duration_s": 340.0,
                "audio_path": str(root / "long.flac"),
                "source_transcript": "First sentence here. " * 20 + "Second sentence here. " * 20,
                "timecoded_segments": None,
            }
            with mock.patch.object(audio_io, "load_audio", return_value = long_wave) as mocked_load:
                jobs = prepare_t84._build_t84_align_jobs(rows = [row_long], out_dir = root / "build")
            self.assertEqual(mocked_load.call_count, 1)
            self.assertIsInstance(mocked_load.call_args.kwargs["path"], Path)
            self.assertGreaterEqual(len(jobs), 2)
            self.assertTrue(all(float(j["duration_s"]) <= 240.0 for j in jobs))
            self.assertTrue(all(j.get("add_offset") is True for j in jobs))

    def test_build_pool5_5b_ja_without_sentence_end_and_partial_align_drop(self):
        # 模拟 Qwen3-ASR 输出无句末标点的日语 5B 长文本（如 eval-5b-ja-048），build_pool5_item 应正常建题
        chars = list("青色のザリガニとサソリが対戦していてハサミがとても硬いので簡単には決着がつかない様子が長く続いています" * 2)
        toks = [{"word": ch, "start": round(1.0 + i * 1.1, 3), "end": round(1.8 + i * 1.1, 3)} for i, ch in enumerate(chars)]
        row_5b_ja = {
            "sample_id": "eval-5b-ja-noend",
            "pool": 5,
            "task_group": "5B",
            "media_type": "av",
            "lang": "ja",
            "duration_s": 120.0,
            "num_samples": 120 * 16000,
            "av_source_path": "/tmp/v.mp4",
            "av_prep": {"frames": "/tmp/f.npy", "audio": "/tmp/a.npy", "meta": "/tmp/m.json"},
            "av_tokens": 400,
            "video_frames": "/tmp/f.npy",
            "video_meta": {"total_num_frames": 240, "fps": 2.0, "duration": 120.0, "width": 320, "height": 240, "frames_indices": [0, 1]},
            "source_transcript": "".join(chars),
        }
        built = prepare_t84.build_pool5_item(row = row_5b_ja, aligned = {"tokens": toks, "text": "".join(chars)}, seed = 1234)
        self.assertEqual(built["granularity"], "A_clause")
        self.assertGreater(built["t_b"], built["t_a"])
        # 校验 run_t84.score_av180_predictions 在 think 与 nothink 下均可对产物正常打分
        pred_t = [{"sample_id": built["sample_id"], "raw_text": f"<think>\n{built['causal_table_text']}\n</think>\n{built['envelope_text']}", "finish_reason": "stop", "new_tokens": 40}]
        pred_n = [{"sample_id": built["sample_id"], "raw_text": built["envelope_text"], "finish_reason": "stop", "new_tokens": 20}]
        res_t = run_t84.score_av180_predictions(items = [built], pred_rows = pred_t, mode = "think")
        res_n = run_t84.score_av180_predictions(items = [built], pred_rows = pred_n, mode = "nothink")
        self.assertEqual(res_t["in_domain_cjk"]["5B"]["n"], 1)
        self.assertEqual(res_n["in_domain_cjk"]["5B"]["n"], 1)

    def test_build_manifests_asr_cache_reuse_and_partial_align_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            build_dir = root / "build"
            raw_dir.mkdir(parents = True, exist_ok = True)
            build_dir.mkdir(parents = True, exist_ok = True)

            # 预置第 1 步已落盘的 asr_punct_done.jsonl，确认重跑时直接复用且不调用 qwen3_asr
            write_jsonl(
                path = build_dir / "asr_punct_done.jsonl",
                rows = [{"sample_id": "s-ja", "hypothesis": "文一。文二。文三。文四。文五。文六。"}],
            )
            write_jsonl(
                path = raw_dir / "eval_av_180_raw.jsonl",
                rows = [{
                    "sample_id": "s-ja",
                    "pool": 5,
                    "task_group": "5B",
                    "media_type": "av",
                    "eval_slice": "in_domain_cjk",
                    "lang": "ja",
                    "duration_s": 100.0,
                    "num_samples": 1600000,
                    "av_source_path": "/tmp/v.mp4",
                    "av_prep": {"frames": "/tmp/f.npy", "audio": "/tmp/a.npy", "meta": "/tmp/m.json"},
                    "audio_path": "/tmp/a.flac",
                    "source_transcript": "未标点旧文本",
                    "transcript": "未标点旧文本",
                    "needs_asr_punct": True,
                }],
            )
            write_jsonl(path = raw_dir / "pools_3200_raw.jsonl", rows = [])

            called_cmds: list[list[str]] = []

            def fake_gpu_lock(gpu_lock, cmd, cwd = None):
                del gpu_lock, cwd
                called_cmds.append(list(cmd))
                if "pipeline.asr.qwen3_aligner" in cmd:
                    out_p = Path(cmd[cmd.index("--output") + 1])
                    # 模拟一半子块失败的父样本，应被整父过滤
                    write_jsonl(
                        path = out_p,
                        rows = [
                            {"sample_id": "s-ja__sub00", "parent_sample_id": "s-ja", "sub_index": 0, "lang": "ja", "text": "文一", "tokens": [{"word": "文", "start": 0.0, "end": 0.5}]},
                            {"sample_id": "s-ja__sub01", "parent_sample_id": "s-ja", "sub_index": 1, "lang": "ja", "text": "文二", "tokens": [], "error": "empty_alignment"},
                        ],
                    )

            args = prepare_t84.parse_args(argv = ["build-manifests", "--out-root", str(root)])
            # 确认走到替补阶段并因合成小夹具故意抛出任务桶不足（说明 ASR 已跳过、半对齐样本已剔除）
            with (
                mock.patch.object(prepare_t84, "_run_with_gpu_lock", side_effect = fake_gpu_lock),
                self.assertRaises(RuntimeError) as ctx,
            ):
                prepare_t84._cmd_build_manifests(args = args)
            self.assertFalse(any("pipeline.asr.qwen3_asr" in c for c in called_cmds))
            self.assertTrue(any("pipeline.asr.qwen3_aligner" in c for c in called_cmds))
            self.assertEqual(json.loads(s = (build_dir / "aligned_merged.json").read_text(encoding = "utf-8")), {})
            self.assertIn("任务桶", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
