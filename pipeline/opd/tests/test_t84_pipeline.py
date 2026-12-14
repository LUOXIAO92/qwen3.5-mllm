"""任务 #84 纯 CPU 单元测试：
CUDA_VISIBLE_DEVICES="" python -m unittest pipeline.opd.tests.test_t84_pipeline
"""

from __future__ import annotations

import json
import tempfile
import unittest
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


if __name__ == "__main__":
    unittest.main()
