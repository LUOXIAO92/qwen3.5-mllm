"""任务 #85 Top-64 在线蒸馏、OPD+CE 双流跨小轮续训、验证早停与 Drive 断点同步单元测试：
CUDA_VISIBLE_DEVICES="" python -m unittest pipeline.opd.tests.test_t85_train
"""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from pipeline.eval import mm_media
from pipeline.opd import run_t85, teacher_score, train
from pipeline.opd.store import ArrayShardWriter, MemmapReader, read_jsonl, write_jsonl
from pipeline.train.data import SAMPLING_RATE
from pipeline.train.model import LANGUAGE_MODEL_PREFIXES
from pipeline.train.tests.test_offload import MODEL_DIR, tiny_model


def _trainable_tiny_model() -> torch.nn.Module:
    model = tiny_model(device = "cpu", dtype = torch.bfloat16)
    model.model.audio_projector.float()
    for name, param in model.named_parameters():
        trainable = name.startswith("model.audio_projector.") or name.startswith(LANGUAGE_MODEL_PREFIXES)
        param.requires_grad_(requires_grad = trainable)
    return model


def _write_mini_flac(path: Path, seconds: float = 1.4) -> Path:
    path.parent.mkdir(parents = True, exist_ok = True)
    samples = int(round(number = seconds * SAMPLING_RATE))
    timeline = np.arange(samples, dtype = np.float32) / float(SAMPLING_RATE)
    wave = (0.12 * np.sin(2.0 * np.pi * 300.0 * timeline)).astype(np.float32)
    mm_media.write_waveform(
        wave = wave,
        sample_rate = SAMPLING_RATE,
        out_path = path,
    )
    return path


def _build_top_k_opd_dir(opd_dir: Path, top_k: int, sample_prefix: str) -> Path:
    opd_dir.mkdir(parents = True, exist_ok = True)
    rows = []
    with ArrayShardWriter(directory = opd_dir / "raw", suffix = ".ids.i32", dtype = np.int32) as raw_w:
        for idx in range(4):
            gen = [100 + idx, 105 + idx, 151645]
            shard, offset, length = raw_w.append(values = gen)
            rows.append({
                "sample_id": f"{sample_prefix}-{idx}",
                "modality": "text",
                "thinking": False,
                "student_content": [{"type": "text", "text": f"Question {idx}?"}],
                "teacher_content": [{"type": "text", "text": f"Question {idx}?"}],
                "shard": shard,
                "offset": offset,
                "length": length,
            })
    write_jsonl(path = opd_dir / "trajectories.jsonl", rows = rows)

    teacher_dir = opd_dir / "teacher"
    teacher_dir.mkdir(parents = True, exist_ok = True)
    total_tokens = 12
    rng = np.random.default_rng(seed = 85 + top_k)
    top_ids = np.tile(A = np.arange(10, 10 + top_k, dtype = np.int32), reps = (total_tokens, 1))
    probs = rng.dirichlet(alpha = np.ones(shape = top_k + 1, dtype = np.float64), size = total_tokens)
    top_probs = np.sort(a = probs[:, :top_k], axis = 1)[:, ::-1]
    top_lp = np.log(np.clip(a = top_probs, a_min = 1e-7, a_max = 1.0)).astype(np.float16)
    lse = np.zeros(shape = (total_tokens,), dtype = np.float32)
    lp = top_lp[:, 0].astype(np.float32)

    (teacher_dir / "shard-00000.top_ids.i32").write_bytes(data = top_ids.tobytes())
    (teacher_dir / "shard-00000.top_lp.f16").write_bytes(data = top_lp.tobytes())
    (teacher_dir / "shard-00000.lse.f32").write_bytes(data = lse.tobytes())
    (teacher_dir / "shard-00000.lp.f32").write_bytes(data = lp.tobytes())
    (teacher_dir / "meta.json").write_text(
        data = json.dumps(obj = {"top_k": int(top_k)}, indent = 2) + "\n",
        encoding = "utf-8",
    )
    (teacher_dir / "progress.jsonl").write_text(
        data = "".join(json.dumps(obj = {"sample_ids": [r["sample_id"]]}) + "\n" for r in rows),
        encoding = "utf-8",
    )
    return opd_dir


class Top64StoreAndDualStreamTrainTest(unittest.TestCase):
    def test_top64_reader_slice_and_width_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix = "t85_top64_") as tmp:
            root = Path(tmp)
            dir64 = _build_top_k_opd_dir(opd_dir = root / "r64", top_k = 64, sample_prefix = "s64")
            reader64 = MemmapReader(root = dir64)
            s64 = reader64.teacher_slice(
                shard = 0,
                offset = 0,
                length = 3,
                top_k = 64,
            )
            self.assertEqual(s64["top_ids"].shape, (3, 64))
            self.assertEqual(s64["top_lp"].shape, (3, 64))

            s32_from_64 = reader64.teacher_slice(
                shard = 0,
                offset = 0,
                length = 3,
                top_k = 32,
            )
            self.assertEqual(s32_from_64["top_ids"].shape, (3, 32))

            dir32 = _build_top_k_opd_dir(opd_dir = root / "r32", top_k = 32, sample_prefix = "s32")
            reader32 = MemmapReader(root = dir32)
            with self.assertRaises(ValueError):
                reader32.teacher_slice(
                    shard = 0,
                    offset = 0,
                    length = 3,
                    top_k = 64,
                )

    @unittest.skipUnless((MODEL_DIR / "config.json").exists(), "需要阶段 1 模型目录")
    def test_dual_stream_rkl64_plus_ce_cross_round_without_replacement_and_eval(self) -> None:
        from transformers import AutoProcessor
        from pipeline.train.check_packing import reference_linear_attention

        with reference_linear_attention(), tempfile.TemporaryDirectory(prefix = "t85_dual_train_") as tmp:
            root = Path(tmp)
            proc_1s = AutoProcessor.from_pretrained(
                pretrained_model_name_or_path = str(MODEL_DIR),
                trust_remote_code = True,
                audio_timestamp_interval = 1.0,
            )

            # 实时用 tiny_model 跑一次 teacher_score --top-k 64 端到端打分
            r1_dir = root / "r1_opd"
            r1_dir.mkdir(parents = True, exist_ok = True)
            with ArrayShardWriter(directory = r1_dir / "raw", suffix = ".ids.i32", dtype = np.int32) as w1:
                r1_rows = []
                for idx in range(4):
                    sh, off, ln = w1.append(values = [120 + idx, 130 + idx, 151645])
                    r1_rows.append({
                        "sample_id": f"r1-opd-{idx}",
                        "modality": "text",
                        "thinking": False,
                        "student_content": [{"type": "text", "text": f"Solve {idx} + 1."}],
                        "teacher_content": [{"type": "text", "text": f"Solve {idx} + 1."}],
                        "shard": sh,
                        "offset": off,
                        "length": ln,
                    })
            write_jsonl(path = r1_dir / "trajectories.jsonl", rows = r1_rows)
            teacher_model = tiny_model(dtype = torch.float32, device = "cpu")
            teacher_model.eval()
            score_stats = teacher_score.score_trajectories(
                opd_dir = r1_dir,
                model = teacher_model,
                processor = proc_1s,
                device = "cpu",
                dtype = next(teacher_model.parameters()).dtype,
                head_chunk = 128,
                model_name = "tiny",
                top_k = 64,
            )
            self.assertEqual(score_stats["samples"], 4)
            self.assertTrue(run_t85._teacher_score_complete(rollout_dir = r1_dir, expected_top_k = 64))
            self.assertFalse(run_t85._teacher_score_complete(rollout_dir = r1_dir, expected_top_k = 32))

            r2_dir = _build_top_k_opd_dir(opd_dir = root / "r2_opd", top_k = 64, sample_prefix = "r2-opd")

            flac_p = _write_mini_flac(path = root / "audio" / "ce.flac", seconds = 1.4)
            ce_train_rows = [
                {
                    "sample_id": f"ce-tr-{idx}",
                    "modality": "audio",
                    "prompt_format": "cpt" if idx % 2 == 1 else "chat",
                    "thinking": False,
                    "student_content": (
                        [{"type": "audio", "path": str(flac_p), "duration": 1.4}]
                        if idx % 2 == 1
                        else [
                            {"type": "audio", "path": str(flac_p), "duration": 1.4},
                            {"type": "text", "text": f"问题 {idx}"},
                        ]
                    ),
                    "gen_ids": [200 + idx, 210 + idx, 151645],
                }
                for idx in range(4)
            ]
            ce_eval_rows = [
                {
                    "sample_id": "ce-ev-0",
                    "modality": "audio",
                    "prompt_format": "chat",
                    "thinking": False,
                    "student_content": [
                        {"type": "audio", "path": str(flac_p), "duration": 1.4},
                        {"type": "text", "text": "验证问题"},
                    ],
                    "gen_ids": [300, 301, 151645],
                },
            ]
            ce_train_p = root / "ce_train.jsonl"
            ce_eval_p = root / "ce_eval.jsonl"
            write_jsonl(path = ce_train_p, rows = ce_train_rows)
            write_jsonl(path = ce_eval_p, rows = ce_eval_rows)

            out_dir = root / "run_out"
            model_r1 = _trainable_tiny_model()
            with mock.patch.object(train, "load_model", return_value = (model_r1, proc_1s)):
                rc1 = train.main(argv = [
                    "--model-dir", str(MODEL_DIR),
                    "--opd-dir", str(r1_dir),
                    "--opd-loss", "rkl64",
                    "--opd-kl-tail",
                    "--opd-batch-size", "2",
                    "--ce-dir", str(ce_train_p),
                    "--ce-batch-size", "1",
                    "--ce-eval-dir", str(ce_eval_p),
                    "--eval-every", "2",
                    "--dpo-per-step", "0",
                    "--audio-timestamp-interval", "1.0",
                    "--output-dir", str(out_dir),
                    "--lr", "5e-5",
                    "--language-model-lr", "1e-5",
                    "--max-steps", "4",
                    "--save-every", "2",
                    "--stop-at-step", "2",
                    "--device", "cpu",
                    "--audio-attention", "sdpa",
                ])
            self.assertEqual(rc1, train.EXIT_STOPPED)

            model_r2 = _trainable_tiny_model()
            with mock.patch.object(train, "load_model", return_value = (model_r2, proc_1s)):
                rc2 = train.main(argv = [
                    "--model-dir", str(MODEL_DIR),
                    "--resume",
                    "--new-round",
                    "--opd-dir", str(r2_dir),
                    "--opd-loss", "rkl64",
                    "--opd-kl-tail",
                    "--opd-batch-size", "2",
                    "--ce-dir", str(ce_train_p),
                    "--ce-batch-size", "1",
                    "--ce-eval-dir", str(ce_eval_p),
                    "--eval-every", "2",
                    "--dpo-per-step", "0",
                    "--audio-timestamp-interval", "1.0",
                    "--output-dir", str(out_dir),
                    "--lr", "5e-5",
                    "--language-model-lr", "1e-5",
                    "--max-steps", "4",
                    "--save-every", "2",
                    "--stop-at-step", "4",
                    "--device", "cpu",
                    "--audio-attention", "sdpa",
                ])
            self.assertEqual(rc2, 0)

            train_logs = read_jsonl(path = out_dir / "train_log.jsonl")
            self.assertEqual([r["step"] for r in train_logs], [1, 2, 3, 4])
            # ce_sampler 跨 --new-round 必须保持连续无放回遍历：0.25 -> 0.5 -> 0.75 -> 1.0
            self.assertEqual([r["ce_epoch"] for r in train_logs], [0.25, 0.5, 0.75, 1.0])

            eval_logs = read_jsonl(path = out_dir / "eval_log.jsonl")
            self.assertEqual([r["step"] for r in eval_logs], [2, 4])
            self.assertIn("audio", eval_logs[0]["ce_eval_by_modality"])


class RunT85OrchestratorTest(unittest.TestCase):
    def test_stratified_rounds_early_stop_archive_sync_and_dry_run(self) -> None:
        with tempfile.TemporaryDirectory(prefix = "t85_orch_") as tmp:
            root = Path(tmp)
            pool_p = root / "opd_pool.jsonl"
            pool_rows = []
            for mod, count in (("text", 20), ("image", 12), ("video", 8)):
                for i in range(count):
                    pool_rows.append({
                        "sample_id": f"p-{mod}-{i}",
                        "modality": mod,
                        "thinking": (i % 2 == 0),
                        "student_content": [{"type": "text", "text": "x"}],
                        "teacher_content": [{"type": "text", "text": "x"}],
                    })
            write_jsonl(path = pool_p, rows = pool_rows)

            summary = run_t85.prepare_opd_rounds(
                opd_pool_jsonl = pool_p,
                rounds_dir = root / "rounds",
                num_rounds = 4,
                prompts_per_round = 10,
                seed = 85,
            )
            self.assertEqual(summary["total_pool_rows"], 40)
            # 4 小轮 × 10 条刚好把 40 条无重复走完 1.0 遍
            all_seen = []
            for r in range(1, 5):
                r_rows = read_jsonl(path = root / "rounds" / f"round_{r:02d}" / "manifest.jsonl")
                self.assertEqual(len(r_rows), 10)
                all_seen.extend(x["sample_id"] for x in r_rows)
            self.assertEqual(len(set(all_seen)), 40)

            # 早停逻辑核验：min_step = 1500 之前即使上升也不早停，>= 1500 连续 2 次上升且超阈值则早停
            rec_before = [
                {"step": 300, "ce_eval_loss": 1.05},
                {"step": 600, "ce_eval_loss": 1.06},
                {"step": 900, "ce_eval_loss": 1.07},
            ]
            self.assertFalse(
                run_t85.evaluate_early_stop(
                    eval_records = rec_before,
                    patience = 2,
                    min_step = 1500,
                    min_delta = 0.005,
                )["should_stop"]
            )
            rec_after = [
                {"step": 900, "ce_eval_loss": 1.030},
                {"step": 1200, "ce_eval_loss": 1.020},
                {"step": 1500, "ce_eval_loss": 1.024},
                {"step": 1800, "ce_eval_loss": 1.031},
            ]
            es = run_t85.evaluate_early_stop(
                eval_records = rec_after,
                patience = 2,
                min_step = 1500,
                min_delta = 0.005,
            )
            self.assertTrue(es["should_stop"])
            self.assertEqual(es["best_step"], 1200)

            # Drive 归档同步与滚动单份 trainer_state.pt + 恢复核验
            local_out = root / "local_out"
            archive_out = root / "drive_archive"
            for step_num in (300, 600):
                ck = local_out / f"checkpoint-{step_num:07d}"
                ck.mkdir(parents = True, exist_ok = True)
                (ck / "projector.safetensors").write_bytes(data = b"proj")
                (ck / "language_model.safetensors").write_bytes(data = b"lm")
                (ck / "projector.json").write_text(data = "{}\n", encoding = "utf-8")
                (ck / "trainer_state.pt").write_bytes(data = f"state-{step_num}".encode())
                (local_out / "train_log.jsonl").write_text(data = "{}\n", encoding = "utf-8")
                run_t85.sync_round_to_archive(
                    output_dir = local_out,
                    archive_run_dir = archive_out,
                    step_num = step_num,
                    archive_weights = True,
                    sync_trainer_state = True,
                )

            # checkpoint-0000300 的权重保留，但其 trainer_state.pt 已清理，仅保留 checkpoint-0000600 的 trainer_state.pt
            self.assertTrue((archive_out / "checkpoint-0000300" / "language_model.safetensors").is_file())
            self.assertFalse((archive_out / "checkpoint-0000300" / "trainer_state.pt").exists())
            self.assertTrue((archive_out / "checkpoint-0000600" / "trainer_state.pt").is_file())

            shutil.rmtree(path = local_out)
            restored = run_t85.restore_from_archive_if_needed(
                output_dir = local_out,
                archive_run_dir = archive_out,
            )
            self.assertIsNotNone(restored)
            self.assertEqual(restored["restored_step"], 600)
            self.assertTrue((local_out / "checkpoint-0000600" / "trainer_state.pt").is_file())


if __name__ == "__main__":
    unittest.main()
