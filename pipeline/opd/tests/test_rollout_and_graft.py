"""三路 rollout 状态机、跨模态学生 token 嫁接特权教师提示、teacher_score 与保密检查 CPU 单测：
python -m unittest pipeline.opd.tests.test_rollout_and_graft
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pipeline.opd.media import build_student_inputs, build_teacher_inputs, validate_teacher_content
from pipeline.opd.rollout import RolloutStateMachine, classify_loop_failure, last_clean_checkpoint, save_rollout_outputs
from pipeline.opd.store import MemmapReader
from pipeline.opd.teacher_score import score_trajectories
from pipeline.opd.train import compute_opd_item_loss
from pipeline.train.model import LANGUAGE_MODEL_PREFIXES
from pipeline.train.tests.test_offload import MODEL_DIR, tiny_model


class RolloutStateMachineTest(unittest.TestCase):
    """验证三路重采样状态机（路径 A 分叉、路径 B 重启、路径 C 窗口标记、最大重采丢弃）。"""

    def test_classify_three_paths(self):
        # 路径 A：16-gram 原样循环回退 32 个 token
        ids_a = list(range(100, 300))
        res_a = classify_loop_failure(
            token_ids = ids_a,
            loop_kind = "exact",
            loop_onset = 140,
            rollback_tokens = 32,
        )
        self.assertEqual(res_a["path"], "A")
        self.assertEqual(res_a["t_fork"], 108)
        self.assertEqual(res_a["prefix_ids"], ids_a[:108])

        # 路径 B：4-gram 近似循环回到 x_S
        res_b = classify_loop_failure(token_ids = ids_a, loop_kind = "near", loop_onset = 90)
        self.assertEqual(res_b["path"], "B")
        self.assertEqual(res_b["t_fork"], 0)
        self.assertEqual(res_b["prefix_ids"], [])

        # 路径 C：外部判定记录 32768 为 no，49152 为 yes -> prev_clean_tokens = 32768
        checks = [
            {"at": 32768, "verdict": "no"},
            {"at": 49152, "verdict": "yes"},
        ]
        self.assertEqual(last_clean_checkpoint(llm_checks = checks), 32768)
        res_c = classify_loop_failure(
            token_ids = list(range(50000)),
            loop_kind = "llm",
            loop_onset = 49152,
            llm_checks = checks,
        )
        self.assertEqual(res_c["path"], "C")
        self.assertEqual(res_c["prev_clean_tokens"], 32768)
        self.assertEqual(res_c["prefix_ids"], [])

    def test_state_machine_resamples_and_saves(self):
        items = [
            {
                "sample_id": "s-clean",
                "modality": "text",
                "thinking": False,
                "student_content": [{"type": "text", "text": "Hi"}],
                "teacher_content": [{"type": "text", "text": "Hi"}],
            },
            {
                "sample_id": "s-path-a",
                "modality": "audio",
                "thinking": True,
                "student_content": [{"type": "audio", "path": "a.flac"}],
                "teacher_content": [{"type": "text", "text": "Audio transcript"}],
            },
            {
                "sample_id": "s-path-c",
                "modality": "text",
                "thinking": True,
                "student_content": [{"type": "text", "text": "Long reasoning"}],
                "teacher_content": [{"type": "text", "text": "Long reasoning"}],
            },
            {
                "sample_id": "s-drop",
                "modality": "text",
                "thinking": False,
                "student_content": [{"type": "text", "text": "Stuck"}],
                "teacher_content": [{"type": "text", "text": "Stuck"}],
            },
        ]
        base_prompts = {item["sample_id"]: [10, 11, 12] for item in items}
        sm = RolloutStateMachine(
            items = items,
            base_prompt_ids = base_prompts,
            max_tokens = 60000,
            max_resamples = 2,
            rollback_tokens = 32,
            seed_base = 1234,
            seed_step = 100,
        )

        # 第 0 轮：clean 成功，path-a 触发 exact，path-c 触发 llm（含 prev_clean=120），drop 触发 near
        reqs_0 = sm.current_requests()
        self.assertEqual(len(reqs_0), 4)
        sm.step(results_by_sample_id = {
            "s-clean": {"token_ids": [50, 51, 248046], "finish_reason": "stop"},
            "s-path-a": {"token_ids": list(range(200, 280)), "finish_reason": "loop", "loop_kind": "exact", "loop_onset": 60},
            "s-path-c": {
                "token_ids": list(range(300, 500)),
                "finish_reason": "loop",
                "loop_kind": "llm",
                "loop_onset": 180,
                "llm_checks": [{"at": 120, "verdict": "no"}, {"at": 180, "verdict": "yes"}],
            },
            "s-drop": {"token_ids": [1, 2, 3, 4], "finish_reason": "loop", "loop_kind": "near", "loop_onset": 2},
        })

        # 第 1 轮：检查 path-a 的提示拼接了前 60 - 32 = 28 个 token；path-c 回到原始提示
        reqs_1 = {req["sample_id"]: req for req in sm.current_requests()}
        self.assertEqual(set(reqs_1), {"s-path-a", "s-path-c", "s-drop"})
        self.assertEqual(reqs_1["s-path-a"]["prompt_token_ids"], [10, 11, 12] + list(range(200, 228)))
        self.assertEqual(reqs_1["s-path-c"]["prompt_token_ids"], [10, 11, 12])

        sm.step(results_by_sample_id = {
            "s-path-a": {"token_ids": [901, 902, 248046], "finish_reason": "stop"},
            "s-path-c": {"token_ids": [801, 802, 248046], "finish_reason": "stop"},
            "s-drop": {"token_ids": [5, 6, 7], "finish_reason": "loop", "loop_kind": "near", "loop_onset": 1},
        })

        # 第 2 轮（最后一次重采）：s-drop 仍然循环，被丢弃
        self.assertEqual([req["sample_id"] for req in sm.current_requests()], ["s-drop"])
        sm.step(results_by_sample_id = {
            "s-drop": {"token_ids": [8, 9], "finish_reason": "loop", "loop_kind": "near", "loop_onset": 1},
        })
        self.assertFalse(sm.has_pending())
        self.assertEqual(set(sm.clean), {"s-clean", "s-path-a", "s-path-c"})
        self.assertEqual(sm.clean["s-path-a"]["gen_ids"], list(range(200, 228)) + [901, 902, 248046])
        self.assertEqual(sm.dpo_pairs["s-path-a"]["path"], "A")
        self.assertEqual(sm.dpo_pairs["s-path-a"]["t_fork"], 28)
        self.assertEqual(sm.dpo_pairs["s-path-c"]["path"], "C")
        self.assertEqual(sm.dpo_pairs["s-path-c"]["prev_clean_tokens"], 120)
        self.assertIn("s-drop", sm.dropped)

        with tempfile.TemporaryDirectory() as tmp:
            items_by_id = {item["sample_id"]: item for item in items}
            traj_rows, pairs = save_rollout_outputs(
                out_dir = Path(tmp),
                items_by_id = items_by_id,
                state_machine = sm,
            )
            self.assertEqual(len(traj_rows), 3)
            self.assertEqual(len(pairs), 2)
            reader = MemmapReader(root = Path(tmp))
            self.assertEqual(
                reader.raw_ids(shard = traj_rows[1]["shard"], offset = traj_rows[1]["offset"], length = traj_rows[1]["length"]),
                sm.clean["s-path-a"]["gen_ids"],
            )

    def test_mixed_thinking_nothink_sampling_params(self):
        """同一批混排思考与非思考样本时，按各自配置发出 per-request temperature 与 top_p 并由 sampling_params 正确覆盖。"""
        from pipeline.eval.vllm_generate import sampling_params

        items = [
            {
                "sample_id": "m-nothink",
                "modality": "text",
                "thinking": False,
                "student_content": [{"type": "text", "text": "Answer concisely."}],
                "teacher_content": [{"type": "text", "text": "Answer concisely."}],
            },
            {
                "sample_id": "m-think",
                "modality": "text",
                "thinking": True,
                "student_content": [{"type": "text", "text": "Reason step by step."}],
                "teacher_content": [{"type": "text", "text": "Reason step by step."}],
            },
        ]
        sm = RolloutStateMachine(
            items = items,
            base_prompt_ids = {"m-nothink": [10, 11], "m-think": [10, 12]},
            max_tokens = 256,
            max_resamples = 2,
            rollback_tokens = 32,
            seed_base = 1234,
            seed_step = 100,
            temperature = 1.0,
            top_p = 0.95,
            nothink_temperature = 0.7,
            nothink_top_p = 0.8,
        )
        reqs_0 = {req["sample_id"]: req for req in sm.current_requests()}
        self.assertEqual(reqs_0["m-nothink"]["temperature"], 0.7)
        self.assertEqual(reqs_0["m-nothink"]["top_p"], 0.8)
        self.assertEqual(reqs_0["m-think"]["temperature"], 1.0)
        self.assertEqual(reqs_0["m-think"]["top_p"], 0.95)

        class FakeSamplingParams:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        job = {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
            "max_tokens": 256,
            "stop_token_ids": [248044, 248046],
        }
        sp_nothink = sampling_params(
            SamplingParams = FakeSamplingParams,
            final_only = "DELTA",
            job = job,
            seed = 1,
            request = reqs_0["m-nothink"],
        )
        self.assertEqual(sp_nothink.kwargs["temperature"], 0.7)
        self.assertEqual(sp_nothink.kwargs["top_p"], 0.8)
        self.assertEqual(sp_nothink.kwargs["top_k"], 20)
        sp_override = sampling_params(
            SamplingParams = FakeSamplingParams,
            final_only = "DELTA",
            job = job,
            seed = 2,
            request = {
                "top_k": 40,
                "min_p": 0.05,
                "presence_penalty": 2.0,
                "repetition_penalty": 1.1,
            },
        )
        self.assertEqual(sp_override.kwargs["temperature"], 1.0)
        self.assertEqual(sp_override.kwargs["top_p"], 0.95)
        self.assertEqual(sp_override.kwargs["top_k"], 40)
        self.assertEqual(sp_override.kwargs["min_p"], 0.05)
        self.assertEqual(sp_override.kwargs["presence_penalty"], 2.0)
        self.assertEqual(sp_override.kwargs["repetition_penalty"], 1.1)

        # 触发重采后仍保持各自模式下的采样参数
        sm.step(results_by_sample_id = {
            "m-nothink": {"token_ids": [1, 2, 3], "finish_reason": "loop", "loop_kind": "near", "loop_onset": 1},
            "m-think": {"token_ids": [4, 5, 248046], "finish_reason": "stop"},
        })
        reqs_1 = {req["sample_id"]: req for req in sm.current_requests()}
        self.assertEqual(reqs_1["m-nothink"]["temperature"], 0.7)
        self.assertEqual(reqs_1["m-nothink"]["top_p"], 0.8)

    def test_path_a_followed_by_length_downgrades_to_path_b(self):
        """回归测试：第 0 轮触发 exact 分叉（路径 A），第 1 轮触发 length 回到从头重采，第 2 轮短回答 stop 时须降级为路径 B。"""
        items = [
            {
                "sample_id": "s-a-len-stop",
                "modality": "text",
                "thinking": True,
                "student_content": [{"type": "text", "text": "Solve hard math."}],
                "teacher_content": [{"type": "text", "text": "Solve hard math."}],
            },
            {
                "sample_id": "s-a-zero-cont",
                "modality": "text",
                "thinking": True,
                "student_content": [{"type": "text", "text": "Zero continuation."}],
                "teacher_content": [{"type": "text", "text": "Zero continuation."}],
            },
        ]
        sm = RolloutStateMachine(
            items = items,
            base_prompt_ids = {"s-a-len-stop": [10, 11], "s-a-zero-cont": [10, 12]},
            max_tokens = 81920,
            max_resamples = 2,
            rollback_tokens = 32,
            seed_base = 85,
            seed_step = 100,
        )

        # 第 0 轮：两条均触发 16-gram 原样循环（路径 A）
        sm.step(results_by_sample_id = {
            "s-a-len-stop": {
                "token_ids": list(range(24064)),
                "finish_reason": "loop",
                "loop_kind": "exact",
                "loop_onset": 23600,
            },
            "s-a-zero-cont": {
                "token_ids": list(range(100, 200)),
                "finish_reason": "loop",
                "loop_kind": "exact",
                "loop_onset": 60,
            },
        })
        reqs_1 = {req["sample_id"]: req for req in sm.current_requests()}
        self.assertEqual(len(reqs_1["s-a-len-stop"]["prompt_token_ids"]), 2 + 23568)
        self.assertEqual(len(reqs_1["s-a-zero-cont"]["prompt_token_ids"]), 2 + 28)

        # 第 1 轮：s-a-len-stop 跑满上限（finish_reason == "length"）；s-a-zero-cont 0 新增 token 即 stop
        sm.step(results_by_sample_id = {
            "s-a-len-stop": {
                "token_ids": [999] * 58352,
                "finish_reason": "length",
            },
            "s-a-zero-cont": {
                "token_ids": [],
                "finish_reason": "stop",
            },
        })
        reqs_2 = {req["sample_id"]: req for req in sm.current_requests()}
        self.assertEqual(reqs_2["s-a-len-stop"]["prompt_token_ids"], [10, 11])
        self.assertEqual(sm.dpo_pairs["s-a-zero-cont"]["path"], "B")
        self.assertEqual(sm.dpo_pairs["s-a-zero-cont"]["t_fork"], 0)

        # 第 2 轮：s-a-len-stop 从头重采在 3012 token 正常结束，不抛 Fork-DPO 越界异常，降级为路径 B
        sm.step(results_by_sample_id = {
            "s-a-len-stop": {
                "token_ids": list(range(5000, 5000 + 3012)),
                "finish_reason": "stop",
            },
        })
        self.assertFalse(sm.has_pending())
        self.assertIn("s-a-len-stop", sm.clean)
        self.assertEqual(len(sm.clean["s-a-len-stop"]["gen_ids"]), 3012)
        pair = sm.dpo_pairs["s-a-len-stop"]
        self.assertEqual(pair["path"], "B")
        self.assertEqual(pair["t_fork"], 0)
        self.assertEqual(len(pair["pos_ids"]), 3012)
        self.assertEqual(len(pair["neg_ids"]), 24064)


@unittest.skipUnless((MODEL_DIR / "config.json").exists(), "需要阶段 1 模型目录中的代码与配置")
class CrossModalGraftAndScoreTest(unittest.TestCase):
    """验证跨模态学生 token ID 直接嫁接特权教师提示的位置索引（loss_index = targets - 1）及端到端打分。"""

    def setUp(self):
        from transformers import AutoProcessor

        from pipeline.train.check_packing import reference_linear_attention

        self.reference = reference_linear_attention()
        self.reference.__enter__()
        self.processor = AutoProcessor.from_pretrained(pretrained_model_name_or_path = str(MODEL_DIR), trust_remote_code = True)

    def tearDown(self):
        self.reference.__exit__(None, None, None)

    def test_teacher_rejects_audio_and_av(self):
        with self.assertRaises(ValueError):
            validate_teacher_content(content = [{"type": "audio", "path": "x.flac"}])
        with self.assertRaises(ValueError):
            validate_teacher_content(content = [{"type": "av", "path": "x.mp4"}])

    def test_graft_index_alignment_text_and_image(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "test.png"
            Image.new(mode = "RGB", size = (64, 64), color = (120, 40, 200)).save(fp = img_path)

            gen_ids = [198, 791, 374, 264, 1296, 13, 248046]
            for content, thinking in (
                ([{"type": "text", "text": "Read transcript: hello."}], False),
                ([{"type": "image", "path": str(img_path)}, {"type": "text", "text": "Describe the image."}], True),
            ):
                with self.subTest(thinking = thinking, has_image = len(content) > 1):
                    inputs, prompt_len, loss_index, loss_targets = build_teacher_inputs(
                        processor = self.processor,
                        content = content,
                        thinking = thinking,
                        gen_ids = gen_ids,
                    )
                    self.assertNotIn("input_features", inputs)
                    self.assertEqual(inputs["input_ids"].shape[1], prompt_len + len(gen_ids))
                    # 位置索引严格满足：loss_index[k] = prompt_len + k - 1，预测目标恰好是 gen_ids[k]
                    expected_targets = list(range(prompt_len, prompt_len + len(gen_ids)))
                    self.assertEqual(loss_index.tolist(), [pos - 1 for pos in expected_targets])
                    self.assertEqual(loss_targets.tolist(), gen_ids)
                    self.assertEqual(inputs["input_ids"][0, loss_index + 1].tolist(), gen_ids)
                    # 验证前 prompt_len 个位置均为上下文，不产生监督目标；最后一位 token 之后不再预测
                    self.assertEqual(int(loss_index.min()), prompt_len - 1)
                    self.assertEqual(int(loss_index.max()), prompt_len + len(gen_ids) - 2)
                    # 验证末尾生成的 token ID 未经重分词，逐个等于输入
                    self.assertEqual(inputs["input_ids"][0, prompt_len:].tolist(), gen_ids)

    def test_end_to_end_teacher_score_and_opd_rkl32_tiny(self):
        from PIL import Image

        model = tiny_model(dtype = torch.float32, device = "cpu")
        for name, parameter in model.named_parameters():
            trainable = name.startswith("model.audio_projector.") or name.startswith(LANGUAGE_MODEL_PREFIXES)
            parameter.requires_grad_(requires_grad = trainable)

        with tempfile.TemporaryDirectory() as tmp:
            import wave

            tmp_dir = Path(tmp)
            img_path = tmp_dir / "img.png"
            Image.new(mode = "RGB", size = (64, 64), color = (10, 200, 50)).save(fp = img_path)
            wav_path = tmp_dir / "audio.wav"
            with wave.open(f = str(wav_path), mode = "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(16000)
                handle.writeframes(np.zeros(shape = (16000,), dtype = np.int16).tobytes())

            items = [
                {
                    "sample_id": "opd-text",
                    "modality": "audio",
                    "thinking": False,
                    "student_content": [
                        {"type": "audio", "path": str(wav_path)},
                        {"type": "text", "text": "Transcribe."},
                    ],
                    "teacher_content": [{"type": "text", "text": "Transcript: hello world."}],
                },
                {
                    "sample_id": "opd-image",
                    "modality": "image",
                    "thinking": True,
                    "student_content": [
                        {"type": "image", "path": str(img_path)},
                        {"type": "text", "text": "What color?"},
                    ],
                    "teacher_content": [
                        {"type": "image", "path": str(img_path)},
                        {"type": "text", "text": "What color? Hint: green."},
                    ],
                },
            ]
            sm = RolloutStateMachine(
                items = items,
                base_prompt_ids = {item["sample_id"]: [10, 11] for item in items},
                max_tokens = 64,
                max_resamples = 1,
                rollback_tokens = 32,
                seed_base = 1234,
                seed_step = 100,
            )
            sm.step(results_by_sample_id = {
                "opd-text": {"token_ids": [501, 502, 503, 248046], "finish_reason": "stop"},
                "opd-image": {"token_ids": [601, 602, 248069, 603, 248046], "finish_reason": "stop"},
            })
            traj_rows, _ = save_rollout_outputs(
                out_dir = tmp_dir,
                items_by_id = {item["sample_id"]: item for item in items},
                state_machine = sm,
            )
            self.assertEqual(len(traj_rows), 2)

            stats = score_trajectories(
                opd_dir = tmp_dir,
                model = model,
                processor = self.processor,
                device = "cpu",
                dtype = torch.float32,
                head_chunk = 3,
                model_name = "tiny-ref",
            )
            self.assertEqual(stats["samples"], 2)
            self.assertEqual(stats["tokens"], 9)

            reader = MemmapReader(root = tmp_dir)
            for row in traj_rows:
                gen_ids = reader.raw_ids(shard = row["shard"], offset = row["offset"], length = row["length"])
                teacher = reader.teacher_slice(shard = row["shard"], offset = row["offset"], length = row["length"])
                self.assertEqual(teacher["top_ids"].shape, (len(gen_ids), 32))
                self.assertEqual(teacher["top_lp"].shape, (len(gen_ids), 32))

                inputs, prompt_len = build_student_inputs(
                    processor = self.processor,
                    content = row["student_content"],
                    thinking = row["thinking"],
                    gen_ids = gen_ids,
                )
                losses, nll, correct = compute_opd_item_loss(
                    model = model,
                    moved_inputs = inputs,
                    prompt_len = prompt_len,
                    gen_ids = gen_ids,
                    opd_loss = "rkl32",
                    kl_tail = True,
                    chunk_size = 3,
                    loss_impl = "chunked",
                    teacher_ids = torch.from_numpy(teacher["top_ids"]),
                    teacher_lp = torch.from_numpy(teacher["top_lp"]),
                )
                self.assertEqual(losses.shape, (len(gen_ids),))
                losses.mean().backward()
                self.assertEqual(nll.shape, (len(gen_ids),))
                self.assertEqual(correct.shape, (len(gen_ids),))


if __name__ == "__main__":
    unittest.main()
