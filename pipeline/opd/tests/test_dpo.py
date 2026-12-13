"""三路抗重复 DPO 掩码、双微批链式反传与 HostContext 梯度累加 CPU 单元测试：
python -m unittest pipeline.opd.tests.test_dpo
"""

import unittest

import torch

from pipeline.opd.dpo import (
    build_dpo_labels,
    dpo_dual_microbatch_step,
    dpo_joint_loss,
    pair_mask_prefixes,
    validate_fork_pair,
)
from pipeline.opd.media import build_student_inputs
from pipeline.opd.train import compute_opd_item_loss
from pipeline.train.data import IGNORE_INDEX
from pipeline.train.model import LANGUAGE_MODEL_PREFIXES
from pipeline.train.placement import CHUNK, HostAdamW, HostContext, accumulate
from pipeline.train.tests.test_offload import MODEL_DIR, tiny_model


class DPOMaskTest(unittest.TestCase):
    """验证三路 DPO（路径 A Fork、路径 B 重启、路径 C 窗口掩码）的标签掩码与索引偏移。"""

    def test_three_path_masks(self):
        pos_ids = [101, 102, 103, 104, 105, 106, 248046]
        neg_ids = [101, 102, 103, 204, 205, 206, 207, 208]
        prompt_len = 10

        # 路径 A：Fork-DPO（t_fork = 3）
        validate_fork_pair(pos_ids = pos_ids, neg_ids = neg_ids, t_fork = 3)
        pos_mask, neg_mask = pair_mask_prefixes(path = "A", t_fork = 3)
        self.assertEqual((pos_mask, neg_mask), (3, 3))
        labels_p, idx_p, tgt_p = build_dpo_labels(prompt_len = prompt_len, gen_ids = pos_ids, mask_prefix = pos_mask)
        labels_n, idx_n, tgt_n = build_dpo_labels(prompt_len = prompt_len, gen_ids = neg_ids, mask_prefix = neg_mask)
        self.assertTrue(torch.all(input = labels_p[0, : prompt_len + 3] == IGNORE_INDEX))
        self.assertEqual(tgt_p.tolist(), pos_ids[3:])
        self.assertEqual(idx_p.tolist(), [prompt_len + 2, prompt_len + 3, prompt_len + 4, prompt_len + 5])
        self.assertTrue(torch.all(input = labels_n[0, : prompt_len + 3] == IGNORE_INDEX))
        self.assertEqual(tgt_n.tolist(), neg_ids[3:])
        self.assertEqual(idx_n.tolist(), [prompt_len + 2, prompt_len + 3, prompt_len + 4, prompt_len + 5, prompt_len + 6])

        # 前缀不匹配时报错
        with self.assertRaises(ValueError):
            validate_fork_pair(pos_ids = pos_ids, neg_ids = neg_ids, t_fork = 4)

        # 路径 B：4-gram 近似循环从头重采
        pos_mask_b, neg_mask_b = pair_mask_prefixes(path = "B")
        self.assertEqual((pos_mask_b, neg_mask_b), (0, 0))
        _, idx_b, tgt_b = build_dpo_labels(prompt_len = prompt_len, gen_ids = neg_ids, mask_prefix = neg_mask_b)
        self.assertEqual(tgt_b.tolist(), neg_ids)
        self.assertEqual(idx_b[0].item(), prompt_len - 1)

        # 路径 C：32k + n*16k，prev_clean_tokens = 4，仅对 [4, len(neg_ids)) 计损失但送入完整序列
        pos_mask_c, neg_mask_c = pair_mask_prefixes(path = "C", prev_clean_tokens = 4)
        self.assertEqual((pos_mask_c, neg_mask_c), (0, 4))
        labels_c, idx_c, tgt_c = build_dpo_labels(prompt_len = prompt_len, gen_ids = neg_ids, mask_prefix = neg_mask_c)
        self.assertEqual(labels_c.shape[1], prompt_len + len(neg_ids))
        self.assertTrue(torch.all(input = labels_c[0, : prompt_len + 4] == IGNORE_INDEX))
        self.assertEqual(tgt_c.tolist(), neg_ids[4:])
        self.assertEqual(idx_c.tolist(), [prompt_len + 3, prompt_len + 4, prompt_len + 5, prompt_len + 6])


@unittest.skipUnless((MODEL_DIR / "config.json").exists(), "需要阶段 1 模型目录中的代码与配置")
class DualMicrobatchGradientTest(unittest.TestCase):
    """核对双微批链式反传 + HostContext 梯度累加与单次联合反传的逐元素梯度一致性。"""

    def setUp(self):
        from transformers import AutoProcessor

        from pipeline.train.check_packing import reference_linear_attention

        self.reference = reference_linear_attention()
        self.reference.__enter__()
        self.processor = AutoProcessor.from_pretrained(pretrained_model_name_or_path = str(MODEL_DIR), trust_remote_code = True)

    def tearDown(self):
        self.reference.__exit__(None, None, None)

    def _model(self):
        model = tiny_model(dtype = torch.float32, device = "cpu")
        for name, parameter in model.named_parameters():
            trainable = name.startswith("model.audio_projector.") or name.startswith(LANGUAGE_MODEL_PREFIXES)
            parameter.requires_grad_(requires_grad = trainable)
        return model

    def _sample_pair(self, path: str, with_audio: bool = False):
        import numpy as np

        content = [{"type": "text", "text": "Count from one to five cleanly."}]
        if with_audio:
            rng = np.random.default_rng(seed = 7)
            wave = (0.05 * rng.standard_normal(size = 16000)).astype(np.float32)
            content = [{"type": "audio", "path": "dummy.flac", "waveform": wave}] + content
        pos_ids = [1001, 1002, 1003, 1004, 1005, 1006, 248046]
        neg_ids = [1001, 1002, 1003, 2004, 2005, 2006, 2007, 2008, 2009]
        t_fork = 3 if path == "A" else 0
        prev_clean = 5 if path == "C" else 0
        pos_mask, neg_mask = pair_mask_prefixes(path = path, t_fork = t_fork, prev_clean_tokens = prev_clean)

        pos_inputs, pos_prompt_len = build_student_inputs(
            processor = self.processor,
            content = content,
            thinking = False,
            gen_ids = pos_ids,
        )
        _, pos_idx, pos_tgt = build_dpo_labels(prompt_len = pos_prompt_len, gen_ids = pos_ids, mask_prefix = pos_mask)
        neg_inputs, neg_prompt_len = build_student_inputs(
            processor = self.processor,
            content = content,
            thinking = False,
            gen_ids = neg_ids,
        )
        _, neg_idx, neg_tgt = build_dpo_labels(prompt_len = neg_prompt_len, gen_ids = neg_ids, mask_prefix = neg_mask)

        gen = torch.Generator().manual_seed(11)
        pos_ref_lp = -torch.rand(size = (len(pos_tgt),), generator = gen) - 0.5
        neg_ref_lp = -torch.rand(size = (len(neg_tgt),), generator = gen) - 0.5
        return (pos_inputs, pos_idx, pos_tgt, pos_ref_lp), (neg_inputs, neg_idx, neg_tgt, neg_ref_lp)

    def test_dual_microbatch_matches_joint_backward(self):
        for path, with_audio in (("A", False), ("B", False), ("C", True)):
            with self.subTest(path = path, with_audio = with_audio):
                pos_pack, neg_pack = self._sample_pair(path = path, with_audio = with_audio)
                pos_inputs, pos_idx, pos_tgt, pos_ref = pos_pack
                neg_inputs, neg_idx, neg_tgt, neg_ref = neg_pack

                # 1. 联合反传参照
                joint_model = self._model()
                joint_loss, joint_delta, joint_rp, joint_rn = dpo_joint_loss(
                    model = joint_model,
                    pos_inputs = pos_inputs,
                    pos_loss_index = pos_idx,
                    pos_loss_targets = pos_tgt,
                    pos_ref_lp = pos_ref,
                    neg_inputs = neg_inputs,
                    neg_loss_index = neg_idx,
                    neg_loss_targets = neg_tgt,
                    neg_ref_lp = neg_ref,
                    beta = 0.25,
                    weight = 0.7,
                    chunk_size = 3,
                )
                joint_loss.backward()
                want = {
                    name: parameter.grad.clone()
                    for name, parameter in joint_model.named_parameters()
                    if parameter.grad is not None
                }

                # 2. 双微批链式反传
                dual_model = self._model()
                stats = dpo_dual_microbatch_step(
                    model = dual_model,
                    pos_inputs = pos_inputs,
                    pos_loss_index = pos_idx,
                    pos_loss_targets = pos_tgt,
                    pos_ref_lp = pos_ref,
                    neg_inputs = neg_inputs,
                    neg_loss_index = neg_idx,
                    neg_loss_targets = neg_tgt,
                    neg_ref_lp = neg_ref,
                    beta = 0.25,
                    weight = 0.7,
                    chunk_size = 3,
                )
                got = {
                    name: parameter.grad.clone()
                    for name, parameter in dual_model.named_parameters()
                    if parameter.grad is not None
                }

                self.assertAlmostEqual(stats["loss"], float(joint_loss.detach()), places = 5)
                self.assertAlmostEqual(stats["delta"], float(joint_delta), places = 5)
                self.assertAlmostEqual(stats["rho_pos"], float(joint_rp), places = 5)
                self.assertAlmostEqual(stats["rho_neg"], float(joint_rn), places = 5)
                self.assertEqual(set(got), set(want))
                for name in want:
                    torch.testing.assert_close(
                        actual = got[name],
                        expected = want[name],
                        rtol = 1e-5,
                        atol = 1e-6,
                        msg = name,
                    )

    def test_opd_plus_dpo_host_context_accumulation(self):
        """验证 OPD (rkl32) + 双微批 DPO 经 HostContext 累加并由 HostAdamW 更新，与联合反传+AdamW 一致。"""
        pos_pack, neg_pack = self._sample_pair(path = "C", with_audio = False)
        pos_inputs, pos_idx, pos_tgt, pos_ref = pos_pack
        neg_inputs, neg_idx, neg_tgt, neg_ref = neg_pack

        opd_content = [{"type": "text", "text": "Explain why."}]
        opd_gen = [1101, 1102, 1103, 1104, 1105, 248046]
        opd_inputs, opd_prompt_len = build_student_inputs(
            processor = self.processor,
            content = opd_content,
            thinking = False,
            gen_ids = opd_gen,
        )
        vocab = self.processor.tokenizer.vocab_size
        gen = torch.Generator().manual_seed(99)
        top_ids = torch.stack(
            tensors = [torch.randperm(n = vocab, generator = gen)[:32] for _ in range(len(opd_gen))],
        )
        probs = torch.distributions.Dirichlet(concentration = torch.ones(size = (33,))).sample((len(opd_gen),))[:, :32]
        top_lp = probs.log()

        # 参照：联合反传 + torch.optim.AdamW
        ref_model = self._model()
        opd_losses, _, _ = compute_opd_item_loss(
            model = ref_model,
            moved_inputs = opd_inputs,
            prompt_len = opd_prompt_len,
            gen_ids = opd_gen,
            opd_loss = "rkl32",
            kl_tail = True,
            chunk_size = 4,
            loss_impl = "chunked",
            teacher_ids = top_ids,
            teacher_lp = top_lp,
        )
        dpo_loss, _, _, _ = dpo_joint_loss(
            model = ref_model,
            pos_inputs = pos_inputs,
            pos_loss_index = pos_idx,
            pos_loss_targets = pos_tgt,
            pos_ref_lp = pos_ref,
            neg_inputs = neg_inputs,
            neg_loss_index = neg_idx,
            neg_loss_targets = neg_tgt,
            neg_ref_lp = neg_ref,
            beta = 0.2,
            weight = 0.5,
            chunk_size = 4,
        )
        (opd_losses.mean() + dpo_loss).backward()
        ref_grads = {n: p.grad.clone() for n, p in ref_model.named_parameters() if p.grad is not None}
        ref_params = [(n, p) for n, p in ref_model.named_parameters() if p.grad is not None]
        ref_opt = torch.optim.AdamW(
            params = [p for _, p in ref_params],
            lr = 1e-4,
            betas = (0.9, 0.999),
            eps = 1e-8,
            weight_decay = 0.0,
            fused = True,
        )
        ref_opt.step()

        # 分步微批：OPD -> DPO neg -> DPO pos，通过 HostContext.accumulate 累加到主机张量并 HostAdamW 更新
        host_model = self._model()
        trainable_names = [n for n, _ in ref_params]
        hosts = {
            name: host_model.get_parameter(target = name).detach().clone()
            for name in trainable_names
        }
        accumulators = {name: torch.zeros_like(input = tensor) for name, tensor in hosts.items()}
        started = set()
        convert_buf = torch.empty(size = (CHUNK,), dtype = torch.float32)

        def after_micro_batch():
            for name in trainable_names:
                param = host_model.get_parameter(target = name)
                if param.grad is None:
                    continue
                accumulate(
                    target = accumulators[name],
                    source = param.grad,
                    first = name not in started,
                    buffer = convert_buf,
                )
                started.add(name)
                param.grad = None

        opd_losses_2, _, _ = compute_opd_item_loss(
            model = host_model,
            moved_inputs = opd_inputs,
            prompt_len = opd_prompt_len,
            gen_ids = opd_gen,
            opd_loss = "rkl32",
            kl_tail = True,
            chunk_size = 4,
            loss_impl = "chunked",
            teacher_ids = top_ids,
            teacher_lp = top_lp,
        )
        opd_losses_2.mean().backward()
        after_micro_batch()

        dpo_dual_microbatch_step(
            model = host_model,
            pos_inputs = pos_inputs,
            pos_loss_index = pos_idx,
            pos_loss_targets = pos_tgt,
            pos_ref_lp = pos_ref,
            neg_inputs = neg_inputs,
            neg_loss_index = neg_idx,
            neg_loss_targets = neg_tgt,
            neg_ref_lp = neg_ref,
            beta = 0.2,
            weight = 0.5,
            chunk_size = 4,
            after_backward = after_micro_batch,
        )

        for name in trainable_names:
            torch.testing.assert_close(
                actual = accumulators[name],
                expected = ref_grads[name],
                rtol = 1e-5,
                atol = 1e-6,
                msg = f"accumulated grad {name}",
            )

        context = HostContext(seed = 0)
        context.accumulated = {id(hosts[name]): accumulators[name] for name in started}
        host_opt = HostAdamW(
            params = [hosts[name] for name in trainable_names],
            lr = 1e-4,
            betas = (0.9, 0.999),
            eps = 1e-8,
            weight_decay = 0.0,
            master = True,
            stochastic = False,
            context = context,
        )
        host_opt.step()

        for name, ref_param in ref_params:
            torch.testing.assert_close(
                actual = hosts[name],
                expected = ref_param.detach(),
                rtol = 1e-4,
                atol = 1e-5,
                msg = name,
            )


if __name__ == "__main__":
    unittest.main()
