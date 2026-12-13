"""LinearReverseTopKL（rkl32）与 mixed_token_losses rkl32 路径的 CPU 单元测试：
python -m unittest pipeline.train.tests.test_reverse_kl
"""

import unittest

import torch
import torch.nn.functional as F

from pipeline.train.model import linear_reverse_top_kl, mixed_token_losses
from pipeline.train.replay import REPLAY_LOSSES, text_batch
from pipeline.train.tests.test_offload import MODEL_DIR, tiny_model
from pipeline.train.tests.test_replay import tiny_text_sample


def reference_reverse_top_kl(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    top_ids: torch.Tensor,
    top_lp: torch.Tensor,
    tail: bool,
) -> torch.Tensor:
    """显式展开全词表 [N, V] 的反向 KL 参考实现（float64 自动求导对照用）。"""
    logits = hidden @ weight.t()
    log_q_all = F.log_softmax(input = logits, dim = -1)
    q_all = log_q_all.exp()
    log_q_top = log_q_all.gather(dim = -1, index = top_ids)
    q_top = q_all.gather(dim = -1, index = top_ids)
    ref_lp = top_lp.double()
    loss = (q_top * (log_q_top - ref_lp)).sum(dim = -1)
    if tail:
        mask = torch.ones_like(input = q_all, dtype = torch.bool)
        mask.scatter_(dim = -1, index = top_ids, value = False)
        q_tail = q_all[mask].view(q_all.shape[0], -1).sum(dim = -1)
        log_q_tail = q_tail.clamp(min = 1e-30).log()
        ref_tail = (1.0 - ref_lp.exp().sum(dim = -1)).clamp(min = 0.0)
        log_ref_tail = ref_tail.clamp(min = 1e-12).log()
        loss = loss + q_tail * (log_q_tail - log_ref_tail)
    return loss


class ReverseKLTest(unittest.TestCase):
    """核对 LinearReverseTopKL 的前向损失与对 hidden_states / weight 的精确分块反传梯度。"""

    def setUp(self):
        generator = torch.Generator().manual_seed(42)
        self.count = 17
        self.dim = 24
        self.vocab = 96
        self.k = 32
        self.hidden = torch.randn(size = (self.count, self.dim), dtype = torch.float64, generator = generator)
        self.weight = torch.randn(size = (self.vocab, self.dim), dtype = torch.float64, generator = generator) * 0.2
        self.top_ids = torch.stack(
            tensors = [torch.randperm(n = self.vocab, generator = generator)[: self.k] for _ in range(self.count)],
        )
        probs = torch.distributions.Dirichlet(
            concentration = torch.ones(size = (self.k + 1,), dtype = torch.float64),
        ).sample(sample_shape = (self.count,))[:, : self.k]
        self.top_lp = probs.log()
        self.targets = torch.randint(
            low = 0,
            high = self.vocab,
            size = (self.count,),
            generator = generator,
        )
        self.scale = torch.rand(size = (self.count,), dtype = torch.float64, generator = generator) + 0.1

    def _run_case(self, tail: bool, weight_grad: bool, chunk_size: int, top_lp_override: torch.Tensor | None = None):
        top_lp = self.top_lp if top_lp_override is None else top_lp_override
        hidden = self.hidden.clone().requires_grad_(requires_grad = True)
        weight = self.weight.clone().requires_grad_(requires_grad = weight_grad)
        losses, nll, correct = linear_reverse_top_kl(
            hidden_states = hidden,
            weight = weight,
            top_ids = self.top_ids,
            top_lp = top_lp.float(),
            targets = self.targets,
            tail = tail,
            chunk_size = chunk_size,
        )
        (losses * self.scale.float()).sum().backward()

        ref_hidden = self.hidden.clone().requires_grad_(requires_grad = True)
        ref_weight = self.weight.clone().requires_grad_(requires_grad = weight_grad)
        expected = reference_reverse_top_kl(
            hidden = ref_hidden,
            weight = ref_weight,
            top_ids = self.top_ids,
            top_lp = top_lp.float().double(),
            tail = tail,
        )
        (expected * self.scale).sum().backward()

        logits = self.hidden @ self.weight.t()
        expected_nll = F.cross_entropy(input = logits, target = self.targets, reduction = "none")
        torch.testing.assert_close(
            actual = losses.double(),
            expected = expected.detach(),
            rtol = 1e-4,
            atol = 1e-5,
        )
        torch.testing.assert_close(
            actual = nll.double(),
            expected = expected_nll,
            rtol = 1e-5,
            atol = 1e-5,
        )
        self.assertTrue(torch.equal(input = correct, other = logits.argmax(dim = -1) == self.targets))
        torch.testing.assert_close(
            actual = hidden.grad,
            expected = ref_hidden.grad,
            rtol = 1e-4,
            atol = 1e-5,
        )
        if weight_grad:
            torch.testing.assert_close(
                actual = weight.grad,
                expected = ref_weight.grad,
                rtol = 1e-4,
                atol = 1e-5,
            )
        else:
            self.assertIsNone(weight.grad)

    def test_matches_full_vocab_multi_chunk(self):
        for tail in (False, True):
            for weight_grad in (False, True):
                for chunk_size in (1, 5, 100):
                    with self.subTest(tail = tail, weight_grad = weight_grad, chunk_size = chunk_size):
                        self._run_case(tail = tail, weight_grad = weight_grad, chunk_size = chunk_size)

    def test_zero_tail_mass_stable(self):
        """当教师 top-32 概率之和等于或略大于 1（p_tail == 0）时，clamp(1e-12) 保持有限值且梯度一致。"""
        full_probs = torch.distributions.Dirichlet(
            concentration = torch.ones(size = (self.k,), dtype = torch.float64),
        ).sample(sample_shape = (self.count,)) * 1.001
        self._run_case(
            tail = True,
            weight_grad = True,
            chunk_size = 6,
            top_lp_override = full_probs.log(),
        )

    def test_minimum_at_reference(self):
        """tail = True 且学生分布等于教师分布时，反向 KL 损失与梯度均为 0。"""
        vocab = 40
        weight = torch.eye(vocab, dtype = torch.float64)
        top_ids = torch.arange(32)[None]
        probs = torch.distributions.Dirichlet(
            concentration = torch.ones(size = (vocab,), dtype = torch.float64),
        ).sample()
        hidden = probs.log()[None].clone().requires_grad_(requires_grad = True)
        losses, _, _ = linear_reverse_top_kl(
            hidden_states = hidden,
            weight = weight,
            top_ids = top_ids,
            top_lp = probs[:32].log()[None].float(),
            targets = torch.zeros(size = (1,), dtype = torch.long),
            tail = True,
            chunk_size = 16,
        )
        losses.sum().backward()
        self.assertLess(abs(float(losses.detach())), 1e-5)
        self.assertLess(float(hidden.grad.abs().max()), 1e-5)

    def test_rkl32_in_replay_losses(self):
        self.assertIn("rkl32", REPLAY_LOSSES)


@unittest.skipUnless((MODEL_DIR / "config.json").exists(), "需要阶段 1 模型目录中的代码与配置")
class TinyModelReverseKLTest(unittest.TestCase):
    """在缩小模型上核对 mixed_token_losses(..., kl_mode = 'rkl32') 与全词表反向 KL 梯度一致。"""

    def setUp(self):
        from pipeline.train.check_packing import reference_linear_attention

        self.reference = reference_linear_attention()
        self.reference.__enter__()

    def tearDown(self):
        self.reference.__exit__(None, None, None)

    def _model(self):
        from pipeline.train.model import LANGUAGE_MODEL_PREFIXES

        model = tiny_model(dtype = torch.float32, device = "cpu")
        for name, parameter in model.named_parameters():
            if name.startswith(LANGUAGE_MODEL_PREFIXES):
                parameter.requires_grad_(requires_grad = True)
        return model

    def test_mixed_token_losses_rkl32(self):
        from pipeline.train.model import move_batch

        sample = tiny_text_sample(kl = True)
        model = self._model()
        inputs = move_batch(
            batch = text_batch(samples = [sample], kl = True),
            device = "cpu",
            feature_dtype = torch.float32,
        )
        losses, _, _ = mixed_token_losses(
            model = model,
            inputs = inputs,
            kl_tail = True,
            kl_mode = "rkl32",
            chunk_size = 7,
        )
        losses.sum().backward()
        got = {name: parameter.grad.clone() for name, parameter in model.named_parameters() if parameter.grad is not None}

        reference = self._model()
        ids = torch.from_numpy(sample["ids"])[None]
        hidden = reference.model.language_model(input_ids = ids, use_cache = False).last_hidden_state[0]
        positions = torch.arange(12, 30)
        expected = reference_reverse_top_kl(
            hidden = hidden[positions - 1].double(),
            weight = reference.lm_head.weight.double(),
            top_ids = torch.from_numpy(sample["teacher_ids"]),
            top_lp = torch.from_numpy(sample["teacher_lp"]),
            tail = True,
        )
        expected.sum().backward()
        torch.testing.assert_close(
            actual = losses,
            expected = expected.float(),
            rtol = 1e-4,
            atol = 1e-4,
        )
        want = {name: parameter.grad for name, parameter in reference.named_parameters() if parameter.grad is not None}
        self.assertEqual(set(got), set(want))
        for name in want:
            torch.testing.assert_close(
                actual = got[name],
                expected = want[name],
                rtol = 1e-3,
                atol = 1e-5,
                msg = name,
            )


if __name__ == "__main__":
    unittest.main()
