"""KL散度评测（任务 #80）的单元测试：python -m unittest pipeline.eval.tests.test_lm_kl

只在 CPU 上运行：

- kl_chunk 与直接按定义逐项相加的 KL散度一致，最高概率 token 是否相同也一致；两个模型相同时 KL散度为 0。
- 缩小的随机初始化模型上：右填充的一批与每条单独算的 KL散度相同（线性注意力换回 PyTorch 参考实现）；用参考模型自己的
  top-32 算出的 KL损失（top-32，replay）不大于全词表的 KL散度（把 top-32 之外的 token 合成一项只会让 KL散度变小）。
"""

import unittest

import numpy as np
import torch

from pipeline.eval.lm_kl import kl_chunk, score_batch
from pipeline.eval.tests.test_replay_evals import HAS_MODEL, reference_kernels
from pipeline.train.tests.test_offload import tiny_model


class KlChunkTest(unittest.TestCase):
    def test_matches_definition(self):
        generator = torch.Generator().manual_seed(0)
        ref_hidden = torch.randn(size = (6, 16), generator = generator)
        hidden = torch.randn(size = (6, 16), generator = generator)
        ref_weight = torch.randn(size = (50, 16), generator = generator)
        weight = torch.randn(size = (50, 16), generator = generator)
        kl, same = kl_chunk(
            ref_hidden = ref_hidden,
            hidden = hidden,
            ref_weight = ref_weight,
            weight = weight,
        )
        p = torch.softmax(input = ref_hidden @ ref_weight.T, dim = -1).double()
        q = torch.softmax(input = hidden @ weight.T, dim = -1).double()
        want = (p * (p.log() - q.log())).sum(dim = -1)
        np.testing.assert_allclose(actual = kl.double().numpy(), desired = want.numpy(), rtol = 1e-4, atol = 1e-5)
        self.assertEqual(same.tolist(), (p.argmax(dim = -1) == q.argmax(dim = -1)).tolist())

    def test_same_model_is_zero(self):
        generator = torch.Generator().manual_seed(1)
        hidden = torch.randn(size = (4, 16), generator = generator)
        weight = torch.randn(size = (50, 16), generator = generator)
        kl, same = kl_chunk(
            ref_hidden = hidden,
            hidden = hidden,
            ref_weight = weight,
            weight = weight,
        )
        self.assertTrue(torch.all(kl.abs() < 1e-6))
        self.assertTrue(bool(same.all()))


@unittest.skipUnless(HAS_MODEL, "需要阶段 1 模型目录中的代码与配置")
class ScoreBatchTest(unittest.TestCase):
    def setUp(self):
        self.ref_model = tiny_model(dtype = torch.float32, device = "cpu")
        self.model = tiny_model(dtype = torch.float32, device = "cpu")
        with torch.no_grad():
            for parameter in self.model.model.language_model.parameters():
                parameter.add_(other = 0.05 * torch.randn_like(input = parameter))
        rng = np.random.default_rng(seed = 0)
        self.sequences = []
        for length, start in ((40, 5), (23, 9), (31, 1)):
            ids = rng.integers(low = 100, high = 3000, size = length).astype(np.int64)
            self.sequences.append((ids, np.arange(start = start, stop = length)))

    def reference_top32(self, sequences):
        """参考模型在这些位置上的 top-32（与回放目录 teacher/ 保存的内容相同：token 与对数概率）和实际 token。"""
        teacher = []
        with torch.inference_mode():
            for ids, positions in sequences:
                hidden = self.ref_model.model.language_model(input_ids = torch.from_numpy(ids)[None], use_cache = False).last_hidden_state[0]
                logits = torch.nn.functional.linear(input = hidden[torch.from_numpy(positions - 1)], weight = self.ref_model.lm_head.weight)
                top_lp, top_ids = torch.log_softmax(input = logits.float(), dim = -1).topk(k = 32, dim = -1)
                teacher.append((top_ids.numpy(), top_lp.numpy(), ids[positions]))
        return teacher

    def test_padded_batch_matches_single(self):
        with reference_kernels():
            together = score_batch(
                ref_model = self.ref_model,
                model = self.model,
                sequences = self.sequences,
                chunk_size = 7,
            )
            alone = [
                score_batch(
                    ref_model = self.ref_model,
                    model = self.model,
                    sequences = [sequence],
                    chunk_size = 512,
                )[0]
                for sequence in self.sequences
            ]
        for got, want in zip(together, alone):
            np.testing.assert_allclose(actual = got[0], desired = want[0], rtol = 1e-4, atol = 1e-5)
            self.assertTrue(np.all(got[0] > 0))

    def test_top32_loss_not_above_kl(self):
        with reference_kernels():
            teacher = self.reference_top32(sequences = self.sequences)
            scored = score_batch(
                ref_model = self.ref_model,
                model = self.model,
                sequences = self.sequences,
                chunk_size = 16,
                teacher = teacher,
            )
        for kl, _, top_kl in scored:
            self.assertTrue(np.all(top_kl <= kl + 1e-5))
            self.assertTrue(np.all(top_kl > 0))

    def test_reference_against_itself(self):
        with reference_kernels():
            scored = score_batch(
                ref_model = self.ref_model,
                model = self.ref_model,
                sequences = self.sequences,
                chunk_size = 16,
            )
        for kl, same, _ in scored:
            self.assertTrue(np.all(np.abs(kl) < 1e-6))
            self.assertTrue(bool(same.all()))


if __name__ == "__main__":
    unittest.main()
