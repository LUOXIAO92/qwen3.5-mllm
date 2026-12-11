"""生成中检测循环（pipeline/eval/loop_stop.py）的单元测试：python -m unittest pipeline.eval.tests.test_loop_stop

只在 CPU 上运行，用假的引擎代替 vLLM：

- PrefixTest：degeneration_onset 对前缀判定出循环时，对完整序列也判定出循环，起点不晚于前缀上的起点（原样循环、近似循环、
  随机文本中都成立）。
- EngineTest：包住引擎后交给 vllm_generate.generate_all：循环的请求在判定出循环的那一次检查时中止，结果为已生成的全部
  token，finish_reason 为 loop，loop_onset 为这些 token 上的起点；自己写完的请求结果不变、不判定；写到上限的请求在结束时
  再判定一次；中止后引擎再交出的结果不收；请求不是 DELTA 或要了 logprobs 时报错。
"""

import random
import unittest
from types import SimpleNamespace

from pipeline.eval import vllm_generate
from pipeline.eval.loop_stop import LoopStopEngine
from pipeline.replay.degeneration import degeneration_onset

DELTA = "DELTA"


def random_ids(rng, count: int) -> list:
    return [rng.randrange(1000, 200000) for _ in range(count)]


def exact_loop(rng, head: int, period: int, total: int) -> list:
    ids = random_ids(rng = rng, count = head)
    unit = random_ids(rng = rng, count = period)
    while len(ids) < total:
        ids.extend(unit)
    return ids[:total]


def near_loop(rng, head: int, total: int) -> list:
    """每次只换一个数的同一句话。"""
    ids = random_ids(rng = rng, count = head)
    sentence = random_ids(rng = rng, count = 12)
    while len(ids) < total:
        ids.extend(sentence[:5] + [rng.randrange(1000, 200000)] + sentence[6:])
    return ids[:total]


class PrefixTest(unittest.TestCase):
    def test_prefix_onset_never_earlier(self):
        rng = random.Random(7)
        sequences = [exact_loop(rng = rng, head = rng.randrange(0, 400), period = period, total = 1500) for period in (3, 20, 40, 150, 300)]
        sequences += [near_loop(rng = rng, head = rng.randrange(0, 400), total = 1500) for _ in range(3)]
        sequences += [random_ids(rng = rng, count = 1500) for _ in range(2)]
        for ids in sequences:
            full = degeneration_onset(ids = ids)
            for length in range(32, len(ids) + 1, 32):
                onset = degeneration_onset(ids = ids[:length])
                if onset is None:
                    continue
                self.assertIsNotNone(full)
                self.assertLessEqual(full, onset)
        self.assertIsNone(degeneration_onset(ids = sequences[-1]))


class FakeStreamingEngine:
    """每一步给每条在途请求交出 1–3 个新 token（DELTA），写完预定的 token 时以预定的原因结束。"""

    def __init__(self, plans: dict, seed: int = 0):
        self.plans = plans
        self.rng = random.Random(seed)
        self.active = {}
        self.aborted = []
        self.late = []

    def add_request(self, request_id, prompt, params):
        self.active[request_id] = {"sent": 0, "prompt": list(prompt["prompt_token_ids"])}

    def has_unfinished_requests(self):
        return bool(self.active)

    def do_log_stats_with_interval(self):
        pass

    def abort_request(self, request_ids):
        for request_id in request_ids:
            self.aborted.append(request_id)
            state = self.active.pop(request_id)
            # 中止前已经算好的一步仍会交出（真实引擎中会被丢掉）
            self.late.append(request_id)
            state["late"] = True

    def step(self):
        outputs = []
        for request_id in list(self.active):
            state = self.active[request_id]
            ids, reason = self.plans[request_id]
            count = self.rng.randrange(1, 4)
            delta = ids[state["sent"]: state["sent"] + count]
            state["sent"] += len(delta)
            finished = state["sent"] >= len(ids)
            completion = SimpleNamespace(token_ids = delta, finish_reason = reason if finished else None, logprobs = None)
            outputs.append(SimpleNamespace(request_id = request_id, prompt_token_ids = state["prompt"], outputs = [completion], finished = finished))
            if finished:
                del self.active[request_id]
        for request_id in self.late:
            completion = SimpleNamespace(token_ids = [5], finish_reason = None, logprobs = None)
            outputs.append(SimpleNamespace(request_id = request_id, prompt_token_ids = [], outputs = [completion], finished = False))
        self.late = []
        return outputs


class EngineTest(unittest.TestCase):
    def run_all(self, plans: dict, every: int):
        engine = FakeStreamingEngine(plans = plans)
        wrapped = LoopStopEngine(engine = engine, every = every, delta = DELTA)
        onsets = {}
        requests = [{"index": index, "seed": index, "prompt_token_ids": [index]} for index in range(len(plans))]
        results = vllm_generate.generate_all(
            engine = wrapped,
            requests = requests,
            make_params = lambda request: SimpleNamespace(output_kind = DELTA, logprobs = None),
            max_inflight = 2,
            log = lambda message: None,
            collect = lambda index, output: onsets.__setitem__(index, output.loop_onset),
        )
        return results, onsets, engine, wrapped

    def test_stop_on_loop(self):
        rng = random.Random(3)
        looping = exact_loop(rng = rng, head = 100, period = 25, total = 2000)
        normal = random_ids(rng = rng, count = 300) + [248046]
        capped = random_ids(rng = rng, count = 70) + exact_loop(rng = rng, head = 0, period = 10, total = 120)
        every = 64
        plans = {"r0": (looping, "length"), "r1": (normal, "stop"), "r2": (capped, "length")}
        results, onsets, engine, wrapped = self.run_all(plans = plans, every = every)
        # 循环的请求：在第一次判定出循环的检查时中止（检查时已生成的 token 数是第一个跨过 every 倍数的位置）
        ids, reason = results[0]
        self.assertEqual(reason, "loop")
        self.assertEqual(ids, looping[: len(ids)])
        self.assertIsNotNone(degeneration_onset(ids = ids))
        self.assertEqual(onsets[0], degeneration_onset(ids = ids))
        earlier = (len(ids) // every - 1) * every
        self.assertIsNone(degeneration_onset(ids = looping[:earlier]))
        self.assertLess(len(ids) - earlier, every + 3)
        # 生成到底再判定：同样是循环，起点不晚于记下的起点
        self.assertLessEqual(degeneration_onset(ids = looping), onsets[0])
        self.assertEqual(engine.aborted, ["r0"])
        # 自己写完的请求不变、不判定
        self.assertEqual(results[1], (normal, "stop"))
        self.assertIsNone(onsets[1])
        # 写到上限的请求：最后一次周期检查之后才出现的循环在结束时判定出来
        self.assertIsNone(degeneration_onset(ids = capped[: 2 * every + 3]))
        self.assertEqual(results[2], (capped, "loop"))
        self.assertEqual(onsets[2], degeneration_onset(ids = capped))
        stats = wrapped.stats()
        self.assertEqual((stats["every"], stats["loops"]), (every, 2))
        self.assertGreater(stats["checks"], 0)

    def test_no_loop_unchanged(self):
        rng = random.Random(5)
        plans = {f"r{index}": (random_ids(rng = rng, count = 200 + index) + [248046], "stop") for index in range(4)}
        plans["r4"] = (random_ids(rng = rng, count = 300), "length")
        results, onsets, _, wrapped = self.run_all(plans = plans, every = 32)
        for index in range(5):
            self.assertEqual(results[index], plans[f"r{index}"])
            self.assertIsNone(onsets[index])
        self.assertEqual(wrapped.stats()["loops"], 0)

    def test_requires_delta(self):
        wrapped = LoopStopEngine(engine = FakeStreamingEngine(plans = {}), every = 8, delta = DELTA)
        with self.assertRaises(ValueError):
            wrapped.add_request(request_id = "r0", prompt = {"prompt_token_ids": [1]}, params = SimpleNamespace(output_kind = "FINAL_ONLY", logprobs = None))
        with self.assertRaises(ValueError):
            wrapped.add_request(request_id = "r0", prompt = {"prompt_token_ids": [1]}, params = SimpleNamespace(output_kind = DELTA, logprobs = 5))
        with self.assertRaises(ValueError):
            LoopStopEngine(engine = None, every = 0, delta = DELTA)


if __name__ == "__main__":
    unittest.main()
