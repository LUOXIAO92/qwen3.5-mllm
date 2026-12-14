"""生成中检测循环（pipeline/eval/loop_stop.py）、离线测算（loop_sim.py）与冒烟判定（mm_smoke.py）的单元测试：
python -m unittest pipeline.eval.tests.test_loop_stop

只在 CPU 上运行，用假的引擎代替 vLLM：

- PrefixTest：degeneration_onset 对前缀判定出循环时，对完整序列也判定出循环，起点不晚于前缀上的起点。
- JudgeTest：停止规则 C。原样循环判出即停（与 N 无关）；N = 0 时近似循环判出即停；N > 0 时判出后等 N 个 token、最新窗口
  仍达阈值才停；已经结束的近似重复段（例如一张表）不停；等完不停之后，最新窗口再达阈值时重新等 N 个；写到旧上限时仍在近似
  循环中的回答按「循环持续」估计停下的位置。
- EngineTest：包住引擎后交给 vllm_generate.generate_all：循环的请求在判定出循环的那一次检查时中止，结果为已生成的全部
  token，finish_reason 为 loop，记下类型与起点（近似循环另记开始等待的位置）；自己写完的请求结果不变、不判定；写到上限的
  请求在结束时再判定一次；中止后引擎再交出的结果不收；请求不是 DELTA、要了 logprobs、没有给 N 时报错。
- SmokeTest：冒烟脚本找最新的检查点、各项共同的判定。
"""

import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pipeline.eval import mm_local, mm_smoke, vllm_generate
from pipeline.eval.loop_sim import simulate
from pipeline.eval.loop_stop import LoopStopEngine
from pipeline.replay.degeneration import degeneration_onset, is_monotonic_timestamp_schedule, loop_onset, near_loop_onset

DELTA = "DELTA"


def random_ids(rng, count: int) -> list:
    return [rng.randrange(1000, 200000) for _ in range(count)]


def exact_loop(rng, head: int, period: int, total: int) -> list:
    ids = random_ids(rng = rng, count = head)
    unit = random_ids(rng = rng, count = period)
    while len(ids) < total:
        ids.extend(unit)
    return ids[:total]


def near_segment(rng, count: int, length: int = 24) -> list:
    """每次只换一个数的同一句话（句长 24：4-gram 中约 5/6 在前文出现过，达到近似循环的阈值，又不是原样循环）。"""
    sentence = random_ids(rng = rng, count = length)
    ids = []
    while len(ids) < count:
        ids.extend(sentence[:5] + [rng.randrange(1000, 200000)] + sentence[6:])
    return ids[:count]


class PrefixTest(unittest.TestCase):
    def test_prefix_onset_never_earlier(self):
        rng = random.Random(7)
        sequences = [exact_loop(rng = rng, head = rng.randrange(0, 400), period = period, total = 1500) for period in (3, 20, 40, 150, 300)]
        sequences += [random_ids(rng = rng, count = rng.randrange(0, 400)) + near_segment(rng = rng, count = 1200) for _ in range(3)]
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


class JudgeTest(unittest.TestCase):
    def test_exact_stops_at_once(self):
        rng = random.Random(1)
        ids = exact_loop(rng = rng, head = 300, period = 25, total = 6000)
        result = simulate(ids = ids, near_waits = [0, 1024], every = 512, capped = False, cap = 81920)
        self.assertEqual(result[0][0], "exact")
        self.assertEqual(result[0], result[1024])

    def test_near_waits_then_stops(self):
        rng = random.Random(2)
        ids = random_ids(rng = rng, count = 300) + near_segment(rng = rng, count = 6000)
        self.assertIsNone(loop_onset(ids = ids))
        self.assertIsNotNone(near_loop_onset(ids = ids))
        result = simulate(ids = ids, near_waits = [0, 1024, 2048], every = 512, capped = False, cap = 81920)
        kind, first, _ = result[0]
        self.assertEqual(kind, "near")
        self.assertEqual(result[1024], ("near", first + 1024, False))
        self.assertEqual(result[2048], ("near", first + 2048, False))

    def test_finished_segment_not_stopped(self):
        # 一段近似重复（例如一张表）之后回到正常文字：判出即停时会停，等 1,024 个 token 时最新窗口已不再重复，不停
        rng = random.Random(3)
        ids = random_ids(rng = rng, count = 300) + near_segment(rng = rng, count = 700) + random_ids(rng = rng, count = 3000)
        result = simulate(ids = ids, near_waits = [0, 1024], every = 512, capped = False, cap = 81920)
        self.assertEqual(result[0][0], "near")
        self.assertEqual(result[1024], (None, None, False))

    def test_rearm(self):
        # 第一段近似重复结束后不停；后面又进入近似循环时，从最新窗口再达阈值的判定点起重新等 1,024 个 token
        rng = random.Random(4)
        first = random_ids(rng = rng, count = 300) + near_segment(rng = rng, count = 700) + random_ids(rng = rng, count = 1500)
        ids = first + near_segment(rng = rng, count = 6000)
        kind, point, _ = simulate(ids = ids, near_waits = [1024], every = 512, capped = False, cap = 81920)[1024]
        self.assertEqual(kind, "near")
        self.assertGreater(point - len(first), 1024)
        self.assertLess(point - len(first), 1024 + 2 * 512 + 256)

    def test_extended_estimate(self):
        # 写到旧上限 2,048 时还在近似循环中、等待还没满：按循环持续估计在等满之后的第一个判定点停下
        rng = random.Random(5)
        ids = random_ids(rng = rng, count = 600) + near_segment(rng = rng, count = 1448)
        result = simulate(ids = ids, near_waits = [0, 4096], every = 512, capped = True, cap = 81920)
        self.assertEqual(result[0][0], "near")
        kind, point, extended = result[4096]
        self.assertEqual((kind, extended), ("near", True))
        self.assertEqual(point % 512, 0)
        self.assertGreaterEqual(point, 1024 + 4096)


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
            self.active.pop(request_id)
            # 中止前已经算好的一步仍会交出（真实引擎中会被丢掉）
            self.late.append(request_id)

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
    def run_all(self, plans: dict, every: int, near_wait: int = 0):
        engine = FakeStreamingEngine(plans = plans)
        wrapped = LoopStopEngine(engine = engine, every = every, near_wait = near_wait, delta = DELTA)
        loops = {}
        requests = [{"index": index, "seed": index, "prompt_token_ids": [index]} for index in range(len(plans))]
        results = vllm_generate.generate_all(
            engine = wrapped,
            requests = requests,
            make_params = lambda request: SimpleNamespace(output_kind = DELTA, logprobs = None),
            max_inflight = 2,
            log = lambda message: None,
            collect = lambda index, output: loops.__setitem__(index, (output.loop_kind, output.loop_onset, output.loop_armed_at)),
        )
        return results, loops, engine, wrapped

    def test_stop_on_loop(self):
        rng = random.Random(3)
        looping = exact_loop(rng = rng, head = 100, period = 25, total = 2000)
        normal = random_ids(rng = rng, count = 300) + [248046]
        capped = random_ids(rng = rng, count = 70) + exact_loop(rng = rng, head = 0, period = 10, total = 120)
        every = 64
        plans = {"r0": (looping, "length"), "r1": (normal, "stop"), "r2": (capped, "length")}
        results, loops, engine, wrapped = self.run_all(plans = plans, every = every, near_wait = 1024)
        # 循环的请求：在第一次判定出循环的检查时中止（检查时已生成的 token 数是第一个跨过 every 倍数的位置）
        ids, reason = results[0]
        self.assertEqual(reason, "loop")
        self.assertEqual(ids, looping[: len(ids)])
        self.assertEqual(loops[0], ("exact", degeneration_onset(ids = ids), None))
        earlier = (len(ids) // every - 1) * every
        self.assertIsNone(degeneration_onset(ids = looping[:earlier]))
        self.assertLess(len(ids) - earlier, every + 3)
        # 生成到底再判定：同样是循环，起点不晚于记下的起点
        self.assertLessEqual(degeneration_onset(ids = looping), loops[0][1])
        self.assertEqual(engine.aborted, ["r0"])
        # 自己写完的请求不变、不判定
        self.assertEqual(results[1], (normal, "stop"))
        self.assertEqual(loops[1], (None, None, None))
        # 写到上限的请求：最后一次周期检查之后才出现的循环在结束时判定出来
        self.assertIsNone(degeneration_onset(ids = capped[: 2 * every + 3]))
        self.assertEqual(results[2], (capped, "loop"))
        self.assertEqual(loops[2][:2], ("exact", degeneration_onset(ids = capped)))
        stats = wrapped.stats()
        self.assertEqual((stats["every"], stats["near_wait"], stats["loops_exact"], stats["loops_near"]), (every, 1024, 2, 0))
        self.assertGreater(stats["checks"], 0)

    def test_near_wait(self):
        rng = random.Random(6)
        looping = random_ids(rng = rng, count = 300) + near_segment(rng = rng, count = 3000)
        near_wait = 256
        results, loops, _, wrapped = self.run_all(plans = {"r0": (looping, "length")}, every = 64, near_wait = near_wait)
        ids, reason = results[0]
        kind, onset, armed = loops[0]
        self.assertEqual((reason, kind), ("loop", "near"))
        self.assertEqual(onset, near_loop_onset(ids = ids))
        self.assertGreaterEqual(len(ids) - armed, near_wait)
        self.assertLess(len(ids) - armed, near_wait + 64 + 3)
        self.assertIsNotNone(near_loop_onset(ids = looping[:armed]))
        self.assertEqual(wrapped.stats()["loops_near"], 1)

    def test_no_loop_unchanged(self):
        rng = random.Random(5)
        plans = {f"r{index}": (random_ids(rng = rng, count = 200 + index) + [248046], "stop") for index in range(4)}
        plans["r4"] = (random_ids(rng = rng, count = 300), "length")
        results, loops, _, wrapped = self.run_all(plans = plans, every = 32)
        for index in range(5):
            self.assertEqual(results[index], plans[f"r{index}"])
            self.assertEqual(loops[index], (None, None, None))
        self.assertEqual(wrapped.stats()["loops_exact"] + wrapped.stats()["loops_near"], 0)

    def test_requires_delta(self):
        wrapped = LoopStopEngine(engine = FakeStreamingEngine(plans = {}), every = 8, near_wait = 0, delta = DELTA)
        with self.assertRaises(ValueError):
            wrapped.add_request(request_id = "r0", prompt = {"prompt_token_ids": [1]}, params = SimpleNamespace(output_kind = "FINAL_ONLY", logprobs = None))
        with self.assertRaises(ValueError):
            wrapped.add_request(request_id = "r0", prompt = {"prompt_token_ids": [1]}, params = SimpleNamespace(output_kind = DELTA, logprobs = 5))
        with self.assertRaises(ValueError):
            LoopStopEngine(engine = None, every = 0, near_wait = 0, delta = DELTA)
        with self.assertRaises(ValueError):
            LoopStopEngine(engine = None, every = 8, near_wait = None, delta = DELTA)


class SmokeTest(unittest.TestCase):
    def test_latest_checkpoint(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            self.assertIsNone(mm_smoke.latest_checkpoint(root = root))
            for step in (2500, 5000):
                (root / f"checkpoint-{step:07d}").mkdir()
                (root / f"checkpoint-{step:07d}" / "projector.safetensors").write_bytes(b"x")
            (root / "checkpoint-0007500").mkdir()  # 还没写完 projector 的不算
            self.assertEqual(mm_smoke.latest_checkpoint(root = root), 5000)

    def test_common_problems(self):
        summary = {
            "responses": 4,
            "prompt_len_mismatch": 0,
            "sampling": {"preset": "card_think_video"},
            "loop_check_every": mm_local.LOOP_CHECK_EVERY,
            "loop_near_wait": mm_local.LOOP_NEAR_WAIT,
            "engine": {"loop_check": {"checks": 3}},
        }
        self.assertEqual(mm_smoke.common_problems(summary = summary, code = 0, bench = "videomme", mode = "think", limit = 4, loop = True), [])
        self.assertEqual(len(mm_smoke.common_problems(summary = summary, code = 0, bench = "mmau", mode = "think", limit = 5, loop = True)), 2)
        self.assertEqual(len(mm_smoke.common_problems(summary = summary, code = 0, bench = "videomme", mode = "think", limit = 4, loop = False)), 1)
        self.assertEqual(mm_smoke.common_problems(summary = None, code = 1, bench = "videomme", mode = "think", limit = 4, loop = True), ["mm_local 退出码 1"])


if __name__ == "__main__":
    unittest.main()


class FakeLlmSide:
    """容器一侧的替身：送出的判定在 delay 次查询之后有结果；verdict(请求编号, 判定点) 给出判定。"""

    def __init__(self, start: int, every: int, verdict, delay: int = 2):
        self.start = start
        self.every = every
        self.verdict = verdict
        self.delay = delay
        self.sent = []
        self.polls = {}

    def submit(self, request_id, at, text):
        name = f"{request_id}-{at}"
        self.sent.append((request_id, at, text))
        self.polls[name] = 0
        return name

    def result(self, name):
        self.polls[name] += 1
        if self.polls[name] <= self.delay:
            return None
        request_id, at = name.rsplit("-", 1)
        return {"verdict": self.verdict(request_id, int(at)), "prompt_tokens": int(at), "cached_tokens": 0, "seconds": 0.1, "error": None}


class LlmCheckTest(unittest.TestCase):
    def run_llm(self, plans: dict, side: FakeLlmSide):
        engine = FakeStreamingEngine(plans = plans, seed = 7)
        wrapped = LoopStopEngine(engine = engine, every = 64, near_wait = 1024, delta = DELTA, llm = side, decode = lambda ids: f"{len(ids)} tokens")
        outputs = {}
        requests = [{"index": index, "seed": index, "prompt_token_ids": [index]} for index in range(len(plans))]
        results = vllm_generate.generate_all(
            engine = wrapped,
            requests = requests,
            make_params = lambda request: SimpleNamespace(output_kind = DELTA, logprobs = None),
            max_inflight = 4,
            log = lambda message: None,
            collect = lambda index, output: outputs.__setitem__(index, output),
        )
        return results, outputs, engine, wrapped

    def test_yes_stops_and_no_continues(self):
        rng = random.Random(11)
        long_ids = random_ids(rng = rng, count = 900)
        plans = {"r0": (long_ids, "length"), "r1": (random_ids(rng = rng, count = 900), "length")}
        side = FakeLlmSide(start = 300, every = 200, verdict = lambda request_id, at: "yes" if request_id == "r0" and at >= 500 else "no")
        results, outputs, engine, wrapped = self.run_llm(plans = plans, side = side)
        ids, reason = results[0]
        self.assertEqual(reason, "loop")
        self.assertEqual(outputs[0].loop_kind, "llm")
        checks = outputs[0].llm_checks
        self.assertEqual([check["verdict"] for check in checks], ["no", "yes"])
        self.assertEqual(outputs[0].loop_onset, checks[-1]["at"])
        self.assertGreaterEqual(checks[0]["at"], 300)
        self.assertGreaterEqual(checks[1]["at"], 500)
        # 判定结果回来之前生成还在继续：停下的长度不小于送出时的长度
        self.assertGreaterEqual(len(ids), checks[-1]["at"])
        self.assertEqual(ids, long_ids[: len(ids)])
        self.assertIn("r0", engine.aborted)
        # 判定一直为 no 的请求写到底，各次判定都记下
        self.assertEqual(results[1][1], "length")
        self.assertTrue(all(check["verdict"] == "no" for check in outputs[1].llm_checks if not check.get("dropped")))
        stats = wrapped.stats()["llm"]
        self.assertEqual(stats["stopped"], 1)
        self.assertEqual(stats["yes"], 1)

    def test_failed_verdict_continues_and_pending_dropped(self):
        rng = random.Random(12)
        plans = {"r0": (random_ids(rng = rng, count = 700), "length"), "r1": (random_ids(rng = rng, count = 330) + [248046], "stop")}
        side = FakeLlmSide(start = 300, every = 200, verdict = lambda request_id, at: None, delay = 60)
        results, outputs, engine, wrapped = self.run_llm(plans = plans, side = side)
        self.assertEqual(results[0][1], "length")
        self.assertEqual(results[1][1], "stop")
        stats = wrapped.stats()["llm"]
        self.assertGreaterEqual(stats["failed"], 1)
        self.assertEqual(stats["stopped"], 0)
        # 短的请求在判定回来前就写完了：判定记为放弃
        self.assertTrue(any(check.get("dropped") for check in outputs[1].llm_checks))
        self.assertEqual(engine.aborted, [])

    def test_thresholds(self):
        from pipeline.eval.llm_repeat import parse_verdict, thresholds

        self.assertEqual(thresholds(max_tokens = 81920), [32768, 49152, 65536])
        self.assertEqual(parse_verdict(content = "is_repeating: yes"), "yes")
        self.assertEqual(parse_verdict(content = "**is_repeating:** No"), "no")
        self.assertIsNone(parse_verdict(content = ""))


class PromptVersionTest(unittest.TestCase):
    def test_versions(self):
        from pipeline.eval.llm_repeat import PROMPT_VERSION, SYSTEM_PROMPTS, Checker

        self.assertEqual(PROMPT_VERSION, 2)
        self.assertTrue(SYSTEM_PROMPTS[2].startswith(SYSTEM_PROMPTS[1].rsplit("Reply with", 1)[0]))
        self.assertIn("random digits", SYSTEM_PROMPTS[2])
        self.assertNotIn("random digits", SYSTEM_PROMPTS[1])
        for prompt in SYSTEM_PROMPTS.values():
            self.assertTrue(prompt.endswith("is_repeating: yes  or  is_repeating: no"))
        self.assertEqual(Checker(base_url = "http://x/v1", model = "m").messages(text = "t")[0]["content"], SYSTEM_PROMPTS[2])
        self.assertEqual(Checker(base_url = "http://x/v1", model = "m", prompt_version = 1).messages(text = "t")[0]["content"], SYSTEM_PROMPTS[1])
        with self.assertRaises(ValueError):
            Checker(base_url = "http://x/v1", model = "m", prompt_version = 9)


class MonotonicScheduleExemptionTest(unittest.TestCase):
    def test_is_monotonic_timestamp_schedule(self):
        good = (
            "10. [4.2, 4.5): alpha\n"
            "11. [4.5, 4.8): bravo\n"
            "12. [4.8, 5.1): charlie\n"
            "13. [5.1, 5.5): delta\n"
            "14. [5.5, "
        )
        self.assertTrue(is_monotonic_timestamp_schedule(text = good))
        self.assertFalse(is_monotonic_timestamp_schedule(text = "1. [0.0, 0.2): a\n2. [0.2, 0.4): b\n3. [0.4, 0.6): c\n"))
        self.assertFalse(is_monotonic_timestamp_schedule(text = good + ("x" * 200)))
        looped_back = (
            "10. [4.2, 4.5): alpha\n"
            "11. [4.5, 4.8): bravo\n"
            "1. [0.0, 0.2): reset\n"
            "2. [0.2, 0.4): again\n"
        )
        self.assertFalse(is_monotonic_timestamp_schedule(text = looped_back))

    def test_loop_stop_exempts_near_loop_on_monotonic_schedule_but_keeps_exact_loop(self):
        rng = random.Random(99)
        near_ids = random_ids(rng = rng, count = 200) + near_segment(rng = rng, count = 2000)
        ex_ids = exact_loop(
            rng = rng,
            head = 150,
            period = 25,
            total = 1500,
        )

        fake = FakeStreamingEngine(plans = {
            "r0": (near_ids + [248046], "stop"),
            "r1": (ex_ids, "length"),
        })
        mono_text = "1. [0.0, 0.2): a\n2. [0.2, 0.4): b\n3. [0.4, 0.6): c\n4. [0.6, 0.8): d\n5. [0.8, "
        wrapped = LoopStopEngine(
            engine = fake,
            every = 512,
            near_wait = 512,
            delta = DELTA,
            decode = lambda _ids: mono_text,
        )
        outputs = {}
        results = vllm_generate.generate_all(
            engine = wrapped,
            requests = [
                {"index": 0, "seed": 1, "prompt_token_ids": [1, 2]},
                {"index": 1, "seed": 2, "prompt_token_ids": [1, 2]},
            ],
            make_params = lambda request: SimpleNamespace(output_kind = DELTA, logprobs = None),
            max_inflight = 2,
            log = lambda _m: None,
            collect = lambda index, output: outputs.__setitem__(index, output),
        )
        # r0 触发近似循环但因单调时间表被豁免并正常写到 stop；r1 为 16-gram 原样循环绝不豁免
        self.assertEqual(results[0][1], "stop")
        self.assertGreaterEqual(outputs[0].near_loop_exemptions, 1)
        self.assertEqual(results[1][1], "loop")
        self.assertEqual(outputs[1].loop_kind, "exact")
        stats = wrapped.stats()
        self.assertEqual(stats["loops_near"], 0)
        self.assertEqual(stats["loops_exact"], 1)
        self.assertGreaterEqual(stats["near_loop_exemptions"], 1)
