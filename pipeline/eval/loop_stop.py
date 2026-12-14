"""生成时检测循环并提前结束（任务 #72 的多模态评测用，由 mm_vllm_worker 在 job.json 的 loop_check_every 大于 0 时启用）。

判定用回放数据筛掉循环的规则（pipeline/replay/degeneration.py，参数都用那里的默认值），对这条请求已经生成的全部
token id 判定，每条请求每多生成 every 个 token 判定一次。用户 12-11 定的停止规则（C）：

- 原样循环（loop_onset）判出即停；
- 近似循环（near_loop_onset）判出后，再生成 near_wait（N）个 token；到那时（N 之后的第一次判定）最新的窗口（最后
  256 个位置）的局部重复率仍达阈值 0.75，才停下；没有达到时不停，以后某次判定时最新窗口再达到阈值，重新等 N 个 token；
- N 为 0 时近似循环判出即停（与原样循环相同，即方案 A）。

停下的请求 finish_reason 记为 "loop"，loop_kind 为 "exact"（原样）或 "near"（近似），loop_onset 为判定出的起点（在生成
部分中的位置，从 0 起；两种都判出时取较早的）；近似循环另记 loop_armed_at（开始等 N 个 token 时已生成的 token 数）。
写到生成上限而结束（finish_reason 为 "length"）的请求在结束时按同样的规则再判定一次，会停下时同样记为 "loop"。自己写完
（遇到结束符）的请求不判定，结果不变。

与「生成到底再判定」一致：只有 degeneration_onset 判出循环时才会停；degeneration_onset 对前缀判出循环时，对更长的序列
也一定判出，起点不晚于前缀上的起点（原样循环：前缀中距离相同的一串位置在更长的序列中仍是同一串，只会更长；近似循环：
前缀中各窗口的局部重复率在更长的序列中不变）。所以停下的请求生成到底后同样会被判为循环，停下的位置只会更晚、不会更早。

实现：LoopJudge 是一条请求的判定状态；LoopStopEngine 包住 vLLM 的 LLMEngine，交给 vllm_generate.generate_all
（generate_all 本身不改）。请求要用 RequestOutputKind.DELTA，每一步取到各条新生成的 token 累加起来；step() 只向
generate_all 交出结束的请求（自己写完的、写到上限的、因循环中止的），token_ids 为这条请求生成的全部 token。不支持逐步的
对数概率（logprobs）。离线测算（pipeline/eval/loop_sim.py）用同一个 LoopJudge。

另可加 LLM 重复判定（llm 为 pipeline.eval.llm_repeat.WorkerSide，decode 把 token id 解码成文字）：每条请求生成到 llm.start 个
token 起、每多 llm.every 个 token，把已生成的全部文字交给宿主机转发的判定模型；同一条请求同时只有一个判定在等。判定为 yes 时中止
这条请求，loop_kind 为 "llm"，loop_onset 为送去判定时的 token 数。各次判定记在结果的 llm_checks 中。
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

from pipeline.replay.degeneration import (
    NEAR_LOOP_THRESHOLD,
    is_monotonic_timestamp_schedule,
    local_repeat,
    loop_onset,
)

NEAR_EXEMPT_TAIL_TOKENS = 600


def near_onset_of(rates, repeated):
    """与 degeneration.near_loop_onset 相同（直接用 local_repeat 的结果，免得算两遍）。"""
    hit = np.flatnonzero(rates >= NEAR_LOOP_THRESHOLD)
    if len(hit) == 0:
        return None
    start = int(hit[0])
    return start + int(np.argmax(repeated[start:] > 0))


def features(ids: list) -> tuple:
    """一次判定要用的量：(原样循环的起点, 近似循环的起点, 最新窗口是否达到阈值)，没有判出的起点为 None。"""
    exact = loop_onset(ids = ids)
    rates, repeated = local_repeat(ids = ids)
    near = near_onset_of(rates = rates, repeated = repeated)
    latest = bool(len(rates) > 0 and rates[-1] >= NEAR_LOOP_THRESHOLD)
    return exact, near, latest


class LoopJudge:
    """一条请求的判定状态。check(ids) 在每次判定时调用，返回 (类型, 起点)；不停时为 (None, None)。decide 只做决定
    （离线测算对同一组 features 试不同的 N）。"""

    def __init__(self, near_wait: int):
        if near_wait < 0:
            raise ValueError(f"near_wait 不能为负：{near_wait}")
        self.near_wait = int(near_wait)
        self.armed_at = None
        self.near_seen = False

    def check(self, ids: list) -> tuple:
        exact, near, latest = features(ids = ids)
        return self.decide(length = len(ids), exact = exact, near = near, latest = latest)

    def decide(self, length: int, exact, near, latest: bool) -> tuple:
        if exact is not None:
            return "exact", exact if near is None else min(exact, near)
        if near is None:
            return None, None
        if self.near_wait == 0:
            return "near", near
        if self.armed_at is None:
            # 第一次判出近似循环时开始等；之后（等完而最新窗口没有达到阈值）只在最新窗口再达到阈值时重新开始等
            if not self.near_seen or latest:
                self.armed_at = length
            self.near_seen = True
            return None, None
        if length - self.armed_at < self.near_wait:
            return None, None
        if latest:
            return "near", near
        self.armed_at = None
        return None, None


class LoopStopEngine:
    """generate_all 用到的 add_request、step、has_unfinished_requests、do_log_stats_with_interval 与 vLLM LLMEngine 相同。

    engine：vLLM LLMEngine（测试时换成假的）；every：每多生成这么多 token 判定一次；near_wait：近似循环判出后再等的
    token 数（N）；delta：RequestOutputKind.DELTA，add_request 时核对请求的 output_kind。
    """

    def __init__(self, engine, every: int, near_wait: int, delta, llm = None, decode = None):
        if every <= 0:
            raise ValueError(f"every 必须大于 0：{every}")
        if near_wait is None or near_wait < 0:
            raise ValueError(f"near_wait 必须给出且不为负（由用户确定）：{near_wait}")
        self.engine = engine
        self.every = int(every)
        self.near_wait = int(near_wait)
        self.delta = delta
        self.tokens = {}
        self.judges = {}
        self.next_check = {}
        self.stopped = set()
        self.checks = 0
        self.check_seconds = 0.0
        self.loops = {"exact": 0, "near": 0, "llm": 0}
        self.near_exemptions = {}
        self.near_exemptions_total = 0
        if llm is not None and decode is None:
            raise ValueError("启用 LLM 重复判定时必须给出 decode")
        self.llm = llm
        self.decode = decode
        self.llm_next = {}
        self.llm_pending = {}
        self.llm_checks = {}
        self.prompt_ids = {}
        self.llm_totals = {"checks": 0, "yes": 0, "no": 0, "failed": 0, "dropped": 0, "prompt_tokens": 0, "cached_tokens": 0}

    def add_request(self, request_id: str, prompt, params) -> None:
        if params.output_kind != self.delta:
            raise ValueError(f"{request_id}：循环检测要求 output_kind 为 DELTA，现在是 {params.output_kind}")
        if getattr(params, "logprobs", None) is not None:
            raise ValueError(f"{request_id}：循环检测不支持 logprobs")
        self.tokens[request_id] = []
        self.judges[request_id] = LoopJudge(near_wait = self.near_wait)
        self.next_check[request_id] = self.every
        self.near_exemptions[request_id] = 0
        if self.llm is not None:
            self.llm_next[request_id] = self.llm.start
            self.llm_checks[request_id] = []
        self.engine.add_request(request_id = request_id, prompt = prompt, params = params)

    def has_unfinished_requests(self) -> bool:
        return self.engine.has_unfinished_requests()

    def do_log_stats_with_interval(self) -> None:
        self.engine.do_log_stats_with_interval()

    def judge(self, request_id: str, ids: list) -> tuple:
        start = time.perf_counter()
        kind, onset = self.judges[request_id].check(ids = ids)
        if kind == "near" and self.decode is not None:
            tail_text = self.decode(ids[-NEAR_EXEMPT_TAIL_TOKENS:])
            if is_monotonic_timestamp_schedule(text = tail_text):
                self.judges[request_id].armed_at = None
                self.near_exemptions[request_id] = self.near_exemptions.get(request_id, 0) + 1
                self.near_exemptions_total += 1
                kind, onset = None, None
        self.checks += 1
        self.check_seconds += time.perf_counter() - start
        if kind is not None:
            self.loops[kind] += 1
        return kind, onset

    def finished(self, output, ids: list, reason, kind = None, onset = None):
        """交给 generate_all 的结束结果。近似循环停下的另带 loop_armed_at：开始等 N 个 token 时已生成的 token 数（N 为 0
        时为判出时的 token 数），停下的位置减去它即为实际等了多少。"""
        armed = None
        if kind == "near":
            armed = self.judges[output.request_id].armed_at
            armed = len(ids) if armed is None else armed
        completion = SimpleNamespace(token_ids = ids, finish_reason = reason, logprobs = None)
        if self.llm is not None and output.request_id in self.llm_pending:
            # 结束时还有判定没回来：不再等，记为放弃
            name, at = self.llm_pending.pop(output.request_id)
            self.llm_checks[output.request_id].append({"at": at, "verdict": None, "dropped": True})
            self.llm_totals["dropped"] += 1
        return SimpleNamespace(
            request_id = output.request_id,
            prompt_token_ids = output.prompt_token_ids,
            prompt_logprobs = None,
            outputs = [completion],
            finished = True,
            loop_kind = kind,
            loop_onset = onset,
            loop_armed_at = armed,
            near_loop_exemptions = int(self.near_exemptions.get(output.request_id, 0)),
            llm_checks = self.llm_checks.get(output.request_id),
        )

    def poll_llm(self) -> list:
        """取回已经写好的判定结果；判定为 yes 的请求中止，返回这些请求的结束结果。"""
        done = []
        for request_id, (name, at) in list(self.llm_pending.items()):
            if request_id in self.stopped:
                del self.llm_pending[request_id]
                continue
            result = self.llm.result(name = name)
            if result is None:
                continue
            del self.llm_pending[request_id]
            verdict = result.get("verdict")
            ids = self.tokens[request_id]
            self.llm_checks[request_id].append({
                "at": at,
                "verdict": verdict,
                "returned_at": len(ids),
                "prompt_tokens": result.get("prompt_tokens"),
                "cached_tokens": result.get("cached_tokens"),
                "seconds": result.get("seconds"),
                "error": result.get("error"),
            })
            self.llm_totals["checks"] += 1
            self.llm_totals["prompt_tokens"] += int(result.get("prompt_tokens") or 0)
            self.llm_totals["cached_tokens"] += int(result.get("cached_tokens") or 0)
            if verdict not in ("yes", "no"):
                self.llm_totals["failed"] += 1
                continue
            self.llm_totals[verdict] += 1
            if verdict == "no":
                continue
            self.engine.abort_request(request_ids = [request_id])
            self.stopped.add(request_id)
            self.loops["llm"] += 1
            output = SimpleNamespace(request_id = request_id, prompt_token_ids = self.prompt_ids.get(request_id))
            done.append(self.finished(output = output, ids = ids, reason = "loop", kind = "llm", onset = at))
        return done

    def submit_llm(self, request_id: str, ids: list) -> None:
        """到了判定点、且这条请求没有判定在等时，送出已生成的全部文字；下一个判定点在当前长度之后。"""
        if request_id in self.llm_pending or len(ids) < self.llm_next[request_id]:
            return
        name = self.llm.submit(request_id = request_id, at = len(ids), text = self.decode(ids))
        self.llm_pending[request_id] = (name, len(ids))
        while self.llm_next[request_id] <= len(ids):
            self.llm_next[request_id] += self.llm.every

    def step(self) -> list:
        done = self.poll_llm() if self.llm is not None else []
        for output in self.engine.step():
            request_id = output.request_id
            if request_id in self.stopped:
                continue
            completion = output.outputs[0]
            if request_id not in self.prompt_ids:
                self.prompt_ids[request_id] = output.prompt_token_ids
            ids = self.tokens[request_id]
            ids.extend(int(token) for token in completion.token_ids)
            if output.finished:
                reason = completion.finish_reason
                kind, onset = self.judge(request_id = request_id, ids = ids) if reason == "length" else (None, None)
                self.stopped.add(request_id)
                done.append(self.finished(
                    output = output,
                    ids = ids,
                    reason = "loop" if kind is not None else reason,
                    kind = kind,
                    onset = onset,
                ))
                continue
            if self.llm is not None:
                self.submit_llm(request_id = request_id, ids = ids)
            if len(ids) < self.next_check[request_id]:
                continue
            self.next_check[request_id] = (len(ids) // self.every + 1) * self.every
            kind, onset = self.judge(request_id = request_id, ids = ids)
            if kind is None:
                continue
            self.engine.abort_request(request_ids = [request_id])
            self.stopped.add(request_id)
            done.append(self.finished(output = output, ids = ids, reason = "loop", kind = kind, onset = onset))
        return done

    def stats(self) -> dict:
        return {
            "every": self.every,
            "near_wait": self.near_wait,
            "checks": self.checks,
            "check_seconds": round(number = self.check_seconds, ndigits = 2),
            "loops_exact": self.loops["exact"],
            "loops_near": self.loops["near"],
            "near_loop_exemptions": self.near_exemptions_total,
            **({"llm": {"start": self.llm.start, "every": self.llm.every, "stopped": self.loops["llm"], **self.llm_totals}} if self.llm is not None else {}),
        }
