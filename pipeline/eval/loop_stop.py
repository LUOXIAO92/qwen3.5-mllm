"""生成时检测循环并提前结束（任务 #72 的多模态评测用，由 mm_vllm_worker 在 job.json 的 loop_check_every 大于 0 时启用）。

判定规则与回放数据筛掉循环的规则相同：pipeline/replay/degeneration.py 的 degeneration_onset（原样循环与近似循环中较早的
起点），对这条请求已经生成的全部 token id 判定。每条请求每多生成 every 个 token 判定一次；判定出循环时中止这条请求，
结果的 finish_reason 记为 "loop"，loop_onset 记为判定出的起点（在生成部分中的位置，从 0 起）。写到生成上限而结束
（finish_reason 为 "length"）的请求在结束时再判定一次，判定出循环时同样记为 "loop"。自己写完（遇到结束符）的请求不判定，
结果不变。

与「生成到底再判定」一致：degeneration_onset 对前缀判定出循环时，对更长的序列也一定判定出循环，起点不晚于前缀上的起点
（原样循环：前缀中距离相同的一串位置在更长的序列中仍是同一串，只会更长；近似循环：前缀中各窗口的局部重复率在更长的序列
中不变）。所以提前结束的请求，生成到底后同样会被判为循环；停下的位置在规则能判定出循环之后，最多晚 every - 1 个 token，
不会更早。

实现：包住 vLLM 的 LLMEngine，交给 vllm_generate.generate_all（generate_all 本身不改）。请求要用 RequestOutputKind.DELTA，
每一步取到各条新生成的 token 累加起来；step() 只向 generate_all 交出结束的请求（自己写完的、写到上限的、因循环中止的），
token_ids 为这条请求生成的全部 token。不支持逐步的对数概率（logprobs）。
"""

from __future__ import annotations

import time
from types import SimpleNamespace

from pipeline.replay.degeneration import degeneration_onset


class LoopStopEngine:
    """generate_all 用到的 add_request、step、has_unfinished_requests、do_log_stats_with_interval 与 vLLM LLMEngine 相同。

    engine：vLLM LLMEngine（测试时换成假的）；every：每多生成这么多 token 判定一次；delta：RequestOutputKind.DELTA，
    add_request 时核对请求的 output_kind；detect：判定函数，默认 degeneration_onset。
    """

    def __init__(self, engine, every: int, delta, detect = degeneration_onset):
        if every <= 0:
            raise ValueError(f"every 必须大于 0：{every}")
        self.engine = engine
        self.every = int(every)
        self.delta = delta
        self.detect = detect
        self.tokens = {}
        self.next_check = {}
        self.stopped = set()
        self.checks = 0
        self.check_seconds = 0.0
        self.loops = 0

    def add_request(self, request_id: str, prompt, params) -> None:
        if params.output_kind != self.delta:
            raise ValueError(f"{request_id}：循环检测要求 output_kind 为 DELTA，现在是 {params.output_kind}")
        if getattr(params, "logprobs", None) is not None:
            raise ValueError(f"{request_id}：循环检测不支持 logprobs")
        self.tokens[request_id] = []
        self.next_check[request_id] = self.every
        self.engine.add_request(request_id = request_id, prompt = prompt, params = params)

    def has_unfinished_requests(self) -> bool:
        return self.engine.has_unfinished_requests()

    def do_log_stats_with_interval(self) -> None:
        self.engine.do_log_stats_with_interval()

    def onset(self, ids: list):
        start = time.perf_counter()
        found = self.detect(ids = ids)
        self.checks += 1
        self.check_seconds += time.perf_counter() - start
        return found

    def finished(self, output, ids: list, reason, onset = None):
        completion = SimpleNamespace(token_ids = ids, finish_reason = reason, logprobs = None)
        return SimpleNamespace(
            request_id = output.request_id,
            prompt_token_ids = output.prompt_token_ids,
            prompt_logprobs = None,
            outputs = [completion],
            finished = True,
            loop_onset = onset,
        )

    def step(self) -> list:
        done = []
        for output in self.engine.step():
            request_id = output.request_id
            if request_id in self.stopped:
                continue
            completion = output.outputs[0]
            ids = self.tokens[request_id]
            ids.extend(int(token) for token in completion.token_ids)
            if output.finished:
                reason = completion.finish_reason
                onset = self.onset(ids = ids) if reason == "length" else None
                if onset is not None:
                    reason = "loop"
                    self.loops += 1
                self.stopped.add(request_id)
                done.append(self.finished(output = output, ids = ids, reason = reason, onset = onset))
                continue
            if len(ids) < self.next_check[request_id]:
                continue
            self.next_check[request_id] = (len(ids) // self.every + 1) * self.every
            onset = self.onset(ids = ids)
            if onset is None:
                continue
            self.engine.abort_request(request_ids = [request_id])
            self.stopped.add(request_id)
            self.loops += 1
            done.append(self.finished(output = output, ids = ids, reason = "loop", onset = onset))
        return done

    def stats(self) -> dict:
        return {
            "every": self.every,
            "checks": self.checks,
            "check_seconds": round(number = self.check_seconds, ndigits = 2),
            "loops": self.loops,
        }
