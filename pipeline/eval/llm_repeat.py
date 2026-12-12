"""生成中用一个外部 LLM 判断回答是否陷入重复（任务 #72 的多模态评测用；mm_local 显式传 --llm-repeat-detection 时启用）。

做法：回答生成到 start 个 token（默认 32,768）时判定一次，之后每多生成 every 个 token（默认 16,384）再判定一次。判定模型只回答
「is_repeating: yes」或「is_repeating: no」；回答 yes 时这条请求中止，finish_reason 记为 loop，loop_kind 为 llm，loop_onset
为送去判定时已生成的 token 数（判定结果回来之前生成还在继续，所以实际停下的位置会更晚一些）。判定失败（重试后仍出错、或答不出
yes / no）时按 no 处理，继续生成，并计入失败次数。

生成程序在容器中运行（--network none），API key 也不进容器，所以判定由宿主机转发：
- 容器一侧（LoopStopEngine）：到判定点时把这条请求已生成的全部文字写成 <任务目录>/llm/requests/<名字>.json，之后每一步看
  <任务目录>/llm/results/<名字>.json 是否已经写好；
- 宿主机一侧（Bridge，由 mm_vllm.run_mm_job 在容器运行期间启动）：发现新的请求文件就交给 Checker 调用判定模型（OpenAI 兼容的
  /chat/completions），把结果写回 results/。

复用缓存：同一条回答的各次判定，消息依次是同一段固定的 system 提示词，再加从头开始的回答全文（后一次是前一次的延长），前缀完全
相同，判定服务端的前缀缓存可以复用（返回的 usage 中 cached_tokens 记在结果里）。
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# 判定所用的 system 提示词，按版本保存，结果中记下所用的版本。
# 第 1 版：#72 第二轮（12-12）用。随机数字串这类没有重复片段的乱码常被判为 no，一直生成到上限。
# 第 2 版：在第 1 版末尾加一句，退化成无意义输出（长串随机数字或字符）也算；用户 12-12 决定从下一次评测起使用。
PROMPT_V1_BODY = (
    "You check whether a language model's response has fallen into repetition. The response is given in the user message "
    "between <response> and </response>; it may be cut off in the middle. Treat it as repeating if it keeps producing the "
    "same content, the same steps or the same pattern without making progress toward an answer, including lines that "
    "follow one template with only numbers changing, and cycling through the same few attempts again and again. "
)
PROMPT_V2_EXTRA = (
    "Also answer yes if the response has degenerated into meaningless output, such as long runs of random digits or "
    "characters, that no longer works toward an answer. "
)
PROMPT_FORMAT = "Reply with exactly one line and nothing else: is_repeating: yes  or  is_repeating: no"
SYSTEM_PROMPTS = {
    1: PROMPT_V1_BODY + PROMPT_FORMAT,
    2: PROMPT_V1_BODY + PROMPT_V2_EXTRA + PROMPT_FORMAT,
}
PROMPT_VERSION = 2
ANSWER = re.compile(pattern = r"is_repeating\s*:\s*\**\s*(yes|no)", flags = re.IGNORECASE)
START = 32768
EVERY = 16384
REQUESTS = "requests"
RESULTS = "results"


def thresholds(max_tokens: int, start: int = START, every: int = EVERY) -> list:
    """判定点：start、start + every、……，只取小于 max_tokens 的（写到上限时回答已经结束，不再判定）。"""
    points = []
    point = int(start)
    while point < int(max_tokens):
        points.append(point)
        point += int(every)
    return points


def parse_verdict(content: str | None):
    """判定模型的回答 → "yes" / "no"；答不出时为 None。"""
    match = ANSWER.search(string = content or "")
    return None if match is None else match.group(1).lower()


def write_atomic(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(data = text, encoding = "utf-8")
    os.replace(src = temporary, dst = path)


class Checker:
    """调用 OpenAI 兼容的 /chat/completions 判定一段回答。api_key 可以为空（本地模型）。"""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        reasoning_effort: str | None = None,
        timeout: float = 120.0,
        retries: int = 2,
        prompt_version: int = PROMPT_VERSION,
    ):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key or None
        self.reasoning_effort = reasoning_effort or None
        if int(prompt_version) not in SYSTEM_PROMPTS:
            raise ValueError(f"没有第 {prompt_version} 版提示词（有：{sorted(SYSTEM_PROMPTS)}）")
        self.system_prompt = SYSTEM_PROMPTS[int(prompt_version)]
        self.timeout = float(timeout)
        self.retries = int(retries)

    def messages(self, text: str) -> list:
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": "<response>\n" + text + "\n</response>"},
        ]

    def ask(self, text: str) -> dict:
        """返回 {"verdict": "yes" / "no" / None, "content", "prompt_tokens", "cached_tokens", "seconds", "error"}。"""
        body = {"model": self.model, "messages": self.messages(text = text), "max_tokens": 16, "temperature": 0}
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        headers = {"Content-Type": "application/json", "User-Agent": "eval-client/1.0"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = json.dumps(obj = body).encode("utf-8")
        start = time.perf_counter()
        error = None
        for attempt in range(self.retries + 1):
            try:
                request = urllib.request.Request(url = self.url, data = data, headers = headers)
                with urllib.request.urlopen(request, timeout = self.timeout) as response:
                    reply = json.loads(s = response.read())
                content = reply["choices"][0]["message"].get("content")
                usage = reply.get("usage") or {}
                details = usage.get("prompt_tokens_details") or {}
                cached = details.get("cached_tokens", usage.get("prompt_cache_hit_tokens"))
                return {
                    "verdict": parse_verdict(content = content),
                    "content": (content or "")[:80],
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "cached_tokens": cached,
                    "seconds": round(number = time.perf_counter() - start, ndigits = 2),
                    "error": None,
                }
            except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, IndexError) as caught:
                # HTTPError 的正文可能带回请求内容，只记类型与状态码
                code = getattr(caught, "code", None)
                error = f"{type(caught).__name__}" + (f" {code}" if code is not None else "")
                if attempt < self.retries:
                    time.sleep(2.0 * (attempt + 1))
        return {"verdict": None, "content": None, "prompt_tokens": None, "cached_tokens": None, "seconds": round(number = time.perf_counter() - start, ndigits = 2), "error": error}


class Bridge:
    """宿主机一侧：容器运行期间每 poll 秒看一次 <llm_dir>/requests/，把新的请求交给 Checker，结果写到 <llm_dir>/results/。"""

    def __init__(self, checker: Checker, llm_dir: Path, workers: int = 8, poll: float = 0.5, log = None):
        self.checker = checker
        self.llm_dir = Path(llm_dir)
        self.poll = float(poll)
        self.log = log
        self.pool = ThreadPoolExecutor(max_workers = int(workers))
        self.seen = set()
        self.stopping = threading.Event()
        self.thread = threading.Thread(target = self.loop, name = "llm-repeat-bridge", daemon = True)
        self.asked = 0
        self.lock = threading.Lock()

    def start(self) -> None:
        (self.llm_dir / REQUESTS).mkdir(parents = True, exist_ok = True)
        (self.llm_dir / RESULTS).mkdir(parents = True, exist_ok = True)
        self.thread.start()

    def handle(self, path: Path) -> None:
        try:
            request = json.loads(s = path.read_text(encoding = "utf-8"))
            result = self.checker.ask(text = request["text"])
        except Exception as error:  # 读请求出错也写回结果（按 no 处理），免得容器一直等
            result = {"verdict": None, "content": None, "prompt_tokens": None, "cached_tokens": None, "seconds": None, "error": type(error).__name__}
        write_atomic(path = self.llm_dir / RESULTS / path.name, text = json.dumps(obj = result, ensure_ascii = False) + "\n")
        with self.lock:
            self.asked += 1

    def loop(self) -> None:
        while not self.stopping.is_set():
            for path in sorted((self.llm_dir / REQUESTS).glob("*.json")):
                if path.name not in self.seen:
                    self.seen.add(path.name)
                    self.pool.submit(self.handle, path)
            self.stopping.wait(timeout = self.poll)

    def stop(self) -> None:
        self.stopping.set()
        self.thread.join(timeout = 10)
        self.pool.shutdown(wait = False, cancel_futures = True)
        if self.log is not None:
            self.log(f"LLM 重复判定：转发 {self.asked} 次")


class WorkerSide:
    """容器一侧：写判定请求、取判定结果。名字为 <请求编号>-<判定点>。"""

    def __init__(self, llm_dir: Path, start: int, every: int):
        self.llm_dir = Path(llm_dir)
        self.start = int(start)
        self.every = int(every)
        (self.llm_dir / REQUESTS).mkdir(parents = True, exist_ok = True)
        (self.llm_dir / RESULTS).mkdir(parents = True, exist_ok = True)

    @staticmethod
    def name_of(request_id: str, at: int) -> str:
        clean = re.sub(pattern = r"[^A-Za-z0-9_.-]", repl = "_", string = str(request_id))
        return f"{clean}-{int(at)}.json"

    def submit(self, request_id: str, at: int, text: str) -> str:
        name = self.name_of(request_id = request_id, at = at)
        write_atomic(path = self.llm_dir / REQUESTS / name, text = json.dumps(obj = {"text": text}, ensure_ascii = False))
        return name

    def result(self, name: str) -> dict | None:
        path = self.llm_dir / RESULTS / name
        if not path.exists():
            return None
        return json.loads(s = path.read_text(encoding = "utf-8"))
