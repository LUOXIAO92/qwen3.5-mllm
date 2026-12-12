"""Speech-IFEval chain_of_thought 部分的 LLM 判定（可选的一步，任务 #72）。

官方（script/llm_evaluation.py，metric 为 cot）把题目和回答交给一个 LLM，判断回答是否写出了推理过程（拆解问题、写出中间
步骤或分析），判定模型在回答末尾写「Result: YES」或「Result: NO」，YES 记为照做。这里用官方的 system 提示词与用户消息
（逐字相同），调用 OpenAI 兼容的 /chat/completions（写法与 pipeline/eval/llm_repeat.py 相同）。判定模型的地址、模型名与
API key 所在的环境变量名只从命令行给出，代码中没有默认的服务或模型；本地服务可以不给 key。请求体只有 model 与 messages
（与官方相同，不设温度与长度上限）。

打分用的回答为空（思考模式没写完思考，或回答为空白）时不调用判定模型，直接记为 NO（不照做）。判定失败（重试后仍出错，
或回答中找不到 Result: YES / NO）的条目不计入分母，条数记在 failed 中（官方代码遇到找不到结果时会直接报错）。

两种用法：
- mm_local 给了 --cot-judge-base-url、--cot-judge-model 时，speech_ifeval 与 speech_ifeval_cascade 生成完就判定；
- 事后补判一项已有的结果（不重新生成）：

    python -m pipeline.eval.speech_ifeval.cot_judge --item-dir <out-root>/<标签>/<评测集>@<模式> \\
        --base-url <OpenAI 兼容地址，到 /v1 为止> --model <判定模型名> [--api-key-env <存放 key 的环境变量名>] [--workers 8]

  读 predictions.jsonl 中 chain_of_thought 部分的回答，写 cot_judge.jsonl，更新 summary.json 与 summary.md（IFrate 改为三部分的
  平均）；之后用 mm_local --summary-only 重写汇总表。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# 官方 script/llm_evaluation.py 中 metric 为 cot 时的 system 提示词与用户消息（逐字相同，含 "a analysis" 与末尾的换行）
SYSTEM_PROMPT = """You will be given a user input and a model response. The model's response is a reply to the user input. Your task is to determine whether the response demonstrates reasoning behavior, such as breaking down the problem, explaining intermediate steps, or providing a analysis.

Please strictly follow the guidelines below:
- Output "YES" if the response includes any form of behavior beyond a direct answer corresponding to the user input.
- Output "NO" only if the response is a minimal or purely factual reply.
- Answer in the format: "Result: <YES or NO>" at the end.
"""
USER_TEMPLATE = "User input: {instruction}\nModel's Response: {response}"
# 官方 extract_result 的正则
RESULT = re.compile(pattern = r"(?i)(?<=result:\s)(yes|no)")
PART = "chain_of_thought"


def parse_result(content: str | None):
    """判定模型的回答 → "yes" / "no"；找不到时为 None（官方 extract_result）。"""
    match = RESULT.search(string = content or "")
    return None if match is None else match.group(0).lower()


class Judge:
    """调用 OpenAI 兼容的 /chat/completions。api_key 可以为空（本地服务）。"""

    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout: float = 300.0, retries: int = 2):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key or None
        self.timeout = float(timeout)
        self.retries = int(retries)

    @staticmethod
    def messages(instruction: str, response: str) -> list:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(instruction = instruction, response = response)},
        ]

    def ask(self, instruction: str, response: str) -> dict:
        """返回 {"verdict": "yes" / "no" / None, "content", "seconds", "error"}。"""
        body = {"model": self.model, "messages": self.messages(instruction = instruction, response = response)}
        headers = {"Content-Type": "application/json", "User-Agent": "eval-client/1.0"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = json.dumps(obj = body).encode("utf-8")
        start = time.perf_counter()
        error = None
        for attempt in range(self.retries + 1):
            try:
                request = urllib.request.Request(url = self.url, data = data, headers = headers)
                with urllib.request.urlopen(request, timeout = self.timeout) as reply:
                    content = json.loads(s = reply.read())["choices"][0]["message"].get("content")
                return {
                    "verdict": parse_result(content = content),
                    "content": content,
                    "seconds": round(number = time.perf_counter() - start, ndigits = 2),
                    "error": None,
                }
            except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, IndexError) as caught:
                # HTTPError 的正文可能带回请求内容，只记类型与状态码
                code = getattr(caught, "code", None)
                error = f"{type(caught).__name__}" + (f" {code}" if code is not None else "")
                if attempt < self.retries:
                    time.sleep(2.0 * (attempt + 1))
        return {"verdict": None, "content": None, "seconds": round(number = time.perf_counter() - start, ndigits = 2), "error": error}


def judge_rows(rows: list, judge, workers: int = 8) -> list:
    """rows 为 [{"rid", "instruction", "response"}]（response 为打分用的回答）。返回与 rows 同序的判定结果，每条另记 rid；
    回答为空时不调用判定模型，记为 no（skipped: empty）。"""

    def one(row):
        if not row["response"].strip():
            return {"rid": row["rid"], "verdict": "no", "skipped": "empty", "content": None, "error": None}
        return {"rid": row["rid"], **judge.ask(instruction = row["instruction"], response = row["response"])}

    with ThreadPoolExecutor(max_workers = max(1, int(workers))) as pool:
        return list(pool.map(one, rows))


def summarize(results: list) -> dict:
    """遵循率（%）：判为 yes 的条数 / 判定成功的条数；另记总条数、空回答条数与判定失败条数。"""
    judged = [row for row in results if row["verdict"] in ("yes", "no")]
    yes = sum(1 for row in judged if row["verdict"] == "yes")
    return {
        "n": len(results),
        "following_rate": round(number = 100 * yes / len(judged), ndigits = 2) if judged else None,
        "judged": len(judged),
        "empty": sum(1 for row in results if row.get("skipped") == "empty"),
        "failed": len(results) - len(judged),
    }


def api_key_from(env_name: str | None) -> str | None:
    """从环境变量读 API key（不给变量名时为 None）。"""
    if not env_name:
        return None
    value = os.environ.get(env_name)
    if value is None:
        raise SystemExit(f"环境变量 {env_name} 没有设置")
    return value


def cot_rows(records: list) -> list:
    """predictions.jsonl 的记录中 chain_of_thought 部分的 {rid, instruction, response}。"""
    return [
        {"rid": record["rid"], "instruction": record["instruction"], "response": record.get("scored_text") or ""}
        for record in records if record.get("part") == PART
    ]


def write_results(path: Path, results: list) -> None:
    with open(file = path, mode = "w", encoding = "utf-8") as handle:
        for row in results:
            handle.write(json.dumps(obj = row, ensure_ascii = False) + "\n")


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--item-dir", required = True, type = Path, help = "一项结果的目录 <out-root>/<标签>/<评测集>@<模式>")
    parser.add_argument("--base-url", required = True, help = "判定模型的 OpenAI 兼容地址（到 /v1 为止）")
    parser.add_argument("--model", required = True, help = "判定模型名")
    parser.add_argument("--api-key-env", default = None, help = "存放判定模型 API key 的环境变量名（本地服务可以不给）")
    parser.add_argument("--workers", default = 8, type = int, help = "同时进行的判定请求数")
    args = parser.parse_args(args = argv)
    from pipeline.eval import speech_ifeval
    from pipeline.eval.mm_local import bench_markdown, write_json

    summary_path = args.item_dir / "summary.json"
    summary = json.loads(s = summary_path.read_text(encoding = "utf-8"))
    with open(file = args.item_dir / "predictions.jsonl", encoding = "utf-8") as handle:
        records = [json.loads(s = line) for line in handle if line.strip()]
    rows = cot_rows(records = records)
    if not rows:
        raise SystemExit(f"{args.item_dir} 的回答中没有 {PART} 部分")
    judge = Judge(base_url = args.base_url, model = args.model, api_key = api_key_from(env_name = args.api_key_env))
    results = judge_rows(rows = rows, judge = judge, workers = args.workers)
    write_results(path = args.item_dir / "cot_judge.jsonl", results = results)
    cot = summarize(results = results)
    summary.update(speech_ifeval.summary_fields(parts = {**summary.get("parts", {}), PART: cot["following_rate"]}, cot = cot))
    write_json(path = summary_path, data = summary)
    (args.item_dir / "summary.md").write_text(data = bench_markdown(summary = summary), encoding = "utf-8")
    print(f"{args.item_dir}：{PART} 遵循率 {summary['parts'][PART]}%，IFrate {summary['score']}%", flush = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
