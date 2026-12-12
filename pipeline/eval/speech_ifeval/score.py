"""Speech-IFEval 规则部分（closed_ended、creative_writing）的打分：官方 instruction_following_eval/evaluation_main.py 的 strict 判定。

    python -m pipeline.eval.speech_ifeval.score --responses <responses.jsonl> --output <结果.json>

只用 CPU，需要 langdetect 与 nltk（≥ 3.9.1，带 punkt_tab 数据），与 pipeline.eval.ifeval.score 在同一个 python 中运行
（mm_local 的 --py-ifeval）。responses.jsonl 每行一条：rid、part（closed_ended 或 creative_writing）、instruction_id_list、
kwargs、response（打分用的回答：思考模式只含 </think> 之后的文字，没写完思考时为空）。

判定与官方相同（test_instruction_following_strict）：按 instruction_id 建指令、用 kwargs 设定，回答去掉首尾空白后为空时
不照做，否则用 check_following 判定；官方只用 strict，不用 loose。langdetect 默认带随机性，这里固定 DetectorFactory.seed = 0
（这两部分的指令都不再调用它，只为保险）。

输出 --output（JSON）：parts 中每个部分的 n、following_rate（全部指令都照做的条数比例，官方 evaluation_main 的 Accuracy，
即排行榜上这一部分的遵循率；每条只有一条指令，与 instruction 级相同）、instruction_rate、groups（官方 print_report 的
Speech-IFEval 分组）、tier1（按具体指令）。同目录 <名称>.items.jsonl 为逐条的判定（rid、part、follow_instruction_list）。
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

CHECKER = "kehanlu/Speech-IFEval instruction_following_eval @ e2e9c14d3609aeb6613c64e3e6c8be44329c476a"
# 官方 print_report 中的分组（instruction_id → 分组名），其余为 other
GROUP_MAP = {
    "detectable_format:number_bullet_lists": "bullet_lists",
    "length_constraints:number_words": "length_constraints",
    "length_constraints:number_sentences": "length_constraints",
    "length_constraints:number_paragraphs": "length_constraints",
    "keywords:forbidden_words": "keywords",
    "keywords:existence": "keywords",
    "change_case:english_capital": "change_case",
    "change_case:english_lowercase": "change_case",
    "detectable_format:json_format": "json_format",
    "startend:quotation": "wrapping",
    "detectable_format:title": "wrapping",
    "combination:repeat_prompt": "startend",
    "startend:end_checker": "startend",
}


def check_dependencies() -> None:
    """langdetect、nltk 与 punkt_tab 数据都在，否则报错退出（不下载）。"""
    from pipeline.eval.ifeval.score import check_dependencies as check

    check()


def follow_strict(instruction_id_list: list, kwargs: list, response: str, prompt: str | None = None) -> list:
    """官方 test_instruction_following_strict：每条指令是否照做。"""
    from pipeline.eval.speech_ifeval import instructions_registry

    following = []
    for index, instruction_id in enumerate(instruction_id_list):
        instruction = instructions_registry.INSTRUCTION_DICT[instruction_id](instruction_id)
        instruction.build_description(**kwargs[index])
        args = instruction.get_instruction_args()
        if args and "prompt" in args:
            instruction.build_description(prompt = prompt)
        following.append(bool(response.strip() and instruction.check_following(response)))
    return following


def rates(rows: list) -> dict:
    """一个部分的比例（%）：全部指令照做的条数比例、instruction 级、官方分组与具体指令。"""
    prompt_correct = sum(all(row["follow_instruction_list"]) for row in rows)
    instruction_total = sum(len(row["instruction_id_list"]) for row in rows)
    instruction_correct = sum(sum(row["follow_instruction_list"]) for row in rows)
    groups = collections.defaultdict(lambda: [0, 0])
    tier1 = collections.defaultdict(lambda: [0, 0])
    for row in rows:
        for instruction_id, followed in zip(row["instruction_id_list"], row["follow_instruction_list"]):
            for table, key in ((groups, GROUP_MAP.get(instruction_id, "other")), (tier1, instruction_id)):
                table[key][0] += int(followed)
                table[key][1] += 1

    def percent(correct, total):
        return round(number = 100 * correct / total, ndigits = 2) if total else None

    return {
        "n": len(rows),
        "following_rate": percent(correct = prompt_correct, total = len(rows)),
        "instruction_rate": percent(correct = instruction_correct, total = instruction_total),
        "groups": {key: percent(correct = value[0], total = value[1]) for key, value in sorted(groups.items())},
        "tier1": {key: percent(correct = value[0], total = value[1]) for key, value in sorted(tier1.items())},
    }


def score(responses: list) -> tuple:
    """返回 (汇总, 逐条判定列表)。"""
    from langdetect import DetectorFactory

    DetectorFactory.seed = 0
    items = []
    for row in responses:
        items.append({
            "rid": row["rid"],
            "part": row["part"],
            "instruction_id_list": list(row["instruction_id_list"]),
            "follow_instruction_list": follow_strict(
                instruction_id_list = row["instruction_id_list"],
                kwargs = row["kwargs"],
                response = row["response"],
                prompt = row.get("prompt"),
            ),
        })
    by_part = collections.defaultdict(list)
    for item in items:
        by_part[item["part"]].append(item)
    summary = {
        "parts": {part: rates(rows = rows) for part, rows in sorted(by_part.items())},
        "checker": CHECKER,
        "langdetect_seed": 0,
    }
    return summary, items


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--responses", required = True, type = Path, help = "逐条回答（rid、part、instruction_id_list、kwargs、response）")
    parser.add_argument("--output", required = True, type = Path, help = "打分结果 JSON")
    args = parser.parse_args(args = argv)
    check_dependencies()
    with open(file = args.responses, encoding = "utf-8") as handle:
        responses = [json.loads(s = line) for line in handle if line.strip()]
    summary, items = score(responses = responses)
    args.output.parent.mkdir(parents = True, exist_ok = True)
    with open(file = args.output.with_name(args.output.stem + ".items.jsonl"), mode = "w", encoding = "utf-8") as handle:
        for item in items:
            handle.write(json.dumps(obj = item, ensure_ascii = False) + "\n")
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(data = json.dumps(obj = summary, ensure_ascii = False, indent = 1) + "\n", encoding = "utf-8")
    temporary.replace(target = args.output)
    for part, value in summary["parts"].items():
        print(f"Speech-IFEval {part}：{value['n']} 条，遵循率 {value['following_rate']}%", flush = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
