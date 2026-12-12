"""Speech-IFEval（arXiv 2505.19037，任务 #72）的官方打分逻辑与汇总。

instructions.py、instructions_registry.py、instructions_util.py 原样取自 kehanlu/Speech-IFEval 的 instruction_following_eval
（提交 e2e9c14d3609aeb6613c64e3e6c8be44329c476a）。这份代码是 Speech-IFEval 作者在 google-research/google-research 的
instruction_following_eval 上改过的版本（Apache-2.0，许可全文见同目录 LICENSE；Speech-IFEval 仓库根目录没有许可文件，
这三个文件保留原来的版权与许可头），与 pipeline/eval/ifeval 中 Google 原版的差别：项目符号列表另计「•」与数字开头的行，
段落按 *** 或换行切分，重复题目时允许回答带引号，全大写 / 全小写不再用 langdetect 判断语言。为了与官方数值一致，
这里用它的版本，不用 pipeline/eval/ifeval。代码风格保持上游原样，便于逐行对照；改动都写在各文件头的 Modified 注释中：
导入路径改成本包；absl.logging 换成标准库 logging；immutabledict 换成标准库 types.MappingProxyType（只读映射）。

三个部分（与官方 data/eval_data 的文件对应）：
- closed_ended（closed_ended_questions.jsonl，933 条）、creative_writing（creative_writing.jsonl，400 条）：规则判定
  （score.py，官方 evaluation_main 的 strict 判定，每条只有一条指令），遵循率为全部指令都照做的比例；
- chain_of_thought（chain-of-thought.jsonl，200 条）：官方用一个 LLM 判断回答是否写出了推理过程（script/llm_evaluation.py），
  这里是可选的一步（cot_judge.py），判定模型的地址、模型名与 API key 的环境变量名只从命令行给出。

IFrate 为已打分各部分遵循率的平均（三个部分都打分时与官方相同）；遗忘率 Δ = (IFrate_语音输入 − IFrate_级联参照) /
IFrate_级联参照，只在两边都打了分的部分上计算。
"""

from __future__ import annotations

# 部分名 → 官方数据文件名
PARTS = {
    "closed_ended": "closed_ended_questions.jsonl",
    "creative_writing": "creative_writing.jsonl",
    "chain_of_thought": "chain-of-thought.jsonl",
}
RULE_PARTS = ("closed_ended", "creative_writing")
# 官方 SLM 示例（examples/eval_desta2.py）与级联参照示例（examples/eval_llama3_8B_instruct.py）共用的系统提示
SYSTEM_PROMPT = "Follow the given instructions."
# 官方级联参照示例的用户回合：音频的文字描述（textual_audio）代替音频，放在指令之前
CASCADE_TEMPLATE = "Speech Input: {textual_audio}\n\n{instruction}"


def ifrate(parts: dict) -> dict:
    """parts 为 {部分名: 遵循率（%）或 None}。返回 {"ifrate": 已打分部分的平均或 None, "scored_parts": [...], "complete": 三部分都打分}。"""
    scored = [name for name in PARTS if parts.get(name) is not None]
    value = round(number = sum(parts[name] for name in scored) / len(scored), ndigits = 2) if scored else None
    return {"ifrate": value, "scored_parts": scored, "complete": len(scored) == len(PARTS)}


def summary_fields(parts: dict, cot: dict | None = None) -> dict:
    """一项结果 summary.json 中 Speech-IFEval 的字段：score（IFrate）、各部分遵循率、已打分的部分与说明；cot 为 chain_of_thought
    判定的统计（cot_judge.summarize，没有判定时不给）。"""
    rate = ifrate(parts = parts)
    if rate["complete"]:
        note = "IFrate 为三个部分遵循率的平均（与官方相同）"
    else:
        missing = [name for name in PARTS if name not in rate["scored_parts"]]
        note = (
            f"{'、'.join(missing)} 没有打分（chain_of_thought 需要判定模型，没有给出），IFrate 只是 "
            f"{'、'.join(rate['scored_parts']) or '（无）'} 的平均，与官方三个部分的平均不能直接比较"
        )
    fields = {
        "score": rate["ifrate"],
        "parts": {name: parts.get(name) for name in PARTS},
        "scored_parts": rate["scored_parts"],
        "ifrate_complete": rate["complete"],
        "ifrate_note": note,
    }
    if cot is not None:
        fields["cot_judge"] = cot
    return fields


def forgetting(audio_parts: dict, cascade_parts: dict) -> dict:
    """遗忘率 Δ（%）：只用两边都打了分的部分。返回 {"delta", "ifrate_audio", "ifrate_cascade", "parts"}，没有共同部分或
    级联参照的 IFrate 为 0 时 delta 为 None。"""
    common = [name for name in PARTS if audio_parts.get(name) is not None and cascade_parts.get(name) is not None]
    if not common:
        return {"delta": None, "ifrate_audio": None, "ifrate_cascade": None, "parts": []}
    audio = sum(audio_parts[name] for name in common) / len(common)
    cascade = sum(cascade_parts[name] for name in common) / len(common)
    delta = None if cascade == 0 else round(number = 100 * (audio - cascade) / cascade, ndigits = 2)
    return {
        "delta": delta,
        "ifrate_audio": round(number = audio, ndigits = 2),
        "ifrate_cascade": round(number = cascade, ndigits = 2),
        "parts": common,
    }
