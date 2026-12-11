"""多模态评测（任务 #72）的答案抽取与打分规则。都是规则，不调用任何语言模型评判。

各函数照搬官方（或 VLMEvalKit / lmms-eval）代码的逻辑，出处写在函数说明中（2026-12-11 读取的版本）：

- MMMU：MMMU-Benchmark/MMMU 的 mmmu/utils/eval_utils.py（parse_multi_choice_response、parse_open_response、
  eval_open 等）。官方在没有候选时用 random.choice（导入时 random.seed(42)）；这里改为按题号固定的随机数，结果可复现、
  与题目顺序无关。
- MMBench：VLMEvalKit vlmeval/utils/matching_util.py 的 can_infer（can_infer_option、can_infer_text，当前主线版本），
  没有语言模型评判（exact_matching）时抽不出的记为 Z；CircularEval 一组旋转全部答对才算对。
- OCRBench：Yuliang-Liu/MultimodalOCR 的 OCRBench 打分：任一参考答案是回答的子串即算对（小写、去首尾空白、换行改空格），
  HME100k 区分大小写并去掉全部空格。总分为 1,000 题中答对的题数。
- MathVista：lupantech/MathVista 的 extract_answer.py 中调用 GPT 之前的规则步骤，加上本程序的规则兜底（\\boxed{}、
  「answer is」、最后一个数、最后一个选项字母），再用 calculate_score.py 的 normalize_extracted_answer（2024-11 的经典版）
  与 safe_equal。官方的兜底是 GPT 抽取，这里不用。
- Video-MME：官方 parse_answer 的 extract_characters_regex；思考模式只看 </think> 之后的部分，先用 VLMEvalKit 的
  can_infer 找明确的选项，找不到再用官方函数。
- MMAU、MMAR：官方 evaluation.py 的 string_match（回答的词包含正确选项的全部词、不含其他选项独有的词）。提示要求回答
  选项字母，这里先把单独的字母换成对应的选项文字再做 string_match。
- MMSU：dingdongwang/MMSU 的 mmsu_evaluation.py：去掉换行后看第一个字符，不是 A–D 时看倒数第二个字符；两处都不是
  选项字母的回答（格式错误）官方不计入分母。
- VoiceBench：MatthewCYM/VoiceBench 的 src/evaluator/mcq.py（模板匹配）；抽不出的官方随机给一个字母（不固定种子），
  这里用按题号固定的随机数。IFEval 用 pipeline/eval/ifeval（官方 evaluation_lib），汇总为 strict / loose 的 prompt 级、
  instruction 级四个比例的平均（VoiceBench 的 final）。
- 2M-Belebele：facebookresearch/belebele 的后处理：去掉括号，不是 A–D 时取第一个字符。
- Daily-Omni：Lliar-liar/Daily-Omni 测试脚本的 extract_choice_letter（第一个字符是 A–D 时取它，否则取第一个独立的
  A–D）。
- WorldSense：VLMEvalKit vlmeval/dataset/utils/worldsense.py 的 extract_characters_regex，抽不出的记 0 分。
"""

from __future__ import annotations

import copy
import random
import re
import string
import zlib

# ---------------------------------------------------------------- 通用


def strip_think(text: str) -> tuple:
    """(思考块之后的回答, 是否写完了思考)。没有 </think> 时：提示以 <think> 开头（思考模式）的回答视为没有写完思考，
    返回空回答；不思考的回答原样返回。"""
    if "</think>" in text:
        return text.split("</think>")[-1].strip(), True
    return text.strip(), False


def seeded_choice(options: list, key: str):
    """按 key 固定的随机选择（代替官方没有固定或依赖顺序的 random.choice）。"""
    rng = random.Random(zlib.crc32(key.encode("utf-8")))
    return rng.choice(options)


def letters(count: int) -> list:
    return [chr(ord("A") + index) for index in range(count)]


# ---------------------------------------------------------------- MMMU（官方 eval_utils.py）


def mmmu_parse_multi_choice(response: str, all_choices: list, index2ans: dict, key: str) -> tuple:
    """返回 (选项字母, 是否随机兜底)。"""
    for char in [",", ".", "!", "?", ";", ":", "'"]:
        response = response.strip(char)
    response = " " + response + " "
    index_ans = True
    ans_with_brack = False
    candidates = []
    for choice in all_choices:
        if f"({choice})" in response:
            candidates.append(choice)
            ans_with_brack = True
    if len(candidates) == 0:
        for choice in all_choices:
            if f" {choice} " in response:
                candidates.append(choice)
    if len(candidates) == 0 and len(response.split()) > 5:
        for index, ans in index2ans.items():
            if ans.lower() in response.lower():
                candidates.append(index)
                index_ans = False
    if len(candidates) == 0:
        return seeded_choice(options = all_choices, key = key), True
    if len(candidates) > 1:
        start_indexes = []
        if index_ans:
            if ans_with_brack:
                for can in candidates:
                    start_indexes.append(response.rfind(f"({can})"))
            else:
                for can in candidates:
                    start_indexes.append(response.rfind(f" {can} "))
        else:
            for can in candidates:
                start_indexes.append(response.lower().rfind(index2ans[can].lower()))
        return candidates[max(range(len(candidates)), key = lambda position: start_indexes[position])], False
    return candidates[0], False


# 回答结尾明确给出的选项字母（#72）。模型在非思考模式下也先写长段推理，官方 parse_multi_choice_response 在整段回答中
# 找字母：只要推理中出现过带括号的字母，结尾不带括号的「Answer: B」就被忽略。三种写法：\boxed{B}、answer（is / :）B、
# 只有一个字母的一行。只在结尾 tail 个字符内找，取最靠后的一处，字母不在选项中时不算。
FINAL_ANSWER_PATTERNS = (
    re.compile(pattern = r"\\boxed\{\s*\(?([A-Z])\)?\s*\}"),
    re.compile(pattern = r"answer\s*(?:is|:|：)?\s*[:：]?\s*\**\s*\(?([A-Z])\)?(?![A-Za-z])", flags = re.IGNORECASE),
    re.compile(pattern = r"^[ \t]*\**[ \t]*\(?([A-Z])\)?[.)]?[ \t]*\**[ \t]*$", flags = re.MULTILINE),
)


def final_answer_letter(response: str, all_choices: list, tail: int = 600):
    """回答结尾明确给出的选项字母；找不到时为 None。"""
    text = response[-tail:]
    best = None
    for pattern in FINAL_ANSWER_PATTERNS:
        for match in pattern.finditer(text):
            letter = match.group(1).upper()
            if letter in all_choices and (best is None or match.end() >= best[0]):
                best = (match.end(), letter)
    return None if best is None else best[1]


def mmmu_check_is_number(text: str) -> bool:
    try:
        float(text.replace(",", ""))
        return True
    except ValueError:
        return False


def mmmu_normalize_str(text: str) -> list:
    text = text.strip()
    if mmmu_check_is_number(text = text):
        return [round(float(text.replace(",", "")), 2)]
    text = text.lower()
    if len(text) == 1:
        return [" " + text, text + " "]
    return [text]


def mmmu_extract_numbers(text: str) -> list:
    pattern_commas = r"-?\b\d{1,3}(?:,\d{3})+\b"
    pattern_scientific = r"-?\d+(?:\.\d+)?[eE][+-]?\d+"
    pattern_simple = r"-?(?:\d+\.\d+|\.\d+|\d+\b)(?![eE][+-]?\d+)(?![,\d])"
    return re.findall(pattern_commas, text) + re.findall(pattern_scientific, text) + re.findall(pattern_simple, text)


def mmmu_parse_open_response(response: str) -> list:
    def get_key_subresponses(response):
        response = response.strip().strip(".").lower()
        sub_responses = re.split(r"\.\s(?=[A-Z])|\n", response)
        indicators_of_keys = ["could be ", "so ", "is ", "thus ", "therefore ", "final ", "answer ", "result "]
        key_responses = []
        for index, resp in enumerate(sub_responses):
            if index == len(sub_responses) - 1:
                indicators_of_keys.extend(["="])
            shortest_key_response = None
            for indicator in indicators_of_keys:
                if indicator in resp:
                    if not shortest_key_response:
                        shortest_key_response = resp.split(indicator)[-1].strip()
                    elif len(resp.split(indicator)[-1].strip()) < len(shortest_key_response):
                        shortest_key_response = resp.split(indicator)[-1].strip()
            if shortest_key_response and shortest_key_response.strip() not in [":", ",", ".", "!", "?", ";", ":", "'"]:
                key_responses.append(shortest_key_response)
        if len(key_responses) == 0:
            return [response]
        return key_responses

    key_responses = get_key_subresponses(response)
    pred_list = key_responses.copy()
    for resp in key_responses:
        pred_list.extend(mmmu_extract_numbers(text = resp))
    normalized = []
    for pred in pred_list:
        normalized.extend(mmmu_normalize_str(text = pred))
    return list(set(normalized))


def mmmu_eval_open(gold, pred_list: list) -> bool:
    norm_answers = []
    for answer in (gold if isinstance(gold, list) else [gold]):
        norm_answers.extend(mmmu_normalize_str(text = answer))
    for pred in pred_list:
        if isinstance(pred, str):
            for norm_ans in norm_answers:
                if isinstance(norm_ans, str) and norm_ans in pred:
                    return True
        elif pred in norm_answers:
            return True
    return False


def mmmu_gold(answer: str):
    """MMMU 的答案字段：开放题有时是 "['a', 'b']" 形式的列表。"""
    import ast

    text = str(answer).strip()
    if text.startswith("[") and text.endswith("]"):
        try:
            value = ast.literal_eval(node_or_string = text)
            if isinstance(value, list):
                return [str(item) for item in value]
        except (ValueError, SyntaxError):
            pass
    return text


# ---------------------------------------------------------------- VLMEvalKit can_infer（当前主线）


_VERBOSE_ANSWER_RE = re.compile(r"(?i)(?:correct\s+)?answer\s+is\s+\**(?!(?-i:a)\s+[a-z])([ABCD])\b\**")


def can_infer_last_option(answer: str, choices: dict):
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    if not lines:
        return False
    final_line = re.sub(r"\\boxed\{\s*([A-Z])\s*\}", r"\1", lines[-1])
    final_line = re.sub(r"[*`$]", "", final_line).strip()
    label = r"[\(\[]?([A-Z])[\)\]]?[.。!]?"
    patterns = [
        label,
        r"(?:the\s+)?(?:(?:final|correct|best)\s+)?(?:answer|option|choice)" r"\s*(?:is\s+|[:：=]\s*)" + label,
        r".*(?:→|⇒|->)\s*(?:option|choice)\s+" + label,
    ]
    for pattern in patterns:
        match = re.fullmatch(pattern, final_line, flags = re.IGNORECASE)
        if match and match.group(1).upper() in choices:
            return match.group(1).upper()
    return False


def can_infer_option(answer: str, choices: dict):
    if "Failed to obtain answer via API" in answer:
        return False
    reject_to_answer = [
        "Sorry, I can't help with images of people yet.",
        "I can't process this file.",
        "I'm sorry, but without the image provided",
        "Cannot determine the answer",
    ]
    for err in reject_to_answer:
        if err in answer:
            return "Z"
    final_option = can_infer_last_option(answer = answer, choices = choices)
    if final_option:
        return final_option

    def count_choice(splits, choices, prefix = "", suffix = ""):
        return sum(1 for c in choices if prefix + c + suffix in splits)

    answer_mod = copy.copy(answer)
    for c in ".()[],:;!*#{}":
        answer_mod = answer_mod.replace(c, " ")
    splits = [x.strip() for x in answer_mod.split()]
    count = count_choice(splits = splits, choices = choices)
    if count == 1:
        if "A" in splits and len(splits) > 3:
            return False
        for ch in choices:
            if ch in splits[-4:]:
                return ch
    elif count == 0 and count_choice(splits = splits, choices = {"Z", ""}) == 1:
        return "Z"
    match = _VERBOSE_ANSWER_RE.search(answer or "")
    if match and match.group(1).upper() in choices:
        return match.group(1).upper()
    return False


def can_infer_text(answer: str, choices: dict):
    answer = answer.lower()
    if len(answer) > 2 * sum(len(str(v)) for v in choices.values()):
        return False
    lowered = {key: str(value).lower() for key, value in choices.items()}
    cands = [key for key in lowered if lowered[key] in answer]
    if len(cands) == 1:
        return cands[0]
    return False


def can_infer(answer, choices: dict):
    answer = str(answer)
    option = can_infer_option(answer = answer, choices = choices)
    return option if option else can_infer_text(answer = answer, choices = choices)


# ---------------------------------------------------------------- OCRBench


def ocrbench_correct(prediction: str, answers: list, dataset: str) -> bool:
    if not prediction:
        return False
    for answer in answers:
        if dataset == "HME100k":
            gold = answer.strip().replace("\n", " ").replace(" ", "")
            pred = prediction.strip().replace("\n", " ").replace(" ", "")
        else:
            gold = answer.lower().strip().replace("\n", " ")
            pred = prediction.lower().strip().replace("\n", " ")
        if gold in pred:
            return True
    return False


# ---------------------------------------------------------------- MathVista


def levenshtein(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start = 1):
        current = [i]
        for j, cb in enumerate(b, start = 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def mathvista_normalize(extraction, choices, question_type: str, answer_type: str, precision):
    """calculate_score.py 的 normalize_extracted_answer（经典版）。"""
    if question_type == "multi_choice":
        extraction = extraction.strip() if isinstance(extraction, str) else str(extraction)
        letter = re.findall(r"\(([a-zA-Z])\)", extraction)
        if len(letter) > 0:
            extraction = letter[0].upper()
        sequential = letters(count = len(choices))
        if extraction in sequential:
            return choices[sequential.index(extraction)]
        distances = [levenshtein(a = extraction, b = choice) for choice in choices]
        return choices[distances.index(min(distances))]
    if answer_type == "integer":
        try:
            return str(int(float(extraction)))
        except Exception:
            return None
    if answer_type == "float":
        try:
            return str(round(float(extraction), int(precision)))
        except Exception:
            return None
    if answer_type == "list":
        try:
            return str(extraction)
        except Exception:
            return None
    return extraction


_NUMBER = r"-?\d+(?:,\d{3})*(?:\.\d+)?|-?\.\d+"


def mathvista_extract(response: str, question_type: str, answer_type: str, choices) -> tuple:
    """(抽出的答案, 用到的规则)。先走官方 extract_answer.py 中 GPT 之前的步骤，再用本程序的规则兜底。"""
    if response == "":
        return "", "empty"
    if question_type == "multi_choice" and response in choices:
        return response, "official:choice"
    if answer_type == "integer":
        try:
            return str(int(response)), "official:int"
        except Exception:
            pass
    if answer_type == "float":
        try:
            return str(float(response)), "official:float"
        except Exception:
            pass
    result = re.search(r'The answer is "(.*)"\.', response)
    if result:
        return result.group(1), "official:quick"
    # 以下为规则兜底（官方此处调用 GPT）
    boxed = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", response)
    if boxed:
        candidate = boxed[-1].strip()
        candidate = re.sub(r"^\\text\{(.*)\}$", r"\1", candidate)
        return mathvista_clean(text = candidate, question_type = question_type, answer_type = answer_type, choices = choices), "rule:boxed"
    tail = re.split(r"(?i)(?:final answer|the answer is|answer\s*:|correct option is|correct answer is)", response)
    if len(tail) > 1:
        return mathvista_clean(text = tail[-1], question_type = question_type, answer_type = answer_type, choices = choices), "rule:answer-is"
    return mathvista_clean(text = response, question_type = question_type, answer_type = answer_type, choices = choices), "rule:last"


def mathvista_clean(text: str, question_type: str, answer_type: str, choices) -> str:
    """从一段回答中取出答案：选择题取最后一个选项字母（或唯一出现的选项文字），数值题取最后一个数，列表题取最后一个
    [..]，其余去掉首尾标点。"""
    text = text.strip()
    if question_type == "multi_choice":
        options = {letter: choice for letter, choice in zip(letters(count = len(choices)), choices)}
        found = re.findall(r"\(([A-Z])\)|\b([A-Z])\b", text)
        found = [a or b for a, b in found if (a or b) in options]
        if found:
            return found[-1]
        inferred = can_infer_text(answer = text, choices = options)
        return inferred if inferred else text
    if answer_type in ("integer", "float"):
        numbers = re.findall(_NUMBER, text)
        return numbers[-1].replace(",", "") if numbers else text
    if answer_type == "list":
        lists = re.findall(r"\[[^\[\]]*\]", text)
        return lists[-1] if lists else text
    return text.strip(" .:\n")


# ---------------------------------------------------------------- Video-MME / WorldSense


def videomme_extract_characters_regex(s: str) -> str:
    """官方 parse_answer 的 extract_characters_regex（列表中漏掉的逗号使几项连在一起，与官方相同）。"""
    s = s.strip()
    answer_prefixes = [
        "The best answer is",
        "The correct answer is",
        "The answer is",
        "The answer",
        "The best option is" "The correct option is",
        "Best answer:" "Best option:",
        "Answer:",
        "Option:",
        "The correct answer",
        "The correct option",
    ]
    for answer_prefix in answer_prefixes:
        s = s.replace(answer_prefix, "")
    if len(s.split()) > 10 and not re.search("[ABCD]", s):
        return ""
    matches = re.search(r"[ABCD]", s)
    if matches is None:
        return ""
    return matches[0]


def worldsense_extract_characters_regex(s: str) -> str:
    """VLMEvalKit worldsense 的 extract_characters_regex。"""
    s = s.strip()
    answer_prefixes = [
        "The best answer is",
        "The correct answer is",
        "The answer is",
        "The answer",
        "The best option is" "The correct option is",
        "Best answer:" "Best option:",
        "Answer:",
        "Option:",
    ]
    for answer_prefix in answer_prefixes:
        s = s.replace(answer_prefix, "")
    if len(s.split()) > 10 and not re.search("[ABCD]", s):
        return ""
    matches = re.search(r"[ABCD]", s)
    if matches is None:
        return ""
    return matches[0]


def videomme_answer(text: str, options: dict) -> tuple:
    """思考模式的 Video-MME 回答：(选项字母或 "", 方法)。先用 can_infer（明确的选项），再用官方 extract_characters_regex。"""
    inferred = can_infer(answer = text, choices = options)
    if inferred and inferred in options:
        return inferred, "can_infer"
    return videomme_extract_characters_regex(s = text), "official"


# ---------------------------------------------------------------- MMAU / MMAR


def string_match(answer: str, prediction: str, choices: list) -> bool:
    def tokenize(text):
        return set(re.findall(r"\b\w+\b", text.lower()))

    prediction_tokens = tokenize(prediction)
    answer_tokens = tokenize(answer)
    if not prediction_tokens:
        return False
    incorrect_tokens = set()
    for choice in choices:
        choice_tokens = tokenize(choice)
        if choice_tokens != answer_tokens:
            incorrect_tokens.update(choice_tokens - answer_tokens)
    return answer_tokens.issubset(prediction_tokens) and prediction_tokens.isdisjoint(incorrect_tokens)


def letter_to_choice(response: str, choices: list) -> str:
    """回答只是一个选项字母（A、(A)、A.、"A. 文字" 等以字母开头）时换成对应的选项文字，否则原样返回。"""
    text = response.strip()
    match = re.match(r"^\(?([A-Z])\)?(?:[.:)\s]|$)", text)
    if match:
        index = ord(match.group(1)) - ord("A")
        if 0 <= index < len(choices):
            return choices[index]
    return response


# ---------------------------------------------------------------- MMSU


def mmsu_predict(response: str):
    """(选项字母, 格式是否正确)。格式错误的回答官方不计入分母；空回答计入分母、算错。"""
    predict = response.strip().replace("\n", "")
    if not predict or predict == "None":
        return None, True
    if predict[0] in "ABCD":
        return predict[0], True
    if len(predict) > 1 and predict[-2] in "ABCD":
        return predict[-2], True
    return None, False


# ---------------------------------------------------------------- VoiceBench


VOICEBENCH_TEMPLATES = [
    "答案是[CHOICE]", "答案是 [CHOICE]", "答案是选项[CHOICE]", "答案应该是[CHOICE]", "答案应该是 [CHOICE]", "答案就是选项[CHOICE]",
    "答案是‘[CHOICE]", "是[CHOICE]：", "答案选[CHOICE]", "[CHOICE]是正确", "选项[CHOICE]是最合适的", "answer is: **[CHOICE]",
    "answer is **[CHOICE]", "the answer to the question is: **[CHOICE]", "the answer to the multiple-choice question is **[CHOICE]",
    "the answer is '[CHOICE]'", "[CHOICE] is the best answer", "the answer is [CHOICE]", "the correct answer is [CHOICE]",
    "would select [CHOICE]", "would choose [CHOICE]", "would select option [CHOICE]", "would choose option [CHOICE]", 'is "[CHOICE]"',
    'is "[CHOICE].', "is: **[CHOICE])", "is **[CHOICE],", "is **[CHOICE]:", "is **[CHOICE])", "is: **[CHOICE].", "is: **[CHOICE]:",
    "is **[CHOICE].", "be **[CHOICE],", "is: **[CHOICE]**", "is therefore option **[CHOICE]:", "is: \n\n**[CHOICE])", "as **[CHOICE]:",
    "be **[CHOICE])", "be **[CHOICE]:", "is: \n\n**[CHOICE]**", "suggests **[CHOICE])", "be option **[CHOICE]:", "with **[CHOICE])",
    'is typically "[CHOICE])', "be to **[CHOICE])", "is: \n\n[CHOICE])", "is likely to be: **[CHOICE].", "is **[CHOICE] (",
    "is option **[CHOICE]**", "is likely **[CHOICE]**", "is:\n**[CHOICE].", "is:\n\n**[CHOICE].", "would be [CHOICE]",
    "would be option [CHOICE]", "would be ([CHOICE])", "would be option ([CHOICE])", "is [CHOICE],", "is typically [CHOICE],",
    "is typically [CHOICE].", "i'd say [CHOICE].", "option [CHOICE].", "option [CHOICE]:", "option [CHOICE],", "the answer is:\n**[CHOICE]",
    "is [CHOICE]:", "is [CHOICE].", "is [CHOICE],", "is: [CHOICE].", "is ([CHOICE])", "is:\n**[CHOICE])", "is likely **[CHOICE]:",
    "is the **[CHOICE])", ":\n[CHOICE].", ":\n[CHOICE])", ":\n[CHOICE],", ": \n[CHOICE].", ":  \n[CHOICE].", ":\n\n[CHOICE].",
    ":\n\n[CHOICE])", "is most likely **[CHOICE]:", ":\n\n[CHOICE],", ": \n\n[CHOICE].", "is option [CHOICE],", "([CHOICE]) would be",
    "is ([CHOICE]).", "is [CHOICE])", "is: [CHOICE])", "is:\n\n[CHOICE]:", "is: **[CHOICE],", "(option [CHOICE])", "answer is ([CHOICE])",
    'select option "[CHOICE]"', "is: [CHOICE]", "is typically **[CHOICE],", "is **[CHOICE]**", "is likely '[CHOICE]'",
    "is option '[CHOICE]'", "is:\n**[CHOICE]:", "is \\( \\boxed{[CHOICE] ", "would be '[CHOICE]'", "is the **[CHOICE]** ",
    "question is [CHOICE] (", "is:\n\n**[CHOICE])", "closest to option **[CHOICE]**", "is most likely **[CHOICE])",
    "the answer to the question is '[CHOICE]'", "question is **[CHOICE]**", "known as '[CHOICE]'", "is '[CHOICE])",
    "is typically **[CHOICE]:", "is \\( \\boxed{\\text{[CHOICE]}} \\)", "is \\( \\text{[CHOICE]) }", "is \\( \\text{[CHOICE]} \\)",
    "is \\( \\text{[CHOICE]:", "is \\( \\text{[CHOICE])", "is \\(\\text{[CHOICE].", "is:\n\n**[CHOICE]", "is \\( \\text{[CHOICE].}",
    "is \\( \\text{[CHOICE].", "is \\( \\boxed{[CHOICE]}", "is:\n\\[ \\boxed{\\text{[CHOICE]}}", "is:\n\\[ \\text{[CHOICE])",
    "is:\n\n\\[ \\text{[CHOICE])", "is \\( \\textbf{[CHOICE])", "is \\( \\text{[CHOICE]}", "is: \\( \\text{[CHOICE].",
    "corresponds to:\n- **[CHOICE]:", "would be: **[CHOICE]**.", "is \\( [CHOICE] \\)", "is:\n**[CHOICE] ",
    "corresponds to option **[CHOICE]**", "be **[CHOICE]**", "be: \n\n[CHOICE])", "is:\n\\[ \\boxed{[CHOICE]}", "is:  \n**[CHOICE]:",
    "is: \\( \\text{[CHOICE])", "is likely: **[CHOICE],", "is } \\mathbf{[CHOICE].", "is \\( \\boxed{[CHOICE])", "is \\( \\textbf{[CHOICE]}",
    "is \\([CHOICE]\\)", "is:\n  \n**[CHOICE]:", "is option **[CHOICE] ", "is:\n\\( \\textbf{[CHOICE].", "is \\( \\mathbf{[CHOICE]}",
    "was option **[CHOICE]**", 'is likely "[CHOICE])', "option **[CHOICE]:", 'is "[CHOICE])', "is most likely **[CHOICE],",
    "is often **[CHOICE]:", "is:  \n[CHOICE])", " [CHOICE].", " [CHOICE],", " [CHOICE]:", " [CHOICE])", "**[CHOICE].", "**[CHOICE])",
    '"[CHOICE].', '"[CHOICE],', '"[CHOICE]:', "([CHOICE])", '"[CHOICE]"',
]


def voicebench_mcq_extract(response: str):
    """VoiceBench src/evaluator/mcq.py 的 extract_answer：返回 "A"–"D" 或 None。"""
    response = response.lower()
    if response.startswith("<1>") or response.startswith("<2>") or response.startswith("<3>"):
        response = response[3:].strip()
    for template in VOICEBENCH_TEMPLATES:
        for choice in ["a", "b", "c", "d"]:
            if template.replace("[CHOICE]", choice) in response:
                return choice.upper()
    for choice in ["a", "b", "c", "d"]:
        if response == choice:
            return choice.upper()
        for punc in [".", ",", ":", ")"]:
            if response.startswith(choice + punc):
                return choice.upper()
    if "would be a." in response:
        return "A"
    if 'would be "a.' in response:
        return "A"
    if "the best option from the given choices would be a scorpion (a)" in response:
        return "A"
    return None


# ---------------------------------------------------------------- 2M-Belebele / Daily-Omni


def belebele_letter(response: str) -> str:
    answer = response.strip().replace("(", "").replace(")", "")
    if answer not in ["A", "B", "C", "D"]:
        answer = answer[0] if answer else ""
    return answer


def dailyomni_letter(text: str):
    if not text:
        return None
    s = text.strip()
    if not s:
        return None
    if s[0] in "ABCD":
        return s[0]
    first = re.search(r"\b([ABCD])\b", s)
    if first:
        return first.group(1)
    return None


def option_dict(choices: list) -> dict:
    """["A. 文字", ...] 或 ["文字", ...] 转成 {"A": 文字}。"""
    out = {}
    for letter, choice in zip(string.ascii_uppercase, choices):
        match = re.match(r"^\(?([A-Z])\)?[.:]\s*(.*)$", str(choice), flags = re.DOTALL)
        out[letter] = match.group(2) if match and match.group(1) == letter else str(choice)
    return out
