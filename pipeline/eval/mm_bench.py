"""多模态评测（任务 #72）的各评测集：提示、生成设置、打分与汇总。题目与媒体文件由 pipeline/eval/mm_prepare.py 准备。

每个评测集给出：
- kind：image / video / audio / av / text（决定推理路径，见 mm_local.py；text 只有文字）；
- thinking、sampling：由模式决定（variant(name, mode)，模式为 nothink 或 think，即 chat template 的 enable_thinking），
  采样都取自 Qwen3.5-2B 模型卡（见 SAMPLING 前的说明），每题一个固定种子；
- max_tokens：每题最多生成的 token 数（统一用模型卡建议的 81,920，见 BENCHES 前的说明）；
- requests(items)：每题的请求（content 为用户消息的内容列表：text / image / video / audio / av），MMBench 每题展开成
  数据集自带的几个选项轮换版本（CircularEval）；
- score(request, text)：一条请求的判定；summarize(records)：汇总（score 为主指标，百分数）。

提示的写法与打分规则的出处见 pipeline/eval/mm_score.py 开头与各评测集的说明。
"""

from __future__ import annotations

import collections
import dataclasses
import json
import statistics
from dataclasses import dataclass, field

from pipeline.eval import mm_score

# 采样设置，都取自 Qwen3.5-2B 模型卡（Hugging Face Qwen/Qwen3.5-2B）。识图、视频的数值是模型卡识图与视频评测表下的
# "Experimental settings"："For the Video benchmarks, we used top_p=0.95, top_k=20, presence_penalty=1.5, and temperature=1.0.
# All other benchmarks adopted the same hyperparameter configuration but with temperature=0.6 under the thinking mode. Under
# the no-thinking mode, the inference hyperparameters were set to top_p=0.8, top_k=20, presence_penalty=1.5, and
# temperature=0.7."。语音、音视频（含 Daily-Omni、WorldSense）没有专门的数值，两种模式都用模型卡推荐的「文本任务」设置
# （用户 12-11 的决定）："Thinking mode for text tasks: temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5,
# repetition_penalty=1.0"；"Non-thinking mode for text tasks: temperature=1.0, top_p=1.00, top_k=20, min_p=0.0,
# presence_penalty=2.0, repetition_penalty=1.0"。每题一个固定种子（mm_local.request_seed）。greedy 只用于 --check。
SAMPLING = {
    "card_nothink": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0},
    "card_think_image": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0},
    "card_think_video": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0},
    "card_text_nothink": {"temperature": 1.0, "top_p": 1.0, "top_k": 20, "min_p": 0.0, "presence_penalty": 2.0, "repetition_penalty": 1.0},
    "card_text_think": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0},
    "greedy": {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0},
}
# 两种模式：nothink 非思考，think 思考（chat template 的 enable_thinking）。每个（模型，评测集）可以有两种结果
MODES = ("nothink", "think")
# 各类输入在两种模式下的采样设置名
MODE_SAMPLING = {
    "image": {"nothink": "card_nothink", "think": "card_think_image"},
    "video": {"nothink": "card_nothink", "think": "card_think_video"},
    "audio": {"nothink": "card_text_nothink", "think": "card_text_think"},
    "av": {"nothink": "card_text_nothink", "think": "card_text_think"},
    # 纯文字（第三批的 IFEval、Speech-IFEval 级联参照与时间段提问 makesense_ts_json）：模型卡「文本任务」的设置
    "text": {"nothink": "card_text_nothink", "think": "card_text_think"},
}
SEED = 1234  # 每题的种子为 SEED + crc32(请求编号)，每题采样一次（用户 12-11 确认）
# Qwen3.5-2B 模型卡（Hugging Face Qwen/Qwen3.5-2B）的数值：思考 / 非思考
CARD = {
    "mmmu": {"thinking": 64.2, "nothink": 64.2, "note": "MMMU"},
    "mmbench": {"thinking": 83.3, "nothink": 81.3, "note": "MMBenchEN-DEV-v1.1"},
    "ocrbench": {"thinking": 84.5, "nothink": 85.4, "note": "OCRBench"},
    "mathvista": {"thinking": 76.7, "nothink": 73.9, "note": "MathVista (mini)"},
    "videomme": {"thinking": 69.0, "nothink": None, "note": "VideoMME (w/o sub.)"},
}


def accuracy(records: list, key: str = "correct") -> float | None:
    values = [bool(record[key]) for record in records if record.get(key) is not None]
    return round(number = 100 * sum(values) / len(values), ndigits = 2) if values else None


def by_group(records: list, group: str, key: str = "correct") -> dict:
    groups = collections.defaultdict(list)
    for record in records:
        groups[str(record["meta"].get(group))].append(record)
    return {name: {"n": len(rows), "acc": accuracy(records = rows, key = key)} for name, rows in sorted(groups.items())}


def text_part(text: str) -> dict:
    return {"type": "text", "text": text}


def image_parts(item: dict) -> list:
    return [{"type": "image", **image} for image in item["media"]["images"]]


def audio_part(item: dict) -> dict:
    return {"type": "audio", **item["media"]["audio"]}


def av_part(item: dict) -> dict:
    """音视频：原视频文件（transformers 核对时由融合 processor 自己解码）、mm_media.prepare_av 写出的文件与交错后的 token 数。"""
    media = item["media"]
    return {"type": "av", "path": media["av"], "prep": media["av_prep"], "tokens": media["av_tokens"]}


@dataclass
class Bench:
    name: str
    kind: str
    thinking: bool = False
    sampling: str = "greedy"
    max_tokens: int = 512
    limit_mm: dict = field(default_factory = dict)
    description: str = ""
    # max_tokens 的来源（见 BENCHES 前的说明），写进汇总表的设置说明
    max_tokens_source: str = ""
    # 打分时自己处理思考块的评测集（Video-MME）为真；其余评测集在思考模式下只拿 </think> 之后的回答打分
    RAW_THINKING = False

    def requests(self, items: list) -> list:
        return [{"rid": item["id"], "item": item, "content": self.content(item = item)} for item in items]

    def content(self, item: dict) -> list:
        raise NotImplementedError

    def score(self, request: dict, text: str) -> dict:
        raise NotImplementedError

    def summarize(self, records: list) -> dict:
        return {"score": accuracy(records = records), "n": len(records)}


# ---------------------------------------------------------------- 识图


class MMMU(Bench):
    """MMMU validation（900 题）。提示按 VLMEvalKit 中 Qwen3-VL 的写法与 Qwen3-VL 技术报告（图片在前，题目中保留
    <image n>）：选择题为 "Question: …\\nOptions:\\nA. …\\nPlease select the correct answer from the options above."，开放题
    在题目后加官方的 "Answer the question using a single word or phrase."。打分用官方的 parse_multi_choice_response /
    parse_open_response。"""

    def content(self, item):
        images = item["media"]["images_by_number"]
        parts = [{"type": "image", **images[key]} for key in sorted(images, key = int)]
        q = item["q"]
        if q["question_type"] == "multiple-choice" and q["options"]:
            options = "\n".join(f"{letter}. {option}" for letter, option in zip(mm_score.letters(count = len(q["options"])), q["options"]))
            text = f"Question: {q['question']}\nOptions:\n{options}\nPlease select the correct answer from the options above."
        else:
            text = f"Question: {q['question']}\nAnswer the question using a single word or phrase."
        return parts + [text_part(text = text)]

    def score(self, request, text):
        item = request["item"]
        q = item["q"]
        if q["question_type"] == "multiple-choice" and q["options"]:
            choices = mm_score.letters(count = len(q["options"]))
            index2ans = dict(zip(choices, q["options"]))
            pred, fallback = mm_score.mmmu_parse_multi_choice(response = text, all_choices = choices, index2ans = index2ans, key = item["id"])
            correct = pred == item["answer"]
            # 第二种抽取：回答结尾明确写出的答案优先（final_answer_letter），找不到时用官方抽取的结果
            final = mm_score.final_answer_letter(response = text, all_choices = choices)
            pred_final = final if final is not None else pred
            return {
                "pred": pred,
                "fallback": fallback,
                "correct": correct,
                "final": final,
                "correct_final": pred_final == item["answer"],
            }
        pred_list = mm_score.mmmu_parse_open_response(response = text)
        correct = mm_score.mmmu_eval_open(gold = mm_score.mmmu_gold(answer = item["answer"]), pred_list = pred_list)
        return {"pred": [str(pred) for pred in pred_list][:5], "fallback": False, "correct": correct, "final": None, "correct_final": correct}

    def summarize(self, records):
        # final 只有选择题才可能有值
        found = [record for record in records if record.get("final") is not None]
        return {
            "score": accuracy(records = records),
            "n": len(records),
            # 主指标为官方抽取；另列「结尾答案优先，找不到时用官方规则」的准确率（开放题两种相同）
            "final_first_acc": accuracy(records = records, key = "correct_final"),
            "final_found": len(found),
            "final_differs": sum(1 for record in found if record["final"] != record.get("pred")),
            "random_fallback": sum(bool(record.get("fallback")) for record in records),
            "by_subject": by_group(records = records, group = "subject"),
            "by_difficulty": by_group(records = records, group = "difficulty"),
        }


class MMBench(Bench):
    """MMBench 英文 dev v1.1（VLMEvalKit 的 MMBench_DEV_EN_V11.tsv，1,292 道原题、共 4,876 个版本，模型卡所用的版本）。
    提示按 VLMEvalKit 的 build_prompt，最后一行用 Qwen3-VL 的 "Answer with the option letter only."。CircularEval：每题的
    各个版本（原题与数据集自带的选项轮换，见 mm_prepare.prepare_mmbench）各一条请求，全部答对才算对；抽取用 VLMEvalKit
    的 can_infer，没有语言模型评判，抽不出的算错。"""

    version = "v1.1 dev（MMBench_DEV_EN_V11.tsv）"

    def requests(self, items):
        out = []
        for item in items:
            for shift, variant in enumerate(item["q"]["circular"]):
                out.append({
                    "rid": f"{item['id']}@{shift}",
                    "item": item,
                    "shift": shift,
                    "options": variant["options"],
                    "gold": variant["answer"],
                    "content": self.content(item = item, variant = variant),
                })
        return out

    def content(self, item, variant = None):
        variant = variant or item["q"]["circular"][0]
        prompt = ""
        if variant["hint"] is not None:
            prompt += f"Hint: {variant['hint']}\n"
        prompt += f"Question: {variant['question']}\n"
        prompt += "Options:\n" + "".join(f"{key}. {value}\n" for key, value in variant["options"].items())
        prompt += "Answer with the option letter only."
        return image_parts(item = item) + [text_part(text = prompt)]

    def score(self, request, text):
        pred = mm_score.can_infer(answer = text, choices = dict(request["options"]))
        return {"pred": pred or None, "gold": request["gold"], "shift": request["shift"], "correct": pred == request["gold"]}

    def summarize(self, records):
        groups = collections.defaultdict(list)
        for record in records:
            groups[record["item_id"]].append(record)
        hits = []
        vanilla = []
        for rows in groups.values():
            hits.append({"correct": all(row["correct"] for row in rows), "meta": rows[0]["meta"]})
            vanilla.extend(row for row in rows if row["shift"] == 0)
        return {
            "score": accuracy(records = hits),
            "n": len(hits),
            "version": self.version,
            "requests": len(records),
            "vanilla_acc": accuracy(records = vanilla),
            "unparsed": sum(record["pred"] is None for record in records),
            "by_l2_category": by_group(records = hits, group = "l2_category"),
        }


class OCRBench(Bench):
    """OCRBench（1,000 题）。提示只有题目（VLMEvalKit、Qwen3-VL 技术报告 "<image> {question}"）；官方子串打分，
    主指标为答对题数 / 10（与模型卡同一尺度）。"""

    def content(self, item):
        return image_parts(item = item) + [text_part(text = item["q"]["question"])]

    def score(self, request, text):
        item = request["item"]
        return {"correct": mm_score.ocrbench_correct(prediction = text, answers = item["answer"], dataset = item["meta"]["dataset"])}

    def summarize(self, records):
        correct = sum(bool(record["correct"]) for record in records)
        return {
            "score": round(number = correct / 10, ndigits = 1) if len(records) == 1000 else accuracy(records = records),
            "n": len(records),
            "correct": correct,
            "by_type": {name: value["acc"] for name, value in by_group(records = records, group = "question_type").items()},
        }


class MathVista(Bench):
    """MathVista testmini（1,000 题）。提示为数据集的 query 字段（官方提示，要求在最后给出答案）；官方用 GPT 抽取答案，
    这里只用规则（mm_score.mathvista_extract），再按官方 normalize_extracted_answer 与 safe_equal 判定。"""

    def content(self, item):
        return image_parts(item = item) + [text_part(text = item["q"]["query"])]

    def score(self, request, text):
        item = request["item"]
        q = item["q"]
        extraction, rule = mm_score.mathvista_extract(
            response = text,
            question_type = q["question_type"],
            answer_type = q["answer_type"],
            choices = q["choices"],
        )
        normalized = mm_score.mathvista_normalize(
            extraction = extraction,
            choices = q["choices"],
            question_type = q["question_type"],
            answer_type = q["answer_type"],
            precision = q["precision"],
        )
        return {"extraction": extraction, "rule": rule, "pred": normalized, "correct": normalized == item["answer"]}

    def summarize(self, records):
        rules = collections.Counter(record["rule"].split(":")[0] for record in records)
        return {
            "score": accuracy(records = records),
            "n": len(records),
            "extraction_rules": dict(rules),
            "by_task": by_group(records = records, group = "task"),
        }


# ---------------------------------------------------------------- 视频


class VideoMME(Bench):
    """Video-MME（2,700 题，不带字幕），思考与非思考两种模式。提示为 Qwen3-VL 技术报告附录中思考模型与非思考模型的
    写法；思考模式的答案只看 </think> 之后，先用 can_infer，再用官方 extract_characters_regex。主指标的分母为全部题目
    （没写完思考或抽不出答案的算错）；另给出官方只计有答案的题目的准确率。"""

    RAW_THINKING = True

    def content(self, item):
        q = item["q"]
        text = (
            "Select the best answer to the following multiple-choice question based on the video. "
            "Respond with only the letter (A, B, C, or D) of the correct option.\n"
            f"Question: {q['question']}\n" + "\n".join(q["options"]) + "\n"
            "Please reason step-by-step, identify relevant visual content, analyze key timestamps and clues, "
            "and then provide the final answer."
        )
        if not self.thinking:
            text = (
                "Select the best answer to the following multiple-choice question based on the video. "
                "Respond with only the letter (A, B, C, or D) of the correct option.\n"
                f"Question: {q['question']} Possible answer choices:\n" + "\n".join(q["options"]) + "\nThe best answer is:"
            )
        return [{"type": "video", **item["media"]["video"]}, text_part(text = text)]

    def score(self, request, text):
        item = request["item"]
        answer, finished = mm_score.strip_think(text = text) if self.thinking else (text.strip(), True)
        options = mm_score.option_dict(choices = item["q"]["options"])
        pred, method = mm_score.videomme_answer(text = answer, options = options) if answer else ("", "none")
        return {"pred": pred, "method": method, "finished_thinking": finished, "correct": pred == item["answer"], "answered": pred != ""}

    def summarize(self, records):
        answered = [record for record in records if record["answered"]]
        return {
            "score": accuracy(records = records),
            "n": len(records),
            "official_answered_acc": accuracy(records = answered),
            "answered": len(answered),
            "unfinished_thinking": sum(not record["finished_thinking"] for record in records),
            "by_duration": by_group(records = records, group = "duration"),
        }


# ---------------------------------------------------------------- 音频


def lettered(choices: list) -> list:
    """选项去掉已有的 "(A) " 前缀（MMAU），返回纯文字。"""
    out = []
    for letter, choice in zip(mm_score.letters(count = len(choices)), choices):
        text = str(choice)
        for prefix in (f"({letter}) ", f"{letter}. "):
            if text.startswith(prefix):
                text = text[len(prefix):]
        out.append(text)
    return out


class AudioChoice(Bench):
    """MMAU test-mini 与 MMAR（各 1,000 题）。官方没有统一的提示，用 lmms-eval MMAU 的写法：
    "{question}\\nA. …\\nB. …\\nAnswer with the option's letter from the given choices directly."（音频在前）。
    打分为官方 string_match：回答以选项字母开头时先换成该选项的原文（官方的选项与答案写法），再做 string_match。"""

    def content(self, item):
        choices = lettered(choices = item["q"]["choices"])
        options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(mm_score.letters(count = len(choices)), choices))
        text = f"{item['q']['question']}\n{options}\nAnswer with the option's letter from the given choices directly."
        return [audio_part(item = item), text_part(text = text)]

    def score(self, request, text):
        item = request["item"]
        choices = list(item["q"]["choices"])
        prediction = mm_score.letter_to_choice(response = text, choices = choices)
        return {"pred": prediction[:200], "correct": mm_score.string_match(answer = item["answer"], prediction = prediction, choices = choices)}

    def summarize(self, records):
        group = "modality" if self.name == "mmar" else "task"
        return {
            "score": accuracy(records = records),
            "n": len(records),
            f"by_{group}": by_group(records = records, group = group),
            "by_category": by_group(records = records, group = "category"),
        }


class MMSU(Bench):
    """MMSU（5,000 题，47 个任务）。官方提示与打分（mmsu_inference.py、mmsu_evaluation.py）。主指标按官方：格式错误的
    回答不计入分母；另给出分母为全部题目的准确率。"""

    def content(self, item):
        q = item["q"]
        choices = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", q["choices"]))
        text = (
            "Choose the most suitable answer from options A, B, C, and D. You must respond with only A, B, C, or D."
            f"\n\nQuestion: {q['question']}\n\n{choices}"
        )
        return [audio_part(item = item), text_part(text = text)]

    def score(self, request, text):
        item = request["item"]
        pred, well_formed = mm_score.mmsu_predict(response = text)
        correct = pred is not None and item["q"]["choices"]["ABCD".index(pred)] == item["answer"]
        return {"pred": pred, "well_formed": well_formed, "correct": correct, "official": correct if well_formed else None}

    def summarize(self, records):
        return {
            "score": accuracy(records = records, key = "official"),
            "n": len(records),
            "acc_all": accuracy(records = records),
            "wrong_format": sum(not record["well_formed"] for record in records),
            "by_category": by_group(records = records, group = "category", key = "official"),
            "by_sub_category": by_group(records = records, group = "sub_category", key = "official"),
        }


class VoiceBenchMCQ(Bench):
    """VoiceBench 的 openbookqa（455 题）与 mmsu（3,074 题）：用户消息只有语音（题目、选项与指令都在语音里），
    官方 mcq 模板抽取，抽不出的按题号固定随机给一个字母（官方随机、不固定种子）。"""

    subset: str = ""

    def requests(self, items):
        subset = self.name.split("_", 1)[1]
        return [
            {"rid": item["id"], "item": item, "content": [audio_part(item = item)]}
            for item in items if item["meta"]["subset"] == subset
        ]

    def score(self, request, text):
        item = request["item"]
        pred = mm_score.voicebench_mcq_extract(response = text)
        failed = pred is None
        if failed:
            pred = mm_score.seeded_choice(options = ["A", "B", "C", "D"], key = item["id"])
        return {"pred": pred, "failed": failed, "correct": pred == item["answer"]}

    def summarize(self, records):
        out = {"score": accuracy(records = records), "n": len(records), "fail": sum(record["failed"] for record in records)}
        if self.name == "vb_mmsu":
            out["by_category"] = by_group(records = records, group = "category")
        return out


class VoiceBenchIFEval(Bench):
    """VoiceBench 的 ifeval（345 题）：只有语音，回答由 IFEval 官方规则判定（pipeline/eval/ifeval，在另一个装有
    langdetect、nltk 的 python 中运行，见 mm_local.score_ifeval）。主指标为 strict / loose 的 prompt 级、instruction 级
    四个比例的平均（VoiceBench 的 final，百分数）。"""

    def requests(self, items):
        return [{"rid": item["id"], "item": item, "content": [audio_part(item = item)]} for item in items if item["meta"]["subset"] == "ifeval"]

    def score(self, request, text):
        return {"response": text, "correct": None}

    def summarize(self, records):
        return {"score": None, "n": len(records)}


class Belebele(Bench):
    """2M-Belebele 的 16 种项目语言（文章为语音，题目和选项为文字）。提示为 2M-Belebele 论文的零样本指令与原 Belebele
    的模板，文章的位置放语音；打分为 Belebele 的后处理。主指标为各语言准确率的平均。"""

    def content(self, item):
        q = item["q"]
        head = (
            "Given the following passage, query, and answer choices, output the letter corresponding to the correct answer. "
            "Do not write any explanation. Only output the letter within A, B, C, or D that corresponds to the correct answer."
            "\n###\nPassage:\n"
        )
        tail = "\n###\nQuery:\n" + q["question"] + "\n###\nChoices:\n" + "\n".join(
            f"({letter}) {choice}" for letter, choice in zip("ABCD", q["choices"])
        ) + "\n###\nAnswer:"
        return [text_part(text = head), audio_part(item = item), text_part(text = tail)]

    def score(self, request, text):
        item = request["item"]
        pred = mm_score.belebele_letter(response = text)
        return {"pred": pred, "correct": pred == "ABCD"[int(item["answer"]) - 1]}

    def summarize(self, records):
        langs = by_group(records = records, group = "lang")
        values = [value["acc"] for value in langs.values() if value["acc"] is not None]
        return {
            "score": round(number = statistics.mean(data = values), ndigits = 2) if values else None,
            "n": len(records),
            "pooled_acc": accuracy(records = records),
            "by_lang": langs,
        }


# ---------------------------------------------------------------- 音视频混合


class DailyOmni(Bench):
    """Daily-Omni（1,197 题）。提示为官方 Qwen3-Omni 测试脚本的写法（选项为列表的 repr）；官方把视频与音频分别输入，
    这里用融合模型的音视频交错输入（use_audio_in_video）。打分为官方 extract_choice_letter。"""

    def content(self, item):
        q = item["q"]
        text = (
            "Your task is to accurately answer multiple-choice questions based on the given video and audio together.\n"
            "Select the single most accurate answer from the given choices.\n"
            f"Question: {q['question']}\nChoices: {q['choices']}\n"
            "Your answer should be a capital letter representing your choice: A, B, C, or D. Don't generate any other text.\n"
        )
        return [av_part(item = item), text_part(text = text)]

    def score(self, request, text):
        pred = mm_score.dailyomni_letter(text = text)
        return {"pred": pred, "correct": pred == request["item"]["answer"].strip().upper()}

    def summarize(self, records):
        return {
            "score": accuracy(records = records),
            "n": len(records),
            "by_type": by_group(records = records, group = "type"),
            "by_duration": by_group(records = records, group = "duration"),
        }


class WorldSense(Bench):
    """WorldSense（3,172 题）。提示为 lmms-eval 的默认写法（VLMEvalKit 的 SYS 与音视频模板，再接题目与选项）；打分为
    VLMEvalKit 的 extract_characters_regex，抽不出的算错。"""

    def content(self, item):
        q = item["q"]
        text = (
            "Carefully watch this video and pay attention to every detail. "
            "Based on your observations, select the best option that accurately addresses the question."
            "\nThese are the frames of a video and the corresponding audio. "
            "Select the best answer to the following multiple-choice question based on the video. "
            "Respond with only the letter (A, B, C, or D) of the correct option.\n"
            + q["question"] + "\n" + "".join(option + "\n" for option in q["choices"])
        )
        return [av_part(item = item), text_part(text = text)]

    def score(self, request, text):
        pred = mm_score.worldsense_extract_characters_regex(s = text)
        return {"pred": pred, "correct": pred == request["item"]["answer"]}

    def summarize(self, records):
        return {
            "score": accuracy(records = records),
            "n": len(records),
            "by_duration": by_group(records = records, group = "duration"),
            "by_task_domain": by_group(records = records, group = "task_domain"),
        }


# ---------------------------------------------------------------- 第三批：IFEval、Speech-IFEval、时间段提问


class TextIFEval(Bench):
    """IFEval（google/IFEval，541 条），只有文字：用户回合为原题（与 text_bench 相同，没有系统提示）。回答由官方规则判定
    （pipeline/eval/ifeval，在 --py-ifeval 中运行，见 mm_local.score_text_ifeval），主指标为 prompt 级 strict（%），另给
    instruction 级 strict、prompt 级 loose 与 instruction 级 loose。"""

    def content(self, item):
        return [text_part(text = item["q"]["prompt"])]

    def score(self, request, text):
        return {"response": text, "correct": None}

    def summarize(self, records):
        return {"score": None, "n": len(records)}


class SpeechIFEval(Bench):
    """Speech-IFEval（arXiv 2505.19037）三个部分：closed_ended（933 条）、creative_writing（400 条）、chain_of_thought（200 条）。
    提示按官方 SLM 示例（examples/eval_desta2.py）：系统消息 "Follow the given instructions."，用户回合为音频与指令。
    前两部分由官方规则判定，chain_of_thought 由可选的 LLM 判定（pipeline/eval/speech_ifeval，见 mm_local.score_speech_ifeval）；
    主指标为 IFrate（已打分部分遵循率的平均，%）。"""

    def requests(self, items):
        from pipeline.eval.speech_ifeval import SYSTEM_PROMPT

        return [{"rid": item["id"], "item": item, "system": SYSTEM_PROMPT, "content": self.content(item = item)} for item in items]

    def content(self, item):
        return [audio_part(item = item), text_part(text = item["q"]["instruction"])]

    def score(self, request, text):
        q = request["item"]["q"]
        return {"part": q["part"], "instruction": q["instruction"], "scored_text": text}

    def summarize(self, records):
        parts = collections.Counter(record["part"] for record in records)
        return {"score": None, "n": len(records), "n_by_part": dict(sorted(parts.items()))}


class SpeechIFEvalCascade(SpeechIFEval):
    """Speech-IFEval 的级联参照（只有文字）：按官方参照系统示例（examples/eval_llama3_8B_instruct.py），系统消息相同，用户
    回合为 "Speech Input: {textual_audio}\\n\\n{instruction}"（textual_audio 为数据集给出的音频文字描述：时间、转写、性别与
    情绪）。用于算遗忘率 Δ 的分母；与语音输入同样打分。"""

    def content(self, item):
        from pipeline.eval.speech_ifeval import CASCADE_TEMPLATE

        q = item["q"]
        return [text_part(text = CASCADE_TEMPLATE.format(textual_audio = q["textual_audio"], instruction = q["instruction"]))]


# 时间段提问的两条指令（与 pipeline/eval/instruct_probe.py 的 timestamps 任务相同，X、Y 保留一位小数），每个片段两条都问
TIMESTAMP_INSTRUCTIONS = (
    {"id": "segment_en", "text": "What is said between {start:.1f} and {end:.1f} seconds?"},
    {"id": "segment_zh", "text": "第 {start:.1f} 秒到第 {end:.1f} 秒之间说了什么？"},
)
# 回答与参考的字符错误率低于它时算作几乎逐字的转写（与 instruct_probe 的 --verbatim-threshold 默认值相同）
VERBATIM_THRESHOLD = 0.3


def percent(value):
    return None if value is None else round(number = 100 * value, ndigits = 2)


class MakeSenseTS(Bench):
    """时间段提问（MakeSense 整理的 Emilia 中英日韩片段，词级时间戳；选题与窗口见 pipeline/eval/makesense_ts.py）。每个片段
    问两条：用户回合为音频与 "What is said between X and Y seconds?" / "第 X 秒到第 Y 秒之间说了什么？"。另有三种输入的
    变体（同样的片段、窗口与两条提问，打分相同）：makesense_ts_json 把音频换成词级时间戳的 JSON（只有文字），
    makesense_ts_audiojson 在音频之后加上同样的词级时间戳 JSON，makesense_ts_audiojson_answer 在 makesense_ts_audiojson
    的文字之后再给出参考答案（窗口内的文字）。

    打分用边界容差规则（用户 2026-12-13 确定，pipeline/eval/makesense_ts.py 的 judge）：每条回答归为 ok（找到该段）、
    leak（带出窗口外内容：找到该段，也找到了窗口外紧挨的词）或 miss（没找到该段，含空回答），记在预测的 boundary_rule 中。
    回答里能找到该段原文、且找不到窗口外紧挨的词即算找到；分析、解释等其他文字不计入判断。词级时间戳超出音频长度 0.5 秒
    以上的片段不计分（excluded）。主指标 score 为找到该段的比例（窗口正常的题）：窗口正常（proper，窗口不含片段的全部词）、
    计分的题中 ok 的比例（ok_share_proper，按条数合计，%，越高越好）；另列全部计分的题中三类的比例，以及按语言、提问、是否
    在训练清单中分开的比例（每组都另附 proper 的比例）。summary.json 的 score_rule 记下规则的版本与设置。

    旧的严格规则（instruct_probe 的 timestamps，改用边界容差规则之前的主指标）放在 old_strict_rule 中作为参考：按与窗口内
    文字、与整段转写的字符错误率（基础规范化、去掉空白后按字符）把回答归为 segment（与窗口内文字的错误率低于 0.3，且不高于
    与整段的）、whole（与整段的错误率低于 0.3，且低于与窗口内文字的）或 other；比例为各语言的比例取平均（segment_share、
    whole_share、other_share、empty_share，以及 verbatim_share：与窗口内文字的错误率低于 0.3）；rate 为回答对窗口内的词的
    WER / CER（pipeline/eval/scoring.py，英语 WER，其余 CER；基础规范化的语料级错误率在各语言上的平均，%，越低越好）。
    旧规则的各项包含不计分的片段，与改用新规则之前的数值相同。"""

    # 主指标：summary.json 中 score 取找到该段的比例（窗口正常的题中 ok 的比例；score_metric 记下它；mm_local 汇总时，主指标
    # 或规则版本不是现在的写法的结果按预测重新打分）
    SCORE_METRIC = "ok_share_proper"
    OUTCOMES = ("ok", "leak", "miss")
    # 改用边界容差规则之前 summarize 写出的字段：重算汇总时先从 summary.json 中去掉，再写入新的汇总
    LEGACY_SUMMARY_KEYS = (
        "score", "score_metric", "n", "clips", "rate", "rate_numeric", "segment_share", "whole_share", "other_share",
        "verbatim_share", "empty_share", "by_lang", "by_instruction", "windows", "verbatim_threshold", "by_window", "by_split",
    )

    def requests(self, items):
        out = []
        for item in items:
            q = item["q"]
            for instruction in TIMESTAMP_INSTRUCTIONS:
                out.append({
                    "rid": f"{item['id']}#{instruction['id']}",
                    "item": item,
                    "instruction_id": instruction["id"],
                    "content": self.content_for(item = item, question = instruction["text"].format(start = q["start"], end = q["end"])),
                })
        return out

    def content_for(self, item: dict, question: str) -> list:
        """一条提问的用户回合：音频与提问。"""
        return [audio_part(item = item), text_part(text = question)]

    def score(self, request, text):
        from pipeline.eval.instruct_probe import char_error_rate, segment_outcome

        q = request["item"]["q"]
        segment = char_error_rate(reference = q["window_text"], hypothesis = text, lang = q["lang"])
        whole = char_error_rate(reference = q["text"], hypothesis = text, lang = q["lang"])
        return {
            "instruction_id": request["instruction_id"],
            "lang": q["lang"],
            "seen": bool(request["item"]["meta"].get("seen")),
            "reference": q["window_text"],
            "hypothesis": text,
            "cer_vs_reference": segment,
            "cer_vs_whole": whole,
            "verbatim": segment is not None and segment < VERBATIM_THRESHOLD,
            "outcome": segment_outcome(segment_rate = segment, whole_rate = whole, threshold = VERBATIM_THRESHOLD),
            "empty": not "".join(text.split()),
            "window": {key: q[key] for key in ("start", "end", "coverage", "in_range", "proper")},
            "boundary_rule": self.boundary_fields(item = request["item"], text = text),
        }

    @staticmethod
    def boundary_fields(item: dict, text: str) -> dict:
        """一条回答按边界容差规则的判定（makesense_ts.judge）：规则版本、outcome（ok / leak / miss）、leak_side、检查了的一侧、
        必须找到的词是否退回窗口的全部词，以及片段是否不计分（excluded：词级时间戳超出音频长度）。"""
        from pipeline.eval import makesense_ts

        q = item["q"]
        if q.get("tokens") is None:
            raise ValueError(f"{item['id']}：准备的题目中没有词级时间戳 tokens（旧的准备结果，重新准备 makesense_ts）")
        verdict = makesense_ts.judge(q = q, lang = q["lang"], hypothesis = text)
        return {
            "version": makesense_ts.SCORE_RULE_VERSION,
            **verdict,
            "excluded": makesense_ts.overflows(q = q, duration = item["media"]["audio"]["duration"]),
        }

    @classmethod
    def shares(cls, records: list) -> dict:
        """一组计分的回答中 ok、leak、miss 的比例（按条数合计，%）。"""
        if not records:
            return {"n": 0}
        counts = collections.Counter(record["boundary_rule"]["outcome"] for record in records)
        return {"n": len(records), **{f"{outcome}_share": percent(value = counts[outcome] / len(records)) for outcome in cls.OUTCOMES}}

    @classmethod
    def rule_block(cls, records: list) -> dict:
        """一组计分的回答：全部的比例，另附窗口正常的题（proper，窗口不含片段的全部词）的比例。"""
        block = cls.shares(records = records)
        block["proper"] = cls.shares(records = [record for record in records if record["window"]["proper"]])
        return block

    @staticmethod
    def block(records: list) -> dict:
        """旧的严格规则：一组回答的错误率与比例，各语言的语料级错误率与比例，以及它们在各语言上的平均（%）。"""
        from pipeline.eval.scoring import LANGS, score_corpus

        if not records:
            return {"n": 0}
        rows = [
            {"sample_id": record["rid"], "lang": record["lang"], "reference": record["reference"], "hypothesis": record["hypothesis"]}
            for record in records
        ]
        _, corpus = score_corpus(rows = rows)
        by_lang = {}
        for lang in [code for code in LANGS if code in corpus]:
            group = [record for record in records if record["lang"] == lang]

            def share(predicate):
                return percent(value = sum(1 for record in group if predicate(record)) / len(group))

            by_lang[lang] = {
                "n": len(group),
                "metric": corpus[lang]["basic"]["metric"],
                "rate": percent(value = corpus[lang]["basic"]["rate"]),
                "rate_numeric": percent(value = corpus[lang]["numeric"]["rate"]),
                "segment_share": share(predicate = lambda record: record["outcome"] == "segment"),
                "whole_share": share(predicate = lambda record: record["outcome"] == "whole"),
                "other_share": share(predicate = lambda record: record["outcome"] == "other"),
                "verbatim_share": share(predicate = lambda record: record["verbatim"]),
                "empty_share": share(predicate = lambda record: record["empty"]),
            }
        out = {"n": len(records)}
        for key in ("rate", "rate_numeric", "segment_share", "whole_share", "other_share", "verbatim_share", "empty_share"):
            values = [entry[key] for entry in by_lang.values() if entry[key] is not None]
            out[key] = round(number = statistics.mean(data = values), ndigits = 2) if values else None
        out["by_lang"] = by_lang
        return out

    def summarize(self, records):
        """汇总：边界容差规则的主指标与分项（只用计分的回答），旧的严格规则放在 old_strict_rule（用全部回答）。每条记录要有
        boundary_rule（score 写出；旧的预测由 mm_local 按准备的题目补上）。"""
        from pipeline.eval import makesense_ts
        from pipeline.eval.scoring import LANGS

        scored = [record for record in records if not record["boundary_rule"]["excluded"]]
        excluded = sorted({record["item_id"] for record in records if record["boundary_rule"]["excluded"]})
        overall = self.rule_block(records = scored)
        items = {record["item_id"]: record for record in records}
        windows = [record["window"] for record in items.values()]
        langs = {record["lang"] for record in scored}
        summary = {
            "score": overall["proper"].get("ok_share"),
            "score_metric": self.SCORE_METRIC,
            "score_n": overall["proper"]["n"],
            "score_rule": dict(makesense_ts.SCORE_RULE),
            "n": len(records),
            "clips": len(items),
            "scored": len(scored),
            "excluded": {
                "clips": len(excluded),
                "answers": len(records) - len(scored),
                "item_ids": excluded,
            },
            **{key: overall.get(key) for key in ("ok_share", "leak_share", "miss_share")},
            "empty_answers": sum(1 for record in scored if record["empty"]),
            "proper": overall["proper"],
            "by_lang": {
                lang: self.rule_block(records = [record for record in scored if record["lang"] == lang])
                for lang in [code for code in LANGS if code in langs] + sorted(langs - set(LANGS))
            },
            "by_instruction": {
                instruction["id"]: self.rule_block(records = [record for record in scored if record["instruction_id"] == instruction["id"]])
                for instruction in TIMESTAMP_INSTRUCTIONS
            },
            "windows": {
                "clips": len(windows),
                "out_of_range": sum(1 for meta in windows if not meta.get("in_range", True)),
                "whole_clip_window": sum(1 for meta in windows if not meta.get("proper", True)),
                "mean_coverage": round(number = statistics.mean(data = [meta["coverage"] for meta in windows]), ndigits = 4) if windows else None,
            },
        }
        if any(record["seen"] for record in records):
            # held_out 为不在 v2b 训练清单中的片段，seen 为训练清单中的片段
            summary["by_split"] = {
                "held_out": self.rule_block(records = [record for record in scored if not record["seen"]]),
                "seen": self.rule_block(records = [record for record in scored if record["seen"]]),
            }
        summary["old_strict_rule"] = self.strict_summary(records = records)
        return summary

    def strict_summary(self, records: list) -> dict:
        """旧的严格规则（改用边界容差规则之前的主指标与分项，见类的说明），用全部回答（含不计分的片段）。"""
        overall = self.block(records = records)
        summary = {
            "rule": "旧的严格规则：与窗口内文字的字符错误率低于 0.3、且不高于与整段转写的为只答该段（segment）；比例为各语言的比例取平均；含不计分的片段",
            **{key: overall.get(key) for key in ("segment_share", "whole_share", "other_share", "verbatim_share", "empty_share", "rate", "rate_numeric")},
            "verbatim_threshold": VERBATIM_THRESHOLD,
            "by_lang": overall.get("by_lang", {}),
            "by_instruction": {
                instruction["id"]: self.block(records = [record for record in records if record["instruction_id"] == instruction["id"]])
                for instruction in TIMESTAMP_INSTRUCTIONS
            },
            # 按窗口分开：比例在范围内且不含全部词的片段，与其余片段（只有一两个词、比例在范围外或只能问整段）
            "by_window": {
                "in_range_proper": self.block(records = [record for record in records if record["window"]["in_range"] and record["window"]["proper"]]),
                "fallback": self.block(records = [record for record in records if not (record["window"]["in_range"] and record["window"]["proper"])]),
            },
        }
        if any(record["seen"] for record in records):
            summary["by_split"] = {
                "held_out": self.block(records = [record for record in records if not record["seen"]]),
                "seen": self.block(records = [record for record in records if record["seen"]]),
            }
        return summary


class MakeSenseTSJson(MakeSenseTS):
    """时间段提问的纯文字变体：用户回合为片段的词级时间戳（准备时原样保存的 MakeSense 转写 tokens 字段，
    [{"word", "start", "end"}, …]，json.dumps(ensure_ascii = False)）、一个空行与同样的提问，没有音频、没有说明文字和系统提示
    （用户 12-13 的要求：只给 JSON 时间戳）。选题、窗口、提问与打分都与 makesense_ts 相同。"""

    def timestamps_text(self, item: dict, question: str) -> str:
        """用户回合的文字：词级时间戳的 JSON（makesense_ts.timestamps_json）、一个空行与提问。"""
        from pipeline.eval.makesense_ts import timestamps_json

        tokens = item["q"].get("tokens")
        if tokens is None:
            raise ValueError(f"{item['id']}：准备的题目中没有词级时间戳 tokens（旧的准备结果，重新准备 makesense_ts）")
        return timestamps_json(tokens = tokens) + "\n\n" + question

    def content_for(self, item, question):
        return [text_part(text = self.timestamps_text(item = item, question = question))]


class MakeSenseTSAudioJson(MakeSenseTSJson):
    """时间段提问的「音频加词级时间戳」变体：用户回合先是片段的音频（与 makesense_ts 相同，融合 processor 照常处理，不加时间
    标签），后面接与 makesense_ts_json 完全相同的文字：词级时间戳的 JSON、一个空行与提问。没有说明文字和系统提示（用户 12-13
    的要求）。选题、窗口、提问与打分都与 makesense_ts 相同。"""

    def content_for(self, item, question):
        return [audio_part(item = item), text_part(text = self.timestamps_text(item = item, question = question))]


# 带参考答案的变体中参考答案的写法（按提问的语言：英文提问用英文，中文提问用中文与全角冒号），后面直接接窗口内的文字
REFERENCE_ANSWER_PREFIX = {"segment_en": "Reference answer: ", "segment_zh": "参考答案："}


class MakeSenseTSAudioJsonAnswer(MakeSenseTSAudioJson):
    """时间段提问的「音频、词级时间戳加参考答案」变体：用户回合与 makesense_ts_audiojson 相同（片段的音频，后面接词级时间戳
    的 JSON、一个空行与提问），文字最后再接一个空行与参考答案：英文提问为 "Reference answer: {窗口内的文字}"，中文提问为
    「参考答案：{窗口内的文字}」（窗口内的文字即准备结果的 q.window_text）。没有说明文字和系统提示。用户 12-13 要求补测，
    看给了答案的模型能否照样答出，用来判断 OPD 中拿到答案的参考模型能否为这类问题打分。选题、窗口、提问、请求编号（于是每题
    的种子）与打分都与 makesense_ts 相同。"""

    def requests(self, items):
        """makesense_ts_audiojson 的请求，文字部分末尾加上一个空行与按提问语言写的参考答案。"""
        out = super().requests(items = items)
        for request in out:
            audio, text = request["content"]
            answer = REFERENCE_ANSWER_PREFIX[request["instruction_id"]] + request["item"]["q"]["window_text"]
            request["content"] = [audio, text_part(text = text["text"] + "\n\n" + answer)]
        return out


# 生成上限（max_tokens）：所有评测集统一用 Qwen3.5-2B 模型卡对复杂基准建议的最大输出长度 81,920（"For benchmarking on
# highly complex problems, such as those found in math and programming competitions, we suggest setting the max output
# length to 81,920 tokens."）。各评测集官方脚本中的上限是按 2023–2024 年没有长链思考的模型定的，不再沿用（用户
# 2026-12-11 的决定）；下面保留核对过的官方原值，作为出处记录（2026-12-11，括号内为当时各仓库 HEAD 的 commit）。
# max_tokens_source 写明来源，汇总表的说明用它。
# - MMMU：MMMU-Benchmark/MMMU（b26bdef）只有 LLaVA-1.5 的推理示例（mmmu/utils/model_utils.py 的 max_new_tokens=128，并用
#   beam search），没有 Qwen 的设置，按官方没有设处理。
# - MMBench：open-compass/MMBench（8eaac9a）只发布数据，评测指定用 VLMEvalKit，其数据集类不设上限（模型类另设）。
# - OCRBench：Yuliang-Liu/MultimodalOCR（c843032）OCRBench/scripts/qwenvl.py 的 max_new_tokens=100。
# - MathVista：lupantech/MathVista（6d11ee1）generate_response.py 声明了 --max_new_tokens 512 但没有使用，本地模型不支持，只有
#   GPT、Claude 的 API 包装设了 1,024，按官方没有设处理。
# - Video-MME：MME-Benchmarks/Video-MME（06c2315）没有推理代码。
# - MMAU（Sakshi113/MMAU，110127f）、MMAR（ddlBoJack/MMAR，3bce090）：只有打分脚本。
# - MMSU：dingdongwang/MMSU（217d1d3）mmsu_inference.py 是模板，模型调用被注释掉，没有生成参数。
# - VoiceBench：MatthewCYM/VoiceBench（b561541）src/models/qwen2.py 的 max_new_tokens=2048（Qwen2.5-Omni 的类同为 2,048）。
# - 2M-Belebele：facebookresearch/belebele（918890b）2M-belebele/ 只有下载与对齐脚本。
# - Daily-Omni：Lliar-liar/Daily-Omni（c60a4a1）test_model/testmodel.py 中 Qwen3-Omni 的 --max_new_tokens 默认 2,560
#   （thinker_max_new_tokens；Qwen2.5-Omni 为 10，Qwen3-VL 为 512）。
# - WorldSense：JaaackHongggg/WorldSense（569a60d）没有推理代码，README 指向 VLMEvalKit，其数据集类不设上限。
# 第三批（2026-12-12，同样统一用 81,920）：
# - IFEval：google-research instruction_following_eval 只有打分，没有生成设置（本项目 text_bench 用过贪心、1,280）。
# - Speech-IFEval：kehanlu/Speech-IFEval（e2e9c14）examples/ 的两个示例都是贪心（do_sample=False）、max_new_tokens=2048。
# - makesense_ts（与它的三种输入变体 makesense_ts_json、makesense_ts_audiojson、makesense_ts_audiojson_answer）：本项目的
#   时间段提问，没有官方设置。
CARD_MAX_TOKENS = 81920
CARD_SOURCE = "模型卡建议"
BENCHES = {
    "mmmu": MMMU(
        name = "mmmu",
        kind = "image",
        max_tokens = CARD_MAX_TOKENS,
        max_tokens_source = CARD_SOURCE,
        limit_mm = {"image": 7, "video": 0},
    ),
    "mmbench": MMBench(
        name = "mmbench",
        kind = "image",
        max_tokens = CARD_MAX_TOKENS,
        max_tokens_source = CARD_SOURCE,
        limit_mm = {"image": 1, "video": 0},
    ),
    "ocrbench": OCRBench(
        name = "ocrbench",
        kind = "image",
        max_tokens = CARD_MAX_TOKENS,
        max_tokens_source = CARD_SOURCE,
        limit_mm = {"image": 1, "video": 0},
    ),
    "mathvista": MathVista(
        name = "mathvista",
        kind = "image",
        max_tokens = CARD_MAX_TOKENS,
        max_tokens_source = CARD_SOURCE,
        limit_mm = {"image": 1, "video": 0},
    ),
    "videomme": VideoMME(
        name = "videomme",
        kind = "video",
        max_tokens = CARD_MAX_TOKENS,
        max_tokens_source = CARD_SOURCE,
        limit_mm = {"image": 0, "video": 1},
    ),
    "mmau": AudioChoice(name = "mmau", kind = "audio", max_tokens = CARD_MAX_TOKENS, max_tokens_source = CARD_SOURCE),
    "mmar": AudioChoice(name = "mmar", kind = "audio", max_tokens = CARD_MAX_TOKENS, max_tokens_source = CARD_SOURCE),
    "mmsu": MMSU(name = "mmsu", kind = "audio", max_tokens = CARD_MAX_TOKENS, max_tokens_source = CARD_SOURCE),
    "vb_openbookqa": VoiceBenchMCQ(name = "vb_openbookqa", kind = "audio", max_tokens = CARD_MAX_TOKENS, max_tokens_source = CARD_SOURCE),
    "vb_mmsu": VoiceBenchMCQ(name = "vb_mmsu", kind = "audio", max_tokens = CARD_MAX_TOKENS, max_tokens_source = CARD_SOURCE),
    "vb_ifeval": VoiceBenchIFEval(name = "vb_ifeval", kind = "audio", max_tokens = CARD_MAX_TOKENS, max_tokens_source = CARD_SOURCE),
    "belebele": Belebele(name = "belebele", kind = "audio", max_tokens = CARD_MAX_TOKENS, max_tokens_source = CARD_SOURCE),
    "dailyomni": DailyOmni(name = "dailyomni", kind = "av", max_tokens = CARD_MAX_TOKENS, max_tokens_source = CARD_SOURCE),
    "worldsense": WorldSense(name = "worldsense", kind = "av", max_tokens = CARD_MAX_TOKENS, max_tokens_source = CARD_SOURCE),
    # 第三批（计划表 mm_plan_t72_extra.json）
    "ifeval": TextIFEval(name = "ifeval", kind = "text", max_tokens = CARD_MAX_TOKENS, max_tokens_source = CARD_SOURCE),
    "speech_ifeval_cascade": SpeechIFEvalCascade(
        name = "speech_ifeval_cascade",
        kind = "text",
        max_tokens = CARD_MAX_TOKENS,
        max_tokens_source = CARD_SOURCE,
    ),
    "speech_ifeval": SpeechIFEval(name = "speech_ifeval", kind = "audio", max_tokens = CARD_MAX_TOKENS, max_tokens_source = CARD_SOURCE),
    "makesense_ts": MakeSenseTS(name = "makesense_ts", kind = "audio", max_tokens = CARD_MAX_TOKENS, max_tokens_source = CARD_SOURCE),
    "makesense_ts_json": MakeSenseTSJson(
        name = "makesense_ts_json",
        kind = "text",
        max_tokens = CARD_MAX_TOKENS,
        max_tokens_source = CARD_SOURCE,
    ),
    "makesense_ts_audiojson": MakeSenseTSAudioJson(
        name = "makesense_ts_audiojson",
        kind = "audio",
        max_tokens = CARD_MAX_TOKENS,
        max_tokens_source = CARD_SOURCE,
    ),
    "makesense_ts_audiojson_answer": MakeSenseTSAudioJsonAnswer(
        name = "makesense_ts_audiojson_answer",
        kind = "audio",
        max_tokens = CARD_MAX_TOKENS,
        max_tokens_source = CARD_SOURCE,
    ),
}
# 第三批的评测集（第二轮的计划表 mm_plan.json 中没有）
EXTRA_BENCHES = (
    "ifeval", "speech_ifeval_cascade", "speech_ifeval",
    "makesense_ts", "makesense_ts_json", "makesense_ts_audiojson", "makesense_ts_audiojson_answer",
)
# 时间段提问的四种输入（同一份准备结果、同样的提问与打分）
MAKESENSE_BENCHES = ("makesense_ts", "makesense_ts_json", "makesense_ts_audiojson", "makesense_ts_audiojson_answer")
# 评测集名称与准备目录（mm_prepare）的对应：VoiceBench 的三个子集共用一个准备目录，Video-MME 两种模式共用一个，
# Speech-IFEval 的语音输入与级联参照共用一个，时间段提问的四种输入共用一个
PREP_NAME = {
    "mmbench": "mmbench_v11",
    "vb_openbookqa": "voicebench",
    "vb_mmsu": "voicebench",
    "vb_ifeval": "voicebench",
    "speech_ifeval_cascade": "speech_ifeval",
    "makesense_ts_json": "makesense_ts",
    "makesense_ts_audiojson": "makesense_ts",
    "makesense_ts_audiojson_answer": "makesense_ts",
}
# 执行与汇总的顺序：识图四项，语音中较快的几项，Video-MME 与 Belebele，最后音视频两项（每做完一个评测集就能比较）；
# 第三批排在最后（级联参照在语音输入之前，做完语音输入就能算遗忘率）
DEFAULT_ORDER = (
    "mmmu", "mmbench", "ocrbench", "mathvista",
    "mmau", "mmar", "mmsu", "vb_openbookqa", "vb_mmsu", "vb_ifeval",
    "videomme", "belebele",
    "dailyomni", "worldsense",
    "ifeval", "speech_ifeval_cascade", "speech_ifeval",
    "makesense_ts", "makesense_ts_json", "makesense_ts_audiojson", "makesense_ts_audiojson_answer",
)


def sampling_for(kind: str, mode: str) -> str:
    """一类输入在一种模式下的采样设置名（SAMPLING 的键）。"""
    return MODE_SAMPLING[kind][mode]


def variant(name: str, mode: str) -> Bench:
    """评测集在一种模式下的设置：thinking 与 sampling 按模式取，其余与 BENCHES 中的相同（名称不变）。"""
    if mode not in MODES:
        raise ValueError(f"未知的模式：{mode}，可选 {MODES}")
    bench = BENCHES[name]
    return dataclasses.replace(bench, thinking = mode == "think", sampling = sampling_for(kind = bench.kind, mode = mode))


def prep_name(bench: str) -> str:
    return PREP_NAME.get(bench, bench)


def record_of(bench: Bench, request: dict, text: str, raw: str, extra: dict | None = None) -> dict:
    """一条请求的预测记录：判定加上题号、分类与回答原文。"""
    item = request["item"]
    record = {
        "rid": request["rid"],
        "item_id": item["id"],
        "answer": item.get("answer"),
        "meta": item.get("meta", {}),
        "response": raw,
    }
    record.update(bench.score(request = request, text = text))
    record.update(extra or {})
    return record


def dumps(record: dict) -> str:
    return json.dumps(obj = record, ensure_ascii = False, default = str)
