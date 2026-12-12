"""时间段提问（任务 #72 的 makesense_ts）：从 MakeSense 整理的 Emilia 片段中选题、选时间窗口。

数据：MakeSense 项目整理的 Emilia 中英日韩子集，<根目录>/transcription/<EN|JA|KO|ZH>/*.jsonl 每行一个片段（uid、text 与
词级时间戳 tokens：[{word, start, end}]，Qwen3-ASR 重新转写并对齐），音频为 <根目录>/audio/<语言>/<uid>.wav；一部分音频在
另一个同样结构的目录中（pipeline/realspeech/sources.py 的 makesense_emilia 同样按顺序查找这些目录）。

选题：默认只用没有进入训练的片段，即 uid 不在 v2b 训练清单中的（清单中这类样本的 sample_id 为
real-makesense_emilia-<语言>-<uid>，uid 按 pipeline/realspeech/select.py 的 safe_id 写法）。另可每种语言按固定种子抽 N 条
训练中见过的片段（默认 0）。

时间窗口：在一个片段的词中选一段连续的词，从某个词的起点到某个词的终点，窗口长度占片段时长的比例在 [下限, 上限]
（默认 0.3–0.6）之内。优先选不含全部词的窗口（问的这一段与整段转写不同）；没有落在范围内的窗口时（例如只有一两个词的
片段），取比例离范围最近的窗口，记下 in_range = False。同样条件的候选中按「种子-uid」固定随机选一个，结果只由参数决定。

四种输入（提问与打分见 pipeline/eval/mm_bench.py 的 MakeSenseTS）：makesense_ts 为音频加提问；makesense_ts_json 只有文字，
用户回合为片段的词级时间戳（转写文件 tokens 字段的原样，timestamps_json）、一个空行与提问；makesense_ts_audiojson 为音频，
后面接与 makesense_ts_json 相同的文字；makesense_ts_audiojson_answer 与 makesense_ts_audiojson 相同，文字最后再接一个空行与
参考答案（窗口内的文字）。

打分（边界容差规则，用户 2026-12-13 确定，见 judge）：提问中的时间 X、Y 是窗口起止取一位小数，与时间戳有取整误差，所以
离 X、Y 不到容差 τ（0.15 秒）的词找不找得到都可以。回答里要能找到完全落在 (X + τ, Y − τ) 内的词，找不到窗口两侧紧挨的
词，都按原文比较（改写或翻译不算找到）。回答里能找到该段原文、且找不到窗口外紧挨的词即算找到；分析、解释等其他文字不计入
判断。每条回答归为 ok（找到该段）、leak（带出窗口外内容：找到该段，也找到了窗口外紧挨的词）或 miss（没找到该段）。词级
时间戳超出音频长度 0.5 秒以上的片段不计分（excluded）。
"""

from __future__ import annotations

import json
import random
import re
import unicodedata
from pathlib import Path

# 目录名（大写）→ 项目语言代码
LANG_CODES = {"EN": "en", "JA": "ja", "KO": "ko", "ZH": "zh"}
# v2b 训练清单中 MakeSense Emilia 样本 sample_id 的前缀（之后为 <语言>-<uid>）
SAMPLE_PREFIX = "real-makesense_emilia-"
SAMPLE_ID = re.compile(pattern = r'"sample_id"\s*:\s*"real-makesense_emilia-([a-z]+)-([^"]+)"')
DEFAULT_WINDOW = (0.3, 0.6)

# 边界容差规则（用户 2026-12-13 确定）的设置；改动规则时提高 SCORE_RULE_VERSION，mm_local 汇总时会按预测重新打分
SCORE_RULE_VERSION = 1
# 容差 τ（秒）：提问时间取一位小数，离 X、Y 不到 τ 的词算边界词，找不找得到都可以
BOUNDARY_TOLERANCE = 0.15
# 回答里「找到」一段词：半全局对齐的编辑距离 / 这段词的单位数低于它
CONTAIN_THRESHOLD = 0.3
# 窗口每一侧检查离窗口最近的几个词；这些词合起来至少有几个单位（字或词）时才检查这一侧
FORBIDDEN_WORDS = 5
MIN_SIDE_UNITS = 3
# 最后一个词的终点超出音频长度这么多秒以上的片段不计分（时间戳与音频对不上）
OVERFLOW_SECONDS = 0.5
# 按空格分开的词作单位的语言；其余语言（中文、日语、韩语）按字
WORD_UNIT_LANGS = ("en",)
# 写进 summary.json 的规则说明
SCORE_RULE = {
    "name": "boundary",
    "version": SCORE_RULE_VERSION,
    "tau": BOUNDARY_TOLERANCE,
    "contain_threshold": CONTAIN_THRESHOLD,
    "forbidden_words": FORBIDDEN_WORDS,
    "min_side_units": MIN_SIDE_UNITS,
    "overflow_seconds": OVERFLOW_SECONDS,
}


def safe_id(text: str) -> str:
    """与 pipeline/realspeech/select.py 的 safe_id 相同（sample_id 中的 uid 写法）。"""
    return re.sub(pattern = r"[^A-Za-z0-9_.-]", repl = "_", string = text)


def read_transcriptions(root: Path, code: str) -> dict:
    """一种语言的转写：{uid: 行}（行含 uid、text、tokens）。"""
    rows = {}
    for path in sorted((Path(root) / "transcription" / code).glob(pattern = "*.jsonl")):
        with open(file = path, encoding = "utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(s = line)
                    rows[row["uid"]] = row
    return rows


def find_audio(uid: str, code: str, roots: list) -> Path | None:
    """按顺序在各根目录的 audio/<语言>/ 中找 <uid>.wav。"""
    for root in roots:
        path = Path(root) / "audio" / code / f"{uid}.wav"
        if path.exists():
            return path
    return None


def trained_uids(manifest: Path) -> dict:
    """训练清单中 MakeSense Emilia 样本的 {语言代码: {safe_id(uid)}}（逐行扫描，只解析带 makesense_emilia 的行）。"""
    seen = {}
    with open(file = manifest, mode = "rb") as handle:
        for line in handle:
            if b"makesense_emilia" not in line:
                continue
            match = SAMPLE_ID.search(string = line.decode("utf-8"))
            if match is not None:
                seen.setdefault(match.group(1), set()).add(match.group(2))
    return seen


def split_clips(uids, trained: set, seen_per_lang: int, seed: int, lang: str) -> list:
    """[(uid, 是否训练中见过)]：没有进入训练的全部片段，加上按 (种子, 语言) 固定抽的 seen_per_lang 个见过的片段。"""
    ordered = sorted(uids)
    held_out = [uid for uid in ordered if safe_id(text = uid) not in trained]
    picked = [(uid, False) for uid in held_out]
    if seen_per_lang > 0:
        seen = [uid for uid in ordered if safe_id(text = uid) in trained]
        rng = random.Random(x = f"{seed}-{lang}-seen")
        picked += [(uid, True) for uid in sorted(rng.sample(population = seen, k = min(seen_per_lang, len(seen))))]
    return picked


def timestamps_json(tokens: list) -> str:
    """词级时间戳写成提示中的 JSON 数组：转写文件 tokens 字段的原样（[{"word", "start", "end"}, …]，键的顺序与数值不变），
    json.dumps 的默认分隔符（", "、": "），不转义非 ASCII 字符（与转写文件的写法相同）。"""
    return json.dumps(obj = tokens, ensure_ascii = False)


def join_words(words: list, lang: str) -> str:
    """一段词连成文字：中文、日语直接相接，其余语言以空格分隔（韩语按字符计错误率，空格不影响）。"""
    return ("" if lang in ("zh", "ja") else " ").join(words)


def distance(coverage: float, low: float, high: float) -> float:
    """窗口比例离 [low, high] 的距离（在范围内为 0）。"""
    if low <= coverage <= high:
        return 0.0
    return min(abs(coverage - low), abs(coverage - high))


def pick_window(tokens: list, duration: float, low: float, high: float, key: str) -> dict:
    """在词级时间戳中选一段连续的词作为提问的时间窗口（规则见模块说明）。返回 first、last（词的序号，含两端）、start、end
    （秒）、coverage（窗口长度 / 片段时长）、in_range（coverage 在 [low, high] 内）与 proper（不含全部词）。"""
    if duration <= 0:
        raise ValueError(f"{key}：片段时长 {duration} 不是正数")
    count = len(tokens)
    spans = []
    for first in range(count):
        start = float(tokens[first]["start"])
        for last in range(first, count):
            end = float(tokens[last]["end"])
            if end > start:
                spans.append((first, last, (end - start) / duration))
    if not spans:
        raise ValueError(f"{key}：词级时间戳中没有长度为正的窗口")

    def proper(span):
        return span[0] > 0 or span[1] < count - 1

    inside = [span for span in spans if distance(coverage = span[2], low = low, high = high) == 0.0]
    pool = [span for span in inside if proper(span = span)] or inside
    if not pool:
        best = min(distance(coverage = span[2], low = low, high = high) for span in spans)
        pool = [span for span in spans if distance(coverage = span[2], low = low, high = high) == best]
    first, last, coverage = pool[random.Random(x = key).randrange(len(pool))]
    return {
        "first": first,
        "last": last,
        "start": float(tokens[first]["start"]),
        "end": float(tokens[last]["end"]),
        "coverage": round(number = coverage, ndigits = 4),
        "in_range": bool(inside),
        "proper": proper(span = (first, last, coverage)),
    }


def parse_window(text: str) -> tuple:
    """命令行的窗口比例 "下限,上限" → (下限, 上限)。"""
    parts = [float(value) for value in str(text).split(",")]
    if len(parts) != 2 or not 0 < parts[0] <= parts[1] <= 1:
        raise ValueError(f"窗口比例应为 0 < 下限 ≤ 上限 ≤ 1 的 \"下限,上限\"，现在为 {text}")
    return parts[0], parts[1]


def interleave(groups: list) -> list:
    """几组列表轮流取（每组按原顺序），让前几条覆盖各组（冒烟测试的 --limit 也能覆盖各语言、各部分）。"""
    out = []
    for index in range(max((len(group) for group in groups), default = 0)):
        out.extend(group[index] for group in groups if index < len(group))
    return out


def units(text: str, lang: str) -> list:
    """比较用的单位：NFKC 规范化、转小写，标点、符号与数字（Unicode 类别 P*、S*、N*）换成空格；英语按空白分成词，其余语言
    （中文、日语、韩语）取去掉空白后的每个字。"""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = "".join(" " if unicodedata.category(char)[0] in "PSN" else char for char in text)
    if lang in WORD_UNIT_LANGS:
        return text.split()
    return [char for char in text if not char.isspace()]


def semiglobal_distance(reference: list, hypothesis: list) -> int:
    """reference 整段与 hypothesis 中任意一段（可以为空）对齐的最小编辑距离（替换、插入、删除一个单位各算 1）。

    逐行动态规划：第 0 行全为 0（回答中任意位置都可以开始），结果取最后一行的最小值（任意位置都可以结束）。每一行用 numpy
    一次算完：先算来自上一行的替换与删除，同一行内的插入用累计最小值补上（cur[j] = j + min_{k ≤ j}(cur[k] − k)），与逐格
    计算的结果相同，回答很长时也快。"""
    import numpy

    if not reference:
        return 0
    codes = {}
    hyp = numpy.array(object = [codes.setdefault(unit, len(codes)) for unit in hypothesis], dtype = numpy.int64)
    offsets = numpy.arange(len(hypothesis) + 1, dtype = numpy.int64)
    previous = numpy.zeros(shape = len(hypothesis) + 1, dtype = numpy.int64)
    for row, unit in enumerate(reference, start = 1):
        current = numpy.empty_like(prototype = previous)
        current[0] = row
        current[1:] = numpy.minimum(previous[1:] + 1, previous[:-1] + (hyp != codes.get(unit, -1)))
        previous = numpy.minimum.accumulate(current - offsets) + offsets
    return int(previous.min())


def contains(reference: list, hypothesis: list, threshold: float = CONTAIN_THRESHOLD) -> bool:
    """回答（单位列表）里是否找到了 reference 这段词：半全局对齐的编辑距离 / reference 的单位数低于 threshold。reference
    为空时算找到。"""
    if not reference:
        return True
    return semiglobal_distance(reference = reference, hypothesis = hypothesis) / len(reference) < threshold


def select_words(q: dict, tau: float = BOUNDARY_TOLERANCE, side_words: int = FORBIDDEN_WORDS) -> dict:
    """按提问时间把片段的词分组，返回词的序号（tokens 中的位置）。X、Y 为提问中显示的时间（窗口起止取一位小数）。

    - required：该段中必须找到的词，时间区间完全落在 (X + τ, Y − τ) 内（start > X + τ 且 end < Y − τ）；没有这样的词时取
      窗口的全部词（first 到 last），required_fallback 为 True；
    - boundary：边界词，时间区间与 [X − τ, X + τ] 或 [Y − τ, Y + τ] 相交（找不找得到都可以，不检查）；
    - before、after：窗口外紧挨的词（回答里不能找到），窗口两侧完全在 [X − τ, Y + τ] 之外、又不是边界词的词中离窗口最近的
      各 side_words 个（before 为 end < X − τ 的最后几个，after 为 start > Y + τ 的最前几个）。"""
    tokens = q["tokens"]
    x = round(number = float(q["start"]), ndigits = 1)
    y = round(number = float(q["end"]), ndigits = 1)

    def near(token, center):
        return float(token["start"]) <= center + tau and float(token["end"]) >= center - tau

    boundary = [index for index, token in enumerate(tokens) if near(token = token, center = x) or near(token = token, center = y)]
    required = [index for index, token in enumerate(tokens) if float(token["start"]) > x + tau and float(token["end"]) < y - tau]
    fallback = not required
    if fallback:
        required = list(range(int(q["first"]), int(q["last"]) + 1))
    before = [index for index, token in enumerate(tokens) if float(token["end"]) < x - tau and index not in boundary]
    after = [index for index, token in enumerate(tokens) if float(token["start"]) > y + tau and index not in boundary]
    return {
        "x": x,
        "y": y,
        "required": required,
        "required_fallback": fallback,
        "boundary": boundary,
        "before": before[max(len(before) - side_words, 0):] if side_words > 0 else [],
        "after": after[:max(side_words, 0)],
    }


def judge(q: dict, lang: str, hypothesis: str, tau: float = BOUNDARY_TOLERANCE) -> dict:
    """一条回答按边界容差规则的判定（q 为准备的题目，含词级时间戳 tokens）。outcome：

    - miss（没找到该段）：回答为空，或回答里找不到必须找到的词；
    - leak（带出窗口外内容）：找到了必须找到的词，也找到了某一侧窗口外紧挨的词（leak_side 记下是哪一侧）；
    - ok（找到该段）：其余。

    回答里能找到该段原文、且找不到窗口外紧挨的词即算找到；分析、解释等其他文字不计入判断。

    一侧窗口外紧挨的词合起来不到 MIN_SIDE_UNITS 个单位时不检查这一侧；checked_sides 为检查了的一侧。都按原文比较，
    改写或翻译不算找到。"""
    words = select_words(q = q, tau = tau)
    tokens = q["tokens"]

    def units_of(indices):
        return units(text = " ".join(str(tokens[index]["word"]) for index in indices), lang = lang)

    sides = {side: units_of(indices = words[side]) for side in ("before", "after")}
    checked = [side for side in ("before", "after") if len(sides[side]) >= MIN_SIDE_UNITS]
    result = {"outcome": "miss", "leak_side": None, "checked_sides": checked, "required_fallback": words["required_fallback"]}
    if not "".join(str(hypothesis or "").split()):
        return result
    answer = units(text = hypothesis, lang = lang)
    if not contains(reference = units_of(indices = words["required"]), hypothesis = answer):
        return result
    for side in checked:
        if contains(reference = sides[side], hypothesis = answer):
            return {**result, "outcome": "leak", "leak_side": side}
    return {**result, "outcome": "ok"}


def overflows(q: dict, duration: float) -> bool:
    """词级时间戳与音频对不上：最后一个词的终点超出音频时长 OVERFLOW_SECONDS 秒以上（这样的片段不计分）。"""
    return float(q["tokens"][-1]["end"]) > float(duration) + OVERFLOW_SECONDS
