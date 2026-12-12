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

三种输入（提问与打分见 pipeline/eval/mm_bench.py 的 MakeSenseTS）：makesense_ts 为音频加提问；makesense_ts_json 只有文字，
用户回合为片段的词级时间戳（转写文件 tokens 字段的原样，timestamps_json）、一个空行与提问；makesense_ts_tsaudio 为带时间
标签的音频（pipeline/eval/mm_media.py 的 timed_audio_ids）加提问。
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

# 目录名（大写）→ 项目语言代码
LANG_CODES = {"EN": "en", "JA": "ja", "KO": "ko", "ZH": "zh"}
# v2b 训练清单中 MakeSense Emilia 样本 sample_id 的前缀（之后为 <语言>-<uid>）
SAMPLE_PREFIX = "real-makesense_emilia-"
SAMPLE_ID = re.compile(pattern = r'"sample_id"\s*:\s*"real-makesense_emilia-([a-z]+)-([^"]+)"')
DEFAULT_WINDOW = (0.3, 0.6)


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
