"""重新识别模式（RETRANSCRIBE=1）下对主 ASR 识别结果做质量、语言与评测集隔离过滤（在 envs/t03 中运行）。

原始音频没有可靠转写（如 YouTube 有声视频、WorldSpeech 虚拟切分片段）时，select 阶段无法对最终训练目标做文本检查。
本模块在 adopt_asr 替换训练目标之后、交叉 ASR 运行之前执行：

1. 剔除音乐、噪声与字幕水印伪转写（如 [Music]、موسيقى、@@@、Amara.org 等）及退化重复循环；
2. 用 FLEURS 排除清单（exclusion.jsonl）检查识别出的文本，确保零评测句子混入；
3. 用 GlotLID 检查识别出的文本确属目标语言；马来语（ms）额外检查印尼语专属高频词，剔除误标为马来语的印尼语视频。

未通过的样本将 text 与 original 清空并记录 drop_reason，后续 compare 自动判为不通过，不再消耗交叉 ASR 的 GPU 时间。
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from pipeline.text.exclusion import is_excluded, load_exclusion
from pipeline.text.langid import LangIdentifier
from pipeline.text.langs import GLOTLID_LABELS

_NOISE_PATTERNS = re.compile(
    pattern = (
        r"(?:\[\s*(?:music|applause|laughter|silence|noise)\s*\]"
        r"|\(\s*(?:music|applause|laughter)\s*\)"
        r"|♪|♫|@@@|amara\.org|subtitles\s+by|ご視聴ありがとうございました|チャンネル登録)"
    ),
    flags = re.IGNORECASE,
)

# 阿拉伯语/波斯语等纯音乐片段在 Whisper/Cohere 下常见的单字循环
_PURE_MUSIC_WORDS = {
    "music", "applause", "موسيقى", "تصفيق", "موسیقی", "음악", "音楽", "拍手", "音乐",
}

# 马来语（ms）混入印尼语的显著词汇：当 GlotLID 判为 ind_Latn 且命中这些印尼语专属词时剔除
_INDONESIAN_MARKERS = re.compile(
    pattern = (
        r"\b(?:tidak\s+bisa|karena|banget|nggak|enggak|udah|gimana|kayak\s+gitu"
        r"|pemerintah\s+indonesia|republik\s+indonesia|rupiah|jakarta|bapak\s+ibu\s+sekalian)\b"
    ),
    flags = re.IGNORECASE,
)

_CJK_LANGS = {"zh", "ja", "th"}


def is_repetitive_hallucination(text: str, lang: str) -> bool:
    """检测 ASR 在背景音乐或静音上产生的退化重复。"""
    cleaned = " ".join(text.split())
    if not cleaned:
        return True
    lower_words = [w.strip(".,!?;:،؛؟\"'()[]") for w in cleaned.lower().split()]
    lower_words = [w for w in lower_words if w]
    if lower_words and all(w in _PURE_MUSIC_WORDS for w in lower_words):
        return True
    if lang in _CJK_LANGS:
        chars = [c for c in cleaned if not c.isspace()]
        if len(chars) >= 16 and len(set(chars)) / len(chars) < 0.18:
            return True
        # 连续 4 次相同的 2–6 字片段
        if re.search(pattern = r"(.{2,6})\1{3,}", string = cleaned):
            return True
        return False
    if len(lower_words) >= 8 and len(set(lower_words)) / len(lower_words) < 0.25:
        return True
    # 连续 4 个相同的词
    for idx in range(len(lower_words) - 3):
        if len(set(lower_words[idx : idx + 4])) == 1:
            return True
    return False


def check_adopted_text(
    text: str,
    lang: str,
    identifier: LangIdentifier | None,
    exclusion: dict,
    min_lid_prob: float = 0.5,
    extra_labels: set[str] = frozenset(),
) -> str:
    """检查一条采用后的主 ASR 文本；通过返回空字符串，否则返回丢弃原因。"""
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return "empty_hypothesis"
    if _NOISE_PATTERNS.search(string = cleaned):
        return "noise_or_watermark"
    if is_repetitive_hallucination(text = cleaned, lang = lang):
        return "repetitive_hallucination"
    if is_excluded(text = cleaned, lang = lang, exclusion = exclusion):
        return "fleurs_excluded"
    if identifier is not None:
        allowed = set(GLOTLID_LABELS[lang]) | set(extra_labels)
        if lang == "ms":
            allowed.add("ind_Latn")
        if lang == "fil":
            allowed.update({"tgl_Latn", "fil_Latn"})
        label, prob = identifier.predict(text = cleaned)
        # 极短句（< 12 个字符）GlotLID 容易误判，放宽到只拦截高置信度外语
        is_short = len(cleaned) < 12
        if label not in allowed:
            if not is_short or prob >= 0.85:
                return f"lid:{label or 'none'}"
        elif not is_short and prob < min_lid_prob:
            return f"lid_low_prob:{label}"
        if lang == "ms" and label == "ind_Latn" and _INDONESIAN_MARKERS.search(string = cleaned):
            return "ms_indonesian_lexical"
    return ""


def filter_tasks_file(
    out_dir: Path,
    glotlid_path: str | None,
    exclusion_path: str,
    min_lid_prob: float = 0.5,
    extra_labels: list[str] | None = None,
) -> dict:
    """原地过滤 out_dir/tasks.jsonl，返回统计摘要并写出 post_adopt_stats.json。"""
    tasks_path = out_dir / "tasks.jsonl"
    with open(file = tasks_path, mode = "r", encoding = "utf-8") as handle:
        tasks = [json.loads(s = line) for line in handle if line.strip()]

    identifier = LangIdentifier(model_path = glotlid_path) if glotlid_path else None
    exclusion = load_exclusion(path = exclusion_path)
    extra = set(extra_labels or [])
    dropped = Counter()
    kept = 0

    for task in tasks:
        if task.get("post_adopt_dropped"):
            dropped[task["post_adopt_dropped"]] += 1
            continue
        reason = check_adopted_text(
            text = task.get("original") or task.get("text") or "",
            lang = task["lang"],
            identifier = identifier,
            exclusion = exclusion,
            min_lid_prob = min_lid_prob,
            extra_labels = extra,
        )
        if reason:
            task["rejected_hypothesis"] = task.get("original", "")
            task["text"] = ""
            task["original"] = ""
            task["post_adopt_dropped"] = reason
            dropped[reason] += 1
        else:
            kept += 1

    tmp = tasks_path.with_suffix(".jsonl.tmp")
    with open(file = tmp, mode = "w", encoding = "utf-8") as handle:
        for task in tasks:
            handle.write(json.dumps(obj = task, ensure_ascii = False) + "\n")
    tmp.replace(tasks_path)

    stats = {"total": len(tasks), "kept": kept, "dropped": dict(dropped.most_common())}
    (out_dir / "post_adopt_stats.json").write_text(
        data = json.dumps(obj = stats, ensure_ascii = False, indent = 2),
        encoding = "utf-8",
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description = "过滤重新识别模式下的主 ASR 转写")
    parser.add_argument("--out-dir", required = True, type = Path)
    parser.add_argument("--glotlid", default = None, help = "GlotLID model_v3.bin（不给时跳过语言识别）")
    parser.add_argument("--exclusion", required = True, help = "FLEURS exclusion.jsonl")
    parser.add_argument("--min-lid-prob", type = float, default = 0.5)
    parser.add_argument("--extra-labels", nargs = "*", default = [])
    args = parser.parse_args()

    stats = filter_tasks_file(
        out_dir = args.out_dir,
        glotlid_path = args.glotlid,
        exclusion_path = args.exclusion,
        min_lid_prob = args.min_lid_prob,
        extra_labels = args.extra_labels,
    )
    print(json.dumps(obj = stats, ensure_ascii = False))


if __name__ == "__main__":
    main()
