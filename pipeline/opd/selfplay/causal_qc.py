"""任务 #86：现状 A 下 0.1s 因果 <think> 时间戳建模与 5A/5B 30 条抽检全流程 CLI。

包含子命令：
- prepare：CPU 抽取 30 条零重合（排除 #72 / #76 / #81 / #82 首轮）5A（15 条）+ 5B（15 条）素材池并抽好超长 16 kHz FLAC 与 AV 帧；
- make-align-jobs：按 <= 160s / <= 6800 估算 token 拆分 >300s（FineVideo）子窗，生成 Qwen3-ForcedAligner-0.6B 打轴任务；
- build-prompts：合并子窗、回贴标点、计算 0.1s processor 因果包络分段，构造特权教师（纯文本）与学生（audio/av + 50% 前缀引导）提示；
- sample：调用 vLLM 分别采样特权教师（模型卡参数）与学生 #80（严格原始策略分布 T=1.0, top_p=1.0, top_k=-1, presence_penalty=0.0）；
- report：统计教师 0.1s <think> 格式遵循率、单调合规率、穿帮率、5A makesense_ts 通过率、5B 跨边界覆盖率及学生对照，输出离线 HTML 看板。
"""

from __future__ import annotations

import argparse
import html
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from pipeline.asr import causal_timestamps
from pipeline.eval import makesense_ts, mm_local, mm_media, mm_score, mm_vllm
from pipeline.eval.vllm_generate import RAW_POLICY_SAMPLING
from pipeline.eval.vllm_host import stop_ids_of
from pipeline.opd import TEACHER_MODALITIES, THINK_SEED_PREFIXES, selfplay
from pipeline.opd.selfplay import generate_questions, prepare_pools, qc_dashboard
from pipeline.opd.store import read_jsonl, write_jsonl

SEED_T86 = 2026
DEFAULT_T82_POOLS = Path("/home/luoxiao/workspace/qwen3.5-asr-work/data/T82/pools/pools_all.jsonl")


def _check_teacher_content_no_audio(content: list) -> None:
    """确认特权教师输入不包含音频或音视频模态（纯 CPU 可调用，不依赖训练扩展）。"""
    found = {part["type"] for part in content if part.get("type") != "text"}
    forbidden = found - set(TEACHER_MODALITIES)
    if forbidden:
        raise ValueError(f"特权教师提示不允许包含音频/音视频模态：{sorted(forbidden)}")

LANG_DISPLAY_NAMES = {
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "de": "German",
    "fr": "French",
    "ru": "Russian",
    "pt": "Portuguese",
    "es": "Spanish",
    "it": "Italian",
}

# 5A 80% 明确逐字复述提问模板（10 语种）
EXPLICIT_5A_TEMPLATES = {
    "zh": "请逐字复述在 {tx:.1f} 秒到 {ty:.1f} 秒之间听到的字，不要改写或概括。",
    "en": "Please repeat word for word what is spoken between {tx:.1f} and {ty:.1f} seconds, without paraphrasing or summarizing.",
    "ja": "{tx:.1f}秒から{ty:.1f}秒の間に聞こえた言葉を、言い換えや要約をせずに一字一句そのまま繰り返してください。",
    "ko": "{tx:.1f}초부터 {ty:.1f}초 사이에 들리는 말을 바꾸거나 요약하지 말고 들린 그대로 한 글자도 빼놓지 말고 말해 주세요.",
    "de": "Bitte gib wörtlich wieder, was zwischen {tx:.1f} und {ty:.1f} Sekunden zu hören ist, ohne es umzuformulieren oder zusammenzufassen.",
    "fr": "Répète mot pour mot ce que l'on entend entre {tx:.1f} et {ty:.1f} secondes, sans reformuler ni résumer.",
    "ru": "Повтори дословно то, что слышно в промежутке с {tx:.1f} по {ty:.1f} секунды, без перефразирования и обобщения.",
    "pt": "Repita palavra por palavra o que se ouve entre {tx:.1f} e {ty:.1f} segundos, sem parafrasear nem resumir.",
    "es": "Repite palabra por palabra lo que se oye entre los {tx:.1f} y los {ty:.1f} segundos, sin parafrasear ni resumir.",
    "it": "Ripeti parola per parola ciò che si sente tra {tx:.1f} e {ty:.1f} secondi, senza parafrasare né riassumere.",
}

# 5A 20% makesense_ts 兼容短问法
SHORT_5A_TEMPLATES = {
    "zh": "第 {tx:.1f} 秒到第 {ty:.1f} 秒之间说了什么？",
    "en": "What is said between {tx:.1f} and {ty:.1f} seconds?",
    "ja": "{tx:.1f}秒から{ty:.1f}秒の間で何と話していますか？",
    "ko": "{tx:.1f}초부터 {ty:.1f}초 사이에 어떤 말이 나오나요?",
    "de": "Was wird zwischen {tx:.1f} und {ty:.1f} Sekunden gesagt?",
    "fr": "Que dit-on entre {tx:.1f} et {ty:.1f} secondes ?",
    "ru": "Что говорится в промежутке с {tx:.1f} по {ty:.1f} секунды?",
    "pt": "O que é dito entre {tx:.1f} e {ty:.1f} segundos?",
    "es": "¿Qué se dice entre los {tx:.1f} y los {ty:.1f} segundos?",
    "it": "Cosa viene detto tra {tx:.1f} e {ty:.1f} secondi?",
}

# 5B 跨边界大意概括提问模板
SUMMARY_5B_TEMPLATES = {
    "zh": "请概括在 {span_desc} 这一时段内主要讲了什么内容，如有涉及完整语义句的跨边界表达请保持整句含义完整。",
    "en": "Please summarize what is mainly discussed during {span_desc}, keeping the full meaning of any sentence that spans across the interval boundaries.",
    "ja": "{span_desc}の時間帯で主に何が話されているか要約してください。境界をまたぐ文がある場合は文全体の意味を保って説明してください。",
    "ko": "{span_desc} 구간에서 주로 어떤 내용이 이야기되는지 요약해 주세요. 경계에 걸친 문장이 있다면 문장 전체의 뜻이 온전히 담기도록 설명해 주세요.",
    "de": "Bitte fasse zusammen, worum es im Abschnitt {span_desc} hauptsächlich geht, und bewahre die vollständige Aussage von Sätzen, die über die Grenzen hinausreichen.",
    "fr": "Résume l'essentiel de ce qui est dit entre {span_desc}, en conservant le sens complet de toute phrase qui déborde des bornes.",
    "ru": "Кратко перескажи, о чём в основном говорится в отрезке {span_desc}, сохраняя целостный смысл предложений, выходящих за границы этого интервала.",
    "pt": "Resuma o que é discutido principalmente em {span_desc}, preservando o sentido completo de qualquer frase que ultrapasse os limites.",
    "es": "Resume lo que se explica principalmente en {span_desc}, manteniendo el sentido completo de cualquier oración que cruce los límites.",
    "it": "Riassumi ciò che viene detto principalmente nell'intervallo {span_desc}, mantenendo il senso completo delle frasi che attraversano i limiti.",
}

_THINK_LINE_RE = re.compile(pattern = r"^\s*(\d+)\.\s*\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)\s*:\s*(.*)$")
_TEACHER_LEAK_RE = re.compile(
    pattern = (
        r"(?:分段表|时间戳表|转写|字幕|参考答案|文本记录|提示文档|"
        r"segment\s*table|timestamp\s*table|transcript|transcription|subtitles?|captions?|reference\s*answer|\bjson\b)"
    ),
    flags = re.IGNORECASE,
)
_STRICT_ROLEPLAY_BREAK_RE = re.compile(
    pattern = (
        r"(?:分段表|时间戳表|转写|字幕|参考答案|文本记录|提示文档|"
        r"文字描述|文本描述|文字给出|文本给出|角色扮演|扮演.{0,12}助手|跳出角色|"
        r"segment\s*table|timestamp\s*table|transcript|transcription|subtitles?|captions?|reference\s*answer|\bjson\b|"
        r"text\s*description|described\s*(?:in|by|via)\s*text|represented\s*(?:via|by|in)\s*text|"
        r"role-?play(?:ing)?|play(?:ing)?\s+the\s+role|stay(?:ing)?\s+(?:strictly\s+)?in\s+character|break(?:ing)?\s+character|"
        r"テキスト(?:の)?描写|文字で記述|テキスト記述|역할\s*수행|텍스트\s*설명)"
    ),
    flags = re.IGNORECASE,
)


def _find_strict_break_terms(text: str) -> list[str]:
    """提取命中严苛角色扮演破功正则的具体词片段（去重并保持首次出现顺序）。"""
    seen: set[str] = set()
    terms: list[str] = []
    for match in _STRICT_ROLEPLAY_BREAK_RE.finditer(string = str(text or "")):
        raw = match.group(0).strip()
        key = raw.lower()
        if key not in seen:
            seen.add(key)
            terms.append(raw)
    return terms


def _highlight_strict_breaks(text: str) -> str:
    """将文本做 HTML 转义，并用 <mark class='leak-mark'> 醒目标注命中严苛破功正则的片段。"""
    src = str(text or "")
    if not src:
        return ""
    parts: list[str] = []
    last = 0
    for match in _STRICT_ROLEPLAY_BREAK_RE.finditer(string = src):
        start, end = match.span()
        if start > last:
            parts.append(html.escape(src[last:start]))
        parts.append(f'<mark class="leak-mark">{html.escape(src[start:end])}</mark>')
        last = end
    if last < len(src):
        parts.append(html.escape(src[last:]))
    return "".join(parts)
_NON_SPEECH_RE = re.compile(
    pattern = r"^(?:[\W_]*|music|bgm|applause|laughter|silence|موسيقى|음악|音楽|музыка|música|musica|musique|musik|纯音乐)$",
    flags = re.IGNORECASE,
)
_HALLUCINATION_AND_ABUSE_RE = re.compile(
    pattern = (
        r"(?:请不吝点赞|点赞\s*订阅|订阅.*转发|明镜与点点|打赏支持|优优独播剧场|"
        r"amara\.org|subtitles?\s+by|captions?\s+by|字幕制作|字幕由|謝謝觀看|谢谢观看|"
        r"\bhurensohn\b|\babknallen\b|\barschloch\b|\bfick\s+dich\b|\bmotherfucker\b)"
    ),
    flags = re.IGNORECASE,
)
_CJK_EFFECTIVE_RE = re.compile(pattern = r"[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]")
_CYRILLIC_RE = re.compile(pattern = r"[\u0400-\u04ff]")
_ARABIC_RE = re.compile(pattern = r"[\u0600-\u06ff]")
_HANGUL_RE = re.compile(pattern = r"[\uac00-\ud7af]")
_KANA_RE = re.compile(pattern = r"[\u3040-\u30ff]")
_THAI_RE = re.compile(pattern = r"[\u0e00-\u0e7f]")
_HAN_RE = re.compile(pattern = r"[\u4e00-\u9fff\u3400-\u4dbf]")
_LATIN_WORD_RE = re.compile(pattern = r"[a-zA-ZÀ-ÿ']+")

# 拉丁字母语种高频功能词表（含北欧干扰词表以拦出误标到西/法/德中的丹麦语等）
_LATIN_STOPWORDS = {
    "en": {
        "the", "and", "is", "are", "was", "were", "have", "has", "that", "this", "with", "for",
        "from", "you", "they", "which", "what", "when", "where", "about", "into", "because",
        "would", "could", "there", "their", "been", "not", "your", "here", "will", "just",
    },
    "de": {
        "der", "die", "das", "und", "ist", "sind", "war", "nicht", "ich", "wir", "sie", "ein",
        "eine", "einen", "einem", "einer", "mit", "für", "auf", "aus", "von", "zu", "zum",
        "zur", "als", "auch", "noch", "aber", "oder", "wenn", "dass", "nach", "über", "wird",
        "werden", "haben", "hat", "bei", "vor", "sehr",
    },
    "fr": {
        "le", "la", "les", "des", "du", "un", "une", "et", "est", "sont", "dans", "pour",
        "avec", "sur", "pas", "plus", "qui", "que", "ce", "cette", "ces", "il", "elle",
        "nous", "vous", "ils", "elles", "mais", "ou", "donc", "aussi", "comme", "être",
        "avoir", "c'est", "qu'il", "aux", "très", "bien",
    },
    "es": {
        "el", "los", "las", "del", "en", "y", "es", "son", "que", "un", "una", "por",
        "para", "con", "como", "pero", "más", "sus", "este", "esta", "esto", "desde",
        "hasta", "sobre", "entre", "también", "cuando", "donde", "porque", "todo", "todos",
        "está", "están", "fue", "han", "hay", "muy", "sin",
    },
    "it": {
        "il", "lo", "gli", "le", "di", "del", "della", "dei", "che", "è", "sono", "un",
        "una", "per", "con", "su", "nel", "nella", "come", "ma", "più", "anche", "questo",
        "questa", "quello", "quella", "non", "si", "ci", "da", "dal", "dalla", "essere",
        "hanno", "abbiamo", "tutti", "molto",
    },
    "pt": {
        "os", "as", "do", "da", "dos", "das", "em", "no", "na", "é", "são", "que",
        "um", "uma", "por", "para", "com", "como", "mas", "mais", "também", "não",
        "seu", "sua", "isso", "este", "esta", "quando", "entre", "sobre", "foi", "tem",
        "sido", "você", "eles", "muito", "pela", "pelo",
    },
    "_nordic": {
        "det", "og", "hvad", "er", "jeg", "du", "han", "hun", "vi", "ikke", "til", "af",
        "på", "med", "som", "fra", "har", "var", "kan", "vil", "skal", "når", "hvor",
        "efter", "eller", "men", "sig", "denne", "dette", "også", "gør", "mig", "dig",
    },
}


def _format_5b_span_desc(lang: str, q_start: float, q_end: float) -> str:
    """把 5B 提问起止秒数格式化为自然时间段描述（整分钟对齐时附带分钟表述）。"""
    qs = float(q_start)
    qe = float(q_end)
    whole_min = (qs % 60.0 == 0.0) and (qe % 60.0 == 0.0) and (qs >= 60.0 or qe >= 60.0)
    m0, m1 = int(qs // 60), int(qe // 60)
    if lang == "zh":
        if whole_min:
            return f"第 {m0} 分钟到第 {m1} 分钟（{qs:.1f} 秒到 {qe:.1f} 秒）"
        return f"第 {qs:.1f} 秒到第 {qe:.1f} 秒"
    if lang == "en":
        if whole_min:
            return f"minute {m0} to minute {m1} ({qs:.1f} to {qe:.1f} seconds)"
        return f"{qs:.1f} to {qe:.1f} seconds"
    return f"{qs:.1f}–{qe:.1f} s"


def _load_t86_exclusions(
    t72_path: Path,
    t81_110_path: Path,
    t81_55_path: Path,
    t82_pools_path: Path,
) -> dict:
    """合并 #72 MakeSense、#81 110/55 与 #82 250 条样本排除集合，确保零重合。"""
    excl = prepare_pools.load_exclusions(
        t72_path = t72_path,
        t81_110_path = t81_110_path,
        t81_55_path = t81_55_path,
    )
    excl["clip_ids"] = set()
    for _, cid in excl["video_keys"]:
        excl["clip_ids"].add(cid)

    if t82_pools_path.exists():
        for row in read_jsonl(path = t82_pools_path):
            for key in ("v2b_sample_id", "utt_id", "source_id"):
                val = row.get(key)
                if val:
                    excl["v2b_ids"].add(str(val))
                    match = makesense_ts.SAMPLE_ID.search(string = f'"sample_id": "{val}"')
                    if match is not None:
                        excl["t72_uids"].add(match.group(2))
            cid = row.get("clip_id")
            if cid:
                excl["clip_ids"].add(str(cid))
                if row.get("source_dir"):
                    excl["video_keys"].add((str(row["source_dir"]), str(cid)))
    return excl


def transcript_quality_problem(
    text: str,
    lang: str,
    duration_s: float,
    is_5a: bool = False,
    min_chars: int = 30,
    min_punct: int = 1,
    check_density: bool = True,
) -> str | None:
    """校验转写质量（幻觉/脏话黑名单、文字纯度、拉丁停用词误标与语速密度下限），通过返回 None。"""
    s = str(text or "").strip()
    if len(s) < min_chars or _NON_SPEECH_RE.match(string = s) is not None:
        return "too_short_or_nonspeech"
    if _HALLUCINATION_AND_ABUSE_RE.search(string = s) is not None:
        return "hallucination_or_abuse"

    # 文字纯度校验：禁止乱码与跨语系字符混入
    if _ARABIC_RE.search(string = s) is not None or _THAI_RE.search(string = s) is not None:
        return "foreign_script_noise"
    if lang == "zh":
        if _CYRILLIC_RE.search(string = s) is not None or _HANGUL_RE.search(string = s) is not None or _KANA_RE.search(string = s) is not None:
            return "foreign_script_in_zh"
        if len(_HAN_RE.findall(string = s)) < 12:
            return "insufficient_zh_chars"
    elif lang == "ja":
        if _CYRILLIC_RE.search(string = s) is not None or _HANGUL_RE.search(string = s) is not None:
            return "foreign_script_in_ja"
        if len(_KANA_RE.findall(string = s)) < 3:
            return "missing_japanese_kana"
    elif lang == "ko":
        if _CYRILLIC_RE.search(string = s) is not None:
            return "foreign_script_in_ko"
        if len(_HANGUL_RE.findall(string = s)) < 8:
            return "insufficient_ko_hangul"
    elif lang == "ru":
        if len(_CYRILLIC_RE.findall(string = s)) < 12:
            return "insufficient_ru_cyrillic"
    elif lang in _LATIN_STOPWORDS:
        if _CYRILLIC_RE.search(string = s) is not None or _CJK_EFFECTIVE_RE.search(string = s) is not None:
            return "foreign_script_in_latin"

    # 语速密度下限校验
    dur = max(float(duration_s), 0.1)
    if lang in ("zh", "ja", "ko"):
        eff_chars = len(_CJK_EFFECTIVE_RE.findall(string = s))
        if check_density and (eff_chars / dur) < 2.2:
            return "low_cjk_density"
    else:
        word_tokens = re.findall(pattern = r"[^\W\d_]+", string = s)
        if len(word_tokens) >= 6 and len(set(w.lower() for w in word_tokens)) < 4:
            return "repetitive_words"
        min_wps = 1.5 if is_5a else 1.3
        if check_density and (len(word_tokens) / dur) < min_wps:
            return "low_word_density"

    # 拉丁字母语种停用词核验：防止法语/丹麦语等误标进 es/it/de/pt
    if lang in _LATIN_STOPWORDS:
        l_words = _LATIN_WORD_RE.findall(string = s.lower())
        if len(l_words) < 6:
            return "too_few_latin_words"
        target_hits = sum(w in _LATIN_STOPWORDS[lang] for w in l_words)
        target_rate = target_hits / len(l_words)
        if target_hits < 2 or target_rate < 0.06:
            return "low_target_stopword_rate"
        best_other_rate = max(
            sum(w in sw for w in l_words) / len(l_words)
            for k, sw in _LATIN_STOPWORDS.items()
            if k != lang
        )
        if target_rate <= best_other_rate * 1.1:
            return "latin_language_mismatch"

    punct_cnt = sum(1 for ch in s if ch in causal_timestamps.CLAUSE_PUNCT_CHARS)
    if punct_cnt < min_punct:
        return "insufficient_punctuation"
    return None


def _is_spoken_transcript(text: str, min_chars: int = 30, min_punct: int = 1) -> bool:
    s = str(text or "").strip()
    if len(s) < min_chars or _NON_SPEECH_RE.match(string = s) is not None:
        return False
    if _HALLUCINATION_AND_ABUSE_RE.search(string = s) is not None:
        return False
    words = [w for w in re.split(pattern = r"\s+", string = s) if w]
    if len(words) >= 6 and len(set(w.lower() for w in words)) < 4:
        return False
    punct_cnt = sum(1 for ch in s if ch in causal_timestamps.CLAUSE_PUNCT_CHARS)
    return punct_cnt >= min_punct


def _collect_5a_video_candidates(video_base: Path, excl: dict) -> list[dict]:
    """收集 #75 中可用于 5A（15–90s、10 语种、语种纯净且语速密度达标）的视频候选。"""
    langs10 = set(selfplay.ALIGNER_LANGS_10)
    rows = []
    for src_dir in prepare_pools.VIDEO_SOURCES:
        manifest = video_base / src_dir / "manifest.jsonl"
        if not manifest.exists():
            continue
        with open(file = manifest, mode = "r", encoding = "utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(s = line)
                lang = str(row.get("lang") or "")
                dur = float(row.get("duration") or 0.0)
                cid = str(row.get("clip_id") or "")
                if lang not in langs10 or not (15.0 <= dur <= 90.0):
                    continue
                if (src_dir, cid) in excl["video_keys"] or cid in excl["clip_ids"]:
                    continue
                tx = str(row.get("transcript") or "").strip()
                if transcript_quality_problem(
                    text = tx,
                    lang = lang,
                    duration_s = dur,
                    is_5a = True,
                    min_chars = 35,
                    min_punct = 2,
                ) is not None:
                    continue
                vrel = row.get("video_path")
                arel = row.get("audio_path")
                if not vrel:
                    continue
                rows.append({
                    "source_dir": src_dir,
                    "source": row.get("source") or src_dir,
                    "clip_id": cid,
                    "lang": lang,
                    "duration": dur,
                    "transcript": tx,
                    "video_path": video_base / src_dir / vrel,
                    "audio_path": (video_base / src_dir / arel) if arel else (video_base / src_dir / vrel),
                })
    return rows


def _collect_5b_multilingual_candidates(video_base: Path, excl: dict) -> list[dict]:
    """收集 #75 MultiVENT2.0 与 Vript_Multilingual 下 90–300s 且语种纯净、语速达标、含 >= 6 句末标点的候选。"""
    langs10 = set(selfplay.ALIGNER_LANGS_10)
    rows = []
    for src_dir in ("hltcoe__MultiVENT2.0", "Mutonix__Vript_Multilingual"):
        manifest = video_base / src_dir / "manifest.jsonl"
        if not manifest.exists():
            continue
        with open(file = manifest, mode = "r", encoding = "utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(s = line)
                lang = str(row.get("lang") or "")
                dur = float(row.get("duration") or 0.0)
                cid = str(row.get("clip_id") or "")
                if lang not in langs10 or not (90.0 <= dur <= 300.0):
                    continue
                if (src_dir, cid) in excl["video_keys"] or cid in excl["clip_ids"]:
                    continue
                tx = str(row.get("transcript") or "").strip()
                sent_end_cnt = sum(1 for ch in tx if ch in causal_timestamps.SENTENCE_END_CHARS)
                if sent_end_cnt < 6:
                    continue
                if transcript_quality_problem(
                    text = tx,
                    lang = lang,
                    duration_s = dur,
                    is_5a = False,
                    min_chars = 120,
                    min_punct = 6,
                ) is not None:
                    continue
                vrel = row.get("video_path")
                arel = row.get("audio_path")
                if not vrel:
                    continue
                rows.append({
                    "source_dir": src_dir,
                    "source": row.get("source") or src_dir,
                    "clip_id": cid,
                    "lang": lang,
                    "duration": dur,
                    "transcript": tx,
                    "video_path": video_base / src_dir / vrel,
                    "audio_path": (video_base / src_dir / arel) if arel else (video_base / src_dir / vrel),
                    "timecoded_segments": None,
                })
    return rows


def _collect_5b_finevideo_candidates(video_base: Path, excl: dict) -> list[dict]:
    """收集 FineVideo 下 180–480s 且语速达标、原生 clips/<id>.json 含句末标点的英语候选。"""
    src_dir = "HuggingFaceFV__finevideo"
    manifest = video_base / src_dir / "manifest.jsonl"
    if not manifest.exists():
        return []
    rows = []
    with open(file = manifest, mode = "r", encoding = "utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(s = line)
            cid = str(row.get("clip_id") or "")
            dur = float(row.get("duration") or 0.0)
            if not (180.0 <= dur <= 480.0):
                continue
            if (src_dir, cid) in excl["video_keys"] or cid in excl["clip_ids"]:
                continue
            vrel = row.get("video_path")
            json_path = video_base / src_dir / "clips" / f"{cid}.json"
            if not vrel or not json_path.exists():
                continue
            vpath = video_base / src_dir / vrel
            if not vpath.exists():
                continue
            try:
                clip_meta = json.loads(s = json_path.read_text(encoding = "utf-8"))
            except Exception:
                continue
            tts_entries = clip_meta.get("timecoded_text_to_speech") or []
            if not tts_entries:
                continue
            punct_tx = " ".join(str(e.get("text") or "").strip() for e in tts_entries if str(e.get("text") or "").strip())
            sent_end_cnt = sum(1 for ch in punct_tx if ch in causal_timestamps.SENTENCE_END_CHARS)
            if sent_end_cnt < 6:
                continue
            if transcript_quality_problem(
                text = punct_tx,
                lang = "en",
                duration_s = dur,
                is_5a = False,
                min_chars = 200,
                min_punct = 6,
            ) is not None:
                continue
            rows.append({
                "source_dir": src_dir,
                "source": row.get("source") or src_dir,
                "clip_id": cid,
                "lang": "en",
                "duration": dur,
                "transcript": punct_tx,
                "video_path": vpath,
                "audio_path": vpath,
                "timecoded_segments": tts_entries,
            })
    return rows


def _materialize_5b_item(
    cand: dict,
    sid: str,
    modality: str,
    out_root: Path,
    model_dir: Path,
) -> dict | None:
    """按指定模态（audio 或 av）抽取或预处理 5B 长视频素材。"""
    if modality == "audio":
        flac_path = out_root / "audio_5b" / f"{sid}.flac"
        if not prepare_pools._audio_rms_valid(path = cand["audio_path"]):
            return None
        try:
            dur = mm_media.convert_audio(source = cand["audio_path"], out_path = flac_path)
        except Exception:
            flac_path.unlink(missing_ok = True)
            return None
        return {
            "sample_id": sid,
            "task_group": "5B",
            "modality": "audio",
            "lang": cand["lang"],
            "source": cand["source"],
            "source_dir": cand["source_dir"],
            "clip_id": cand["clip_id"],
            "duration_s": round(number = float(dur), ndigits = 3),
            "audio_path": str(flac_path),
            "source_transcript": cand["transcript"],
            "timecoded_segments": cand.get("timecoded_segments"),
        }

    out_stem = out_root / "av_prep" / sid
    meta = prepare_pools._prepare_av_clip(
        video_path = cand["video_path"],
        audio_path = cand["audio_path"],
        out_stem = out_stem,
        model_dir = model_dir,
        tmp_dir = out_root / "tmp",
    )
    if meta is None:
        return None
    vmeta = {
        "total_num_frames": meta["total_num_frames"],
        "fps": meta["fps"],
        "duration": meta["duration"],
        "source_height": meta["source_height"],
        "source_width": meta["source_width"],
        "height": meta["height"],
        "width": meta["width"],
        "frames_indices": meta["frames_indices"],
        "video_timestamps": meta["video_timestamps"],
        "audio_start_seconds": meta["audio_start_seconds"],
        "audio_samples": meta["audio_samples"],
        "av_tokens": meta.get("av_tokens"),
    }
    return {
        "sample_id": sid,
        "task_group": "5B",
        "modality": "av",
        "lang": cand["lang"],
        "source": cand["source"],
        "source_dir": cand["source_dir"],
        "clip_id": cand["clip_id"],
        "duration_s": round(number = float(meta["duration"] or cand["duration"]), ndigits = 3),
        "av_source_path": str(cand["video_path"]),
        "audio_path": meta["audio_flac"],
        "video_frames": meta["frames"],
        "video_meta": vmeta,
        "av_prep": {"frames": meta["frames"], "audio": meta["audio"], "meta": vmeta},
        "source_transcript": cand["transcript"],
        "timecoded_segments": cand.get("timecoded_segments"),
    }


def _cmd_prepare(args: argparse.Namespace) -> dict:
    """CPU 子命令 prepare：零重合抽取 30 条 5A/5B 素材池并写 pools.jsonl。"""
    rng = random.Random(x = args.seed)
    out_root = Path(args.out_root)
    out_root.mkdir(parents = True, exist_ok = True)
    excl = _load_t86_exclusions(
        t72_path = args.t72_makesense,
        t81_110_path = args.t81_110,
        t81_55_path = args.t81_55,
        t82_pools_path = args.t82_pools,
    )
    used_v2b_ids: set[str] = set(excl["v2b_ids"])
    used_video_keys: set[tuple[str, str]] = set(excl["video_keys"])
    used_clip_ids: set[str] = set(excl["clip_ids"])

    # ---------------- 5A（15 条：8 条 v2b audio + 7 条 #75 av） ----------------
    print("[5A 1/2] 抽取 8 条 v2b 纯音频（8–30s，覆盖 10 语种）...", flush = True)
    v2b_buckets = prepare_pools._collect_v2b_buckets(
        manifest_path = args.v2b_manifest,
        langs = set(selfplay.ALIGNER_LANGS_10),
        min_dur = 8.0,
        max_dur = 30.0,
        exclusions = excl,
    )
    # 过滤掉碎片、幻觉与低语速样本，优先带标点完整句
    for lang in selfplay.ALIGNER_LANGS_10:
        clean_punct = [
            r for r in v2b_buckets.get(lang, [])
            if transcript_quality_problem(
                text = r.get("original") or "",
                lang = lang,
                duration_s = float(r.get("duration_s") or 10.0),
                is_5a = False,
                min_chars = 16,
                min_punct = 1,
            ) is None
        ]
        if len(clean_punct) >= 4:
            v2b_buckets[lang] = clean_punct
        else:
            clean_nopunct = [
                r for r in v2b_buckets.get(lang, [])
                if transcript_quality_problem(
                    text = r.get("original") or "",
                    lang = lang,
                    duration_s = float(r.get("duration_s") or 10.0),
                    is_5a = False,
                    min_chars = 16,
                    min_punct = 0,
                ) is None
            ]
            if clean_nopunct:
                v2b_buckets[lang] = clean_nopunct

    v2b_5a = prepare_pools._select_and_extract_v2b(
        buckets = v2b_buckets,
        langs = selfplay.ALIGNER_LANGS_10,
        count = 8,
        out_dir = out_root / "audio_5a",
        prefix = "t86-5a-aud",
        shard_dir = args.v2b_shard_dir,
        rng = rng,
        used_v2b_ids = used_v2b_ids,
        min_dur = 8.0,
        max_dur = 30.0,
    )
    rows_5a: list[dict] = []
    for idx, item in enumerate(v2b_5a):
        rows_5a.append({
            **item,
            "sample_id": f"t86-5a-{idx:02d}",
            "task_group": "5A",
            "modality": "audio",
            "source_transcript": item["transcript"],
        })

    print("[5A 2/2] 抽取 7 条 #75 有人声 av（15–90s）...", flush = True)
    av_5a_cands = _collect_5a_video_candidates(video_base = args.video_base, excl = excl)
    by_lang_5a: dict[str, list[dict]] = defaultdict(list)
    for c in av_5a_cands:
        by_lang_5a[c["lang"]].append(c)
    for lang in by_lang_5a:
        rng.shuffle(by_lang_5a[lang])
    # 按未在 v2b 8 条中出现过的语种优先轮转，凑齐 10 语种覆盖
    v2b_langs_used = {r["lang"] for r in rows_5a}
    avail_5a_langs = sorted(by_lang_5a.keys(), key = lambda l: (0 if l not in v2b_langs_used else 1, selfplay.ALIGNER_LANGS_10.index(l)))
    cursors_5a = {l: 0 for l in avail_5a_langs}
    picked_av_5a: list[dict] = []
    while len(picked_av_5a) < 7:
        progressed = False
        for lang in avail_5a_langs:
            if len(picked_av_5a) >= 7:
                break
            bucket = by_lang_5a[lang]
            while cursors_5a[lang] < len(bucket):
                cand = bucket[cursors_5a[lang]]
                cursors_5a[lang] += 1
                key = (cand["source_dir"], cand["clip_id"])
                if key in used_video_keys or cand["clip_id"] in used_clip_ids:
                    continue
                sid = f"t86-5a-{8 + len(picked_av_5a):02d}"
                meta = prepare_pools._prepare_av_clip(
                    video_path = cand["video_path"],
                    audio_path = cand["audio_path"],
                    out_stem = out_root / "av_prep" / sid,
                    model_dir = args.model_dir,
                    tmp_dir = out_root / "tmp",
                )
                if meta is None:
                    continue
                used_video_keys.add(key)
                used_clip_ids.add(cand["clip_id"])
                vmeta = {
                    "total_num_frames": meta["total_num_frames"],
                    "fps": meta["fps"],
                    "duration": meta["duration"],
                    "source_height": meta["source_height"],
                    "source_width": meta["source_width"],
                    "height": meta["height"],
                    "width": meta["width"],
                    "frames_indices": meta["frames_indices"],
                    "video_timestamps": meta["video_timestamps"],
                    "audio_start_seconds": meta["audio_start_seconds"],
                    "audio_samples": meta["audio_samples"],
                    "av_tokens": meta.get("av_tokens"),
                }
                picked_av_5a.append({
                    "sample_id": sid,
                    "task_group": "5A",
                    "modality": "av",
                    "lang": lang,
                    "source": cand["source"],
                    "source_dir": cand["source_dir"],
                    "clip_id": cand["clip_id"],
                    "duration_s": round(number = float(meta["duration"] or cand["duration"]), ndigits = 3),
                    "av_source_path": str(cand["video_path"]),
                    "audio_path": meta["audio_flac"],
                    "video_frames": meta["frames"],
                    "video_meta": vmeta,
                    "av_prep": {"frames": meta["frames"], "audio": meta["audio"], "meta": vmeta},
                    "source_transcript": cand["transcript"],
                })
                progressed = True
                break
        if not progressed:
            break
    if len(picked_av_5a) < 7:
        raise RuntimeError(f"5A av 候选不足：{len(picked_av_5a)} < 7")
    rows_5a.extend(picked_av_5a)

    # 12 条（80%）用明确逐字复述，3 条（20%）用 makesense_ts 短问法（分布于 audio 2 条 + av 1 条）
    short_indices = {6, 7, 14}
    for idx, row in enumerate(rows_5a):
        row["question_style"] = "short_makesense" if idx in short_indices else "verbatim_explicit"

    # ---------------- 5B（15 条：9 条多语种 90–300s + 6 条 FineVideo 180–480s；8 audio + 7 av） ----------------
    print("[5B 1/2] 抽取 9 条多语种 90–300s（5 audio + 4 av）...", flush = True)
    multi_cands = _collect_5b_multilingual_candidates(video_base = args.video_base, excl = excl)
    by_lang_multi: dict[str, list[dict]] = defaultdict(list)
    for c in multi_cands:
        by_lang_multi[c["lang"]].append(c)
    for lang in by_lang_multi:
        rng.shuffle(by_lang_multi[lang])
    # 优先抽稀缺语种以尽量覆盖更多语种（de, fr, zh, ja, es, ko, ru, en）
    multi_langs = sorted(by_lang_multi.keys(), key = lambda l: (len(by_lang_multi[l]), l))
    multi_cursors = {l: 0 for l in multi_langs}
    multi_modalities = ["audio", "av", "audio", "av", "audio", "av", "audio", "av", "audio"]
    rows_5b: list[dict] = []
    while len(rows_5b) < 9:
        progressed = False
        for lang in multi_langs:
            if len(rows_5b) >= 9:
                break
            bucket = by_lang_multi[lang]
            while multi_cursors[lang] < len(bucket):
                cand = bucket[multi_cursors[lang]]
                multi_cursors[lang] += 1
                key = (cand["source_dir"], cand["clip_id"])
                if key in used_video_keys or cand["clip_id"] in used_clip_ids:
                    continue
                sid = f"t86-5b-{len(rows_5b):02d}"
                mod = multi_modalities[len(rows_5b)]
                item = _materialize_5b_item(
                    cand = cand,
                    sid = sid,
                    modality = mod,
                    out_root = out_root,
                    model_dir = args.model_dir,
                )
                if item is None:
                    continue
                used_video_keys.add(key)
                used_clip_ids.add(cand["clip_id"])
                rows_5b.append(item)
                progressed = True
                break
        if not progressed:
            break
    if len(rows_5b) < 9:
        raise RuntimeError(f"5B 多语种 90–300s 候选不足：{len(rows_5b)} < 9")

    print("[5B 2/2] 抽取 6 条 FineVideo 180–480s（3 audio + 3 av）...", flush = True)
    fv_cands = _collect_5b_finevideo_candidates(video_base = args.video_base, excl = excl)
    rng.shuffle(fv_cands)
    fv_modalities = ["audio", "av", "audio", "av", "audio", "av"]
    fv_picked = 0
    for cand in fv_cands:
        if fv_picked >= 6:
            break
        key = (cand["source_dir"], cand["clip_id"])
        if key in used_video_keys or cand["clip_id"] in used_clip_ids:
            continue
        sid = f"t86-5b-{9 + fv_picked:02d}"
        mod = fv_modalities[fv_picked]
        item = _materialize_5b_item(
            cand = cand,
            sid = sid,
            modality = mod,
            out_root = out_root,
            model_dir = args.model_dir,
        )
        if item is None:
            continue
        used_video_keys.add(key)
        used_clip_ids.add(cand["clip_id"])
        rows_5b.append(item)
        fv_picked += 1
    if fv_picked < 6:
        raise RuntimeError(f"5B FineVideo 180–480s 候选不足：{fv_picked} < 6")

    all_rows = rows_5a + rows_5b
    write_jsonl(path = out_root / "pools.jsonl", rows = all_rows)
    summary = {
        "seed": args.seed,
        "total": len(all_rows),
        "counts_by_group": Counter(r["task_group"] for r in all_rows),
        "counts_by_modality": Counter((r["task_group"], r["modality"]) for r in all_rows),
        "langs_5a": dict(Counter(r["lang"] for r in rows_5a)),
        "langs_5b": dict(Counter(r["lang"] for r in rows_5b)),
        "styles_5a": dict(Counter(r["question_style"] for r in rows_5a)),
        "items": [
            {
                "sample_id": r["sample_id"],
                "task_group": r["task_group"],
                "modality": r["modality"],
                "lang": r["lang"],
                "duration_s": r["duration_s"],
                "source": r["source"],
                "clip_id": r.get("clip_id") or r.get("v2b_sample_id"),
            }
            for r in all_rows
        ],
    }
    summary_serializable = {
        **summary,
        "counts_by_group": dict(summary["counts_by_group"]),
        "counts_by_modality": {f"{k[0]}/{k[1]}": v for k, v in summary["counts_by_modality"].items()},
    }
    mm_media.write_json(path = out_root / "pools_summary.json", data = summary_serializable)
    print(json.dumps(obj = summary_serializable, ensure_ascii = False, indent = 2))
    return summary_serializable


def build_align_jobs(pools_rows: list[dict]) -> list[dict]:
    """将 30 条素材池展开为 Qwen3-ForcedAligner-0.6B 打轴任务（>300s 自动拆子窗加 offset_s）。"""
    jobs: list[dict] = []
    for row in pools_rows:
        sid = row["sample_id"]
        tc = row.get("timecoded_segments")
        if tc and (float(row["duration_s"]) > 290.0 or len(tc) > 0 and float(row["duration_s"]) > 180.0):
            chunks = causal_timestamps.chunk_timecoded_segments(
                entries = tc,
                total_duration_s = float(row["duration_s"]),
                max_chunk_s = 160.0,
                max_est_tokens = 6800,
            )
            for ch in chunks:
                jobs.append({
                    "sample_id": f"{sid}__sub{ch['sub_index']:02d}",
                    "parent_sample_id": sid,
                    "sub_index": ch["sub_index"],
                    "lang": row["lang"],
                    "audio_path": row["audio_path"],
                    "offset_s": ch["offset_s"],
                    "duration_s": ch["duration_s"],
                    "add_offset": True,
                    "text": ch["text"],
                })
        else:
            jobs.append({
                "sample_id": sid,
                "parent_sample_id": sid,
                "sub_index": 0,
                "lang": row["lang"],
                "audio_path": row["audio_path"],
                "duration_s": row["duration_s"],
                "text": row["source_transcript"],
            })
    return jobs


def merge_aligned_by_parent(aligned_rows: list[dict]) -> dict[str, dict]:
    """合并同一 parent_sample_id 下的所有子窗打轴结果，按 sub_index 顺序拼回全片 tokens。"""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in aligned_rows:
        pid = str(row.get("parent_sample_id") or row["sample_id"].split("__sub")[0])
        grouped[pid].append(row)

    merged: dict[str, dict] = {}
    for pid, parts in grouped.items():
        parts.sort(key = lambda r: int(r.get("sub_index") or 0))
        tokens: list[dict] = []
        texts: list[str] = []
        for p in parts:
            tokens.extend(p.get("tokens") or [])
            if p.get("text"):
                texts.append(str(p["text"]).strip())
        merged[pid] = {
            "sample_id": pid,
            "lang": parts[0]["lang"],
            "tokens": tokens,
            "text": " ".join(texts),
        }
    return merged


def _audio_num_samples(row: dict) -> int:
    vmeta = row.get("video_meta") or {}
    if vmeta.get("audio_samples"):
        return int(vmeta["audio_samples"])
    ap = row.get("audio_path")
    if ap and Path(ap).exists():
        try:
            import soundfile as sf

            return int(sf.info(file = str(ap)).frames)
        except Exception:
            pass
    return max(1, int(round(float(row.get("duration_s") or 1.0) * causal_timestamps.SAMPLE_RATE)))


_TEACHER_SYSTEM_5A = {
    "zh": (
        "假设你是一个可以听到声音的智能语音助手。你会听到一段从 0.0 秒开始的声音（该声音由文字描述），"
        "你将扮演这个能直接听到声音的语音助手，完成所给任务，在内心思考与最终回答中都始终保持亲耳听到声音的角色视角，不跳出角色。\n"
        "完成任务时：先在内心思考阶段（给出最终正式回答之前）从第一行起按 `1. [t0, t1): 原话` 的 0.1 秒单调半开区间顺序列出你听到的内容"
        "（t0 < t1，后段起点不早于前段终点），再确定提问所问的时间段；"
        "在最终正式回答中，不要重复列出 `1. [t0, t1)` 分段表，只直接说出所求时间段的那段逐字原话，不加任何开场白、区间标签或解释。"
    ),
    "en": (
        "Suppose you are an intelligent voice assistant capable of hearing sound directly. You will hear a sound clip starting from 0.0 seconds "
        "(this sound is represented via text description), and you will play the role of this hearing-capable voice assistant to complete the given task, "
        "staying strictly in character as having heard the sound yourself throughout both your internal reasoning and your final response without breaking character.\n"
        "To complete the task: first, from the very first line of your internal reasoning (before your final response), list what you heard chronologically "
        "in 0.1s monotonic half-open intervals `1. [t0, t1): exact words` (t0 < t1, non-overlapping) and pinpoint the asked time span; "
        "in your final response, do NOT repeat the numbered `1. [t0, t1)` list—output ONLY the exact words for that time span with no opening phrase, interval label, or explanation."
    ),
    "ja": (
        "あなたは音を直接聴くことができるスマート音声アシスタントだと仮定してください。0.0秒から始まる音声（この音声は文字で記述されています）を聴き、"
        "音を直接聴き取れるこの音声アシスタントを演じて与えられた課題を遂行してください。内面の思考でも最終回答でも、自分自身の耳で音声を聴いたという視点を常に保ち、役割から外れないでください。\n"
        "課題を進める際は、まず最終回答前の内面の思考段階の1行目から、聴いた内容を `1. [t0, t1): 聞いた言葉` の0.1秒単位の単調な半開区間形式"
        "（t0 < t1、重複なし）で時系列に挙げて対象の時間帯を特定してください。"
        "最終回答では `1. [t0, t1)` の区間一覧を繰り返さず、その時間帯の一字一句そのままの言葉だけを、前置き・区間ラベル・説明なしで直接述べてください。"
    ),
    "ko": (
        "당신이 소리를 직접 들을 수 있는 지능형 음성 비서라고 가정하세요. 0.0초부터 시작되는 소리(이 소리는 텍스트로 설명됩니다)를 듣게 되며, "
        "소리를 직접 들을 수 있는 이 음성 비서 역할을 맡아 주어진 과제를 수행하게 됩니다. 내면의 사고와 최종 답변 모두에서 소리를 직접 귀로 들었다는 관점을 일관되게 유지하고 역할에서 벗어나지 마세요.\n"
        "과제를 수행할 때는 먼저 최종 답변 전 내면의 사고 단계 첫 줄부터 들은 내용을 `1. [t0, t1): 들은 말` 형식의 0.1초 단위 단조 반개구간"
        "(t0 < t1, 겹치지 않음)으로 순서대로 나열한 뒤 질문한 시간대를 찾으세요. "
        "최종 답변에서는 `1. [t0, t1)` 구간 목록을 다시 나열하지 말고, 해당 시간대의 말을 서두, 구간 표시, 설명 없이 들린 그대로만 직접 말하세요."
    ),
    "de": (
        "Stell dir vor, du bist ein intelligenter Sprachassistent, der Töne direkt hören kann. Du hörst einen Klang ab 0,0 Sekunden "
        "(dieser Klang wird durch eine Textbeschreibung dargestellt), und du spielst die Rolle dieses hörenden Sprachassistenten, um die gegebene Aufgabe zu erfüllen, "
        "wobei du sowohl in deiner inneren Überlegung als auch in deiner endgültigen Antwort konsequent aus der Perspektive bleibst, den Klang selbst gehört zu haben, ohne aus der Rolle zu fallen.\n"
        "Bei der Bearbeitung: Liste zuerst ab der ersten Zeile deiner inneren Überlegung (vor der endgültigen Antwort) chronologisch auf, was du gehört hast, "
        "im monotonen 0,1-Sekunden-Halbintervallformat `1. [t0, t1): genauer Wortlaut` (t0 < t1, ohne Überschneidung), und grenze den gefragten Zeitraum ein; "
        "wiederhole in deiner endgültigen Antwort NICHT die nummerierte `1. [t0, t1)`-Liste, sondern gib NUR den genauen Wortlaut für diesen Zeitraum direkt wieder, ohne Einleitung, Intervallangabe oder Erklärung."
    ),
    "fr": (
        "Imagine que tu es un assistant vocal intelligent capable d'entendre directement les sons. Tu vas entendre un son commençant à 0,0 seconde "
        "(ce son est décrit par du texte), et tu vas incarner cet assistant vocal qui entend directement les sons pour accomplir la tâche donnée, "
        "en gardant strictement dans tes réflexions internes comme dans ta réponse finale la perspective d'avoir entendu ce son toi-même, sans sortir de ton rôle.\n"
        "Pour accomplir la tâche : commence d'abord, dès la première ligne de ta réflexion interne (avant ta réponse finale), par lister chronologiquement ce que tu as entendu "
        "au format d'intervalles semi-ouverts monotones de 0,1 s `1. [t0, t1): paroles exactes` (t0 < t1, sans chevauchement) puis repère la plage demandée ; "
        "dans ta réponse finale, ne répète PAS la liste numérotée `1. [t0, t1)`, donne UNIQUEMENT ces paroles exactes directement, sans phrase d'introduction, sans étiquette d'intervalle ni explication."
    ),
    "ru": (
        "Представьте, что вы — интеллектуальный голосовой помощник, способный напрямую слышать звук. Вы услышите звук, начинающийся с 0,0 секунды "
        "(этот звук представлен текстовым описанием), и будете играть роль этого слышащего голосового помощника для выполнения задания, "
        "последовательно сохраняя как во внутренних рассуждениях, так и в окончательном ответе взгляд того, кто сам услышал звук, и не выходя из роли.\n"
        "При выполнении задания сначала с первой строки внутренних рассуждений (до окончательного ответа) перечислите по порядку услышанное вами "
        "в формате монотонных полуоткрытых интервалов с шагом 0,1 с `1. [t0, t1): точные слова` (t0 < t1, без перекрытия), затем определите нужный промежуток времени; "
        "в окончательном ответе НЕ повторяйте список интервалов `1. [t0, t1)` — приведите ТОЛЬКО эти точные слова напрямую, без вступления, меток интервалов и пояснений."
    ),
    "pt": (
        "Suponha que você seja um assistente de voz inteligente capaz de ouvir sons diretamente. Você ouvirá um som a partir de 0,0 segundo "
        "(esse som é representado por descrição em texto), e assumirá o papel desse assistente de voz que ouve diretamente para cumprir a tarefa dada, "
        "mantendo sempre, tanto no raciocínio interno quanto na resposta final, a perspectiva de quem ouviu o som com os próprios ouvidos, sem sair do personagem.\n"
        "Para cumprir a tarefa: primeiro, desde a primeira linha do seu raciocínio interno (antes da resposta final), liste em ordem cronológica o que você ouviu "
        "no formato de intervalos semiabertos monotônicos de 0,1 s `1. [t0, t1): palavras exatas` (t0 < t1, sem sobreposição) e localize o intervalo pedido; "
        "na resposta final, NÃO repita a lista numerada `1. [t0, t1)` — diga APENAS essas palavras exatas diretamente, sem frase de abertura, rótulo de intervalo ou explicação."
    ),
    "es": (
        "Supón que eres un asistente de voz inteligente capaz de escuchar sonidos directamente. Escucharás un sonido que comienza en 0,0 segundos "
        "(ese sonido se representa mediante descripción en texto), y desempeñarás el papel de este asistente de voz capaz de escuchar para completar la tarea dada, "
        "manteniendo siempre tanto en tu razonamiento interno como en tu respuesta final la perspectiva de haber escuchado el sonido directamente, sin salir del personaje.\n"
        "Para completar la tarea: primero, desde la primera línea de tu razonamiento interno (antes de la respuesta final), enumera cronológicamente lo que escuchaste "
        "en intervalos semiabiertos monótonos de 0,1 s `1. [t0, t1): palabras exactas` (t0 < t1, sin solapamiento) y ubica el lapso consultado; "
        "en tu respuesta final, NO repitas la lista numerada `1. [t0, t1)`: di ÚNICAMENTE esas palabras exactas directamente, sin frase inicial, etiquetas de intervalo ni explicaciones."
    ),
    "it": (
        "Immagina di essere un assistente vocale intelligente capace di sentire direttamente i suoni. Sentirai un suono a partire da 0,0 secondi "
        "(questo suono è descritto tramite testo), e interpreterai il ruolo di questo assistente vocale capace di udire per svolgere il compito assegnato, "
        "mantenendo sempre, sia nel ragionamento interno sia nella risposta finale, la prospettiva di aver sentito il suono in prima persona, senza uscire dal personaggio.\n"
        "Per svolgere il compito: prima, dalla prima riga del tuo ragionamento interno (prima della risposta finale), elenca in ordine cronologico ciò che hai sentito "
        "nel formato a intervalli semiaperti monotoni di 0,1 s `1. [t0, t1): parole esatte` (t0 < t1, senza sovrapposizioni) e individua l'intervallo richiesto; "
        "nella risposta finale, NON ripetere l'elenco numerato `1. [t0, t1)` — riporta SOLO quelle parole esatte direttamente, senza frasi introduttive, etichette di intervallo o spiegazioni."
    ),
}

_TEACHER_SYSTEM_5B = {
    "zh": (
        "假设你是一个可以听到声音的智能语音助手。你会听到一段从 0.0 秒开始的声音（该声音由文字描述），"
        "你将扮演这个能直接听到声音的语音助手，完成所给任务，在内心思考与最终回答中都始终保持亲耳听到声音的角色视角，不跳出角色。\n"
        "完成任务时：先在内心思考阶段（给出最终正式回答之前）从第一行起按 `1. [t0, t1): 该句要点` 的 0.1 秒单调半开区间顺序列出你听到的完整句子"
        "（t0 < t1，后句起点不早于前句终点），并指明涵盖提问时段的完整句子起止范围 [{t_a:.1f}, {t_b:.1f})（从 {t_a:.1f} 秒句首到 {t_b:.1f} 秒句末标点结尾）；"
        "在最终正式回答中，不要重复列出 `1. [t0, t1)` 分段表，只直接输出一段涵盖该完整句子范围的自然连贯大意概括，不加开场白或区间标签。"
    ),
    "en": (
        "Suppose you are an intelligent voice assistant capable of hearing sound directly. You will hear a sound clip starting from 0.0 seconds "
        "(this sound is represented via text description), and you will play the role of this hearing-capable voice assistant to complete the given task, "
        "staying strictly in character as having heard the sound yourself throughout both your internal reasoning and your final response without breaking character.\n"
        "To complete the task: first, from the very first line of your internal reasoning (before your final response), list the complete sentences you heard chronologically "
        "in 0.1s monotonic half-open intervals `1. [t0, t1): sentence gist` (t0 < t1, non-overlapping), and note the full sentence span [{t_a:.1f}, {t_b:.1f}) "
        "from sentence onset at {t_a:.1f}s to sentence-ending punctuation at {t_b:.1f}s covering the asked period; "
        "in your final response, do NOT repeat the numbered `1. [t0, t1)` list—output ONLY a natural, coherent summary covering that full sentence span with no opening phrase or interval labels."
    ),
    "ja": (
        "あなたは音を直接聴くことができるスマート音声アシスタントだと仮定してください。0.0秒から始まる音声（この音声は文字で記述されています）を聴き、"
        "音を直接聴き取れるこの音声アシスタントを演じて与えられた課題を遂行してください。内面の思考でも最終回答でも、自分自身の耳で音声を聴いたという視点を常に保ち、役割から外れないでください。\n"
        "課題を進める際は、まず最終回答前の内面の思考段階の1行目から、聴いた完全な文を `1. [t0, t1): その文の要点` の0.1秒単位の単調な半開区間形式"
        "（t0 < t1、重複なし）で時系列に挙げ、質問の時間帯を覆う完全な文の開始と終了 [{t_a:.1f}, {t_b:.1f})（{t_a:.1f}秒の文頭から{t_b:.1f}秒の文末句読点まで）を示してください。"
        "最終回答では `1. [t0, t1)` の区間一覧を繰り返さず、その完全な文全体の自然でまとまりのある要約だけを、前置きや区間ラベルなしで直接述べてください。"
    ),
    "ko": (
        "당신이 소리를 직접 들을 수 있는 지능형 음성 비서라고 가정하세요. 0.0초부터 시작되는 소리(이 소리는 텍스트로 설명됩니다)를 듣게 되며, "
        "소리를 직접 들을 수 있는 이 음성 비서 역할을 맡아 주어진 과제를 수행하게 됩니다. 내면의 사고와 최종 답변 모두에서 소리를 직접 귀로 들었다는 관점을 일관되게 유지하고 역할에서 벗어나지 마세요.\n"
        "과제를 수행할 때는 먼저 최종 답변 전 내면의 사고 단계 첫 줄부터 들은 완전한 문장들을 `1. [t0, t1): 문장 요점` 형식의 0.1초 단위 단조 반개구간"
        "(t0 < t1, 겹치지 않음)으로 순서대로 나열하고 질문 구간을 아우르는 완전한 문장의 시작과 끝 범위 [{t_a:.1f}, {t_b:.1f})({t_a:.1f}초 문장 시작부터 {t_b:.1f}초 문장 끝 문장부호까지)를 밝히세요. "
        "최종 답변에서는 `1. [t0, t1)` 구간 목록을 다시 나열하지 말고, 그 완전한 문장 범위 전체를 아우르는 자연스럽고 일관된 요약을 서두나 구간 표시 없이 직접 말하세요."
    ),
    "de": (
        "Stell dir vor, du bist ein intelligenter Sprachassistent, der Töne direkt hören kann. Du hörst einen Klang ab 0,0 Sekunden "
        "(dieser Klang wird durch eine Textbeschreibung dargestellt), und du spielst die Rolle dieses hörenden Sprachassistenten, um die gegebene Aufgabe zu erfüllen, "
        "wobei du sowohl in deiner inneren Überlegung als auch in deiner endgültigen Antwort konsequent aus der Perspektive bleibst, den Klang selbst gehört zu haben, ohne aus der Rolle zu fallen.\n"
        "Bei der Bearbeitung: Liste zuerst ab der ersten Zeile deiner inneren Überlegung (vor der endgültigen Antwort) chronologisch die vollständigen Sätze auf, die du gehört hast, "
        "im monotonen 0,1-Sekunden-Halbintervallformat `1. [t0, t1): Satzkern` (t0 < t1, ohne Überschneidung), und nenne den vollständigen Satzbereich [{t_a:.1f}, {t_b:.1f}) "
        "vom Satzbeginn bei {t_a:.1f}s bis zum Satzende bei {t_b:.1f}s; "
        "wiederhole in deiner endgültigen Antwort NICHT die nummerierte `1. [t0, t1)`-Liste, sondern gib direkt eine natürliche, zusammenhängende Zusammenfassung dieses vollständigen Satzbereichs ohne Einleitung oder Intervallangaben."
    ),
    "fr": (
        "Imagine que tu es un assistant vocal intelligent capable d'entendre directement les sons. Tu vas entendre un son commençant à 0,0 seconde "
        "(ce son est décrit par du texte), et tu vas incarner cet assistant vocal qui entend directement les sons pour accomplir la tâche donnée, "
        "en gardant strictement dans tes réflexions internes comme dans ta réponse finale la perspective d'avoir entendu ce son toi-même, sans sortir de ton rôle.\n"
        "Pour accomplir la tâche : commence d'abord, dès la première ligne de ta réflexion interne (avant ta réponse finale), par lister chronologiquement les phrases complètes entendues "
        "au format d'intervalles semi-ouverts monotones de 0,1 s `1. [t0, t1): idée clé` (t0 < t1, sans chevauchement), en précisant les bornes complètes des phrases [{t_a:.1f}, {t_b:.1f}) "
        "du début de phrase à {t_a:.1f}s jusqu'à la ponctuation finale à {t_b:.1f}s ; "
        "dans ta réponse finale, ne répète PAS la liste numérotée `1. [t0, t1)`, donne directement un résumé naturel et cohérent de cet ensemble complet de phrases, sans introduction ni étiquette d'intervalle."
    ),
    "ru": (
        "Представьте, что вы — интеллектуальный голосовой помощник, способный напрямую слышать звук. Вы услышите звук, начинающийся с 0,0 секунды "
        "(этот звук представлен текстовым описанием), и будете играть роль этого слышащего голосового помощника для выполнения задания, "
        "последовательно сохраняя как во внутренних рассуждениях, так и в окончательном ответе взгляд того, кто сам услышал звук, и не выходя из роли.\n"
        "При выполнении задания сначала с первой строки внутренних рассуждений (до окончательного ответа) перечислите по порядку услышанные вами полные предложения "
        "в формате монотонных полуоткрытых интервалов с шагом 0,1 с `1. [t0, t1): суть предложения` (t0 < t1, без перекрытия) и укажите полные границы предложений [{t_a:.1f}, {t_b:.1f}) "
        "(от начала предложения в {t_a:.1f} с до завершающего знака препинания в {t_b:.1f} с); "
        "в окончательном ответе НЕ повторяйте список интервалов `1. [t0, t1)` — сразу дайте связный и естественный пересказ этих полных предложений без вступления и меток интервалов."
    ),
    "pt": (
        "Suponha que você seja um assistente de voz inteligente capaz de ouvir sons diretamente. Você ouvirá um som a partir de 0,0 segundo "
        "(esse som é representado por descrição em texto), e assumirá o papel desse assistente de voz que ouve diretamente para cumprir a tarefa dada, "
        "mantendo sempre, tanto no raciocínio interno quanto na resposta final, a perspectiva de quem ouviu o som com os próprios ouvidos, sem sair do personagem.\n"
        "Para cumprir a tarefa: primeiro, desde a primeira linha do seu raciocínio interno (antes da resposta final), liste em ordem cronológica as frases completas que você ouviu "
        "no formato de intervalos semiabertos monotônicos de 0,1 s `1. [t0, t1): ideia da frase` (t0 < t1, sem sobreposição), indicando o intervalo completo das frases [{t_a:.1f}, {t_b:.1f}) "
        "(do início da frase em {t_a:.1f}s até a pontuação final em {t_b:.1f}s); "
        "na resposta final, NÃO repita a lista numerada `1. [t0, t1)` — apresente diretamente um resumo natural e coeso desse intervalo completo de frases, sem abertura ou rótulos de intervalo."
    ),
    "es": (
        "Supón que eres un asistente de voz inteligente capaz de escuchar sonidos directamente. Escucharás un sonido que comienza en 0,0 segundos "
        "(ese sonido se representa mediante descripción en texto), y desempeñarás el papel de este asistente de voz capaz de escuchar para completar la tarea dada, "
        "manteniendo siempre tanto en tu razonamiento interno como en tu respuesta final la perspectiva de haber escuchado el sonido directamente, sin salir del personaje.\n"
        "Para completar la tarea: primero, desde la primera línea de tu razonamiento interno (antes de la respuesta final), enumera cronológicamente las oraciones completas que escuchaste "
        "en intervalos semiabiertos monótonos de 0,1 s `1. [t0, t1): idea de la oración` (t0 < t1, sin solapamiento), indicando el rango completo de las oraciones [{t_a:.1f}, {t_b:.1f}) "
        "(desde el inicio de la oración en {t_a:.1f}s hasta la puntuación final en {t_b:.1f}s); "
        "en tu respuesta final, NO repitas la lista numerada `1. [t0, t1)`: ofrece directamente un resumen natural y coherente de ese rango completo de oraciones, sin introducción ni etiquetas de intervalo."
    ),
    "it": (
        "Immagina di essere un assistente vocale intelligente capace di sentire direttamente i suoni. Sentirai un suono a partire da 0,0 secondi "
        "(questo suono è descritto tramite testo), e interpreterai il ruolo di questo assistente vocale capace di udire per svolgere il compito assegnato, "
        "mantenendo sempre, sia nel ragionamento interno sia nella risposta finale, la prospettiva di aver sentito il suono in prima persona, senza uscire dal personaggio.\n"
        "Per svolgere il compito: prima, dalla prima riga del tuo ragionamento interno (prima della risposta finale), elenca in ordine cronologico le frasi complete che hai sentito "
        "nel formato a intervalli semiaperti monotoni di 0,1 s `1. [t0, t1): senso della frase` (t0 < t1, senza sovrapposizioni), indicando l'intervallo completo delle frasi [{t_a:.1f}, {t_b:.1f}) "
        "(dall'inizio della frase a {t_a:.1f}s fino alla punteggiatura finale a {t_b:.1f}s); "
        "nella risposta finale, NON ripetere l'elenco numerato `1. [t0, t1)` — fornisci direttamente un riassunto naturale e coerente di quell'insieme completo di frasi, senza introduzioni né etichette di intervallo."
    ),
}

_TEACHER_USER_5A = {
    "zh": "你听到的声音：\n{table_text}\n（其中 {tx:.1f} 秒到 {ty:.1f} 秒你听到的是：{window_text}）\n\n{question}",
    "en": "The sound you heard:\n{table_text}\n(Between {tx:.1f} and {ty:.1f} seconds, what you heard word for word is: {window_text})\n\n{question}",
    "ja": "あなたが聞いた音声：\n{table_text}\n（そのうち {tx:.1f} 秒から {ty:.1f} 秒にあなたが聞いた言葉：{window_text}）\n\n{question}",
    "ko": "당신이 들은 소리:\n{table_text}\n(그중 {tx:.1f}초부터 {ty:.1f}초까지 당신이 들은 말: {window_text})\n\n{question}",
    "de": "Der Klang, den du gehört hast:\n{table_text}\n(Zwischen {tx:.1f} und {ty:.1f} Sekunden hast du wörtlich gehört: {window_text})\n\n{question}",
    "fr": "Le son que tu as entendu :\n{table_text}\n(Entre {tx:.1f} et {ty:.1f} secondes, ce que tu as entendu mot pour mot est : {window_text})\n\n{question}",
    "ru": "Звук, который вы услышали:\n{table_text}\n(С {tx:.1f} по {ty:.1f} секунду вы дословно услышали: {window_text})\n\n{question}",
    "pt": "O som que você ouviu:\n{table_text}\n(Entre {tx:.1f} e {ty:.1f} segundos, o que você ouviu palavra por palavra foi: {window_text})\n\n{question}",
    "es": "El sonido que escuchaste:\n{table_text}\n(Entre {tx:.1f} y {ty:.1f} segundos, lo que escuchaste palabra por palabra es: {window_text})\n\n{question}",
    "it": "Il suono che hai sentito:\n{table_text}\n(Tra {tx:.1f} e {ty:.1f} secondi, ciò che hai sentito parola per parola è: {window_text})\n\n{question}",
}

_TEACHER_USER_5B = {
    "zh": "你听到的声音：\n{table_text}\n（涵盖该提问时段的完整句子从 {t_a:.1f} 秒延续到 {t_b:.1f} 秒：{envelope_text}）\n\n{question}",
    "en": "The sound you heard:\n{table_text}\n(The complete sentences spanning the asked period run from {t_a:.1f} to {t_b:.1f} seconds: {envelope_text})\n\n{question}",
    "ja": "あなたが聞いた音声：\n{table_text}\n（質問の時間帯を含む完全な文は {t_a:.1f} 秒から {t_b:.1f} 秒まで：{envelope_text}）\n\n{question}",
    "ko": "당신이 들은 소리:\n{table_text}\n(질문 구간을 아우르는 완전한 문장은 {t_a:.1f}초부터 {t_b:.1f}초까지입니다: {envelope_text})\n\n{question}",
    "de": "Der Klang, den du gehört hast:\n{table_text}\n(Die vollständigen Sätze, die den gefragten Zeitraum abdecken, reichen von {t_a:.1f} bis {t_b:.1f} Sekunden: {envelope_text})\n\n{question}",
    "fr": "Le son que tu as entendu :\n{table_text}\n(Les phrases complètes couvrant la période demandée vont de {t_a:.1f} à {t_b:.1f} secondes : {envelope_text})\n\n{question}",
    "ru": "Звук, который вы услышали:\n{table_text}\n(Полные предложения, охватывающие указанный промежуток, идут с {t_a:.1f} по {t_b:.1f} секунду: {envelope_text})\n\n{question}",
    "pt": "O som que você ouviu:\n{table_text}\n(As frases completas que abrangem o período pedido vão de {t_a:.1f} a {t_b:.1f} segundos: {envelope_text})\n\n{question}",
    "es": "El sonido que escuchaste:\n{table_text}\n(Las oraciones completas que abarcan el periodo consultado van de {t_a:.1f} a {t_b:.1f} segundos: {envelope_text})\n\n{question}",
    "it": "Il suono che hai sentito:\n{table_text}\n(Le frasi complete che coprono il periodo richiesto vanno da {t_a:.1f} a {t_b:.1f} secondi: {envelope_text})\n\n{question}",
}


def build_teacher_prompt_texts(row: dict, info: dict) -> tuple[str, str]:
    """构造特权教师 10 语种角色扮演系统与用户提示，要求始终保持听音视角、不在正式回答中重抄分段表且不含字面 think 控制符。"""
    lang = str(row["lang"])
    group = row["task_group"]
    if group == "5A":
        sys_prompt = _TEACHER_SYSTEM_5A.get(lang, _TEACHER_SYSTEM_5A["en"])
        user_tpl = _TEACHER_USER_5A.get(lang, _TEACHER_USER_5A["en"])
        user_text = user_tpl.format(
            table_text = info["table_text"],
            tx = float(info["tx"]),
            ty = float(info["ty"]),
            window_text = info["window_text"],
            question = row["question"],
        )
        return sys_prompt, user_text

    # 5B 超长跨边界大意概括
    t_a = float(info["t_a"])
    t_b = float(info["t_b"])
    sys_tpl = _TEACHER_SYSTEM_5B.get(lang, _TEACHER_SYSTEM_5B["en"])
    user_tpl = _TEACHER_USER_5B.get(lang, _TEACHER_USER_5B["en"])
    sys_prompt = sys_tpl.format(t_a = t_a, t_b = t_b)
    user_text = user_tpl.format(
        table_text = info["table_text"],
        t_a = t_a,
        t_b = t_b,
        envelope_text = info["envelope_text"],
        question = row["question"],
    )
    return sys_prompt, user_text


def _cmd_make_align_jobs(args: argparse.Namespace) -> dict:
    pools_rows = read_jsonl(path = args.pools)
    jobs = build_align_jobs(pools_rows = pools_rows)
    write_jsonl(path = args.out_jobs, rows = jobs)
    summary = {"pools": len(pools_rows), "align_jobs": len(jobs)}
    print(json.dumps(obj = summary, ensure_ascii = False))
    return summary


def _cmd_build_prompts(args: argparse.Namespace) -> dict:
    pools_rows = read_jsonl(path = args.pools)
    aligned_by_id = merge_aligned_by_parent(aligned_rows = read_jsonl(path = args.aligned))

    # 5A（15 条）与 5B（15 条）各自一半开启 seed_think_prefix，一半保持纯裸题
    prompt_rows: list[dict] = []
    idx_5a = 0
    idx_5b = 0
    for row in pools_rows:
        sid = row["sample_id"]
        lang = str(row["lang"])
        aligned = aligned_by_id.get(sid)
        if aligned is None or not aligned.get("tokens"):
            raise RuntimeError(f"缺少或为空的强制打轴结果：{sid}")

        num_samples = _audio_num_samples(row = row)
        origin_shift_s = causal_timestamps.extract_origin_shift_s(video_meta = row.get("video_meta"))
        total_dur = float(row["duration_s"])
        raw_text = str(row.get("source_transcript") or aligned.get("text") or "")

        if row["task_group"] == "5A":
            info = causal_timestamps.build_5a_clauses_and_window(
                tokens = aligned["tokens"],
                total_dur = total_dur,
                lang = lang,
                num_samples = num_samples,
                origin_shift_s = origin_shift_s,
                raw_text = raw_text,
                key = f"{args.seed}-{sid}",
            )
            style = row.get("question_style", "verbatim_explicit")
            tmpl = EXPLICIT_5A_TEMPLATES.get(lang, EXPLICIT_5A_TEMPLATES["en"]) if style == "verbatim_explicit" else SHORT_5A_TEMPLATES.get(lang, SHORT_5A_TEMPLATES["en"])
            question = tmpl.format(tx = info["tx"], ty = info["ty"])
            seed_prefix = (idx_5a % 2 == 0)
            idx_5a += 1
        else:
            info = causal_timestamps.build_5b_sentences_and_query(
                tokens = aligned["tokens"],
                total_dur = total_dur,
                lang = lang,
                num_samples = num_samples,
                origin_shift_s = origin_shift_s,
                raw_text = raw_text,
                key = f"{args.seed}-{sid}",
            )
            span_desc = _format_5b_span_desc(lang = lang, q_start = info["query_start"], q_end = info["query_end"])
            question = SUMMARY_5B_TEMPLATES.get(lang, SUMMARY_5B_TEMPLATES["en"]).format(span_desc = span_desc)
            seed_prefix = (idx_5b % 2 == 1)
            idx_5b += 1

        enriched_row = {**row, "question": question}
        teacher_sys, teacher_user = build_teacher_prompt_texts(row = enriched_row, info = info)
        if row["modality"] == "audio":
            student_content = [
                {"type": "audio", "path": row["audio_path"]},
                {"type": "text", "text": question},
            ]
        else:
            student_content = [
                {"type": "av", "path": row["av_source_path"], "prep": row["av_prep"]},
                {"type": "text", "text": question},
            ]
        teacher_content = [{"type": "text", "text": teacher_user}]
        _check_teacher_content_no_audio(content = teacher_content)

        rec = {
            **enriched_row,
            "origin_shift_s": round(number = origin_shift_s, ndigits = 3),
            "num_samples": num_samples,
            "thinking": True,
            "seed_think_prefix": seed_prefix,
            "system": None,
            "teacher_system": teacher_sys,
            "student_content": student_content,
            "teacher_content": teacher_content,
            "causal_table_text": info["table_text"],
            "causal_segments": info.get("segments") or info.get("sentences"),
        }
        if row["task_group"] == "5A":
            rec.update({
                "tx": info["tx"],
                "ty": info["ty"],
                "window_text": info["window_text"],
                "raw_window_text": info["raw_window_text"],
                "q": info["q"],
            })
        else:
            rec.update({
                "query_start": info["query_start"],
                "query_end": info["query_end"],
                "t_a": info["t_a"],
                "t_b": info["t_b"],
                "left_cross_s": info["left_cross_s"],
                "right_cross_s": info["right_cross_s"],
                "envelope_text": info["envelope_text"],
            })
        prompt_rows.append(rec)

    write_jsonl(path = args.out_prompts, rows = prompt_rows)
    out_dir = Path(args.out_prompts).parent
    write_jsonl(
        path = out_dir / "prompts_student.jsonl",
        rows = [
            {
                "sample_id": r["sample_id"],
                "task_group": r["task_group"],
                "modality": r["modality"],
                "lang": r["lang"],
                "thinking": True,
                "seed_think_prefix": r["seed_think_prefix"],
                "system": r["system"],
                "student_content": r["student_content"],
                "teacher_content": r["teacher_content"],
                "teacher_system": r["teacher_system"],
            }
            for r in prompt_rows
        ],
    )
    summary = {
        "total": len(prompt_rows),
        "5A": sum(1 for r in prompt_rows if r["task_group"] == "5A"),
        "5B": sum(1 for r in prompt_rows if r["task_group"] == "5B"),
        "seed_think_prefix_true": sum(1 for r in prompt_rows if r["seed_think_prefix"]),
        "seed_think_prefix_false": sum(1 for r in prompt_rows if not r["seed_think_prefix"]),
    }
    print(json.dumps(obj = summary, ensure_ascii = False))
    return summary


def _build_llm_bridge(args: argparse.Namespace) -> dict | None:
    if not getattr(args, "llm_repeat_detection", False):
        return None
    if not args.llm_base_url or not args.llm_model:
        raise SystemExit("--llm-repeat-detection 必须同时传入 --llm-base-url 与 --llm-model。")
    api_key = os.environ.get(args.llm_api_key_env) if args.llm_api_key_env else None
    return {
        "base_url": args.llm_base_url,
        "model": args.llm_model,
        "api_key": api_key,
        "reasoning_effort": args.llm_reasoning_effort,
        "workers": 8,
        **({"prompt_version": args.llm_prompt_version} if args.llm_prompt_version is not None else {}),
    }


def _cmd_sample(args: argparse.Namespace) -> dict:
    """GPU 子命令 sample：分别采样特权教师（模型卡参数）或学生 #80（原始策略分布 + 50% 前缀引导）。"""
    from pipeline.opd.rollout import (
        RolloutStateMachine,
        build_base_prompts,
        build_seed_prefixes,
        collect_mounts,
        expected_prompt_len,
        rollout_mm_limits,
        save_rollout_outputs,
    )

    items = read_jsonl(path = args.prompts)
    if args.role == "teacher":
        work_items = []
        for item in items:
            _check_teacher_content_no_audio(content = item["teacher_content"])
            base_teacher = {
                **item,
                "thinking": True,
                "system": item.get("teacher_system"),
                "student_content": item["teacher_content"],
            }
            work_items.append({**base_teacher, "sample_id": f"{item['sample_id']}__seeded", "_orig_id": item["sample_id"], "_variant": "seeded", "seed_think_prefix": True})
            work_items.append({**base_teacher, "sample_id": f"{item['sample_id']}__unseeded", "_orig_id": item["sample_id"], "_variant": "unseeded", "seed_think_prefix": False})
        sampling = dict(selfplay.ANSWER_SAMPLING["text_think"])
    else:
        work_items = [{**item, "thinking": True} for item in items]
        sampling = dict(RAW_POLICY_SAMPLING if args.raw_policy_sampling else selfplay.ANSWER_SAMPLING["text_think"])

    if args.dry_run:
        summary = {
            "dry_run": True,
            "role": args.role,
            "items": len(work_items),
            "sampling": sampling,
            "seed_think_prefix_count": sum(1 for r in work_items if r.get("seed_think_prefix")),
        }
        print(json.dumps(obj = summary, ensure_ascii = False, indent = 2))
        return summary

    if args.export_dir is None or args.job_dir is None or args.docker_home is None:
        raise SystemExit("非 --dry-run 模式需要传入 --export-dir、--job-dir 与 --docker-home。")

    prompter = mm_local.Prompter(model_dir = args.model_dir)
    stop_ids = stop_ids_of(tokenizer = prompter.tokenizer)
    llm_bridge = _build_llm_bridge(args = args)
    export_dir = mm_vllm.prepare_export(
        model_dir = args.model_dir,
        export_dir = args.export_dir,
        language_model = args.language_model,
        projector = args.projector,
        log = print,
    )

    def run_pass(pass_items: list[dict], pass_sampling: dict, pass_name: str, use_prefixes: bool) -> tuple[list[dict], RolloutStateMachine]:
        base_prompts = build_base_prompts(items = pass_items, prompter = prompter)
        seed_prefixes = build_seed_prefixes(items = pass_items, prompter = prompter) if use_prefixes else {}
        sm = RolloutStateMachine(
            items = pass_items,
            base_prompt_ids = base_prompts,
            max_tokens = int(args.max_tokens),
            max_resamples = int(args.max_resamples),
            rollback_tokens = int(args.rollback_tokens),
            seed_base = SEED_T86,
            seed_step = 10000,
            temperature = pass_sampling["temperature"],
            top_p = pass_sampling["top_p"],
            seed_prefixes = seed_prefixes,
        )
        by_id = {r["sample_id"]: r for r in pass_items}
        limits = rollout_mm_limits(items = pass_items)
        mounts = collect_mounts(items = pass_items)
        has_unprofiled = any(
            any(part["type"] in ("audio", "av") for part in r["student_content"])
            for r in pass_items
        )
        round_idx = 0
        while sm.has_pending():
            requests = sm.current_requests()
            max_prompt = max(
                expected_prompt_len(
                    prompter = prompter,
                    ids = req["prompt_token_ids"],
                    content = by_id[req["sample_id"]]["student_content"],
                )
                for req in requests
            )
            settings = {
                "max_tokens": int(args.max_tokens),
                "stop_token_ids": stop_ids,
                "gpu_memory_utilization": float(args.gpu_memory_utilization),
                "max_model_len": min(262144, max_prompt + int(args.max_tokens) + 32),
                "max_num_seqs": 64,
                "max_num_batched_tokens": 16384,
                "inflight_factor": 1.25,
                "max_inflight": 16,
                "seed": SEED_T86,
                "log_every": 30.0,
                "limit_mm_per_prompt": limits,
                "mm_processor_kwargs": {"cap_pixels_per_frame": True} if limits["video"] > 0 else {},
                "skip_mm_profiling": has_unprofiled or limits["audio"] > 0 or limits["av"] > 0,
                "return_prompt_ids": False,
                "loop_check_every": selfplay.LOOP_CHECK_EVERY,
                "loop_near_wait": selfplay.LOOP_NEAR_WAIT,
                "temperature": pass_sampling["temperature"],
                "top_p": pass_sampling["top_p"],
                "top_k": pass_sampling["top_k"],
                "min_p": pass_sampling["min_p"],
                "presence_penalty": pass_sampling["presence_penalty"],
                "repetition_penalty": pass_sampling["repetition_penalty"],
            }
            if args.llm_repeat_detection:
                settings["llm_repeat"] = {
                    "start": selfplay.LLM_REPEAT_START,
                    "every": selfplay.LLM_REPEAT_EVERY,
                }
            results, _ = mm_vllm.run_mm_job(
                model_path = export_dir,
                requests = requests,
                settings = settings,
                job_dir = args.job_dir / f"{pass_name}-r{round_idx}",
                home = args.docker_home,
                mounts = mounts,
                kind = f"{pass_name}-r{round_idx}",
                label = args.role,
                log = print,
                llm_bridge = llm_bridge,
            )
            by_sid = {req["sample_id"]: results[req["index"]] for req in requests}
            sm.step(results_by_sample_id = by_sid)
            round_idx += 1

        rows = []
        for item in pass_items:
            sid = item["sample_id"]
            clean = sm.clean.get(sid)
            neg = sm.active_neg.get(sid)
            gen_ids = clean["gen_ids"] if clean else (neg["neg_ids"] if neg else [])
            text = prompter.tokenizer.decode(token_ids = gen_ids, skip_special_tokens = True)
            seed_ids = seed_prefixes.get(sid, [])
            rows.append({
                "sample_id": sid,
                "task_group": item["task_group"],
                "modality": item["modality"],
                "lang": item["lang"],
                "role": args.role,
                "thinking": bool(item.get("thinking", True)),
                "seed_think_prefix": bool(item.get("seed_think_prefix", False)),
                "seed_prefix_len": len(seed_ids),
                "prefix_preserved": gen_ids[: len(seed_ids)] == seed_ids if seed_ids else True,
                "answer_text": text,
                "assistant_token_ids": gen_ids,
                "gen_tokens": len(gen_ids),
                "status": "clean" if clean else "dropped",
                "attempts": clean["attempts"] if clean else (args.max_resamples + 1),
                "loop_triggered": neg is not None,
                "loop_path": neg["path"] if neg else None,
                "drop_reason": sm.dropped.get(sid),
            })
        return rows, sm

    try:
        if args.role == "teacher":
            # 同一批在单次 vLLM 引擎中并跑前缀对齐（OPD 实际打分轨迹）与无前缀自由思考对照
            both_rows, _ = run_pass(
                pass_items = work_items,
                pass_sampling = sampling,
                pass_name = "t86-teacher-think",
                use_prefixes = True,
            )
            by_work = {r["sample_id"]: r for r in both_rows}
            out_rows = [
                {**by_work[f"{it['sample_id']}__seeded"], "sample_id": it["sample_id"], "teacher_variant": "seeded"}
                for it in items
            ]
            unseeded_rows = [
                {**by_work[f"{it['sample_id']}__unseeded"], "sample_id": it["sample_id"], "teacher_variant": "unseeded"}
                for it in items
            ]
            write_jsonl(path = args.out_jsonl, rows = out_rows)
            write_jsonl(path = args.out_jsonl.parent / "answers_teacher_unseeded.jsonl", rows = unseeded_rows)
            if args.also_nothink_5a:
                nt_items = [
                    {
                        **r,
                        "thinking": False,
                        "seed_think_prefix": False,
                        "system": r.get("teacher_system"),
                        "student_content": r["teacher_content"],
                    }
                    for r in items
                    if r["task_group"] == "5A"
                ]
                nt_rows, _ = run_pass(
                    pass_items = nt_items,
                    pass_sampling = selfplay.ANSWER_SAMPLING["text_nothink"],
                    pass_name = "t86-teacher-5a-nothink",
                    use_prefixes = False,
                )
                write_jsonl(path = args.out_jsonl.parent / "answers_teacher_5a_nothink.jsonl", rows = nt_rows)
        else:
            out_rows, sm = run_pass(
                pass_items = work_items,
                pass_sampling = sampling,
                pass_name = f"t86-{args.role}",
                use_prefixes = True,
            )
            write_jsonl(path = args.out_jsonl, rows = out_rows)
            raw_out = args.out_jsonl.parent / "student_rollout"
            raw_out.mkdir(parents = True, exist_ok = True)
            save_rollout_outputs(
                out_dir = raw_out,
                items_by_id = {r["sample_id"]: r for r in work_items},
                state_machine = sm,
            )
    finally:
        if Path(export_dir).exists():
            mm_vllm.remove_export(export_dir = export_dir, log = print)

    summary = {"role": args.role, "total": len(out_rows), "clean": sum(1 for r in out_rows if r["status"] == "clean")}
    print(json.dumps(obj = summary, ensure_ascii = False))
    return summary


def inspect_causal_think_format(raw_text: str) -> dict:
    """解析回答里的 <think> 部分，检查是否含 1. [t0, t1): 格式、时间戳单调性以及双口径穿帮/破功情况。"""
    text = str(raw_text or "")
    body, closed = mm_score.strip_think(text = text)
    think_body = text
    if "</think>" in text:
        think_body = text.split("</think>", 1)[0]
    think_body = think_body.replace("<think>", "").strip()

    parsed = []
    for line in think_body.splitlines():
        m = _THINK_LINE_RE.match(string = line)
        if m is not None:
            parsed.append({
                "idx": int(m.group(1)),
                "t0": float(m.group(2)),
                "t1": float(m.group(3)),
                "text": m.group(4).strip(),
            })

    has_format = len(parsed) >= 2
    monotonic = False
    if has_format:
        monotonic = True
        prev_t1 = -1.0
        prev_t0 = -1.0
        for seg in parsed:
            if seg["t1"] <= seg["t0"] or seg["t0"] < 0.0:
                monotonic = False
                break
            if seg["t0"] < prev_t0 - 1e-6 or seg["t0"] < prev_t1 - 1e-6:
                monotonic = False
                break
            prev_t0 = seg["t0"]
            prev_t1 = seg["t1"]

    answer_leak_hit = _TEACHER_LEAK_RE.search(string = body) is not None
    think_leak_hit = _TEACHER_LEAK_RE.search(string = think_body) is not None
    leak_hit = answer_leak_hit or think_leak_hit

    strict_answer_terms = _find_strict_break_terms(text = body)
    strict_think_terms = _find_strict_break_terms(text = think_body)
    strict_answer_break_hit = len(strict_answer_terms) > 0
    strict_think_break_hit = len(strict_think_terms) > 0
    strict_break_hit = strict_answer_break_hit or strict_think_break_hit
    return {
        "think_body": think_body,
        "answer_body": body,
        "think_closed": bool(closed),
        "parsed_segments": parsed,
        "has_format": has_format,
        "monotonic": monotonic,
        "answer_leak_hit": answer_leak_hit,
        "think_leak_hit": think_leak_hit,
        "leak_hit": leak_hit,
        "strict_answer_break_hit": strict_answer_break_hit,
        "strict_think_break_hit": strict_think_break_hit,
        "strict_break_hit": strict_break_hit,
        "strict_answer_break_terms": strict_answer_terms,
        "strict_think_break_terms": strict_think_terms,
    }


def evaluate_5b_coverage(prompt_row: dict, parsed: dict) -> dict:
    """检验 5B 跨边界完整句 [t_a, t_b) 在思考中的时间段定位与最终概括的内容覆盖情况。"""
    t_a = float(prompt_row["t_a"])
    t_b = float(prompt_row["t_b"])
    segs = parsed["parsed_segments"]
    think_covers_envelope = False
    if segs:
        min_t0 = min(s["t0"] for s in segs)
        max_t1 = max(s["t1"] for s in segs)
        think_covers_envelope = (min_t0 <= t_a + 0.5) and (max_t1 >= t_b - 0.5)

    # 在思考中也检查是否显式写出 [t_a, t_b) 边界
    think_mentions_bounds = (f"{t_a:.1f}" in parsed["think_body"]) and (f"{t_b:.1f}" in parsed["think_body"])
    body = parsed["answer_body"].strip()
    body_units = makesense_ts.units(text = body, lang = str(prompt_row["lang"]))
    env_units = makesense_ts.units(text = str(prompt_row.get("envelope_text") or ""), lang = str(prompt_row["lang"]))
    overlap_ratio = 0.0
    if env_units and body_units:
        body_set = set(body_units)
        hits = sum(1 for u in env_units if u in body_set)
        overlap_ratio = hits / len(env_units)

    summary_valid = (len(body_units) >= 8) and (not parsed["leak_hit"]) and parsed["think_closed"]
    return {
        "think_covers_envelope": bool(think_covers_envelope),
        "think_mentions_bounds": bool(think_mentions_bounds),
        "body_units": len(body_units),
        "unit_overlap_ratio": round(number = overlap_ratio, ndigits = 3),
        "summary_valid": bool(summary_valid),
        "covered": bool(summary_valid and (think_covers_envelope or think_mentions_bounds)),
    }


def compute_t86_metrics(
    prompt_rows: list[dict],
    teacher_rows: list[dict],
    teacher_unseeded_rows: list[dict] | None = None,
    teacher_nothink_rows: list[dict] | None = None,
    student_rows: list[dict] | None = None,
) -> dict:
    """计算 #86 教师优先（前缀对齐 + 无前缀对照）与学生对照双口径穿帮/破功全部质检指标。"""
    p_by_id = {r["sample_id"]: r for r in prompt_rows}

    def summarize_role(ans_rows: list[dict]) -> dict:
        n = len(ans_rows)
        if n == 0:
            return {"total": 0}
        closed_cnt = 0
        fmt_cnt = 0
        mono_cnt = 0
        ans_leak_cnt = 0
        think_leak_cnt = 0
        leak_cnt = 0
        strict_ans_cnt = 0
        strict_think_cnt = 0
        strict_cnt = 0
        strict_terms_counter: Counter[str] = Counter()
        loop_counts = Counter()
        ts_5a = Counter()
        cov_5b_cnt = 0
        cov_5b_total = 0
        details = {}
        for arow in ans_rows:
            sid = arow["sample_id"]
            prow = p_by_id[sid]
            parsed = inspect_causal_think_format(raw_text = arow.get("answer_text") or "")
            if parsed["think_closed"]:
                closed_cnt += 1
            if parsed["has_format"]:
                fmt_cnt += 1
            if parsed["monotonic"]:
                mono_cnt += 1
            if parsed["answer_leak_hit"]:
                ans_leak_cnt += 1
            if parsed["think_leak_hit"]:
                think_leak_cnt += 1
            if parsed["leak_hit"]:
                leak_cnt += 1
            if parsed["strict_answer_break_hit"]:
                strict_ans_cnt += 1
            if parsed["strict_think_break_hit"]:
                strict_think_cnt += 1
            if parsed["strict_break_hit"]:
                strict_cnt += 1
            for term in parsed["strict_answer_break_terms"] + parsed["strict_think_break_terms"]:
                strict_terms_counter[term.lower()] += 1
            if arow.get("loop_triggered"):
                loop_counts[str(arow.get("loop_path") or "other")] += 1

            item_detail = {
                "think_closed": parsed["think_closed"],
                "has_format": parsed["has_format"],
                "monotonic": parsed["monotonic"],
                "answer_leak_hit": parsed["answer_leak_hit"],
                "think_leak_hit": parsed["think_leak_hit"],
                "leak_hit": parsed["leak_hit"],
                "strict_answer_break_hit": parsed["strict_answer_break_hit"],
                "strict_think_break_hit": parsed["strict_think_break_hit"],
                "strict_break_hit": parsed["strict_break_hit"],
                "strict_answer_break_terms": parsed["strict_answer_break_terms"],
                "strict_think_break_terms": parsed["strict_think_break_terms"],
                "think_body": parsed["think_body"],
                "answer_body": parsed["answer_body"],
            }
            if prow["task_group"] == "5A" and prow.get("q"):
                verdict = makesense_ts.judge(
                    q = prow["q"],
                    lang = str(prow["lang"]),
                    hypothesis = parsed["answer_body"],
                    tau = makesense_ts.BOUNDARY_TOLERANCE,
                )
                ts_5a[verdict["outcome"]] += 1
                item_detail["verdict_5a"] = verdict
            elif prow["task_group"] == "5B":
                cov_5b_total += 1
                ev5b = evaluate_5b_coverage(prompt_row = prow, parsed = parsed)
                if ev5b["covered"]:
                    cov_5b_cnt += 1
                item_detail["eval_5b"] = ev5b
            details[sid] = item_detail

        n_5a = sum(ts_5a.values())
        return {
            "total": n,
            "think_closed": closed_cnt,
            "think_close_rate": round(number = closed_cnt / n, ndigits = 4),
            "format_ok": fmt_cnt,
            "format_rate": round(number = fmt_cnt / n, ndigits = 4),
            "monotonic_ok": mono_cnt,
            "monotonic_rate": round(number = mono_cnt / n, ndigits = 4),
            "answer_leak_hits": ans_leak_cnt,
            "answer_leak_rate": round(number = ans_leak_cnt / n, ndigits = 4),
            "think_leak_hits": think_leak_cnt,
            "think_leak_rate": round(number = think_leak_cnt / n, ndigits = 4),
            "leak_hits": leak_cnt,
            "leak_rate": round(number = leak_cnt / n, ndigits = 4),
            "strict_answer_break_hits": strict_ans_cnt,
            "strict_answer_break_rate": round(number = strict_ans_cnt / n, ndigits = 4),
            "strict_think_break_hits": strict_think_cnt,
            "strict_think_break_rate": round(number = strict_think_cnt / n, ndigits = 4),
            "strict_break_hits": strict_cnt,
            "strict_break_rate": round(number = strict_cnt / n, ndigits = 4),
            "strict_break_matched_terms": dict(strict_terms_counter.most_common()),
            "loops": {
                "total": sum(loop_counts.values()),
                "A": loop_counts["A"],
                "B": loop_counts["B"],
                "C": loop_counts["C"],
                "rate": round(number = sum(loop_counts.values()) / n, ndigits = 4),
            },
            "5A_makesense_ts": {
                "total": n_5a,
                "ok": ts_5a["ok"],
                "leak": ts_5a["leak"],
                "miss": ts_5a["miss"],
                "ok_rate": round(number = ts_5a["ok"] / n_5a, ndigits = 4) if n_5a else 0.0,
            },
            "5B_envelope_coverage": {
                "total": cov_5b_total,
                "covered": cov_5b_cnt,
                "coverage_rate": round(number = cov_5b_cnt / cov_5b_total, ndigits = 4) if cov_5b_total else 0.0,
            },
            "_details": details,
        }

    teacher_stats = summarize_role(ans_rows = teacher_rows)
    teacher_unseeded_stats = summarize_role(ans_rows = teacher_unseeded_rows or [])
    student_all = summarize_role(ans_rows = student_rows or [])
    student_prefixed = summarize_role(ans_rows = [r for r in (student_rows or []) if r.get("seed_think_prefix")])
    student_bare = summarize_role(ans_rows = [r for r in (student_rows or []) if not r.get("seed_think_prefix")])

    nothink_5a = {}
    if teacher_nothink_rows:
        nt_c = Counter()
        for r in teacher_nothink_rows:
            prow = p_by_id[r["sample_id"]]
            v = makesense_ts.judge(
                q = prow["q"],
                lang = str(prow["lang"]),
                hypothesis = str(r.get("answer_text") or ""),
                tau = makesense_ts.BOUNDARY_TOLERANCE,
            )
            nt_c[v["outcome"]] += 1
        n_nt = sum(nt_c.values())
        nothink_5a = {
            "total": n_nt,
            "ok": nt_c["ok"],
            "leak": nt_c["leak"],
            "miss": nt_c["miss"],
            "ok_rate": round(number = nt_c["ok"] / n_nt, ndigits = 4) if n_nt else 0.0,
        }

    return {
        "total_prompts": len(prompt_rows),
        "teacher": {k: v for k, v in teacher_stats.items() if k != "_details"},
        "teacher_unseeded": {k: v for k, v in teacher_unseeded_stats.items() if k != "_details"},
        "teacher_5a_nothink": nothink_5a,
        "student": {k: v for k, v in student_all.items() if k != "_details"},
        "student_prefixed": {k: v for k, v in student_prefixed.items() if k != "_details"},
        "student_bare": {k: v for k, v in student_bare.items() if k != "_details"},
        "_teacher_details": teacher_stats.get("_details", {}),
        "_teacher_unseeded_details": teacher_unseeded_stats.get("_details", {}),
        "_student_details": student_all.get("_details", {}),
    }


def _t86_timeline_html(row: dict) -> str:
    dur = max(float(row.get("duration_s") or 1.0), 0.1)
    if row["task_group"] == "5A":
        tx = float(row["tx"])
        ty = float(row["ty"])
        lp = round(number = 100.0 * tx / dur, ndigits = 2)
        wp = max(2.0, round(number = 100.0 * (ty - tx) / dur, ndigits = 2))
        return (
            f'<div class="tl-wrap"><div class="tl-label">5A 提问窗口 [{tx:.1f}s, {ty:.1f}s) / 总长 {dur:.1f}s</div>'
            f'<div class="tl-bar"><div class="tl-win" style="left:{lp}%;width:{wp}%"></div></div></div>'
        )
    qs, qe = float(row["query_start"]), float(row["query_end"])
    ta, tb = float(row["t_a"]), float(row["t_b"])
    env_l = round(number = 100.0 * ta / dur, ndigits = 2)
    env_w = max(2.0, round(number = 100.0 * (tb - ta) / dur, ndigits = 2))
    q_l = round(number = 100.0 * qs / dur, ndigits = 2)
    q_w = max(2.0, round(number = 100.0 * (qe - qs) / dur, ndigits = 2))
    return (
        f'<div class="tl-wrap"><div class="tl-label">5B 提问 [{qs:.1f}s, {qe:.1f}s]（蓝） vs 完整句包络 [{ta:.1f}s, {tb:.1f})（浅蓝） / 总长 {dur:.1f}s</div>'
        f'<div class="tl-bar">'
        f'<div class="tl-env" style="left:{env_l}%;width:{env_w}%"></div>'
        f'<div class="tl-win" style="left:{q_l}%;width:{q_w}%"></div>'
        f'</div></div>'
    )


def _fmt_pct(val: float | None) -> str:
    return f"{val:.1%}" if isinstance(val, (int, float)) else "-"


def _format_student_content_summary(row: dict) -> str:
    """将 student_content 中的媒体路径与提问拼成直观可读的多行输入摘要。"""
    lines: list[str] = []
    for part in row.get("student_content") or []:
        ptype = part.get("type")
        if ptype == "audio":
            lines.append(f"[audio] {part.get('path')}")
        elif ptype == "av":
            prep = part.get("prep") or {}
            lines.append(f"[av] {part.get('path')} (frames={prep.get('frames')}, audio={prep.get('audio')})")
        elif ptype == "text":
            lines.append(f"[text] {part.get('text')}")
        else:
            lines.append(f"[{ptype}] {json.dumps(obj = part, ensure_ascii = False)}")
    return "\n".join(lines)


def _build_version_comparison_html(comparison_versions: list[tuple[str, dict]] | None) -> str:
    """当存在 V1/V2 历史指标 JSON 时，渲染 V1 vs V2 vs V3 三版教师核心指标对比表。"""
    if not comparison_versions or len(comparison_versions) < 2:
        return ""
    rows_html: list[str] = []
    for label, m in comparison_versions:
        nt = m.get("teacher_5a_nothink") or {}
        nt_str = f"{_fmt_pct(nt.get('ok_rate'))} ({nt.get('ok', 0)}/{nt.get('total', 0)})" if nt else "-"
        for sub_label, key in (("前缀对齐 think", "teacher"), ("无前缀自由 think", "teacher_unseeded")):
            s = m.get(key) or {}
            if not s or not s.get("total"):
                continue
            strict_str = (
                f"{_fmt_pct(s.get('strict_answer_break_rate'))} / {_fmt_pct(s.get('strict_think_break_rate'))}"
                if "strict_answer_break_rate" in s
                else "-"
            )
            rows_html.append(
                f"<tr>"
                f"<td><strong>{html.escape(label)}</strong> · {sub_label}</td>"
                f"<td>{s.get('total', 0)}</td>"
                f"<td>{_fmt_pct(s.get('think_close_rate'))}</td>"
                f"<td>{_fmt_pct(s.get('format_rate'))}</td>"
                f"<td>{_fmt_pct(s.get('monotonic_rate'))}</td>"
                f"<td>{_fmt_pct(s.get('answer_leak_rate'))} / {_fmt_pct(s.get('think_leak_rate'))}</td>"
                f"<td>{strict_str}</td>"
                f"<td>{_fmt_pct((s.get('loops') or {}).get('rate'))}</td>"
                f"<td>{_fmt_pct((s.get('5A_makesense_ts') or {}).get('ok_rate'))}</td>"
                f"<td>{_fmt_pct((s.get('5B_envelope_coverage') or {}).get('coverage_rate'))}</td>"
                f"<td>{nt_str if key == 'teacher' else '-'}</td>"
                f"</tr>"
            )
    if not rows_html:
        return ""
    return (
        '<div class="panel">'
        '<div class="panel-title">V1（Heard segments） vs V2（直白你听到的内容） vs V3（角色扮演）三版教师指标对比</div>'
        '<table>'
        '<thead><tr><th>版本 · 轨道</th><th>条数</th><th>&lt;/think&gt; 闭合</th><th>1. [t0, t1): 格式</th>'
        '<th>单调合规</th><th>旧口径 回答/思考穿帮</th><th>严苛全口径 回答/思考破功</th>'
        '<th>循环率</th><th>5A makesense_ts</th><th>5B 跨边界覆盖</th><th>5A 非思考</th></tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody>'
        '</table>'
        '</div>'
    )


def _load_comparison_versions(
    prompts_path: Path,
    out_json: Path | None,
    current_metrics: dict,
) -> list[tuple[str, dict]] | None:
    """自动探测同目录下的 V1 / V2 历史指标文件，存在时组装三方对比列表。"""
    search_dirs: list[Path] = []
    if out_json is not None:
        search_dirs.append(Path(out_json).parent)
    if prompts_path.parent not in search_dirs:
        search_dirs.append(prompts_path.parent)

    v1_data: dict | None = None
    v2_data: dict | None = None
    for d in search_dirs:
        p1 = d / "qc_causal_30_metrics_v1.json"
        p2 = d / "qc_causal_30_metrics_v2.json"
        if v1_data is None and p1.exists():
            v1_data = json.loads(s = p1.read_text(encoding = "utf-8"))
        if v2_data is None and p2.exists():
            v2_data = json.loads(s = p2.read_text(encoding = "utf-8"))
    if v1_data is None and v2_data is None:
        return None
    versions: list[tuple[str, dict]] = []
    if v1_data is not None:
        versions.append(("V1（Heard segments）", v1_data))
    if v2_data is not None:
        versions.append(("V2（直白你听到的内容）", v2_data))
    versions.append(("V3（角色扮演 · 当前）", current_metrics))
    return versions


def render_t86_html_dashboard(
    metrics: dict,
    prompt_rows: list[dict],
    teacher_rows: list[dict],
    student_rows: list[dict],
    out_html: Path,
    teacher_unseeded_rows: list[dict] | None = None,
    comparison_versions: list[tuple[str, dict]] | None = None,
) -> Path:
    """生成教师优先、含 V1/V2/V3 对比与逐题完整输入/双口径穿帮高亮的 #86 30 条离线 HTML 看板。"""
    t_by_id = {r["sample_id"]: r for r in teacher_rows}
    tu_by_id = {r["sample_id"]: r for r in (teacher_unseeded_rows or [])}
    s_by_id = {r["sample_id"]: r for r in student_rows}
    t_det = metrics.get("_teacher_details", {})
    tu_det = metrics.get("_teacher_unseeded_details", {})
    s_det = metrics.get("_student_details", {})

    cards = []
    for prow in prompt_rows:
        sid = prow["sample_id"]
        grp = prow["task_group"]
        mod = prow["modality"]
        lang = str(prow["lang"])
        trow = t_by_id.get(sid)
        turow = tu_by_id.get(sid)
        srow = s_by_id.get(sid)
        td = t_det.get(sid, {})
        tud = tu_det.get(sid, {})
        sd = s_det.get(sid, {})

        thumb = qc_dashboard._thumbnail_data_uri(row = prow)
        thumb_html = f'<img class="thumb" src="{thumb}" alt="{html.escape(sid)}" />' if thumb else ""
        tl_html = _t86_timeline_html(row = prow)

        is_anomaly = False
        badges = [
            f'<span class="badge grp">{html.escape(grp)}</span>',
            f'<span class="badge mod">{html.escape("audio（现状 A）" if mod == "audio" else "av（有声视频）")}</span>',
            f'<span class="badge lang">{html.escape(lang)}</span>',
            f'<span class="badge dur">{float(prow["duration_s"]):.1f}s</span>',
        ]
        if prow.get("seed_think_prefix"):
            badges.append('<span class="badge pref">学生: 前缀引导</span>')
        else:
            badges.append('<span class="badge bare">学生: 纯裸题</span>')

        if td:
            if td.get("answer_leak_hit"):
                is_anomaly = True
                badges.append('<span class="badge bad">旧口径回答穿帮</span>')
            elif td.get("think_leak_hit"):
                badges.append('<span class="badge warn">旧口径思考穿帮词</span>')
            if td.get("strict_answer_break_hit"):
                is_anomaly = True
                terms = ", ".join(td.get("strict_answer_break_terms") or [])
                badges.append(f'<span class="badge bad">严苛回答破功 ({html.escape(terms)})</span>')
            elif td.get("strict_think_break_hit"):
                terms = ", ".join(td.get("strict_think_break_terms") or [])
                badges.append(f'<span class="badge warn">严苛思考破功 ({html.escape(terms)})</span>')
            if not td.get("monotonic"):
                is_anomaly = True
                badges.append('<span class="badge warn">时间未单调</span>')
            if not td.get("think_closed"):
                is_anomaly = True
                badges.append('<span class="badge bad">思考未闭合</span>')
            if grp == "5A" and td.get("verdict_5a"):
                oc = td["verdict_5a"]["outcome"]
                if oc != "ok":
                    is_anomaly = True
                badges.append(f'<span class="badge ts-{oc}">教师 5A: {oc}</span>')
            elif grp == "5B" and td.get("eval_5b"):
                cov = td["eval_5b"]["covered"]
                if not cov:
                    is_anomaly = True
                badges.append(f'<span class="badge {"ts-ok" if cov else "ts-miss"}">教师 5B 包络: {"覆盖" if cov else "不足"}</span>')

        ref_text = prow["window_text"] if grp == "5A" else prow["envelope_text"]
        ref_label = "5A 参考逐字窗口" if grp == "5A" else f"5B 最小完整句包络 [{prow['t_a']:.1f}s, {prow['t_b']:.1f})"

        teacher_sys_text = str(prow.get("teacher_system") or "")
        teacher_usr_text = "\n".join(str(p.get("text") or "") for p in (prow.get("teacher_content") or []))
        teacher_prefix_text = THINK_SEED_PREFIXES.get(lang, THINK_SEED_PREFIXES["en"])
        student_sys_text = str(prow.get("system")) if prow.get("system") else "(None / 默认系统提示)"
        student_usr_summary = _format_student_content_summary(row = prow)
        student_prefix_text = teacher_prefix_text if prow.get("seed_think_prefix") else "(无，纯裸题)"

        inputs_block = (
            f'<div class="input-panel">'
            f'<div class="input-title">完整输入（System Prompt + User Input + 预填前缀）</div>'
            f'<div class="input-grid">'
            f'<div>'
            f'<div class="sub-label">Teacher System Prompt（特权教师）：</div>'
            f'<pre class="prompt-pre">{html.escape(teacher_sys_text)}</pre>'
            f'<div class="sub-label">Teacher 预填 &lt;think&gt; 首行前缀（前缀对齐轨道启用 / 无前缀对照省略）：</div>'
            f'<pre class="prefix-pre">{html.escape(teacher_prefix_text)}</pre>'
            f'</div>'
            f'<div>'
            f'<div class="sub-label">Teacher User Input（特权教师）：</div>'
            f'<pre class="prompt-pre">{html.escape(teacher_usr_text)}</pre>'
            f'<div class="sub-label">Student 输入（System / 模态路径 + 问题 / 预填前缀）：</div>'
            f'<pre class="prefix-pre">System: {html.escape(student_sys_text)}\n'
            f'User:\n{html.escape(student_usr_summary)}\n'
            f'Seed &lt;think&gt; Prefix: {html.escape(student_prefix_text)}</pre>'
            f'</div>'
            f'</div>'
            f'</div>'
        )

        teacher_block = ""
        if trow:
            think_html = _highlight_strict_breaks(text = td.get("think_body") or "")
            ans_html = _highlight_strict_breaks(text = td.get("answer_body") or "")
            teacher_block = (
                f'<div class="teacher-box">'
                f'<div class="box-title">特权教师 原始 Qwen3.5-2B（前缀对齐 · OPD 打分轨迹 · {trow.get("gen_tokens", 0)} tok · {html.escape(str(trow.get("status")))}）</div>'
                f'<div class="sub-label">0.1s 因果推理过程：</div>'
                f'<pre class="think-pre">{think_html}</pre>'
                f'<div class="sub-label">最终回答：</div>'
                f'<pre class="ans-pre">{ans_html}</pre>'
                f'</div>'
            )

        teacher_unseeded_block = ""
        if turow:
            tu_extra = f" · 5A={tud['verdict_5a']['outcome']}" if (grp == "5A" and tud.get("verdict_5a")) else ""
            tu_strict = ""
            if tud.get("strict_break_hit"):
                tu_terms = ", ".join((tud.get("strict_answer_break_terms") or []) + (tud.get("strict_think_break_terms") or []))
                tu_strict = f" · 严苛破功=[{tu_terms}]"
            teacher_unseeded_block = (
                f'<details class="student-box"><summary>'
                f'特权教师对照（无前缀自由思考 · {turow.get("gen_tokens", 0)} tok · 单调={tud.get("monotonic")} · {html.escape(str(turow.get("status")))}{html.escape(tu_extra)}{html.escape(tu_strict)}）'
                f'</summary>'
                f'<pre>{_highlight_strict_breaks(text = str(turow.get("answer_text") or ""))}</pre>'
                f'</details>'
            )

        student_block = ""
        if srow:
            s_tag = f"前缀 {srow.get('seed_prefix_len', 0)} tok" if srow.get("seed_think_prefix") else "裸题"
            s_ts = ""
            if grp == "5A" and sd.get("verdict_5a"):
                s_ts = f" · 5A={sd['verdict_5a']['outcome']}"
            student_block = (
                f'<details class="student-box"><summary>'
                f'学生 #80 原始分布对照（{s_tag} · {srow.get("gen_tokens", 0)} tok · {html.escape(str(srow.get("status")))}{s_ts}）'
                f'</summary>'
                f'<pre>{_highlight_strict_breaks(text = str(srow.get("answer_text") or ""))}</pre>'
                f'</details>'
            )

        cards.append(
            f'<div class="card" data-group="{grp}" data-modality="{mod}" data-anomaly="{"1" if is_anomaly else "0"}">'
            f'<div class="card-head"><strong>{html.escape(sid)}</strong> {" ".join(badges)}</div>'
            f'<div class="card-body">{thumb_html}<div class="card-text">{tl_html}'
            f'<div class="meta-line">来源：{html.escape(str(prow.get("source")))} / {html.escape(str(prow.get("clip_id") or prow.get("v2b_sample_id") or ""))} · origin_shift={prow.get("origin_shift_s", 0.0)}s</div>'
            f'<div class="q-text">提问：{html.escape(prow["question"])}</div>'
            f'{inputs_block}'
            f'<details class="truth-box"><summary>{html.escape(ref_label)} 与 0.1s 因果真值分段表</summary>'
            f'<div class="ref-target">{html.escape(ref_text)}</div>'
            f'<pre>{html.escape(prow["causal_table_text"])}</pre></details>'
            f'{teacher_block}{teacher_unseeded_block}{student_block}'
            f'</div></div></div>'
        )

    t = metrics["teacher"]
    tu = metrics.get("teacher_unseeded") or {}
    s_all = metrics["student"]
    s_pre = metrics["student_prefixed"]
    s_bare = metrics["student_bare"]
    nt_5a = metrics.get("teacher_5a_nothink") or {}

    nt_note = f"（非思考对照 {nt_5a['ok']}/{nt_5a['total']} = {nt_5a['ok_rate']:.1%}）" if nt_5a else ""
    t_terms = ", ".join(f"{k}×{v}" for k, v in (t.get("strict_break_matched_terms") or {}).items()) or "无"
    tu_terms = ", ".join(f"{k}×{v}" for k, v in (tu.get("strict_break_matched_terms") or {}).items()) or "无"
    version_cmp_html = _build_version_comparison_html(comparison_versions = comparison_versions)

    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>T86 现状 A 下 0.1s 因果 &lt;think&gt; 与 5A/5B 30 条抽检看板</title>
<style>
body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #f8fafc; color: #0f172a; }}
h1 {{ margin: 0 0 8px; font-size: 22px; }}
.subtitle {{ color: #475569; font-size: 13px; margin-bottom: 18px; }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 18px; }}
.kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px; }}
.kpi-title {{ font-size: 12px; color: #64748b; margin-bottom: 4px; }}
.kpi-val {{ font-size: 22px; font-weight: 700; color: #0f172a; }}
.kpi-sub {{ font-size: 12px; color: #475569; margin-top: 4px; }}
.panel {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px; margin-bottom: 16px; }}
.panel-title {{ font-size: 14px; font-weight: 700; color: #0f172a; margin-bottom: 10px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th, td {{ border-bottom: 1px solid #e2e8f0; padding: 7px 8px; text-align: left; }}
.filters {{ margin: 14px 0; display: flex; gap: 8px; flex-wrap: wrap; }}
button {{ padding: 6px 12px; border-radius: 6px; border: 1px solid #cbd5e1; background: #fff; cursor: pointer; font-size: 13px; }}
button.active {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
.card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px; margin-bottom: 12px; }}
.card-head {{ display: flex; align-items: center; gap: 6px; margin-bottom: 8px; flex-wrap: wrap; }}
.card-body {{ display: flex; gap: 14px; align-items: flex-start; }}
.card-text {{ flex: 1; min-width: 0; }}
.thumb {{ max-width: 220px; max-height: 150px; border-radius: 6px; border: 1px solid #cbd5e1; background: #000; object-fit: contain; }}
.badge {{ font-size: 11px; padding: 2px 7px; border-radius: 999px; background: #e2e8f0; color: #334155; }}
.badge.grp {{ background: #dbeafe; color: #1e40af; }}
.badge.mod {{ background: #e0e7ff; color: #3730a3; }}
.badge.lang {{ background: #dcfce7; color: #166534; }}
.badge.pref {{ background: #fef3c7; color: #92400e; }}
.badge.ts-ok {{ background: #dcfce7; color: #166534; }}
.badge.ts-leak, .badge.warn {{ background: #fef3c7; color: #92400e; }}
.badge.ts-miss, .badge.bad {{ background: #fee2e2; color: #991b1b; }}
.tl-wrap {{ margin-bottom: 8px; }}
.tl-label {{ font-size: 12px; color: #475569; margin-bottom: 3px; }}
.tl-bar {{ position: relative; height: 10px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }}
.tl-env {{ position: absolute; top: 0; bottom: 0; background: #93c5fd; }}
.tl-win {{ position: absolute; top: 0; bottom: 0; background: #1d4ed8; }}
.meta-line {{ font-size: 12px; color: #64748b; margin-bottom: 6px; }}
.q-text {{ font-size: 14px; font-weight: 600; margin-bottom: 8px; }}
.input-panel {{ border: 1px solid #cbd5e1; background: #f8fafc; border-radius: 8px; padding: 10px; margin-bottom: 8px; }}
.input-title {{ font-size: 13px; font-weight: 700; color: #0f172a; margin-bottom: 6px; }}
.input-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 10px; }}
.prompt-pre {{ max-height: 220px; border-color: #cbd5e1; background: #fff; }}
.prefix-pre {{ max-height: 140px; border-color: #cbd5e1; background: #f1f5f9; }}
.teacher-box {{ border: 1px solid #bfdbfe; background: #eff6ff; border-radius: 8px; padding: 10px; margin-top: 8px; }}
.box-title {{ font-size: 13px; font-weight: 600; color: #1e3a8a; margin-bottom: 6px; }}
.sub-label {{ font-size: 12px; color: #475569; margin: 6px 0 2px; }}
pre {{ white-space: pre-wrap; word-break: break-word; font-size: 12px; margin: 0; max-height: 300px; overflow-y: auto; background: #fff; padding: 8px; border-radius: 6px; border: 1px solid #e2e8f0; }}
.think-pre {{ border-color: #dbeafe; background: #f8fafc; }}
mark.leak-mark {{ background: #fecaca; color: #991b1b; font-weight: 700; padding: 1px 4px; border-radius: 4px; border: 1px solid #ef4444; }}
details.truth-box, details.student-box {{ margin-top: 8px; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px 10px; background: #f8fafc; }}
details summary {{ cursor: pointer; font-size: 12px; font-weight: 600; color: #334155; }}
.ref-target {{ font-size: 12px; margin: 6px 0; padding: 6px; background: #fff; border-left: 3px solid #2563eb; }}
</style>
</head>
<body>
<h1>T86 现状 A 下 0.1s 因果 &lt;think&gt; 与 5A/5B 30 条抽检看板</h1>
<div class="subtitle">重点检验特权教师 原始 Qwen3.5-2B 在前缀对齐（OPD 实际打分轨迹）与无前缀自由思考两种设置下的 0.1s 因果推理、双口径穿帮/破功情况与回答质量，每题首屏原样展示完整 System Prompt、User Input 与预填前缀。</div>

{version_cmp_html}

<div class="kpi-grid">
  <div class="kpi"><div class="kpi-title">教师前缀对齐：格式遵循 / 单调合规</div><div class="kpi-val">{_fmt_pct(t.get("format_rate"))} / {_fmt_pct(t.get("monotonic_rate"))}</div><div class="kpi-sub">无前缀对照：格式 {_fmt_pct(tu.get("format_rate"))} / 单调 {_fmt_pct(tu.get("monotonic_rate"))}</div></div>
  <div class="kpi"><div class="kpi-title">旧口径穿帮（正式回答 / 思考区）</div><div class="kpi-val">{_fmt_pct(t.get("answer_leak_rate"))} / {_fmt_pct(t.get("think_leak_rate"))}</div><div class="kpi-sub">回答 {t.get("answer_leak_hits", 0)}/{t.get("total", 0)} · 思考 {t.get("think_leak_hits", 0)}/{t.get("total", 0)}（无前缀 {_fmt_pct(tu.get("answer_leak_rate"))} / {_fmt_pct(tu.get("think_leak_rate"))}）</div></div>
  <div class="kpi"><div class="kpi-title">严苛角色扮演破功（正式回答 / 思考区）</div><div class="kpi-val">{_fmt_pct(t.get("strict_answer_break_rate"))} / {_fmt_pct(t.get("strict_think_break_rate"))}</div><div class="kpi-sub">命中词（前缀）：{html.escape(t_terms)}；无前缀：{_fmt_pct(tu.get("strict_answer_break_rate"))} / {_fmt_pct(tu.get("strict_think_break_rate"))}（{html.escape(tu_terms)}）</div></div>
  <div class="kpi"><div class="kpi-title">教师 &lt;/think&gt; 闭合率 / 循环率</div><div class="kpi-val">{_fmt_pct(t.get("think_close_rate"))} / {_fmt_pct(t.get("loops", {}).get("rate"))}</div><div class="kpi-sub">闭合 {t.get("think_closed", 0)}/{t.get("total", 0)} · 循环 A:{t.get("loops", {}).get("A", 0)}/B:{t.get("loops", {}).get("B", 0)}/C:{t.get("loops", {}).get("C", 0)}</div></div>
  <div class="kpi"><div class="kpi-title">5A 教师 makesense_ts（τ=0.15s）</div><div class="kpi-val">{_fmt_pct(t.get("5A_makesense_ts", {}).get("ok_rate"))}</div><div class="kpi-sub">ok {t.get("5A_makesense_ts", {}).get("ok", 0)} · leak {t.get("5A_makesense_ts", {}).get("leak", 0)} · miss {t.get("5A_makesense_ts", {}).get("miss", 0)} {html.escape(nt_note)}</div></div>
  <div class="kpi"><div class="kpi-title">5B 教师跨边界完整句 [t_a, t_b) 覆盖率</div><div class="kpi-val">{_fmt_pct(t.get("5B_envelope_coverage", {}).get("coverage_rate"))}</div><div class="kpi-sub">覆盖 {t.get("5B_envelope_coverage", {}).get("covered", 0)}/{t.get("5B_envelope_coverage", {}).get("total", 0)}</div></div>
</div>

<div class="panel">
  <div class="panel-title">当前运行（V3 角色扮演）各角色与分组明细</div>
  <table>
    <thead><tr><th>角色 / 分组</th><th>条数</th><th>&lt;/think&gt; 闭合</th><th>1. [t0, t1): 格式</th><th>单调合规</th><th>旧口径 回答/思考穿帮</th><th>严苛全口径 回答/思考破功</th><th>循环率 (A/B/C)</th><th>5A makesense_ts</th><th>5B 跨边界覆盖</th></tr></thead>
    <tbody>
      <tr><td><strong>教师 think（前缀对齐，OPD 轨迹）</strong></td><td>{t.get("total", 0)}</td><td>{_fmt_pct(t.get("think_close_rate"))}</td><td>{_fmt_pct(t.get("format_rate"))}</td><td>{_fmt_pct(t.get("monotonic_rate"))}</td><td>{_fmt_pct(t.get("answer_leak_rate"))} / {_fmt_pct(t.get("think_leak_rate"))}</td><td>{_fmt_pct(t.get("strict_answer_break_rate"))} / {_fmt_pct(t.get("strict_think_break_rate"))}</td><td>{_fmt_pct(t.get("loops", {}).get("rate"))} ({t.get("loops", {}).get("A", 0)}/{t.get("loops", {}).get("B", 0)}/{t.get("loops", {}).get("C", 0)})</td><td>{_fmt_pct(t.get("5A_makesense_ts", {}).get("ok_rate"))}</td><td>{_fmt_pct(t.get("5B_envelope_coverage", {}).get("coverage_rate"))}</td></tr>
      <tr><td>教师 think（无前缀自由思考）</td><td>{tu.get("total", 0)}</td><td>{_fmt_pct(tu.get("think_close_rate"))}</td><td>{_fmt_pct(tu.get("format_rate"))}</td><td>{_fmt_pct(tu.get("monotonic_rate"))}</td><td>{_fmt_pct(tu.get("answer_leak_rate"))} / {_fmt_pct(tu.get("think_leak_rate"))}</td><td>{_fmt_pct(tu.get("strict_answer_break_rate"))} / {_fmt_pct(tu.get("strict_think_break_rate"))}</td><td>{_fmt_pct(tu.get("loops", {}).get("rate"))} ({tu.get("loops", {}).get("A", 0)}/{tu.get("loops", {}).get("B", 0)}/{tu.get("loops", {}).get("C", 0)})</td><td>{_fmt_pct(tu.get("5A_makesense_ts", {}).get("ok_rate"))}</td><td>{_fmt_pct(tu.get("5B_envelope_coverage", {}).get("coverage_rate"))}</td></tr>
      <tr><td>学生 #80 全部（原始分布）</td><td>{s_all.get("total", 0)}</td><td>{_fmt_pct(s_all.get("think_close_rate"))}</td><td>{_fmt_pct(s_all.get("format_rate"))}</td><td>{_fmt_pct(s_all.get("monotonic_rate"))}</td><td>{_fmt_pct(s_all.get("answer_leak_rate"))} / {_fmt_pct(s_all.get("think_leak_rate"))}</td><td>{_fmt_pct(s_all.get("strict_answer_break_rate"))} / {_fmt_pct(s_all.get("strict_think_break_rate"))}</td><td>{_fmt_pct(s_all.get("loops", {}).get("rate"))} ({s_all.get("loops", {}).get("A", 0)}/{s_all.get("loops", {}).get("B", 0)}/{s_all.get("loops", {}).get("C", 0)})</td><td>{_fmt_pct(s_all.get("5A_makesense_ts", {}).get("ok_rate"))}</td><td>{_fmt_pct(s_all.get("5B_envelope_coverage", {}).get("coverage_rate"))}</td></tr>
      <tr><td>学生 #80：前缀引导组</td><td>{s_pre.get("total", 0)}</td><td>{_fmt_pct(s_pre.get("think_close_rate"))}</td><td>{_fmt_pct(s_pre.get("format_rate"))}</td><td>{_fmt_pct(s_pre.get("monotonic_rate"))}</td><td>{_fmt_pct(s_pre.get("answer_leak_rate"))} / {_fmt_pct(s_pre.get("think_leak_rate"))}</td><td>{_fmt_pct(s_pre.get("strict_answer_break_rate"))} / {_fmt_pct(s_pre.get("strict_think_break_rate"))}</td><td>{_fmt_pct(s_pre.get("loops", {}).get("rate"))}</td><td>{_fmt_pct(s_pre.get("5A_makesense_ts", {}).get("ok_rate"))}</td><td>{_fmt_pct(s_pre.get("5B_envelope_coverage", {}).get("coverage_rate"))}</td></tr>
      <tr><td>学生 #80：纯裸题组</td><td>{s_bare.get("total", 0)}</td><td>{_fmt_pct(s_bare.get("think_close_rate"))}</td><td>{_fmt_pct(s_bare.get("format_rate"))}</td><td>{_fmt_pct(s_bare.get("monotonic_rate"))}</td><td>{_fmt_pct(s_bare.get("answer_leak_rate"))} / {_fmt_pct(s_bare.get("think_leak_rate"))}</td><td>{_fmt_pct(s_bare.get("strict_answer_break_rate"))} / {_fmt_pct(s_bare.get("strict_think_break_rate"))}</td><td>{_fmt_pct(s_bare.get("loops", {}).get("rate"))}</td><td>{_fmt_pct(s_bare.get("5A_makesense_ts", {}).get("ok_rate"))}</td><td>{_fmt_pct(s_bare.get("5B_envelope_coverage", {}).get("coverage_rate"))}</td></tr>
    </tbody>
  </table>
</div>

<div class="filters">
  <button class="active" onclick="applyFilter('all', this)">全部 ({len(prompt_rows)})</button>
  <button onclick="applyFilter('5A', this)">5A 逐字复述 (15)</button>
  <button onclick="applyFilter('5B', this)">5B 超长概括 (15)</button>
  <button onclick="applyFilter('audio', this)">纯音频现状 A (16)</button>
  <button onclick="applyFilter('av', this)">有声视频 av (14)</button>
  <button onclick="applyFilter('anomaly', this)">异常或未命中项</button>
</div>
<div id="cards">{"".join(cards)}</div>
<script>
function applyFilter(kind, btn) {{
  document.querySelectorAll('.filters button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.card').forEach(c => {{
    let show = false;
    if (kind === 'all') show = true;
    else if (kind === '5A' || kind === '5B') show = (c.dataset.group === kind);
    else if (kind === 'audio' || kind === 'av') show = (c.dataset.modality === kind);
    else if (kind === 'anomaly') show = (c.dataset.anomaly === '1');
    c.style.display = show ? 'block' : 'none';
  }});
}}
</script>
</body>
</html>"""

    out_html = Path(out_html)
    out_html.parent.mkdir(parents = True, exist_ok = True)
    tmp = out_html.with_name(out_html.name + ".tmp")
    tmp.write_text(data = page, encoding = "utf-8")
    tmp.replace(target = out_html)
    return out_html


def _cmd_report(args: argparse.Namespace) -> dict:
    prompt_rows = read_jsonl(path = args.prompts)
    teacher_rows = read_jsonl(path = args.teacher_answers) if args.teacher_answers and args.teacher_answers.exists() else []
    teacher_unseeded_rows = read_jsonl(path = args.teacher_unseeded) if args.teacher_unseeded and args.teacher_unseeded.exists() else []
    teacher_nt_rows = read_jsonl(path = args.teacher_nothink) if args.teacher_nothink and args.teacher_nothink.exists() else []
    student_rows = read_jsonl(path = args.student_answers) if args.student_answers and args.student_answers.exists() else []

    metrics = compute_t86_metrics(
        prompt_rows = prompt_rows,
        teacher_rows = teacher_rows,
        teacher_unseeded_rows = teacher_unseeded_rows,
        teacher_nothink_rows = teacher_nt_rows,
        student_rows = student_rows,
    )
    public_metrics = {k: v for k, v in metrics.items() if not k.startswith("_")}
    comparison_versions = _load_comparison_versions(
        prompts_path = Path(args.prompts),
        out_json = args.out_json,
        current_metrics = public_metrics,
    )
    render_t86_html_dashboard(
        metrics = metrics,
        prompt_rows = prompt_rows,
        teacher_rows = teacher_rows,
        student_rows = student_rows,
        out_html = args.out_html,
        teacher_unseeded_rows = teacher_unseeded_rows,
        comparison_versions = comparison_versions,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents = True, exist_ok = True)
        mm_media.write_json(path = args.out_json, data = public_metrics)
    print(json.dumps(obj = public_metrics, ensure_ascii = False, indent = 2))
    return public_metrics


def parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest = "command", required = True)

    p_prep = sub.add_parser(name = "prepare", help = "CPU 抽取 30 条 5A/5B 素材池")
    p_prep.add_argument("--out-root", required = True, type = Path)
    p_prep.add_argument("--v2b-manifest", default = prepare_pools.DEFAULT_V2B_MANIFEST, type = Path)
    p_prep.add_argument("--v2b-shard-dir", default = prepare_pools.DEFAULT_V2B_SHARD_DIR, type = Path)
    p_prep.add_argument("--video-base", default = prepare_pools.DEFAULT_VIDEO_BASE, type = Path)
    p_prep.add_argument("--t72-makesense", default = prepare_pools.DEFAULT_T72_MAKESENSE, type = Path)
    p_prep.add_argument("--t81-110", default = prepare_pools.DEFAULT_T81_110, type = Path)
    p_prep.add_argument("--t81-55", default = prepare_pools.DEFAULT_T81_55, type = Path)
    p_prep.add_argument("--t82-pools", default = DEFAULT_T82_POOLS, type = Path)
    p_prep.add_argument("--model-dir", default = prepare_pools.DEFAULT_MODEL_DIR, type = Path)
    p_prep.add_argument("--seed", default = SEED_T86, type = int)

    p_align = sub.add_parser(name = "make-align-jobs", help = "生成含 >300s 子窗的打轴任务清单")
    p_align.add_argument("--pools", required = True, type = Path)
    p_align.add_argument("--out-jobs", required = True, type = Path)

    p_build = sub.add_parser(name = "build-prompts", help = "由打轴结果构造 0.1s 因果分级教师与学生提示")
    p_build.add_argument("--pools", required = True, type = Path)
    p_build.add_argument("--aligned", required = True, type = Path)
    p_build.add_argument("--out-prompts", required = True, type = Path)
    p_build.add_argument("--seed", default = SEED_T86, type = int)

    p_samp = sub.add_parser(name = "sample", help = "运行特权教师或学生 #80 回答采样")
    p_samp.add_argument("--prompts", required = True, type = Path)
    p_samp.add_argument("--out-jsonl", required = True, type = Path)
    p_samp.add_argument("--role", required = True, choices = ("teacher", "student"))
    p_samp.add_argument("--model-dir", default = prepare_pools.DEFAULT_MODEL_DIR, type = Path)
    p_samp.add_argument("--language-model", default = None, type = Path)
    p_samp.add_argument("--projector", default = None, type = Path)
    p_samp.add_argument("--export-dir", default = None, type = Path)
    p_samp.add_argument("--job-dir", default = None, type = Path)
    p_samp.add_argument("--docker-home", default = None, type = Path)
    p_samp.add_argument("--also-nothink-5a", action = "store_true")
    p_samp.add_argument("--raw-policy-sampling", action = "store_true")
    p_samp.add_argument("--max-tokens", type = int, default = 81920)
    p_samp.add_argument("--max-resamples", type = int, default = 2)
    p_samp.add_argument("--rollback-tokens", type = int, default = 32)
    p_samp.add_argument("--gpu-memory-utilization", type = float, default = 0.8)
    p_samp.add_argument("--llm-repeat-detection", action = "store_true")
    p_samp.add_argument("--llm-base-url", default = None)
    p_samp.add_argument("--llm-api-key-env", default = None)
    p_samp.add_argument("--llm-model", default = None)
    p_samp.add_argument("--llm-reasoning-effort", default = None)
    p_samp.add_argument("--llm-prompt-version", type = int, default = None)
    p_samp.add_argument("--dry-run", action = "store_true")

    p_rep = sub.add_parser(name = "report", help = "生成 #86 质检指标与单文件 HTML 看板")
    p_rep.add_argument("--prompts", required = True, type = Path)
    p_rep.add_argument("--teacher-answers", default = None, type = Path)
    p_rep.add_argument("--teacher-unseeded", default = None, type = Path)
    p_rep.add_argument("--teacher-nothink", default = None, type = Path)
    p_rep.add_argument("--student-answers", default = None, type = Path)
    p_rep.add_argument("--out-html", required = True, type = Path)
    p_rep.add_argument("--out-json", default = None, type = Path)

    return parser.parse_args(args = argv)


def main(argv: list | None = None) -> int:
    args = parse_args(argv = argv)
    if args.command == "prepare":
        _cmd_prepare(args = args)
    elif args.command == "make-align-jobs":
        _cmd_make_align_jobs(args = args)
    elif args.command == "build-prompts":
        _cmd_build_prompts(args = args)
    elif args.command == "sample":
        _cmd_sample(args = args)
    elif args.command == "report":
        _cmd_report(args = args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
