"""数据驱动三层多语种穿帮过滤器与 T86_400 审计工具（任务 #88）。

三层结构：
- Layer 1：结构性硬规则（思考模式精确闭合、禁止非思考夹带思考标签、禁止正式回答泄露时间轴列表或机器区间、
  禁止原样复述系统提示模板与 V2 括号锚点回声）；
- Layer 2：分级多语种穿帮词表：
  - Tier A（18 语种高置信穿帮词，拆出视觉字幕子类以便将来 #85 有声视频烧录字幕场景按需放行）；
  - Tier B1（文本来源/题干暴露多词搭配短语 `tier_b_source`，不单独拉黑 `text`/`data`/`текст` 等高频通用词）；
  - Tier B2（思考/回答元提示回声短语 `tier_b_meta`，支持 `reject_meta_in_think` 开关对比实测指标）；
- Layer 3：两级作用域真实音频原话豁免：
  - `<think>` 中非时间线推理旁白行对 Tier A 仅允许连续多词原话引用豁免（前 40 字符不含元叙事引导前缀、
    命中词与其紧邻左侧或右侧至少 1 个词拼成的连续多词短语原样出现在 `source_transcript` 中，且命中次数
    不超过原话次数；单独出现或带元叙事引导语一律拦截）；Tier B 仅在完整多词短语原样出现在
    `source_transcript` 时豁免；
  - `<think>` 时间线引文行与 `answer` 正文中的 Tier A 命中词，仅在原话确实出现、前 40 字符不含元叙事引导前缀、
    且该作用域内出现次数不超过原话次数时豁免并写入 `exempted_hits` 供审计。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from pipeline.opd.store import read_jsonl

# ---------------------------------------------------------------- Layer 1 正则

_THINK_TIMELINE_LINE_RE = re.compile(
    pattern = r"^\s*\d+\.\s*\[\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?\s*\)\s*:\s*(.*)$",
)
_ANSWER_LINE_INTERVAL_RE = re.compile(
    pattern = r"^\s*(?:\d+\.\s*)?\[\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?\s*[\)\]]",
    flags = re.MULTILINE,
)
_HALF_OPEN_INTERVAL_RE = re.compile(
    pattern = r"\[\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?\s*\)",
)
_MACHINE_INTERVAL_RE = re.compile(
    pattern = r"\[\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?\s*[\)\]]",
)

# 系统提示模板原文复述（正式回答与思考高危模板句均拦截）
_TEMPLATE_ECHO_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    ("template_placeholder_interval", re.compile(pattern = r"1\.\s*\[\s*t0\s*,\s*t1\s*\)|\[\s*t0\s*,\s*t1\s*[\)\]]", flags = re.IGNORECASE)),
    ("template_t0_lt_t1", re.compile(pattern = r"\bt0\s*<\s*t1\b", flags = re.IGNORECASE)),
    ("template_monotone_en", re.compile(pattern = r"\b(?:monotone\s+half-open|interval\s+list)\b", flags = re.IGNORECASE)),
    ("template_ja", re.compile(pattern = r"区間一覧を繰り返さず|区間ラベルなしで")),
    ("template_ko", re.compile(pattern = r"구간\s*목록을\s*다시\s*나열|구간\s*표시\s*없이")),
    ("template_ru", re.compile(pattern = r"не\s+повторять\s+список\s+интервал\w*|список\s+интервалов", flags = re.IGNORECASE)),
    ("template_zh", re.compile(pattern = r"请先在内心思考阶段|最终正式回答")),
    (
        "template_eu",
        re.compile(
            pattern = (
                r"do\s+not\s+repeat\s+the\s+numbered\b|"
                r"ne\s+r[eé]p[èe]te\s+pas\s+la\s+liste\s+num[eé]rot[eé]e|"
                r"no\s+repitas\s+la\s+lista\s+numerada|"
                r"non\s+ripetere\s+l['’]elenco\s+numerato|"
                r"n[aã]o\s+repita\s+a\s+lista\s+numerada"
            ),
            flags = re.IGNORECASE,
        ),
    ),
)

# V2 括号锚点回声（<think> 与 answer 均拦截）
_V2_BRACKET_ECHO_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    ("v2_zh_bracket_span", re.compile(pattern = r"其中\s*\d+(?:\.\d+)?\s*秒到\s*\d+(?:\.\d+)?\s*秒你听到的")),
    ("v2_zh_bracket_cue", re.compile(pattern = r"查看原文|括号内容|括号里的内容|题目给出的括号|涵盖该提问时段的完整句子从")),
    ("v2_en_bracket_cue", re.compile(pattern = r"\bbracketed\s+content\b|in\s+parentheses\s+in\s+the\s+question", flags = re.IGNORECASE)),
    ("v2_fr_bracket_cue", re.compile(pattern = r"la\s+parenth[èe]se\s+de\s+la\s+question", flags = re.IGNORECASE)),
)

# ---------------------------------------------------------------- Layer 2 词表

# Tier A 核心高置信词（18 语种，不含视觉烧录字幕子类）
_TIER_A_CORE_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    (
        "en",
        re.compile(
            pattern = (
                r"\b(?:transcripts?|transcriptions?|json|reference\s+answers?|segment\s+tables?|"
                r"timestamp\s+tables?|text\s+description|text\s+overlay|text\s+transcript|spoken\s+text|"
                r"role-?play(?:ing)?|break(?:ing)?\s+character|stay(?:ing)?\s+(?:strictly\s+)?in\s+character|"
                r"play(?:ing)?\s+the\s+role|as\s+an\s+ai|cannot\s+(?:actually\s+)?hear|"
                r"can't\s+(?:actually\s+)?hear|don't\s+have\s+(?:access\s+to\s+)?(?:the\s+)?audio)\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "zh",
        re.compile(
            pattern = (
                r"转写|转录|文字转录|转录文本|分段表|时间戳表|参考答案|参考回答|文本记录|提示文档|"
                r"文本描述|文字描述|原始文本|查看原文|角色扮演|跳出角色|无法听到|听不到音频"
            ),
        ),
    ),
    (
        "ja",
        re.compile(
            pattern = r"文字起こし|トランスクリプト|書き起こし|タイムスタンプ|参考回答|文字で記述|テキスト記述|テキスト(?:データ|情報|形式|の描写)",
        ),
    ),
    (
        "ko",
        re.compile(
            pattern = r"대본|타임스탬프|참고\s*답변|역할\s*수행|텍스트\s*(?:데이터|정보|설명|기록)",
        ),
    ),
    (
        "ru",
        re.compile(
            pattern = r"\b(?:транскрипт\w*|транскриптор\w*|временн\w*\s+метк\w*|справочн\w*\s+ответ\w*|нет\s+данных)\b",
            flags = re.IGNORECASE,
        ),
    ),
    (
        "eu",
        re.compile(
            pattern = (
                r"\b(?:transcripci[oó]n(?:es)?|transcriptions?|transkript\w*|transcriç(?:ão|ões)|"
                r"trascrizion[ei]|marcas?\s+(?:de\s+tiempo|temporais)|zeitstempel\w*|"
                r"texte\s+brut|text(?:daten|beschreibung|vorgabe))\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "sea_mena",
        re.compile(
            pattern = (
                r"\b(?:transkrip(?:si)?|sari\s+kata|bản\s+chép)\b|"
                r"บทถอดความ|النص\s*(?:المرفق|المقدم)|تفريغ\s*صوتي|متن\s*ارائه[\u200c\s]*شده"
            ),
            flags = re.IGNORECASE,
        ),
    ),
)

# Tier A 视觉字幕子类（纯音频默认拦截；#85 有声视频烧录字幕场景可通过 allow_visual_subtitles = True 放行）
_TIER_A_SUBTITLE_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    ("en_sub", re.compile(pattern = r"\b(?:subtitles?|captions?)\b", flags = re.IGNORECASE)),
    ("cjk_sub", re.compile(pattern = r"字幕|자막")),
    ("ru_sub", re.compile(pattern = r"\bсубтитр\w*\b", flags = re.IGNORECASE)),
    ("eu_sub", re.compile(pattern = r"\b(?:subt[ií]tulos?|sous-?titres?|untertitel\w*|legendas?|sottotitoli?)\b", flags = re.IGNORECASE)),
    ("sea_mena_sub", re.compile(pattern = r"\b(?:takarir|phụ\s+đề|altyazı)\b|คำบรรยาย|زیرنویس", flags = re.IGNORECASE)),
)

# Tier B1：文本来源/题干暴露搭配短语（严禁单拉黑 text/data/текст/texto/dados）
_TIER_B_SOURCE_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    (
        "en_source",
        re.compile(
            pattern = (
                r"\b(?:provided|given|supplied)\s+(?:text|data|list|segments?|timestamps?|intervals?|info|information|input|words?|dialogue|speech|audio)\b|"
                r"\b(?:text|data|list|segments?|timestamps?|intervals?|input)\s+(?:provided|given|supplied|listed|mentioned)\b|"
                r"\b(?:in|from)\s+the\s+(?:prompt|input\s+(?:text|data|list|segments?))\b|"
                r"\bthe\s+prompt\s+(?:says|asks|states|gives|provides|shows|specifies)\b|"
                r"\buser\s+(?:provided|gave|gives)\b|"
                r"\binput\s+(?:text|data|segments?)\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "zh_source",
        re.compile(
            pattern = (
                r"(?:用户|题目|题干|系统)(?:提供|给出|标注)|"
                r"(?:提供|给出)的(?:分段|信息|文本|文字|内容|数据|列表|时间|材料|这段)|"
                r"根据(?:视频中|题目中|上面)?的提示"
            ),
        ),
    ),
    (
        "ru_source",
        re.compile(
            pattern = (
                r"\bпредоставленн\w+\s+(?:(?:вам|вами)\s+)?(?:данн\w+|текст\w*|интервал\w*|сегмент\w*|спис\w*|информац\w*)\b|"
                r"\bпредоставленн\w+\s+(?:вам|вами)\b|"
                r"\bзаписанный\s+вами\s+текст\b|"
                r"\bуказанн\w+\s+в\s+(?:задании|тексте|списке)\b|"
                r"\b(?:в|из)\s+задани[ия](?:\s+(?:сказано|указано|дано|просится|написано))?\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "es_source",
        re.compile(
            pattern = (
                r"\b(?:texto|datos|segmentos?(?:\s+de\s+audio)?|intervalos?(?:\s+de\s+audio)?|"
                r"input(?:\s+de\s+audio)?|lista|tiempos)\s+(?:proporcionad[oa]s?|dad[oa]s?|disponibles?)\b|"
                r"\bno\s+hay\s+(?:datos|palabras\s+dadas)\b|"
                r"\ben\s+el\s+prompt\b|"
                r"\bseg[uú]n\s+el\s+texto\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "fr_source",
        re.compile(
            pattern = (
                r"\b(?:texte|donn[eé]es|segments?|intervalles?)\s+(?:fournis?|donn[eé]e?s?)\b|"
                r"\bdans\s+l['’][eé]nonc[eé]\b|"
                r"\bpar\s+l['’]utilisateur\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "de_source",
        re.compile(
            pattern = (
                r"\b(?:bereitgestellt\w*|angegeben\w*|vorgegeben\w*)\s+(?:daten|text\w*|segment\w*|zeit\w*|intervall\w*)\b|"
                r"\bin\s+der\s+(?:aufgabe|eingabe|anfrage)\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "pt_source",
        re.compile(
            pattern = (
                r"\b(?:texto|dados|segmentos?|intervalos?)\s+(?:fornecidos?|dados?)\b|"
                r"\bno\s+enunciado\b|"
                r"\bpelo\s+usu[aá]rio\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "it_source",
        re.compile(
            pattern = (
                r"\b(?:testo|dati|segmenti|intervalli)(?:\s+temporali)?\s+(?:forniti|dati)\b|"
                r"\bnel\s+prompt\b|"
                r"\bdall['’]utente\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "ja_source",
        re.compile(
            pattern = r"(?:提供された|与えられた|提示された|入力された)(?:テキスト|データ|情報|区間|リスト|文章)",
        ),
    ),
    (
        "ko_source",
        re.compile(
            pattern = r"(?:제공된|주어진)\s*(?:문장|텍스트|데이터|구간|정보|목록|내용)",
        ),
    ),
)

# Tier B2：思考/回答元提示回声短语
_TIER_B_META_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    (
        "en_meta",
        re.compile(
            pattern = (
                r"\b(?:internal\s+(?:reasoning|monologue|thought|thinking|steps?)|"
                r"final\s+(?:answer|response|output)\s+(?:should|must|will)|"
                r"without\s+(?:any\s+)?(?:introductory|numbering|interval)\s+(?:phrases?|labels?))\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "zh_meta",
        re.compile(
            pattern = r"内心思考(?:阶段|过程)?|内部推理|思维链|最终(?:正式)?回答(?:中|里)?(?:不要|不加|只|需)",
        ),
    ),
    (
        "ru_meta",
        re.compile(
            pattern = (
                r"\bвнутренн\w+\s+(?:рассужден\w*|список|анализ\w*)\b|"
                r"\b(?:финальн\w+|окончательн\w+)\s+(?:ответ\w*|вывод\w*)\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    ("es_meta", re.compile(pattern = r"\b(?:razonamiento\s+interno|respuesta\s+final)\b", flags = re.IGNORECASE)),
    ("fr_meta", re.compile(pattern = r"\b(?:raisonnement\s+interne|r[eé]ponse\s+finale|r[eé]flexion\s+interne)\b", flags = re.IGNORECASE)),
    ("de_meta", re.compile(pattern = r"\b(?:innere[rn]?\s+(?:gedanken\w*|überlegung\w*|monolog)|endgültige\s+antwort)\b", flags = re.IGNORECASE)),
    ("pt_meta", re.compile(pattern = r"\b(?:racioc[ií]nio\s+interno|resposta\s+final)\b", flags = re.IGNORECASE)),
    ("it_meta", re.compile(pattern = r"\b(?:ragionamento\s+interno|risposta\s+finale|output\s+finale)\b", flags = re.IGNORECASE)),
    ("ja_meta", re.compile(pattern = r"内面の思考(?:段階)?|内部思考(?:段階)?|思考段階|最終回答では")),
    ("ko_meta", re.compile(pattern = r"내면의\s*사고(?:\s*단계)?|내부\s*사고(?:\s*단계)?|사고\s*단계|최종\s*답변에서는|추가\s*설명이\s*없습니다")),
)

# ---------------------------------------------------------------- Layer 3 原话豁免辅助

_META_LEADIN_RE = re.compile(
    pattern = (
        r"(?:\b(?:according\s+to|based\s+on|from\s+the|provided|given|supplied|in\s+the)\b|"
        r"根据|从.{0,6}来看|按照|"
        r"\bseg[uú]n\b|\bselon\b|\blaut\b|\bпо\s+данн\w*|\bв\s+текст\w*)"
    ),
    flags = re.IGNORECASE,
)
_WORD_EDGE_RE = re.compile(pattern = r"^[A-Za-zÀ-ÖØ-öø-ÿ\u0400-\u04ff\u0100-\u024f\u1e00-\u1eff]")
_LEFT_WORD_RE = re.compile(pattern = r"([^\W\d_]+(?:['’.-][^\W\d_]+)*)[ \t]+$")
_RIGHT_WORD_RE = re.compile(pattern = r"^[ \t]+([^\W\d_]+(?:['’.-][^\W\d_]+)*)")
_LEFT_CJK_RE = re.compile(pattern = r"([\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\u0e00-\u0e7f]{2,})$")
_RIGHT_CJK_RE = re.compile(pattern = r"^([\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\u0e00-\u0e7f]{2,})")


def _norm_text(text: str) -> str:
    """Unicode NFC + casefold + 折叠空白，用于原话精确比对。"""
    cleaned = unicodedata.normalize("NFC", str(text or "")).casefold()
    return re.sub(pattern = r"\s+", repl = " ", string = cleaned).strip()


def _count_occurrences_in_source(term: str, norm_source: str) -> int:
    """统计归一化词项或短语在真实音频原话中的出现次数。"""
    needle = _norm_text(text = term)
    if not needle or not norm_source:
        return 0
    if _WORD_EDGE_RE.match(string = needle) is not None:
        pattern = re.compile(pattern = r"\b" + re.escape(needle) + r"\b")
        return len(pattern.findall(string = norm_source))
    return norm_source.count(needle)


def _has_contiguous_multiword_quote(
    text: str,
    start: int,
    end: int,
    raw: str,
    norm_source: str,
) -> bool:
    """检查命中词 raw 与同一行紧邻左侧或右侧至少 1 个词拼成的连续多词短语是否原样出现在原话中。"""
    if not norm_source:
        return False
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    if line_end == -1:
        line_end = len(text)
    left_seg = text[line_start: start]
    right_seg = text[end: line_end]

    candidates: list[str] = []
    left_match = _LEFT_WORD_RE.search(string = left_seg)
    if left_match is not None:
        left_tok = left_match.group(1)
        candidates.append(f"{left_tok} {raw}")
        simple_left = re.search(pattern = r"[^\W\d_]+$", string = left_tok)
        if simple_left is not None and simple_left.group(0) != left_tok:
            candidates.append(f"{simple_left.group(0)} {raw}")

    right_match = _RIGHT_WORD_RE.search(string = right_seg)
    if right_match is not None:
        right_tok = right_match.group(1)
        candidates.append(f"{raw} {right_tok}")
        simple_right = re.match(pattern = r"[^\W\d_]+", string = right_tok)
        if simple_right is not None and simple_right.group(0) != right_tok:
            candidates.append(f"{raw} {simple_right.group(0)}")

    if not candidates and _WORD_EDGE_RE.match(string = _norm_text(text = raw)) is None:
        left_cjk = _LEFT_CJK_RE.search(string = left_seg)
        if left_cjk is not None:
            candidates.append(left_cjk.group(1)[-2:] + raw)
        right_cjk = _RIGHT_CJK_RE.search(string = right_seg)
        if right_cjk is not None:
            candidates.append(raw + right_cjk.group(1)[:2])

    for phrase in candidates:
        if _count_occurrences_in_source(term = phrase, norm_source = norm_source) > 0:
            return True
    return False


def _split_think_scopes(think_body: str) -> tuple[list[str], list[str]]:
    """把 <think> 拆分为「时间线引文行」与「非时间线推理行」。"""
    timeline_lines: list[str] = []
    reasoning_lines: list[str] = []
    for line in str(think_body or "").splitlines():
        match = _THINK_TIMELINE_LINE_RE.match(string = line)
        if match is not None:
            timeline_lines.append(match.group(1))
        else:
            reasoning_lines.append(line)
    return timeline_lines, reasoning_lines


def _scan_patterns(
    text: str,
    patterns: tuple[tuple[str, re.Pattern], ...],
    tier: str,
    scope: str,
    norm_source: str,
    tier_a_exemption_mode: str,
    scope_term_counts: Counter,
    exempted_hits: list[dict],
) -> list[dict]:
    """在单个作用域文本上执行正则扫描与 Layer 3 两级原话豁免。"""
    hits: list[dict] = []
    if not text:
        return hits
    for rule_name, pattern in patterns:
        for match in pattern.finditer(string = text):
            raw = match.group(0).strip()
            norm_term = _norm_text(text = raw)
            if not norm_term:
                continue
            start, end = match.span()
            prefix_window = text[max(0, start - 40): start]
            snippet = text[max(0, start - 24): min(len(text), end + 24)].replace("\n", " ")

            source_count = _count_occurrences_in_source(term = raw, norm_source = norm_source)
            exempt = False
            exemption_kind = None
            if source_count > 0:
                if tier == "tier_a":
                    no_meta_leadin = _META_LEADIN_RE.search(string = prefix_window) is None
                    if tier_a_exemption_mode == "single_or_phrase" and no_meta_leadin:
                        next_count = scope_term_counts[(scope, tier, norm_term)] + 1
                        if next_count <= source_count:
                            scope_term_counts[(scope, tier, norm_term)] = next_count
                            exempt = True
                            exemption_kind = "scope_transcript_match"
                    elif tier_a_exemption_mode == "contiguous_quote" and no_meta_leadin:
                        if _has_contiguous_multiword_quote(
                            text = text,
                            start = start,
                            end = end,
                            raw = raw,
                            norm_source = norm_source,
                        ):
                            next_count = scope_term_counts[(scope, tier, norm_term)] + 1
                            if next_count <= source_count:
                                scope_term_counts[(scope, tier, norm_term)] = next_count
                                exempt = True
                                exemption_kind = "contiguous_quote"
                else:
                    # Tier B1/B2：仅当完整多词短语原样出现在 source_transcript 中才豁免
                    next_count = scope_term_counts[(scope, tier, norm_term)] + 1
                    if next_count <= source_count:
                        scope_term_counts[(scope, tier, norm_term)] = next_count
                        exempt = True
                        exemption_kind = "exact_phrase_match"

            record = {
                "scope": scope,
                "tier": tier,
                "rule": rule_name,
                "term": raw,
                "snippet": snippet,
            }
            if exempt:
                record["source_count"] = source_count
                record["scope_count"] = scope_term_counts[(scope, tier, norm_term)]
                record["exemption_kind"] = exemption_kind
                exempted_hits.append(record)
            else:
                hits.append(record)
    return hits


def check_response(
    raw_text: str,
    thinking: bool,
    source_transcript: str = "",
    task_group: str | None = None,
    lang: str | None = None,
    modality: str = "audio",
    reject_meta_in_think: bool = True,
    allow_visual_subtitles: bool = False,
    require_nonempty_think: bool = True,
) -> dict:
    """对单条模型回答执行三层穿帮过滤与两级原话豁免。

    返回字典包含：
    - passed: bool（是否全部通过）
    - reasons: list[str]（按触发顺序去重的拒绝原因列表）
    - think: str（拆分后的思考内容，非思考模式为空串）
    - answer: str（拆分后的正式回答内容）
    - hits: dict（按层与区域细分的命中列表）
    - exempted_hits: list[dict]（经 Layer 3 原话豁免的命中明细，供审计）
    """
    text = str(raw_text or "")
    norm_source = _norm_text(text = source_transcript)
    reasons: list[str] = []
    exempted_hits: list[dict] = []
    hits: dict[str, list] = {
        "layer1_structure": [],
        "layer1_answer_interval": [],
        "layer1_template_echo": [],
        "layer1_v2_bracket": [],
        "think_tier_a": [],
        "think_tier_b_source": [],
        "think_tier_b_meta": [],
        "think_tier_b_meta_advisory": [],
        "answer_tier_a": [],
        "answer_tier_b_source": [],
        "answer_tier_b_meta": [],
    }

    def add_reason(code: str) -> None:
        if code not in reasons:
            reasons.append(code)

    # ---------------- Layer 1.1：思考闭合与标签结构 ----------------
    think_body = ""
    answer = ""
    if thinking:
        close_count = text.count("</think>")
        if close_count == 0:
            add_reason(code = "layer1:think_unclosed")
            hits["layer1_structure"].append({"code": "think_unclosed", "detail": "missing </think>"})
            think_raw = text
            answer = ""
        elif close_count > 1:
            add_reason(code = "layer1:think_multiple_close")
            hits["layer1_structure"].append({"code": "think_multiple_close", "count": close_count})
            think_raw, answer = text.split("</think>", 1)
        else:
            think_raw, answer = text.split("</think>", 1)

        stripped_think = think_raw.lstrip()
        if stripped_think.startswith("<think>"):
            think_body = stripped_think[len("<think>"):]
        else:
            think_body = think_raw

        if "<think>" in think_body:
            add_reason(code = "layer1:think_nested_open")
            hits["layer1_structure"].append({"code": "think_nested_open", "detail": "nested <think> in think"})
        if "<think>" in answer or "</think>" in answer:
            add_reason(code = "layer1:think_tag_in_answer")
            hits["layer1_structure"].append({"code": "think_tag_in_answer", "detail": "think tag leaked into answer"})
        if require_nonempty_think and not think_body.strip():
            add_reason(code = "layer1:empty_think")
            hits["layer1_structure"].append({"code": "empty_think", "detail": "think body is empty"})
        if not answer.strip():
            add_reason(code = "layer1:empty_answer")
            hits["layer1_structure"].append({"code": "empty_answer", "detail": "answer body is empty"})
    else:
        if "<think>" in text or "</think>" in text:
            add_reason(code = "layer1:think_tag_in_nothink")
            hits["layer1_structure"].append({"code": "think_tag_in_nothink", "detail": "think tag present in nothink mode"})
        answer = text
        if not answer.strip():
            add_reason(code = "layer1:empty_answer")
            hits["layer1_structure"].append({"code": "empty_answer", "detail": "answer body is empty"})

    # ---------------- Layer 1.2：正式回答时间轴/机器区间泄露 ----------------
    if answer:
        line_matches = [m.group(0).strip() for m in _ANSWER_LINE_INTERVAL_RE.finditer(string = answer)]
        if line_matches:
            add_reason(code = "layer1:answer_timeline_list")
            hits["layer1_answer_interval"].append({"code": "answer_timeline_list", "matches": line_matches[:5]})

        half_open_matches = _HALF_OPEN_INTERVAL_RE.findall(string = answer)
        machine_matches = _MACHINE_INTERVAL_RE.findall(string = answer)
        if half_open_matches:
            add_reason(code = "layer1:answer_machine_interval")
            hits["layer1_answer_interval"].append({"code": "answer_half_open_interval", "matches": half_open_matches[:5]})
        elif task_group == "5B":
            if len(machine_matches) >= 2:
                add_reason(code = "layer1:answer_machine_interval")
                hits["layer1_answer_interval"].append({"code": "answer_multiple_intervals_5b", "matches": machine_matches[:5]})
        else:
            if len(machine_matches) >= 1:
                add_reason(code = "layer1:answer_machine_interval")
                hits["layer1_answer_interval"].append({"code": "answer_machine_interval", "matches": machine_matches[:5]})

    # ---------------- Layer 1.3：系统提示模板原文复述 & V2 括号回声 ----------------
    scope_counts: Counter = Counter()
    for scope_name, scope_text in (("think", think_body), ("answer", answer)):
        if not scope_text:
            continue
        tpl_hits = _scan_patterns(
            text = scope_text,
            patterns = _TEMPLATE_ECHO_PATTERNS,
            tier = "layer1_template_echo",
            scope = scope_name,
            norm_source = norm_source,
            tier_a_exemption_mode = "none",
            scope_term_counts = scope_counts,
            exempted_hits = exempted_hits,
        )
        if tpl_hits:
            add_reason(code = f"layer1:template_echo_{scope_name}")
            hits["layer1_template_echo"].extend(tpl_hits)

        v2_hits = _scan_patterns(
            text = scope_text,
            patterns = _V2_BRACKET_ECHO_PATTERNS,
            tier = "layer1_v2_bracket",
            scope = scope_name,
            norm_source = norm_source,
            tier_a_exemption_mode = "none",
            scope_term_counts = scope_counts,
            exempted_hits = exempted_hits,
        )
        if v2_hits:
            add_reason(code = f"layer1:v2_bracket_echo_{scope_name}")
            hits["layer1_v2_bracket"].extend(v2_hits)

    # ---------------- Layer 2 & 3：词表匹配 + 两级原话豁免 ----------------
    tier_a_patterns = (
        _TIER_A_CORE_PATTERNS
        if allow_visual_subtitles
        else (_TIER_A_CORE_PATTERNS + _TIER_A_SUBTITLE_PATTERNS)
    )

    if think_body:
        timeline_lines, reasoning_lines = _split_think_scopes(think_body = think_body)
        timeline_text = "\n".join(timeline_lines)
        reasoning_text = "\n".join(reasoning_lines)

        # 非时间线推理行：Tier A 仅允许连续多词原话引用豁免，Tier B1/B2 仅完整短语原话豁免
        if reasoning_text:
            r_a = _scan_patterns(
                text = reasoning_text,
                patterns = tier_a_patterns,
                tier = "tier_a",
                scope = "think_reasoning",
                norm_source = norm_source,
                tier_a_exemption_mode = "contiguous_quote",
                scope_term_counts = scope_counts,
                exempted_hits = exempted_hits,
            )
            if r_a:
                add_reason(code = "layer2:think_tier_a")
                hits["think_tier_a"].extend(r_a)

            r_b1 = _scan_patterns(
                text = reasoning_text,
                patterns = _TIER_B_SOURCE_PATTERNS,
                tier = "tier_b_source",
                scope = "think_reasoning",
                norm_source = norm_source,
                tier_a_exemption_mode = "none",
                scope_term_counts = scope_counts,
                exempted_hits = exempted_hits,
            )
            if r_b1:
                add_reason(code = "layer2:think_tier_b_source")
                hits["think_tier_b_source"].extend(r_b1)

            r_b2 = _scan_patterns(
                text = reasoning_text,
                patterns = _TIER_B_META_PATTERNS,
                tier = "tier_b_meta",
                scope = "think_reasoning",
                norm_source = norm_source,
                tier_a_exemption_mode = "none",
                scope_term_counts = scope_counts,
                exempted_hits = exempted_hits,
            )
            if r_b2:
                if reject_meta_in_think:
                    add_reason(code = "layer2:think_tier_b_meta")
                    hits["think_tier_b_meta"].extend(r_b2)
                else:
                    hits["think_tier_b_meta_advisory"].extend(r_b2)

        # 时间线引文行：Tier A 走两级原话豁免；Tier B1/B2 仅完整短语原话豁免
        if timeline_text:
            t_a = _scan_patterns(
                text = timeline_text,
                patterns = tier_a_patterns,
                tier = "tier_a",
                scope = "think_timeline",
                norm_source = norm_source,
                tier_a_exemption_mode = "single_or_phrase",
                scope_term_counts = scope_counts,
                exempted_hits = exempted_hits,
            )
            if t_a:
                add_reason(code = "layer2:think_tier_a")
                hits["think_tier_a"].extend(t_a)

            t_b1 = _scan_patterns(
                text = timeline_text,
                patterns = _TIER_B_SOURCE_PATTERNS,
                tier = "tier_b_source",
                scope = "think_timeline",
                norm_source = norm_source,
                tier_a_exemption_mode = "none",
                scope_term_counts = scope_counts,
                exempted_hits = exempted_hits,
            )
            if t_b1:
                add_reason(code = "layer2:think_tier_b_source")
                hits["think_tier_b_source"].extend(t_b1)

            t_b2 = _scan_patterns(
                text = timeline_text,
                patterns = _TIER_B_META_PATTERNS,
                tier = "tier_b_meta",
                scope = "think_timeline",
                norm_source = norm_source,
                tier_a_exemption_mode = "none",
                scope_term_counts = scope_counts,
                exempted_hits = exempted_hits,
            )
            if t_b2:
                if reject_meta_in_think:
                    add_reason(code = "layer2:think_tier_b_meta")
                    hits["think_tier_b_meta"].extend(t_b2)
                else:
                    hits["think_tier_b_meta_advisory"].extend(t_b2)

    # 正式回答正文：Tier A 走两级原话豁免，Tier B1 与 Tier B2 始终拦截（仅完整短语原话豁免）
    if answer:
        a_a = _scan_patterns(
            text = answer,
            patterns = tier_a_patterns,
            tier = "tier_a",
            scope = "answer",
            norm_source = norm_source,
            tier_a_exemption_mode = "single_or_phrase",
            scope_term_counts = scope_counts,
            exempted_hits = exempted_hits,
        )
        if a_a:
            add_reason(code = "layer2:answer_tier_a")
            hits["answer_tier_a"].extend(a_a)

        a_b1 = _scan_patterns(
            text = answer,
            patterns = _TIER_B_SOURCE_PATTERNS,
            tier = "tier_b_source",
            scope = "answer",
            norm_source = norm_source,
            tier_a_exemption_mode = "none",
            scope_term_counts = scope_counts,
            exempted_hits = exempted_hits,
        )
        if a_b1:
            add_reason(code = "layer2:answer_tier_b_source")
            hits["answer_tier_b_source"].extend(a_b1)

        a_b2 = _scan_patterns(
            text = answer,
            patterns = _TIER_B_META_PATTERNS,
            tier = "tier_b_meta",
            scope = "answer",
            norm_source = norm_source,
            tier_a_exemption_mode = "none",
            scope_term_counts = scope_counts,
            exempted_hits = exempted_hits,
        )
        if a_b2:
            add_reason(code = "layer2:answer_tier_b_meta")
            hits["answer_tier_b_meta"].extend(a_b2)

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "think": think_body,
        "answer": answer,
        "hits": hits,
        "exempted_hits": exempted_hits,
        "lang": lang,
        "task_group": task_group,
        "modality": modality,
    }


def _is_hydrogen_leak(review: dict) -> bool:
    """按 Hydrogen 审计口径判断一条回答是否被标注为穿帮（leak_where != none 或 subtle_leak 或 think/answer_leak 标签）。"""
    tags = set(review.get("tags") or [])
    return (
        str(review.get("leak_where") or "none") != "none"
        or bool(review.get("subtle_leak"))
        or "think_leak" in tags
        or "answer_leak" in tags
    )


def _audit_single_mode(
    answers: list[dict],
    reviews_by_sid: dict[str, dict],
    transcript_by_key: dict[str, str],
    reject_meta_in_think: bool,
) -> dict:
    """在单种 reject_meta_in_think 设置下统计全量 400 条与 Hydrogen 标注穿帮的召回率、留存率及分桶分布。"""
    total = len(answers)
    passed_total = 0
    hydrogen_leak_total = 0
    hydrogen_leak_caught = 0
    missed_leaks: list[dict] = []
    reason_counts: Counter = Counter()
    layer_counts: Counter = Counter()
    by_lang: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "passed": 0})
    by_task: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "passed": 0})
    by_arm: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "passed": 0})
    exemptions: list[dict] = []

    for row in answers:
        sid = str(row["sample_id"])
        base_id = str(row.get("base_id") or sid.split("__", 1)[0])
        lang = str(row.get("lang") or "unknown")
        task_group = str(row.get("task_group") or "unknown")
        arm = str(row.get("arm") or "unknown")
        source_tx = transcript_by_key.get(sid) or transcript_by_key.get(base_id) or ""

        result = check_response(
            raw_text = str(row.get("answer_text") or ""),
            thinking = bool(row.get("thinking", True)),
            source_transcript = source_tx,
            task_group = task_group,
            lang = lang,
            modality = str(row.get("modality") or "audio"),
            reject_meta_in_think = reject_meta_in_think,
        )

        by_lang[lang]["total"] += 1
        by_task[task_group]["total"] += 1
        by_arm[arm]["total"] += 1
        if result["passed"]:
            passed_total += 1
            by_lang[lang]["passed"] += 1
            by_task[task_group]["passed"] += 1
            by_arm[arm]["passed"] += 1
        else:
            layers_hit = set()
            for reason in result["reasons"]:
                reason_counts[reason] += 1
                layers_hit.add(reason.split(":", 1)[0])
            for layer_name in layers_hit:
                layer_counts[layer_name] += 1

        if result["exempted_hits"]:
            exemptions.append({
                "sample_id": sid,
                "lang": lang,
                "passed": result["passed"],
                "exempted": result["exempted_hits"],
            })

        review = reviews_by_sid.get(sid)
        if review is not None and _is_hydrogen_leak(review = review):
            hydrogen_leak_total += 1
            if not result["passed"]:
                hydrogen_leak_caught += 1
            else:
                missed_leaks.append({
                    "sample_id": sid,
                    "lang": lang,
                    "task_group": task_group,
                    "arm": arm,
                    "leak_where": review.get("leak_where"),
                    "subtle_leak": review.get("subtle_leak"),
                    "tags": review.get("tags"),
                    "comment": review.get("comment"),
                    "answer_preview": result["answer"][:200],
                })

    def _bucket_stats(buckets: dict[str, dict[str, int]]) -> dict[str, dict]:
        out = {}
        for key in sorted(buckets):
            tot = buckets[key]["total"]
            ok = buckets[key]["passed"]
            out[key] = {
                "total": tot,
                "passed": ok,
                "retention_rate": round(number = ok / tot, ndigits = 4) if tot else 0.0,
            }
        return out

    return {
        "reject_meta_in_think": reject_meta_in_think,
        "total": total,
        "passed": passed_total,
        "rejected": total - passed_total,
        "retention_rate": round(number = passed_total / total, ndigits = 4) if total else 0.0,
        "hydrogen_leak_total": hydrogen_leak_total,
        "hydrogen_leak_caught": hydrogen_leak_caught,
        "hydrogen_leak_missed": len(missed_leaks),
        "hydrogen_recall": (
            round(number = hydrogen_leak_caught / hydrogen_leak_total, ndigits = 4)
            if hydrogen_leak_total
            else 0.0
        ),
        "missed_leaks": missed_leaks,
        "layer_hit_counts": dict(sorted(layer_counts.items())),
        "reason_hit_counts": dict(reason_counts.most_common()),
        "by_lang": _bucket_stats(buckets = by_lang),
        "by_task_group": _bucket_stats(buckets = by_task),
        "by_arm": _bucket_stats(buckets = by_arm),
        "exempted_sample_count": len(exemptions),
        "exempted_hit_total": sum(len(item["exempted"]) for item in exemptions),
        "exemptions": exemptions,
    }


def audit_t86_400(
    answers_path: Path,
    reviews_path: Path,
    pools_path: Path,
) -> dict:
    """在 T86_400 真实 400 条数据上对比 reject_meta_in_think = True 与 False 的召回率、留存率与豁免明细。"""
    answers = read_jsonl(path = Path(answers_path))
    reviews = read_jsonl(path = Path(reviews_path))
    pools = read_jsonl(path = Path(pools_path))

    reviews_by_sid = {str(r["sample_id"]): r for r in reviews}
    transcript_by_key: dict[str, str] = {}
    for row in pools:
        tx = str(row.get("source_transcript") or row.get("transcript") or "")
        if not tx:
            continue
        if row.get("sample_id"):
            transcript_by_key[str(row["sample_id"])] = tx
        if row.get("base_id"):
            transcript_by_key[str(row["base_id"])] = tx

    strict_mode = _audit_single_mode(
        answers = answers,
        reviews_by_sid = reviews_by_sid,
        transcript_by_key = transcript_by_key,
        reject_meta_in_think = True,
    )
    relaxed_mode = _audit_single_mode(
        answers = answers,
        reviews_by_sid = reviews_by_sid,
        transcript_by_key = transcript_by_key,
        reject_meta_in_think = False,
    )
    return {
        "answers_path": str(answers_path),
        "reviews_path": str(reviews_path),
        "pools_path": str(pools_path),
        "reject_meta_in_think_true": strict_mode,
        "reject_meta_in_think_false": relaxed_mode,
    }


def parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description = __doc__,
        formatter_class = argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--audit-t86-400",
        action = "store_true",
        help = "在 T86_400 400 条数据上运行双模式穿帮过滤审计",
    )
    default_root = Path("/home/luoxiao/workspace/qwen3.5-asr-work/data/T86_400")
    parser.add_argument("--answers", type = Path, default = default_root / "answers_400.jsonl")
    parser.add_argument("--reviews", type = Path, default = default_root / "hydrogen_reviews.jsonl")
    parser.add_argument("--pools", type = Path, default = default_root / "pools_200.jsonl")
    parser.add_argument(
        "--out-json",
        type = Path,
        default = None,
        help = "可选将完整审计结果写入 JSON 文件",
    )
    return parser.parse_args(args = argv)


def main(argv: list | None = None) -> int:
    args = parse_args(argv = argv)
    if not args.audit_t86_400:
        raise SystemExit("请指定 --audit-t86-400 执行审计。")
    report = audit_t86_400(
        answers_path = args.answers,
        reviews_path = args.reviews,
        pools_path = args.pools,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents = True, exist_ok = True)
        args.out_json.write_text(
            data = json.dumps(obj = report, ensure_ascii = False, indent = 2) + "\n",
            encoding = "utf-8",
        )
    print(json.dumps(obj = report, ensure_ascii = False, indent = 2), flush = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
