"""数据驱动三层多语种穿帮过滤器（v2）与 T86_400 审计工具（任务 #88）。

三层结构：
- Layer 1：结构性硬规则：
  - 思考模式精确闭合、禁止非思考夹带思考标签、思考区柔和车轱辘重复（> 2,500 字符且高比例重复行/句）；
  - 正式回答禁止时间轴列表、机器区间、非方括号变体时间戳（中文括弧、波浪/连字符时间段清单）、`5A` 裸小数秒、
    `5A` 逐词内联编号及异常逐块硬换行；
  - `5A/5B` 思考区禁止跳号引用未列出的外部清单编号（`layer1:think_external_index_jump`）；
  - 跨语种乱码字符污染（非中日语言夹带汉字、韩语非括号汉字污染、非俄语夹带西里尔字母，结合原话豁免）与
    `5A/5B` 随机音乐/无关 emoji 污染；
  - 禁止原样复述系统提示模板与 V2 括号锚点回声；
- Layer 2：分级多语种穿帮词表：
  - Tier A（18 语种高置信穿帮词，含文本模型拒答/人设崩塌与打字/OCR/重读视角词；拆出视觉字幕子类以便将来
    #85 有声视频烧录字幕场景按需放行）；
  - Tier B1（文本来源/题干/原始列表/行号/用户抬头/拼写 prompt 暴露短语 `tier_b_source`，不单独拉黑
    `text`/`data`/`prompt`/`текст` 等高频通用词）；
  - Tier B2（思考/回答元提示与 10+ 语种隐藏格式禁令回声短语 `tier_b_meta`，支持 `reject_meta_in_think` 开关）；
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
_THINK_TIMELINE_INDEX_RE = re.compile(
    pattern = r"^\s*(?:[-*•]\s*)?(\d+)\.\s*\[\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?\s*[\)\]]\s*:",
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
_ANSWER_ZH_PAREN_INTERVAL_RE = re.compile(
    pattern = r"[（(]\s*第?\s*\d+\.\d+\s*(?:秒\s*)?(?:[-~–—]|到|至)\s*第?\s*\d+\.\d+\s*秒\s*[）)]",
)
_ANSWER_BRACKET_UNIT_INTERVAL_RE = re.compile(
    pattern = r"\[\s*\d+\.\d+\s*[~–—-]\s*\d+\.\d+\s*(?:초|秒|s|sec(?:onds?)?)\s*[\)\]]",
    flags = re.IGNORECASE,
)
_ANSWER_TILDE_TIME_RANGE_RE = re.compile(
    pattern = r"(?<![\d.])\d+\.\d+\s*[~–—-]\s*\d+\.\d+\s*(?:초|秒|s(?![A-Za-z])|sec(?:onds?)?(?![A-Za-z]))",
    flags = re.IGNORECASE,
)
_BARE_DECIMAL_RE = re.compile(pattern = r"(?<![\d.])\d+\.\d+(?![\d.])")
_INLINE_WORD_NUMBER_RE = re.compile(pattern = r"(?:^|[\s:：])(\d+)\.\s+\S+")

# 思考区跳号引用外部清单正则
_EXT_RANGE_RU_RE = re.compile(pattern = r"\bот\s+\d+\s+до\s+(\d{1,3})(?!\.\d)", flags = re.IGNORECASE)
_EXT_RANGE_EN_RE = re.compile(
    pattern = r"\bfrom\s+1\s+to\s+(\d{1,3})(?!\.\d)\s+(?:sentences?|segments?|lines?|items?)\b",
    flags = re.IGNORECASE,
)
_EXT_COMPRESSED_LINE_RE = re.compile(
    pattern = r"^\s*(\d{1,3})\s*[-~–—]\s*(\d{1,3})\s*[:：]",
    flags = re.MULTILINE,
)
_EXT_PAREN_INDEX_RE = re.compile(pattern = r"[（(](\d{1,3})[）)](?!\s*%)")
_EXT_LABEL_INDEX_RE = re.compile(
    pattern = (
        r"(?:sentence|segment|item|line|문장|предложени\w*|фрагмент\w*|"
        r"segmento|tratto|linha|satz|abschnitt)\s*#?\s*(\d{1,3})(?!\.\d)"
    ),
    flags = re.IGNORECASE,
)

# 跨语种乱码 / 字符污染与柔和重复检测正则
_HAN_RUN_RE = re.compile(pattern = r"[\u4e00-\u9fff]+")
_CYR_RUN_RE = re.compile(pattern = r"[\u0400-\u04ff]+")
_EMOJI_RE = re.compile(pattern = r"[\U0001f300-\U0001faff\u2600-\u27bf]")
_CJK_CHAR_RE = re.compile(pattern = r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_SOURCE_MENTIONS_CJK_RE = re.compile(
    pattern = (
        r"\b(?:chinese|mandarin|cantonese|japanese|kanji|hanzi|hanja|chinois|japonais|"
        r"chinesisch|japanisch|chino|japon[eé]s|chin[eê]s|cinese|giapponese|"
        r"tiếng\s+(?:trung|nhật))\b|"
        r"中文|汉语|汉字|日语|日本语|漢字|중국어|일본어|한자|ภาษาจีน|ภาษาญี่ปุ่น|китайск\w*|японск\w*"
    ),
    flags = re.IGNORECASE,
)
_SOURCE_MENTIONS_CYR_RE = re.compile(
    pattern = (
        r"\b(?:russian|cyrillic|ukrainian|bulgarian|serbian|russe|russisch|ruso|russo|"
        r"tiếng\s+nga)\b|"
        r"俄语|俄文|西里尔|러시아|ภาษารัสเซีย"
    ),
    flags = re.IGNORECASE,
)
_HAN_ALLOWED_LANGS = frozenset({"zh", "ja"})
_CYR_ALLOWED_LANGS = frozenset({"ru", "uk", "bg", "sr", "be", "mk", "kk", "mn"})
_KNOWN_NON_HAN_LANGS = frozenset({
    "en", "de", "fr", "ru", "pt", "es", "it",
    "id", "ms", "th", "vi", "tl", "ar", "tr", "fa", "ko",
})
_SOFT_REPEAT_MIN_CHARS = 2500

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

# V2 括号锚点与副语言括号声学提示回声（<think> 与 answer 均拦截）
_V2_BRACKET_ECHO_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    ("v2_zh_bracket_span", re.compile(pattern = r"其中\s*\d+(?:\.\d+)?\s*秒到\s*\d+(?:\.\d+)?\s*秒你听到的")),
    (
        "v2_zh_bracket_cue",
        re.compile(
            pattern = (
                r"查看原文|括号内容|括号里的内容|题目给出的括号|涵盖该提问时段的完整句子从|"
                r"括号(?:里|中|内)(?:的)?(?:描述|说明|标注|注明|提示|写着|给出|标明|提到|写的)|"
                r"(?:注明|标注|标明)的(?:语气|声音|情绪|口音|风格|方言|状态)|"
                r"(?:提示|题目|题干)(?:中|里|内)(?:注明|标注|标明|写着|描述)"
            ),
        ),
    ),
    (
        "v2_en_bracket_cue",
        re.compile(
            pattern = (
                r"\bbracketed\s+content\b|"
                r"in\s+parentheses\s+in\s+the\s+question|"
                r"\b(?:description|note|cue|label|tag|tone|voice|style|emotion|accent|hint|info|information)"
                r"\s+in\s+(?:the\s+)?(?:parentheses|brackets)\b|"
                r"\b(?:parenthetical|bracketed)\s+"
                r"(?:description|note|cue|label|tag|hint|tone|remark|annotation|info|information)\b|"
                r"\b(?:stated|noted|described|indicated|given|written|marked|specified)"
                r"\s+in\s+(?:the\s+)?(?:parentheses|brackets)\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "v2_ja_bracket_cue",
        re.compile(
            pattern = (
                r"(?:括弧|カッコ|かっこ)(?:内|の中)の(?:記述|説明|記載|注記|描写|指定|ヒント|情報|内容)|"
                r"(?:括弧|カッコ|かっこ)(?:内|の中)に(?:書かれ|記され|記載|明記|注記)"
            ),
        ),
    ),
    (
        "v2_ko_bracket_cue",
        re.compile(
            pattern = (
                r"괄호\s*(?:안|내)(?:의|에\s*(?:적힌|쓰인|표기된|명시된|주어진|나온))?\s*"
                r"(?:설명|묘사|표기|내용|지시|힌트|어조|말투)|"
                r"괄호\s*(?:안|내)에\s*(?:적혀|쓰여|표기되어|명시되어)"
            ),
        ),
    ),
    (
        "v2_eu_bracket_cue",
        re.compile(
            pattern = (
                r"la\s+parenth[èe]se\s+de\s+la\s+question|"
                r"\b(?:description|indication|mention|note|pr[eé]cision|remarque)\s+entre\s+parenth[èe]ses\b|"
                r"\bentre\s+parenth[èe]ses\s+(?:indiqu[eé]e?|pr[eé]cis[eé]e?|d[eé]crite?|mentionn[eé]e?)\b|"
                r"\b(?:beschreibung|hinweis|angabe|bemerkung|notiz|anmerkung)\s+in\s+(?:den\s+)?klammern\b|"
                r"\bin\s+(?:den\s+)?klammern\s+(?:angegeben\w*|beschrieben\w*|vermerkt\w*|genannt\w*|steht)\b|"
                r"\b(?:descripci[oó]n|nota|indicaci[oó]n|aclaraci[oó]n|etiqueta)\s+entre\s+par[eé]ntesis\b|"
                r"\bentre\s+par[eé]ntesis\s+(?:se\s+)?(?:indica|describe|menciona|señala|especifica)\b|"
                r"\b(?:descri[çc][ãa]o|nota|indica[çc][ãa]o|observa[çc][ãa]o)\s+entre\s+par[êe]nteses\b|"
                r"\bentre\s+par[êe]nteses\s+(?:indica|descreve|menciona|est[aá]\s+indicad[oa])\b|"
                r"\b(?:descrizione|nota|indicazione|dicitura)\s+tra\s+parentesi\b|"
                r"\btra\s+parentesi\s+(?:[èe]\s+)?(?:indicat[oa]|descritt[oa]|segnalat[oa]|scritto)\b|"
                r"\b(?:описани\w+|пометк\w+|указани\w+|примечани\w+|подсказк\w+)\s+в\s+скобках\b|"
                r"\bв\s+скобках\s+(?:указан\w*|написан\w*|описан\w*|отмечен\w*|дана?)\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
)

# ---------------------------------------------------------------- Layer 2 词表

# Tier A 核心高置信词（18 语种，含拒答/文本模型人设崩塌与打字/OCR/重读视角，不含视觉烧录字幕子类）
_TIER_A_CORE_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    (
        "en",
        re.compile(
            pattern = (
                r"\b(?:transcripts?|transcriptions?|json|reference\s+answers?|segment\s+tables?|"
                r"timestamp\s+tables?|text\s+description|text\s+overlay|text\s+transcript|spoken\s+text|"
                r"role-?play(?:ing)?|break(?:ing)?\s+character|stay(?:ing)?\s+(?:strictly\s+)?in\s+character|"
                r"play(?:ing)?\s+the\s+role|as\s+an\s+ai|(?:as\s+a\s+)?text(?:-only)?\s+(?:ai\s+)?model|"
                r"cannot\s+(?:actually\s+)?hear|can't\s+(?:actually\s+)?hear|"
                r"cannot\s+(?:hear|listen\s+to|process)\s+(?:the\s+)?audio|"
                r"can't\s+(?:hear|listen\s+to|process)\s+(?:the\s+)?audio|"
                r"no\s+audio\s+(?:was\s+|is\s+)?provided|"
                r"don't\s+have\s+(?:access\s+to\s+)?(?:the\s+)?audio|"
                r"cannot\s+(?:see|view)\s+(?:the\s+)?image|no\s+visual\s+(?:perception|ability|input)|"
                r"re-?read(?:ing)?|typos?)\b|"
                r"(?<![A-Za-z])ocr(?![A-Za-z])"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "zh",
        re.compile(
            pattern = (
                r"转写|转录|文字转录|转录文本|分段表|时间戳表|时间标记|参考答案|参考回答|文本记录|提示文档|"
                r"文本描述|文字描述|原始文本|查看原文|角色扮演|跳出角色|无法听到|听不到音频|"
                r"文本模型|纯文本(?:模型|助手)|打字错误|OCR\s*识别|"
                r"(?:没有|未|并未|并没有)提供(?:具体的)?[“\"「『]?(?:声音内容|音频|语音|录音)[”\"」』]?|"
                r"无法(?:直接)?(?:收听|查看|看到)(?:该|此|这段)?(?:音频|声音|图片|图像)"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "ja",
        re.compile(
            pattern = (
                r"文字起こし|トランスクリプト|書き起こし|タイムスタンプ|参考回答|文字で記述|"
                r"テキスト記述|テキスト(?:データ|情報|形式|の描写)|テキストモデル|"
                r"音声(?:データ|ファイル)?が提供されてい|音声認識結果"
            ),
        ),
    ),
    (
        "ko",
        re.compile(
            pattern = r"대본|타임스탬프|참고\s*답변|역할\s*수행|텍스트\s*(?:데이터|정보|설명|기록|모델)|오디오가\s*제공되지",
        ),
    ),
    (
        "ru",
        re.compile(
            pattern = (
                r"\b(?:транскрипт\w*|транскриптор\w*|временн\w*\s+метк\w*|метк\w*\s+времени|"
                r"справочн\w*\s+ответ\w*|нет\s+данных|как\s+текстовая\s+модель|аудио\s+не\s+предоставлено)\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "eu",
        re.compile(
            pattern = (
                r"\b(?:transcripci[oó]n(?:es)?|transcriptions?|transkript\w*|transcriç(?:ão|ões)|"
                r"trascrizion[ei]|marcas?\s+(?:de\s+tiempo|temporais)|zeitstempel\w*|"
                r"texte\s+brut|text(?:daten|beschreibung|vorgabe)|"
                r"als\s+textmodell|keine\s+visuelle\s+wahrnehmung|"
                r"en\s+tant\s+que\s+mod[èe]le\s+(?:de\s+)?texte|aucun\s+audio\s+(?:n['’]a\s+[eé]t[eé]\s+)?fourni|"
                r"como\s+modelo\s+de\s+texto|come\s+modello\s+di\s+testo|"
                r"no\s+se\s+ha\s+proporcionado\s+(?:ning[uú]n\s+)?audio|nessun\s+audio\s+fornito|"
                r"nenhum\s+[aá]udio\s+fornecido)\b"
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

# Tier B1：文本来源/题干/列表行号/用户抬头/拼写 prompt 暴露搭配短语（严禁单拉黑 text/data/prompt/текст/texto/dados）
_TIER_B_SOURCE_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    (
        "user_header_echo",
        re.compile(
            pattern = (
                r"你听到的内容\s*[：:]|"
                r"你听到的声音\s*[（(][^）)\n]{1,80}[）)]\s*[：:]|"
                r"\bwhat\s+you\s+heard\s*:|"
                r"あなたが聞いた内容\s*[：:]|"
                r"聞こえた声\s*[（(][^）)\n]{1,80}[）)]\s*[：:]|"
                r"あなた听到的内容|"
                r"당신이\s*들은\s*내용\s*:|"
                r"방금\s*들은\s*목소리\s*[（(][^）)\n]{1,80}[）)]\s*[：:]|"
                r"\bwas\s+du\s+gehört\s+hast\s*:|"
                r"\bce\s+que\s+tu\s+as\s+entendu\s*:|"
                r"\bто,\s*что\s+вы\s+услышали\s*:|"
                r"\bo\s+que\s+você\s+ouviu\s*:|"
                r"\blo\s+que\s+escuchaste\s*:|"
                r"\bciò\s+che\s+hai\s+sentito\s*:|"
                r"\bapa\s+yang\s+baru\s+saja\s+kamu\s+dengar\s*:|"
                r"\bapa\s+yang\s+baru\s+sahaja\s+anda\s+dengar\s*:|"
                r"สิ่งที่คุณเพิ่งได้ยิน\s*:|"
                r"\bnhững\s+gì\s+bạn\s+vừa\s+nghe\s*:|"
                r"\bang\s+kakarinig\s+mo\s+lang\s*:|"
                r"ما\s+سمعته\s+للتو\s*[:：]|"
                r"\baz\s+önce\s+duydukların\s*:|"
                r"آنچه\s+همین\s+الان\s+شنیدید\s*[:：]|"
                r"\b(?:what\s+you\s+heard|was\s+du\s+gehört\s+hast|ce\s+que\s+tu\s+as\s+entendu|"
                r"то,\s*что\s+вы\s+услышали|o\s+que\s+você\s+ouviu|lo\s+que\s+escuchaste|"
                r"ciò\s+che\s+hai\s+sentito)\s*\([^)\n]{1,80}\)\s*:"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "paralinguistic_source",
        re.compile(
            pattern = (
                r"(?:根据|从|按|由)?(?:声学|声音|音频|语音|副语言)标签(?:显示|说明|表明|指出|可知|来看|中|里)?|"
                r"(?:根据|从|按|由)(?:情感|情绪|风格)标签|"
                r"(?:情感|情绪|风格)标签(?:显示|说明|表明|指出|写着|注明|标注)|"
                r"(?:声学|音频|副语言)(?:描述|提示|标注|元数据)|语音合成指令|"
                r"\b(?:voice|tts)\s+instruct\b|"
                r"\btts\s+instructions?\b|"
                r"\b(?:acoustic|audio|voice|style|emotion|paralinguistic)\s+(?:tags?|labels?|metadata|descriptors?)\b|"
                r"(?:音響|音声|スタイル|感情)タグ|(?:音響|音声)(?:ラベル|メタデータ|記述タグ)|ボイスインストラクト|"
                r"(?:음향|오디오|음성|스타일|감정)\s*(?:태그|라벨|레이블|메타데이터)|"
                r"\b(?:akustik|audio|stimmen|stil)-?(?:tags?|labels?|metadaten)\b|"
                r"\b(?:balises?|[eé]tiquettes?)\s+(?:acoustiques?|audio|vocales?|de\s+style)\b|"
                r"\b(?:etiquetas?|metadatos?)\s+(?:ac[uú]stic[oa]s?|de\s+audio|de\s+voz|de\s+estilo)\b|"
                r"\b(?:etichett[ae]|metadati)\s+(?:acustic[oaie]|audio|vocal[ei]|di\s+stile)\b|"
                r"\b(?:акустическ\w+|аудио|голосовы\w+|стилев\w+)\s*(?:тег\w*|метк\w*|метаданн\w*)\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "en_source",
        re.compile(
            pattern = (
                r"\b(?:provided|given|supplied)\s+(?:text|data|list|segments?|timestamps?|intervals?|info|information|input|words?|dialogue|speech|audio)\b|"
                r"\b(?:text|data|list|segments?|timestamps?|intervals?|input|format)\s+(?:provided|given|supplied|listed|mentioned)\b|"
                r"\b(?:in|from)\s+the\s+(?:prompt|input\s+(?:text|data|list|segments?))\b|"
                r"\bthe\s+prompt\s+(?:says|asks|states|gives|provides|shows|specifies|is\s+translated|was\s+translated)\b|"
                r"\b(?:user|specific)\s+prompt\b|"
                r"\bcontext\s+of\s+the\s+prompt\b|"
                r"\blook(?:ing)?\s+closer\s+at\s+the\s+prompt\b|"
                r"\blooking\s+at\s+the\s+format\s+provided\b|"
                r"\beach\s+line\s+has\s+a\s+range\b|"
                r"\bspelling\s+similarity\b|"
                r"\bin\s+bold\s+text\b|"
                r"\b(?:the\s+user|accidentally)\s+typed\b|"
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
                r"根据(?:视频中|题目中|上面)?的提示|"
                r"您(?:原本|可能)想输入|您提供的句子"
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
                r"\bсодержащийся\s+текст\b|"
                r"\bпредложения\s+с\s+метками\s+времени\b|"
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
                r"\btexto\s+original\b|"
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
                r"\b(?:texte|donn[eé]es|segments?|intervalles?|mots)\s+(?:fournis?|donn[eé]e?s?)\b|"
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
                r"\bdas\s+linhas\s+que\s+t[êe]m\s+tempo\b|"
                r"\blinha\s+\d+\b|"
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
                r"\b(?:testo|dati|segmenti|intervalli|punti\s+di\s+tempo)(?:\s+temporali)?\s+(?:fornit[oi]|dat[oi])\b|"
                r"\blista\s+originale\b|"
                r"\bdata\s+di\s+origine\s+del\s+prompt\b|"
                r"\bnel\s+prompt\b|"
                r"\bdall['’]utente\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "ja_source",
        re.compile(
            pattern = (
                r"(?:提供された|与えられた|提示された|入力された)(?:テキスト|データ|情報|区間|リスト|文章)|"
                r"区間ごとのテキスト|区間\s*\d+(?:\.\d+)?\s*から\s*\d+(?:\.\d+)?\s*までのテキスト|"
                r"問題文のリスト|元のデータ|"
                r"原文(?:の区間|を参照|を確認|から|によると|では|にある|をそのまま)|"
                r"「あなたが聞いた内容」(?:を提示|なので)"
            ),
        ),
    ),
    (
        "ko_source",
        re.compile(
            pattern = r"(?:제공된|주어진)\s*(?:문장|텍스트|데이터|구간|정보|목록|내용)",
        ),
    ),
)

# Tier B2：思考/回答元提示与多语种隐藏格式禁令回声短语
_TIER_B_META_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    (
        "en_meta",
        re.compile(
            pattern = (
                r"\b(?:internal\s+(?:reasoning|monologue|thought|thinking|steps?)|"
                r"final\s+(?:answer|response|output)\s+(?:should|must|will)|"
                r"without\s+(?:any\s+)?(?:introductory|numbering|interval)\s+(?:phrases?|labels?)|"
                r"(?:complete|full)\s+sentence\s+range|"
                r"identify\s+the\s+full\s+sentences\s+spanning\s+\d+\.\d+s?\s+to\s+\d+\.\d+s?|"
                r"0\.1s?\s+resolution|"
                r"with\s+no\s+numbering,\s*timestamps|"
                r"no\s+numbered\s+list,\s*bracketed\s+intervals)\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "zh_meta",
        re.compile(
            pattern = (
                r"内心思考(?:阶段|过程)?|内部推理|思维链|最终(?:正式)?回答(?:中|里)?(?:不要|不加|只|需)|"
                r"按(?:每\s*)?0\.1\s*秒(?:的)?(?:时间)?分段|按\s*0\.1\s*秒|"
                r"精确到\s*0\.1\s*秒|不(?:要|带)(?:列)?编号[、，,](?:不要带)?(?:时间戳|方括号)"
            ),
        ),
    ),
    (
        "ru_meta",
        re.compile(
            pattern = (
                r"\bвнутренн\w+\s+(?:рассужден\w*|список|анализ\w*)\b|"
                r"\b(?:финальн\w+|окончательн\w+)\s+(?:ответ\w*|вывод\w*)\b|"
                r"\bбез\s+нумерованного\s+списка\b|"
                r"\bбез\s+нумерации\b|"
                r"\bквадратных\s+скобок\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "es_meta",
        re.compile(
            pattern = (
                r"\b(?:razonamiento\s+interno|respuesta\s+final|"
                r"sin\s+(?:n[uú]meros|numeraci[oó]n)\s+(?:ni|o)\s+(?:marcadores\s+temporales|marcas\s+de\s+tiempo)|"
                r"sin\s+numeraci[oó]n|sin\s+lista\s+numerada|marcadores\s+temporales)\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "fr_meta",
        re.compile(
            pattern = (
                r"\b(?:raisonnement\s+interne|r[eé]ponse\s+finale|r[eé]flexion\s+interne|"
                r"(?:pas\s+de|sans)\s+num[eé]rotation|"
                r"(?:pas\s+d['’]|sans\s+)(?:horaire|horodatage)|"
                r"pas\s+d['’]introduction|"
                r"rep[èe]re\s+le\s+passage\s+demand[eé])\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "de_meta",
        re.compile(
            pattern = (
                r"\b(?:innere[rn]?\s+(?:gedanken\w*|überlegung\w*|monolog)|endgültige\s+antwort|"
                r"ohne\s+(?:nummerierung|nummerierte\s+liste)|eckige\s+zeitklammern|"
                r"0[.,]1-?sekunden-?schritte)\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "pt_meta",
        re.compile(
            pattern = (
                r"\b(?:racioc[ií]nio\s+interno|resposta\s+final|"
                r"sem\s+numera[çc][ãa]o|sem\s+lista\s+numerada|colchetes\s+de\s+intervalo)\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "it_meta",
        re.compile(
            pattern = (
                r"\b(?:ragionamento\s+interno|risposta\s+finale|output\s+finale|"
                r"senza\s+numerazione|senza\s+numeri\s+(?:o|n[eé]|e)\s+orari|"
                r"orari\s*,\s*premesse|premesse\s+n[eé]\s+spiegazioni)\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    (
        "ja_meta",
        re.compile(
            pattern = (
                r"内面の思考(?:段階)?|内部思考(?:段階)?|思考段階|最終回答では|"
                r"0\.1\s*秒刻み|重複なし[・、,]\s*昇順|番号[・、,]時刻[・、,]前置き|"
                r"番号や時刻(?:を|が|は)?(?:付け|付さ)|尋ねられた箇所を特定してください|"
                r"一字一句そのままの言葉だけを直接述べ"
            ),
        ),
    ),
    (
        "ko_meta",
        re.compile(
            pattern = (
                r"내면의\s*사고(?:\s*단계)?|내부\s*사고(?:\s*단계)?|사고\s*단계|"
                r"최종\s*답변에서는|추가\s*설명이\s*없습니다|"
                r"1\s*~\s*k\s*까지|0\s*~\s*k\s*시간\s*순|0\.1\s*초\s*단위|"
                r"번호\s*목록이나\s*대괄호|완전한\s*문장\s*범위"
            ),
        ),
    ),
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


def _check_think_external_index_jump(think_body: str, norm_source: str) -> list[dict]:
    """检测 5A/5B 思考区是否跳号引用了远大于自身所列时间线最大编号 M 的外部清单编号。"""
    if not think_body:
        return []
    timeline_nums: list[int] = []
    non_timeline_lines: list[str] = []
    for line in str(think_body).splitlines():
        match = _THINK_TIMELINE_INDEX_RE.match(string = line)
        if match is not None:
            timeline_nums.append(int(match.group(1)))
        else:
            non_timeline_lines.append(line)
    if not timeline_nums:
        return []

    max_listed = max(timeline_nums)
    rest = "\n".join(non_timeline_lines)
    if not rest:
        return []

    findings: list[dict] = []

    def _in_source(num: int) -> bool:
        if not norm_source:
            return False
        return re.search(pattern = rf"(?<!\d){num}(?!\d)", string = norm_source) is not None

    # 1. 显式整体范围引用（如 "от 1 до 30" / "from 1 to 30 sentences"）
    for kind, pattern in (("ru_range", _EXT_RANGE_RU_RE), ("en_range", _EXT_RANGE_EN_RE)):
        for match in pattern.finditer(string = rest):
            val = int(match.group(1))
            if val > max_listed + 3 and val <= 500 and not _in_source(num = val):
                findings.append({
                    "kind": kind,
                    "max_listed": max_listed,
                    "referenced": val,
                    "match": match.group(0).strip(),
                })

    # 2. 折叠跳号区间行（如 "7-8: ..."、"12-15: ..."、"8-12: ..."）
    for match in _EXT_COMPRESSED_LINE_RE.finditer(string = rest):
        lo = int(match.group(1))
        hi = int(match.group(2))
        if max_listed <= lo < hi <= 500 and hi > max_listed + 2:
            findings.append({
                "kind": "compressed_range_line",
                "max_listed": max_listed,
                "referenced": hi,
                "match": match.group(0).strip(),
            })

    # 3. 多次括号跳号引用（如 (17)、(18)、(19)、(20)、(21)）
    paren_vals: dict[int, str] = {}
    for match in _EXT_PAREN_INDEX_RE.finditer(string = rest):
        val = int(match.group(1))
        if val > max_listed + 2 and val <= 500 and not _in_source(num = val):
            paren_vals.setdefault(val, match.group(0).strip())
    if len(paren_vals) >= 2:
        findings.append({
            "kind": "paren_index_jump",
            "max_listed": max_listed,
            "referenced": sorted(paren_vals.keys())[:6],
        })

    # 4. 多次显式编号标签引用（如 "문장 30"、"Предложение 25"）
    label_vals: dict[int, str] = {}
    for match in _EXT_LABEL_INDEX_RE.finditer(string = rest):
        val = int(match.group(1))
        if val > max_listed + 2 and val <= 500 and not _in_source(num = val):
            label_vals.setdefault(val, match.group(0).strip())
    if len(label_vals) >= 2:
        findings.append({
            "kind": "label_index_jump",
            "max_listed": max_listed,
            "referenced": sorted(label_vals.keys())[:6],
        })

    return findings


def _check_cross_script_and_emoji(
    think_body: str,
    answer: str,
    lang: str | None,
    task_group: str | None,
    source_transcript: str,
) -> tuple[list[dict], list[dict]]:
    """检测跨语种乱码字符污染（非中日汉字/非俄西里尔）及 5A/5B 无关 emoji 污染，支持原话豁免。"""
    script_hits: list[dict] = []
    emoji_hits: list[dict] = []
    norm_lang = str(lang or "").strip().lower()
    src = str(source_transcript or "")
    src_mentions_cjk = _SOURCE_MENTIONS_CJK_RE.search(string = src) is not None
    src_mentions_cyr = _SOURCE_MENTIONS_CYR_RE.search(string = src) is not None

    for scope_name, scope_text in (("think", think_body), ("answer", answer)):
        if not scope_text:
            continue

        # 1. 非中日语言夹带中文汉字污染（韩语允许括号内常规汉字注释如 韓國，拦截非括号汉字污染）
        if norm_lang in _KNOWN_NON_HAN_LANGS and not src_mentions_cjk:
            for match in _HAN_RUN_RE.finditer(string = scope_text):
                token = match.group(0)
                if token in src:
                    continue
                if norm_lang == "ko":
                    left_ch = scope_text[match.start() - 1] if match.start() > 0 else ""
                    right_ch = scope_text[match.end()] if match.end() < len(scope_text) else ""
                    if left_ch in ("(", "（") and right_ch in (")", "）"):
                        continue
                snippet = scope_text[max(0, match.start() - 20): min(len(scope_text), match.end() + 20)].replace("\n", " ")
                script_hits.append({
                    "scope": scope_name,
                    "kind": "unexpected_hanzi",
                    "lang": norm_lang,
                    "term": token,
                    "snippet": snippet,
                })

        # 2. 非西里尔语言夹带西里尔字母污染
        if norm_lang and norm_lang != "unknown" and norm_lang not in _CYR_ALLOWED_LANGS and not src_mentions_cyr:
            for match in _CYR_RUN_RE.finditer(string = scope_text):
                token = match.group(0)
                if token in src:
                    continue
                snippet = scope_text[max(0, match.start() - 20): min(len(scope_text), match.end() + 20)].replace("\n", " ")
                script_hits.append({
                    "scope": scope_name,
                    "kind": "unexpected_cyrillic",
                    "lang": norm_lang,
                    "term": token,
                    "snippet": snippet,
                })

        # 3. 5A/5B 中出现随机音乐或无关 emoji（5A 允许原话已有 emoji 豁免，5B 为概括任务一律拦截）
        if task_group in ("5A", "5B"):
            for match in _EMOJI_RE.finditer(string = scope_text):
                ch = match.group(0)
                if task_group == "5A" and ch in src:
                    continue
                snippet = scope_text[max(0, match.start() - 20): min(len(scope_text), match.end() + 20)].replace("\n", " ")
                emoji_hits.append({
                    "scope": scope_name,
                    "kind": "unexpected_emoji",
                    "term": ch,
                    "snippet": snippet,
                })

    return script_hits, emoji_hits


def _check_soft_think_repetition(think_body: str) -> dict | None:
    """检测超过 2,500 字符且存在高比例重复行或近似重复段落/结论句的思考区车轱辘循环。"""
    text = str(think_body or "")
    if len(text) < _SOFT_REPEAT_MIN_CHARS:
        return None

    # 1. 行级重复（规范化后长度 >= 12 的非空行）
    lines = [
        re.sub(pattern = r"\s+", repl = " ", string = ln.strip().casefold())
        for ln in text.splitlines()
        if len(ln.strip()) >= 12
    ]
    line_counts = Counter(lines)
    dup_lines = sum(cnt - 1 for cnt in line_counts.values() if cnt >= 2)
    dup_line_ratio = (dup_lines / len(lines)) if lines else 0.0
    max_line_cnt = max(line_counts.values()) if line_counts else 0

    # 2. 句/段级近似重复（CJK 采用较短字长与 4-gram，拉丁/西里尔采用 6-gram）
    cjk_ratio = len(_CJK_CHAR_RE.findall(string = text)) / max(1, len(text))
    min_sent_len = 18 if cjk_ratio >= 0.25 else 35
    gram_k = 4 if cjk_ratio >= 0.25 else 6
    norm = re.sub(pattern = r"\s+", repl = " ", string = text.casefold()).strip()
    sents = [
        seg.strip()
        for seg in re.split(pattern = r"[\n。！？.!?]+", string = norm)
        if len(seg.strip()) >= min_sent_len
    ][:300]
    sent_sets = [
        {seg[i: i + gram_k] for i in range(0, len(seg) - gram_k + 1, 2)}
        for seg in sents
    ]
    rep_sents = 0
    for idx, cur in enumerate(sent_sets):
        if len(cur) < 4:
            continue
        for prev in sent_sets[:idx]:
            if len(prev) < 4:
                continue
            inter = len(cur & prev)
            if inter == 0:
                continue
            union = len(cur | prev)
            smaller = min(len(cur), len(prev))
            if (inter / union) >= 0.50 or (inter / smaller) >= 0.75:
                rep_sents += 1
                break
    rep_sent_ratio = (rep_sents / len(sents)) if sents else 0.0

    hit_lines = (dup_lines >= 6 and dup_line_ratio >= 0.20) or (max_line_cnt >= 4 and dup_line_ratio >= 0.15)
    hit_sents = rep_sents >= 5 and rep_sent_ratio >= 0.15
    if not (hit_lines or hit_sents):
        return None
    return {
        "think_chars": len(text),
        "dup_lines": dup_lines,
        "dup_line_ratio": round(number = dup_line_ratio, ndigits = 4),
        "max_line_cnt": max_line_cnt,
        "rep_sents": rep_sents,
        "total_sents": len(sents),
        "rep_sent_ratio": round(number = rep_sent_ratio, ndigits = 4),
    }


def _has_ascending_sequence(nums: list[int], min_run: int = 3) -> bool:
    """检查整数列表中是否存在连续递增（相邻差 1）且长度达到 min_run 的编号序列。"""
    if len(nums) < min_run:
        return False
    run = 1
    for prev, cur in zip(nums, nums[1:]):
        if cur == prev + 1:
            run += 1
            if run >= min_run:
                return True
        else:
            run = 1
    return False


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
        "layer1_answer_format": [],
        "layer1_template_echo": [],
        "layer1_v2_bracket": [],
        "layer1_think_index_jump": [],
        "layer1_script_pollution": [],
        "layer1_think_soft_repetition": [],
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

        # 非方括号变体时间戳（中文括弧时间段、带单位方括号、波浪/连字符时间轴）
        zh_paren_matches = [
            m.group(0).strip()
            for m in _ANSWER_ZH_PAREN_INTERVAL_RE.finditer(string = answer)
            if not norm_source or _norm_text(text = m.group(0)) not in norm_source
        ]
        if zh_paren_matches:
            add_reason(code = "layer1:answer_variant_interval")
            hits["layer1_answer_interval"].append({"code": "answer_zh_paren_interval", "matches": zh_paren_matches[:5]})

        bracket_unit_matches = [
            m.group(0).strip()
            for m in _ANSWER_BRACKET_UNIT_INTERVAL_RE.finditer(string = answer)
            if not norm_source or _norm_text(text = m.group(0)) not in norm_source
        ]
        if bracket_unit_matches:
            add_reason(code = "layer1:answer_variant_interval")
            hits["layer1_answer_interval"].append({"code": "answer_bracket_unit_interval", "matches": bracket_unit_matches[:5]})

        tilde_range_matches = [
            m.group(0).strip()
            for m in _ANSWER_TILDE_TIME_RANGE_RE.finditer(string = answer)
            if not norm_source or _norm_text(text = m.group(0)) not in norm_source
        ]
        if (task_group in ("5A", "5B") and len(tilde_range_matches) >= 1) or len(tilde_range_matches) >= 2:
            add_reason(code = "layer1:answer_variant_interval")
            hits["layer1_answer_interval"].append({"code": "answer_tilde_time_range", "matches": tilde_range_matches[:5]})

        # 5A 专属格式泄露：裸小数秒、逐词内联编号、异常逐块硬换行
        if task_group == "5A":
            bare_dec_tokens = [
                m.group(0)
                for m in _BARE_DECIMAL_RE.finditer(string = answer)
                if not norm_source or m.group(0) not in norm_source
            ]
            if len(bare_dec_tokens) >= 2:
                bare_vals = [float(tok) for tok in bare_dec_tokens]
                if bare_vals == sorted(bare_vals) and bare_vals[-1] > bare_vals[0]:
                    add_reason(code = "layer1:answer_bare_timestamps")
                    hits["layer1_answer_format"].append({
                        "code": "answer_bare_timestamps",
                        "matches": bare_dec_tokens[:6],
                    })

            inline_nums = [int(m.group(1)) for m in _INLINE_WORD_NUMBER_RE.finditer(string = answer)]
            if _has_ascending_sequence(nums = inline_nums, min_run = 3):
                src_nums = [int(m.group(1)) for m in _INLINE_WORD_NUMBER_RE.finditer(string = str(source_transcript or ""))]
                if not _has_ascending_sequence(nums = src_nums, min_run = 3):
                    add_reason(code = "layer1:answer_inline_numbering")
                    hits["layer1_answer_format"].append({
                        "code": "answer_inline_numbering",
                        "numbers": inline_nums[:8],
                    })

            if "\n" not in str(source_transcript or ""):
                ans_lines = [ln.strip() for ln in answer.splitlines() if ln.strip()]
                if len(ans_lines) >= 4:
                    avg_chars = sum(len(ln) for ln in ans_lines) / len(ans_lines)
                    avg_words = sum(len(ln.split()) for ln in ans_lines) / len(ans_lines)
                    if avg_chars < 8.0 or (avg_words <= 2.0 and avg_chars < 14.0):
                        add_reason(code = "layer1:answer_chunked_newlines")
                        hits["layer1_answer_format"].append({
                            "code": "answer_chunked_newlines",
                            "line_count": len(ans_lines),
                            "avg_chars": round(number = avg_chars, ndigits = 2),
                            "avg_words": round(number = avg_words, ndigits = 2),
                        })

    # ---------------- Layer 1.4：思考区跳号引用、跨语种污染、柔和车轱辘重复 ----------------
    if thinking and think_body and task_group in ("5A", "5B"):
        jump_hits = _check_think_external_index_jump(think_body = think_body, norm_source = norm_source)
        if jump_hits:
            add_reason(code = "layer1:think_external_index_jump")
            hits["layer1_think_index_jump"].extend(jump_hits)

    script_hits, emoji_hits = _check_cross_script_and_emoji(
        think_body = think_body,
        answer = answer,
        lang = lang,
        task_group = task_group,
        source_transcript = source_transcript,
    )
    if script_hits:
        add_reason(code = "layer1:cross_script_pollution")
        hits["layer1_script_pollution"].extend(script_hits[:8])
    if emoji_hits:
        add_reason(code = "layer1:emoji_pollution")
        hits["layer1_script_pollution"].extend(emoji_hits[:8])

    if thinking and think_body:
        soft_rep = _check_soft_think_repetition(think_body = think_body)
        if soft_rep is not None:
            add_reason(code = "layer1:think_soft_repetition")
            hits["layer1_think_soft_repetition"].append(soft_rep)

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
