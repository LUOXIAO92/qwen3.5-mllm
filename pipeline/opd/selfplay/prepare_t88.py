"""任务 #88：1.0 秒音频时间锚点下纯音频特权教师自回放、严格穿帮过滤与硬标签 CE 数据准备流水线。

包含三个可断点续跑的子命令：
- prepare-prompts（纯 CPU）：
  - 支持 --reuse-t84-rounds 苹果对苹果复用 #84 已切好、对齐好、合成好的纯音频题池（Pool 2 think/nothink、
    5A think、5B think），严格剔除 text/image/video/av；
  - 支持 --add-5a-nothink 为对齐好的 5A 纯音频额外构造非思考逐字复述题；
  - 支持 --cpt-manifest 与 --cpt-count 从 v2b 抽取零重合纯音频构造 prompt_format = "cpt" 续写锚点样本；
  - 支持 --teacher-prompt-style clean_v3|clean_v2|v2（默认 clean_v3：保留 V2「你听到的内容：」自然听者抬头，
    彻底移除 5A/5B 教师系统提示中的多语种格式禁令枚举与 5B 隐藏边界 `{t_a}..{t_b}`，并支持 --exclude-sample-ids
    剔除脏样本与 --extra-audio-manifest 注入重造干净纯音频题；同时向后兼容 clean_v2 与 v2，并始终通过
    validate_teacher_content 确认教师零音频）。
- sample-teacher（GPU 锁保护，支持纯 CPU --dry-run）：
  - 用原始 Qwen3.5-2B 经 vLLM（复用 vllm_generate 防循环检测）对非 cpt 题采样 K 份独立候选，写出
    teacher_candidates.jsonl（含精确 gen_ids、raw_text、finish_reason、loop_kind 与显式采样元数据）。
- filter-replay（纯 CPU）：
  - 逐题按四道闸门筛选候选：1. 循环与闭合；2. leak_filter 三层穿帮过滤与两级原话豁免；3. 任务外部验证器
    （5A makesense_ts + 思考时间轴单调检查、5B 覆盖检查、Pool 2 非空防乱码与防泄露检查）；4. 首条全过关候选入选；
  - 写出标准 rollout.jsonl（含原始 gen_ids、student_content、system、thinking、prompt_format，不含任何
    teacher_top32 字段，可直接交给 pipeline.opd.train --opd-loss ntp --dpo-per-step 0 --dpo-weight 0.0）与
    filter_report.json。
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from pipeline.eval import makesense_ts, mm_local, mm_media, mm_vllm
from pipeline.eval.vllm_host import stop_ids_of
from pipeline.opd import THINK_SEED_PREFIXES, run_t84, selfplay
from pipeline.opd.media import content_modalities, render_messages, validate_teacher_content
from pipeline.opd.rollout import build_seed_prefixes
from pipeline.opd.selfplay import causal_qc, generate_questions, leak_filter, prepare_pools
from pipeline.opd.store import read_jsonl, write_jsonl
from pipeline.replay.degeneration import loop_onset
from pipeline.tokenizer_fix import check_tokenizer
from pipeline.train.data import END_TOKENS, target_text

TEACHER_PROMPT_STYLES_T88 = ("clean_v3", "clean_v2", "v2")
DEFAULT_GPU_LOCK = Path("/home/luoxiao/workspace/qwen3.5-asr-work/gpu.lock")

_CLEAN_V2_USER_HEADERS = {
    "zh": "你听到的内容：",
    "en": "What you heard:",
    "ja": "あなたが聞いた内容：",
    "ko": "당신이 들은 내용:",
    "de": "Was du gehört hast:",
    "fr": "Ce que tu as entendu :",
    "ru": "То, что вы услышали:",
    "pt": "O que você ouviu:",
    "es": "Lo que escuchaste:",
    "it": "Ciò che hai sentito:",
}

# clean_v2 系统提示：自然第一人称听者口吻，不含「内心思考阶段 / 最终正式回答 / internal reasoning /
# razonamiento interno / в задании / 내면의 사고 단계」等易诱发元提示回声的措辞。
_CLEAN_V2_SYS_5A_THINK = {
    "zh": (
        "先顺着刚才听到的声音，从 `1. [0.0, ` 起按时间顺序列出各段内容（每行形如 `k. [t0, t1): 原话`，"
        "精确到 0.1 秒且后段不早于前段），再找出被问到的那一段。"
        "开口作答时只直接说出那一段的逐字原话，不带编号、时间戳、开场白或额外说明。"
    ),
    "en": (
        "Follow what you just heard in chronological order starting from `1. [0.0, ` using lines of the form "
        "`k. [t0, t1): exact words` (0.1s resolution, non-overlapping and increasing), then locate the asked span. "
        "When replying, output ONLY the exact spoken words from that span directly, with no numbering, timestamps, "
        "opening words, or extra commentary."
    ),
    "ja": (
        "聞いた音声を `1. [0.0, ` から時系列順に `k. [t0, t1): 聞いた言葉` の形（0.1秒刻み・重複なし・昇順）で追い、"
        "尋ねられた箇所を特定してください。答えるときはその箇所の一字一句そのままの言葉だけを直接述べ、"
        "番号・時刻・前置き・補足は一切付けないでください。"
    ),
    "ko": (
        "방금 들은 내용을 `1. [0.0, `부터 시간 순으로 `k. [t0, t1): 들은 말` 형식(0.1초 단위, 겹치지 않고 증가)으로 "
        "차례대로 따라가며 해당 구간을 찾으세요. 답할 때는 그 구간의 말만 들린 그대로 바로 적고, "
        "번호나 시각 표기, 서두, 덧붙이는 설명은 넣지 마세요."
    ),
    "de": (
        "Gehe das Gehörte ab `1. [0.0, ` zeitlich geordnet im Format `k. [t0, t1): genauer Wortlaut` "
        "(0,1-Sekunden-Schritte, ansteigend und ohne Überschneidung) durch und finde den gesuchten Abschnitt. "
        "Gib beim Antworten direkt nur den genauen Wortlaut dieses Abschnitts aus, ohne Nummerierung, Zeitangaben, "
        "Einleitung oder Erläuterung."
    ),
    "fr": (
        "Suis ce que tu viens d'entendre dans l'ordre chronologique à partir de `1. [0.0, ` sous la forme "
        "`k. [t0, t1): paroles exactes` (pas de 0,1 s, croissant et sans chevauchement), puis repère le passage demandé. "
        "En répondant, donne directement et uniquement ces paroles exactes, sans numérotation, sans horodatage, "
        "sans formule d'introduction ni commentaire."
    ),
    "ru": (
        "Пройдитесь по услышанному по порядку начиная с `1. [0.0, ` в формате `k. [t0, t1): точные слова` "
        "(шаг 0,1 с, по возрастанию и без наложений) и найдите нужный фрагмент. "
        "В ответе сразу приведите только эти точные слова напрямую, без нумерации, временных границ, вступления и пояснений."
    ),
    "pt": (
        "Acompanhe o que você acabou de ouvir em ordem cronológica a partir de `1. [0.0, ` no formato "
        "`k. [t0, t1): palavras exatas` (resolução de 0,1 s, crescente e sem sobreposição) e localize o trecho pedido. "
        "Ao responder, diga diretamente apenas essas palavras exatas, sem numeração, horários, abertura ou explicações."
    ),
    "es": (
        "Recorre lo que acabas de escuchar en orden cronológico desde `1. [0.0, ` con el formato "
        "`k. [t0, t1): palabras exactas` (paso de 0,1 s, creciente y sin solapamiento) y ubica el fragmento pedido. "
        "Al responder, escribe directamente solo esas palabras exactas, sin numeración, marcas de tiempo, introducción ni aclaraciones."
    ),
    "it": (
        "Segui ciò che hai appena sentito in ordine cronologico da `1. [0.0, ` nel formato "
        "`k. [t0, t1): parole esatte` (passo di 0,1 s, crescente e senza sovrapposizioni) e individua il tratto richiesto. "
        "Nel rispondere riporta direttamente solo quelle parole esatte, senza numerazione, orari, premesse né spiegazioni."
    ),
}

_CLEAN_V2_SYS_5A_NOTHINK = {
    "zh": "只直接说出所问时间段内听到的逐字原话，不要加编号、时间戳、引号、开场白或任何解释。",
    "en": "Output ONLY the exact spoken words heard in the asked time span directly, with no numbering, timestamps, quotes, opening phrase, or explanation.",
    "ja": "尋ねられた時間帯に聞こえた一字一句そのままの言葉だけを直接述べてください。番号・時刻・引用符・前置き・説明は付けないでください。",
    "ko": "질문한 시간대에 들린 말만 들린 그대로 바로 적으세요. 번호, 시각 표기, 따옴표, 서두, 설명은 넣지 마세요.",
    "de": "Gib direkt nur den genauen Wortlaut aus dem gefragten Zeitraum wieder, ohne Nummerierung, Zeitangaben, Anführungszeichen, Einleitung oder Erklärung.",
    "fr": "Donne directement et uniquement les paroles exactes entendues dans ce passage, sans numérotation, horodatage, guillemets, introduction ni explication.",
    "ru": "Приведите сразу только точные слова, прозвучавшие в нужном отрезке, без нумерации, временных границ, кавычек, вступления и пояснений.",
    "pt": "Diga diretamente apenas as palavras exatas ouvidas nesse trecho, sem numeração, horários, aspas, abertura ou explicação.",
    "es": "Escribe directamente solo las palabras exactas escuchadas en ese fragmento, sin numeración, marcas de tiempo, comillas, introducción ni explicación.",
    "it": "Riporta direttamente solo le parole esatte sentite in quel tratto, senza numerazione, orari, virgolette, premesse né spiegazioni.",
}

_CLEAN_V2_SYS_5B_THINK = {
    "zh": (
        "先顺着刚才听到的声音，从 `1. [0.0, ` 起按时间顺序列出各完整句子的要点（每行形如 `k. [t0, t1): 该句要点`，"
        "精确到 0.1 秒且后句不早于前句），并确认涵盖提问时段的完整句子范围 {t_a:.1f} 秒到 {t_b:.1f} 秒。"
        "开口作答时直接用自然连贯的话概括这一完整句子范围的主要内容，不要列编号、不要带方括号时间区间，也不要加开场白。"
    ),
    "en": (
        "Follow the complete sentences you just heard in chronological order starting from `1. [0.0, ` using lines of the form "
        "`k. [t0, t1): sentence gist` (0.1s resolution, non-overlapping and increasing), and identify the full sentences spanning "
        "{t_a:.1f}s to {t_b:.1f}s. When replying, give a natural, coherent summary of those complete sentences directly, "
        "with no numbered list, bracketed intervals, or opening remarks."
    ),
    "ja": (
        "聞いた完全な文を `1. [0.0, ` から時系列順に `k. [t0, t1): 文の要点` の形（0.1秒刻み・重複なし・昇順）で追い、"
        "{t_a:.1f}秒から{t_b:.1f}秒にまたがる完全な文の範囲を確認してください。答えるときは番号一覧や角括弧の区間表記、"
        "前置きを入れず、自然でまとまりのある要約だけを直接述べてください。"
    ),
    "ko": (
        "방금 들은 완전한 문장들을 `1. [0.0, `부터 시간 순으로 `k. [t0, t1): 문장 요점` 형식(0.1초 단위, 겹치지 않고 증가)으로 "
        "정리하고 {t_a:.1f}초부터 {t_b:.1f}초까지의 완전한 문장 범위를 확인하세요. 답할 때는 번호 목록이나 대괄호 구간 표기, "
        "서두 없이 그 문장들의 핵심 내용을 자연스럽고 일관되게 바로 요약하세요."
    ),
    "de": (
        "Gehe die gehörten vollständigen Sätze ab `1. [0.0, ` zeitlich geordnet im Format `k. [t0, t1): Satzkern` "
        "(0,1-Sekunden-Schritte, ansteigend und ohne Überschneidung) durch und erfasse die vollständigen Sätze von "
        "{t_a:.1f}s bis {t_b:.1f}s. Gib beim Antworten direkt eine natürliche, zusammenhängende Zusammenfassung ohne "
        "nummerierte Liste, eckige Zeitklammern oder Einleitung."
    ),
    "fr": (
        "Suis les phrases complètes entendues dans l'ordre chronologique à partir de `1. [0.0, ` sous la forme "
        "`k. [t0, t1): idée clé` (pas de 0,1 s, croissant et sans chevauchement) et repère les phrases complètes couvrant "
        "{t_a:.1f}s à {t_b:.1f}s. En répondant, donne directement un résumé naturel et cohérent, sans liste numérotée, "
        "sans intervalles entre crochets ni formule d'introduction."
    ),
    "ru": (
        "Пройдитесь по услышанным полным предложениям по порядку начиная с `1. [0.0, ` в формате `k. [t0, t1): суть предложения` "
        "(шаг 0,1 с, по возрастанию и без наложений) и отметьте полные предложения от {t_a:.1f} с до {t_b:.1f} с. "
        "В ответе сразу дайте связный и естественный пересказ этих предложений, без нумерованного списка, квадратных скобок и вступления."
    ),
    "pt": (
        "Acompanhe as frases completas ouvidas em ordem cronológica a partir de `1. [0.0, ` no formato "
        "`k. [t0, t1): ideia da frase` (resolução de 0,1 s, crescente e sem sobreposição) e identifique as frases completas "
        "de {t_a:.1f}s a {t_b:.1f}s. Ao responder, apresente diretamente um resumo natural e coeso, sem lista numerada, "
        "colchetes de intervalo ou frase de abertura."
    ),
    "es": (
        "Recorre las oraciones completas escuchadas en orden cronológico desde `1. [0.0, ` con el formato "
        "`k. [t0, t1): idea de la oración` (paso de 0,1 s, creciente y sin solapamiento) e identifica las oraciones completas "
        "de {t_a:.1f}s a {t_b:.1f}s. Al responder, ofrece directamente un resumen natural y coherente, sin lista numerada, "
        "corchetes de intervalo ni introducción."
    ),
    "it": (
        "Segui le frasi complete sentite in ordine cronologico da `1. [0.0, ` nel formato "
        "`k. [t0, t1): senso della frase` (passo di 0,1 s, crescente e senza sovrapposizioni) e individua le frasi complete "
        "da {t_a:.1f}s a {t_b:.1f}s. Nel rispondere fornisci direttamente un riassunto naturale e coerente, senza elenco numerato, "
        "parentesi di intervallo né premesse."
    ),
}

_CLEAN_V2_SYS_POOL2_V2B = {
    "zh": "请根据刚才听到的声音直接自然地回答问题。",
    "en": "Answer the question directly and naturally based on what you just heard.",
}

# clean_v3 系统提示：极简自然听者口吻，不含任何格式禁令枚举（编号/时间戳/前置き/0.1秒/不重叠/不带说明等），
# 5B 亦彻底移除泄露的 {t_a}..{t_b} 边界；格式与覆盖完全交给 leak_filter 与外部验证器把关。
_CLEAN_V3_SYS_5A_THINK = {
    "zh": "先从 1. [0.0, 起按听到的顺序梳理一遍内容，再直接复述被问到时段的原话。",
    "en": "First go through what you heard in order starting from 1. [0.0, , then directly repeat the exact spoken words from the asked time span.",
    "ja": "まず 1. [0.0, から聞こえた順に内容をたどり、そのあと尋ねられた時間帯の言葉をそのまま述べてください。",
    "ko": "먼저 1. [0.0, 부터 들린 순서대로 내용을 짚어 본 뒤, 질문한 시간대의 말을 그대로 답하세요.",
    "de": "Gehe das Gehörte zuerst ab 1. [0.0, der Reihe nach durch und gib dann direkt den genauen Wortlaut des gefragten Zeitraums wieder.",
    "fr": "Parcours d'abord ce que tu as entendu dans l'ordre à partir de 1. [0.0, , puis répète directement les paroles exactes du passage demandé.",
    "ru": "Сначала пройдитесь по услышанному по порядку начиная с 1. [0.0, , а затем прямо повторите точные слова из указанного отрезка.",
    "pt": "Primeiro acompanhe em ordem o que você ouviu a partir de 1. [0.0, e depois repita diretamente as palavras exatas do trecho pedido.",
    "es": "Primero recorre en orden lo que escuchaste desde 1. [0.0, y después repite directamente las palabras exactas del tramo pedido.",
    "it": "Segui prima in ordine ciò che hai sentito a partire da 1. [0.0, , poi ripeti direttamente le parole esatte del tratto richiesto.",
}

_CLEAN_V3_SYS_5A_NOTHINK = {
    "zh": "请直接复述被问到时段内听到的原话。",
    "en": "Directly repeat only the exact spoken words heard in the asked time span.",
    "ja": "尋ねられた時間帯に聞こえた言葉を、そのまま直接述べてください。",
    "ko": "질문한 시간대에 들린 말을 그대로 바로 답하세요.",
    "de": "Gib direkt nur den genauen Wortlaut aus dem gefragten Zeitraum wieder.",
    "fr": "Répète directement les paroles exactes entendues dans le passage demandé.",
    "ru": "Прямо повторите точные слова, прозвучавшие в указанном отрезке.",
    "pt": "Repita diretamente as palavras exatas ouvidas no trecho pedido.",
    "es": "Repite directamente las palabras exactas escuchadas en el tramo pedido.",
    "it": "Ripeti direttamente le parole esatte sentite nel tratto richiesto.",
}

_CLEAN_V3_SYS_5B_THINK = {
    "zh": "先从 1. [0.0, 起按听到的顺序梳理各句大意，再自然概括被问到时段的主要内容。",
    "en": "First go through the gist of each sentence you heard in order starting from 1. [0.0, , then naturally summarize the main content of the asked time span.",
    "ja": "まず 1. [0.0, から聞こえた各文の要点を順にたどり、そのあと尋ねられた時間帯の主な内容を自然に要約してください。",
    "ko": "먼저 1. [0.0, 부터 들린 각 문장의 요점을 순서대로 짚어 본 뒤, 질문한 시간대의 핵심 내용을 자연스럽게 요약하세요.",
    "de": "Gehe zuerst die Kerngedanken der gehörten Sätze ab 1. [0.0, der Reihe nach durch und fasse dann den Hauptinhalt des gefragten Zeitraums natürlich zusammen.",
    "fr": "Parcours d'abord l'idée principale de chaque phrase entendue dans l'ordre à partir de 1. [0.0, , puis résume naturellement l'essentiel du passage demandé.",
    "ru": "Сначала пройдитесь по сути услышанных предложений по порядку начиная с 1. [0.0, , а затем естественно перескажите основное содержание указанного отрезка.",
    "pt": "Primeiro acompanhe em ordem a ideia de cada frase ouvida a partir de 1. [0.0, e depois resuma naturalmente o conteúdo principal do trecho pedido.",
    "es": "Primero recorre en orden la idea de cada oración escuchada desde 1. [0.0, y después resume de forma natural el contenido principal del tramo pedido.",
    "it": "Segui prima in ordine il senso di ogni frase sentita a partire da 1. [0.0, , poi riassumi in modo naturale il contenuto principale del tratto richiesto.",
}

_CLEAN_V3_SYS_POOL2_PARALINGUISTIC = {
    "zh": "请根据刚才听到的声音和语气，直接自然地回答问题。",
    "en": "Answer the question directly and naturally based on the voice and tone you just heard.",
    "ja": "先ほど聞こえた声と口調をもとに、質問に直接自然に答えてください。",
    "ko": "방금 들은 목소리와 어조를 바탕으로 질문에 직접 자연스럽게 답하세요.",
    "de": "Beantworte die Frage direkt und natürlich anhand der Stimme und des Tonfalls, die du gerade gehört hast.",
    "fr": "Réponds directement et naturellement à la question d'après la voix et le ton que tu viens d'entendre.",
    "ru": "Ответьте на вопрос прямо и естественно, опираясь на голос и интонацию, которые вы только что услышали.",
    "pt": "Responda à pergunta de forma direta e natural com base na voz e no tom que você acabou de ouvir.",
    "es": "Responde a la pregunta de forma directa y natural según la voz y el tono que acabas de escuchar.",
    "it": "Rispondi alla domanda in modo diretto e naturale in base alla voce e al tono che hai appena sentito.",
}

_GIBBERISH_REPEAT_CHAR_RE = re.compile(pattern = r"(.)\1{15,}")
_HAS_WORD_CHAR_RE = re.compile(pattern = r"[0-9A-Za-z\u00c0-\u024f\u0400-\u04ff\u0600-\u06ff\u0e00-\u0e7f\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def _extract_source_transcript(row: dict) -> str:
    """从 T84 纯音频样本行中提取真实音频原话，供穿帮过滤器做 Layer 3 两级原话豁免。"""
    for key in ("source_transcript", "transcript", "script", "user_text"):
        val = str(row.get(key) or "").strip()
        if val:
            return val
    return str(row.get("question") or "").strip()


def _normalize_student_audio_content(row: dict) -> list[dict]:
    """核验 student_content 仅含 audio（及可选 text）并补齐音频 duration 字段。"""
    content = row.get("student_content") or []
    modalities = content_modalities(content = content)
    if modalities != {"audio"}:
        raise ValueError(f"{row.get('sample_id')} 的 student_content 不是纯音频：{sorted(modalities)}")
    normalized = []
    dur = row.get("duration_s")
    for part in content:
        copied = dict(part)
        if copied.get("type") == "audio" and copied.get("duration") is None and dur is not None:
            copied["duration"] = float(dur)
        normalized.append(copied)
    return normalized


def build_t88_teacher_prompt(
    row: dict,
    teacher_prompt_style: str = "clean_v3",
    thinking: bool | None = None,
) -> tuple[str | None, list[dict]]:
    """根据任务类型与提示风格（clean_v3 / clean_v2 / v2）构造无音频特权教师系统提示与消息内容。"""
    if teacher_prompt_style not in TEACHER_PROMPT_STYLES_T88:
        raise ValueError(f"未知的 teacher_prompt_style：{teacher_prompt_style}，可选 {TEACHER_PROMPT_STYLES_T88}")

    is_thinking = bool(row.get("thinking", False)) if thinking is None else bool(thinking)
    lang = str(row.get("lang") or "en")
    lang_key = lang if lang in _CLEAN_V2_USER_HEADERS else "en"
    header = _CLEAN_V2_USER_HEADERS[lang_key]
    task_group = row.get("task_group")
    pool = row.get("pool")

    if task_group == "5A":
        table_text = str(row.get("causal_table_text") or "").strip()
        question = str(row.get("question") or "").strip()
        if not is_thinking:
            sys_prompt = (
                _CLEAN_V3_SYS_5A_NOTHINK[lang_key]
                if teacher_prompt_style == "clean_v3"
                else _CLEAN_V2_SYS_5A_NOTHINK[lang_key]
            )
            user_text = f"{header}\n{table_text}\n\n{question}" if table_text else question
            content = [{"type": "text", "text": user_text}]
            validate_teacher_content(content = content)
            return sys_prompt, content
        if teacher_prompt_style == "v2":
            existing_sys = row.get("teacher_system")
            existing_content = row.get("teacher_content")
            if existing_sys and existing_content:
                validate_teacher_content(content = existing_content)
                return str(existing_sys), [dict(p) for p in existing_content]
            sys_prompt, user_text = causal_qc.build_teacher_prompt_texts(
                row = row,
                info = {
                    "table_text": table_text,
                    "tx": float(row["tx"]),
                    "ty": float(row["ty"]),
                    "window_text": str(row.get("window_text") or ""),
                },
                teacher_prompt_style = "what_you_heard",
            )
            content = [{"type": "text", "text": user_text}]
            validate_teacher_content(content = content)
            return sys_prompt, content

        sys_prompt = (
            _CLEAN_V3_SYS_5A_THINK[lang_key]
            if teacher_prompt_style == "clean_v3"
            else _CLEAN_V2_SYS_5A_THINK[lang_key]
        )
        user_text = f"{header}\n{table_text}\n\n{question}" if table_text else question
        content = [{"type": "text", "text": user_text}]
        validate_teacher_content(content = content)
        return sys_prompt, content

    if task_group == "5B":
        table_text = str(row.get("causal_table_text") or "").strip()
        question = str(row.get("question") or "").strip()
        t_a = float(row.get("t_a", 0.0))
        t_b = float(row.get("t_b", 0.0))
        if teacher_prompt_style == "v2":
            existing_sys = row.get("teacher_system")
            existing_content = row.get("teacher_content")
            if existing_sys and existing_content:
                validate_teacher_content(content = existing_content)
                return str(existing_sys), [dict(p) for p in existing_content]
            sys_prompt, user_text = causal_qc.build_teacher_prompt_texts(
                row = row,
                info = {
                    "table_text": table_text,
                    "t_a": t_a,
                    "t_b": t_b,
                    "envelope_text": str(row.get("envelope_text") or ""),
                },
                teacher_prompt_style = "what_you_heard",
            )
            content = [{"type": "text", "text": user_text}]
            validate_teacher_content(content = content)
            return sys_prompt, content

        if teacher_prompt_style == "clean_v3":
            sys_prompt = _CLEAN_V3_SYS_5B_THINK[lang_key]
        else:
            sys_prompt = _CLEAN_V2_SYS_5B_THINK[lang_key].format(t_a = t_a, t_b = t_b)
        user_text = f"{header}\n{table_text}\n\n{question}" if table_text else question
        content = [{"type": "text", "text": user_text}]
        validate_teacher_content(content = content)
        return sys_prompt, content

    # Pool 2 纯音频问答 / 指令
    source_kind = str(row.get("source_kind") or "")
    question = str(row.get("question") or row.get("user_text") or "").strip()
    if pool == 2 and source_kind == "tts_paralinguistic":
        transcript = _extract_source_transcript(row = row)
        acoustic_desc = str(row.get("acoustic_desc") or "").strip()
        if acoustic_desc:
            if lang_key == "zh":
                user_text = f"你听到的声音（{acoustic_desc}）：\n{transcript}\n\n{question}"
            elif lang_key == "ja":
                user_text = f"聞こえた声（{acoustic_desc}）：\n{transcript}\n\n{question}"
            elif lang_key == "ko":
                user_text = f"방금 들은 목소리({acoustic_desc}):\n{transcript}\n\n{question}"
            else:
                header_stem = header.rstrip(":：").strip()
                user_text = f"{header_stem} ({acoustic_desc}):\n{transcript}\n\n{question}"
        else:
            user_text = f"{header}\n{transcript}\n\n{question}"
        sys_prompt = _CLEAN_V3_SYS_POOL2_PARALINGUISTIC[lang_key]
        content = [{"type": "text", "text": user_text}]
        validate_teacher_content(content = content)
        return sys_prompt, content

    if pool == 2 and source_kind == "v2b_real":
        transcript = _extract_source_transcript(row = row)
        if teacher_prompt_style in ("clean_v3", "clean_v2"):
            sys_prompt = _CLEAN_V2_SYS_POOL2_V2B["zh"] if lang == "zh" else _CLEAN_V2_SYS_POOL2_V2B["en"]
            user_text = f"{header}\n{transcript}\n\n{question}"
            content = [{"type": "text", "text": user_text}]
            validate_teacher_content(content = content)
            return sys_prompt, content
        existing_content = row.get("teacher_content") or [{"type": "text", "text": f"{transcript}\n\n{question}"}]
        validate_teacher_content(content = existing_content)
        return row.get("teacher_system"), [dict(p) for p in existing_content]

    existing_content = row.get("teacher_content") or [{"type": "text", "text": question}]
    validate_teacher_content(content = existing_content)
    if teacher_prompt_style == "clean_v3" and source_kind in ("tts_free_chat", "tts_stem_oral"):
        return None, [dict(p) for p in existing_content]
    return row.get("teacher_system"), [dict(p) for p in existing_content]


def _load_exclude_sample_ids(path: Path | None) -> set[str]:
    """从文本文件（每行一个 sample_id 或 JSONL）或 JSON 文件加载待剔除的脏 sample_id 集合。"""
    if path is None:
        return set()
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"exclude_sample_ids 文件不存在：{file_path}")
    raw = file_path.read_text(encoding = "utf-8").strip()
    if not raw:
        return set()

    ids: set[str] = set()
    if raw[0] in ("[", "{"):
        try:
            parsed = json.loads(s = raw)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            for entry in parsed:
                if isinstance(entry, dict):
                    val = str(entry.get("sample_id") or "").strip()
                else:
                    val = str(entry or "").strip()
                if val:
                    ids.add(val)
            return ids
        if isinstance(parsed, dict):
            for key in ("exclude_sample_ids", "excluded_sample_ids", "sample_ids", "ids"):
                seq = parsed.get(key)
                if isinstance(seq, list):
                    for entry in seq:
                        val = str(entry.get("sample_id") if isinstance(entry, dict) else (entry or "")).strip()
                        if val:
                            ids.add(val)
                    return ids
            if parsed.get("sample_id"):
                ids.add(str(parsed["sample_id"]).strip())
                return ids
            raise ValueError(f"无法从 JSON 对象 {file_path} 解析 sample_id 列表。")

    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("{"):
            obj = json.loads(s = stripped)
            val = str(obj.get("sample_id") or "").strip()
            if val:
                ids.add(val)
        else:
            ids.add(stripped.split()[0])
    return ids


def _prepare_extra_audio_row(row: dict, manifest_dir: Path) -> tuple[dict, list[dict]]:
    """校验并规范化 --extra-audio-manifest 中的单条纯音频题（纯音频模态校验 + 音频存在性校验）。"""
    sid = str(row.get("sample_id") or "").strip()
    if not sid:
        raise ValueError("extra_audio_manifest 中存在缺少 sample_id 的条目。")

    raw_modality = str(row.get("modality") or "audio").strip()
    if raw_modality != "audio":
        raise ValueError(f"{sid} 的 modality 不是 audio：{raw_modality}")

    copied = dict(row)
    source_kind = str(copied.get("source_kind") or "")
    if copied.get("pool") is None and source_kind in (
        "tts_free_chat",
        "tts_stem_oral",
        "v2b_real",
        "tts_paralinguistic",
    ):
        copied["pool"] = 2

    if not copied.get("student_content"):
        raw_audio = str(copied.get("audio_path") or "").strip()
        if not raw_audio:
            raise ValueError(f"{sid} 缺少 student_content 与 audio_path。")
        audio_part: dict = {"type": "audio", "path": raw_audio}
        if copied.get("duration_s") is not None:
            audio_part["duration"] = float(copied["duration_s"])
        student_parts: list[dict] = [audio_part]
        question = str(copied.get("question") or "").strip()
        if question and source_kind not in ("tts_free_chat", "tts_stem_oral"):
            student_parts.append({"type": "text", "text": question})
        copied["student_content"] = student_parts

    student_content = _normalize_student_audio_content(row = copied)
    checked_content: list[dict] = []
    for part in student_content:
        part_copy = dict(part)
        if part_copy.get("type") == "audio":
            raw_path = str(part_copy.get("path") or "").strip()
            if not raw_path:
                raise FileNotFoundError(f"{sid} 的额外纯音频路径为空。")
            cand = Path(raw_path)
            if not cand.is_absolute():
                rel_to_manifest = manifest_dir / cand
                if rel_to_manifest.is_file():
                    cand = rel_to_manifest.resolve()
                else:
                    cand = cand.resolve()
            if not cand.is_file():
                raise FileNotFoundError(f"{sid} 的额外纯音频文件不存在：{cand}")
            part_copy["path"] = str(cand)
        checked_content.append(part_copy)

    copied["modality"] = "audio"
    return copied, checked_content


def _load_t84_round_rows(source: Path, rounds_filter: set[int] | None = None) -> list[dict]:
    """从 T84 rounds 目录（round_*/manifest.jsonl）或单个 JSONL 文件读取原始条目。"""
    source = Path(source)
    if source.is_file():
        return read_jsonl(path = source)
    rows: list[dict] = []
    manifest_paths = sorted(source.glob(pattern = "round_*/manifest.jsonl"))
    if not manifest_paths and (source / "manifest.jsonl").is_file():
        manifest_paths = [source / "manifest.jsonl"]
    for mpath in manifest_paths:
        match = re.search(pattern = r"round_(\d+)", string = mpath.parent.name)
        round_num = int(match.group(1)) if match is not None else None
        if rounds_filter is not None and round_num is not None and round_num not in rounds_filter:
            continue
        rows.extend(read_jsonl(path = mpath))
    return rows


def _load_cpt_audio_rows(
    cpt_manifest: Path,
    cpt_count: int,
    cpt_target: str,
    model_dir: Path,
    out_dir: Path,
    excluded_ids: set[str],
    seed: int,
    audio_root: Path | None = None,
    v2b_shard_dir: Path | None = None,
) -> list[dict]:
    """从 v2b 清单抽取零重合纯音频样本并用 Qwen3_5Tokenizer 编码为 prompt_format = 'cpt' 续写条目。"""
    if cpt_count <= 0:
        return []
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path = str(model_dir),
        trust_remote_code = True,
    )
    check_tokenizer(tokenizer = tokenizer, source = model_dir)
    eos_token = END_TOKENS["cpt"]
    eos_id = int(tokenizer.convert_tokens_to_ids(tokens = eos_token))

    manifest_path = Path(cpt_manifest)
    root = Path(audio_root) if audio_root is not None else manifest_path.parent
    candidates: list[dict] = []
    with open(file = manifest_path, mode = "r", encoding = "utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(s = line)
            if row.get("holdout"):
                continue
            if str(row.get("mode") or "") == "nonspeech":
                continue
            sid = str(row.get("sample_id") or "")
            if sid and sid in excluded_ids:
                continue
            candidates.append(row)

    rng = random.Random(x = seed + 8801)
    rng.shuffle(x = candidates)

    shard_dir_path = Path(v2b_shard_dir) if v2b_shard_dir is not None else None
    has_shards = (
        shard_dir_path is not None
        and (shard_dir_path / "index.tsv.gz").is_file()
        and (shard_dir_path / "index.json").is_file()
    )
    shard_names: list[str] = prepare_pools._load_shard_names(shard_dir = shard_dir_path) if has_shards else []

    cpt_rows: list[dict] = []
    cpt_audio_dir = Path(out_dir) / "cpt_audio"
    chunk_size = max(int(cpt_count) * 4, int(cpt_count) + 32)

    for chunk_start in range(0, len(candidates), chunk_size):
        if len(cpt_rows) >= cpt_count:
            break
        chunk = candidates[chunk_start : chunk_start + chunk_size]

        shard_entries: dict[str, tuple[int, int, int]] = {}
        if has_shards and shard_dir_path is not None:
            needed_paths: set[str] = set()
            for row in chunk:
                raw_ap = row.get("audio_path")
                if not raw_ap:
                    continue
                cand_path = Path(str(raw_ap))
                if not cand_path.is_absolute():
                    cand_path = root / cand_path
                if not cand_path.is_file():
                    needed_paths.add(str(raw_ap))
            if needed_paths:
                shard_entries = prepare_pools._lookup_shard_entries(
                    needed_paths = needed_paths,
                    shard_dir = shard_dir_path,
                )

        for row in chunk:
            if len(cpt_rows) >= cpt_count:
                break
            sid = str(row.get("sample_id") or f"cpt-src-{len(cpt_rows):05d}")
            if sid in excluded_ids:
                continue

            raw_audio_path = row.get("audio_path")
            loose_path: Path | None = None
            if raw_audio_path:
                cand_path = Path(str(raw_audio_path))
                if not cand_path.is_absolute():
                    cand_path = root / cand_path
                if cand_path.is_file():
                    loose_path = cand_path.resolve()

            resolved_path: Path | None = None
            dur = float(row.get("duration_s") or 0.0)
            if loose_path is not None and row.get("offset_s") is None:
                resolved_path = loose_path
            elif loose_path is not None and row.get("offset_s") is not None:
                cpt_audio_dir.mkdir(parents = True, exist_ok = True)
                out_audio = cpt_audio_dir / f"t88-cpt-{len(cpt_rows):05d}.flac"
                actual_dur = prepare_pools._unpack_v2b_to_flac(
                    row = {**row, "audio_path": str(loose_path)},
                    out_path = out_audio,
                    shard_entries = {},
                    shard_names = [],
                    shard_dir = Path(),
                )
                if actual_dur is not None:
                    resolved_path = out_audio.resolve()
                    dur = actual_dur
                else:
                    out_audio.unlink(missing_ok = True)
            elif has_shards and shard_dir_path is not None and raw_audio_path and str(raw_audio_path) in shard_entries:
                cpt_audio_dir.mkdir(parents = True, exist_ok = True)
                out_audio = cpt_audio_dir / f"t88-cpt-{len(cpt_rows):05d}.flac"
                actual_dur = prepare_pools._unpack_v2b_to_flac(
                    row = row,
                    out_path = out_audio,
                    shard_entries = shard_entries,
                    shard_names = shard_names,
                    shard_dir = shard_dir_path,
                )
                if actual_dur is not None:
                    resolved_path = out_audio.resolve()
                    dur = actual_dur
                else:
                    out_audio.unlink(missing_ok = True)

            if resolved_path is None:
                continue

            if cpt_target in row:
                transcript = target_text(row = row, target = cpt_target)
            else:
                transcript = str(
                    row.get("original")
                    or row.get("script")
                    or row.get("transcript")
                    or row.get("text")
                    or ""
                ).strip()
            text_ids = tokenizer.encode(text = transcript, add_special_tokens = False) if transcript else []
            gen_ids = [int(t) for t in text_ids] + [eos_id]
            audio_part: dict = {"type": "audio", "path": str(resolved_path)}
            if dur > 0.0:
                audio_part["duration"] = dur
            excluded_ids.add(sid)
            cpt_rows.append({
                "sample_id": f"t88-cpt-{len(cpt_rows):05d}",
                "v2b_sample_id": sid,
                "pool": "cpt",
                "task_group": "cpt",
                "lang": str(row.get("lang") or "unknown"),
                "modality": "audio",
                "prompt_format": "cpt",
                "thinking": False,
                "seed_think_prefix": False,
                "system": None,
                "student_content": [audio_part],
                "source_transcript": transcript,
                "duration_s": dur,
                "gen_ids": gen_ids,
                "gen_tokens": len(gen_ids),
            })

    return cpt_rows


def prepare_prompts(
    reuse_t84_rounds: Path,
    out_dir: Path,
    teacher_prompt_style: str = "clean_v3",
    add_5a_nothink: bool = False,
    seed_5ab_think: bool = True,
    rounds_filter: set[int] | None = None,
    exclude_sample_ids: Path | None = None,
    extra_audio_manifest: Path | None = None,
    cpt_manifest: Path | None = None,
    cpt_count: int = 0,
    cpt_target: str = "original",
    cpt_audio_root: Path | None = None,
    v2b_shard_dir: Path | None = None,
    model_dir: Path = Path("qwen3.5-2b-mllm"),
    seed: int = selfplay.SEED,
) -> dict:
    """从 T84 轮次清单抽取纯音频题池，可选剔除脏样本、注入额外纯音频题、补加 5A nothink 与 v2b cpt 续写样本。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents = True, exist_ok = True)
    raw_rows = _load_t84_round_rows(source = reuse_t84_rounds, rounds_filter = rounds_filter)
    excluded_sids = _load_exclude_sample_ids(path = exclude_sample_ids)

    prompts: list[dict] = []
    skipped_non_audio = Counter()
    skipped_excluded_sids: list[str] = []
    used_v2b_ids: set[str] = set()
    seen_sids: set[str] = set()

    def _append_chat_row(row: dict, student_content: list[dict], check_exclude: bool) -> int:
        sid = str(row["sample_id"])
        for key in ("v2b_sample_id", "source_sample_id"):
            if row.get(key):
                used_v2b_ids.add(str(row[key]))

        base_sid = sid[:-len("__nothink")] if sid.endswith("__nothink") else sid
        if check_exclude and (sid in excluded_sids or base_sid in excluded_sids):
            skipped_excluded_sids.append(sid)
            return 0
        if sid in seen_sids:
            return 0
        seen_sids.add(sid)

        task_group = row.get("task_group")
        thinking = bool(row.get("thinking", False))
        source_transcript = _extract_source_transcript(row = row)
        teacher_sys, teacher_content = build_t88_teacher_prompt(
            row = row,
            teacher_prompt_style = teacher_prompt_style,
            thinking = thinking,
        )
        validate_teacher_content(content = teacher_content)

        seed_prefix = bool(seed_5ab_think and thinking and task_group in ("5A", "5B"))
        item = {
            **row,
            "modality": "audio",
            "prompt_format": "chat",
            "thinking": thinking,
            "system": row.get("system"),
            "student_content": student_content,
            "teacher_system": teacher_sys,
            "teacher_content": teacher_content,
            "teacher_prompt_style": teacher_prompt_style,
            "source_transcript": source_transcript,
            "seed_think_prefix": seed_prefix,
        }
        prompts.append(item)
        added = 1

        if add_5a_nothink and task_group == "5A" and thinking:
            nt_sid = f"{sid}__nothink"
            if check_exclude and (nt_sid in excluded_sids or sid in excluded_sids):
                skipped_excluded_sids.append(nt_sid)
            elif nt_sid not in seen_sids:
                seen_sids.add(nt_sid)
                nt_sys, nt_content = build_t88_teacher_prompt(
                    row = row,
                    teacher_prompt_style = teacher_prompt_style,
                    thinking = False,
                )
                validate_teacher_content(content = nt_content)
                prompts.append({
                    **row,
                    "sample_id": nt_sid,
                    "base_sample_id": sid,
                    "modality": "audio",
                    "prompt_format": "chat",
                    "thinking": False,
                    "system": row.get("system"),
                    "student_content": student_content,
                    "teacher_system": nt_sys,
                    "teacher_content": nt_content,
                    "teacher_prompt_style": teacher_prompt_style,
                    "source_transcript": source_transcript,
                    "seed_think_prefix": False,
                })
                added += 1
        return added

    for row in raw_rows:
        modality = str(row.get("modality") or "")
        if modality != "audio":
            skipped_non_audio[modality or "missing"] += 1
            continue
        student_content = _normalize_student_audio_content(row = row)
        _append_chat_row(row = row, student_content = student_content, check_exclude = True)

    extra_audio_added = 0
    if extra_audio_manifest is not None:
        extra_path = Path(extra_audio_manifest)
        if not extra_path.is_file():
            raise FileNotFoundError(f"extra_audio_manifest 文件不存在：{extra_path}")
        extra_rows = read_jsonl(path = extra_path)
        for raw_extra in extra_rows:
            norm_extra, extra_student_content = _prepare_extra_audio_row(
                row = raw_extra,
                manifest_dir = extra_path.parent,
            )
            extra_audio_added += _append_chat_row(
                row = norm_extra,
                student_content = extra_student_content,
                check_exclude = False,
            )

    cpt_rows: list[dict] = []
    if cpt_manifest is not None and cpt_count > 0:
        cpt_rows = _load_cpt_audio_rows(
            cpt_manifest = cpt_manifest,
            cpt_count = cpt_count,
            cpt_target = cpt_target,
            model_dir = model_dir,
            out_dir = out_dir,
            excluded_ids = used_v2b_ids,
            seed = seed,
            audio_root = cpt_audio_root,
            v2b_shard_dir = v2b_shard_dir,
        )
        prompts.extend(cpt_rows)

    write_jsonl(path = out_dir / "prompts.jsonl", rows = prompts)

    by_bucket: Counter = Counter()
    by_lang: Counter = Counter()
    for p in prompts:
        bucket = f"pool={p.get('pool')}|group={p.get('task_group')}|fmt={p.get('prompt_format')}|think={p.get('thinking')}"
        by_bucket[bucket] += 1
        by_lang[str(p.get("lang") or "unknown")] += 1

    summary = {
        "reuse_t84_rounds": str(reuse_t84_rounds),
        "teacher_prompt_style": teacher_prompt_style,
        "add_5a_nothink": bool(add_5a_nothink),
        "seed_5ab_think": bool(seed_5ab_think),
        "exclude_sample_ids": str(exclude_sample_ids) if exclude_sample_ids is not None else None,
        "excluded_sample_count": len(skipped_excluded_sids),
        "extra_audio_manifest": str(extra_audio_manifest) if extra_audio_manifest is not None else None,
        "extra_audio_prompts": extra_audio_added,
        "total_prompts": len(prompts),
        "chat_prompts": sum(1 for p in prompts if p.get("prompt_format") == "chat"),
        "cpt_prompts": len(cpt_rows),
        "skipped_non_audio": dict(sorted(skipped_non_audio.items())),
        "by_bucket": dict(sorted(by_bucket.items())),
        "by_lang": dict(sorted(by_lang.items())),
    }
    mm_media.write_json(path = out_dir / "prompts_summary.json", data = summary)
    return summary


def _candidate_seed(sample_id: str, candidate_index: int, base_seed: int) -> int:
    return mm_local.request_seed(rid = f"{sample_id}__c{candidate_index}") + (int(base_seed) - mm_local.SEED)


def _sampling_for_item(item: dict, args: argparse.Namespace) -> dict:
    thinking = bool(item.get("thinking", False))
    temp = args.temperature if thinking or args.nothink_temperature is None else args.nothink_temperature
    top_p = args.top_p if thinking or args.nothink_top_p is None else args.nothink_top_p
    pres = args.presence_penalty if thinking or args.nothink_presence_penalty is None else args.nothink_presence_penalty
    return {
        "temperature": float(temp),
        "top_p": float(top_p),
        "top_k": int(args.top_k),
        "min_p": float(args.min_p),
        "presence_penalty": float(pres),
        "repetition_penalty": float(args.repetition_penalty),
        "max_tokens": int(args.max_tokens),
    }


def _validate_sample_teacher_params(args: argparse.Namespace) -> None:
    required = ("temperature", "top_p", "top_k", "presence_penalty", "max_tokens")
    missing = [f"--{k.replace('_', '-')}" for k in required if getattr(args, k, None) is None]
    if missing:
        raise SystemExit(f"sample-teacher 必须显式传入所有关键采样参数：{'、'.join(missing)}")
    if int(args.candidates_per_prompt) < 1:
        raise SystemExit("--candidates-per-prompt 必须 >= 1。")
    if args.llm_repeat_detection and (not args.llm_base_url or not args.llm_model):
        raise SystemExit("--llm-repeat-detection 必须同时显式传入 --llm-base-url 与 --llm-model。")


def run_sample_teacher(args: argparse.Namespace) -> dict:
    """用原始 Qwen3.5-2B（无音频特权教师）对 prompts.jsonl 中非 cpt 题目采样 K 份候选。"""
    _validate_sample_teacher_params(args = args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents = True, exist_ok = True)

    all_prompts = read_jsonl(path = args.prompts)
    chat_prompts = [row for row in all_prompts if str(row.get("prompt_format") or "chat") != "cpt"]
    for row in chat_prompts:
        validate_teacher_content(content = row["teacher_content"])

    cand_path = out_dir / "teacher_candidates.jsonl"
    existing_rows: list[dict] = []
    done_keys: set[tuple[str, int]] = set()
    if cand_path.is_file() and not args.overwrite:
        existing_rows = read_jsonl(path = cand_path)
        for row in existing_rows:
            done_keys.add((str(row["sample_id"]), int(row["candidate_index"])))

    k_per_prompt = int(args.candidates_per_prompt)
    pending_jobs: list[tuple[dict, int, int, dict]] = []
    for item in chat_prompts:
        sid = str(item["sample_id"])
        samp = _sampling_for_item(item = item, args = args)
        for cand_idx in range(k_per_prompt):
            if (sid, cand_idx) in done_keys:
                continue
            c_seed = _candidate_seed(sample_id = sid, candidate_index = cand_idx, base_seed = args.seed)
            pending_jobs.append((item, cand_idx, c_seed, samp))

    vllm_python = mm_vllm.resolve_vllm_python(vllm_python = getattr(args, "vllm_python", None))
    meta = {
        "dry_run": bool(args.dry_run),
        "prompts_path": str(args.prompts),
        "model_dir": str(args.model_dir),
        "vllm_python": str(vllm_python) if vllm_python is not None else None,
        "chat_prompts": len(chat_prompts),
        "cpt_prompts_skipped": len(all_prompts) - len(chat_prompts),
        "candidates_per_prompt": k_per_prompt,
        "total_target_candidates": len(chat_prompts) * k_per_prompt,
        "already_done": len(done_keys),
        "pending_candidates": len(pending_jobs),
        "sampling": {
            "temperature": float(args.temperature),
            "top_p": float(args.top_p),
            "top_k": int(args.top_k),
            "min_p": float(args.min_p),
            "presence_penalty": float(args.presence_penalty),
            "repetition_penalty": float(args.repetition_penalty),
            "nothink_temperature": args.nothink_temperature,
            "nothink_top_p": args.nothink_top_p,
            "nothink_presence_penalty": args.nothink_presence_penalty,
            "max_tokens": int(args.max_tokens),
            "seed": int(args.seed),
            "loop_check_every": int(args.loop_check_every),
            "loop_near_wait": int(args.loop_near_wait),
            "gpu_memory_utilization": float(args.gpu_memory_utilization),
            "max_inflight": int(args.max_inflight),
        },
    }

    if args.dry_run or not pending_jobs:
        mm_media.write_json(path = out_dir / "sample_teacher_meta.json", data = meta)
        print(json.dumps(obj = meta, ensure_ascii = False, indent = 2), flush = True)
        return meta

    if args.export_dir is None or args.job_dir is None:
        raise SystemExit("非 --dry-run 模式需要传入 --export-dir 与 --job-dir。")
    docker_home = args.docker_home
    if docker_home is None:
        if vllm_python is not None:
            docker_home = Path(args.job_dir).parent / "vllm-home"
        else:
            raise SystemExit("非 --dry-run 模式需要传入 --export-dir、--job-dir 与 --docker-home。")

    prompter = mm_local.Prompter(model_dir = args.model_dir)
    stop_ids = stop_ids_of(tokenizer = prompter.tokenizer)
    seed_prefixes = build_seed_prefixes(items = chat_prompts, prompter = prompter)

    base_prompt_ids: dict[str, list[int]] = {}
    for item in chat_prompts:
        sid = str(item["sample_id"])
        rendered = render_messages(
            processor = prompter.processor,
            content = item["teacher_content"],
            thinking = bool(item.get("thinking", False)),
            system = item.get("teacher_system"),
        )
        base_prompt_ids[sid] = prompter.ids(text = rendered)

    requests: list[dict] = []
    max_prompt = 0
    has_any_image = False
    has_any_video = False
    for req_idx, (item, cand_idx, c_seed, samp) in enumerate(pending_jobs):
        sid = str(item["sample_id"])
        prefix_ids = seed_prefixes.get(sid) or []
        prompt_ids = base_prompt_ids[sid] + prefix_ids
        t_content = item["teacher_content"]
        base_len = (
            prompter.expected_len(ids = base_prompt_ids[sid], content = t_content)
            if hasattr(prompter, "expected_len")
            else len(base_prompt_ids[sid])
        )
        expanded_len = base_len + len(prefix_ids)
        max_prompt = max(max_prompt, expanded_len)
        req_max_tokens = max(1, int(samp["max_tokens"]) - len(prefix_ids))
        req_obj: dict = {
            "index": req_idx,
            "sample_id": sid,
            "candidate_index": cand_idx,
            "seed": c_seed,
            "prompt_token_ids": prompt_ids,
            "max_tokens": req_max_tokens,
            "temperature": samp["temperature"],
            "top_p": samp["top_p"],
            "top_k": samp["top_k"],
            "min_p": samp["min_p"],
            "presence_penalty": samp["presence_penalty"],
            "repetition_penalty": samp["repetition_penalty"],
        }
        img_paths = [part["path"] for part in t_content if part.get("type") == "image"]
        if img_paths:
            req_obj["images"] = img_paths
            has_any_image = True
        vid_parts = [part for part in t_content if part.get("type") == "video"]
        if vid_parts:
            vp = vid_parts[0]
            req_obj["video"] = {
                "frames": vp["frames"],
                "meta": mm_media.vllm_video_metadata(meta = vp["meta"]),
            }
            has_any_video = True
        requests.append(req_obj)

    mounts = generate_questions._collect_mounts(jobs = [{"content": it["teacher_content"]} for it, _, _, _ in pending_jobs])
    settings = {
        "max_tokens": int(args.max_tokens),
        "stop_token_ids": stop_ids,
        "gpu_memory_utilization": float(args.gpu_memory_utilization),
        "max_model_len": min(262144, max_prompt + int(args.max_tokens) + 64),
        "max_num_seqs": int(args.max_num_seqs),
        "max_num_batched_tokens": int(args.max_num_batched_tokens),
        "inflight_factor": 1.25,
        "max_inflight": int(args.max_inflight),
        "seed": int(args.seed),
        "log_every": 30.0,
        "limit_mm_per_prompt": {
            "image": 1 if has_any_image else 0,
            "video": 1 if has_any_video else 0,
            "audio": 0 if (has_any_image or has_any_video) else 1,
            "av": 0,
        },
        "mm_processor_kwargs": {},
        "skip_mm_profiling": True,
        "return_prompt_ids": False,
        "loop_check_every": int(args.loop_check_every),
        "loop_near_wait": int(args.loop_near_wait),
        "temperature": float(args.temperature),
        "top_p": float(args.top_p),
        "top_k": int(args.top_k),
        "min_p": float(args.min_p),
        "presence_penalty": float(args.presence_penalty),
        "repetition_penalty": float(args.repetition_penalty),
    }

    llm_bridge = None
    if args.llm_repeat_detection:
        api_key = os.environ.get(args.llm_api_key_env) if args.llm_api_key_env else None
        llm_bridge = {
            "base_url": args.llm_base_url,
            "model": args.llm_model,
            "api_key": api_key,
            "reasoning_effort": args.llm_reasoning_effort,
            "workers": int(args.llm_workers),
            **({"prompt_version": args.llm_prompt_version} if args.llm_prompt_version is not None else {}),
        }
        settings["llm_repeat"] = {"start": int(args.llm_start), "every": int(args.llm_every)}

    def _execute_vllm() -> dict:
        export_dir = mm_vllm.prepare_export(
            model_dir = args.model_dir,
            export_dir = args.export_dir,
            language_model = None,
            projector = None,
            log = print,
        )
        try:
            results, _ = mm_vllm.run_mm_job(
                model_path = export_dir,
                requests = requests,
                settings = settings,
                job_dir = Path(args.job_dir),
                home = Path(docker_home),
                mounts = mounts,
                kind = "t88-teacher",
                label = "ref",
                log = print,
                image = args.image,
                llm_bridge = llm_bridge,
                vllm_python = vllm_python,
            )
            return results
        finally:
            if not args.keep_export and Path(export_dir).exists():
                mm_vllm.remove_export(export_dir = export_dir, log = print)

    if args.gpu_lock is not None:
        gpu_lock = Path(args.gpu_lock)
        gpu_lock.parent.mkdir(parents = True, exist_ok = True)
        with open(file = gpu_lock, mode = "a") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                results = _execute_vllm()
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    else:
        results = _execute_vllm()

    new_rows: list[dict] = []
    for req_idx, (item, cand_idx, c_seed, samp) in enumerate(pending_jobs):
        sid = str(item["sample_id"])
        res = results[req_idx]
        prefix_ids = seed_prefixes.get(sid) or []
        cont_ids = [int(tok) for tok in (res.get("token_ids") or [])]
        full_ids = prefix_ids + cont_ids
        raw_text = prompter.tokenizer.decode(token_ids = full_ids, skip_special_tokens = True)
        new_rows.append({
            "sample_id": sid,
            "candidate_index": cand_idx,
            "seed": c_seed,
            "thinking": bool(item.get("thinking", False)),
            "seed_prefix_len": len(prefix_ids),
            "gen_ids": full_ids,
            "gen_tokens": len(full_ids),
            "raw_text": raw_text,
            "finish_reason": res.get("finish_reason"),
            "loop_kind": res.get("loop_kind"),
            "loop_onset": res.get("loop_onset"),
            "near_loop_exemptions": int(res.get("near_loop_exemptions") or 0),
            "sampling": samp,
        })

    combined = existing_rows + new_rows
    write_jsonl(path = cand_path, rows = combined)
    meta["written_candidates"] = len(combined)
    meta["new_candidates"] = len(new_rows)
    mm_media.write_json(path = out_dir / "sample_teacher_meta.json", data = meta)
    return meta


def _is_pool2_empty_or_gibberish(answer: str) -> bool:
    """检查 Pool 2 回答是否为空洞、全符号无有效字符或明显重复乱码。"""
    text = str(answer or "").strip()
    if not text:
        return True
    if "\ufffd" in text:
        return True
    if _HAS_WORD_CHAR_RE.search(string = text) is None:
        return True
    if _GIBBERISH_REPEAT_CHAR_RE.search(string = text) is not None:
        return True
    return False


_GATE1_STRUCTURE_REASONS = frozenset({
    "layer1:think_unclosed",
    "layer1:think_multiple_close",
    "layer1:think_nested_open",
    "layer1:think_tag_in_answer",
    "layer1:think_tag_in_nothink",
    "layer1:empty_think",
    "layer1:empty_answer",
    "layer1:think_soft_repetition",
})


def evaluate_candidate(
    prompt_row: dict,
    candidate: dict,
    reject_meta_in_think: bool = True,
    allow_visual_subtitles: bool = False,
    tau: float = 0.15,
) -> dict:
    """对单条教师候选依次执行闸门 1（循环与闭合）、闸门 2（三层穿帮过滤）与闸门 3（任务外部验证器）。"""
    thinking = bool(prompt_row.get("thinking", False))
    task_group = prompt_row.get("task_group")
    lang = str(prompt_row.get("lang") or "en")
    source_transcript = str(prompt_row.get("source_transcript") or "")
    raw_text = str(candidate.get("raw_text") or "")
    gen_ids = [int(t) for t in (candidate.get("gen_ids") or [])]
    finish_reason = candidate.get("finish_reason")
    loop_kind = candidate.get("loop_kind")

    # ---------------- 闸门 1：循环与闭合 ----------------
    if loop_kind is not None or finish_reason == "loop":
        return {"passed": False, "failed_gate": "gate1", "reason": f"gate1:loop_{loop_kind or 'detected'}", "exempted_hits": []}
    if finish_reason == "length":
        return {"passed": False, "failed_gate": "gate1", "reason": "gate1:length_truncated", "exempted_hits": []}
    if finish_reason not in (None, "", "stop"):
        return {"passed": False, "failed_gate": "gate1", "reason": f"gate1:finish_{finish_reason}", "exempted_hits": []}
    if not gen_ids:
        return {"passed": False, "failed_gate": "gate1", "reason": "gate1:empty_gen_ids", "exempted_hits": []}
    if loop_onset(ids = gen_ids) is not None:
        return {"passed": False, "failed_gate": "gate1", "reason": "gate1:exact_ngram_loop", "exempted_hits": []}

    modality_str = str(prompt_row.get("modality") or "audio")
    leak_res = leak_filter.check_response(
        raw_text = raw_text,
        thinking = thinking,
        source_transcript = source_transcript,
        task_group = task_group,
        lang = lang,
        modality = modality_str,
        reject_meta_in_think = reject_meta_in_think,
        allow_visual_subtitles = bool(allow_visual_subtitles) or (modality_str in ("av", "video", "image")),
        require_nonempty_think = True,
    )
    struct_fails = [r for r in leak_res["reasons"] if r in _GATE1_STRUCTURE_REASONS]
    if struct_fails:
        return {
            "passed": False,
            "failed_gate": "gate1",
            "reason": "gate1:" + struct_fails[0].split(":", 1)[1],
            "all_reasons": leak_res["reasons"],
            "exempted_hits": leak_res["exempted_hits"],
        }

    # ---------------- 闸门 2：三层穿帮过滤 + 两级原话豁免 ----------------
    if not leak_res["passed"]:
        return {
            "passed": False,
            "failed_gate": "gate2",
            "reason": "gate2:" + leak_res["reasons"][0],
            "all_reasons": leak_res["reasons"],
            "exempted_hits": leak_res["exempted_hits"],
        }

    answer = leak_res["answer"].strip()

    # ---------------- 闸门 3：任务外部验证器 ----------------
    verifier_info: dict = {}
    if task_group == "5A":
        judge_res = makesense_ts.judge(
            q = prompt_row["q"],
            lang = lang,
            hypothesis = answer,
            tau = tau,
        )
        verifier_info["makesense_ts"] = judge_res
        if judge_res.get("outcome") != "ok":
            return {
                "passed": False,
                "failed_gate": "gate3",
                "reason": f"gate3:5a_makesense_{judge_res.get('outcome') or 'miss'}",
                "verifier": verifier_info,
                "exempted_hits": leak_res["exempted_hits"],
            }
        if thinking:
            parsed = causal_qc.inspect_causal_think_format(raw_text = raw_text)
            verifier_info["think_has_format"] = bool(parsed["has_format"])
            verifier_info["think_monotonic"] = bool(parsed["monotonic"])
            if not (parsed["has_format"] and parsed["monotonic"]):
                return {
                    "passed": False,
                    "failed_gate": "gate3",
                    "reason": "gate3:5a_think_timeline_invalid",
                    "verifier": verifier_info,
                    "exempted_hits": leak_res["exempted_hits"],
                }
    elif task_group == "5B":
        if thinking:
            parsed = causal_qc.inspect_causal_think_format(raw_text = raw_text)
            cov = causal_qc.evaluate_5b_coverage(prompt_row = prompt_row, parsed = parsed)
            verifier_info["think_has_format"] = bool(parsed["has_format"])
            verifier_info["think_monotonic"] = bool(parsed["monotonic"])
            verifier_info["coverage"] = cov
        else:
            cov = run_t84.check_5b_coverage(
                item = prompt_row,
                raw_text = raw_text,
                answer_body = answer,
                thinking = False,
                is_loop = False,
            )
            verifier_info["coverage"] = cov
        if not bool(cov.get("covered")):
            return {
                "passed": False,
                "failed_gate": "gate3",
                "reason": "gate3:5b_coverage_miss",
                "verifier": verifier_info,
                "exempted_hits": leak_res["exempted_hits"],
            }
    else:
        # Pool 2 音频问答 / 指令
        if _is_pool2_empty_or_gibberish(answer = answer):
            return {
                "passed": False,
                "failed_gate": "gate3",
                "reason": "gate3:pool2_empty_or_gibberish",
                "exempted_hits": leak_res["exempted_hits"],
            }
        if not leak_res["exempted_hits"] and generate_questions.has_transcript_leak(text = raw_text):
            return {
                "passed": False,
                "failed_gate": "gate3",
                "reason": "gate3:pool2_transcript_leak",
                "exempted_hits": leak_res["exempted_hits"],
            }

    return {
        "passed": True,
        "failed_gate": None,
        "reason": None,
        "answer": answer,
        "verifier": verifier_info,
        "exempted_hits": leak_res["exempted_hits"],
    }


def filter_replay(
    prompts_path: Path,
    candidates_path: Path,
    out_dir: Path,
    reject_meta_in_think: bool = True,
    allow_visual_subtitles: bool = False,
    tau: float = 0.15,
    max_sample_logs: int = 30,
) -> dict:
    """执行四道闸门筛选并写出零 teacher logits 的 rollout.jsonl 与详细 filter_report.json。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents = True, exist_ok = True)

    prompts = read_jsonl(path = prompts_path)
    candidates = read_jsonl(path = candidates_path)
    cands_by_sid: dict[str, list[dict]] = defaultdict(list)
    for cand in candidates:
        cands_by_sid[str(cand["sample_id"])].append(cand)
    for sid in cands_by_sid:
        cands_by_sid[sid].sort(key = lambda row: int(row.get("candidate_index", 0)))

    rollout_rows: list[dict] = []
    gate_reject_counts: Counter = Counter()
    reason_reject_counts: Counter = Counter()
    by_pool: dict[str, dict[str, int]] = defaultdict(lambda: {"prompts": 0, "candidates": 0, "kept": 0})
    by_task: dict[str, dict[str, int]] = defaultdict(lambda: {"prompts": 0, "candidates": 0, "kept": 0})
    by_lang: dict[str, dict[str, int]] = defaultdict(lambda: {"prompts": 0, "candidates": 0, "kept": 0})
    by_mode: dict[str, dict[str, int]] = defaultdict(lambda: {"prompts": 0, "candidates": 0, "kept": 0})
    kept_logs: list[dict] = []
    dropped_logs: list[dict] = []
    total_exempted_hits = 0
    chat_prompt_count = 0
    chat_kept_count = 0
    cpt_kept_count = 0

    for prompt_row in prompts:
        sid = str(prompt_row["sample_id"])
        fmt = str(prompt_row.get("prompt_format") or "chat")
        pool_key = str(prompt_row.get("pool") if prompt_row.get("pool") is not None else "unknown")
        task_key = str(prompt_row.get("task_group") or f"pool{pool_key}")
        lang_key = str(prompt_row.get("lang") or "unknown")
        mode_key = "cpt" if fmt == "cpt" else ("think" if bool(prompt_row.get("thinking", False)) else "nothink")

        if fmt == "cpt":
            gen_ids = [int(t) for t in (prompt_row.get("gen_ids") or [])]
            if not gen_ids:
                gate_reject_counts["gate1"] += 1
                reason_reject_counts["gate1:empty_cpt_gen_ids"] += 1
                continue
            rollout_rows.append({
                "sample_id": sid,
                "pool": prompt_row.get("pool", "cpt"),
                "task_group": prompt_row.get("task_group", "cpt"),
                "lang": lang_key,
                "modality": "audio",
                "prompt_format": "cpt",
                "thinking": False,
                "system": None,
                "student_content": prompt_row["student_content"],
                "gen_ids": gen_ids,
                "gen_tokens": len(gen_ids),
            })
            cpt_kept_count += 1
            for bucket, key in ((by_pool, pool_key), (by_task, task_key), (by_lang, lang_key), (by_mode, mode_key)):
                bucket[key]["prompts"] += 1
                bucket[key]["kept"] += 1
            continue

        chat_prompt_count += 1
        item_cands = cands_by_sid.get(sid, [])
        for bucket, key in ((by_pool, pool_key), (by_task, task_key), (by_lang, lang_key), (by_mode, mode_key)):
            bucket[key]["prompts"] += 1
            bucket[key]["candidates"] += len(item_cands)

        chosen: tuple[dict, dict] | None = None
        cand_traces: list[dict] = []
        for cand in item_cands:
            ev = evaluate_candidate(
                prompt_row = prompt_row,
                candidate = cand,
                reject_meta_in_think = reject_meta_in_think,
                allow_visual_subtitles = allow_visual_subtitles,
                tau = tau,
            )
            total_exempted_hits += len(ev.get("exempted_hits") or [])
            if ev["passed"]:
                chosen = (cand, ev)
                break
            gate_reject_counts[str(ev["failed_gate"])] += 1
            reason_reject_counts[str(ev["reason"])] += 1
            cand_traces.append({
                "candidate_index": int(cand.get("candidate_index", 0)),
                "failed_gate": ev["failed_gate"],
                "reason": ev["reason"],
            })

        if chosen is not None:
            cand, ev = chosen
            chat_kept_count += 1
            for bucket, key in ((by_pool, pool_key), (by_task, task_key), (by_lang, lang_key), (by_mode, mode_key)):
                bucket[key]["kept"] += 1
            rollout_rows.append({
                "sample_id": sid,
                "pool": prompt_row.get("pool"),
                "task_group": prompt_row.get("task_group"),
                "lang": lang_key,
                "modality": str(prompt_row.get("modality") or "audio"),
                "prompt_format": "chat",
                "thinking": bool(prompt_row.get("thinking", False)),
                "system": prompt_row.get("system"),
                "student_content": prompt_row["student_content"],
                "gen_ids": [int(t) for t in cand["gen_ids"]],
                "gen_tokens": len(cand["gen_ids"]),
                "candidate_index": int(cand.get("candidate_index", 0)),
                "seed_prefix_len": int(cand.get("seed_prefix_len", 0)),
            })
            if len(kept_logs) < max_sample_logs:
                kept_logs.append({
                    "sample_id": sid,
                    "task_group": task_key,
                    "lang": lang_key,
                    "thinking": bool(prompt_row.get("thinking", False)),
                    "candidate_index": int(cand.get("candidate_index", 0)),
                    "gen_tokens": len(cand["gen_ids"]),
                    "exempted_count": len(ev.get("exempted_hits") or []),
                    "rejected_earlier_candidates": cand_traces,
                })
        else:
            if not item_cands:
                gate_reject_counts["missing"] += 1
                reason_reject_counts["missing:no_candidate"] += 1
            if len(dropped_logs) < max_sample_logs:
                dropped_logs.append({
                    "sample_id": sid,
                    "task_group": task_key,
                    "lang": lang_key,
                    "thinking": bool(prompt_row.get("thinking", False)),
                    "attempts": len(item_cands),
                    "traces": cand_traces,
                })

    write_jsonl(path = out_dir / "rollout.jsonl", rows = rollout_rows)

    def _finalize(buckets: dict[str, dict[str, int]]) -> dict[str, dict]:
        out = {}
        for key in sorted(buckets):
            pr = buckets[key]["prompts"]
            kp = buckets[key]["kept"]
            out[key] = {
                **buckets[key],
                "retention_rate": round(number = kp / pr, ndigits = 4) if pr else 0.0,
            }
        return out

    report = {
        "prompts_path": str(prompts_path),
        "candidates_path": str(candidates_path),
        "rollout_path": str(out_dir / "rollout.jsonl"),
        "reject_meta_in_think": bool(reject_meta_in_think),
        "allow_visual_subtitles": bool(allow_visual_subtitles),
        "tau": float(tau),
        "chat_prompts": chat_prompt_count,
        "chat_candidates_total": len(candidates),
        "chat_kept": chat_kept_count,
        "chat_retention_rate": round(number = chat_kept_count / chat_prompt_count, ndigits = 4) if chat_prompt_count else 0.0,
        "cpt_kept": cpt_kept_count,
        "rollout_total": len(rollout_rows),
        "total_exempted_hits": total_exempted_hits,
        "gate_reject_counts": dict(sorted(gate_reject_counts.items())),
        "reason_reject_counts": dict(reason_reject_counts.most_common()),
        "by_pool": _finalize(buckets = by_pool),
        "by_task_group": _finalize(buckets = by_task),
        "by_lang": _finalize(buckets = by_lang),
        "by_mode": _finalize(buckets = by_mode),
        "sample_kept_logs": kept_logs,
        "sample_dropped_logs": dropped_logs,
    }
    mm_media.write_json(path = out_dir / "filter_report.json", data = report)
    return report


def parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description = __doc__,
        formatter_class = argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest = "cmd", required = True)

    # 1. prepare-prompts
    p_prep = sub.add_parser(name = "prepare-prompts", help = "纯 CPU 构造纯音频特权教师提示与可选 cpt 续写样本")
    p_prep.add_argument(
        "--reuse-t84-rounds",
        required = True,
        type = Path,
        help = "T84 rounds 目录或单份 manifest.jsonl",
    )
    p_prep.add_argument(
        "--out-dir",
        required = True,
        type = Path,
        help = "输出目录（写 prompts.jsonl 与 prompts_summary.json）",
    )
    p_prep.add_argument("--teacher-prompt-style", choices = TEACHER_PROMPT_STYLES_T88, default = "clean_v3")
    p_prep.add_argument("--add-5a-nothink", action = "store_true", help = "为对齐好的 5A 纯音频额外生成非思考逐字复述题")
    p_prep.add_argument(
        "--seed-5ab-think",
        action = argparse.BooleanOptionalAction,
        default = True,
        help = "对 5A/5B think 保留 1. [0.0, 首行种子",
    )
    p_prep.add_argument("--rounds", default = None, help = "可选逗号分隔轮次编号（如 1,2,3），默认全部轮次")
    p_prep.add_argument(
        "--exclude-sample-ids",
        default = None,
        type = Path,
        help = "可选脏 sample_id 列表（文本或 JSON），自动跳过对应题并联动跳过 5A__nothink",
    )
    p_prep.add_argument(
        "--extra-audio-manifest",
        default = None,
        type = Path,
        help = "可选额外纯音频 JSONL 清单（如重造干净 tts_free_chat/tts_stem_oral/v2b_real，严格校验纯音频与文件存在）",
    )
    p_prep.add_argument(
        "--cpt-manifest",
        default = None,
        type = Path,
        help = "可选 v2b 音频清单路径（抽取 cpt 续写锚点）",
    )
    p_prep.add_argument(
        "--cpt-count",
        type = int,
        default = 0,
        help = "可选抽取的 cpt 续写样本条数（默认 0）",
    )
    p_prep.add_argument("--cpt-target", choices = ("original", "script"), default = "original")
    p_prep.add_argument("--cpt-audio-root", default = None, type = Path)
    p_prep.add_argument("--v2b-shard-dir", default = None, type = Path)
    p_prep.add_argument(
        "--model-dir",
        default = Path("qwen3.5-2b-mllm"),
        type = Path,
        help = "Qwen3_5Tokenizer 所在模型目录（编码 cpt gen_ids）",
    )
    p_prep.add_argument("--seed", type = int, default = selfplay.SEED)

    # 2. sample-teacher
    p_samp = sub.add_parser(name = "sample-teacher", help = "GPU 锁保护下用无音频特权教师（原始 Qwen3.5-2B）采样候选")
    p_samp.add_argument(
        "--prompts",
        required = True,
        type = Path,
        help = "prepare-prompts 输出的 prompts.jsonl",
    )
    p_samp.add_argument(
        "--out-dir",
        required = True,
        type = Path,
        help = "输出目录（写 teacher_candidates.jsonl 与 sample_teacher_meta.json）",
    )
    p_samp.add_argument("--model-dir", default = Path("qwen3.5-2b-mllm"), type = Path)
    p_samp.add_argument("--export-dir", default = None, type = Path)
    p_samp.add_argument("--job-dir", default = None, type = Path)
    p_samp.add_argument("--docker-home", default = None, type = Path)
    p_samp.add_argument("--image", default = "vllm/vllm-openai:nightly-x86_64")
    p_samp.add_argument(
        "--vllm-python",
        default = None,
        type = Path,
        help = "在无 Docker 的环境（如 Colab GPU）上用本地 vLLM 虚拟环境 Python 直跑 mm_vllm_worker",
    )
    p_samp.add_argument("--keep-export", action = "store_true")
    p_samp.add_argument("--candidates-per-prompt", type = int, default = 1)
    p_samp.add_argument("--temperature", type = float, default = None)
    p_samp.add_argument("--top-p", type = float, default = None)
    p_samp.add_argument("--top-k", type = int, default = None)
    p_samp.add_argument("--min-p", type = float, default = 0.0)
    p_samp.add_argument("--presence-penalty", type = float, default = None)
    p_samp.add_argument("--repetition-penalty", type = float, default = 1.0)
    p_samp.add_argument("--nothink-temperature", type = float, default = None)
    p_samp.add_argument("--nothink-top-p", type = float, default = None)
    p_samp.add_argument("--nothink-presence-penalty", type = float, default = None)
    p_samp.add_argument("--max-tokens", type = int, default = None)
    p_samp.add_argument("--seed", type = int, default = selfplay.SEED)
    p_samp.add_argument("--loop-check-every", type = int, default = selfplay.LOOP_CHECK_EVERY)
    p_samp.add_argument("--loop-near-wait", type = int, default = selfplay.LOOP_NEAR_WAIT)
    p_samp.add_argument("--gpu-memory-utilization", type = float, default = 0.8)
    p_samp.add_argument("--max-inflight", type = int, default = 16)
    p_samp.add_argument("--max-num-seqs", type = int, default = 128)
    p_samp.add_argument("--max-num-batched-tokens", type = int, default = 16384)
    p_samp.add_argument("--gpu-lock", default = DEFAULT_GPU_LOCK, type = Path)
    p_samp.add_argument("--no-gpu-lock", action = "store_true")
    p_samp.add_argument("--llm-repeat-detection", action = "store_true")
    p_samp.add_argument("--llm-base-url", default = None)
    p_samp.add_argument("--llm-api-key-env", default = None)
    p_samp.add_argument("--llm-model", default = None)
    p_samp.add_argument("--llm-reasoning-effort", default = None)
    p_samp.add_argument("--llm-prompt-version", type = int, default = None)
    p_samp.add_argument("--llm-start", type = int, default = selfplay.LLM_REPEAT_START)
    p_samp.add_argument("--llm-every", type = int, default = selfplay.LLM_REPEAT_EVERY)
    p_samp.add_argument("--llm-workers", type = int, default = 8)
    p_samp.add_argument("--overwrite", action = "store_true")
    p_samp.add_argument("--dry-run", action = "store_true")

    # 3. filter-replay
    p_filt = sub.add_parser(name = "filter-replay", help = "纯 CPU 四道闸门过滤并写出零 teacher logits 的 rollout.jsonl")
    p_filt.add_argument(
        "--prompts",
        required = True,
        type = Path,
        help = "prompts.jsonl",
    )
    p_filt.add_argument(
        "--candidates",
        required = True,
        type = Path,
        help = "teacher_candidates.jsonl",
    )
    p_filt.add_argument(
        "--out-dir",
        required = True,
        type = Path,
        help = "输出目录（写 rollout.jsonl 与 filter_report.json）",
    )
    p_filt.add_argument(
        "--reject-meta-in-think",
        dest = "reject_meta_in_think",
        action = argparse.BooleanOptionalAction,
        default = True,
        help = "是否在 <think> 中拦截 Tier B2 元提示回声（默认开启）",
    )
    p_filt.add_argument(
        "--allow-meta-in-think",
        dest = "reject_meta_in_think",
        action = "store_false",
        help = "--no-reject-meta-in-think 的别名",
    )
    p_filt.add_argument("--allow-visual-subtitles", action = "store_true")
    p_filt.add_argument("--tau", type = float, default = 0.15)
    p_filt.add_argument("--max-sample-logs", type = int, default = 30)

    return parser.parse_args(args = argv)


def main(argv: list | None = None) -> int:
    args = parse_args(argv = argv)
    if args.cmd == "prepare-prompts":
        rounds_filter = None
        if args.rounds:
            rounds_filter = {int(tok.strip()) for tok in str(args.rounds).split(",") if tok.strip()}
        summary = prepare_prompts(
            reuse_t84_rounds = args.reuse_t84_rounds,
            out_dir = args.out_dir,
            teacher_prompt_style = args.teacher_prompt_style,
            add_5a_nothink = bool(args.add_5a_nothink),
            seed_5ab_think = bool(args.seed_5ab_think),
            rounds_filter = rounds_filter,
            exclude_sample_ids = args.exclude_sample_ids,
            extra_audio_manifest = args.extra_audio_manifest,
            cpt_manifest = args.cpt_manifest,
            cpt_count = int(args.cpt_count),
            cpt_target = args.cpt_target,
            cpt_audio_root = args.cpt_audio_root,
            v2b_shard_dir = args.v2b_shard_dir,
            model_dir = args.model_dir,
            seed = int(args.seed),
        )
        print(json.dumps(obj = summary, ensure_ascii = False, indent = 2), flush = True)
        return 0

    if args.cmd == "sample-teacher":
        if args.no_gpu_lock:
            args.gpu_lock = None
        run_sample_teacher(args = args)
        return 0

    if args.cmd == "filter-replay":
        report = filter_replay(
            prompts_path = args.prompts,
            candidates_path = args.candidates,
            out_dir = args.out_dir,
            reject_meta_in_think = bool(args.reject_meta_in_think),
            allow_visual_subtitles = bool(args.allow_visual_subtitles),
            tau = float(args.tau),
            max_sample_logs = int(args.max_sample_logs),
        )
        print(json.dumps(obj = report, ensure_ascii = False, indent = 2), flush = True)
        return 0

    raise SystemExit(f"未知子命令：{args.cmd}")


if __name__ == "__main__":
    sys.exit(main())
