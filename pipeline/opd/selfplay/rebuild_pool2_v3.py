"""任务 #88（方案 B）：Pool 2 上游脏题清理与干净替换数据构建流水线。

包含可复用的纯函数校验器与 4 个 CLI 子命令：
- validate_spoken_question_v3：纯口语问题质检（拦截空串、思考标签、特殊 token、代码围栏、Markdown、
  多选题选项、18 语种元标题、LaTeX/公式/URL/路径、18 语种图像/文字/转写穿帮词、不完整句/过短过长、
  跨文字体系污染与 v2b 原话整段剧透）。
- prep-jobs（纯 CPU）：读取 built.jsonl、exclude_sample_ids.json 与 manifest-v2b.jsonl，计算精确缺口与
  buffer 槽位，为 tts_free_chat（18 语种 × 9 核心 + buffer）、tts_stem_oral、v2b_real 生成防穿帮元指令、
  提取 16 kHz mono FLAC、写出零宿主机绝对路径的 qgen_jobs_v3.jsonl / quota_plan_v3.json 与
  t88_v3_qgen_bundle.tar（附 sha256 清单）。
- generate-candidates（Colab L4 原生 vLLM 0.28.0+，无 Docker；支持纯 CPU --dry-run）：按 Qwen3_5Tokenizer
  （#77 校验）非思考模板批量生成每槽 K 条候选并逐条执行 validate_spoken_question_v3。
- make-tts-jobs（纯 CPU）：将审洗选定的 TTS 样本转成 pipeline.tts.omnivoice 兼容任务 JSONL。
- build-extra-manifest（纯 CPU）：将审洗选定样本与 OmniVoice 合成结果 / v2b 音频组装为与
  prepare_t88.py 完全兼容的 Pool 2 extra_audio_manifest_v3.jsonl。
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import random
import re
import shutil
import subprocess
import sys
import tarfile
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from pipeline.eval import mm_media
from pipeline.opd import selfplay
from pipeline.opd.selfplay import stem_meta
from pipeline.opd.store import read_jsonl, write_jsonl
from pipeline.replay import meta_prompts
from pipeline.tokenizer_fix import check_tokenizer

DEFAULT_SEED = 8803
DEFAULT_BUFFER_RATIO = 0.2
DEFAULT_FREE_CHAT_PER_LANG = 9
SAMPLING_RATE = mm_media.SAMPLING_RATE

SOURCE_KIND_ALIASES = {
    "tts_free_chat": "tts_free_chat",
    "tts_free_chat_v3": "tts_free_chat",
    "tts_stem_oral": "tts_stem_oral",
    "tts_stem_oral_v3": "tts_stem_oral",
    "v2b_real": "v2b_real",
    "v2b_real_v3": "v2b_real",
    "tts_paralinguistic": "tts_paralinguistic",
    "tts_paralinguistic_v3": "tts_paralinguistic",
}

JOB_GROUP_BY_SOURCE_KIND = {
    "tts_free_chat": "tts_free_chat_v3",
    "tts_stem_oral": "tts_stem_oral_v3",
    "v2b_real": "v2b_real_v3",
    "tts_paralinguistic": "tts_paralinguistic_v3",
}

# 29 个日常口语生活/工作/文化/旅行/科普/沟通主题（复用 meta_prompts 中已核对的 18 语种本地化名称，
# 避开 math、programming、literature、law、government 等易诱发公式/代码/阅读文章穿帮的领域）
EVERYDAY_DOMAINS = (
    "cooking",
    "travel",
    "money",
    "fitness",
    "nutrition",
    "gardening",
    "pets",
    "home_repair",
    "parenting",
    "health",
    "wellbeing",
    "languages",
    "history",
    "music",
    "art",
    "sports",
    "farming",
    "housing",
    "careers",
    "business",
    "shopping",
    "banking",
    "tourism",
    "transport",
    "environment",
    "science",
    "cars",
    "events",
    "devices",
)

ORAL_STYLES = (
    "practical_advice",
    "compare_options",
    "explain_why",
    "quick_steps",
    "troubleshoot",
    "recommend_ideas",
    "plan_prepare",
    "myth_check",
)

LISTENER_CONTEXTS = (
    "voice_assistant_busy",
    "casual_friend_chat",
    "quick_curiosity",
    "polite_help",
)

# ---------------------------------------------------------------- 18 语种口语风格与语境标签

ORAL_STYLE_LABELS = {
    "zh": {
        "practical_advice": "请教具体日常情境下的实用建议或小窍门",
        "compare_options": "对比两个常见选择，询问哪一个更合适及原因",
        "explain_why": "用通俗口语请教某种现象或做法背后的原因",
        "quick_steps": "询问做成某件日常小事的简单步骤或关键顺序",
        "troubleshoot": "描述一个日常小麻烦，询问怎样解决或避免",
        "recommend_ideas": "请对方推荐一两个贴合需求的具体点子或方案",
        "plan_prepare": "询问为即将到来的活动或安排需要提前准备什么",
        "myth_check": "核实某个常见生活说法或习惯到底有没有道理",
    },
    "en": {
        "practical_advice": "asking for practical tips or advice in a concrete daily situation",
        "compare_options": "comparing two everyday options and asking which works better and why",
        "explain_why": "asking for a simple spoken explanation of why something happens",
        "quick_steps": "asking for the main steps or right order to do something smoothly",
        "troubleshoot": "describing a small everyday snag and asking how to fix or prevent it",
        "recommend_ideas": "asking for one or two tailored everyday suggestions",
        "plan_prepare": "asking what to prepare ahead of an upcoming activity or plan",
        "myth_check": "asking whether a common everyday belief or habit actually makes sense",
    },
    "ja": {
        "practical_advice": "日常の具体的な場面での実用的なコツや助言を求める",
        "compare_options": "二つの身近な選択肢を比べてどちらが良いか理由を尋ねる",
        "explain_why": "身近な現象や習慣の理由をわかりやすい話し言葉で尋ねる",
        "quick_steps": "うまく進めるための簡単な手順や順番を尋ねる",
        "troubleshoot": "日常のちょっとした困りごとの解決法や防ぎ方を尋ねる",
        "recommend_ideas": "目的に合う具体的なおすすめや工夫を尋ねる",
        "plan_prepare": "これからの予定や行事に向けた準備のポイントを尋ねる",
        "myth_check": "よく聞く生活の常識や習慣が本当かどうか尋ねる",
    },
    "ko": {
        "practical_advice": "구체적인 일상 상황에서 실용적인 조언이나 요령을 묻기",
        "compare_options": "두 가지 흔한 선택을 비교해 어느 쪽이 더 나은지 이유 묻기",
        "explain_why": "일상 현상이나 습관의 이유를 쉬운 말로 묻기",
        "quick_steps": "무언가를 순조롭게 해내는 간단한 순서나 방법 묻기",
        "troubleshoot": "작은 일상 불편을 해결하거나 예방하는 법 묻기",
        "recommend_ideas": "상황에 맞는 실용적인 아이디어나 추천을 요청하기",
        "plan_prepare": "다가오는 일정이나 활동을 위해 미리 챙길 것 묻기",
        "myth_check": "흔히 알려진 생활 속 속설이나 습관이 맞는지 묻기",
    },
    "de": {
        "practical_advice": "nach praktischen Tipps für eine konkrete Alltagssituation fragen",
        "compare_options": "zwei gängige Möglichkeiten vergleichen und nach dem besseren Weg fragen",
        "explain_why": "nach einer einfachen mündlichen Erklärung für ein Alltagsphänomen fragen",
        "quick_steps": "nach den wichtigsten Schritten für einen reibungslosen Ablauf fragen",
        "troubleshoot": "ein kleines Alltagsproblem schildern und nach einer Lösung fragen",
        "recommend_ideas": "um ein oder zwei passende Ideen für den Alltag bitten",
        "plan_prepare": "fragen, was man für ein bevorstehendes Vorhaben vorbereiten sollte",
        "myth_check": "fragen, ob eine verbreitete Alltagsregel wirklich stimmt",
    },
    "fr": {
        "practical_advice": "demander un conseil pratique pour une situation concrète du quotidien",
        "compare_options": "comparer deux options courantes et demander laquelle choisir",
        "explain_why": "demander une explication simple à l'oral sur un phénomène courant",
        "quick_steps": "demander les grandes étapes simples pour réussir quelque chose",
        "troubleshoot": "décrire un petit souci quotidien et demander comment y remédier",
        "recommend_ideas": "demander une ou deux suggestions adaptées au besoin",
        "plan_prepare": "demander quoi préparer avant une activité ou un projet proche",
        "myth_check": "demander si une idée reçue ou une habitude courante est vraiment utile",
    },
    "ru": {
        "practical_advice": "попросить практический совет для конкретной бытовой ситуации",
        "compare_options": "сравнить два привычных варианта и спросить, какой лучше и почему",
        "explain_why": "попросить простое устное объяснение причины знакомого явления",
        "quick_steps": "спросить о простых шагах или правильном порядке действий",
        "troubleshoot": "описать небольшую бытовую трудность и спросить, как её решить",
        "recommend_ideas": "попросить пару подходящих повседневных идей",
        "plan_prepare": "спросить, что стоит подготовить заранее перед предстоящим делом",
        "myth_check": "уточнить, действительно ли верна распространённая житейская привычка",
    },
    "pt": {
        "practical_advice": "pedir uma dica prática para uma situação concreta do dia a dia",
        "compare_options": "comparar duas opções comuns e perguntar qual funciona melhor",
        "explain_why": "pedir uma explicação simples de por que algo acontece",
        "quick_steps": "perguntar os passos simples para fazer algo sem complicação",
        "troubleshoot": "descrever um pequeno contratempo diário e perguntar como resolver",
        "recommend_ideas": "pedir uma ou duas sugestões adequadas para a situação",
        "plan_prepare": "perguntar o que preparar antes de uma atividade ou plano próximo",
        "myth_check": "perguntar se um costume ou crença popular realmente faz sentido",
    },
    "es": {
        "practical_advice": "pedir un consejo práctico para una situación cotidiana concreta",
        "compare_options": "comparar dos opciones habituales y preguntar cuál conviene más",
        "explain_why": "pedir una explicación sencilla de por qué ocurre algo cotidiano",
        "quick_steps": "preguntar los pasos sencillos o el orden adecuado para hacer algo",
        "troubleshoot": "contar un pequeño problema diario y preguntar cómo solucionarlo",
        "recommend_ideas": "pedir un par de sugerencias prácticas para la ocasión",
        "plan_prepare": "preguntar qué conviene preparar antes de una actividad próxima",
        "myth_check": "preguntar si una creencia o costumbre muy común es realmente cierta",
    },
    "it": {
        "practical_advice": "chiedere un consiglio pratico per una situazione quotidiana concreta",
        "compare_options": "confrontare due scelte comuni e chiedere quale conviene di più",
        "explain_why": "chiedere una spiegazione semplice del perché accade qualcosa",
        "quick_steps": "chiedere i passaggi semplici per fare qualcosa nel modo giusto",
        "troubleshoot": "descrivere un piccolo inconveniente quotidiano e chiedere come risolverlo",
        "recommend_ideas": "chiedere un paio di suggerimenti adatti alla situazione",
        "plan_prepare": "chiedere cosa conviene preparare prima di un impegno imminente",
        "myth_check": "chiedere se una convinzione o abitudine comune sia davvero fondata",
    },
    "id": {
        "practical_advice": "meminta saran praktis untuk situasi sehari-hari yang spesifik",
        "compare_options": "membandingkan dua pilihan umum dan menanyakan mana yang lebih baik",
        "explain_why": "meminta penjelasan sederhana mengapa suatu hal bisa terjadi",
        "quick_steps": "menanyakan langkah mudah agar suatu kegiatan berjalan lancar",
        "troubleshoot": "menjelaskan kendala kecil sehari-hari dan menanyakan cara mengatasinya",
        "recommend_ideas": "meminta satu atau dua rekomendasi yang cocok dengan kebutuhan",
        "plan_prepare": "menanyakan hal yang perlu disiapkan sebelum suatu rencana atau acara",
        "myth_check": "menanyakan apakah suatu kebiasaan atau anggapan umum benar bermanfaat",
    },
    "ms": {
        "practical_advice": "meminta nasihat praktikal bagi situasi harian yang tertentu",
        "compare_options": "membandingkan dua pilihan biasa dan bertanya mana yang lebih sesuai",
        "explain_why": "meminta penjelasan mudah tentang sebab sesuatu perkara berlaku",
        "quick_steps": "bertanya langkah ringkas untuk melakukan sesuatu dengan lancar",
        "troubleshoot": "menerangkan masalah kecil harian dan bertanya cara mengatasinya",
        "recommend_ideas": "meminta satu atau dua cadangan yang sesuai dengan keperluan",
        "plan_prepare": "bertanya perkara yang perlu disediakan sebelum sesuatu rancangan",
        "myth_check": "bertanya sama ada sesuatu amalan atau tanggapan biasa benar-benar berkesan",
    },
    "th": {
        "practical_advice": "ขอคำแนะนำที่ใช้ได้จริงสำหรับสถานการณ์ในชีวิตประจำวัน",
        "compare_options": "เปรียบเทียบทางเลือกสองแบบและถามว่าแบบไหนเหมาะกว่าเพราะอะไร",
        "explain_why": "ถามเหตุผลง่ายๆ เบื้องหลังปรากฏการณ์หรือเรื่องใกล้ตัว",
        "quick_steps": "ถามขั้นตอนสั้นๆ หรือวิธีทำเรื่องหนึ่งให้ราบรื่น",
        "troubleshoot": "เล่าปัญหาเล็กๆ ในชีวิตประจำวันแล้วถามวิธีแก้ไขหรือป้องกัน",
        "recommend_ideas": "ขอคำแนะนำหรือไอเดียที่เหมาะกับความต้องการสักหนึ่งถึงสองอย่าง",
        "plan_prepare": "ถามว่าควรเตรียมตัวหรือเตรียมอะไรล่วงหน้าสำหรับกิจกรรมที่กำลังจะมาถึง",
        "myth_check": "ถามว่าความเชื่อหรือนิสัยที่ทำกันบ่อยๆ นั้นได้ผลจริงหรือไม่",
    },
    "vi": {
        "practical_advice": "hỏi mẹo hoặc lời khuyên thiết thực cho một tình huống hằng ngày",
        "compare_options": "so sánh hai lựa chọn quen thuộc và hỏi cách nào tốt hơn",
        "explain_why": "hỏi cách giải thích dễ hiểu vì sao một hiện tượng quen thuộc xảy ra",
        "quick_steps": "hỏi các bước đơn giản để làm một việc hằng ngày thuận lợi hơn",
        "troubleshoot": "kể một rắc rối nhỏ thường gặp và hỏi cách xử lý hoặc phòng tránh",
        "recommend_ideas": "nhờ gợi ý một hai phương án phù hợp với nhu cầu",
        "plan_prepare": "hỏi cần chuẩn bị những gì trước một kế hoạch hay hoạt động sắp tới",
        "myth_check": "hỏi xem một thói quen hay quan niệm phổ biến có thật sự đúng không",
    },
    "fil": {
        "practical_advice": "paghingi ng praktikal na payo para sa isang konkretong sitwasyon araw-araw",
        "compare_options": "paghahambing ng dalawang karaniwang pagpipilian at pagtatanong kung alin ang mas mainam",
        "explain_why": "paghingi ng simpleng paliwanag kung bakit nangyayari ang isang bagay",
        "quick_steps": "pagtatanong ng madaling hakbang para magawa nang maayos ang isang gawain",
        "troubleshoot": "paglalarawan ng maliit na aberya sa araw-araw at pagtatanong paano ito aayusin",
        "recommend_ideas": "paghingi ng isa o dalawang rekomendasyon na bagay sa pangangailangan",
        "plan_prepare": "pagtatanong kung ano ang dapat ihanda bago ang isang nalalapit na lakad o gawain",
        "myth_check": "pagtatanong kung totoo o epektibo nga ba ang isang karaniwang paniniwala",
    },
    "ar": {
        "practical_advice": "طلب نصيحة عملية لموقف يومي محدد",
        "compare_options": "مقارنة خيارين شائعين والسؤال عن الأفضل بينهما ولماذا",
        "explain_why": "طلب تفسير بسيط لسبب حدوث أمر مألوف في الحياة اليومية",
        "quick_steps": "السؤال عن خطوات سهلة لإنجاز أمر يومي بسلاسة",
        "troubleshoot": "وصف مشكلة يومية صغيرة والسؤال عن طريقة حلها أو تجنبها",
        "recommend_ideas": "طلب اقتراح أو اقتراحين مناسبين لحاجة معينة",
        "plan_prepare": "السؤال عما ينبغي تجهيزه مسبقاً قبل نشاط أو خطة قادمة",
        "myth_check": "التحقق مما إذا كانت عادة أو فكرة شائعة صحيحة فعلاً",
    },
    "tr": {
        "practical_advice": "somut bir günlük durum için pratik bir öneri istemek",
        "compare_options": "iki yaygın seçeneği karşılaştırıp hangisinin daha uygun olduğunu sormak",
        "explain_why": "günlük hayatta görülen bir durumun basit nedenini sormak",
        "quick_steps": "bir işi kolayca halletmenin temel adımlarını sormak",
        "troubleshoot": "küçük bir günlük aksaklığı anlatıp nasıl çözüleceğini sormak",
        "recommend_ideas": "ihtiyaca uygun bir iki somut öneri istemek",
        "plan_prepare": "yaklaşan bir plan veya etkinlik için önceden ne hazırlamak gerektiğini sormak",
        "myth_check": "yaygın bir alışkanlığın ya da inanışın gerçekten işe yarayıp yaramadığını sormak",
    },
    "fa": {
        "practical_advice": "درخواست یک راهنمایی کاربردی برای یک موقعیت مشخص روزمره",
        "compare_options": "مقایسه دو انتخاب رایج و پرسیدن اینکه کدام بهتر است و چرا",
        "explain_why": "پرسیدن توضیح ساده درباره علت یک پدیده آشنا در زندگی روزمره",
        "quick_steps": "پرسیدن مراحل ساده برای انجام راحت یک کار روزمره",
        "troubleshoot": "شرح یک دردسر کوچک روزمره و پرسیدن راه حل یا پیشگیری از آن",
        "recommend_ideas": "درخواست یک یا دو پیشنهاد مناسب برای یک نیاز روزمره",
        "plan_prepare": "پرسیدن درباره چیزهایی که پیش از یک برنامه یا فعالیت نزدیک باید آماده کرد",
        "myth_check": "پرسیدن اینکه آیا یک باور یا عادت رایج واقعاً درست و مفید است یا نه",
    },
}

LISTENER_CONTEXT_LABELS = {
    "zh": {
        "voice_assistant_busy": "正忙着做事时对着语音助手随口发问",
        "casual_friend_chat": "像给懂行的朋友发一条简短语音那样自然询问",
        "quick_curiosity": "日常生活中突然好奇，随口问一句清楚明白的问题",
        "polite_help": "礼貌清晰地向对方请教一个马上用得上的日常问题",
    },
    "en": {
        "voice_assistant_busy": "speaking hands-free to a voice assistant while busy with daily tasks",
        "casual_friend_chat": "asking a knowledgeable friend in a quick, natural voice message",
        "quick_curiosity": "asking a spontaneous everyday question out of curiosity",
        "polite_help": "politely asking an advisor for clear spoken guidance you can use right away",
    },
    "ja": {
        "voice_assistant_busy": "家事や移動中に音声アシスタントへ気軽に話しかける場面",
        "casual_friend_chat": "詳しい友人に短いボイスメッセージで尋ねるような自然な口調",
        "quick_curiosity": "日常でふと気になったことをそのまま声に出して聞く場面",
        "polite_help": "すぐ役立つ助言を丁寧に口頭で尋ねる場面",
    },
    "ko": {
        "voice_assistant_busy": "바쁜 일상 중 음성 비서에게 편하게 말을 거는 상황",
        "casual_friend_chat": "잘 아는 친구에게 짧은 음성 메시지로 자연스럽게 묻는 상황",
        "quick_curiosity": "일상에서 문득 궁금해진 점을 가볍게 물어보는 상황",
        "polite_help": "바로 써먹을 수 있는 안내를 정중하게 말로 묻는 상황",
    },
    "de": {
        "voice_assistant_busy": "nebenbei einen Sprachassistenten im Alltag fragen",
        "casual_friend_chat": "einen kundigen Freund per kurzer Sprachnachricht locker fragen",
        "quick_curiosity": "aus spontaner Neugier im Alltag eine klare Frage stellen",
        "polite_help": "höflich und direkt um einen sofort nutzbaren Rat bitten",
    },
    "fr": {
        "voice_assistant_busy": "parler à un assistant vocal tout en étant occupé au quotidien",
        "casual_friend_chat": "demander naturellement à un ami qui s'y connaît dans un court message vocal",
        "quick_curiosity": "poser spontanément une question claire par curiosité au quotidien",
        "polite_help": "demander poliment un conseil oral immédiatement utile",
    },
    "ru": {
        "voice_assistant_busy": "обратиться к голосовому помощнику по ходу повседневных дел",
        "casual_friend_chat": "естественно спросить знающего друга в коротком голосовом сообщении",
        "quick_curiosity": "спонтанно задать понятный вопрос из житейского любопытства",
        "polite_help": "вежливо попросить ясный устный совет, который сразу пригодится",
    },
    "pt": {
        "voice_assistant_busy": "falar com um assistente de voz enquanto faz tarefas do dia a dia",
        "casual_friend_chat": "perguntar de forma natural a um amigo experiente num áudio curto",
        "quick_curiosity": "fazer uma pergunta espontânea por curiosidade no dia a dia",
        "polite_help": "pedir com educação uma orientação falada simples e imediata",
    },
    "es": {
        "voice_assistant_busy": "hablar con un asistente de voz mientras haces tareas cotidianas",
        "casual_friend_chat": "preguntar con naturalidad a un amigo que sabe del tema en un audio corto",
        "quick_curiosity": "hacer una pregunta espontánea por curiosidad diaria",
        "polite_help": "pedir con amabilidad un consejo hablado claro y útil al instante",
    },
    "it": {
        "voice_assistant_busy": "parlare a un assistente vocale mentre si è occupati nelle attività quotidiane",
        "casual_friend_chat": "chiedere con naturalezza a un amico esperto in un breve messaggio vocale",
        "quick_curiosity": "fare una domanda spontanea nata da una curiosità di tutti i giorni",
        "polite_help": "chiedere con cortesia un consiglio a voce chiaro e subito utile",
    },
    "id": {
        "voice_assistant_busy": "berbicara langsung ke asisten suara sambil sibuk beraktivitas",
        "casual_friend_chat": "bertanya santai kepada teman yang paham lewat pesan suara singkat",
        "quick_curiosity": "menanyakan rasa penasaran sehari-hari secara spontan dan jelas",
        "polite_help": "meminta arahan lisan yang sopan dan langsung bisa dipakai",
    },
    "ms": {
        "voice_assistant_busy": "bercakap terus dengan pembantu suara semasa sibuk mengurus hal harian",
        "casual_friend_chat": "bertanya secara santai kepada rakan yang arif melalui pesanan suara ringkas",
        "quick_curiosity": "bertanya secara spontan kerana rasa ingin tahu dalam kehidupan seharian",
        "polite_help": "meminta panduan lisan yang sopan dan mudah diamalkan terus",
    },
    "th": {
        "voice_assistant_busy": "พูดถามผู้ช่วยเสียงระหว่างกำลังทำกิจวัตรประจำวัน",
        "casual_friend_chat": "ถามเพื่อนที่รู้เรื่องนี้แบบเป็นกันเองเหมือนส่งข้อความเสียงสั้นๆ",
        "quick_curiosity": "ถามคำถามที่สงสัยขึ้นมาในชีวิตประจำวันอย่างเป็นธรรมชาติ",
        "polite_help": "ขอคำแนะนำแบบสุภาพและชัดเจนที่นำไปใช้ได้ทันที",
    },
    "vi": {
        "voice_assistant_busy": "nói chuyện trực tiếp với trợ lý giọng nói khi đang bận việc hằng ngày",
        "casual_friend_chat": "hỏi tự nhiên một người bạn am hiểu qua tin nhắn thoại ngắn",
        "quick_curiosity": "đặt một câu hỏi nảy ra bất chợt từ sự tò mò hằng ngày",
        "polite_help": "lịch sự nhờ hướng dẫn ngắn gọn, rõ ràng để áp dụng ngay",
    },
    "fil": {
        "voice_assistant_busy": "direktang nagtatanong sa voice assistant habang abala sa gawain",
        "casual_friend_chat": "natural na nagtatanong sa kaibigang may alam sa pamamagitan ng maikling voice message",
        "quick_curiosity": "biglaang nagtatanong dahil sa kuryosidad sa araw-araw",
        "polite_help": "magalang na humihingi ng malinaw na payong magagamit agad",
    },
    "ar": {
        "voice_assistant_busy": "التحدث مباشرة إلى مساعد صوتي أثناء الانشغال بالأعمال اليومية",
        "casual_friend_chat": "سؤال صديق خبير بعفوية في رسالة صوتية قصيرة",
        "quick_curiosity": "طرح سؤال عفوي بدافع الفضول اليومي بأسلوب واضح",
        "polite_help": "طلب إرشاد شفهي واضح ومفيد فوراً بأسلوب مهذب",
    },
    "tr": {
        "voice_assistant_busy": "günlük işlerle meşgulken sesli asistana doğrudan soru sormak",
        "casual_friend_chat": "konuyu bilen bir arkadaşa kısa bir sesli mesajla doğalca sormak",
        "quick_curiosity": "günlük hayatta akla gelen bir merakı sade bir dille sormak",
        "polite_help": "hemen uygulanabilecek açık bir sözlü öneriyi nazikçe istemek",
    },
    "fa": {
        "voice_assistant_busy": "صحبت مستقیم با دستیار صوتی در حین انجام کارهای روزمره",
        "casual_friend_chat": "پرسیدن صمیمی از یک دوست آگاه در یک پیام صوتی کوتاه",
        "quick_curiosity": "پرسیدن یک سؤال خودجوش از روی کنجکاوی روزمره با زبانی ساده",
        "polite_help": "درخواست مؤدبانه برای یک راهنمایی شفاهی روشن و فوری",
    },
}

# ---------------------------------------------------------------- 三类造题模板（18 语种）

FREE_CHAT_TEMPLATES = {
    "zh": (
        "主题：{domain}\n"
        "互动方式：{style}\n"
        "口语语境：{context}\n"
        "请用简体中文写出一句到两句自然、完整、适合直接朗读发问的日常口语问题或请求（不超过 160 字，以正常中文句末标点收尾）。\n"
        "严格要求：直接输出用户开口说的话本身；绝对不要加“问题：”“提示：”或粗体标题，不要用 Markdown、列表、代码块、A/B/C/D 选项、公式或网址，"
        "不要提及任何图片、图表、表格、文字、文章、转写或阅读内容，也不要输出回答或解释。"
    ),
    "en": (
        "Topic: {domain}\n"
        "Interaction style: {style}\n"
        "Spoken context: {context}\n"
        "Write one natural, complete spoken question or request in English (1 to 2 sentences, under 180 characters, ending with normal sentence punctuation) suitable for voice input.\n"
        "Strict rules: output ONLY what the speaker says out loud. Do NOT add any title or prefix like 'Question:' or bold headers, no Markdown, bullet lists, code, A/B/C/D options, formulas, URLs, "
        "no mentions of images, charts, tables, text, articles, transcripts, or reading, and no answer or explanation."
    ),
    "ja": (
        "テーマ：{domain}\n"
        "話し方の目的：{style}\n"
        "場面：{context}\n"
        "音声入力としてそのまま読み上げられる自然で完全な日本語の質問またはお願いを1〜2文（160文字以内、通常の句点や疑問符で終える）で作成してください。\n"
        "厳守事項：話し手の発話そのものだけを出力してください。「質問：」や太字の見出し、Markdown、箇条書き、選択肢A〜D、数式、URL、画像・図表・文章・文字起こしへの言及、解答や説明は一切入れないでください。"
    ),
    "ko": (
        "주제: {domain}\n"
        "대화 방식: {style}\n"
        "상황: {context}\n"
        "음성으로 바로 말할 수 있는 자연스럽고 완전한 한국어 질문이나 요청을 1~2문장(160자 이내, 자연스러운 문장 부호로 끝맺기)으로 작성하세요.\n"
        "엄격한 규칙: 사용자가 실제로 말하는 내용만 출력하세요. '질문:' 같은 머리말이나 굵은 제목, 마크다운, 목록, A/B/C/D 보기, 수식, URL, 이미지·표·글·대본 언급, 답변이나 설명은 절대 넣지 마세요."
    ),
    "de": (
        "Thema: {domain}\n"
        "Gesprächsziel: {style}\n"
        "Kontext: {context}\n"
        "Formuliere eine natürliche, vollständige gesprochene Frage oder Bitte auf Deutsch (1 bis 2 Sätze, unter 180 Zeichen, mit normalem Satzzeichen am Ende).\n"
        "Strenge Regeln: Gib nur die gesprochene Äußerung selbst aus. Keine Überschrift oder Vorsilbe wie 'Frage:', kein Markdown, keine Listen, keine A/B/C/D-Optionen, keine Formeln oder URLs, keine Hinweise auf Bilder, Tabellen, Texte oder Transkripte und keine Antwort."
    ),
    "fr": (
        "Thème : {domain}\n"
        "Style d'échange : {style}\n"
        "Contexte oral : {context}\n"
        "Rédige une question ou demande orale naturelle et complète en français (1 à 2 phrases, moins de 180 caractères, terminée par une ponctuation normale).\n"
        "Règles strictes : affiche uniquement la parole de l'utilisateur. Aucun titre ni préfixe comme « Question : », aucun Markdown, aucune liste, aucun choix A/B/C/D, aucune formule ni URL, aucune mention d'image, tableau, texte ou transcription, et aucune réponse."
    ),
    "ru": (
        "Тема: {domain}\n"
        "Стиль обращения: {style}\n"
        "Ситуация: {context}\n"
        "Напиши один естественный, законченный устный вопрос или просьбу на русском языке (1–2 предложения, до 180 символов, с обычным знаком препинания в конце).\n"
        "Строгие правила: выведи только саму устную реплику. Без заголовков и префиксов вроде «Вопрос:», без Markdown, списков, вариантов A/B/C/D, формул, ссылок, без упоминания картинок, таблиц, текста или расшифровки, и без ответа."
    ),
    "pt": (
        "Tema: {domain}\n"
        "Estilo de conversa: {style}\n"
        "Contexto falado: {context}\n"
        "Escreva uma pergunta ou pedido falado natural e completo em português (1 a 2 frases, menos de 180 caracteres, com pontuação final normal).\n"
        "Regras rígidas: mostre apenas a fala do usuário. Sem título nem prefixo como 'Pergunta:', sem Markdown, listas, opções A/B/C/D, fórmulas ou URLs, sem mencionar imagens, tabelas, textos ou transcrições, e sem resposta."
    ),
    "es": (
        "Tema: {domain}\n"
        "Estilo oral: {style}\n"
        "Contexto: {context}\n"
        "Escribe una pregunta o petición oral natural y completa en español (1 o 2 oraciones, menos de 180 caracteres, terminada con puntuación normal).\n"
        "Reglas estrictas: devuelve únicamente lo que dice el hablante. Sin títulos ni prefijos como 'Pregunta:', sin Markdown, listas, opciones A/B/C/D, fórmulas ni URLs, sin mencionar imágenes, tablas, textos ni transcripciones, y sin respuesta."
    ),
    "it": (
        "Argomento: {domain}\n"
        "Stile orale: {style}\n"
        "Contesto: {context}\n"
        "Scrivi una domanda o richiesta parlata naturale e completa in italiano (1 o 2 frasi, sotto i 180 caratteri, con punteggiatura finale normale).\n"
        "Regole rigide: restituisci solo la frase pronunciata. Nessun titolo o prefisso come 'Domanda:', niente Markdown, elenchi, opzioni A/B/C/D, formule o URL, nessun riferimento a immagini, tabelle, testi o trascrizioni, e nessuna risposta."
    ),
    "id": (
        "Topik: {domain}\n"
        "Gaya bicara: {style}\n"
        "Situasi: {context}\n"
        "Tulis satu pertanyaan atau permintaan lisan yang alami dan lengkap dalam bahasa Indonesia (1 hingga 2 kalimat, di bawah 180 karakter, diakhiri tanda baca normal).\n"
        "Aturan ketat: keluarkan hanya ucapan pengguna saja. Tanpa judul atau awalan seperti 'Pertanyaan:', tanpa Markdown, daftar, opsi A/B/C/D, rumus, URL, tanpa menyebut gambar, tabel, teks, atau transkrip, dan tanpa jawaban."
    ),
    "ms": (
        "Topik: {domain}\n"
        "Gaya perbualan: {style}\n"
        "Situasi: {context}\n"
        "Tulis satu soalan atau permintaan lisan yang semula jadi dan lengkap dalam bahasa Melayu (1 hingga 2 ayat, bawah 180 aksara, diakhiri tanda baca biasa).\n"
        "Peraturan ketat: paparkan ucapan pengguna sahaja. Tiada tajuk atau awalan seperti 'Soalan:', tiada Markdown, senarai, pilihan A/B/C/D, formula, URL, tiada sebutan gambar, jadual, teks atau transkrip, dan tiada jawapan."
    ),
    "th": (
        "หัวข้อ: {domain}\n"
        "รูปแบบการถาม: {style}\n"
        "สถานการณ์: {context}\n"
        "เขียนคำถามหรือคำขอแบบภาษาพูดที่เป็นธรรมชาติและสมบูรณ์เป็นภาษาไทย 1 ถึง 2 ประโยค (ไม่เกิน 180 ตัวอักษร)\n"
        "กฎเคร่งครัด: แสดงเฉพาะคำพูดของผู้ถามเท่านั้น ห้ามใส่คำนำหน้าอย่าง 'คำถาม:' หรือหัวข้อตัวหนา ห้ามใช้ Markdown รายการ ตัวเลือก A/B/C/D สูตร ลิงก์ ห้ามพูดถึงรูปภาพ ตาราง ข้อความ หรือบทถอดความ และห้ามใส่คำตอบ"
    ),
    "vi": (
        "Chủ đề: {domain}\n"
        "Cách hỏi: {style}\n"
        "Ngữ cảnh nói: {context}\n"
        "Hãy viết một câu hỏi hoặc yêu cầu nói tự nhiên, trọn vẹn bằng tiếng Việt (1 đến 2 câu, dưới 180 ký tự, kết thúc bằng dấu câu bình thường).\n"
        "Quy tắc nghiêm ngặt: chỉ xuất lời người nói. Không thêm tiêu đề hay tiền tố như 'Câu hỏi:', không Markdown, danh sách, lựa chọn A/B/C/D, công thức, URL, không nhắc hình ảnh, bảng, văn bản hay bản chép, và không kèm câu trả lời."
    ),
    "fil": (
        "Paksa: {domain}\n"
        "Estilo ng pagtatanong: {style}\n"
        "Konteksto: {context}\n"
        "Sumulat ng isang natural at kumpletong pasalitang tanong o pakiusap sa Filipino (1 hanggang 2 pangungusap, mas mababa sa 180 karakter, may wastong bantas sa dulo).\n"
        "Mahigpit na tuntunin: tanging ang sasabihin ng nagsasalita lamang ang ilabas. Walang pamagat o 'Tanong:', walang Markdown, listahan, opsyon A/B/C/D, pormula, URL, walang banggit sa larawan, talahanayan, teksto, o transkrip, at walang sagot."
    ),
    "ar": (
        "الموضوع: {domain}\n"
        "أسلوب السؤال: {style}\n"
        "السياق الشفهي: {context}\n"
        "اكتب سؤالاً أو طلباً شفهياً طبيعياً وكاملاً باللغة العربية في جملة أو جملتين (أقل من 180 حرفاً، وينتهي بعلامة ترقيم مناسبة).\n"
        "قواعد صارمة: أخرج كلام المتحدث فقط دون أي عنوان أو بادئة مثل «السؤال:»، ودون تنسيق Markdown أو قوائم أو خيارات A/B/C/D أو معادلات أو روابط، ودون ذكر صور أو جداول أو نص أو تفريغ، ودون إجابة."
    ),
    "tr": (
        "Konu: {domain}\n"
        "Konuşma biçimi: {style}\n"
        "Bağlam: {context}\n"
        "Türkçe olarak sesli söylemeye uygun, doğal ve tam bir günlük soru veya rica yaz (1 ila 2 cümle, 180 karakterin altında, normal noktalama ile biten).\n"
        "Kesin kurallar: yalnızca konuşmacının sözünü ver. 'Soru:' gibi ön ek veya başlık, Markdown, liste, A/B/C/D seçeneği, formül, URL, görsel/tablo/metin/transkript ifadesi ve cevap kesinlikle ekleme."
    ),
    "fa": (
        "موضوع: {domain}\n"
        "شیوه پرسش: {style}\n"
        "موقعیت گفتاری: {context}\n"
        "یک پرسش یا درخواست گفتاری طبیعی و کامل به زبان فارسی در ۱ تا ۲ جمله (کمتر از ۱۸۰ نویسه و با نشانه‌گذاری پایان جمله) بنویس.\n"
        "قوانین سخت‌گیرانه: فقط خود گفته گوینده را خروجی بده. بدون هیچ عنوان یا پیشوندی مثل «سوال:»، بدون Markdown، فهرست، گزینه‌های A/B/C/D، فرمول، نشانی اینترنتی، بدون اشاره به تصویر، جدول، متن یا رونویسی، و بدون پاسخ."
    ),
}

STEM_ORAL_TEMPLATES_V3 = {
    "zh": (
        "学科：{subject}\n"
        "考点：{topic}\n"
        "难度：{level}\n"
        "请站在学生课堂上口头向老师发问的角度，用简体中文写出一条 1 到 2 句自然流畅、适合直接朗读的概念原理问题（不超过 180 字，以问号或句号收尾），考查核心因果机制或直观辨析。\n"
        "严格禁止：任何标题或前缀（如“问题：”“题目：”“**...**:”）、任何 A/B/C/D 选项、Markdown、列表、LaTeX 公式、特殊符号链、代码、图片/图示/表格/文本引用，以及答案或提示。只输出口头问句本身。"
    ),
    "en": (
        "Subject: {subject}\n"
        "Concept: {topic}\n"
        "Level: {level}\n"
        "Write one natural spoken conceptual question in English (1 to 2 complete sentences, under 220 characters, ending with normal punctuation) as a student asking a teacher out loud about the core mechanism or intuition.\n"
        "Strictly forbidden: any title or prefix (such as 'Question:' or bold headers), any A/B/C/D options, Markdown, lists, LaTeX or math symbols, code, references to images/diagrams/charts/tables/text, and any answer or hint. Output ONLY the spoken question."
    ),
    "ja": (
        "科目：{subject}\n"
        "概念：{topic}\n"
        "難易度：{level}\n"
        "学生が授業中に先生へ口頭で質問する場面を想定し、核心となる仕組みや直感を問う自然な日本語の質問を1〜2文（180文字以内、疑問符や句点で終える）で作成してください。\n"
        "厳禁事項：「質問：」「問題：」や太字の見出し、選択肢A〜D、Markdown、箇条書き、LaTeX数式、コード、画像・図表・文章への言及、解答やヒント。口頭の質問文のみを出力してください。"
    ),
    "ko": (
        "과목: {subject}\n"
        "핵심 개념: {topic}\n"
        "난이도: {level}\n"
        "학생이 수업 시간에 선생님께 말로 직접 질문하듯 핵심 원리나 인과 관계를 묻는 자연스러운 한국어 구두 질문을 1~2문장(180자 이내, 문장 부호로 끝맺기)으로 작성하세요.\n"
        "절대 금지: '질문:' 같은 머리말이나 굵은 제목, A/B/C/D 보기, 마크다운, 목록, LaTeX 수식, 코드, 이미지·도표·표·글 언급, 정답이나 힌트. 구두 질문 문장만 출력하세요."
    ),
    "de": (
        "Fach: {subject}\n"
        "Konzept: {topic}\n"
        "Niveau: {level}\n"
        "Schreibe eine natürliche mündliche Verständnisfrage auf Deutsch (1 bis 2 vollständige Sätze, unter 220 Zeichen, mit Satzzeichen am Ende), wie sie ein Studierender im Gespräch an eine Lehrperson stellt.\n"
        "Streng verboten: Überschriften oder Vorsilben wie 'Frage:', A/B/C/D-Optionen, Markdown, Listen, LaTeX-Formeln, Code, Hinweise auf Bilder/Diagramme/Tabellen/Texte sowie Antworten oder Tipps. Gib nur die Frage selbst aus."
    ),
    "fr": (
        "Matière : {subject}\n"
        "Notion : {topic}\n"
        "Niveau : {level}\n"
        "Rédige une question conceptuelle orale naturelle en français (1 à 2 phrases complètes, moins de 220 caractères, terminée par une ponctuation normale), comme un étudiant interrogeant son enseignant à voix haute sur le mécanisme clé.\n"
        "Strictement interdit : tout titre ou préfixe comme « Question : », les choix A/B/C/D, le Markdown, les listes, les formules LaTeX, le code, toute mention d'image, schéma, tableau ou texte, ainsi que toute réponse. Affiche uniquement la question."
    ),
    "ru": (
        "Предмет: {subject}\n"
        "Понятие: {topic}\n"
        "Уровень: {level}\n"
        "Напиши один естественный устный концептуальный вопрос на русском языке (1–2 полных предложения, до 220 символов, со знаком препинания в конце), как студент спрашивает преподавателя вслух о сути явления.\n"
        "Строго запрещено: заголовки и префиксы вроде «Вопрос:», варианты A/B/C/D, Markdown, списки, формулы LaTeX, код, упоминание рисунков, графиков, таблиц или текста, а также ответ или подсказка. Выведи только сам вопрос."
    ),
    "pt": (
        "Disciplina: {subject}\n"
        "Conceito: {topic}\n"
        "Nível: {level}\n"
        "Escreva uma pergunta conceitual falada e natural em português (1 a 2 frases completas, menos de 220 caracteres, com pontuação final normal), como um estudante perguntando em voz alta ao professor sobre o mecanismo central.\n"
        "Estritamente proibido: títulos ou prefixos como 'Pergunta:', opções A/B/C/D, Markdown, listas, fórmulas LaTeX, código, referências a imagens, gráficos, tabelas ou textos, e qualquer resposta. Mostre apenas a pergunta."
    ),
    "es": (
        "Asignatura: {subject}\n"
        "Concepto: {topic}\n"
        "Nivel: {level}\n"
        "Escribe una pregunta conceptual oral y natural en español (1 o 2 oraciones completas, menos de 220 caracteres, con puntuación final normal), como un estudiante preguntando en voz alta a su profesor sobre el mecanismo principal.\n"
        "Estrictamente prohibido: títulos o prefijos como 'Pregunta:', opciones A/B/C/D, Markdown, listas, fórmulas LaTeX, código, menciones a imágenes, diagramas, tablas o textos, y cualquier respuesta. Devuelve solo la pregunta."
    ),
    "it": (
        "Materia: {subject}\n"
        "Concetto: {topic}\n"
        "Livello: {level}\n"
        "Scrivi una domanda concettuale orale naturale in italiano (1 o 2 frasi complete, sotto i 220 caratteri, con punteggiatura finale normale), come uno studente che chiede a voce all'insegnante il meccanismo di base.\n"
        "Severamente vietato: titoli o prefissi come 'Domanda:', opzioni A/B/C/D, Markdown, elenchi, formule LaTeX, codice, riferimenti a immagini, grafici, tabelle o testi, e qualsiasi risposta. Restituisci solo la domanda."
    ),
    "id": (
        "Bidang: {subject}\n"
        "Konsep: {topic}\n"
        "Tingkat: {level}\n"
        "Tulis satu pertanyaan konseptual lisan yang alami dalam bahasa Indonesia (1 hingga 2 kalimat lengkap, di bawah 220 karakter, berakhiran tanda baca normal), seolah mahasiswa bertanya langsung kepada dosen tentang mekanisme intinya.\n"
        "Dilarang keras: judul atau awalan seperti 'Pertanyaan:', pilihan A/B/C/D, Markdown, daftar, rumus LaTeX, kode, penyebutan gambar/diagram/tabel/teks, serta jawaban atau petunjuk. Keluarkan hanya pertanyaannya."
    ),
    "ms": (
        "Subjek: {subject}\n"
        "Konsep: {topic}\n"
        "Tahap: {level}\n"
        "Tulis satu soalan konsep lisan yang semula jadi dalam bahasa Melayu (1 hingga 2 ayat lengkap, bawah 220 aksara, berakhiran tanda baca biasa), seperti pelajar bertanya secara lisan kepada guru tentang mekanisme utamanya.\n"
        "Dilarang keras: tajuk atau awalan seperti 'Soalan:', pilihan A/B/C/D, Markdown, senarai, formula LaTeX, kod, rujukan gambar/rajah/jadual/teks, serta jawapan atau petunjuk. Paparkan soalan sahaja."
    ),
    "th": (
        "สาขา: {subject}\n"
        "แนวคิด: {topic}\n"
        "ระดับ: {level}\n"
        "เขียนคำถามเชิงแนวคิดแบบภาษาพูดที่เป็นธรรมชาติเป็นภาษาไทย 1 ถึง 2 ประโยค (ไม่เกิน 220 ตัวอักษร) เหมือนนักเรียนถามอาจารย์ด้วยปากเปล่าเกี่ยวกับกลไกหรือเหตุผลหลัก\n"
        "ห้ามเด็ดขาด: คำนำหน้าอย่าง 'คำถาม:' หรือหัวข้อตัวหนา ตัวเลือก A/B/C/D รูปแบบ Markdown รายการ สูตร LaTeX โค้ด การอ้างถึงรูปภาพ แผนภาพ ตาราง หรือข้อความ รวมถึงคำตอบหรือคำใบ้ แสดงเฉพาะคำถามเท่านั้น"
    ),
    "vi": (
        "Môn học: {subject}\n"
        "Khái niệm: {topic}\n"
        "Mức độ: {level}\n"
        "Hãy viết một câu hỏi khái niệm dạng lời nói tự nhiên bằng tiếng Việt (1 đến 2 câu trọn vẹn, dưới 220 ký tự, có dấu câu cuối câu), như sinh viên hỏi trực tiếp giảng viên về cơ chế cốt lõi.\n"
        "Nghiêm cấm: tiêu đề hay tiền tố như 'Câu hỏi:', lựa chọn A/B/C/D, Markdown, danh sách, công thức LaTeX, mã nguồn, nhắc đến hình ảnh/sơ đồ/bảng/văn bản, cũng như đáp án hay gợi ý. Chỉ xuất câu hỏi."
    ),
    "fil": (
        "Asignatura: {subject}\n"
        "Konsepto: {topic}\n"
        "Antas: {level}\n"
        "Sumulat ng isang natural at pasalitang tanong pangkonsepto sa Filipino (1 hanggang 2 kumpletong pangungusap, mas mababa sa 220 karakter, may wastong bantas sa dulo), na parang estudyanteng nagtatanong nang malakas sa guro tungkol sa pangunahing mekanismo.\n"
        "Mahigpit na ipinagbabawal: pamagat o 'Tanong:', opsyon A/B/C/D, Markdown, listahan, pormulang LaTeX, code, pagbanggit sa larawan/dayagram/talahanayan/teksto, at anumang sagot. Ang mismong tanong lang ang ilabas."
    ),
    "ar": (
        "المادة: {subject}\n"
        "المفهوم: {topic}\n"
        "المستوى: {level}\n"
        "اكتب سؤالاً مفاهيمياً شفهياً طبيعياً باللغة العربية في جملة أو جملتين كاملتين (أقل من 220 حرفاً، وينتهي بعلامة ترقيم مناسبة)، كطالب يسأل أستاذه بصوت مسموع عن الآلية الأساسية.\n"
        "ممنوع تماماً: أي عنوان أو بادئة مثل «السؤال:»، وخيارات A/B/C/D، وتنسيق Markdown، والقوائم، ومعادلات LaTeX، والبرمجة، والإشارة إلى صور أو مخططات أو جداول أو نص، وأي إجابة أو تلميح. أخرج السؤال فقط."
    ),
    "tr": (
        "Ders: {subject}\n"
        "Kavram: {topic}\n"
        "Düzey: {level}\n"
        "Bir öğrencinin derste hocasına sözlü olarak temel mekanizmayı sorması gibi doğal ve tam bir kavramsal soruyu Türkçe yaz (1 ila 2 cümle, 220 karakterin altında, normal noktalama ile biten).\n"
        "Kesinlikle yasak: 'Soru:' gibi ön ek veya başlık, A/B/C/D seçenekleri, Markdown, listeler, LaTeX formülleri, kod, görsel/diyagram/tablo/metin ifadeleri ve cevap ya da ipucu. Yalnızca soruyu ver."
    ),
    "fa": (
        "درس: {subject}\n"
        "مفهوم: {topic}\n"
        "سطح: {level}\n"
        "یک پرسش مفهومی گفتاری طبیعی به فارسی در ۱ تا ۲ جمله کامل (کمتر از ۲۲۰ نویسه و با نشانه‌گذاری پایان جمله) بنویس، طوری که انگار دانشجویی با صدای بلند از استاد درباره سازوکار اصلی می‌پرسد.\n"
        "اکیداً ممنوع: هرگونه عنوان یا پیشوند مثل «سوال:»، گزینه‌های A/B/C/D، قالب Markdown، فهرست، فرمول LaTeX، کد، اشاره به تصویر/نمودار/جدول/متن، و هرگونه پاسخ یا راهنما. فقط خود پرسش را خروجی بده."
    ),
}

V2B_QA_TEMPLATES_V3 = {
    "zh": (
        "下面是说话人在一段语音里亲口说出的内容：\n"
        "{transcript}\n\n"
        "请用简体中文为这段语音提出一个 1 到 2 句的自然口头提问（不超过 180 字，以正常中文标点收尾）。\n"
        "严格要求：\n"
        "1. 问题必须 100% 仅凭上面说话人明确说出的内容就能直接回答，绝对不要脑补语音中未提及的人名、时间、地点、背景或原因；\n"
        "2. 像刚听完这段话一样直接发问，绝对不要出现“转写”“文本”“文章”“这段文字”“阅读”“图片”“表格”等书面或视觉字眼；\n"
        "3. 不要把原话整段原样照抄进问题里，也不要加“问题：”前缀、Markdown、A/B/C/D 选项或答案。只输出问题本身。"
    ),
    "en": (
        "Here is what the speaker says in an audio clip:\n"
        "{transcript}\n\n"
        "Write ONE natural spoken listening question in English (1 to 2 complete sentences, under 200 characters, ending with normal punctuation).\n"
        "Strict rules:\n"
        "1. The question must be 100% answerable SOLELY from what the speaker explicitly says—never invent unmentioned names, reasons, dates, or background.\n"
        "2. Ask as someone who just listened to the clip—NEVER mention 'transcript', 'text', 'passage', 'article', 'quote', 'read', 'written', 'above', 'below', 'image', 'picture', or 'table'.\n"
        "3. Do NOT copy the speaker's whole utterance verbatim into the question, and include NO prefix like 'Question:', NO Markdown, NO A/B/C/D options, and NO answer. Output ONLY the question."
    ),
    "ja": (
        "以下は話し手が音声の中で実際に話した内容です：\n"
        "{transcript}\n\n"
        "この音声の内容について、自然な日本語の質問を1〜2文（180文字以内、疑問符や句点で終える）で1つ作成してください。\n"
        "厳守事項：話し手が明言した内容だけで100%答えられる質問にし、音声にない人名・理由・背景を絶対に補わないでください。「文字起こし」「テキスト」「文章」「記事」「画像」「表」「読む」などの語は一切使わず、発言全文の丸写しや「質問：」前置き、Markdown、選択肢、解答も入れないでください。質問文のみを出力してください。"
    ),
    "ko": (
        "다음은 화자가 음성에서 직접 말한 내용입니다:\n"
        "{transcript}\n\n"
        "방금 들은 내용에 대해 자연스러운 한국어 질문을 1~2문장(180자 이내, 문장 부호로 끝맺기)으로 하나 작성하세요.\n"
        "엄격한 규칙: 화자가 분명히 말한 내용만으로 100% 답할 수 있어야 하며 언급되지 않은 이름·이유·배경을 절대 지어내지 마세요. '대본', '텍스트', '이 글', '기사', '읽다', '이미지', '표' 같은 표현을 쓰지 말고, 원문 전체를 그대로 복사하거나 '질문:' 접두사, 마크다운, 보기, 정답을 넣지 마세요. 질문만 출력하세요."
    ),
    "de": (
        "Das sagt die sprechende Person in einem Audiobeitrag:\n"
        "{transcript}\n\n"
        "Formuliere eine natürliche gesprochene Verständnisfrage auf Deutsch (1 bis 2 vollständige Sätze, unter 200 Zeichen, mit Satzzeichen am Ende).\n"
        "Strenge Regeln: Die Frage muss sich zu 100 % allein aus dem Gesagten beantworten lassen—erfinde keine ungenannten Namen, Gründe oder Hintergründe. Verwende niemals Wörter wie 'Transkript', 'Text', 'Artikel', 'lesen', 'geschrieben', 'Bild' oder 'Tabelle'. Kopiere die Aussage nicht wörtlich hinein und gib nur die Frage ohne Vorsilbe, Markdown, Optionen oder Antwort aus."
    ),
    "fr": (
        "Voici ce que la personne dit dans un extrait audio :\n"
        "{transcript}\n\n"
        "Rédige une seule question orale naturelle en français (1 à 2 phrases complètes, moins de 200 caractères, avec une ponctuation finale normale).\n"
        "Règles strictes : la question doit pouvoir recevoir une réponse à 100 % uniquement d'après ce qui est explicitement dit, sans inventer de noms, raisons ou détails absents. N'emploie jamais les mots « transcription », « texte », « passage », « article », « lire », « écrit », « image » ou « tableau ». Ne recopie pas toute la phrase mot pour mot et affiche uniquement la question sans préfixe, Markdown, options ni réponse."
    ),
    "ru": (
        "Вот что говорящий произносит в аудиозаписи:\n"
        "{transcript}\n\n"
        "Составь один естественный устный вопрос на русском языке (1–2 полных предложения, до 200 символов, со знаком препинания в конце).\n"
        "Строгие правила: на вопрос должно быть можно на 100% ответить только по услышанному, не придумывая неупомянутые имена, причины или подробности. Никогда не упоминай «транскрипт», «текст», «статью», «отрывок», «читать», «написано», «картинку» или «таблицу». Не переписывай всю фразу дословно и выведи только сам вопрос без заголовка, Markdown, вариантов и ответа."
    ),
    "pt": (
        "Isto é o que a pessoa diz em um trecho de áudio:\n"
        "{transcript}\n\n"
        "Escreva uma pergunta falada natural em português (1 a 2 frases completas, menos de 200 caracteres, com pontuação final normal).\n"
        "Regras rígidas: a pergunta deve ser 100% respondível apenas com o que foi dito explicitamente, sem inventar nomes, motivos ou contexto ausente. Nunca mencione 'transcrição', 'texto', 'trecho', 'artigo', 'ler', 'escrito', 'imagem' ou 'tabela'. Não copie a fala inteira literalmente e exiba apenas a pergunta sem prefixo, Markdown, opções ou resposta."
    ),
    "es": (
        "Esto es lo que dice el hablante en un clip de audio:\n"
        "{transcript}\n\n"
        "Escribe una sola pregunta oral natural en español (1 o 2 oraciones completas, menos de 200 caracteres, con puntuación final normal).\n"
        "Reglas estrictas: la pregunta debe poder responderse al 100 % únicamente con lo que se dice explícitamente, sin inventar nombres, causas ni contexto ausente. Nunca menciones 'transcripción', 'texto', 'pasaje', 'artículo', 'leer', 'escrito', 'imagen' ni 'tabla'. No copies la frase completa tal cual y devuelve solo la pregunta sin prefijo, Markdown, opciones ni respuesta."
    ),
    "it": (
        "Ecco cosa dice chi parla in una registrazione audio:\n"
        "{transcript}\n\n"
        "Scrivi una sola domanda orale naturale in italiano (1 o 2 frasi complete, sotto i 200 caratteri, con punteggiatura finale normale).\n"
        "Regole rigide: la domanda deve avere risposta al 100% solo da ciò che viene detto esplicitamente, senza inventare nomi, motivi o dettagli assenti. Non usare mai parole come 'trascrizione', 'testo', 'brano', 'articolo', 'leggere', 'scritto', 'immagine' o 'tabella'. Non copiare l'intera frase alla lettera e restituisci solo la domanda senza prefissi, Markdown, opzioni o risposta."
    ),
    "id": (
        "Berikut yang diucapkan pembicara dalam sebuah rekaman suara:\n"
        "{transcript}\n\n"
        "Buat satu pertanyaan lisan yang alami dalam bahasa Indonesia (1 hingga 2 kalimat lengkap, di bawah 200 karakter, dengan tanda baca akhir normal).\n"
        "Aturan ketat: pertanyaan harus 100% bisa dijawab hanya dari ucapan pembicara tanpa mengarang nama, alasan, atau latar yang tidak disebut. Jangan pernah menyebut 'transkrip', 'teks', 'artikel', 'bacaan', 'dibaca', 'tertulis', 'gambar', atau 'tabel'. Jangan menyalin seluruh ucapan mentah-mentah, dan keluarkan hanya pertanyaannya tanpa awalan, Markdown, opsi, atau jawaban."
    ),
    "ms": (
        "Berikut ialah apa yang dituturkan oleh penutur dalam klip audio:\n"
        "{transcript}\n\n"
        "Tulis satu soalan lisan yang semula jadi dalam bahasa Melayu (1 hingga 2 ayat lengkap, bawah 200 aksara, dengan tanda baca akhir biasa).\n"
        "Peraturan ketat: soalan mesti 100% boleh dijawab hanya berdasarkan apa yang disebut secara jelas tanpa mereka nama, sebab atau latar yang tiada. Jangan sekali-kali menyebut 'transkrip', 'teks', 'petikan', 'artikel', 'baca', 'tertulis', 'gambar' atau 'jadual'. Jangan menyalin keseluruhan ayat secara bulat-bulat dan paparkan soalan sahaja tanpa awalan, Markdown, pilihan atau jawapan."
    ),
    "th": (
        "นี่คือสิ่งที่ผู้พูดกล่าวไว้ในคลิปเสียง:\n"
        "{transcript}\n\n"
        "เขียนคำถามแบบภาษาพูดที่เป็นธรรมชาติเป็นภาษาไทย 1 ถึง 2 ประโยค (ไม่เกิน 200 ตัวอักษร)\n"
        "กฎเคร่งครัด: คำถามต้องตอบได้ 100% จากสิ่งที่ผู้พูดกล่าวไว้ชัดเจนเท่านั้น ห้ามแต่งชื่อ เหตุผล หรือรายละเอียดที่ไม่ได้พูดถึง ห้ามใช้คำว่า 'บทถอดความ' 'ข้อความ' 'บทความ' 'อ่าน' 'รูปภาพ' หรือ 'ตาราง' ห้ามคัดลอกคำพูดทั้งหมดมาใส่ในคำถาม และแสดงเฉพาะคำถามเท่านั้นโดยไม่มีคำนำหน้า Markdown ตัวเลือก หรือคำตอบ"
    ),
    "vi": (
        "Đây là điều người nói đã phát biểu trong một đoạn âm thanh:\n"
        "{transcript}\n\n"
        "Hãy viết một câu hỏi nghe hiểu tự nhiên bằng tiếng Việt (1 đến 2 câu trọn vẹn, dưới 200 ký tự, có dấu câu cuối câu).\n"
        "Quy tắc nghiêm ngặt: câu hỏi phải trả lời được 100% chỉ dựa trên những gì người nói nêu rõ, tuyệt đối không bịa thêm tên, lý do hay bối cảnh không có trong lời nói. Không bao giờ dùng các từ như 'bản chép', 'văn bản', 'đoạn văn', 'bài viết', 'đọc', 'hình ảnh' hay 'bảng'. Không chép nguyên xi cả câu nói vào câu hỏi và chỉ xuất câu hỏi, không tiêu đề, Markdown, lựa chọn hay đáp án."
    ),
    "fil": (
        "Ito ang sinabi ng nagsasalita sa isang audio clip:\n"
        "{transcript}\n\n"
        "Sumulat ng isang natural na tanong sa Filipino tungkol sa narinig (1 hanggang 2 kumpletong pangungusap, mas mababa sa 200 karakter, may wastong bantas sa dulo).\n"
        "Mahigpit na tuntunin: dapat 100% masasagot ang tanong batay lamang sa malinaw na sinabi, nang hindi nag-iimbento ng pangalan, dahilan, o detalye na wala roon. Huwag kailanman banggitin ang 'transkrip', 'teksto', 'talata', 'artikulo', 'basahin', 'nakasulat', 'larawan', o 'talahanayan'. Huwag kopyahin nang buo ang sinabi at ilabas lamang ang tanong nang walang pamagat, Markdown, opsyon, o sagot."
    ),
    "ar": (
        "فيما يلي ما قاله المتحدث في مقطع صوتي:\n"
        "{transcript}\n\n"
        "اكتب سؤالاً شفهياً طبيعياً واحداً باللغة العربية (جملة أو جملتان كاملتان، أقل من 200 حرف، وينتهي بعلامة ترقيم مناسبة).\n"
        "قواعد صارمة: يجب أن يكون السؤال قابلاً للإجابة بنسبة 100% من كلام المتحدث الصريح فقط دون اختلاق أسماء أو أسباب أو تفاصيل غير مذكورة. لا تذكر أبداً كلمات مثل «النص» أو «التفريغ» أو «المقال» أو «اقرأ» أو «مكتوب» أو «الصورة» أو «الجدول». لا تنسخ كلام المتحدث حرفياً بالكامل، وأخرج السؤال فقط دون بادئة أو Markdown أو خيارات أو إجابة."
    ),
    "tr": (
        "Bir ses kaydında konuşmacının söyledikleri şunlardır:\n"
        "{transcript}\n\n"
        "Türkçe olarak dinlemeye dayalı doğal bir soru yaz (1 ila 2 tam cümle, 200 karakterin altında, normal noktalama ile biten).\n"
        "Kesin kurallar: Soru yalnızca konuşmacının açıkça söylediklerinden %100 yanıtlanabilir olmalı; kayıtta geçmeyen isim, neden veya arka plan uydurma. 'Transkript', 'metin', 'makale', 'okuyun', 'yazılı', 'görsel' veya 'tablo' gibi ifadeleri asla kullanma. Söylenenlerin tamamını aynen kopyalama; ön ek, Markdown, seçenek veya cevap olmadan yalnızca soruyu ver."
    ),
    "fa": (
        "این همان چیزی است که گوینده در یک فایل صوتی گفته است:\n"
        "{transcript}\n\n"
        "یک پرسش گفتاری طبیعی به زبان فارسی درباره همین گفته بنویس (۱ تا ۲ جمله کامل، کمتر از ۲۰۰ نویسه و با نشانه‌گذاری پایان جمله).\n"
        "قوانین سخت‌گیرانه: پرسش باید ۱۰۰ درصد فقط از روی حرف‌های صریح گوینده قابل پاسخ باشد و هیچ نام، دلیل یا پیشینه ناگفته‌ای اضافه نشود. هرگز از واژه‌هایی مانند «متن»، «رونویسی»، «مقاله»، «بخوانید»، «نوشته‌شده»، «تصویر» یا «جدول» استفاده نکن. کل گفته را عیناً در پرسش کپی نکن و فقط خود پرسش را بدون پیشوند، Markdown، گزینه یا پاسخ خروجی بده."
    ),
}

# ---------------------------------------------------------------- 校验正则与词表

_SPECIAL_TOKEN_RE = re.compile(
    pattern = r"<\|(?:im_start|im_end|endoftext|audio_start|audio_end|audio_pad|vision_start|vision_end|image_pad|video_pad)[^|]*\|>|<\|im_",
    flags = re.IGNORECASE,
)
_THINK_TAG_RE = re.compile(pattern = r"</?think>", flags = re.IGNORECASE)
_BOLD_HEADER_RE = re.compile(
    pattern = r"^\s*(?:\*\*[^*\n]{1,80}\*\*\s*[:：]|\*\*[^*\n]{1,80}[:：]\*\*)"
)
_MD_HEADING_RE = re.compile(pattern = r"(?:^|\n)\s*#{1,6}\s+\S")
_MD_ITALIC_RE = re.compile(pattern = r"(?:^|[\s(])\*[^*\s\n](?:[^*\n]{0,60}[^*\s\n])?\*(?=[\s.,?!:;)]|$)")
_MD_UNORDERED_LIST_RE = re.compile(pattern = r"(?:^|\n)\s*[-*•]\s+\S")
_MD_ORDERED_LIST_RE = re.compile(pattern = r"(?:^|\n)\s*\d+[.)]\s+\S")
_MCQ_PAIR_PATTERNS = (
    (
        re.compile(pattern = r"(?:^|[\s\n])\(A\)\s*\S"),
        re.compile(pattern = r"(?:^|[\s\n])\(B\)\s*\S"),
    ),
    (
        re.compile(pattern = r"(?:^|[\s\n])\(a\)\s*\S"),
        re.compile(pattern = r"(?:^|[\s\n])\(b\)\s*\S"),
    ),
    (
        re.compile(pattern = r"(?:^|[\s\n])A[.)]\s+\S"),
        re.compile(pattern = r"(?:^|[\s\n])B[.)]\s+\S"),
    ),
    (
        re.compile(pattern = r"(?:^|\n)\s*a[.)]\s+\S"),
        re.compile(pattern = r"(?:^|\n)\s*b[.)]\s+\S"),
    ),
    (
        re.compile(pattern = r"(?:^|\n)\s*A\s*[:：]\s*\S"),
        re.compile(pattern = r"(?:^|\n)\s*B\s*[:：]\s*\S"),
    ),
    (
        re.compile(pattern = r"(?:^|[\s\n])①\s*\S"),
        re.compile(pattern = r"(?:^|[\s\n])②\s*\S"),
    ),
)

_META_PREFIXES = (
    # English
    "question", "prompt", "problem", "query", "task", "instruction", "topic", "subject",
    "here is a question", "here's a question", "here is the question", "sure, here is",
    # Chinese
    "问题", "题干", "题目", "提问", "指令", "提示", "学科", "考点", "主题", "问题如下", "好的，问题如下",
    # Japanese
    "質問", "問題", "問題文", "問い", "プロンプト", "お題", "テーマ",
    # Korean
    "질문", "문제", "프롬프트", "주제", "과목",
    # German
    "frage", "aufgabe", "eingabeaufforderung", "thema", "fach", "so lautet ihre frage",
    # French
    "énoncé", "enonce", "consigne", "sujet", "problème", "probleme",
    # Spanish
    "pregunta", "enunciado", "problema", "consigna", "tema", "asignatura",
    # Italian
    "domanda", "quesito", "traccia", "argomento", "materia",
    # Portuguese
    "pergunta", "questão", "questao", "tópico", "topico", "disciplina",
    # Russian
    "вопрос", "задача", "задание", "предмет",
    # Indonesian / Malay
    "pertanyaan", "soal", "soalan", "topik", "instruksi", "arahan",
    # Thai
    "คำถาม", "โจทย์", "หัวข้อ", "คำสั่ง",
    # Vietnamese
    "câu hỏi", "đề bài", "chủ đề", "yêu cầu",
    # Filipino
    "tanong", "paksa", "suliranin", "panuto",
    # Arabic
    "السؤال", "سؤال", "المسألة", "مسألة", "الموضوع",
    # Turkish
    "soru", "konu", "talimat",
    # Persian
    "سوال", "سؤال", "پرسش", "مسئله", "موضوع",
)
_META_PREFIX_RE = re.compile(
    pattern = r"^\s*(?:"
    + "|".join(
        re.escape(pattern = p)
        for p in sorted(
            {
                unicodedata.normalize("NFKC", prefix).casefold().replace("\u0307", "")
                for prefix in _META_PREFIXES
            },
            key = len,
            reverse = True,
        )
    )
    + r")\s*[:：]",
    flags = re.IGNORECASE,
)

_URL_OR_PATH_RE = re.compile(
    pattern = r"(?:https?://|www\.[A-Za-z0-9-]+\.[A-Za-z]{2,}|(?<![A-Za-z0-9])/(?:home|mnt|usr|var|tmp|etc|opt|data|root)/[\w./-]+|[A-Za-z]:\\[\w.\\-]+)",
    flags = re.IGNORECASE,
)

_LATEX_OR_FORMULA_PATTERNS = (
    re.compile(pattern = r"\$"),
    re.compile(
        pattern = r"\\(?:frac|dfrac|tfrac|sum|int|iint|prod|sqrt|alpha|beta|gamma|delta|epsilon|theta|lambda|mu|nu|xi|pi|rho|sigma|tau|phi|psi|omega|infty|partial|nabla|cdot|times|div|pm|mp|leq|geq|neq|approx|equiv|sim|propto|left|right|begin|end|text|mathrm|mathbf|mathbb|mathcal|vec|hat|bar|tilde|lim|log|ln|exp|sin|cos|tan|to|rightarrow|leftarrow|Rightarrow)\b"
    ),
    re.compile(pattern = r"\\[\[\]()]"),
    re.compile(pattern = r"[∑∫√∞∂∇≤≥≠≈±×÷]"),
    re.compile(pattern = r"(?:==|!=|<=|>=|->|=>|\+=|-=|\*=)"),
    re.compile(pattern = r"[=<>^]{2,}"),
    re.compile(pattern = r"[A-Za-z0-9)\]}]\s*[=<>]\s*[A-Za-z0-9(\[{]"),
    re.compile(pattern = r"[A-Za-z0-9]\^[0-9A-Za-z{(]"),
    re.compile(pattern = r"[A-Za-z]_[0-9A-Za-z{(]"),
)

# 通用图像 / 文字 / 转写穿帮词正则（英语 + 非拉丁文字语种：中/日/韩/俄/泰/阿/波）
_MODALITY_LEAK_UNIVERSAL = (
    # English: transcript/text/passage/article/quote/image/picture/diagram/chart/table/figure/written/read/above/below
    re.compile(
        pattern = (
            r"\b(?:transcripts?|transcriptions?|subtitles?|captions?|passages?|excerpts?|paragraphs?|"
            r"articles?|quotes?|quoted|quoting|written|images?|pictures?|photos?|photographs?|"
            r"screenshots?|diagrams?|flowcharts?|charts?|graphs?|illustrations?|infographics?)\b"
        ),
        flags = re.IGNORECASE,
    ),
    re.compile(pattern = r"\btext\b(?!\s+messages?\b)", flags = re.IGNORECASE),
    re.compile(
        pattern = r"(?<!periodic\s)(?<!dining\s)(?<!coffee\s)(?<!kitchen\s)(?<!page\s)(?<!hash\s)(?<!routing\s)(?<!truth\s)\btables?\b",
        flags = re.IGNORECASE,
    ),
    re.compile(pattern = r"\bfigures?\b(?!\s+out\b)", flags = re.IGNORECASE),
    re.compile(
        pattern = (
            r"\b(?:below|above)\b"
            r"(?!\s+(?:zero|freezing|boiling|normal|average|sea\s+level|room\s+temperature|"
            r"water|ground|us|you|me|them|him|her|"
            r"the\s+(?:ground|surface|horizon|clouds|water|sea|sky|floor|roof|head)|-?\d))"
        ),
        flags = re.IGNORECASE,
    ),
    re.compile(
        pattern = r"\b(?:read|reading)\s+(?:the|this|that|it|aloud|out|above|below|passage|text|article|transcript|table|chart|diagram)\b|\b(?:you|we|i|speaker)\s+(?:just\s+|have\s+)?read\b",
        flags = re.IGNORECASE,
    ),
    # Chinese
    re.compile(
        pattern = (
            r"(?:转写|文字稿|文本|这段文字|上述文字|以下文字|上述|原文|文章|短文|段落|摘录|引文|字幕|"
            r"截图|图片|图像|照片|插图|配图|图示|图表|流程图|示意图|曲线图|折线图|柱状图|饼图|"
            r"表格|数据表|下图|上图|如图|图中|图里|表中|表里|如下所示|如上所示|下文|上文|"
            r"(?:上面|下面)(?:提到|所述|列出|给出|写着|这段|这个|哪)|"
            r"以下(?:内容|文字|材料|句子|段落|选项|说法|问题|观点|信息|数据|表格|图表|几点|哪)|"
            r"阅读(?:下面|以上|这段|文本|材料|文章)|看图|看表|写着|写道)"
        )
    ),
    # Japanese
    re.compile(
        pattern = (
            r"(?:文字起こし|書き起こし|トランスクリプト|字幕|テキスト|"
            r"(?:この|上の|下の|以下の|上記の|次の)文章|記事|本文|引用文|抜粋|段落|"
            r"画像|写真|図表|図解|グラフ|チャート|一覧表|データ表|"
            r"(?:下の|上の|この|次の|以下の|上記の)表|表(?:を|に|で|から|の中)|"
            r"(?:下の|上の|この)図|図中|図の|書かれ|読んで|読み取|以下の(?:内容|説明|記述)|上記の(?:内容|説明|記述))"
        )
    ),
    # Korean
    re.compile(
        pattern = (
            r"(?:대본|전사|자막|텍스트|(?:이|위|아래|다음)\s*글|지문|기사|본문|인용문|발췌|문단|"
            r"이미지|사진|그림|도표|도형|차트|그래프|다이어그램|"
            r"(?:아래|위|이|다음)\s*표|표(?:에서|를|의)|"
            r"아래(?:에|의)\s*(?:내용|문장|텍스트|글)|위(?:에|의)\s*(?:내용|문장|텍스트|글)|적힌|쓰인|읽고|읽어)"
        )
    ),
    # Russian
    re.compile(
        pattern = (
            r"\b(?:транскрипт\w*|расшифровк\w*|субтитр\w*|текст\w*|отрывк\w*|абзац\w*|"
            r"стать[яиюей]\w*|цитат\w*|написан\w*|прочита\w*|читать|изображени\w*|картинк\w*|"
            r"фото(?:графи\w*)?|рисун\w*|диаграмм\w*|график\w*|схем\w*|таблиц\w*|"
            r"нижепривед\w*|вышеуказан\w*|приведён\w*\s+(?:ниже|выше)|приведен\w*\s+(?:ниже|выше)|"
            r"указан\w*\s+(?:ниже|выше))\b"
        ),
        flags = re.IGNORECASE,
    ),
    # Thai
    re.compile(
        pattern = (
            r"(?:บทถอดความ|ถอดเสียง|คำบรรยาย|ข้อความ|บทความ|ย่อหน้า|คำพูดที่ยกมา|ที่เขียนไว้|"
            r"อ่านข้อความ|อ่านบทความ|อ่านด้านล่าง|รูปภาพ|ภาพประกอบ|แผนภาพ|แผนภูมิ|กราฟ|ตาราง|"
            r"ข้างต้น|(?:ข้อความ|บทความ|ย่อหน้า|ตาราง|รูป|ภาพ|ข้อมูล|รายการ)\s*(?:ด้านล่าง|ข้างล่าง|ด้านบน|ข้างบน))"
        )
    ),
    # Arabic (letter-only lookaround \u0621-\u064a\u066e-\u06d3 so Arabic comma ، and ؟ do not block matches)
    re.compile(
        pattern = (
            r"(?<![\u0621-\u064a\u066e-\u06d3])(?:ال)?(?:نص|تفريغ|نسخ\s+نصي|فقرة|مقال|مقالة|اقتباس|مكتوب|مكتوبة|"
            r"اقرأ|قراءة|صورة|صور|رسم\s+بياني|مخطط|جدول|أدناه|أعلاه)(?![\u0621-\u064a\u066e-\u06d3])|"
            r"(?<![\u0621-\u064a\u066e-\u06d3])الشكل\s+(?:أدناه|أعلاه|الموضح|التالي|\d)"
        )
    ),
    # Persian (letter-only lookaround so Persian comma ، and ؟ do not block matches)
    re.compile(
        pattern = (
            r"(?<![\u0621-\u064a\u066e-\u06d3])(?:متن(?:ی)?|رونویسی|زیرنویس|پاراگراف|مقاله|نقل[‌\s]قول|نوشته[‌\s]شده|"
            r"بخوانید|خواندن|تصویر|عکس|نمودار|دیاگرام|جدول|ذیل|فوق)(?![\u0621-\u064a\u066e-\u06d3])|"
            r"(?<![\u0621-\u064a\u066e-\u06d3])شکل\s+(?:زیر|بالا|مقابل|\d)"
        )
    ),
)

# 拉丁文字语种按 lang 定向匹配（避免如法语/意语 figure 误伤英语惯用语 figure out）
_MODALITY_LEAK_BY_LANG = {
    "es": (
        re.compile(
            pattern = (
                r"\b(?:transcripci[oó]n(?:es)?|subt[ií]tulos?|textos?|pasajes?|p[aá]rrafos?|art[ií]culos?|"
                r"extractos?|escrit[oa]s?|leer|leyendo|le[ií]d[oa]s?|im[aá]gen(?:es)?|fotos?|fotograf[ií]as?|"
                r"dibujos?|diagramas?|gr[aá]fic[oa]s?|tablas?|cuadros?|figuras?)\b|"
                r"\b(?:cita\s+(?:textual|anterior|siguiente)|texto\s+(?:anterior|siguiente)|"
                r"(?:mencionad[oa]|mostrad[oa]|indicad[oa]|escrit[oa]|texto|pasaje|tabla|figura)\s+(?:abajo|arriba)|"
                r"(?:abajo|arriba)\s*[.?!]\s*$)"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    "fr": (
        re.compile(
            pattern = (
                r"\b(?:transcriptions?|sous-titres?|textes?|passages?|paragraphes?|articles?|citations?|"
                r"extraits?|[eé]crites?|[eé]crits?|lire|lisez|images?|photos?|photographies?|dessins?|"
                r"diagrammes?|sch[eé]mas?|graphiques?|tableaux|tableau|figures?|ci-dessous|ci-dessus)\b|"
                r"\b(?:avez|as|avoir)\s+lu\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    "de": (
        re.compile(
            pattern = (
                r"\b(?:transkript(?:ion(?:en)?)?|untertitel[ns]?|text(?:e|es|en)?|textabschnitt\w*|"
                r"passagen?|abs[aä]tz\w*|artikel[ns]?|zitat\w*|ausz[uü]g\w*|geschrieben\w*|"
                r"lesen|liest|gelesen|bild(?:es|er|ern)?|fotos?|abbildung\w*|diagramm\w*|grafik\w*|"
                r"schaubild\w*|tabell\w*|obenstehend\w*|untenstehend\w*)\b|"
                r"\b(?:siehe|wie|text|tabelle|bild|grafik)\s+(?:oben|unten)\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    "it": (
        re.compile(
            pattern = (
                r"\b(?:trascrizion[ei]|sottotitol[oi]|test[oi]|bran[oi]|passagg[io]\w*|paragraf[oi]|"
                r"articol[oi]|citazion[ei]|estratt[oi]|scritt[oaie]|leggere|leggi|"
                r"immagin[ei]|foto(?:grafi[ae])?|disegn[oi]|diagramm[ai]|grafic[oi]|tabell[ae]|figur[ae]|"
                r"sottostant[ei]|soprastant[ei]|qui\s+sotto|qui\s+sopra)\b|"
                r"\b(?:hai|avete|abbiamo|ho|ha|stato|essere)\s+letto\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    "pt": (
        re.compile(
            pattern = (
                r"\b(?:transcri[cç][aã]o|transcri[cç][oõ]es|legendas?|textos?|trechos?|passagens?|"
                r"par[aá]grafos?|artigos?|cita[cç][aã]o|cita[cç][oõ]es|extratos?|escrit[oa]s?|"
                r"ler|leia|lid[oa]s?|imagens?|imagem|fotos?|fotografias?|desenhos?|diagramas?|"
                r"gr[aá]ficos?|tabelas?|quadros?|figuras?)\b|"
                r"\b(?:texto|trecho|tabela|figura|imagem|mostrad[oa]|citad[oa]|descrit[oa])\s+(?:abaixo|acima)\b|"
                r"\b(?:abaixo|acima)\s*[.?!]\s*$"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    "id": (
        re.compile(
            pattern = (
                r"\b(?:transkrip(?:si)?|takarir|sari\s+kata|teks|kutipan|petikan|paragraf|perenggan|"
                r"artikel|rencana|bacaan|tertulis|ditulis|baca(?:lah)?|membaca|gambar|foto|ilustrasi|"
                r"diagram|bagan|rajah|carta|grafik|graf|tabel|jadual|di\s+bawah\s+ini|di\s+atas\s+ini)\b|"
                r"\b(?:teks|gambar|tabel|jadual|pernyataan)\s+(?:di\s+bawah|di\s+atas)\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    "ms": (
        re.compile(
            pattern = (
                r"\b(?:transkrip(?:si)?|takarir|sari\s+kata|teks|kutipan|petikan|paragraf|perenggan|"
                r"artikel|rencana|bacaan|tertulis|ditulis|baca(?:lah)?|membaca|gambar|foto|ilustrasi|"
                r"diagram|bagan|rajah|carta|grafik|graf|tabel|jadual|di\s+bawah\s+ini|di\s+atas\s+ini)\b|"
                r"\b(?:teks|gambar|tabel|jadual|pernyataan)\s+(?:di\s+bawah|di\s+atas)\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    "vi": (
        re.compile(
            pattern = (
                r"(?:bản chép|bản ghi lời|phụ đề|văn bản|đoạn văn|bài viết|bài báo|trích dẫn|"
                r"được viết|viết ở|hãy đọc|đọc đoạn|đọc kỹ|hình ảnh|bức ảnh|hình vẽ|sơ đồ|biểu đồ|"
                r"đồ thị|bảng biểu|bảng dữ liệu|bảng dưới|bảng trên|hình dưới|hình trên|dưới đây|trên đây)"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    "fil": (
        re.compile(
            pattern = (
                r"\b(?:transkrip|teksto|talata|sipi|artikulo|nakasulat|basahin|binasa|larawan|"
                r"litrato|dayagram|tsart|grap|talahanayan|pigura)\b|"
                r"\b(?:teksto|talata|larawan|talahanayan|impormasyon)\s+(?:sa\s+ibaba|sa\s+itaas)\b"
            ),
            flags = re.IGNORECASE,
        ),
    ),
    "tr": (
        re.compile(
            pattern = (
                r"\b(?:transkript\w*|döküm\w*|altyazı\w*|metin(?:de|den|le|ler\w*)?|metn[ie]\w*|pasaj\w*|"
                r"paragraf\w*|makale\w*|alıntı\w*|yazılı|yazılan\w*|okuyun(?:uz)?|okumak|okun\w*|senaryo\w*|görsel\w*|"
                r"resim\w*|resm[ie]\w*|fotoğraf\w*|diyagram\w*|şema\w*|grafik\w*|tablo\w*|"
                r"aşağıdaki\w*|yukarıdaki\w*)\b|"
                r"\b(?:aşağıdaki|yukarıdaki|verilen|bu)\s+(?:şekil|şekli)\b|\bşekil\s*\d"
            ),
            flags = re.IGNORECASE,
        ),
    ),
}

# 仅在 v2b_real / tts_stem_oral 额外兜底英文裸 read（防止 "Read aloud..." / "What did you read?" 逃逸）
_BARE_READ_EN_RE = re.compile(pattern = r"\b(?:read|reading)\b", flags = re.IGNORECASE)

_CJK_HAN_RE = re.compile(pattern = r"[\u4e00-\u9fff\u3400-\u4dbf]")
_KANA_RE = re.compile(pattern = r"[\u3040-\u30ff]")
_HANGUL_RE = re.compile(pattern = r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]")
_ARABIC_RE = re.compile(pattern = r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]")
_CYRILLIC_RE = re.compile(pattern = r"[\u0400-\u04ff]")
_THAI_RE = re.compile(pattern = r"[\u0e00-\u0e7f]")
_REPEAT_CHAR_RE = re.compile(pattern = r"(.)\1{8,}")
_HTML_TAG_RE = re.compile(pattern = r"</?(?:br|p|div|span|b|i|ul|li|table|tr|td|img)\b[^>]*>", flags = re.IGNORECASE)

_VALID_END_PUNCT = frozenset({".", "?", "!", "。", "？", "！", "؟", "۔"})
_TRAILING_CLOSERS = " \t\r\n\"'”’»」』)）]】"
_NON_ALNUM_SPACE_RE = re.compile(pattern = r"[^\w\s]+", flags = re.UNICODE)


def _normalize_source_kind(source_kind: str | None) -> str:
    raw = str(source_kind or "").strip()
    return SOURCE_KIND_ALIASES.get(raw, raw)


def _weighted_letters(text: str) -> int:
    """按文字体系加权字母数：汉字/假名=3、谚文=2、其余字母=1。"""
    total = 0
    for ch in text:
        if not ch.isalpha():
            continue
        code = ord(ch)
        if (
            0x3040 <= code <= 0x30FF
            or 0x3400 <= code <= 0x9FFF
            or 0xF900 <= code <= 0xFAFF
            or 0x20000 <= code <= 0x2FFFF
        ):
            total += 3
        elif 0xAC00 <= code <= 0xD7AF:
            total += 2
        else:
            total += 1
    return total


def _norm_alnum(text: str) -> str:
    normed = unicodedata.normalize("NFKC", text or "").casefold()
    normed = _NON_ALNUM_SPACE_RE.sub(repl = " ", string = normed)
    return re.sub(pattern = r"\s+", repl = " ", string = normed).strip()


def _script_problem(text: str, lang: str) -> str | None:
    """拦截跨文字体系污染，并校验非拉丁语种具备足够目标文字。"""
    if lang not in ("zh", "ja", "ko") and _CJK_HAN_RE.search(string = text) is not None:
        return "foreign_script_cjk"
    if lang != "ja" and _KANA_RE.search(string = text) is not None:
        return "foreign_script_kana"
    if lang != "ko" and _HANGUL_RE.search(string = text) is not None:
        return "foreign_script_hangul"
    if lang not in ("ar", "fa") and _ARABIC_RE.search(string = text) is not None:
        return "foreign_script_arabic"
    if lang != "ru" and _CYRILLIC_RE.search(string = text) is not None:
        return "foreign_script_cyrillic"
    if lang != "th" and _THAI_RE.search(string = text) is not None:
        return "foreign_script_thai"

    if lang == "zh" and len(_CJK_HAN_RE.findall(string = text)) < 3:
        return "wrong_script_target"
    if lang == "ja" and len(_KANA_RE.findall(string = text)) < 2:
        return "wrong_script_target"
    if lang == "ko" and len(_HANGUL_RE.findall(string = text)) < 3:
        return "wrong_script_target"
    if lang == "ru" and len(_CYRILLIC_RE.findall(string = text)) < 5:
        return "wrong_script_target"
    if lang in ("ar", "fa") and len(_ARABIC_RE.findall(string = text)) < 5:
        return "wrong_script_target"
    if lang == "th" and len(_THAI_RE.findall(string = text)) < 5:
        return "wrong_script_target"
    return None


def _is_verbatim_spoiler(question: str, transcript: str) -> bool:
    """检查问题是否将 transcript 整段原样照抄（规范化长度 >= 25 且覆盖 >= 80%）。"""
    norm_tx = _norm_alnum(text = transcript)
    if len(norm_tx) < 25:
        return False
    norm_q = _norm_alnum(text = question)
    if not norm_q:
        return False
    if norm_tx in norm_q:
        return True
    matcher = difflib.SequenceMatcher(
        isjunk = None,
        a = norm_tx,
        b = norm_q,
        autojunk = False,
    )
    longest = matcher.find_longest_match(
        alo = 0,
        ahi = len(norm_tx),
        blo = 0,
        bhi = len(norm_q),
    )
    if longest.size / len(norm_tx) >= 0.8:
        return True
    tx_grams = stem_meta.char_shingles(text = norm_tx, n = 5)
    q_grams = stem_meta.char_shingles(text = norm_q, n = 5)
    if tx_grams and (len(tx_grams & q_grams) / len(tx_grams)) >= 0.8:
        return True
    return False


def validate_spoken_question_v3(
    text: str,
    lang: str,
    source_kind: str,
    transcript: str | None = None,
) -> str | None:
    """校验一条待用于语音自回放的口语问题；通过返回 None，否则返回明确原因码。"""
    stripped = (text or "").strip()
    if not stripped:
        return "empty"
    if "\ufffd" in stripped or _REPEAT_CHAR_RE.search(string = stripped) is not None:
        return "gibberish"
    if _THINK_TAG_RE.search(string = stripped) is not None:
        return "think_tag"
    if _SPECIAL_TOKEN_RE.search(string = stripped) is not None:
        return "special_token"
    if "```" in stripped:
        return "code_fence"

    # 元标题优先于 Markdown 粗体判定，确保 "**Question:** ..." 返回 meta_header
    if _BOLD_HEADER_RE.search(string = stripped) is not None:
        return "meta_header"
    first_line = unicodedata.normalize(
        "NFKC",
        stripped.split(sep = "\n", maxsplit = 1)[0],
    ).casefold().replace("\u0307", "")
    if _META_PREFIX_RE.search(string = first_line) is not None:
        return "meta_header"

    # Markdown 格式与表格
    if (
        "**" in stripped
        or "|" in stripped
        or _MD_HEADING_RE.search(string = stripped) is not None
        or _MD_ITALIC_RE.search(string = stripped) is not None
        or _MD_UNORDERED_LIST_RE.search(string = stripped) is not None
        or len(_MD_ORDERED_LIST_RE.findall(string = stripped)) > 1
    ):
        return "markdown_format"

    # 多选题选项（A/B 成对）
    for pat_a, pat_b in _MCQ_PAIR_PATTERNS:
        if pat_a.search(string = stripped) is not None and pat_b.search(string = stripped) is not None:
            return "mcq_options"

    # 泄露答案段
    for pattern in stem_meta.ANSWER_LEAK_PATTERNS:
        if pattern.search(string = stripped) is not None:
            return "leaked_answer"

    # URL / 文件路径
    if _URL_OR_PATH_RE.search(string = stripped) is not None:
        return "url_or_path"

    # LaTeX / 公式 / 连续数学符号
    for pattern in _LATEX_OR_FORMULA_PATTERNS:
        if pattern.search(string = stripped) is not None:
            return "latex_or_formula"

    # 18 语种图像 / 文字 / 转写穿帮词
    norm_kind = _normalize_source_kind(source_kind = source_kind)
    for pattern in _MODALITY_LEAK_UNIVERSAL:
        if pattern.search(string = stripped) is not None:
            return "modality_or_text_leak"
    for pattern in _MODALITY_LEAK_BY_LANG.get(lang, ()):
        if pattern.search(string = stripped) is not None:
            return "modality_or_text_leak"
    if norm_kind in ("v2b_real", "tts_stem_oral") and _BARE_READ_EN_RE.search(string = stripped) is not None:
        return "modality_or_text_leak"

    # 长度边界
    if len(stripped) > 280:
        return "too_long"
    non_empty_lines = [line for line in stripped.splitlines() if line.strip()]
    if len(non_empty_lines) > 2:
        return "multi_paragraph"

    weighted = _weighted_letters(text = stripped)
    if lang in ("zh", "ja"):
        if len(stripped) < 6 or weighted < 18:
            return "too_short"
    elif lang == "ko":
        if len(stripped) < 8 or weighted < 14:
            return "too_short"
    elif lang == "th":
        if len(stripped) < 10 or weighted < 10:
            return "too_short"
    else:
        if len(stripped) < 12 or weighted < 12:
            return "too_short"

    # 完整口语句末标点（泰语豁免句末标点，仍拦截省略号截断）
    if stripped.endswith("...") or stripped.endswith("…"):
        return "incomplete_sentence"
    if lang != "th":
        core_end = stripped.rstrip(_TRAILING_CLOSERS)
        if not core_end or core_end[-1] not in _VALID_END_PUNCT:
            return "missing_end_punctuation"

    # 跨文字体系乱码与目标文字校验
    script_err = _script_problem(text = stripped, lang = lang)
    if script_err is not None:
        return script_err

    # v2b_real 禁止整段照抄 transcript
    if norm_kind == "v2b_real" and transcript:
        if _is_verbatim_spoiler(question = stripped, transcript = transcript):
            return "verbatim_spoiler"

    return None


# ---------------------------------------------------------------- 元指令渲染函数

def render_free_chat_meta_v3(
    lang: str,
    everyday_domain: str,
    oral_style: str,
    listener_context: str,
) -> str:
    """构造一条防穿帮、纯口语的 tts_free_chat_v3 造题元指令。"""
    if lang not in selfplay.TARGET_LANGS_18:
        raise ValueError(f"不支持的语言：{lang}")
    if everyday_domain not in meta_prompts.DOMAINS:
        raise ValueError(f"未知日常主题：{everyday_domain}")
    domain_idx = meta_prompts.DOMAINS.index(everyday_domain)
    domain_label = meta_prompts.TEXT[lang]["domains"][domain_idx]
    style_label = ORAL_STYLE_LABELS[lang][oral_style]
    context_label = LISTENER_CONTEXT_LABELS[lang][listener_context]
    return FREE_CHAT_TEMPLATES[lang].format(
        domain = domain_label,
        style = style_label,
        context = context_label,
    )


def render_stem_oral_meta_v3(
    lang: str,
    subject: str,
    topic_id: str,
    difficulty: str,
) -> str:
    """构造一条升级版纯口语 STEM 造题元指令（严禁标题、ABCD、Markdown、LaTeX 与图示引用）。"""
    if lang not in selfplay.TARGET_LANGS_18:
        raise ValueError(f"不支持的语言：{lang}")
    if subject not in stem_meta.SUBJECT_CATALOG:
        raise ValueError(f"未知学科：{subject}")
    topic_map = {tid: (zh, en) for tid, zh, en in stem_meta.SUBJECT_CATALOG[subject]["topics"]}
    if topic_id not in topic_map:
        raise ValueError(f"学科 {subject} 下不存在考点 {topic_id}")
    topic_zh, topic_en = topic_map[topic_id]
    topic_label = topic_zh if lang == "zh" else topic_en
    return STEM_ORAL_TEMPLATES_V3[lang].format(
        subject = stem_meta.SUBJECT_LABELS[lang][subject],
        topic = topic_label,
        level = stem_meta.DIFFICULTY_LABELS[lang][difficulty],
    )


def render_v2b_qa_meta_v3(lang: str, transcript: str) -> str:
    """构造一条升级版同语种纯听觉问答造题元指令（100% 仅凭音频内容可答、零书面/转写字眼）。"""
    if lang not in selfplay.TARGET_LANGS_18:
        raise ValueError(f"不支持的语言：{lang}")
    return V2B_QA_TEMPLATES_V3[lang].format(transcript = str(transcript or "").strip())


# ---------------------------------------------------------------- 辅助函数：排除集、音频提取、哈希

def _load_exclude_sample_ids(path: Path) -> set[str]:
    data = json.loads(s = Path(path).read_text(encoding = "utf-8"))
    if isinstance(data, list):
        return {str(x) for x in data if str(x).strip()}
    if isinstance(data, dict) and isinstance(data.get("exclude_sample_ids"), list):
        return {str(x) for x in data["exclude_sample_ids"] if str(x).strip()}
    raise ValueError(f"无法解析排除清单：{path}")


def _load_extra_exclude_v2b_ids(path: Path | None) -> set[str]:
    """从可选 JSON 或 JSONL 中读取额外需排除的 v2b sample_id（如 #88 cpt 已用 ID）。"""
    if path is None:
        return set()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"额外排除文件不存在：{p}")
    text = p.read_text(encoding = "utf-8").strip()
    if not text:
        return set()

    id_keys = ("v2b_sample_id", "sample_id", "source_sample_id", "utt_id", "entry_id", "id")
    out: set[str] = set()

    def _collect_from_obj(obj) -> None:
        if isinstance(obj, str) and obj.strip():
            out.add(obj.strip())
        elif isinstance(obj, list):
            for item in obj:
                _collect_from_obj(obj = item)
        elif isinstance(obj, dict):
            matched_list = False
            for list_key in ("exclude_v2b_ids", "v2b_sample_ids", "exclude_sample_ids", "sample_ids", "ids"):
                if isinstance(obj.get(list_key), list):
                    matched_list = True
                    for item in obj[list_key]:
                        _collect_from_obj(obj = item)
            if not matched_list:
                for key in id_keys:
                    val = obj.get(key)
                    if isinstance(val, str) and val.strip():
                        out.add(val.strip())

    if p.suffix.lower() == ".jsonl":
        for line in text.splitlines():
            if line.strip():
                _collect_from_obj(obj = json.loads(s = line))
        return out

    try:
        parsed = json.loads(s = text)
        _collect_from_obj(obj = parsed)
        return out
    except json.JSONDecodeError:
        for line in text.splitlines():
            if line.strip():
                _collect_from_obj(obj = json.loads(s = line))
        return out


def _v2b_transcript_is_clean(text: str, lang: str) -> bool:
    """检查 v2b 原音频转写是否干净（>= 40 字符、无 URL/Markdown/HTML/乱码/跨脚本污染）。"""
    s = str(text or "").strip()
    if len(s) < 40:
        return False
    if "\ufffd" in s or _REPEAT_CHAR_RE.search(string = s) is not None:
        return False
    if _THINK_TAG_RE.search(string = s) is not None or _SPECIAL_TOKEN_RE.search(string = s) is not None:
        return False
    if _URL_OR_PATH_RE.search(string = s) is not None:
        return False
    if "```" in s or "**" in s or "|" in s or _MD_HEADING_RE.search(string = s) is not None:
        return False
    if _HTML_TAG_RE.search(string = s) is not None:
        return False
    if _script_problem(text = s, lang = lang) is not None:
        return False
    return True


def _probe_audio_stream_info(path: Path) -> dict | None:
    """探测音频编码、采样率、声道数与时长（优先 soundfile，缺失时回退 ffprobe）。"""
    try:
        import soundfile as sf

        info = sf.info(file = str(path))
        return {
            "codec": str(info.format or "").lower(),
            "sample_rate": int(info.samplerate),
            "channels": int(info.channels),
            "duration": float(info.duration),
        }
    except ModuleNotFoundError:
        pass
    except Exception:
        return None

    res = subprocess.run(
        args = [
            "ffprobe",
            "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=codec_name,sample_rate,channels:format=duration",
            "-of", "json",
            str(path),
        ],
        capture_output = True,
        check = False,
    )
    if res.returncode != 0:
        return None
    try:
        data = json.loads(s = res.stdout.decode(encoding = "utf-8"))
        streams = data.get("streams") or []
        if not streams:
            return None
        stream = streams[0]
        dur_raw = (data.get("format") or {}).get("duration") or stream.get("duration")
        return {
            "codec": str(stream.get("codec_name") or "").lower(),
            "sample_rate": int(stream.get("sample_rate") or 0),
            "channels": int(stream.get("channels") or 0),
            "duration": float(dur_raw) if dur_raw is not None else 0.0,
        }
    except Exception:
        return None


def _decode_wave_16k(path: Path) -> np.ndarray | None:
    """读取音频为 16 kHz 单声道 float32 波形（优先 torchcodec，回退 ffmpeg）。"""
    try:
        from pipeline.opd.selfplay import prepare_pools

        return prepare_pools.load_audio(path = path)
    except Exception:
        pass
    res = subprocess.run(
        args = [
            "ffmpeg",
            "-nostdin",
            "-v", "error",
            "-i", str(path),
            "-f", "f32le",
            "-ar", str(SAMPLING_RATE),
            "-ac", "1",
            "pipe:1",
        ],
        capture_output = True,
        check = False,
    )
    if res.returncode != 0 or not res.stdout:
        return None
    return np.frombuffer(buffer = res.stdout, dtype = np.float32).copy()


def _extract_v2b_audio_to_flac(
    row: dict,
    out_path: Path,
    manifest_dir: Path,
    shard_entries: dict[str, tuple[int, int, int]],
    shard_names: list[str],
    shard_dir: Path | None,
) -> float | None:
    """从磁盘散装文件（直接复制 16k mono FLAC 或重采样转换）或分片提取音频并校验非静音。"""
    raw_ap = str(row.get("audio_path") or "").strip()
    if not raw_ap:
        return None
    cand_path = Path(raw_ap)
    if not cand_path.is_absolute():
        cand_path = manifest_dir / cand_path

    out_path.parent.mkdir(parents = True, exist_ok = True)
    offset_s = row.get("offset_s")

    if cand_path.is_file() and offset_s is None:
        info = _probe_audio_stream_info(path = cand_path)
        wave = _decode_wave_16k(path = cand_path)
        if wave is None or len(wave) < SAMPLING_RATE:
            return None
        rms = float(np.sqrt(np.mean(wave.astype(np.float64) ** 2)))
        if rms <= 1e-4:
            return None
        if (
            info is not None
            and info["codec"] == "flac"
            and info["sample_rate"] == SAMPLING_RATE
            and info["channels"] == 1
        ):
            shutil.copy2(src = cand_path, dst = out_path)
            actual_dur = info["duration"] if info["duration"] > 0.0 else (len(wave) / float(SAMPLING_RATE))
            return round(number = float(actual_dur), ndigits = 3)
        actual_dur = mm_media.convert_audio(source = cand_path, out_path = out_path)
        return round(number = float(actual_dur), ndigits = 3)

    if cand_path.is_file() and offset_s is not None:
        from pipeline.opd.selfplay import prepare_pools

        return prepare_pools._unpack_v2b_to_flac(
            row = {**row, "audio_path": str(cand_path)},
            out_path = out_path,
            shard_entries = {},
            shard_names = [],
            shard_dir = Path(),
        )

    if shard_dir is not None and raw_ap in shard_entries:
        from pipeline.opd.selfplay import prepare_pools

        return prepare_pools._unpack_v2b_to_flac(
            row = row,
            out_path = out_path,
            shard_entries = shard_entries,
            shard_names = shard_names,
            shard_dir = shard_dir,
        )
    return None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(file = path, mode = "rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _allocate_buffer_by_thinking(
    n_false: int,
    n_true: int,
    buffer_ratio: float,
) -> tuple[int, int]:
    """按语言的核心 (thinking=False, True) 缺口分配 buffer 槽位数。"""
    total = int(n_false) + int(n_true)
    if total <= 0 or float(buffer_ratio) <= 0.0:
        return 0, 0
    buf_total = math.ceil(total * float(buffer_ratio))
    if n_false > 0 and n_true == 0:
        return buf_total, 0
    if n_true > 0 and n_false == 0:
        return 0, buf_total
    buf_true = round(number = buf_total * (n_true / total))
    if buf_total >= 2:
        buf_true = max(1, min(buf_total - 1, buf_true))
    buf_false = buf_total - buf_true
    return buf_false, buf_true


def _stable_item_seed(sample_id: str, base_seed: int) -> int:
    raw = hashlib.sha256(data = f"{int(base_seed)}::{sample_id}".encode(encoding = "utf-8")).digest()
    return int.from_bytes(bytes = raw[:4], byteorder = "big", signed = False) & 0x7FFFFFFF


# ---------------------------------------------------------------- 子命令 1：prep-jobs

def _build_free_chat_jobs(
    rng: random.Random,
    core_per_lang: int,
    buffer_ratio: float,
) -> tuple[list[dict], dict]:
    """构造覆盖全部 18 语种的 tts_free_chat_v3 槽位（核心均衡 think/nothink + buffer）。"""
    buf_per_lang = math.ceil(core_per_lang * float(buffer_ratio)) if float(buffer_ratio) > 0.0 else 0
    langs = list(selfplay.TARGET_LANGS_18)
    jobs: list[dict] = []
    quota_by_lt: dict[str, dict[str, int]] = {}

    for lang_idx, lang in enumerate(langs):
        # 奇数配额（如 9）在 18 语种间交替 5/4 与 4/5，确保总计 81 False / 81 True 完全均衡
        core_false = (core_per_lang + 1) // 2 if (lang_idx % 2 == 0) else (core_per_lang // 2)
        core_true = core_per_lang - core_false
        buf_false = buf_per_lang // 2 if (lang_idx % 2 == 0) else (buf_per_lang + 1) // 2
        buf_true = buf_per_lang - buf_false

        quota_by_lt[f"{lang}|false"] = {"core_target": core_false, "buffer_slots": buf_false, "total_slots": core_false + buf_false}
        quota_by_lt[f"{lang}|true"] = {"core_target": core_true, "buffer_slots": buf_true, "total_slots": core_true + buf_true}

        domains = list(EVERYDAY_DOMAINS)
        styles = list(ORAL_STYLES)
        contexts = list(LISTENER_CONTEXTS)
        rng.shuffle(x = domains)
        rng.shuffle(x = styles)
        rng.shuffle(x = contexts)

        slot_specs: list[tuple[bool, bool]] = (
            [(False, False)] * core_false
            + [(True, False)] * core_true
            + [(False, True)] * buf_false
            + [(True, True)] * buf_true
        )
        for idx, (thinking, is_buffer) in enumerate(slot_specs):
            domain = domains[idx % len(domains)]
            style = styles[idx % len(styles)]
            context = contexts[(idx + (idx // len(styles))) % len(contexts)]
            slot_id = f"t88v3-ttschat-{lang}-{idx + 1:03d}"
            meta_prompt = render_free_chat_meta_v3(
                lang = lang,
                everyday_domain = domain,
                oral_style = style,
                listener_context = context,
            )
            jobs.append({
                "slot_id": slot_id,
                "source_kind": "tts_free_chat",
                "job_group": JOB_GROUP_BY_SOURCE_KIND["tts_free_chat"],
                "pool": 2,
                "lang": lang,
                "thinking": thinking,
                "is_buffer": is_buffer,
                "needs_tts": True,
                "everyday_domain": domain,
                "oral_style": style,
                "listener_context": context,
                "meta_prompt": meta_prompt,
            })

    return jobs, quota_by_lt


def _build_stem_oral_jobs(
    deficits: Counter,
    kept_stem_keys: set[tuple[str, str, str, str]],
    kept_lang_topics: set[tuple[str, str]],
    rng: random.Random,
    buffer_ratio: float,
) -> tuple[list[dict], dict]:
    """按精确 (lang, thinking) 缺口 + buffer，抽取不与保留 62 条重合的新 STEM 种子。"""
    all_topics = stem_meta.all_topics()
    jobs: list[dict] = []
    quota_by_lt: dict[str, dict[str, int]] = {}
    used_keys = set(kept_stem_keys)
    used_lang_topics = set(kept_lang_topics)

    langs_needed = [lang for lang in selfplay.TARGET_LANGS_18 if (deficits[(lang, False)] + deficits[(lang, True)]) > 0]
    for lang in langs_needed:
        core_false = int(deficits[(lang, False)])
        core_true = int(deficits[(lang, True)])
        buf_false, buf_true = _allocate_buffer_by_thinking(
            n_false = core_false,
            n_true = core_true,
            buffer_ratio = buffer_ratio,
        )
        if core_false + buf_false > 0:
            quota_by_lt[f"{lang}|false"] = {"core_target": core_false, "buffer_slots": buf_false, "total_slots": core_false + buf_false}
        if core_true + buf_true > 0:
            quota_by_lt[f"{lang}|true"] = {"core_target": core_true, "buffer_slots": buf_true, "total_slots": core_true + buf_true}

        slot_specs: list[tuple[bool, bool]] = (
            [(False, False)] * core_false
            + [(True, False)] * core_true
            + [(False, True)] * buf_false
            + [(True, True)] * buf_true
        )

        # 优先选择该语言未出现过的 topic（均匀覆盖 12 学科与 3 难度）
        topics_shuffled = list(all_topics)
        rng.shuffle(x = topics_shuffled)
        fresh_topics = [t for t in topics_shuffled if (lang, t["topic_id"]) not in used_lang_topics]
        fallback_topics = [t for t in topics_shuffled if (lang, t["topic_id"]) in used_lang_topics]
        ordered_topics = fresh_topics + fallback_topics

        diffs = list(stem_meta.DIFFICULTIES)
        rng.shuffle(x = diffs)
        topic_cursor = 0

        for idx, (thinking, is_buffer) in enumerate(slot_specs):
            chosen = None
            attempts = 0
            while attempts < len(ordered_topics) * len(diffs):
                topic = ordered_topics[topic_cursor % len(ordered_topics)]
                diff = diffs[(idx + attempts) % len(diffs)]
                topic_cursor += 1
                attempts += 1
                key = (lang, topic["subject"], topic["topic_id"], diff)
                if key not in used_keys:
                    chosen = (topic, diff, key)
                    break
            if chosen is None:
                raise RuntimeError(f"语言 {lang} 可用 STEM 种子耗尽")
            topic, diff, key = chosen
            used_keys.add(key)
            used_lang_topics.add((lang, topic["topic_id"]))
            slot_id = f"t88v3-ttsstem-{lang}-{idx + 1:03d}"
            meta_prompt = render_stem_oral_meta_v3(
                lang = lang,
                subject = topic["subject"],
                topic_id = topic["topic_id"],
                difficulty = diff,
            )
            jobs.append({
                "slot_id": slot_id,
                "source_kind": "tts_stem_oral",
                "job_group": JOB_GROUP_BY_SOURCE_KIND["tts_stem_oral"],
                "pool": 2,
                "lang": lang,
                "thinking": thinking,
                "is_buffer": is_buffer,
                "needs_tts": True,
                "subject": topic["subject"],
                "topic_id": topic["topic_id"],
                "topic_zh": topic["topic_zh"],
                "topic_en": topic["topic_en"],
                "question_type": "oral_conceptual",
                "difficulty": diff,
                "meta_prompt": meta_prompt,
            })

    return jobs, quota_by_lt


def _reservoir_push(
    reservoir: list[dict],
    seen_count: int,
    capacity: int,
    item: dict,
    rng: random.Random,
) -> None:
    """标准蓄水池抽样（Algorithm R），保证流式扫描超大清单时 O(capacity) 内存且均匀抽样。"""
    if len(reservoir) < capacity:
        reservoir.append(item)
        return
    j = rng.randrange(start = 0, stop = seen_count)
    if j < capacity:
        reservoir[j] = item


def _build_v2b_real_jobs(
    deficits: Counter,
    v2b_manifest: Path,
    v2b_shard_dir: Path | None,
    exclusions: dict,
    out_dir: Path,
    rng: random.Random,
    buffer_ratio: float,
) -> tuple[list[dict], dict]:
    """流式扫描 v2b 清单，优先抽取人工转写真人语音并解包至 v2b_real_v3_audio/<slot_id>.flac。"""
    langs_needed = [lang for lang in selfplay.TARGET_LANGS_18 if (deficits[(lang, False)] + deficits[(lang, True)]) > 0]
    if not langs_needed:
        return [], {}

    plan_by_lang: dict[str, dict] = {}
    need_total_by_lang: dict[str, int] = {}
    for lang in langs_needed:
        core_false = int(deficits[(lang, False)])
        core_true = int(deficits[(lang, True)])
        buf_false, buf_true = _allocate_buffer_by_thinking(
            n_false = core_false,
            n_true = core_true,
            buffer_ratio = buffer_ratio,
        )
        plan_by_lang[lang] = {
            "core_false": core_false,
            "core_true": core_true,
            "buf_false": buf_false,
            "buf_true": buf_true,
        }
        need_total_by_lang[lang] = core_false + core_true + buf_false + buf_true

    langs_set = set(langs_needed)
    reservoirs: dict[tuple[str, int], list[dict]] = defaultdict(list)
    seen_counts: Counter = Counter()

    # 单遍流式扫描 v2b 清单，按三级优先级蓄水池抽样：
    # tier 0: mode == "real" 且 asr_model is None（人工转写）
    # tier 1: mode == "real" 且 asr_model is not None（ASR 转写）
    # tier 2: 其余 mode not in ("nonspeech", "tts") 的语音兜底
    from pipeline.opd.selfplay import prepare_pools

    with open(file = v2b_manifest, mode = "r", encoding = "utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(s = line)
            if row.get("holdout"):
                continue
            lang = str(row.get("lang") or "")
            if lang not in langs_set:
                continue
            mode = str(row.get("mode") or "")
            if mode == "nonspeech" or mode == "tts":
                continue
            dur = float(row.get("duration_s") or 0.0)
            if dur < 8.0 or dur > 30.0:
                continue
            script = str(row.get("script") or row.get("original") or "").strip()
            if not _v2b_transcript_is_clean(text = script, lang = lang):
                continue
            if prepare_pools.is_excluded_v2b(row = row, exclusions = exclusions):
                continue

            if mode == "real" and row.get("asr_model") is None:
                tier = 0
            elif mode == "real":
                tier = 1
            else:
                tier = 2

            key = (lang, tier)
            seen_counts[key] += 1
            cap = max(need_total_by_lang[lang] * 6, 64)
            _reservoir_push(
                reservoir = reservoirs[key],
                seen_count = seen_counts[key],
                capacity = cap,
                item = {
                    "sample_id": str(row.get("sample_id") or ""),
                    "entry_id": str(row.get("entry_id") or ""),
                    "lang": lang,
                    "audio_path": str(row.get("audio_path") or ""),
                    "offset_s": row.get("offset_s"),
                    "duration_s": dur,
                    "script": script,
                    "source": row.get("source"),
                    "tier": tier,
                },
                rng = rng,
            )

    manifest_dir = Path(v2b_manifest).resolve().parent
    shard_dir_path = Path(v2b_shard_dir) if v2b_shard_dir is not None else None
    has_shards = (
        shard_dir_path is not None
        and (shard_dir_path / "index.tsv.gz").is_file()
        and (shard_dir_path / "index.json").is_file()
    )

    needed_shard_paths: set[str] = set()
    if has_shards:
        for items in reservoirs.values():
            for cand in items:
                raw_ap = cand["audio_path"]
                cand_p = Path(raw_ap)
                if not cand_p.is_absolute():
                    cand_p = manifest_dir / cand_p
                if not cand_p.is_file():
                    needed_shard_paths.add(raw_ap)

    shard_entries = (
        prepare_pools._lookup_shard_entries(needed_paths = needed_shard_paths, shard_dir = shard_dir_path)
        if (has_shards and shard_dir_path is not None and needed_shard_paths)
        else {}
    )
    shard_names = (
        prepare_pools._load_shard_names(shard_dir = shard_dir_path)
        if (has_shards and shard_dir_path is not None)
        else []
    )

    audio_rel_dir = Path("v2b_real_v3_audio")
    audio_out_dir = Path(out_dir) / audio_rel_dir
    audio_out_dir.mkdir(parents = True, exist_ok = True)

    tier_names = {0: "human_real", 1: "asr_real", 2: "other_real"}
    used_v2b_ids: set[str] = set(exclusions["v2b_ids"])
    jobs: list[dict] = []
    quota_by_lt: dict[str, dict[str, int]] = {}

    for lang in langs_needed:
        pl = plan_by_lang[lang]
        core_need = pl["core_false"] + pl["core_true"]
        slot_specs: list[tuple[bool, bool]] = (
            [(False, False)] * pl["core_false"]
            + [(True, False)] * pl["core_true"]
            + [(False, True)] * pl["buf_false"]
            + [(True, True)] * pl["buf_true"]
        )

        ordered_cands: list[dict] = []
        for tier in (0, 1, 2):
            tier_list = list(reservoirs.get((lang, tier), []))
            rng.shuffle(x = tier_list)
            ordered_cands.extend(tier_list)

        extracted: list[dict] = []
        for cand in ordered_cands:
            if len(extracted) >= len(slot_specs):
                break
            sid = cand["sample_id"]
            if sid and sid in used_v2b_ids:
                continue
            slot_idx = len(extracted) + 1
            slot_id = f"t88v3-v2b-{lang}-{slot_idx:03d}"
            rel_flac = audio_rel_dir / f"{slot_id}.flac"
            out_flac = Path(out_dir) / rel_flac
            actual_dur = _extract_v2b_audio_to_flac(
                row = cand,
                out_path = out_flac,
                manifest_dir = manifest_dir,
                shard_entries = shard_entries,
                shard_names = shard_names,
                shard_dir = shard_dir_path,
            )
            if actual_dur is None or actual_dur < 7.5 or actual_dur > 31.0:
                out_flac.unlink(missing_ok = True)
                continue
            if sid:
                used_v2b_ids.add(sid)
            thinking, is_buffer = slot_specs[len(extracted)]
            meta_prompt = render_v2b_qa_meta_v3(lang = lang, transcript = cand["script"])
            extracted.append({
                "slot_id": slot_id,
                "source_kind": "v2b_real",
                "job_group": JOB_GROUP_BY_SOURCE_KIND["v2b_real"],
                "pool": 2,
                "lang": lang,
                "thinking": thinking,
                "is_buffer": is_buffer,
                "needs_tts": False,
                "v2b_sample_id": sid,
                "audio_rel_path": rel_flac.as_posix(),
                "duration_s": float(actual_dur),
                "transcript": cand["script"],
                "source": cand.get("source"),
                "v2b_tier": tier_names.get(cand["tier"], "other_real"),
                "meta_prompt": meta_prompt,
            })

        if len(extracted) < core_need:
            raise RuntimeError(
                f"v2b_real_v3 语言 {lang} 合格音频不足，无法满足核心配额：{len(extracted)} < {core_need}"
            )

        actual_buf_false = sum(1 for r in extracted if r["is_buffer"] and not r["thinking"])
        actual_buf_true = sum(1 for r in extracted if r["is_buffer"] and r["thinking"])
        if pl["core_false"] + actual_buf_false > 0:
            quota_by_lt[f"{lang}|false"] = {
                "core_target": pl["core_false"],
                "buffer_slots": actual_buf_false,
                "total_slots": pl["core_false"] + actual_buf_false,
            }
        if pl["core_true"] + actual_buf_true > 0:
            quota_by_lt[f"{lang}|true"] = {
                "core_target": pl["core_true"],
                "buffer_slots": actual_buf_true,
                "total_slots": pl["core_true"] + actual_buf_true,
            }
        jobs.extend(extracted)

    return jobs, quota_by_lt


def _assert_no_host_path_leak(text: str, out_dir: Path, label: str) -> None:
    forbidden = (
        str(Path(out_dir).resolve()),
        "/home/",
        "/mnt/",
        "/Users/",
        "/tmp/",
    )
    for token in forbidden:
        if token and token in text:
            raise RuntimeError(f"{label} 存在宿主机路径泄漏：{token!r}")


def prep_jobs(
    built_jsonl: Path,
    exclude_json: Path,
    v2b_manifest: Path,
    out_dir: Path,
    v2b_shard_dir: Path | None = None,
    extra_exclude_v2b_ids: Path | None = None,
    seed: int = DEFAULT_SEED,
    buffer_ratio: float = DEFAULT_BUFFER_RATIO,
    free_chat_per_lang: int = DEFAULT_FREE_CHAT_PER_LANG,
    load_default_exclusions: bool = True,
) -> dict:
    """纯 CPU 构建 Pool 2 替换造题任务、配额表、v2b 音频及无宿主机路径泄漏的 tar 打包。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents = True, exist_ok = True)

    built_rows = read_jsonl(path = built_jsonl)
    exclude_ids = _load_exclude_sample_ids(path = exclude_json)

    if load_default_exclusions:
        from pipeline.opd.selfplay import prepare_t84

        exclusions = prepare_t84.load_t84_exclusions()
    else:
        exclusions = {"t72_uids": set(), "v2b_ids": set(), "video_keys": set(), "clip_ids": set(), "replay_ids": set(), "stem_keys": set()}
    exclusions["v2b_ids"].update(_load_extra_exclude_v2b_ids(path = extra_exclude_v2b_ids))

    stem_deficits: Counter = Counter()
    v2b_deficits: Counter = Counter()
    free_chat_excluded = 0
    kept_stem_keys: set[tuple[str, str, str, str]] = set()
    kept_lang_topics: set[tuple[str, str]] = set()

    for row in built_rows:
        for key in ("v2b_sample_id", "source_sample_id", "utt_id"):
            val = row.get(key)
            if val:
                exclusions["v2b_ids"].add(str(val))
        if int(row.get("pool") or 0) != 2:
            continue
        sk = _normalize_source_kind(source_kind = row.get("source_kind"))
        sid = str(row.get("sample_id") or "")
        lang = str(row.get("lang") or "")
        thinking = bool(row.get("thinking", False))

        if sid in exclude_ids:
            if sk == "tts_stem_oral":
                stem_deficits[(lang, thinking)] += 1
            elif sk == "v2b_real":
                v2b_deficits[(lang, thinking)] += 1
            elif sk == "tts_free_chat":
                free_chat_excluded += 1
        elif sk == "tts_stem_oral":
            subj = str(row.get("subject") or "")
            tid = str(row.get("topic_id") or "")
            diff = str(row.get("difficulty") or "")
            if lang and subj and tid and diff:
                kept_stem_keys.add((lang, subj, tid, diff))
            if lang and tid:
                kept_lang_topics.add((lang, tid))

    rng = random.Random(x = int(seed))
    fc_jobs, fc_quota = _build_free_chat_jobs(
        rng = rng,
        core_per_lang = int(free_chat_per_lang),
        buffer_ratio = float(buffer_ratio),
    )
    stem_jobs, stem_quota = _build_stem_oral_jobs(
        deficits = stem_deficits,
        kept_stem_keys = kept_stem_keys,
        kept_lang_topics = kept_lang_topics,
        rng = rng,
        buffer_ratio = float(buffer_ratio),
    )
    v2b_jobs, v2b_quota = _build_v2b_real_jobs(
        deficits = v2b_deficits,
        v2b_manifest = Path(v2b_manifest),
        v2b_shard_dir = v2b_shard_dir,
        exclusions = exclusions,
        out_dir = out_dir,
        rng = rng,
        buffer_ratio = float(buffer_ratio),
    )

    all_jobs = fc_jobs + stem_jobs + v2b_jobs
    jobs_path = out_dir / "qgen_jobs_v3.jsonl"
    write_jsonl(path = jobs_path, rows = all_jobs)

    def _summarize_quota(qmap: dict[str, dict[str, int]]) -> dict:
        return {
            "core_target": sum(v["core_target"] for v in qmap.values()),
            "buffer_slots": sum(v["buffer_slots"] for v in qmap.values()),
            "total_slots": sum(v["total_slots"] for v in qmap.values()),
        }

    quota_plan = {
        "version": "v3",
        "seed": int(seed),
        "buffer_ratio": float(buffer_ratio),
        "free_chat_per_lang": int(free_chat_per_lang),
        "inputs": {
            "built_jsonl": Path(built_jsonl).name,
            "exclude_json": Path(exclude_json).name,
            "v2b_manifest": Path(v2b_manifest).name,
            "excluded_counts_observed": {
                "tts_free_chat": free_chat_excluded,
                "tts_stem_oral": sum(stem_deficits.values()),
                "v2b_real": sum(v2b_deficits.values()),
            },
        },
        "summary": {
            "tts_free_chat": _summarize_quota(qmap = fc_quota),
            "tts_stem_oral": _summarize_quota(qmap = stem_quota),
            "v2b_real": _summarize_quota(qmap = v2b_quota),
            "total_core_target": (
                sum(v["core_target"] for v in fc_quota.values())
                + sum(v["core_target"] for v in stem_quota.values())
                + sum(v["core_target"] for v in v2b_quota.values())
            ),
            "total_slots": len(all_jobs),
        },
        "quotas": {
            "tts_free_chat": dict(sorted(fc_quota.items())),
            "tts_stem_oral": dict(sorted(stem_quota.items())),
            "v2b_real": dict(sorted(v2b_quota.items())),
        },
    }
    quota_path = out_dir / "quota_plan_v3.json"
    mm_media.write_json(path = quota_path, data = quota_plan)

    excl_copy_path = out_dir / "exclude_sample_ids.json"
    if Path(exclude_json).resolve() != excl_copy_path.resolve():
        shutil.copy2(src = Path(exclude_json), dst = excl_copy_path)

    # 校验无宿主机绝对路径泄漏
    _assert_no_host_path_leak(
        text = jobs_path.read_text(encoding = "utf-8"),
        out_dir = out_dir,
        label = "qgen_jobs_v3.jsonl",
    )
    _assert_no_host_path_leak(
        text = quota_path.read_text(encoding = "utf-8"),
        out_dir = out_dir,
        label = "quota_plan_v3.json",
    )

    # 生成相对路径 sha256 清单并打包 tar
    rel_members: list[Path] = [
        Path("qgen_jobs_v3.jsonl"),
        Path("quota_plan_v3.json"),
        Path("exclude_sample_ids.json"),
    ]
    audio_dir = out_dir / "v2b_real_v3_audio"
    if audio_dir.is_dir():
        for flac_path in sorted(audio_dir.glob(pattern = "*.flac")):
            rel_members.append(Path("v2b_real_v3_audio") / flac_path.name)

    sha_lines = [
        f"{_sha256_file(path = out_dir / rel)}  {rel.as_posix()}"
        for rel in rel_members
    ]
    sha_manifest_path = out_dir / "sha256sums.txt"
    sha_manifest_path.write_text(data = "\n".join(sha_lines) + "\n", encoding = "utf-8")

    bundle_path = out_dir / "t88_v3_qgen_bundle.tar"
    tmp_bundle = out_dir / "t88_v3_qgen_bundle.tar.tmp"
    with tarfile.open(name = tmp_bundle, mode = "w") as tf:
        for rel in rel_members + [Path("sha256sums.txt")]:
            arcname = rel.as_posix()
            if arcname.startswith("/") or ".." in rel.parts:
                raise RuntimeError(f"非法 tar 成员路径：{arcname}")
            tf.add(name = out_dir / rel, arcname = arcname)
    tmp_bundle.replace(target = bundle_path)

    bundle_sha = _sha256_file(path = bundle_path)
    bundle_sha_path = out_dir / "t88_v3_qgen_bundle.sha256"
    bundle_sha_path.write_text(
        data = f"{bundle_sha}  {bundle_path.name}\n",
        encoding = "utf-8",
    )

    return {
        "out_dir": str(out_dir),
        "jobs_path": str(jobs_path),
        "quota_path": str(quota_path),
        "bundle_path": str(bundle_path),
        "bundle_sha256": bundle_sha,
        "summary": quota_plan["summary"],
    }


# ---------------------------------------------------------------- 子命令 2：generate-candidates

_DRY_RUN_TEMPLATES = {
    "zh": "如果日常生活中想把事情安排得更有条理，最先应该调整哪一步？",
    "en": "What is one simple everyday habit that helps people stay calm during a busy morning?",
    "ja": "毎日の暮らしの中で無理なく続けられる工夫にはどのようなものがありますか？",
    "ko": "일상에서 시간을 덜 낭비하려면 가장 먼저 어떤 습관을 바꾸는 것이 좋나요?",
    "de": "Welche einfache Gewohnheit hilft im Alltag dabei, morgens entspannter in den Tag zu starten?",
    "fr": "Quelle petite habitude simple aide le mieux à bien organiser sa journée dès le matin ?",
    "ru": "Какая простая повседневная привычка помогает спокойнее справляться с утренними делами?",
    "pt": "Qual hábito simples do dia a dia ajuda a manter a rotina mais organizada sem estresse?",
    "es": "¿Qué hábito sencillo ayuda a organizar mejor las tareas cotidianas sin sentir prisa?",
    "it": "Quale semplice abitudine quotidiana aiuta a organizzare meglio la giornata fin dal mattino?",
    "id": "Kebiasaan sederhana apa yang paling membantu menjaga rutinitas harian tetap rapi?",
    "ms": "Apakah tabiat ringkas yang paling membantu menjadikan urusan harian lebih teratur?",
    "th": "นิสัยง่ายๆ แบบไหนที่ช่วยให้จัดการกิจวัตรประจำวันได้อย่างสบายขึ้น",
    "vi": "Thói quen đơn giản nào giúp sắp xếp công việc hằng ngày gọn gàng hơn?",
    "fil": "Anong simpleng gawi ang pinakamakatutulong para maging mas maayos ang araw-araw na gawain?",
    "ar": "ما العادة اليومية البسيطة التي تساعد على تنظيم الوقت بهدوء منذ الصباح؟",
    "tr": "Günlük işleri telaşa kapılmadan planlamak için en etkili basit alışkanlık nedir?",
    "fa": "کدام عادت ساده روزانه به منظم‌تر شدن کارها از ابتدای صبح کمک می‌کند؟",
}


def _load_checked_tokenizer(model_dir: str | Path):
    """加载分词器并强制通过 #77 Qwen3_5Tokenizer 预分词核对。"""
    import transformers
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path = str(model_dir),
        trust_remote_code = True,
    )
    if type(tokenizer).__name__ != "Qwen3_5Tokenizer" and hasattr(transformers, "Qwen3_5Tokenizer"):
        try:
            tokenizer = transformers.Qwen3_5Tokenizer.from_pretrained(
                pretrained_model_name_or_path = str(model_dir),
                trust_remote_code = True,
            )
        except Exception:
            pass
    check_tokenizer(tokenizer = tokenizer, source = model_dir)
    return tokenizer


def generate_candidates(
    jobs_jsonl: Path,
    model_dir: str | Path,
    out_jsonl: Path,
    num_candidates: int = 3,
    temperature: float = 0.8,
    top_p: float = 0.9,
    top_k: int = 20,
    presence_penalty: float = 1.5,
    max_tokens: int = 192,
    gpu_memory_utilization: float = 0.85,
    max_model_len: int = 4096,
    seed: int = DEFAULT_SEED,
    dry_run: bool = False,
) -> dict:
    """用原生 vLLM 批量为每个槽位生成 K 条候选并逐条执行 validate_spoken_question_v3（支持纯 CPU --dry-run）。"""
    if int(num_candidates) < 1:
        raise ValueError("--num-candidates 必须 >= 1")

    jobs = read_jsonl(path = jobs_jsonl)
    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents = True, exist_ok = True)

    raw_outputs_by_job: list[list[tuple[str, str | None]]] = []
    if dry_run:
        for job in jobs:
            lang = str(job.get("lang") or "en")
            base_q = _DRY_RUN_TEMPLATES.get(lang, _DRY_RUN_TEMPLATES["en"])
            cands = [(base_q, "dry_run") for _ in range(int(num_candidates))]
            raw_outputs_by_job.append(cands)
    else:
        from vllm import LLM, SamplingParams

        from pipeline.eval.vllm_host import stop_ids_of

        model_path = Path(str(model_dir))
        is_mllm_arch = False
        cfg_file = model_path / "config.json"
        if cfg_file.is_file():
            cfg_data = json.loads(s = cfg_file.read_text(encoding = "utf-8"))
            archs = cfg_data.get("architectures") or []
            if any("MLLM" in str(a) for a in archs):
                from pipeline.eval import vllm_mllm

                vllm_mllm.register()
                is_mllm_arch = True

        tokenizer = _load_checked_tokenizer(model_dir = model_dir)
        stop_ids = stop_ids_of(tokenizer = tokenizer) if hasattr(tokenizer, "convert_tokens_to_ids") else []

        rendered_prompts = [
            tokenizer.apply_chat_template(
                conversation = [{"role": "user", "content": str(job["meta_prompt"])}],
                tokenize = False,
                add_generation_prompt = True,
                enable_thinking = False,
            )
            for job in jobs
        ]
        llm_kwargs: dict = {
            "model": str(model_dir),
            "trust_remote_code": True,
            "dtype": "bfloat16",
            "gpu_memory_utilization": float(gpu_memory_utilization),
            "max_model_len": int(max_model_len),
            "seed": int(seed),
        }
        if is_mllm_arch:
            llm_kwargs["skip_mm_profiling"] = True
            llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0, "audio": 1, "av": 0}
        llm = LLM(**llm_kwargs)
        sampling_kwargs: dict = {
            "n": int(num_candidates),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "presence_penalty": float(presence_penalty),
            "max_tokens": int(max_tokens),
            "seed": int(seed),
        }
        if stop_ids:
            sampling_kwargs["stop_token_ids"] = stop_ids
        sampling_params = SamplingParams(**sampling_kwargs)
        req_outputs = llm.generate(prompts = rendered_prompts, sampling_params = sampling_params)
        for req_out in req_outputs:
            raw_outputs_by_job.append([
                (str(item.text or "").strip(), getattr(item, "finish_reason", None))
                for item in req_out.outputs
            ])

    out_rows: list[dict] = []
    reject_reasons: Counter = Counter()
    by_source_kind: dict[str, dict[str, int]] = defaultdict(
        lambda: {"slots": 0, "slots_any_passed": 0, "candidates": 0, "candidates_passed": 0}
    )
    by_lang: dict[str, dict[str, int]] = defaultdict(
        lambda: {"slots": 0, "slots_any_passed": 0, "candidates": 0, "candidates_passed": 0}
    )

    total_candidates = 0
    total_passed = 0
    slots_any_passed = 0

    for job, cand_pairs in zip(jobs, raw_outputs_by_job):
        lang = str(job["lang"])
        sk = _normalize_source_kind(source_kind = job["source_kind"])
        tx = job.get("transcript")
        cand_records: list[dict] = []
        for idx, (cand_text, finish_reason) in enumerate(cand_pairs):
            problem = validate_spoken_question_v3(
                text = cand_text,
                lang = lang,
                source_kind = sk,
                transcript = tx,
            )
            passed = problem is None
            total_candidates += 1
            by_source_kind[sk]["candidates"] += 1
            by_lang[lang]["candidates"] += 1
            if passed:
                total_passed += 1
                by_source_kind[sk]["candidates_passed"] += 1
                by_lang[lang]["candidates_passed"] += 1
            else:
                reject_reasons[str(problem)] += 1
            cand_records.append({
                "candidate_index": idx,
                "text": cand_text,
                "rule_problem": problem,
                "passed": passed,
                "finish_reason": finish_reason,
            })

        n_passed = sum(1 for c in cand_records if c["passed"])
        any_pass = n_passed > 0
        by_source_kind[sk]["slots"] += 1
        by_lang[lang]["slots"] += 1
        if any_pass:
            slots_any_passed += 1
            by_source_kind[sk]["slots_any_passed"] += 1
            by_lang[lang]["slots_any_passed"] += 1

        meta_copy = {k: v for k, v in job.items() if k != "meta_prompt"}
        out_rows.append({
            **meta_copy,
            "candidates": cand_records,
            "num_passed": n_passed,
            "any_passed": any_pass,
        })

    write_jsonl(path = out_path, rows = out_rows)

    summary = {
        "dry_run": bool(dry_run),
        "jobs_jsonl": str(jobs_jsonl),
        "model_dir": str(model_dir),
        "out_jsonl": str(out_path),
        "num_slots": len(jobs),
        "num_candidates_per_slot": int(num_candidates),
        "total_candidates": total_candidates,
        "total_passed": total_passed,
        "slots_with_any_passed": slots_any_passed,
        "slot_pass_rate": round(number = slots_any_passed / len(jobs), ndigits = 4) if jobs else 0.0,
        "candidate_pass_rate": round(number = total_passed / total_candidates, ndigits = 4) if total_candidates else 0.0,
        "sampling": {
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "presence_penalty": float(presence_penalty),
            "max_tokens": int(max_tokens),
            "gpu_memory_utilization": float(gpu_memory_utilization),
            "max_model_len": int(max_model_len),
            "seed": int(seed),
        },
        "reject_reasons": dict(reject_reasons.most_common()),
        "by_source_kind": dict(sorted(by_source_kind.items())),
        "by_lang": dict(sorted(by_lang.items())),
    }
    mm_media.write_json(path = out_path.parent / "summary.json", data = summary)
    return summary


# ---------------------------------------------------------------- 子命令 3 & 4：make-tts-jobs / build-extra-manifest

def _row_sample_id(row: dict) -> str:
    return str(row.get("sample_id") or row.get("slot_id") or "").strip()


def _row_question_text(row: dict) -> str:
    return str(row.get("question") or row.get("selected_text") or row.get("text") or "").strip()


def make_tts_jobs(
    selected_jsonl: Path,
    out_jsonl: Path,
    seed: int = DEFAULT_SEED,
    qwen3_out_jsonl: Path | None = None,
) -> dict:
    """从审洗选定的 JSONL 筛选需 TTS 合成的样本，按引擎写出 OmniVoice / Qwen3-TTS 兼容任务 JSONL。"""
    rows = read_jsonl(path = selected_jsonl)
    out_path = Path(out_jsonl)
    omnivoice_jobs: list[dict] = []
    qwen3_jobs: list[dict] = []
    seen_ids: set[str] = set()
    by_lang: Counter = Counter()
    by_source_kind: Counter = Counter()

    for row in rows:
        sk = _normalize_source_kind(source_kind = row.get("source_kind"))
        needs_tts = bool(row.get("needs_tts", False)) or sk in (
            "tts_free_chat",
            "tts_stem_oral",
            "tts_paralinguistic",
        )
        if not needs_tts:
            continue
        sid = _row_sample_id(row = row)
        if not sid:
            raise ValueError(f"选定样本缺少 sample_id / slot_id：{row}")
        if sid in seen_ids:
            raise ValueError(f"重复的 sample_id：{sid}")
        seen_ids.add(sid)

        lang = str(row.get("lang") or "").strip()
        if lang not in selfplay.TARGET_LANGS_18:
            raise ValueError(f"TTS 样本 {sid} 语言不受支持：{lang!r}")

        item_seed = (
            int(row["seed"])
            if row.get("seed") is not None
            else _stable_item_seed(sample_id = sid, base_seed = int(seed))
        )

        if sk == "tts_paralinguistic":
            script = str(row.get("script") or row.get("transcript") or "").strip()
            if not script:
                raise ValueError(f"tts_paralinguistic 样本 {sid} 缺少朗读文本 script/transcript")
            engine = str(row.get("tts_engine") or "omnivoice").strip()
            slot_id = str(row.get("slot_id") or sid).strip()
            category = row.get("paralinguistic_category")
            tts_instruct = str(row.get("tts_instruct") or row.get("instruct") or "").strip()
            if engine == "qwen3_tts":
                if not tts_instruct:
                    raise ValueError(f"tts_paralinguistic (qwen3_tts) 样本 {sid} 缺少 tts_instruct")
                qwen3_jobs.append({
                    "sample_id": sid,
                    "slot_id": slot_id,
                    "source_kind": sk,
                    "paralinguistic_category": category,
                    "lang": lang,
                    "text": script,
                    "mode": "voice_design",
                    "instruct": tts_instruct,
                    "seed": item_seed,
                    "thinking": bool(row.get("thinking", False)),
                })
            elif engine == "omnivoice":
                omni_job: dict = {
                    "sample_id": sid,
                    "slot_id": slot_id,
                    "source_kind": sk,
                    "paralinguistic_category": category,
                    "lang": lang,
                    "text": script,
                    "seed": item_seed,
                    "thinking": bool(row.get("thinking", False)),
                }
                if tts_instruct:
                    omni_job["instruct"] = tts_instruct
                tts_speed = row.get("tts_speed") if row.get("tts_speed") is not None else row.get("speed")
                if tts_speed is not None:
                    omni_job["speed"] = float(tts_speed)
                omnivoice_jobs.append(omni_job)
            else:
                raise ValueError(f"tts_paralinguistic 样本 {sid} 不支持的 tts_engine：{engine!r}")
        else:
            text = _row_question_text(row = row)
            if not text:
                raise ValueError(f"TTS 样本 {sid} 缺少文本 question/text")
            omnivoice_jobs.append({
                "sample_id": sid,
                "text": text,
                "lang": lang,
                "seed": item_seed,
                "source_kind": sk,
                "thinking": bool(row.get("thinking", False)),
            })

        by_lang[lang] += 1
        by_source_kind[sk] += 1

    write_jsonl(path = out_path, rows = omnivoice_jobs)

    resolved_qwen3_out: Path | None = Path(qwen3_out_jsonl) if qwen3_out_jsonl is not None else None
    if qwen3_jobs and resolved_qwen3_out is None:
        resolved_qwen3_out = out_path.parent / "qwen3_tts_jobs_v3.jsonl"
    if resolved_qwen3_out is not None:
        write_jsonl(path = resolved_qwen3_out, rows = qwen3_jobs)

    total_tts_jobs = len(omnivoice_jobs) + len(qwen3_jobs)
    return {
        "selected_jsonl": str(selected_jsonl),
        "out_jsonl": str(out_path),
        "qwen3_out_jsonl": str(resolved_qwen3_out) if resolved_qwen3_out is not None else None,
        "total_selected": len(rows),
        "tts_jobs": total_tts_jobs,
        "n_jobs": total_tts_jobs,
        "omnivoice_jobs": len(omnivoice_jobs),
        "qwen3_tts_jobs": len(qwen3_jobs),
        "by_source_kind": dict(sorted(by_source_kind.items())),
        "by_lang": dict(sorted(by_lang.items())),
    }


def _resolve_v2b_audio_path(row: dict, v2b_audio_root: Path | None) -> Path:
    sid = _row_sample_id(row = row)
    slot_id = str(row.get("slot_id") or sid).strip()
    candidates: list[Path] = []
    rel = str(row.get("audio_rel_path") or "").strip()
    raw_ap = str(row.get("audio_path") or "").strip()

    if v2b_audio_root is not None:
        root = Path(v2b_audio_root)
        if rel:
            rel_path = Path(rel)
            candidates.append(root / rel_path.name)
            candidates.append(root / rel_path)
        if raw_ap:
            ap_path = Path(raw_ap)
            candidates.append(root / ap_path.name)
            if not ap_path.is_absolute():
                candidates.append(root / ap_path)
        if slot_id:
            candidates.append(root / f"{slot_id}.flac")
        if sid and sid != slot_id:
            candidates.append(root / f"{sid}.flac")

    if raw_ap:
        candidates.append(Path(raw_ap))
    if rel:
        candidates.append(Path(rel))

    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(
        f"找不到 v2b 样本 {sid} 的音频文件（v2b_audio_root={v2b_audio_root}, audio_rel_path={rel!r}, audio_path={raw_ap!r}）"
    )


def build_extra_manifest(
    selected_jsonl: Path,
    out_jsonl: Path,
    tts_results_jsonl: Path | str | Sequence[Path | str] | None = None,
    v2b_audio_root: Path | None = None,
) -> dict:
    """将审洗选定样本与 OmniVoice/Qwen3-TTS 合成结果、v2b 音频组装为与 prepare_t88.py 完全兼容的 Pool 2 清单。"""
    selected_rows = read_jsonl(path = selected_jsonl)
    tts_result_paths: list[Path] = []
    if tts_results_jsonl is not None:
        if isinstance(tts_results_jsonl, (Path, str)):
            tts_result_paths = [Path(tts_results_jsonl)]
        else:
            tts_result_paths = [Path(p) for p in tts_results_jsonl if p is not None]

    tts_by_sid: dict[str, tuple[dict, Path]] = {}
    for res_path in tts_result_paths:
        res_base_dir = res_path.resolve().parent
        for row in read_jsonl(path = res_path):
            if row.get("status") == "ok" and row.get("sample_id"):
                tts_by_sid[str(row["sample_id"])] = (row, res_base_dir)

    manifest_rows: list[dict] = []
    seen_ids: set[str] = set()
    by_source_kind: Counter = Counter()
    by_lang: Counter = Counter()
    by_thinking: Counter = Counter()

    for row in selected_rows:
        sid = _row_sample_id(row = row)
        if not sid:
            raise ValueError(f"选定样本缺少 sample_id / slot_id：{row}")
        if sid in seen_ids:
            raise ValueError(f"选定样本中存在重复 sample_id：{sid}")
        seen_ids.add(sid)

        question = _row_question_text(row = row)
        if not question:
            raise ValueError(f"样本 {sid} 缺少问题文本 question/text")

        lang = str(row.get("lang") or "").strip()
        if lang not in selfplay.TARGET_LANGS_18:
            raise ValueError(f"样本 {sid} 语言不受支持：{lang!r}")

        sk = _normalize_source_kind(source_kind = row.get("source_kind"))
        if sk not in ("tts_free_chat", "tts_stem_oral", "v2b_real", "tts_paralinguistic"):
            raise ValueError(f"样本 {sid} 的 source_kind 无法识别：{row.get('source_kind')!r}")

        thinking = bool(row.get("thinking", False))
        needs_tts = sk in ("tts_free_chat", "tts_stem_oral", "tts_paralinguistic") or bool(row.get("needs_tts", False))

        if needs_tts:
            tts_entry = tts_by_sid.get(sid)
            if tts_entry is None:
                raise ValueError(f"TTS 样本 {sid} 在 tts_results_jsonl 中缺失或状态非 ok")
            tts_row, tts_base_dir = tts_entry
            raw_audio = Path(str(tts_row.get("audio_path") or ""))
            if not raw_audio.is_absolute():
                rel_candidate = tts_base_dir / raw_audio
                if rel_candidate.is_file():
                    raw_audio = rel_candidate
            if not raw_audio.is_file():
                raise FileNotFoundError(f"TTS 音频文件不存在：{raw_audio}（sample_id={sid}）")
            audio_path = raw_audio.resolve()
            dur_val = tts_row.get("duration_s")
            duration_s = (
                float(dur_val)
                if dur_val is not None
                else float(mm_media._probe_audio_duration(path = audio_path))
            )
            if duration_s <= 0.5:
                raise ValueError(f"样本 {sid} 音频时长过短：{duration_s:.3f}s <= 0.5s")
            audio_part = {
                "type": "audio",
                "path": str(audio_path),
                "duration": round(number = duration_s, ndigits = 3),
            }
            if sk == "tts_paralinguistic":
                transcript = str(row.get("script") or row.get("transcript") or "").strip()
                if not transcript:
                    raise ValueError(f"tts_paralinguistic 样本 {sid} 缺少 script/transcript")
                student_content = [
                    audio_part,
                    {"type": "text", "text": question},
                ]
                teacher_content = [
                    {"type": "text", "text": f"{transcript}\n\n{question}"},
                ]
            else:
                transcript = question
                student_content = [audio_part]
                teacher_content = [
                    {"type": "text", "text": question},
                ]
        else:
            audio_path = _resolve_v2b_audio_path(row = row, v2b_audio_root = v2b_audio_root)
            dur_val = row.get("duration_s")
            duration_s = (
                float(dur_val)
                if dur_val is not None
                else float(mm_media._probe_audio_duration(path = audio_path))
            )
            if duration_s <= 0.5:
                raise ValueError(f"样本 {sid} 音频时长过短：{duration_s:.3f}s <= 0.5s")
            transcript = str(row.get("transcript") or row.get("source_transcript") or "").strip()
            if not transcript:
                raise ValueError(f"v2b_real 样本 {sid} 缺少 transcript")
            student_content = [
                {"type": "audio", "path": str(audio_path), "duration": round(number = duration_s, ndigits = 3)},
                {"type": "text", "text": question},
            ]
            teacher_content = [
                {"type": "text", "text": f"{transcript}\n\n{question}"},
            ]

        from pipeline.opd.media import validate_student_content, validate_teacher_content

        validate_student_content(content = student_content, modality = "audio")
        validate_teacher_content(content = teacher_content)

        out_row: dict = {
            "sample_id": sid,
            "pool": 2,
            "source_kind": sk,
            "lang": lang,
            "thinking": thinking,
            "modality": "audio",
            "audio_path": str(audio_path),
            "duration_s": round(number = duration_s, ndigits = 3),
            "transcript": transcript,
            "source_transcript": transcript,
            "question": question,
            "student_content": student_content,
            "teacher_content": teacher_content,
            "system": None,
            "teacher_system": None,
        }
        for meta_key in (
            "slot_id",
            "v2b_sample_id",
            "source",
            "v2b_tier",
            "subject",
            "topic_id",
            "topic_zh",
            "topic_en",
            "question_type",
            "difficulty",
            "everyday_domain",
            "oral_style",
            "listener_context",
            "acoustic_desc",
            "paralinguistic_category",
            "tts_engine",
            "tts_instruct",
            "tts_speed",
        ):
            if row.get(meta_key) is not None:
                out_row[meta_key] = row[meta_key]

        manifest_rows.append(out_row)
        by_source_kind[sk] += 1
        by_lang[lang] += 1
        by_thinking["think" if thinking else "nothink"] += 1

    write_jsonl(path = out_jsonl, rows = manifest_rows)
    return {
        "selected_jsonl": str(selected_jsonl),
        "out_jsonl": str(out_jsonl),
        "total": len(manifest_rows),
        "by_source_kind": dict(sorted(by_source_kind.items())),
        "by_lang": dict(sorted(by_lang.items())),
        "by_thinking": dict(sorted(by_thinking.items())),
    }


# ---------------------------------------------------------------- CLI 入口

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description = __doc__,
        formatter_class = argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest = "cmd", required = True)

    # 1. prep-jobs
    p_prep = sub.add_parser(
        name = "prep-jobs",
        help = "纯 CPU 计算缺口、构造造题元指令、解包 v2b 音频并打成无宿主机路径泄漏的 tar 包",
    )
    p_prep.add_argument(
        "--built-jsonl",
        required = True,
        type = Path,
        help = "#84 pools_3200_built.jsonl 路径",
    )
    p_prep.add_argument(
        "--exclude-json",
        required = True,
        type = Path,
        help = "exclude_sample_ids.json 路径",
    )
    p_prep.add_argument(
        "--v2b-manifest",
        required = True,
        type = Path,
        help = "manifest-v2b.jsonl 路径",
    )
    p_prep.add_argument(
        "--v2b-shard-dir",
        default = None,
        type = Path,
        help = "可选 v2b-e0 分片目录",
    )
    p_prep.add_argument(
        "--extra-exclude-v2b-ids",
        default = None,
        type = Path,
        help = "可选额外排除的 v2b ID 清单（JSON 或 JSONL，例如 #88 cpt 已用 ID）",
    )
    p_prep.add_argument(
        "--out-dir",
        required = True,
        type = Path,
        help = "输出目录",
    )
    p_prep.add_argument("--seed", type = int, default = DEFAULT_SEED)
    p_prep.add_argument("--buffer-ratio", type = float, default = DEFAULT_BUFFER_RATIO)
    p_prep.add_argument("--free-chat-per-lang", type = int, default = DEFAULT_FREE_CHAT_PER_LANG)
    p_prep.add_argument(
        "--no-default-exclusions",
        action = "store_true",
        help = "不加载宿主机默认 #72/#81/#82/#86 排除清单（供隔离测试使用）",
    )

    # 2. generate-candidates
    p_gen = sub.add_parser(
        name = "generate-candidates",
        help = "原生 vLLM 0.28.0+ 批量生成每槽 K 条候选并逐条规则校验（支持纯 CPU --dry-run）",
    )
    p_gen.add_argument(
        "--jobs-jsonl",
        required = True,
        type = Path,
        help = "qgen_jobs_v3.jsonl",
    )
    p_gen.add_argument("--model-dir", required = True, help = "原始 Qwen3.5-2B 模型名或本地目录")
    p_gen.add_argument(
        "--out-jsonl",
        required = True,
        type = Path,
        help = "输出 qgen_candidates_v3.jsonl",
    )
    p_gen.add_argument("--num-candidates", type = int, default = 3)
    p_gen.add_argument("--temperature", type = float, default = 0.8)
    p_gen.add_argument("--top-p", type = float, default = 0.9)
    p_gen.add_argument("--top-k", type = int, default = 20)
    p_gen.add_argument("--presence-penalty", type = float, default = 1.5)
    p_gen.add_argument("--max-tokens", type = int, default = 192)
    p_gen.add_argument("--gpu-memory-utilization", type = float, default = 0.85)
    p_gen.add_argument("--max-model-len", type = int, default = 4096)
    p_gen.add_argument("--seed", type = int, default = DEFAULT_SEED)
    p_gen.add_argument("--dry-run", action = "store_true", help = "纯 CPU 冒烟模式，不导入 vLLM")

    # 3. make-tts-jobs
    p_tts = sub.add_parser(
        name = "make-tts-jobs",
        help = "将审洗选定的 TTS 样本按引擎转为 OmniVoice / Qwen3-TTS 兼容输入 JSONL",
    )
    p_tts.add_argument(
        "--selected-jsonl",
        required = True,
        type = Path,
        help = "审洗选定的 JSONL",
    )
    p_tts.add_argument(
        "--out-jsonl",
        required = True,
        type = Path,
        help = "输出 OmniVoice 任务 JSONL（如 tts_jobs_v3.jsonl）",
    )
    p_tts.add_argument(
        "--qwen3-out-jsonl",
        default = None,
        type = Path,
        help = "可选输出 Qwen3-TTS 任务 JSONL（存在 qwen3_tts 样本且未指定时默认写到 out_jsonl 同目录的 qwen3_tts_jobs_v3.jsonl）",
    )
    p_tts.add_argument("--seed", type = int, default = DEFAULT_SEED)

    # 4. build-extra-manifest
    p_build = sub.add_parser(
        name = "build-extra-manifest",
        help = "组装与 prepare_t88.py 完全兼容的 Pool 2 extra_audio_manifest_v3.jsonl",
    )
    p_build.add_argument(
        "--selected-jsonl",
        required = True,
        type = Path,
        help = "审洗选定的 JSONL",
    )
    p_build.add_argument(
        "--tts-results-jsonl",
        action = "append",
        default = None,
        type = Path,
        help = "TTS 输出的 results.jsonl（可重复传入多次以合并 OmniVoice 与 Qwen3-TTS 合成结果）",
    )
    p_build.add_argument(
        "--v2b-audio-root",
        default = None,
        type = Path,
        help = "解包后的 v2b_real_v3_audio 目录",
    )
    p_build.add_argument(
        "--out-jsonl",
        required = True,
        type = Path,
        help = "输出 extra_audio_manifest_v3.jsonl",
    )

    return parser.parse_args(args = argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv = argv)
    if args.cmd == "prep-jobs":
        res = prep_jobs(
            built_jsonl = args.built_jsonl,
            exclude_json = args.exclude_json,
            v2b_manifest = args.v2b_manifest,
            out_dir = args.out_dir,
            v2b_shard_dir = args.v2b_shard_dir,
            extra_exclude_v2b_ids = args.extra_exclude_v2b_ids,
            seed = int(args.seed),
            buffer_ratio = float(args.buffer_ratio),
            free_chat_per_lang = int(args.free_chat_per_lang),
            load_default_exclusions = not bool(args.no_default_exclusions),
        )
        print(json.dumps(obj = res, ensure_ascii = False, indent = 2), flush = True)
        return 0

    if args.cmd == "generate-candidates":
        res = generate_candidates(
            jobs_jsonl = args.jobs_jsonl,
            model_dir = args.model_dir,
            out_jsonl = args.out_jsonl,
            num_candidates = int(args.num_candidates),
            temperature = float(args.temperature),
            top_p = float(args.top_p),
            top_k = int(args.top_k),
            presence_penalty = float(args.presence_penalty),
            max_tokens = int(args.max_tokens),
            gpu_memory_utilization = float(args.gpu_memory_utilization),
            max_model_len = int(args.max_model_len),
            seed = int(args.seed),
            dry_run = bool(args.dry_run),
        )
        print(json.dumps(obj = res, ensure_ascii = False, indent = 2), flush = True)
        return 0

    if args.cmd == "make-tts-jobs":
        res = make_tts_jobs(
            selected_jsonl = args.selected_jsonl,
            out_jsonl = args.out_jsonl,
            seed = int(args.seed),
            qwen3_out_jsonl = args.qwen3_out_jsonl,
        )
        print(json.dumps(obj = res, ensure_ascii = False, indent = 2), flush = True)
        return 0

    if args.cmd == "build-extra-manifest":
        res = build_extra_manifest(
            selected_jsonl = args.selected_jsonl,
            out_jsonl = args.out_jsonl,
            tts_results_jsonl = args.tts_results_jsonl,
            v2b_audio_root = args.v2b_audio_root,
        )
        print(json.dumps(obj = res, ensure_ascii = False, indent = 2), flush = True)
        return 0

    raise SystemExit(f"未知子命令：{args.cmd}")


if __name__ == "__main__":
    sys.exit(main())
