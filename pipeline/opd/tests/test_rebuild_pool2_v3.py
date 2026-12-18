"""任务 #88（方案 B）Pool 2 脏题清理与替换流水线纯 CPU 单元测试：

CUDA_VISIBLE_DEVICES="" /home/luoxiao/workspace/qwen3.5-asr-work/envs/mllm-train/bin/python \\
    -m unittest pipeline.opd.tests.test_rebuild_pool2_v3
"""

from __future__ import annotations

import builtins
import hashlib
import json
import sys
import tarfile
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from pipeline.eval import mm_media
from pipeline.opd import selfplay
from pipeline.opd.media import content_modalities, validate_student_content, validate_teacher_content
from pipeline.opd.selfplay import prepare_t88, rebuild_pool2_v3
from pipeline.opd.store import read_jsonl, write_jsonl

REAL_EXCLUDE_JSON = Path(
    "/home/luoxiao/.gemini/antigravity-cli/brain/28c2143f-7801-498f-bc3b-cfebf1ce3511"
    "/scratch/t88_clean_v3/exclude_sample_ids.json"
)


def _write_tone_flac(path: Path, seconds: float = 9.0, sample_rate: int = 16000, freq: float = 260.0) -> Path:
    path.parent.mkdir(parents = True, exist_ok = True)
    samples = int(round(number = seconds * sample_rate))
    t = np.arange(samples, dtype = np.float32) / float(sample_rate)
    wave_arr = (0.12 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    mm_media.write_waveform(
        wave = wave_arr,
        sample_rate = sample_rate,
        out_path = path,
    )
    return path


def _write_tone_wav(path: Path, seconds: float = 9.0, sample_rate: int = 24000, freq: float = 310.0) -> Path:
    path.parent.mkdir(parents = True, exist_ok = True)
    samples = int(round(number = seconds * sample_rate))
    t = np.arange(samples, dtype = np.float32) / float(sample_rate)
    pcm = (0.12 * np.sin(2.0 * np.pi * freq * t) * 32767.0).astype(np.int16)
    with wave.open(f = str(path), mode = "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


class ValidateSpokenQuestionV3Test(unittest.TestCase):
    """覆盖 validate_spoken_question_v3 的全部拦截分支与 18 语种合法口语句零误杀。"""

    def test_valid_natural_spoken_sentences_all_18_langs(self):
        valid_samples = {
            "zh": "如果做番茄炒蛋时想让鸡蛋更嫩滑，火候和下锅顺序应该怎么掌握？",
            "en": "Why does a pressure cooker soften beans so much faster than boiling them in an open pot?",
            "ja": "電子レンジでご飯を温め直すとき、表面が乾かずふっくら仕上げるコツはありますか？",
            "ko": "집에서 파스타 면을 삶을 때 소금은 언제 넣는 것이 가장 좋나요?",
            "de": "Warum beschlägt eine kalte Brille sofort, wenn man im Winter ein warmes Zimmer betritt?",
            "fr": "Pourquoi le ciel paraît-il plus rouge au coucher du soleil qu'en plein midi ?",
            "ru": "Почему зимой металлические предметы на улице кажутся холоднее деревянных?",
            "pt": "Qual é a melhor maneira de conservar folhas frescas de manjericão por mais tempo em casa?",
            "es": "¿Por qué tarda más en hervir el agua cuando cocinamos en una ciudad de gran altitud?",
            "it": "Come posso evitare che il risotto si attacchi alla pentola mentre lo mescolo?",
            "id": "Bagaimana cara menyimpan kopi bubuk di rumah agar aromanya tetap segar lebih lama?",
            "ms": "Bagaimanakah cara terbaik untuk menjaga pokok herba di balkoni yang kurang cahaya matahari?",
            "th": "ทำไมน้ำแข็งถึงลอยอยู่บนผิวน้ำแทนที่จะจมลงไปด้านล่างของแก้ว",
            "vi": "Làm thế nào để bảo quản rau xanh trong tủ lạnh được tươi lâu hơn mà không bị úng?",
            "fil": "Paano ko mapapanatiling sariwa nang mas matagal ang mga gulay sa loob ng refrigerator?",
            "ar": "كيف يمكنني تحضير كوب قهوة متوازن الطعم في المنزل دون استخدام آلة معقدة؟",
            "tr": "Evde yoğurt mayalarken kıvamının bu şekilde taş gibi olması için sütün sıcaklığı nasıl olmalı?",
            "fa": "چطور می‌توانم بوی نامطبوع داخل یخچال را با مواد خانگی ساده از بین ببرم؟",
        }
        self.assertEqual(set(valid_samples.keys()), set(selfplay.TARGET_LANGS_18))
        for lang, sentence in valid_samples.items():
            for sk in ("tts_free_chat", "tts_stem_oral", "v2b_real"):
                reason = rebuild_pool2_v3.validate_spoken_question_v3(
                    text = sentence,
                    lang = lang,
                    source_kind = sk,
                )
                self.assertIsNone(reason, msg = f"18 语种合法句误杀 lang={lang}, sk={sk}, reason={reason}")

        # 物理/惯用语豁免不误杀
        safe_en = (
            "Why does water freeze below zero degrees while planes fly above the clouds?",
            "How can I figure out the fastest bus route to the airport on a rainy morning?",
        )
        for text in safe_en:
            self.assertIsNone(
                rebuild_pool2_v3.validate_spoken_question_v3(
                    text = text,
                    lang = "en",
                    source_kind = "tts_free_chat",
                )
            )

    def test_empty_tags_code_markdown_mcq(self):
        cases = [
            ("", "en", "tts_free_chat", "empty"),
            ("   \n  ", "zh", "tts_free_chat", "empty"),
            ("<think>internal</think> Why is the sky blue?", "en", "tts_free_chat", "think_tag"),
            ("Why is the sky blue?</think>", "en", "tts_free_chat", "think_tag"),
            ("Why is the sky blue?<|im_end|>", "en", "tts_free_chat", "special_token"),
            ("Hello world<|endoftext|>", "en", "tts_free_chat", "special_token"),
            ("```python\nprint('hi')\n```", "en", "tts_stem_oral", "code_fence"),
            ("Why does **entropy** always increase in an isolated system?", "en", "tts_stem_oral", "markdown_format"),
            ("What role does *PAM* play in DNA target recognition?", "en", "tts_stem_oral", "markdown_format"),
            ("## Gravity\nWhy do planets orbit the sun?", "en", "tts_stem_oral", "markdown_format"),
            ("- Why do leaves change color in autumn?", "en", "tts_free_chat", "markdown_format"),
            ("1. Why do tides rise?\n2. Why do tides fall?", "en", "tts_stem_oral", "markdown_format"),
            ("Compare option one | option two for cooking rice?", "en", "tts_free_chat", "markdown_format"),
            ("Which gas is most abundant in air? (A) Oxygen (B) Nitrogen", "en", "tts_stem_oral", "mcq_options"),
            ("Which metal conducts best? A) Copper B) Lead", "en", "tts_stem_oral", "mcq_options"),
            ("Which force keeps planets in orbit?\nA. Gravity\nB. Friction", "en", "tts_stem_oral", "mcq_options"),
        ]
        for text, lang, sk, expected in cases:
            got = rebuild_pool2_v3.validate_spoken_question_v3(
                text = text,
                lang = lang,
                source_kind = sk,
            )
            self.assertEqual(got, expected, msg = f"样本 {text!r} 预期 {expected}，实际 {got}")

    def test_meta_headers_all_18_langs_and_bold_headers(self):
        headers = [
            ("Question: Why do ice cubes float on water?", "en"),
            ("Prompt: How do I pack light for a weekend trip?", "en"),
            ("**Question:** Why does thunder come after lightning?", "en"),
            ("**Physics Question**: Why do magnets attract iron?", "en"),
            ("**题目：**为什么冬天呼出的气会变成白雾？", "zh"),
            ("问题：为什么冬天呼出的气会变成白雾？", "zh"),
            ("题干：为什么海边昼夜温差比内陆小？", "zh"),
            ("質問：電子レンジでご飯を温めるコツはありますか？", "ja"),
            ("질문: 집에서 파스타를 맛있게 삶는 방법이 무엇인가요?", "ko"),
            ("Frage: Warum beschlägt eine Brille im Winter?", "de"),
            ("Pregunta: ¿Por qué tarda más en hervir el agua en la montaña?", "es"),
            ("Domanda: Come posso conservare meglio il basilico fresco?", "it"),
            ("Pergunta: Como conservar folhas de manjericão por mais tempo?", "pt"),
            ("Вопрос: Почему зимой металл кажется холоднее дерева?", "ru"),
            ("Pertanyaan: Bagaimana cara menyimpan kopi agar tetap harum?", "id"),
            ("Soalan: Bagaimanakah cara menjaga pokok herba di balkoni?", "ms"),
            ("คำถาม: ทำไมน้ำแข็งถึงลอยบนผิวน้ำ", "th"),
            ("Câu hỏi: Làm sao để bảo quản rau xanh tươi lâu hơn?", "vi"),
            ("Tanong: Paano mapapanatiling sariwa ang mga gulay?", "fil"),
            ("السؤال: كيف يمكنني تحضير قهوة متوازنة في المنزل؟", "ar"),
            ("Soru: Evde yoğurt mayalarken süt kaç derece olmalı?", "tr"),
            ("سوال: چطور بوی نامطبوع یخچال را از بین ببرم؟", "fa"),
        ]
        for text, lang in headers:
            got = rebuild_pool2_v3.validate_spoken_question_v3(
                text = text,
                lang = lang,
                source_kind = "tts_stem_oral",
            )
            self.assertEqual(got, "meta_header", msg = f"元标题未拦截：{lang} -> {text!r} (got={got})")

    def test_latex_formulas_urls_paths(self):
        url_cases = [
            "Can you check https://example.com/recipe for vegetable soup?",
            "Where can I find http://weather.local for tomorrow?",
            "Please open /home/luoxiao/audio/clip.flac and tell me the topic.",
        ]
        for text in url_cases:
            got = rebuild_pool2_v3.validate_spoken_question_v3(
                text = text,
                lang = "en",
                source_kind = "tts_free_chat",
            )
            self.assertEqual(got, "url_or_path", msg = f"URL/路径未拦截：{text!r} (got={got})")

        formula_cases = [
            "Why does \\frac{1}{2} mv squared equal kinetic energy?",
            "If $x$ increases rapidly, how does the pressure change?",
            "When a <= b holds in a closed loop, what happens next?",
            "Why is E = mc^2 important for nuclear energy?",
            "How does the sum ∑ of forces determine acceleration?",
        ]
        for text in formula_cases:
            got = rebuild_pool2_v3.validate_spoken_question_v3(
                text = text,
                lang = "en",
                source_kind = "tts_stem_oral",
            )
            self.assertEqual(got, "latex_or_formula", msg = f"公式未拦截：{text!r} (got={got})")

    def test_modality_text_image_transcript_leaks_18_langs(self):
        leak_cases = [
            ("en", "Based on the transcript, what city did the speaker visit?"),
            ("en", "Can you summarize the passage below in simple words?"),
            ("en", "What trend is shown in the chart or diagram above?"),
            ("en", "Look at the picture and explain what is happening there?"),
            ("en", "What does the table say about the annual rainfall?"),
            ("en", "Explain the main point written in this article?"),
            ("en", "What can you tell from Figure 2 about the battery?"),
            ("en", "Read this aloud and tell me the main reason?"),
            ("zh", "根据这段文字的内容，说话人为什么决定提前出发？"),
            ("zh", "请结合下图和表格中的数据说明变化趋势？"),
            ("zh", "在这份转写和文章里，作者最强调哪一点？"),
            ("zh", "根据上面的图片，这台机器的工作原理是什么？"),
            ("ja", "この文章と文字起こしによると、会議は何時に始まりますか？"),
            ("ja", "以下のテキストと図表から何が分かりますか？"),
            ("ja", "画像に写っている建物の特徴を教えてください。"),
            ("ko", "이 글과 대본에 따르면 화자는 왜 일찍 출발했나요?"),
            ("ko", "아래 텍스트와 이미지를 보고 핵심 내용을 말해 주세요."),
            ("ko", "그림에 나타난 회로의 동작 원리가 무엇인가요?"),
            ("es", "Según la transcripción y el texto, ¿qué decidió hacer el hablante?"),
            ("es", "¿Qué muestra la tabla o la imagen sobre el clima?"),
            ("fr", "D'après la transcription ci-dessous, où se trouve la gare ?"),
            ("fr", "Que représente ce diagramme dans l'image ?"),
            ("de", "Was steht laut dem Transkript und dem Text über die Reise?"),
            ("de", "Welche Entwicklung zeigt die Tabelle im Bild?"),
            ("it", "Secondo la trascrizione e il testo, quale città ha visitato?"),
            ("it", "Cosa mostra il grafico nella tabella qui sotto?"),
            ("pt", "De acordo com a transcrição e o texto abaixo, qual foi o motivo?"),
            ("pt", "O que a tabela na imagem mostra sobre a temperatura?"),
            ("ru", "Согласно транскрипту и тексту, куда отправился герой?"),
            ("ru", "Что показано на графике и в таблице на картинке?"),
            ("id", "Berdasarkan transkrip dan teks di bawah ini, apa alasan utamanya?"),
            ("id", "Apa yang ditunjukkan pada gambar dan tabel tersebut?"),
            ("ms", "Berdasarkan transkrip dan petikan di atas, mengapakah dia lewat?"),
            ("ms", "Apakah maklumat yang terdapat dalam gambar rajah dan jadual itu?"),
            ("th", "จากบทถอดความและข้อความด้านล่าง ผู้พูดตั้งใจจะไปที่ไหน"),
            ("th", "รูปภาพและตารางนี้แสดงแนวโน้มเรื่องอะไร"),
            ("vi", "Theo bản chép và đoạn văn dưới đây, người nói đã chọn phương án nào?"),
            ("vi", "Biểu đồ và hình ảnh này minh họa điều gì?"),
            ("fil", "Batay sa transkrip at teksto sa ibaba, saan pupunta ang nagsasalita?"),
            ("fil", "Ano ang ipinapakita ng larawan at talahanayan tungkol sa panahon?"),
            ("ar", "بحسب النص المذكور أدناه، ما السبب الذي ذكره المتحدث؟"),
            ("ar", "هل يمكنك شرح الفكرة التي وردت في هذا النص، وكيف تؤثر على الآخرين؟"),
            ("ar", "هل يمكنك تحليل السياق الذي يتبع فيه هذا الاقتباس؟"),
            ("ar", "ماذا يوضح الجدول أو الرسم البياني في الصورة؟"),
            ("tr", "Aşağıdaki metin ve transkripte göre konuşmacı nereye gidiyor?"),
            ("tr", "Tablo ve görseldeki grafik neyi gösteriyor?"),
            ("fa", "بر اساس متن و رونویسی زیر، گوینده درباره چه شهری صحبت کرد؟"),
            ("fa", "با توجه به این متن، چه تغییری در روند کار ایجاد شده است؟"),
            ("fa", "نمودار و جدول موجود در تصویر چه تغییری را نشان می‌دهد؟"),
        ]
        for lang, text in leak_cases:
            got = rebuild_pool2_v3.validate_spoken_question_v3(
                text = text,
                lang = lang,
                source_kind = "v2b_real",
            )
            self.assertEqual(got, "modality_or_text_leak", msg = f"穿帮词未拦截：{lang} -> {text!r} (got={got})")

    def test_cross_script_punctuation_length_and_verbatim_spoiler(self):
        # 跨文字污染
        self.assertEqual(
            rebuild_pool2_v3.validate_spoken_question_v3(
                text = "Why does 汉字 water boil faster at lower pressure?",
                lang = "en",
                source_kind = "tts_stem_oral",
            ),
            "foreign_script_cjk",
        )
        self.assertEqual(
            rebuild_pool2_v3.validate_spoken_question_v3(
                text = "Warum ist مرحلة das Wetter heute so kalt?",
                lang = "de",
                source_kind = "tts_free_chat",
            ),
            "foreign_script_arabic",
        )
        self.assertEqual(
            rebuild_pool2_v3.validate_spoken_question_v3(
                text = "How does привет sound in a quiet room?",
                lang = "en",
                source_kind = "tts_free_chat",
            ),
            "foreign_script_cyrillic",
        )
        self.assertEqual(
            rebuild_pool2_v3.validate_spoken_question_v3(
                text = "Pourquoi 한국어 le pain durcit-il vite ?",
                lang = "fr",
                source_kind = "tts_free_chat",
            ),
            "foreign_script_hangul",
        )
        self.assertEqual(
            rebuild_pool2_v3.validate_spoken_question_v3(
                text = "How do you cook ไทย jasmine rice evenly?",
                lang = "en",
                source_kind = "tts_free_chat",
            ),
            "foreign_script_thai",
        )
        # 目标文字错误（如中文槽位输出全英文）
        self.assertEqual(
            rebuild_pool2_v3.validate_spoken_question_v3(
                text = "Why is the sky blue on a clear sunny afternoon?",
                lang = "zh",
                source_kind = "tts_free_chat",
            ),
            "wrong_script_target",
        )

        # 缺句末标点 vs 泰语豁免
        self.assertEqual(
            rebuild_pool2_v3.validate_spoken_question_v3(
                text = "Why does ice float on warm water",
                lang = "en",
                source_kind = "tts_stem_oral",
            ),
            "missing_end_punctuation",
        )
        self.assertEqual(
            rebuild_pool2_v3.validate_spoken_question_v3(
                text = "Why does ice float on warm water...",
                lang = "en",
                source_kind = "tts_stem_oral",
            ),
            "incomplete_sentence",
        )
        self.assertIsNone(
            rebuild_pool2_v3.validate_spoken_question_v3(
                text = "ทำไมน้ำแข็งถึงลอยอยู่บนผิวน้ำได้",
                lang = "th",
                source_kind = "tts_stem_oral",
            )
        )

        # 太短 / 太长
        self.assertEqual(
            rebuild_pool2_v3.validate_spoken_question_v3(
                text = "Why?",
                lang = "en",
                source_kind = "tts_free_chat",
            ),
            "too_short",
        )
        self.assertEqual(
            rebuild_pool2_v3.validate_spoken_question_v3(
                text = "为什么？",
                lang = "zh",
                source_kind = "tts_free_chat",
            ),
            "too_short",
        )
        self.assertEqual(
            rebuild_pool2_v3.validate_spoken_question_v3(
                text = ("Why does this happen in daily life when people cook dinner at home? " * 6).strip(),
                lang = "en",
                source_kind = "tts_free_chat",
            ),
            "too_long",
        )

        # v2b_real 照抄剧透 vs 合理提问
        tx = "Yesterday morning the local bakery opened an hour early because many travelers arrived on the first train."
        spoiler_q = (
            "Why did the local bakery opened an hour early yesterday morning "
            "because many travelers arrived on the first train?"
        )
        self.assertEqual(
            rebuild_pool2_v3.validate_spoken_question_v3(
                text = spoiler_q,
                lang = "en",
                source_kind = "v2b_real",
                transcript = tx,
            ),
            "verbatim_spoiler",
        )
        good_q = "Why did the bakery open earlier than usual yesterday morning?"
        self.assertIsNone(
            rebuild_pool2_v3.validate_spoken_question_v3(
                text = good_q,
                lang = "en",
                source_kind = "v2b_real",
                transcript = tx,
            )
        )


class PrepJobsAndDownstreamPipelineTest(unittest.TestCase):
    """覆盖 prep-jobs、generate-candidates --dry-run、make-tts-jobs 与 build-extra-manifest 端到端。"""

    def test_prep_jobs_exact_deficits_priority_exclusions_and_tar_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio_src_dir = root / "v2b_src"
            audio_src_dir.mkdir(parents = True, exist_ok = True)

            # 1. 构造小型 built.jsonl（模拟 #84 Pool 2 保留 + 待剔除条目）
            kept_stem_topic = ("en", "physics", "phys_noether_symmetry", "undergrad_core")
            built_rows = [
                # tts_free_chat 待剔除
                {
                    "sample_id": "t84-p2-ttschat-000",
                    "pool": 2,
                    "source_kind": "tts_free_chat",
                    "lang": "en",
                    "thinking": False,
                },
                # tts_stem_oral 保留 1 条（检验新抽种子不与其重合）
                {
                    "sample_id": "t84-p2-ttsstem-keep-000",
                    "pool": 2,
                    "source_kind": "tts_stem_oral",
                    "lang": kept_stem_topic[0],
                    "subject": kept_stem_topic[1],
                    "topic_id": kept_stem_topic[2],
                    "difficulty": kept_stem_topic[3],
                    "thinking": True,
                },
                # tts_stem_oral 剔除 3 条：en(False=2, True=1)
                {
                    "sample_id": "t84-p2-ttsstem-001",
                    "pool": 2,
                    "source_kind": "tts_stem_oral",
                    "lang": "en",
                    "subject": "physics",
                    "topic_id": "phys_faraday_eddy",
                    "difficulty": "high_school_adv",
                    "thinking": False,
                },
                {
                    "sample_id": "t84-p2-ttsstem-002",
                    "pool": 2,
                    "source_kind": "tts_stem_oral",
                    "lang": "en",
                    "subject": "chemistry",
                    "topic_id": "chem_nernst_electro",
                    "difficulty": "undergrad_core",
                    "thinking": False,
                },
                {
                    "sample_id": "t84-p2-ttsstem-003",
                    "pool": 2,
                    "source_kind": "tts_stem_oral",
                    "lang": "zh",
                    "subject": "mathematics",
                    "topic_id": "math_svd_lowrank",
                    "difficulty": "undergrad_core",
                    "thinking": True,
                },
                # v2b_real 保留 1 条（其 v2b_sample_id 必须被自动排除）
                {
                    "sample_id": "t84-p2-v2b-keep-00",
                    "pool": 2,
                    "source_kind": "v2b_real",
                    "lang": "en",
                    "v2b_sample_id": "v2b-en-used-in-t84",
                    "thinking": False,
                },
                # v2b_real 剔除 3 条：en(False=1, True=1), zh(False=1)
                {
                    "sample_id": "t84-p2-v2b-01",
                    "pool": 2,
                    "source_kind": "v2b_real",
                    "lang": "en",
                    "v2b_sample_id": "v2b-en-excl-t84",
                    "thinking": False,
                },
                {
                    "sample_id": "t84-p2-v2b-02",
                    "pool": 2,
                    "source_kind": "v2b_real",
                    "lang": "en",
                    "v2b_sample_id": "v2b-en-excl-t84-2",
                    "thinking": True,
                },
                {
                    "sample_id": "t84-p2-v2b-03",
                    "pool": 2,
                    "source_kind": "v2b_real",
                    "lang": "zh",
                    "v2b_sample_id": "v2b-zh-excl-t84",
                    "thinking": False,
                },
            ]
            built_path = root / "built.jsonl"
            write_jsonl(path = built_path, rows = built_rows)

            # 与真实 exclude_sample_ids.json 相同结构
            excl_payload = {
                "exclude_sample_ids": [
                    "t84-p2-ttschat-000",
                    "t84-p2-ttsstem-001",
                    "t84-p2-ttsstem-002",
                    "t84-p2-ttsstem-003",
                    "t84-p2-v2b-01",
                    "t84-p2-v2b-02",
                    "t84-p2-v2b-03",
                ],
                "counts": {
                    "v2b_real": 3,
                    "tts_stem_oral": 3,
                    "tts_free_chat": 1,
                    "5A": 0,
                    "5B": 0,
                    "total": 7,
                },
            }
            excl_path = root / "exclude_sample_ids.json"
            mm_media.write_json(path = excl_path, data = excl_payload)

            extra_excl_path = root / "extra_exclude_cpt.json"
            mm_media.write_json(
                path = extra_excl_path,
                data = {"v2b_sample_ids": ["v2b-en-used-in-cpt"]},
            )

            # 2. 构造小型 v2b 清单与音频（包含人工转写、ASR 补齐、24k WAV 转码、脏转写、超短/超长、排除项）
            flac_en_h1 = _write_tone_flac(path = audio_src_dir / "en_h1.flac", seconds = 10.0)
            wav_en_h2 = _write_tone_wav(path = audio_src_dir / "en_h2_24k.wav", seconds = 11.0, sample_rate = 24000)
            flac_en_asr = _write_tone_flac(path = audio_src_dir / "en_asr.flac", seconds = 12.0)
            flac_en_used = _write_tone_flac(path = audio_src_dir / "en_used.flac", seconds = 10.0)
            flac_en_cpt = _write_tone_flac(path = audio_src_dir / "en_cpt.flac", seconds = 10.0)
            flac_zh_h1 = _write_tone_flac(path = audio_src_dir / "zh_h1.flac", seconds = 10.0)
            flac_zh_h2 = _write_tone_flac(path = audio_src_dir / "zh_h2.flac", seconds = 11.5)

            v2b_rows = [
                # 应被排除（#84 已用 & cpt 已用）
                {
                    "sample_id": "v2b-en-used-in-t84",
                    "audio_path": str(flac_en_used),
                    "duration_s": 10.0,
                    "lang": "en",
                    "mode": "real",
                    "asr_model": None,
                    "script": "This English audio clip was already used in task eighty four and must be skipped.",
                },
                {
                    "sample_id": "v2b-en-used-in-cpt",
                    "audio_path": str(flac_en_cpt),
                    "duration_s": 10.0,
                    "lang": "en",
                    "mode": "real",
                    "asr_model": None,
                    "script": "This English audio clip was already used in cpt anchor sampling and must be skipped.",
                },
                # 应被过滤：过短、含 URL、nonspeech、holdout
                {
                    "sample_id": "v2b-en-too-short",
                    "audio_path": str(flac_en_h1),
                    "duration_s": 5.0,
                    "lang": "en",
                    "mode": "real",
                    "asr_model": None,
                    "script": "Although this script is long enough in characters the audio clip is only five seconds.",
                },
                {
                    "sample_id": "v2b-en-url-dirty",
                    "audio_path": str(flac_en_h1),
                    "duration_s": 10.0,
                    "lang": "en",
                    "mode": "real",
                    "asr_model": None,
                    "script": "Please visit https://example.com/news for the full details of our weather forecast.",
                },
                {
                    "sample_id": "v2b-en-nonspeech",
                    "audio_path": str(flac_en_h1),
                    "duration_s": 10.0,
                    "lang": "en",
                    "mode": "nonspeech",
                    "asr_model": None,
                    "script": "Background street ambiance without clear spoken words should never be picked here.",
                },
                {
                    "sample_id": "v2b-en-holdout",
                    "audio_path": str(flac_en_h1),
                    "duration_s": 10.0,
                    "lang": "en",
                    "mode": "real",
                    "holdout": True,
                    "asr_model": None,
                    "script": "Holdout audio recordings must never enter the training replacement audio pool.",
                },
                # 英语：2 条人工转写（其中 1 条 24k WAV）+ 1 条 ASR 转写（检验人工优先，ASR 补 buffer）
                {
                    "sample_id": "v2b-en-human-1",
                    "audio_path": str(flac_en_h1),
                    "duration_s": 10.0,
                    "lang": "en",
                    "mode": "real",
                    "asr_model": None,
                    "source": "Common Voice",
                    "script": "During the autumn festival volunteers prepared warm soup for neighbors along the main avenue.",
                },
                {
                    "sample_id": "v2b-en-human-2",
                    "audio_path": str(wav_en_h2),
                    "duration_s": 11.0,
                    "lang": "en",
                    "mode": "real",
                    "asr_model": None,
                    "source": "Common Voice",
                    "script": "The coastal train slowed down near the harbor bridge because thick morning fog reduced visibility.",
                },
                {
                    "sample_id": "v2b-en-asr-1",
                    "audio_path": str(flac_en_asr),
                    "duration_s": 12.0,
                    "lang": "en",
                    "mode": "real",
                    "asr_model": "qwen3-asr-1.7b",
                    "source": "WorldSpeech",
                    "script": "Engineers inspected the solar panels on the library roof before winter storms reached the valley.",
                },
                # 中文：1 条过短转写（< 40 字，应被过滤）+ 2 条人工转写（1 核心 + 1 buffer）
                {
                    "sample_id": "v2b-zh-short-script",
                    "audio_path": str(flac_zh_h1),
                    "duration_s": 10.0,
                    "lang": "zh",
                    "mode": "real",
                    "asr_model": None,
                    "source": "AISHELL",
                    "script": "这是一段不到四十个字的简短测试转写内容。",
                },
                {
                    "sample_id": "v2b-zh-human-1",
                    "audio_path": str(flac_zh_h1),
                    "duration_s": 10.0,
                    "lang": "zh",
                    "mode": "real",
                    "asr_model": None,
                    "source": "AISHELL",
                    "script": "今天早上社区图书馆特意提前半小时开放，很多准备期末考试的学生已经在门口排队等候进场了。",
                },
                {
                    "sample_id": "v2b-zh-human-2",
                    "audio_path": str(flac_zh_h2),
                    "duration_s": 11.5,
                    "lang": "zh",
                    "mode": "real",
                    "asr_model": None,
                    "source": "AISHELL",
                    "script": "周末公园里举办了传统的风筝比赛，风势平稳，大家把各式各样的手工风筝放飞到了高空。",
                },
            ]
            v2b_manifest = root / "manifest-v2b.jsonl"
            write_jsonl(path = v2b_manifest, rows = v2b_rows)

            out_dir = root / "prep_out"
            ret = rebuild_pool2_v3.main(
                argv = [
                    "prep-jobs",
                    "--built-jsonl", str(built_path),
                    "--exclude-json", str(excl_path),
                    "--v2b-manifest", str(v2b_manifest),
                    "--extra-exclude-v2b-ids", str(extra_excl_path),
                    "--out-dir", str(out_dir),
                    "--seed", "8803",
                    "--buffer-ratio", "0.2",
                    "--no-default-exclusions",
                ]
            )
            self.assertEqual(ret, 0)

            jobs = read_jsonl(path = out_dir / "qgen_jobs_v3.jsonl")
            quota = json.loads(s = (out_dir / "quota_plan_v3.json").read_text(encoding = "utf-8"))

            # 检查 tts_free_chat：18 语种 × 9 核心 = 162（81 False + 81 True）+ 18 × 2 = 36 buffer = 198
            fc_jobs = [j for j in jobs if j["source_kind"] == "tts_free_chat"]
            fc_core = [j for j in fc_jobs if not j["is_buffer"]]
            fc_buf = [j for j in fc_jobs if j["is_buffer"]]
            self.assertEqual(len(fc_core), 162)
            self.assertEqual(len(fc_buf), 36)
            self.assertEqual({j["lang"] for j in fc_core}, set(selfplay.TARGET_LANGS_18))
            self.assertEqual(sum(1 for j in fc_core if j["thinking"]), 81)
            self.assertEqual(sum(1 for j in fc_core if not j["thinking"]), 81)
            # 校验 20+ 领域、8+ 风格、3+ 语境覆盖
            self.assertGreaterEqual(len(rebuild_pool2_v3.EVERYDAY_DOMAINS), 20)
            self.assertGreaterEqual(len(rebuild_pool2_v3.ORAL_STYLES), 8)
            self.assertGreaterEqual(len(rebuild_pool2_v3.LISTENER_CONTEXTS), 3)

            # 检查 tts_stem_oral：核心 en(False=2), zh(True=1)，不与保留种子重合
            stem_jobs = [j for j in jobs if j["source_kind"] == "tts_stem_oral"]
            stem_core = [j for j in stem_jobs if not j["is_buffer"]]
            self.assertEqual(len(stem_core), 3)
            self.assertEqual(quota["summary"]["tts_stem_oral"]["core_target"], 3)
            for j in stem_jobs:
                self.assertNotEqual(
                    (j["lang"], j["subject"], j["topic_id"], j["difficulty"]),
                    kept_stem_topic,
                )

            # 检查 v2b_real：优先选人工转写，排除列表生效，24k WAV 转成 16k mono FLAC
            v2b_jobs = [j for j in jobs if j["source_kind"] == "v2b_real"]
            v2b_en = [j for j in v2b_jobs if j["lang"] == "en"]
            v2b_en_core = [j for j in v2b_en if not j["is_buffer"]]
            self.assertEqual(len(v2b_en_core), 2)
            # 两个核心槽位都必须是 human_real（优先人工转写），ASR 条目仅补入 buffer
            self.assertEqual({j["v2b_tier"] for j in v2b_en_core}, {"human_real"})
            picked_v2b_ids = {j["v2b_sample_id"] for j in v2b_jobs}
            self.assertNotIn("v2b-en-used-in-t84", picked_v2b_ids)
            self.assertNotIn("v2b-en-used-in-cpt", picked_v2b_ids)
            self.assertNotIn("v2b-en-url-dirty", picked_v2b_ids)
            self.assertNotIn("v2b-en-nonspeech", picked_v2b_ids)
            self.assertNotIn("v2b-en-holdout", picked_v2b_ids)
            self.assertNotIn("v2b-zh-short-script", picked_v2b_ids)
            self.assertIn("v2b-en-asr-1", picked_v2b_ids)
            self.assertEqual(len(v2b_jobs), 5)
            self.assertEqual(quota["summary"]["v2b_real"]["core_target"], 3)
            self.assertEqual(quota["summary"]["v2b_real"]["buffer_slots"], 2)

            for j in v2b_jobs:
                rel = j["audio_rel_path"]
                self.assertFalse(Path(rel).is_absolute())
                self.assertTrue(rel.startswith("v2b_real_v3_audio/"))
                flac_p = out_dir / rel
                self.assertTrue(flac_p.is_file())
                info = rebuild_pool2_v3._probe_audio_stream_info(path = flac_p)
                self.assertIsNotNone(info)
                self.assertEqual(info["codec"], "flac")
                self.assertEqual(info["sample_rate"], 16000)
                self.assertEqual(info["channels"], 1)

            # 检查 tar 包无宿主机绝对路径泄漏且 sha256 全通
            bundle_path = out_dir / "t88_v3_qgen_bundle.tar"
            self.assertTrue(bundle_path.is_file())
            with tarfile.open(name = bundle_path, mode = "r") as tf:
                names = tf.getnames()
                for name in names:
                    self.assertFalse(name.startswith("/"))
                    self.assertNotIn("..", Path(name).parts)
                self.assertIn("qgen_jobs_v3.jsonl", names)
                self.assertIn("quota_plan_v3.json", names)
                self.assertIn("exclude_sample_ids.json", names)
                self.assertIn("sha256sums.txt", names)
                jobs_text = tf.extractfile(member = "qgen_jobs_v3.jsonl").read().decode(encoding = "utf-8")
                quota_text = tf.extractfile(member = "quota_plan_v3.json").read().decode(encoding = "utf-8")
                for blob in (jobs_text, quota_text):
                    self.assertNotIn(str(root.resolve()), blob)
                    self.assertNotIn("/home/", blob)
                    self.assertNotIn("/mnt/", blob)
                    self.assertNotIn("/tmp/", blob)

            sha_lines = (out_dir / "sha256sums.txt").read_text(encoding = "utf-8").strip().splitlines()
            self.assertGreaterEqual(len(sha_lines), 3 + len(v2b_jobs))
            for line in sha_lines:
                expected_hex, rel_str = line.split(sep = "  ", maxsplit = 1)
                self.assertFalse(Path(rel_str).is_absolute())
                actual_hex = hashlib.sha256(data = (out_dir / rel_str).read_bytes()).hexdigest()
                self.assertEqual(actual_hex, expected_hex)

    def test_real_exclude_json_schema_parsing(self):
        if not REAL_EXCLUDE_JSON.is_file():
            self.skipTest(reason = "真实 exclude_sample_ids.json 不存在")
        ids = rebuild_pool2_v3._load_exclude_sample_ids(path = REAL_EXCLUDE_JSON)
        self.assertEqual(len(ids), 500)

    def test_generate_candidates_dry_run_no_vllm_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs_path = root / "qgen_jobs_v3.jsonl"
            write_jsonl(
                path = jobs_path,
                rows = [
                    {
                        "slot_id": "t88v3-ttschat-zh-001",
                        "source_kind": "tts_free_chat",
                        "pool": 2,
                        "lang": "zh",
                        "thinking": False,
                        "is_buffer": False,
                        "needs_tts": True,
                        "meta_prompt": "dummy zh prompt",
                    },
                    {
                        "slot_id": "t88v3-ttsstem-en-001",
                        "source_kind": "tts_stem_oral",
                        "pool": 2,
                        "lang": "en",
                        "thinking": True,
                        "is_buffer": False,
                        "needs_tts": True,
                        "meta_prompt": "dummy en prompt",
                    },
                    {
                        "slot_id": "t88v3-v2b-th-001",
                        "source_kind": "v2b_real",
                        "pool": 2,
                        "lang": "th",
                        "thinking": False,
                        "is_buffer": False,
                        "needs_tts": False,
                        "audio_rel_path": "v2b_real_v3_audio/t88v3-v2b-th-001.flac",
                        "duration_s": 10.5,
                        "transcript": "เมื่อเช้านี้ฝนตกหนักมากทำให้การจราจรบนถนนสายหลักติดขัดเป็นเวลานาน",
                        "meta_prompt": "dummy th prompt",
                    },
                ],
            )
            out_jsonl = root / "cands" / "qgen_candidates_v3.jsonl"

            real_import = builtins.__import__

            def _block_vllm(name, *args, **kwargs):
                if name == "vllm" or name.startswith("vllm."):
                    raise AssertionError("dry-run 模式严禁导入 vllm")
                return real_import(name, *args, **kwargs)

            with mock.patch.object(target = builtins, attribute = "__import__", side_effect = _block_vllm):
                ret = rebuild_pool2_v3.main(
                    argv = [
                        "generate-candidates",
                        "--jobs-jsonl", str(jobs_path),
                        "--model-dir", "nonexistent-model-dir-for-dry-run",
                        "--out-jsonl", str(out_jsonl),
                        "--num-candidates", "3",
                        "--dry-run",
                    ]
                )
            self.assertEqual(ret, 0)
            rows = read_jsonl(path = out_jsonl)
            self.assertEqual(len(rows), 3)
            for row in rows:
                self.assertEqual(len(row["candidates"]), 3)
                self.assertEqual(row["num_passed"], 3)
                self.assertTrue(row["any_passed"])
                for cand in row["candidates"]:
                    self.assertTrue(cand["passed"])
                    self.assertIsNone(cand["rule_problem"])
                    self.assertTrue(len(cand["text"]) > 0)

            summary = json.loads(s = (out_jsonl.parent / "summary.json").read_text(encoding = "utf-8"))
            self.assertTrue(summary["dry_run"])
            self.assertEqual(summary["num_slots"], 3)
            self.assertEqual(summary["total_candidates"], 9)
            self.assertEqual(summary["total_passed"], 9)
            self.assertEqual(summary["slot_pass_rate"], 1.0)

    def test_generate_candidates_mocked_vllm_and_rule_filtering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs_path = root / "qgen_jobs_v3.jsonl"
            write_jsonl(
                path = jobs_path,
                rows = [
                    {
                        "slot_id": "t88v3-ttsstem-en-001",
                        "source_kind": "tts_stem_oral",
                        "pool": 2,
                        "lang": "en",
                        "thinking": False,
                        "is_buffer": False,
                        "needs_tts": True,
                        "meta_prompt": "Ask a spoken physics question.",
                    },
                ],
            )
            out_jsonl = root / "mock_cands.jsonl"
            captured: dict = {}

            class _FakeTokenizer:
                def apply_chat_template(
                    self,
                    conversation,
                    tokenize = False,
                    add_generation_prompt = True,
                    enable_thinking = False,
                ):
                    captured["enable_thinking"] = enable_thinking
                    return f"<user>{conversation[0]['content']}</user>"

            class _FakeSamplingParams:
                def __init__(self, **kwargs):
                    captured["sampling_params"] = kwargs

            class _FakeLLM:
                def __init__(self, **kwargs):
                    captured["llm_kwargs"] = kwargs

                def generate(self, prompts, sampling_params):
                    captured["prompts"] = prompts
                    return [
                        SimpleNamespace(
                            outputs = [
                                SimpleNamespace(text = "Question: Why do magnets pull iron?", finish_reason = "stop"),
                                SimpleNamespace(text = "Why does a cold glass fog up on a humid summer afternoon?", finish_reason = "stop"),
                            ]
                        )
                    ]

            fake_vllm = SimpleNamespace(LLM = _FakeLLM, SamplingParams = _FakeSamplingParams)
            with (
                mock.patch.dict(in_dict = sys.modules, values = {"vllm": fake_vllm}),
                mock.patch.object(
                    target = rebuild_pool2_v3,
                    attribute = "_load_checked_tokenizer",
                    return_value = _FakeTokenizer(),
                ),
            ):
                summary = rebuild_pool2_v3.generate_candidates(
                    jobs_jsonl = jobs_path,
                    model_dir = "Qwen/Qwen3.5-2B",
                    out_jsonl = out_jsonl,
                    num_candidates = 2,
                    dry_run = False,
                )

            self.assertFalse(captured["enable_thinking"])
            self.assertEqual(captured["sampling_params"]["n"], 2)
            self.assertEqual(summary["total_candidates"], 2)
            self.assertEqual(summary["total_passed"], 1)
            self.assertEqual(summary["reject_reasons"], {"meta_header": 1})
            rows = read_jsonl(path = out_jsonl)
            self.assertEqual(rows[0]["candidates"][0]["rule_problem"], "meta_header")
            self.assertFalse(rows[0]["candidates"][0]["passed"])
            self.assertTrue(rows[0]["candidates"][1]["passed"])

    def test_make_tts_jobs_and_build_extra_manifest_prepare_t88_compatible(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v2b_audio_root = root / "v2b_real_v3_audio"
            tts_audio_dir = root / "tts_out"
            v2b_flac = _write_tone_flac(path = v2b_audio_root / "t88v3-v2b-en-001.flac", seconds = 9.5)
            tts_fc_flac = _write_tone_flac(path = tts_audio_dir / "t88v3-ttschat-zh-001.flac", seconds = 3.2)
            tts_stem_flac = _write_tone_flac(path = tts_audio_dir / "t88v3-ttsstem-en-001.flac", seconds = 4.1)

            selected_path = root / "selected.jsonl"
            selected_rows = [
                {
                    "slot_id": "t88v3-ttschat-zh-001",
                    "source_kind": "tts_free_chat",
                    "lang": "zh",
                    "thinking": False,
                    "needs_tts": True,
                    "question": "如果做番茄炒蛋时想让鸡蛋更嫩滑，火候应该怎么掌握？",
                    "everyday_domain": "cooking",
                },
                {
                    "slot_id": "t88v3-ttsstem-en-001",
                    "source_kind": "tts_stem_oral",
                    "lang": "en",
                    "thinking": True,
                    "needs_tts": True,
                    "question": "Why does a closed loop magnetic flux change induce an opposing current?",
                    "subject": "physics",
                    "topic_id": "phys_faraday_eddy",
                    "difficulty": "undergrad_core",
                },
                {
                    "slot_id": "t88v3-v2b-en-001",
                    "source_kind": "v2b_real",
                    "lang": "en",
                    "thinking": True,
                    "needs_tts": False,
                    "v2b_sample_id": "v2b-en-human-1",
                    "audio_rel_path": "v2b_real_v3_audio/t88v3-v2b-en-001.flac",
                    "duration_s": 9.5,
                    "transcript": "During the autumn festival volunteers prepared warm soup for neighbors along the main avenue.",
                    "question": "What did the volunteers prepare for neighbors during the autumn festival?",
                },
            ]
            write_jsonl(path = selected_path, rows = selected_rows)

            # 1. make-tts-jobs
            tts_jobs_path = root / "tts_jobs_v3.jsonl"
            ret_tts = rebuild_pool2_v3.main(
                argv = [
                    "make-tts-jobs",
                    "--selected-jsonl", str(selected_path),
                    "--out-jsonl", str(tts_jobs_path),
                    "--seed", "8803",
                ]
            )
            self.assertEqual(ret_tts, 0)
            tts_jobs = read_jsonl(path = tts_jobs_path)
            self.assertEqual(len(tts_jobs), 2)
            self.assertEqual([r["sample_id"] for r in tts_jobs], ["t88v3-ttschat-zh-001", "t88v3-ttsstem-en-001"])
            for job in tts_jobs:
                self.assertIn("sample_id", job)
                self.assertIn("text", job)
                self.assertIn("lang", job)
                self.assertIsInstance(job["seed"], int)

            # 2. 模拟 OmniVoice results.jsonl + 执行 build-extra-manifest
            tts_results_path = tts_audio_dir / "results.jsonl"
            write_jsonl(
                path = tts_results_path,
                rows = [
                    {
                        "sample_id": "t88v3-ttschat-zh-001",
                        "lang": "zh",
                        "text": selected_rows[0]["question"],
                        "audio_path": str(tts_fc_flac),
                        "duration_s": 3.2,
                        "status": "ok",
                    },
                    {
                        "sample_id": "t88v3-ttsstem-en-001",
                        "lang": "en",
                        "text": selected_rows[1]["question"],
                        "audio_path": str(tts_stem_flac),
                        "duration_s": 4.1,
                        "status": "ok",
                    },
                ],
            )

            extra_manifest_path = root / "extra_audio_manifest_v3.jsonl"
            ret_build = rebuild_pool2_v3.main(
                argv = [
                    "build-extra-manifest",
                    "--selected-jsonl", str(selected_path),
                    "--tts-results-jsonl", str(tts_results_path),
                    "--v2b-audio-root", str(v2b_audio_root),
                    "--out-jsonl", str(extra_manifest_path),
                ]
            )
            self.assertEqual(ret_build, 0)

            manifest_rows = read_jsonl(path = extra_manifest_path)
            self.assertEqual(len(manifest_rows), 3)
            for row in manifest_rows:
                self.assertEqual(row["pool"], 2)
                self.assertEqual(row["modality"], "audio")
                self.assertIsNone(row["system"])
                self.assertIsNone(row["teacher_system"])
                self.assertTrue(Path(row["audio_path"]).is_file())
                self.assertGreater(row["duration_s"], 0.5)
                self.assertTrue(len(row["transcript"]) > 0)
                self.assertTrue(len(row["question"]) > 0)
                validate_student_content(content = row["student_content"], modality = "audio")
                validate_teacher_content(content = row["teacher_content"])
                self.assertEqual(content_modalities(content = row["student_content"]), {"audio"})

            # 3. 与 prepare_t88.py 完全兼容校验（端到端跑 prepare_t88.prepare_prompts）
            t88_out_dir = root / "t88_prompts_out"
            t88_summary = prepare_t88.prepare_prompts(
                reuse_t84_rounds = extra_manifest_path,
                out_dir = t88_out_dir,
                teacher_prompt_style = "clean_v2",
            )
            self.assertEqual(t88_summary["total_prompts"], 3)
            self.assertEqual(t88_summary["chat_prompts"], 3)
            t88_prompts = read_jsonl(path = t88_out_dir / "prompts.jsonl")
            by_sid = {r["sample_id"]: r for r in t88_prompts}
            # v2b_real 在 clean_v2 下应被包裹 "What you heard:"
            v2b_prompt = by_sid["t88v3-v2b-en-001"]
            self.assertIn("What you heard:", v2b_prompt["teacher_content"][0]["text"])
            self.assertEqual(Path(v2b_prompt["audio_path"]).resolve(), v2b_flac.resolve())
            # tts_free_chat / tts_stem_oral 教师内容应直接为纯文本问句
            self.assertEqual(by_sid["t88v3-ttschat-zh-001"]["teacher_content"][0]["text"], selected_rows[0]["question"])
            self.assertEqual(by_sid["t88v3-ttsstem-en-001"]["teacher_content"][0]["text"], selected_rows[1]["question"])

            # 4. 异常拦截校验：重复 sample_id、缺失 text、时长过短
            dup_path = root / "dup.jsonl"
            write_jsonl(path = dup_path, rows = [selected_rows[0], selected_rows[0]])
            with self.assertRaises(ValueError):
                rebuild_pool2_v3.build_extra_manifest(
                    selected_jsonl = dup_path,
                    out_jsonl = root / "dup_out.jsonl",
                    tts_results_jsonl = tts_results_path,
                )

            empty_q_path = root / "empty_q.jsonl"
            write_jsonl(path = empty_q_path, rows = [{**selected_rows[0], "question": "   "}])
            with self.assertRaises(ValueError):
                rebuild_pool2_v3.build_extra_manifest(
                    selected_jsonl = empty_q_path,
                    out_jsonl = root / "empty_q_out.jsonl",
                    tts_results_jsonl = tts_results_path,
                )

            short_tts_path = root / "short_tts.jsonl"
            write_jsonl(
                path = short_tts_path,
                rows = [
                    {
                        "sample_id": "t88v3-ttschat-zh-001",
                        "audio_path": str(tts_fc_flac),
                        "duration_s": 0.3,
                        "status": "ok",
                    }
                ],
            )
            single_tts_sel = root / "single_tts.jsonl"
            write_jsonl(path = single_tts_sel, rows = [selected_rows[0]])
            with self.assertRaises(ValueError):
                rebuild_pool2_v3.build_extra_manifest(
                    selected_jsonl = single_tts_sel,
                    out_jsonl = root / "short_out.jsonl",
                    tts_results_jsonl = short_tts_path,
                )

    def test_tts_paralinguistic_dual_engine_jobs_and_multi_results_manifest(self):
        self.assertEqual(rebuild_pool2_v3.SOURCE_KIND_ALIASES["tts_paralinguistic"], "tts_paralinguistic")
        self.assertEqual(rebuild_pool2_v3.SOURCE_KIND_ALIASES["tts_paralinguistic_v3"], "tts_paralinguistic")
        self.assertEqual(
            rebuild_pool2_v3.JOB_GROUP_BY_SOURCE_KIND["tts_paralinguistic"],
            "tts_paralinguistic_v3",
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            omni_dir = root / "omni_out"
            qwen3_dir = root / "qwen3_out"
            fc_flac = _write_tone_flac(path = omni_dir / "p2-fc-zh.flac", seconds = 3.0)
            para_en_flac = _write_tone_flac(path = omni_dir / "p2-para-en.flac", seconds = 3.5)
            para_ja_flac = _write_tone_flac(path = omni_dir / "p2-para-ja.flac", seconds = 3.2)
            para_zh_flac = _write_tone_flac(path = qwen3_dir / "p2-para-zh.flac", seconds = 4.2)

            selected_rows = [
                {
                    "slot_id": "p2-fc-zh",
                    "source_kind": "tts_free_chat",
                    "lang": "zh",
                    "thinking": False,
                    "question": "晚上睡前喝温牛奶真的有助于入睡吗？",
                },
                {
                    "slot_id": "p2-para-zh",
                    "source_kind": "tts_paralinguistic",
                    "lang": "zh",
                    "thinking": True,
                    "paralinguistic_category": "asmr_whisper",
                    "tts_engine": "qwen3_tts",
                    "tts_instruct": "极轻柔的温柔耳语，略带气声，语速非常缓慢",
                    "acoustic_desc": "轻柔缓慢的温柔耳语，带有明显气声",
                    "script": "夜深了，外面很安静，把肩放松下来，慢慢呼吸就好。",
                    "question": "说话人的声音听起来是什么风格？这段话想传达什么感觉？",
                },
                {
                    "slot_id": "p2-para-en",
                    "source_kind": "tts_paralinguistic_v3",
                    "lang": "en",
                    "thinking": False,
                    "paralinguistic_category": "sarcastic_tone",
                    "tts_engine": "omnivoice",
                    "tts_instruct": "Dry, slow sarcastic tone with a skeptical edge",
                    "tts_speed": 0.82,
                    "acoustic_desc": "dry, slow sarcastic tone",
                    "script": "Oh wonderful, another last-minute meeting right before Friday evening.",
                    "question": "Is the speaker genuinely excited about the meeting, or being sarcastic?",
                },
                {
                    "slot_id": "p2-para-ja",
                    "source_kind": "tts_paralinguistic",
                    "lang": "ja",
                    "thinking": False,
                    "paralinguistic_category": "gentle_whisper",
                    "tts_engine": "omnivoice",
                    "tts_instruct": "優しいささやき声",
                    "acoustic_desc": "優しく落ち着いたささやき声",
                    "transcript": "大丈夫、今日はもうゆっくり休んでね。",
                    "question": "話し手はどんな気持ちで語りかけていますか？",
                },
            ]
            selected_path = root / "selected_para.jsonl"
            write_jsonl(path = selected_path, rows = selected_rows)

            # 1. make_tts_jobs 默认将 qwen3_tts 写到 out_jsonl 同目录的 qwen3_tts_jobs_v3.jsonl
            omni_jobs_path = root / "jobs" / "tts_jobs_v3.jsonl"
            stats_default = rebuild_pool2_v3.make_tts_jobs(
                selected_jsonl = selected_path,
                out_jsonl = omni_jobs_path,
                seed = 8803,
            )
            default_qwen3_path = omni_jobs_path.parent / "qwen3_tts_jobs_v3.jsonl"
            self.assertEqual(stats_default["omnivoice_jobs"], 3)
            self.assertEqual(stats_default["qwen3_tts_jobs"], 1)
            self.assertEqual(stats_default["n_jobs"], 4)
            self.assertEqual(stats_default["tts_jobs"], 4)
            self.assertEqual(stats_default["out_jsonl"], str(omni_jobs_path))
            self.assertEqual(stats_default["qwen3_out_jsonl"], str(default_qwen3_path))
            self.assertTrue(default_qwen3_path.is_file())

            # 2. CLI --qwen3-out-jsonl 显式指定路径
            custom_qwen3_path = root / "custom_qwen3_jobs.jsonl"
            ret_make = rebuild_pool2_v3.main(
                argv = [
                    "make-tts-jobs",
                    "--selected-jsonl", str(selected_path),
                    "--out-jsonl", str(omni_jobs_path),
                    "--qwen3-out-jsonl", str(custom_qwen3_path),
                    "--seed", "8803",
                ]
            )
            self.assertEqual(ret_make, 0)

            omni_jobs = {r["sample_id"]: r for r in read_jsonl(path = omni_jobs_path)}
            qwen3_jobs = {r["sample_id"]: r for r in read_jsonl(path = custom_qwen3_path)}

            self.assertEqual(set(omni_jobs.keys()), {"p2-fc-zh", "p2-para-en", "p2-para-ja"})
            self.assertEqual(set(qwen3_jobs.keys()), {"p2-para-zh"})

            # 严禁将 question 当作 tts_paralinguistic 朗读文本
            q_job = qwen3_jobs["p2-para-zh"]
            self.assertEqual(q_job["text"], selected_rows[1]["script"])
            self.assertNotEqual(q_job["text"], selected_rows[1]["question"])
            self.assertEqual(q_job["mode"], "voice_design")
            self.assertEqual(q_job["instruct"], selected_rows[1]["tts_instruct"])
            self.assertEqual(q_job["paralinguistic_category"], "asmr_whisper")
            self.assertEqual(q_job["slot_id"], "p2-para-zh")
            self.assertIsInstance(q_job["seed"], int)

            en_job = omni_jobs["p2-para-en"]
            self.assertEqual(en_job["text"], selected_rows[2]["script"])
            self.assertNotEqual(en_job["text"], selected_rows[2]["question"])
            self.assertEqual(en_job["instruct"], selected_rows[2]["tts_instruct"])
            self.assertAlmostEqual(en_job["speed"], 0.82, places = 4)
            self.assertEqual(en_job["paralinguistic_category"], "sarcastic_tone")

            ja_job = omni_jobs["p2-para-ja"]
            self.assertEqual(ja_job["text"], selected_rows[3]["transcript"])
            self.assertNotIn("speed", ja_job)

            # tts_free_chat 保持原样读 question
            self.assertEqual(omni_jobs["p2-fc-zh"]["text"], selected_rows[0]["question"])

            # 3. 两个不同目录的 results.jsonl（含相对 audio_path）经 CLI 多次 --tts-results-jsonl 合并
            omni_results = omni_dir / "results.jsonl"
            write_jsonl(
                path = omni_results,
                rows = [
                    {"sample_id": "p2-fc-zh", "audio_path": fc_flac.name, "duration_s": 3.0, "status": "ok"},
                    {"sample_id": "p2-para-en", "audio_path": para_en_flac.name, "duration_s": 3.5, "status": "ok"},
                    {"sample_id": "p2-para-ja", "audio_path": para_ja_flac.name, "duration_s": 3.2, "status": "ok"},
                ],
            )
            qwen3_results = qwen3_dir / "results.jsonl"
            write_jsonl(
                path = qwen3_results,
                rows = [
                    {"sample_id": "p2-para-zh", "audio_path": para_zh_flac.name, "duration_s": 4.2, "status": "ok"},
                ],
            )

            extra_manifest_path = root / "extra_para_manifest.jsonl"
            ret_build = rebuild_pool2_v3.main(
                argv = [
                    "build-extra-manifest",
                    "--selected-jsonl", str(selected_path),
                    "--tts-results-jsonl", str(omni_results),
                    "--tts-results-jsonl", str(qwen3_results),
                    "--out-jsonl", str(extra_manifest_path),
                ]
            )
            self.assertEqual(ret_build, 0)

            built = {r["sample_id"]: r for r in read_jsonl(path = extra_manifest_path)}
            self.assertEqual(len(built), 4)

            zh_row = built["p2-para-zh"]
            self.assertEqual(Path(zh_row["audio_path"]).resolve(), para_zh_flac.resolve())
            self.assertEqual(zh_row["transcript"], selected_rows[1]["script"])
            self.assertEqual(zh_row["source_transcript"], selected_rows[1]["script"])
            self.assertEqual(len(zh_row["student_content"]), 2)
            self.assertEqual(zh_row["student_content"][0]["type"], "audio")
            self.assertEqual(zh_row["student_content"][1], {"type": "text", "text": selected_rows[1]["question"]})
            self.assertEqual(
                zh_row["teacher_content"],
                [{"type": "text", "text": f"{selected_rows[1]['script']}\n\n{selected_rows[1]['question']}"}],
            )
            self.assertEqual(zh_row["acoustic_desc"], selected_rows[1]["acoustic_desc"])
            self.assertEqual(zh_row["paralinguistic_category"], "asmr_whisper")
            self.assertEqual(zh_row["tts_engine"], "qwen3_tts")
            self.assertEqual(zh_row["tts_instruct"], selected_rows[1]["tts_instruct"])

            en_row = built["p2-para-en"]
            self.assertEqual(Path(en_row["audio_path"]).resolve(), para_en_flac.resolve())
            self.assertEqual(en_row["source_kind"], "tts_paralinguistic")
            self.assertEqual(en_row["tts_engine"], "omnivoice")
            self.assertAlmostEqual(en_row["tts_speed"], 0.82, places = 4)

            # 4. 端到端喂给 prepare_t88.prepare_prompts 验证教师自然听者声学提示
            t88_out = root / "t88_para_prompts"
            prepare_t88.prepare_prompts(
                reuse_t84_rounds = extra_manifest_path,
                out_dir = t88_out,
                teacher_prompt_style = "clean_v3",
            )
            prompts_by_sid = {r["sample_id"]: r for r in read_jsonl(path = t88_out / "prompts.jsonl")}
            self.assertEqual(
                prompts_by_sid["p2-para-zh"]["teacher_system"],
                prepare_t88._CLEAN_V3_SYS_POOL2_PARALINGUISTIC["zh"],
            )
            self.assertEqual(
                prompts_by_sid["p2-para-zh"]["teacher_content"][0]["text"],
                f"你听到的声音（{selected_rows[1]['acoustic_desc']}）：\n{selected_rows[1]['script']}\n\n{selected_rows[1]['question']}",
            )
            self.assertEqual(
                prompts_by_sid["p2-para-en"]["teacher_system"],
                prepare_t88._CLEAN_V3_SYS_POOL2_PARALINGUISTIC["en"],
            )
            self.assertEqual(
                prompts_by_sid["p2-para-en"]["teacher_content"][0]["text"],
                f"What you heard ({selected_rows[2]['acoustic_desc']}):\n{selected_rows[2]['script']}\n\n{selected_rows[2]['question']}",
            )
            self.assertEqual(
                prompts_by_sid["p2-para-ja"]["teacher_system"],
                prepare_t88._CLEAN_V3_SYS_POOL2_PARALINGUISTIC["ja"],
            )
            self.assertEqual(
                prompts_by_sid["p2-para-ja"]["teacher_content"][0]["text"],
                f"聞こえた声（{selected_rows[3]['acoustic_desc']}）：\n{selected_rows[3]['transcript']}\n\n{selected_rows[3]['question']}",
            )


if __name__ == "__main__":
    unittest.main()
