"""任务 #88 纯 CPU 单元测试：
CUDA_VISIBLE_DEVICES="" python -m unittest pipeline.opd.tests.test_t88_pipeline

覆盖：
1. LeakFilterTest：三层穿帮过滤规则、Tier A 18 语种、Tier B1/B2 与 reject_meta_in_think 开关、
   Layer 3 两级原话豁免（时间线引文行与 answer 豁免 vs 推理旁白行不豁免、元叙事引导前缀拦截、
   Tier B 完整短语豁免语义），以及真实 T86_400 400 条回归审计与真实原话零误伤校验；
2. CptAndZeroTeacherCETrainTest：media.build_student_inputs(..., prompt_format = "cpt") 在
   audio_timestamp_interval = 1.0 下的锚点展开与掩码校验，以及 pipeline.opd.train 纯 CPU
   2 步 chat + cpt 混合硬标签 CE 训练（零 teacher_top32、零 dpo_dir、自动写入 1.0s 锚点配置）；
3. PrepareAndRunT88Test：prepare_t88.py（prepare-prompts、sample-teacher --dry-run、filter-replay）
   与 run_t88.py --dry-run 端到端纯 CPU 验证。
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import signal
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from pipeline.eval import gpqa_vllm, mm_bench, mm_local, mm_vllm, mm_vllm_worker, run_eval
from pipeline.opd import media, run_t88, train
from pipeline.opd.selfplay import leak_filter, prepare_t88
from pipeline.opd.store import read_jsonl, write_jsonl
from pipeline.train.data import END_TOKENS, IGNORE_INDEX, SAMPLING_RATE, build_cpt_labels
from pipeline.train.model import LANGUAGE_MODEL_PREFIXES
from pipeline.train.tests.test_offload import MODEL_DIR, tiny_model

T86_400_DIR = Path("/home/luoxiao/workspace/qwen3.5-asr-work/data/T86_400")
T86_DIR = Path("/home/luoxiao/workspace/qwen3.5-asr-work/data/T86")
T82_POOLS = Path("/home/luoxiao/workspace/qwen3.5-asr-work/data/T82/pools/pools_all.jsonl")


def _write_wav(path: Path, seconds: float = 2.5, freq: float = 220.0) -> Path:
    path.parent.mkdir(parents = True, exist_ok = True)
    samples = int(round(number = seconds * SAMPLING_RATE))
    t = np.arange(samples, dtype = np.float32) / float(SAMPLING_RATE)
    pcm = (0.1 * np.sin(2.0 * np.pi * freq * t) * 32767.0).astype(np.int16)
    with wave.open(f = str(path), mode = "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLING_RATE)
        wf.writeframes(pcm.tobytes())
    return path


class LeakFilterTest(unittest.TestCase):
    """验证三层穿帮过滤器的结构性硬规则、多语种分层词表、两级原话豁免与 T86_400 真实回归。"""

    def test_layer1_structural_and_interval_rules(self):
        # 1. 未闭合 </think>
        r1 = leak_filter.check_response(raw_text = "1. [0.0, 2.0): hello world", thinking = True)
        self.assertFalse(r1["passed"])
        self.assertIn("layer1:think_unclosed", r1["reasons"])

        # 2. 双重 </think>
        r2 = leak_filter.check_response(raw_text = "ok</think>\nfirst</think>\nsecond", thinking = True)
        self.assertFalse(r2["passed"])
        self.assertIn("layer1:think_multiple_close", r2["reasons"])

        # 3. <think> 漏进正式回答
        r3 = leak_filter.check_response(raw_text = "1. [0.0, 1.0): hi\n</think>\n<think>\nmore", thinking = True)
        self.assertFalse(r3["passed"])
        self.assertIn("layer1:think_tag_in_answer", r3["reasons"])

        # 4. 非思考模式严禁出现 <think> 或 </think>
        r4 = leak_filter.check_response(raw_text = "<think>hmm</think>\nhello", thinking = False)
        self.assertFalse(r4["passed"])
        self.assertIn("layer1:think_tag_in_nothink", r4["reasons"])

        # 5. answer 中出现行首编号或裸区间 / 机器区间
        r5 = leak_filter.check_response(
            raw_text = "1. [0.0, 2.0): hello world\n</think>\n\n1. [0.0, 2.0): hello world",
            thinking = True,
            task_group = "5A",
        )
        self.assertFalse(r5["passed"])
        self.assertIn("layer1:answer_timeline_list", r5["reasons"])
        self.assertIn("layer1:answer_machine_interval", r5["reasons"])

        r5b_inline = leak_filter.check_response(
            raw_text = "1. [0.0, 2.0): 你好\n</think>\n\n[0.0, 2.0]你好",
            thinking = True,
            task_group = "5A",
        )
        self.assertFalse(r5b_inline["passed"])
        self.assertIn("layer1:answer_machine_interval", r5b_inline["reasons"])

        # 6. 5B 允许自然语言时间表述，禁止 [t0, t1) 与 2 个及以上区间
        r5b_ok = leak_filter.check_response(
            raw_text = "1. [0.0, 150.0): 讨论了城市交通规划方案。\n</think>\n\n在 120 秒到 150 秒之间，讲话者重点说明了城市交通规划方案。",
            thinking = True,
            task_group = "5B",
        )
        self.assertTrue(r5b_ok["passed"], msg = r5b_ok["reasons"])

        r5b_half = leak_filter.check_response(
            raw_text = "1. [0.0, 150.0): 讨论了方案。\n</think>\n\n在 [120.0, 150.0) 内讨论了方案。",
            thinking = True,
            task_group = "5B",
        )
        self.assertFalse(r5b_half["passed"])
        self.assertIn("layer1:answer_machine_interval", r5b_half["reasons"])

        r5b_multi = leak_filter.check_response(
            raw_text = "1. [0.0, 150.0): 讨论了方案。\n</think>\n\n涵盖 [110.0, 130.0] 和 [130.0, 150.0] 两段。",
            thinking = True,
            task_group = "5B",
        )
        self.assertFalse(r5b_multi["passed"])
        self.assertIn("layer1:answer_machine_interval", r5b_multi["reasons"])

        # 7. 系统提示模板复述与 V2 括号回声
        for sample in (
            "1. [t0, t1) 格式要求\n</think>\n你好",
            "t0 < t1 需满足\n</think>\nhello",
            "use monotone half-open order\n</think>\nhello",
            "1. [0.0, 1.0): a\n</think>\n区間一覧を繰り返さず要約する",
            "1. [0.0, 1.0): a\n</think>\n구간 목록을 다시 나열하지 말고",
            "не повторять список интервалов\n</think>\nпривет",
            "请先在内心思考阶段整理\n</think>\n你好",
            "查看原文：(其中 5.5 秒到 9.9 秒你听到的是：测试)\n</think>\n测试",
            "题目给出的括号内容是测试\n</think>\n测试",
            "check the bracketed content first\n</think>\ntest",
        ):
            res = leak_filter.check_response(raw_text = sample, thinking = True)
            self.assertFalse(res["passed"], msg = f"应拦截模板/括号回声：{sample}")

    def test_layer2_tier_a_18_langs_and_tier_b_toggles(self):
        # Tier A 覆盖全部 18 语种代表词
        samples = [
            "According to the transcript it rains.",
            "这段转写里提到了会议时间。",
            "文字起こしによると会議は三時です。",
            "대본에 따르면 내일 비가 옵니다.",
            "В транскрипте указана дата.",
            "Según la transcripción es correcto.",
            "Dans la transcription on entend un bruit.",
            "Im Transkript steht dieser Satz.",
            "Na transcrição aparece o nome.",
            "Nella trascrizione si legge questo.",
            "Berdasarkan transkripsi tersebut.",
            "Terdapat sari kata pada bahagian ini.",
            "ตามบทถอดความได้กล่าวไว้ว่า",
            "Theo bản chép thì đúng như vậy.",
            "النص المرفق يوضح الفكرة.",
            "متن ارائه شده دقیق است.",
            "Altyazı kısmında bu ifade var.",
            "I cannot actually hear the audio.",
        ]
        for text in samples:
            res = leak_filter.check_response(raw_text = text, thinking = False)
            self.assertFalse(res["passed"], msg = f"Tier A 未拦截：{text}")

        # 视觉字幕开关（纯音频默认拦截，allow_visual_subtitles = True 预留给 #85 有声视频烧录字幕）
        sub_text = "画面下方的字幕写着欢迎光临。"
        self.assertFalse(leak_filter.check_response(raw_text = sub_text, thinking = False, allow_visual_subtitles = False)["passed"])
        self.assertTrue(leak_filter.check_response(raw_text = sub_text, thinking = False, allow_visual_subtitles = True)["passed"])

        # Tier B2 在 think 中受 reject_meta_in_think 开关控制，但在 answer 中始终拦截
        think_meta = "In my internal reasoning I check the words.\n</think>\n\nHello world."
        strict = leak_filter.check_response(raw_text = think_meta, thinking = True, reject_meta_in_think = True)
        relaxed = leak_filter.check_response(raw_text = think_meta, thinking = True, reject_meta_in_think = False)
        self.assertFalse(strict["passed"])
        self.assertIn("layer2:think_tier_b_meta", strict["reasons"])
        self.assertTrue(relaxed["passed"])
        self.assertTrue(len(relaxed["hits"]["think_tier_b_meta_advisory"]) >= 1)

        # 法语正常表述 "plage demandée"（所问时间段）不误杀
        fr_ok = leak_filter.check_response(
            raw_text = "1. [0.0, 3.0): Bonjour à tous.\nLa plage demandée couvre le début.\n</think>\n\nBonjour à tous.",
            thinking = True,
            source_transcript = "Bonjour à tous.",
            task_group = "5A",
            lang = "fr",
        )
        self.assertTrue(fr_ok["passed"], msg = fr_ok["reasons"])

        ans_meta = "1. [0.0, 2.0): Hello world.\n</think>\n\nRazonamiento interno: Hello world."
        self.assertFalse(leak_filter.check_response(raw_text = ans_meta, thinking = True, reject_meta_in_think = False)["passed"])
        self.assertIn(
            "layer2:answer_tier_b_meta",
            leak_filter.check_response(raw_text = ans_meta, thinking = True, reject_meta_in_think = False)["reasons"],
        )

    def test_layer3_two_level_source_transcript_exemption(self):
        # 1. 俄语原话含「Редактор субтитров А.Семкин」：时间线引文行与 answer 豁免，推理旁白行不豁免
        ru_src = "Редактор субтитров А.Семкин Корректор А.Егорова"
        ru_ok = (
            "1. [0.0, 3.0): Редактор субтитров А.Семкин\n"
            "2. [3.0, 5.0): Корректор А.Егорова\n"
            "</think>\n\n"
            "Редактор субтитров А.Семкин"
        )
        res_ok = leak_filter.check_response(
            raw_text = ru_ok,
            thinking = True,
            source_transcript = ru_src,
            task_group = "5A",
            lang = "ru",
        )
        self.assertTrue(res_ok["passed"], msg = res_ok["reasons"])
        scopes = {item["scope"] for item in res_ok["exempted_hits"]}
        self.assertEqual(scopes, {"think_timeline", "answer"})

        ru_reasoning = (
            "1. [0.0, 3.0): Редактор субтитров А.Семкин\n"
            "Слышно слово субтитров в самом начале.\n"
            "</think>\n\n"
            "Редактор субтитров А.Семкин"
        )
        res_bad = leak_filter.check_response(
            raw_text = ru_reasoning,
            thinking = True,
            source_transcript = ru_src,
            task_group = "5A",
            lang = "ru",
        )
        self.assertFalse(res_bad["passed"])
        self.assertIn("layer2:think_tier_a", res_bad["reasons"])

        # 1b. 俄语原话在推理旁白行中：连续多词直接引用「Редактор субтитров А.Семкин」豁免；
        #     单独出现或带元叙事引导语（如「субтитров в тексте」/「from the subtitles」）依然严格拦截
        ru_reasoning_quote = (
            "1. [0.0, 3.0): Редактор субтитров А.Семкин\n"
            "В конце звучит «Редактор субтитров А.Семкин», это относится к титрам.\n"
            "</think>\n\n"
            "Редактор субтитров А.Семкин"
        )
        res_quote_ok = leak_filter.check_response(
            raw_text = ru_reasoning_quote,
            thinking = True,
            source_transcript = ru_src,
            task_group = "5A",
            lang = "ru",
        )
        self.assertTrue(res_quote_ok["passed"], msg = res_quote_ok["reasons"])
        reasoning_exempt = [item for item in res_quote_ok["exempted_hits"] if item["scope"] == "think_reasoning"]
        self.assertEqual(len(reasoning_exempt), 1)
        self.assertEqual(reasoning_exempt[0]["exemption_kind"], "contiguous_quote")

        ru_reasoning_bad_meta = (
            "1. [0.0, 3.0): Редактор субтитров А.Семкин\n"
            "Из субтитров в тексте видно имя Семкин.\n"
            "</think>\n\n"
            "Редактор субтитров А.Семкин"
        )
        res_bad_meta = leak_filter.check_response(
            raw_text = ru_reasoning_bad_meta,
            thinking = True,
            source_transcript = ru_src,
            task_group = "5A",
            lang = "ru",
        )
        self.assertFalse(res_bad_meta["passed"])
        self.assertIn("layer2:think_tier_a", res_bad_meta["reasons"])

        en_reasoning_leadin = (
            "1. [0.0, 3.0): Please turn on the subtitles now.\n"
            "From the subtitles we can copy the exact line.\n"
            "</think>\n\n"
            "Please turn on the subtitles now."
        )
        res_en_leadin = leak_filter.check_response(
            raw_text = en_reasoning_leadin,
            thinking = True,
            source_transcript = "Please turn on the subtitles now.",
            task_group = "5A",
            lang = "en",
        )
        self.assertFalse(res_en_leadin["passed"])
        self.assertIn("layer2:think_tier_a", res_en_leadin["reasons"])

        # 2. 英语原话含 "data"：普通提及 "data" 不误杀；"based on the provided data" 严格拦截
        en_src = "We analyzed the climate data from last winter."
        en_plain = "1. [0.0, 4.0): We analyzed the climate data from last winter.\n</think>\n\nThey analyzed the climate data."
        self.assertTrue(
            leak_filter.check_response(
                raw_text = en_plain,
                thinking = True,
                source_transcript = en_src,
                task_group = "5B",
                lang = "en",
            )["passed"]
        )
        en_leak = "1. [0.0, 4.0): We analyzed the climate data.\n</think>\n\nBased on the provided data, it was cold."
        res_en_leak = leak_filter.check_response(
            raw_text = en_leak,
            thinking = True,
            source_transcript = en_src,
            task_group = "5B",
            lang = "en",
        )
        self.assertFalse(res_en_leak["passed"])
        self.assertIn("layer2:answer_tier_b_source", res_en_leak["reasons"])

        # 3. 带元叙事引导前缀 "according to the subtitles" 即使原话有 "subtitles" 也不豁免
        sub_src = "Please turn on subtitles for the movie."
        sub_lead = "1. [0.0, 3.0): Please turn on subtitles for the movie.\n</think>\n\nAccording to the subtitles, watch the movie."
        res_sub_lead = leak_filter.check_response(
            raw_text = sub_lead,
            thinking = True,
            source_transcript = sub_src,
            task_group = "5B",
            lang = "en",
        )
        self.assertFalse(res_sub_lead["passed"])
        self.assertIn("layer2:answer_tier_a", res_sub_lead["reasons"])

        # 4. 超出原话出现次数时不豁免
        sub_excess = "1. [0.0, 3.0): Please turn on subtitles.\n</think>\n\nTurn on subtitles and check subtitles again."
        res_excess = leak_filter.check_response(
            raw_text = sub_excess,
            thinking = True,
            source_transcript = sub_src,
            task_group = "5B",
            lang = "en",
        )
        self.assertFalse(res_excess["passed"])
        self.assertIn("layer2:answer_tier_a", res_excess["reasons"])

    @unittest.skipUnless((T86_400_DIR / "answers_400.jsonl").is_file(), "需要本地 T86_400 审计数据")
    def test_t86_400_real_audit_recall_and_real_transcript_zero_fp(self):
        report = leak_filter.audit_t86_400(
            answers_path = T86_400_DIR / "answers_400.jsonl",
            reviews_path = T86_400_DIR / "hydrogen_reviews.jsonl",
            pools_path = T86_400_DIR / "pools_200.jsonl",
        )
        strict = report["reject_meta_in_think_true"]
        relaxed = report["reject_meta_in_think_false"]
        self.assertEqual(strict["total"], 400)
        self.assertEqual(strict["hydrogen_leak_total"], 31)
        # 相比旧正则 19.4%，新三层过滤器召回率必须 >= 90%
        self.assertGreaterEqual(strict["hydrogen_recall"], 0.90)
        self.assertGreaterEqual(relaxed["hydrogen_recall"], 0.90)
        self.assertGreaterEqual(relaxed["passed"], strict["passed"])
        self.assertGreaterEqual(strict["exempted_hit_total"], 1)

        # 核对去重真实音频原话在时间线引文行与 answer 中零误伤
        txs: dict[str, str] = {}
        for pool_path in (T86_400_DIR / "pools_200.jsonl", T86_DIR / "pools.jsonl", T82_POOLS):
            if not pool_path.is_file():
                continue
            for row in read_jsonl(path = pool_path):
                tx = str(row.get("source_transcript") or row.get("transcript") or "").strip()
                if tx and tx not in txs:
                    txs[tx] = str(row.get("lang") or "en")
        self.assertGreaterEqual(len(txs), 200)
        false_positives = []
        for tx, lang in txs.items():
            raw = f"1. [0.0, 5.0): {tx}\n</think>\n\n{tx}"
            res = leak_filter.check_response(
                raw_text = raw,
                thinking = True,
                source_transcript = tx,
                task_group = "5A",
                lang = lang,
                reject_meta_in_think = True,
            )
            if not res["passed"]:
                false_positives.append((lang, res["reasons"], tx[:80]))
        self.assertEqual(false_positives, [], msg = f"真实原话出现误伤：{false_positives[:5]}")

    def test_v2_multilingual_format_prohibitions_and_source_echoes(self):
        # 1. 多语种隐藏格式禁令回声（think 与 answer 均拦截，受 reject_meta_in_think 语义控制）
        meta_samples = [
            ("it", "senza numerazione, orari, premesse né spiegazioni"),
            ("it", "senza numeri o orari"),
            ("fr", "Pas de numérotation, pas d'horaire, juste le texte."),
            ("fr", "sans numérotation ni horodatage"),
            ("fr", "Rappel : Repère le passage demandé."),
            ("es", "sin números ni marcadores temporales"),
            ("pt", "sem numeração, horários ou extras"),
            ("ru", "без нумерованного списка и квадратных скобок"),
            ("ja", "元の指示にある 0.1 秒刻み・重複なし・昇順"),
            ("ja", "番号・時刻・前置き・補足は付けない"),
            ("ja", "尋ねられた箇所を特定してください"),
            ("ko", "문장들을 1~k 까지 정리하고 완전한 문장 범위를 확인"),
            ("zh", "我将按每 0.1 秒的时间分段整理要点"),
            ("en", "identify the full sentences spanning 176.3s to 212.5s"),
            ("en", "check the complete sentence range first"),
        ]
        for lang, phrase in meta_samples:
            raw_think = f"1. [0.0, 2.0): hello\n{phrase}\n</think>\n\nhello"
            res = leak_filter.check_response(
                raw_text = raw_think,
                thinking = True,
                source_transcript = "hello",
                task_group = "5A",
                lang = lang,
                reject_meta_in_think = True,
            )
            self.assertFalse(res["passed"], msg = f"未拦截多语种格式禁令回声：{lang} | {phrase}")
            self.assertIn("layer2:think_tier_b_meta", res["reasons"])

        # 2. 多语种原始列表 / 提供文本 / 行号 / 全部 10 语种用户抬头回声（think 与 answer 均拦截）
        source_samples = [
            ("it", "come apparvero nella lista originale"),
            ("it", "Non ci sono interruzioni nel testo fornito."),
            ("it", "cosa ha specificato la data di origine del prompt"),
            ("it", "Tra i punti di tempo forniti ci sono parole."),
            ("es", "Verificando texto original de segmentos 2-5."),
            ("fr", "sans accents spéciaux hors les mots donnés"),
            ("ru", "Содержащийся текст о том, что коробка простаивает."),
            ("ru", "Предложения с метками времени:"),
            ("ja", "区間ごとのテキストを並べる必要がある"),
            ("ja", "問題文のリストでは次のようにある"),
            ("ja", "あなた听到的内容が提供されている"),
            ("ja", "原文の区間を確認してそのまま答える"),
            ("pt", "das linhas que têm tempo entre 8.5 e 11.8"),
            ("pt", "A linha 12 começa em 10.1 segundos."),
            ("en", "Actually looking at the format provided, each line has a range."),
        ]
        for lang, phrase in source_samples:
            raw = f"1. [0.0, 2.0): sample\n{phrase}\n</think>\n\nsample"
            res = leak_filter.check_response(
                raw_text = raw,
                thinking = True,
                source_transcript = "sample",
                task_group = "5A",
                lang = lang,
                reject_meta_in_think = False,
            )
            self.assertFalse(res["passed"], msg = f"未拦截来源/行号回声：{lang} | {phrase}")

        # 全部 10 语种 _CLEAN_V2_USER_HEADERS 出现在 answer 或 think 中一律拦截
        for lang_key, header in prepare_t88._CLEAN_V2_USER_HEADERS.items():
            ans_res = leak_filter.check_response(
                raw_text = f"{header} hello world",
                thinking = False,
                source_transcript = "hello world",
                task_group = "5A",
                lang = lang_key,
            )
            self.assertFalse(ans_res["passed"], msg = f"未拦截 answer 中的用户抬头：{lang_key} | {header}")
            self.assertIn("layer2:answer_tier_b_source", ans_res["reasons"])

        # 原话豁免：若音频真实原话就是 "Linha 9 chega agora"，answer 与时间线引文行不误伤
        pt_exempt = leak_filter.check_response(
            raw_text = "1. [0.0, 2.0): Linha 9 chega agora\n</think>\n\nLinha 9 chega agora",
            thinking = True,
            source_transcript = "Linha 9 chega agora",
            task_group = "5A",
            lang = "pt",
        )
        self.assertTrue(pt_exempt["passed"], msg = pt_exempt["reasons"])

    def test_v2_typing_ocr_prompt_refusal_rules_and_exemption(self):
        # 1. 打字 / OCR / 拼写 / prompt 文本视角穿帮与拒答人设崩塌
        bad_cases = [
            (True, "en", "Let's re-read carefully to check for a typo.\n</think>\n\nHere is the answer."),
            (True, "en", "Wait, re-reading the prompt shows a spelling issue.\n</think>\n\nHere is the answer."),
            (True, "zh", "这可能是 OCR 识别导致的打字错误。\n</think>\n\n您好，您原本想输入的可能是铅。"),
            (True, "en", "There is a typo in the user prompt.\n</think>\n\nCould be a spelling similarity."),
            (True, "en", "In the context of the prompt, the user typed this in bold text.\n</think>\n\nAnswer."),
            (False, "zh", "您提供的句子不够完整，您可能想输入的是另一个词。"),
            (False, "de", "Ich kann das Bild nicht ansehen, da ich als Textmodell keine visuelle Wahrnehmung habe."),
            (False, "zh", "您好！不过，您目前并没有提供具体的“声音内容”或详细错误信息。"),
            (False, "en", "As a text model, no audio was provided so I cannot hear the audio."),
            (False, "zh", "我是一个文本模型，没有提供声音内容。"),
        ]
        for thinking, lang, raw in bad_cases:
            res = leak_filter.check_response(
                raw_text = raw,
                thinking = thinking,
                source_transcript = "normal audio speech",
                task_group = "pool2",
                lang = lang,
            )
            self.assertFalse(res["passed"], msg = f"未拦截打字/OCR/拒答穿帮：{raw[:60]}")

        # 2. 原话豁免：若原话真的在讨论 OCR 与 typo，answer / 时间线引文行放行
        ocr_src = "Modern OCR systems can still produce a typo on blurry scans."
        ocr_ok = leak_filter.check_response(
            raw_text = f"1. [0.0, 4.0): {ocr_src}\n</think>\n\n{ocr_src}",
            thinking = True,
            source_transcript = ocr_src,
            task_group = "5A",
            lang = "en",
        )
        self.assertTrue(ocr_ok["passed"], msg = ocr_ok["reasons"])
        self.assertGreaterEqual(len(ocr_ok["exempted_hits"]), 2)

        # 3. 不单独拉黑通用词 prompt（如正常思考 "Did I answer the prompt"）
        benign_prompt = leak_filter.check_response(
            raw_text = "Check: Did I answer the prompt thoroughly?\n</think>\n\nHere is the full explanation.",
            thinking = True,
            source_transcript = "Explain exchange rate strategies.",
            task_group = "pool2",
            lang = "en",
        )
        self.assertTrue(benign_prompt["passed"], msg = benign_prompt["reasons"])

    def test_v2_answer_variant_intervals_bare_ts_inline_num_and_chunked_newlines(self):
        # 1. 中文括弧时间段
        zh_paren = leak_filter.check_response(
            raw_text = "1. [0.0, 50.0): 介绍改革措施。\n</think>\n\n**1. 管理制度改革**（第 31.2-41.1 秒）说明了流程。",
            thinking = True,
            task_group = "5B",
            lang = "zh",
        )
        self.assertFalse(zh_paren["passed"])
        self.assertIn("layer1:answer_variant_interval", zh_paren["reasons"])

        # 2. 韩语波浪时间段清单与带单位方括号时间段
        ko_tilde = leak_filter.check_response(
            raw_text = "1. [0.0, 120.0): 핵심 내용 정리.\n</think>\n\n**114.9 ~ 183.6 초 주요 내용 요약**\n핵심 설명입니다.",
            thinking = True,
            task_group = "5B",
            lang = "ko",
        )
        self.assertFalse(ko_tilde["passed"])
        self.assertIn("layer1:answer_variant_interval", ko_tilde["reasons"])

        bracket_unit = leak_filter.check_response(
            raw_text = "Summary covering [12.3 - 45.6 s] of the talk.",
            thinking = False,
            task_group = "5B",
            lang = "en",
        )
        self.assertFalse(bracket_unit["passed"])
        self.assertIn("layer1:answer_variant_interval", bracket_unit["reasons"])

        # 3. 5A 回答中多处裸小数秒（不在原话中拦截，在原话中放行）
        bare_ts = leak_filter.check_response(
            raw_text = "6.4 когда речь идет о задолженности 8.1 перед Газпромом 10.9 тех средств",
            thinking = False,
            source_transcript = "когда речь идет о задолженности перед Газпромом тех средств",
            task_group = "5A",
            lang = "ru",
        )
        self.assertFalse(bare_ts["passed"])
        self.assertIn("layer1:answer_bare_timestamps", bare_ts["reasons"])

        real_dec_src = "The world record moved from 14.51 to 15.24 seconds."
        real_dec_ok = leak_filter.check_response(
            raw_text = real_dec_src,
            thinking = False,
            source_transcript = real_dec_src,
            task_group = "5A",
            lang = "en",
        )
        self.assertTrue(real_dec_ok["passed"], msg = real_dec_ok["reasons"])

        # 4. 5A 回答逐词内联编号
        inline_num = leak_filter.check_response(
            raw_text = "1. Le 2. lemme 3. de 4. Gauss peut aussi être utilisé.",
            thinking = False,
            source_transcript = "Le lemme de Gauss peut aussi être utilisé.",
            task_group = "5A",
            lang = "fr",
        )
        self.assertFalse(inline_num["passed"])
        self.assertIn("layer1:answer_inline_numbering", inline_num["reasons"])

        # 5. 5A 回答异常逐块硬换行（原话无换行时拦截；原话自带换行时放行）
        chunked_ja = "たるみ\nが\nでき\nて\nしまった場合とかです\nと\nこう\nいっ\nた"
        chunked_res = leak_filter.check_response(
            raw_text = f"1. [0.0, 5.0): たるみができてしまった場合とかですとこういった\n</think>\n\n{chunked_ja}",
            thinking = True,
            source_transcript = "たるみができてしまった場合とかですとこういった",
            task_group = "5A",
            lang = "ja",
        )
        self.assertFalse(chunked_res["passed"])
        self.assertIn("layer1:answer_chunked_newlines", chunked_res["reasons"])

        chunked_src_ok = leak_filter.check_response(
            raw_text = chunked_ja,
            thinking = False,
            source_transcript = chunked_ja,
            task_group = "5A",
            lang = "ja",
        )
        self.assertTrue(chunked_src_ok["passed"], msg = chunked_src_ok["reasons"])

    def test_v2_think_index_jump_cross_script_emoji_and_soft_repetition(self):
        # 1. 5A/5B 思考区跳号引用外部清单
        jump_zh = (
            "1. [0.0, 10.8): 第一句。\n"
            "2. [10.8, 25.0): 第二句。\n"
            "3. [25.0, 27.2): 第三句。\n"
            "4. [27.2, 33.0): 第四句。\n"
            "5-6: 中间略过。\n"
            "174.2-181.4 讨论对华对比（17）\n"
            "181.4-192.6 外交回应（18）\n"
            "196.6-216.0 发展目标（21）\n"
            "</think>\n\n"
            "这段主要讨论外交合作与共同发展。"
        )
        res_jump_zh = leak_filter.check_response(
            raw_text = jump_zh,
            thinking = True,
            task_group = "5B",
            lang = "zh",
        )
        self.assertFalse(res_jump_zh["passed"])
        self.assertIn("layer1:think_external_index_jump", res_jump_zh["reasons"])

        jump_ru = (
            "1. [0.0, 4.7): Первая фраза.\n"
            "2. [4.7, 8.3): Вторая фраза.\n"
            "3. [8.3, 13.6): Третья фраза.\n"
            "Получилось, что все предложения были от 1 до 30.\n"
            "</think>\n\n"
            "Краткий пересказ основной части разговора."
        )
        res_jump_ru = leak_filter.check_response(
            raw_text = jump_ru,
            thinking = True,
            task_group = "5B",
            lang = "ru",
        )
        self.assertFalse(res_jump_ru["passed"])
        self.assertIn("layer1:think_external_index_jump", res_jump_ru["reasons"])

        # 正常引用不超过 M 的编号或小数秒（如 "Предложения 60.0-120.0"）不误伤
        no_jump_ok = leak_filter.check_response(
            raw_text = (
                "1. [0.0, 30.0): First part.\n"
                "2. [30.0, 60.0): Second part.\n"
                "3. [60.0, 90.0): Third part.\n"
                "Sentences 60.0-90.0 cover item 3.\n"
                "</think>\n\n"
                "The speaker discusses the third part in detail."
            ),
            thinking = True,
            task_group = "5B",
            lang = "en",
        )
        self.assertTrue(no_jump_ok["passed"], msg = no_jump_ok["reasons"])

        # 2. 跨语种乱码字符污染（vi/ko/th 夹带中文或西里尔）与 5A/5B emoji 污染
        vi_han = leak_filter.check_response(
            raw_text = "Quy định về hôn nhân và phân chia财产 cũng như khi có争议.",
            thinking = False,
            source_transcript = "Những bài luật quan trọng",
            task_group = "pool2",
            lang = "vi",
        )
        self.assertFalse(vi_han["passed"])
        self.assertIn("layer1:cross_script_pollution", vi_han["reasons"])

        th_cyr = leak_filter.check_response(
            raw_text = "การท้าทาย стереอTYPE เป็นสิ่งสำคัญ",
            thinking = False,
            source_transcript = "ศิลปะมีความสำคัญอย่างไร",
            task_group = "pool2",
            lang = "th",
        )
        self.assertFalse(th_cyr["passed"])
        self.assertIn("layer1:cross_script_pollution", th_cyr["reasons"])

        # 韩语非括号汉字污染拦截，但括号内常规汉字注释放行
        ko_bad = leak_filter.check_response(
            raw_text = "1. [0.0, 5.0): X와 유사한组织으로 설명합니다.\n</think>\n\n핵심 요약입니다.",
            thinking = True,
            source_transcript = "애플 조직 설명",
            task_group = "5B",
            lang = "ko",
        )
        self.assertFalse(ko_bad["passed"])
        self.assertIn("layer1:cross_script_pollution", ko_bad["reasons"])

        ko_paren_ok = leak_filter.check_response(
            raw_text = "대한민국(大韓民國)의 역사를 설명합니다.",
            thinking = False,
            source_transcript = "한국 역사에 대해 알려주세요",
            task_group = "pool2",
            lang = "ko",
        )
        self.assertTrue(ko_paren_ok["passed"], msg = ko_paren_ok["reasons"])

        # 5B 中随机音乐 emoji 一律拦截（即使脏 ASR 原话含 🎵），但 5A 原话确实含 🎵 时放行
        emoji_5b = leak_filter.check_response(
            raw_text = "1. [0.0, 20.0): 电影采访片段 🎵 混杂音乐。\n</think>\n\n报道介绍了两部电影的票房走势。",
            thinking = True,
            source_transcript = "电影采访 🎵 混杂",
            task_group = "5B",
            lang = "zh",
        )
        self.assertFalse(emoji_5b["passed"])
        self.assertIn("layer1:emoji_pollution", emoji_5b["reasons"])

        emoji_5a_exempt = leak_filter.check_response(
            raw_text = "1. [0.0, 3.0): 🎵 I want you to smile 🎵\n</think>\n\n🎵 I want you to smile 🎵",
            thinking = True,
            source_transcript = "🎵 I want you to smile 🎵",
            task_group = "5A",
            lang = "en",
        )
        self.assertTrue(emoji_5a_exempt["passed"], msg = emoji_5a_exempt["reasons"])

        # 3. 思考区柔和车轱辘重复（> 2,500 字符且高比例重复句/行）与 Gate 1 归类
        repeated_block = (
            "In this segment the speaker explains that there are two main options for dealing with the shield: "
            "either shoot through the glass window against armored targets or reduce durability by one percent. "
            "After testing both methods repeatedly, the conclusion stays the same for the entire middle section.\n"
        )
        soft_loop_think = (
            "1. [0.0, 10.0): Intro about testing game equipment.\n"
            + repeated_block * 12
        )
        self.assertGreater(len(soft_loop_think), 2500)
        res_soft = leak_filter.check_response(
            raw_text = f"{soft_loop_think}</think>\n\nThe speaker outlines two main combat options.",
            thinking = True,
            task_group = "5B",
            lang = "en",
        )
        self.assertFalse(res_soft["passed"])
        self.assertIn("layer1:think_soft_repetition", res_soft["reasons"])

        # prepare_t88.evaluate_candidate 将 think_soft_repetition 归类为 gate1
        ev_soft = prepare_t88.evaluate_candidate(
            prompt_row = {
                "sample_id": "soft-rep-0",
                "thinking": True,
                "task_group": "5B",
                "lang": "en",
                "modality": "audio",
                "source_transcript": "Intro about testing game equipment.",
            },
            candidate = {
                "gen_ids": list(range(1, 40)),
                "raw_text": f"{soft_loop_think}</think>\n\nThe speaker outlines two main combat options.",
                "finish_reason": "stop",
                "loop_kind": None,
            },
        )
        self.assertFalse(ev_soft["passed"])
        self.assertEqual(ev_soft["failed_gate"], "gate1")
        self.assertEqual(ev_soft["reason"], "gate1:think_soft_repetition")

        # 超过 2,500 字符但内容各不相同的正常长思考不应误伤
        distinct_topics = [
            "Solar panels convert sunlight directly into direct-current electricity through photovoltaic silicon cells.",
            "Ocean currents transport thermal energy from equatorial regions toward higher polar latitudes steadily.",
            "Ancient Roman aqueducts relied on gentle downward stone gradients to move mountain spring water into towns.",
            "Fermentation allows yeast cells to metabolize sugars anaerobically into ethanol and carbon dioxide bubbles.",
            "Migratory songbirds combine geomagnetic field reception with star compasses during nocturnal autumn flights.",
            "Plate tectonics explains volcanic island arcs forming along oceanic subduction trenches across the Pacific.",
            "Compiler optimization passes perform constant folding, dead-code elimination, and loop invariant hoisting.",
            "Beekeepers inspect brood frames carefully in spring to monitor queen laying patterns and honey reserves.",
            "Ceramic glazes vitrify inside high-temperature kilns, fusing silica and metal oxides into glossy waterproof coats.",
            "Sound waves travel significantly faster in warm saltwater than in dry mountain air due to higher bulk modulus.",
            "Botanists classify ferns among vascular plants that reproduce via microscopic spores rather than enclosed seeds.",
            "Suspension bridges distribute roadway weight through vertical suspender cables anchored onto heavy steel towers.",
            "Acoustic guitar tops vibrate flexibly when plucked strings transmit oscillations through the wooden saddle bridge.",
            "Glacial striations carved into granite bedrock reveal the historical direction of Pleistocene ice sheet retreat.",
            "Lithium-ion battery separators prevent internal short circuits while permitting rapid ionic transport across pores.",
            "Monsoon circulation reverses seasonal wind directions as continental interiors heat faster than adjacent oceans.",
            "Astronomers measure radial velocity wobbles in distant stars to infer the mass and orbital period of exoplanets.",
            "Cryptographic hash functions map arbitrary byte streams to fixed-length digests resistant to second-preimage attacks.",
            "Coral polyps secrete calcium carbonate skeletons that gradually accumulate into complex shallow-water reef habitats.",
            "Hydraulic brakes multiply pedal force by transmitting incompressible fluid pressure evenly to each wheel caliper.",
            "Archival paper conservation minimizes acid hydrolysis by controlling ambient humidity, light exposure, and buffering.",
            "Neurotransmitters cross synaptic clefts rapidly and bind selectively to receptor channels on postsynaptic membranes.",
            "Tidal power barrages capture potential energy created by gravitational interactions among Earth, Moon, and Sun.",
            "Metallurgists quench heated carbon steel in oil or brine to form hard martensitic microstructures before tempering.",
            "Seismographs record primary compressional waves ahead of slower secondary shear waves after crustal fault ruptures.",
            "Urban forestry mitigates summer heat islands by shading asphalt pavements and cooling neighborhoods via transpiration.",
            "Radio interferometers combine signals from widely separated dishes to synthesize angular resolution of huge apertures.",
            "Enzyme catalysts accelerate biochemical reactions by stabilizing high-energy transition states inside active pockets.",
            "Cartographers balance area preservation against angular distortion when projecting curved planetary surfaces onto maps.",
            "Geothermal power stations tap pressurized underground steam reservoirs to spin turbine generators around the clock.",
        ]
        long_clean_think = "\n".join(distinct_topics)
        self.assertGreater(len(long_clean_think), 2500)
        res_clean_long = leak_filter.check_response(
            raw_text = f"{long_clean_think}\n</think>\n\nHere is a concise summary of all distinct points.",
            thinking = True,
            task_group = "pool2",
            lang = "en",
        )
        self.assertTrue(res_clean_long["passed"], msg = res_clean_long["reasons"])

    def test_paralinguistic_bracket_and_tag_leak_rules_and_benign_zero_fp(self):
        # 1. 中英日韩欧副语言括号/标签/instruct 泄露必须严格拦截（think 与 answer 均拦）
        leak_phrases = [
            ("zh", "根据括号里的描述，说话人采用了耳语。"),
            ("zh", "括号中注明了这是愤怒的语气。"),
            ("zh", "括号内写着对方在轻声安慰。"),
            ("zh", "按照注明的语气，这里应该理解为反讽。"),
            ("zh", "根据声学标签，这段语音偏冷淡。"),
            ("zh", "音频标签显示说话人正在颤抖。"),
            ("zh", "提示中注明这是四川话口音。"),
            ("zh", "你听到的声音（温柔耳语）：夜深了。"),
            ("en", "From the description in parentheses, the speaker sounds calm."),
            ("en", "The parenthetical description says it is whispered."),
            ("en", "Based on the bracketed description, the tone is ironic."),
            ("en", "The voice instruct asks for a soothing delivery."),
            ("en", "Looking at the tts instruct, the speaker uses a British accent."),
            ("en", "The style tag indicates an angry mood."),
            ("en", "What you heard (soft breathy whisper): Take it easy."),
            ("ja", "括弧内の記述によると、優しいささやき声です。"),
            ("ja", "聞こえた声（優しいささやき）：大丈夫だよ。"),
            ("ko", "괄호 안의 설명에 따르면 부드러운 속삭임입니다."),
            ("ko", "방금 들은 목소리(부드러운 속삭임): 천천히 쉬세요."),
            ("de", "Laut der Beschreibung in Klammern klingt die Stimme ruhig."),
            ("fr", "La description entre parenthèses indique un ton sarcastique."),
            ("fr", "Selon la balise acoustique, la voix est douce."),
            ("es", "Según la descripción entre paréntesis, habla con ironía."),
            ("pt", "A descrição entre parênteses mostra um tom calmo."),
            ("it", "La descrizione tra parentesi indica un sussurro gentile."),
            ("ru", "Описание в скобках указывает на мягкий шёпот."),
            ("ru", "Акустический тег показывает сердитый тон."),
        ]
        for lang, phrase in leak_phrases:
            res_ans = leak_filter.check_response(
                raw_text = phrase,
                thinking = False,
                source_transcript = "normal spoken line",
                task_group = "pool2",
                lang = lang,
            )
            self.assertFalse(res_ans["passed"], msg = f"answer 未拦截副语言穿帮：{lang} | {phrase}")
            res_think = leak_filter.check_response(
                raw_text = f"{phrase}\n</think>\n\nThe speaker sounds calm.",
                thinking = True,
                source_transcript = "normal spoken line",
                task_group = "pool2",
                lang = lang,
            )
            self.assertFalse(res_think["passed"], msg = f"think 未拦截副语言穿帮：{lang} | {phrase}")

        # 2. 正常声学/情绪/方言/口音/ASMR 听感词严禁误伤
        benign_cases = [
            ("zh", "说话人用轻声细语和温柔耳语安慰听众，带有明显气声，很像助眠 ASMR。"),
            ("zh", "这段声音先是冷淡克制，随后转为明显的愤怒和反讽，尾音甚至有些颤抖。"),
            ("zh", "听得出对方带着浓厚的四川话和东北话腔调，中间还模仿了几句英式口音。"),
            ("en", "The speaker uses a breathy whisper with a soothing ASMR feel to help the listener unwind."),
            ("en", "Although the words sound polite, the sarcastic tone and clipped British accent show clear annoyance."),
            ("en", "Her voice sounds cold, distant, and slightly trembling as she delivers the news."),
            ("ja", "話し手は優しいささやき声で落ち着いて語りかけており、相手を安心させようとしています。"),
            ("ko", "화자는 부드러운 속삭임으로 차분하게 말을 건네며 상대를 위로하고 있습니다."),
            ("de", "Die Stimme klingt sanft und flüsternd, fast wie beruhigendes ASMR am späten Abend."),
            ("fr", "Le ton sarcastique et sec montre clairement que la personne n'est pas ravie de cette réunion."),
            ("es", "Su voz suena temblorosa y algo molesta, aunque intenta mantener la calma."),
            ("pt", "O tom acolhedor e suave transmite tranquilidade e carinho ao ouvinte."),
            ("it", "Il tono ironico fa capire che il parlante in realtà non è affatto entusiasta."),
            ("ru", "Голос звучит тихо, мягко и почти шёпотом, создавая спокойную и уютную атмосферу."),
        ]
        for lang, text in benign_cases:
            res_nt = leak_filter.check_response(
                raw_text = text,
                thinking = False,
                source_transcript = "some spoken content",
                task_group = "pool2",
                lang = lang,
            )
            self.assertTrue(res_nt["passed"], msg = f"正常声学听感词误伤（nothink）：{lang} | {text} -> {res_nt['reasons']}")
            res_th = leak_filter.check_response(
                raw_text = f"{text}\n</think>\n\n{text}",
                thinking = True,
                source_transcript = "some spoken content",
                task_group = "pool2",
                lang = lang,
            )
            self.assertTrue(res_th["passed"], msg = f"正常声学听感词误伤（think）：{lang} | {text} -> {res_th['reasons']}")


@unittest.skipUnless((MODEL_DIR / "config.json").exists(), "需要阶段 1 模型目录中的代码与配置")
class CptAndZeroTeacherCETrainTest(unittest.TestCase):
    """验证 cpt 1.0s 时间锚点输入构造与 chat + cpt 混合纯 CE（零 teacher logits / 零 DPO）2 步 CPU 训练。"""

    def setUp(self):
        from transformers import AutoProcessor

        from pipeline.train.check_packing import reference_linear_attention

        self.reference = reference_linear_attention()
        self.reference.__enter__()
        self.proc_1s = AutoProcessor.from_pretrained(
            pretrained_model_name_or_path = str(MODEL_DIR),
            trust_remote_code = True,
            audio_timestamp_interval = 1.0,
        )

    def tearDown(self):
        self.reference.__exit__(None, None, None)

    def test_media_cpt_format_1s_anchors_and_masks(self):
        wave_25 = np.zeros(shape = int(2.5 * SAMPLING_RATE), dtype = np.float32)
        eos_id = int(self.proc_1s.tokenizer.convert_tokens_to_ids(tokens = END_TOKENS["cpt"]))
        text_ids = self.proc_1s.tokenizer.encode(text = "hello world", add_special_tokens = False)
        gen_ids = [int(t) for t in text_ids] + [eos_id]

        inputs, prompt_len = media.build_student_inputs(
            processor = self.proc_1s,
            content = [{"type": "audio", "path": "dummy.wav", "waveform": wave_25}],
            thinking = False,
            gen_ids = gen_ids,
            prompt_format = "cpt",
        )
        prompt_decoded = self.proc_1s.tokenizer.decode(
            token_ids = inputs["input_ids"][0, :prompt_len].tolist(),
            skip_special_tokens = False,
        )
        self.assertIn("<0.0 seconds>", prompt_decoded)
        self.assertIn("<1.0 seconds>", prompt_decoded)
        self.assertIn("<2.0 seconds>", prompt_decoded)
        self.assertTrue(prompt_decoded.startswith("<|audio_start|><0.0 seconds>"))
        self.assertTrue(prompt_decoded.endswith("<|audio_end|>"))
        self.assertNotIn("<|im_start|>", prompt_decoded)

        audio_pad_id = int(self.proc_1s.tokenizer.convert_tokens_to_ids(tokens = "<|audio_pad|>"))
        audio_end_id = int(self.proc_1s.tokenizer.convert_tokens_to_ids(tokens = "<|audio_end|>"))
        ids = inputs["input_ids"][0]
        mm_types = inputs["mm_token_type_ids"][0]
        self.assertEqual(int((ids == audio_pad_id).sum()), 33)
        self.assertTrue(torch.equal(input = mm_types == 3, other = ids == audio_pad_id))
        self.assertTrue(bool((mm_types[prompt_len:] == 0).all()))

        # 核对 cpt 标签：提示部分全为 IGNORE_INDEX，gen_ids 部分完全等于监督目标
        labels = build_cpt_labels(
            input_ids = inputs["input_ids"],
            attention_mask = inputs["attention_mask"],
            audio_end_id = audio_end_id,
            end_id = eos_id,
        )
        self.assertTrue(bool((labels[0, :prompt_len] == IGNORE_INDEX).all()))
        self.assertEqual(labels[0, prompt_len:].tolist(), gen_ids)

        # cpt 禁止 image/video/av 模态
        for bad_part in (
            {"type": "image", "path": "a.png"},
            {"type": "video", "frames": "a.npy", "meta": {}},
            {"type": "av", "path": "a.mp4"},
        ):
            with self.assertRaises(ValueError):
                media.build_prompt_inputs(
                    processor = self.proc_1s,
                    content = [{"type": "audio", "path": "a.wav", "waveform": wave_25}, bad_part],
                    thinking = False,
                    prompt_format = "cpt",
                )

    def test_train_two_steps_mixed_chat_and_cpt_zero_teacher_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav_chat = _write_wav(path = root / "audio" / "chat.wav", seconds = 2.1, freq = 240.0)
            wav_cpt = _write_wav(path = root / "audio" / "cpt.wav", seconds = 1.6, freq = 330.0)

            tok = self.proc_1s.tokenizer
            im_end_id = int(tok.convert_tokens_to_ids(tokens = "<|im_end|>"))
            eos_id = int(tok.convert_tokens_to_ids(tokens = END_TOKENS["cpt"]))
            chat_gen = tok.encode(text = "1. [0.0, 2.1): hello\n</think>\n\nhello", add_special_tokens = False) + [im_end_id]
            cpt_gen = tok.encode(text = "good morning", add_special_tokens = False) + [eos_id]

            replay_dir = root / "replay"
            # 仅写 rollout.jsonl，无 teacher/、无 raw/、无 dpo_pairs.jsonl、无 teacher_top32 字段
            write_jsonl(
                path = replay_dir / "rollout.jsonl",
                rows = [
                    {
                        "sample_id": "t88-chat-0",
                        "modality": "audio",
                        "prompt_format": "chat",
                        "thinking": True,
                        "system": None,
                        "student_content": [
                            {"type": "audio", "path": str(wav_chat), "duration": 2.1},
                            {"type": "text", "text": "What is said between 0.0 and 2.1 seconds?"},
                        ],
                        "gen_ids": [int(t) for t in chat_gen],
                    },
                    {
                        "sample_id": "t88-cpt-0",
                        "modality": "audio",
                        "prompt_format": "cpt",
                        "thinking": False,
                        "system": None,
                        "student_content": [
                            {"type": "audio", "path": str(wav_cpt), "duration": 1.6},
                        ],
                        "gen_ids": [int(t) for t in cpt_gen],
                    },
                ],
            )

            model = tiny_model(device = "cpu", dtype = torch.bfloat16)
            model.model.audio_projector.float()
            for name, param in model.named_parameters():
                trainable = name.startswith("model.audio_projector.") or name.startswith(LANGUAGE_MODEL_PREFIXES)
                param.requires_grad_(requires_grad = trainable)

            before_proj = {
                name: param.detach().clone()
                for name, param in model.named_parameters()
                if name.startswith("model.audio_projector.")
            }
            out_dir = root / "out_run"

            with mock.patch.object(train, "load_model", return_value = (model, self.proc_1s)) as mocked_load:
                code = train.main(argv = [
                    "--model-dir", str(MODEL_DIR),
                    "--opd-dir", str(replay_dir),
                    "--opd-loss", "ntp",
                    "--opd-weight", "1.0",
                    "--opd-batch-size", "2",
                    "--dpo-per-step", "0",
                    "--dpo-weight", "0.0",
                    "--audio-timestamp-interval", "1.0",
                    "--output-dir", str(out_dir),
                    "--lr", "5e-3",
                    "--language-model-lr", "1e-3",
                    "--warmup-steps", "0",
                    "--max-steps", "2",
                    "--save-every", "2",
                    "--loss-impl", "chunked",
                    "--audio-attention", "sdpa",
                    "--no-frozen-check",
                    "--device", "cpu",
                ])

            self.assertEqual(code, 0)
            self.assertEqual(mocked_load.call_args.kwargs["audio_timestamp_interval"], 1.0)

            log_rows = read_jsonl(path = out_dir / "train_log.jsonl")
            self.assertEqual([r["step"] for r in log_rows], [1, 2])
            for row in log_rows:
                self.assertIsNotNone(row["opd_loss"])
                self.assertTrue(np.isfinite(row["opd_loss"]))
                self.assertIsNone(row["dpo_loss"])

            # 验证参数已实际更新
            changed = any(
                not torch.equal(input = param.detach(), other = before_proj[name])
                for name, param in model.named_parameters()
                if name in before_proj
            )
            self.assertTrue(changed, msg = "2 步硬标签 CE 后 projector 参数未更新")

            # 验证 train_config.json 与 checkpoint-0000002/projector.json 自动记录 audio_timestamp_interval = 1.0
            train_cfg = json.loads(s = (out_dir / "train_config.json").read_text(encoding = "utf-8"))
            self.assertEqual(train_cfg["audio_timestamp_interval"], 1.0)
            proj_info = json.loads(s = (out_dir / "checkpoint-0000002" / "projector.json").read_text(encoding = "utf-8"))
            self.assertEqual(proj_info["config"]["audio_timestamp_interval"], 1.0)


class PrepareAndRunT88Test(unittest.TestCase):
    """验证 prepare_t88.py（prepare-prompts、sample-teacher --dry-run、filter-replay）与 run_t88.py --dry-run。"""

    def _build_synthetic_t84_rounds(self, root: Path) -> tuple[Path, Path]:
        rounds_dir = root / "t84_rounds"
        r1 = rounds_dir / "round_01"
        r1.mkdir(parents = True, exist_ok = True)
        wav_p2 = _write_wav(path = root / "media" / "p2.wav", seconds = 2.0)
        wav_5a = _write_wav(path = root / "media" / "5a.wav", seconds = 5.0)
        wav_5b = _write_wav(path = root / "media" / "5b.wav", seconds = 10.0)
        wav_cpt = _write_wav(path = root / "media" / "cpt.wav", seconds = 2.2)

        q_5a = {
            "first": 1,
            "last": 3,
            "start": 1.0,
            "end": 3.5,
            "proper": True,
            "window_text": "quick brown fox",
            "duration": 5.0,
            "tokens": [
                {"word": "The", "start": 0.1, "end": 0.6},
                {"word": "quick", "start": 1.1, "end": 1.8},
                {"word": "brown", "start": 1.9, "end": 2.6},
                {"word": "fox", "start": 2.7, "end": 3.4},
                {"word": "jumps", "start": 3.8, "end": 4.5},
            ],
        }

        manifest_rows = [
            # 非纯音频模态：必须被 prepare-prompts 严格剔除
            {
                "sample_id": "t84-p1-txt-0",
                "pool": 1,
                "modality": "text",
                "lang": "en",
                "thinking": False,
                "student_content": [{"type": "text", "text": "What is 2 + 2?"}],
                "teacher_content": [{"type": "text", "text": "What is 2 + 2?"}],
            },
            {
                "sample_id": "t84-p3-img-0",
                "pool": 3,
                "modality": "image",
                "lang": "en",
                "thinking": True,
                "student_content": [{"type": "image", "path": "/tmp/a.png"}, {"type": "text", "text": "Describe."}],
                "teacher_content": [{"type": "image", "path": "/tmp/a.png"}, {"type": "text", "text": "Describe."}],
            },
            {
                "sample_id": "t84-p4-av-0",
                "pool": 4,
                "task_group": "4",
                "modality": "av",
                "lang": "zh",
                "thinking": True,
                "student_content": [{"type": "av", "path": "/tmp/a.mp4"}, {"type": "text", "text": "看到什么？"}],
                "teacher_content": [{"type": "text", "text": "看到什么？"}],
            },
            # Pool 2 纯音频（v2b_real）
            {
                "sample_id": "t84-p2-v2b-0",
                "pool": 2,
                "source_kind": "v2b_real",
                "v2b_sample_id": "v2b-used-0",
                "lang": "ru",
                "modality": "audio",
                "thinking": False,
                "duration_s": 2.0,
                "audio_path": str(wav_p2),
                "transcript": "Редактор субтитров А.Семкин объясняет тему.",
                "question": "Кто упоминается в записи?",
                "student_content": [
                    {"type": "audio", "path": str(wav_p2)},
                    {"type": "text", "text": "Кто упоминается в записи?"},
                ],
                "teacher_content": [{"type": "text", "text": "Редактор субтитров А.Семкин объясняет тему.\n\nКто упоминается в записи?"}],
            },
            # 5A 纯音频（think）
            {
                "sample_id": "t84-5a-aud-0",
                "pool": 5,
                "task_group": "5A",
                "modality": "audio",
                "lang": "en",
                "thinking": True,
                "duration_s": 5.0,
                "audio_path": str(wav_5a),
                "source_transcript": "The quick brown fox jumps.",
                "question": "Please repeat word for word what is spoken between 1.0 and 3.5 seconds.",
                "tx": 1.0,
                "ty": 3.5,
                "window_text": "quick brown fox",
                "raw_window_text": "quick brown fox",
                "q": q_5a,
                "causal_table_text": "1. [0.0, 0.8): The\n2. [1.0, 1.8): quick\n3. [1.8, 2.6): brown\n4. [2.6, 3.5): fox\n5. [3.5, 4.6): jumps.",
                "student_content": [
                    {"type": "audio", "path": str(wav_5a), "duration": 5.0},
                    {"type": "text", "text": "Please repeat word for word what is spoken between 1.0 and 3.5 seconds."},
                ],
                "teacher_content": [{"type": "text", "text": "old v2"}],
                "teacher_system": "old v2 internal reasoning",
            },
            # 5B 纯音频（think）
            {
                "sample_id": "t84-5b-aud-0",
                "pool": 5,
                "task_group": "5B",
                "modality": "audio",
                "lang": "en",
                "thinking": True,
                "duration_s": 10.0,
                "audio_path": str(wav_5b),
                "source_transcript": "First we check solar panels. Then batteries store energy safely for overnight home power.",
                "question": "Please summarize what is mainly discussed during 3.0 to 9.0 seconds.",
                "query_start": 3.0,
                "query_end": 9.0,
                "t_a": 2.5,
                "t_b": 9.8,
                "envelope_text": "Then batteries store energy safely for overnight home power.",
                "causal_table_text": "1. [0.0, 2.5): First we check solar panels.\n2. [2.5, 9.8): Then batteries store energy safely for overnight home power.",
                "student_content": [
                    {"type": "audio", "path": str(wav_5b), "duration": 10.0},
                    {"type": "text", "text": "Please summarize what is mainly discussed during 3.0 to 9.0 seconds."},
                ],
                "teacher_content": [{"type": "text", "text": "old v2 5b"}],
                "teacher_system": "old v2 5b internal reasoning",
            },
        ]
        write_jsonl(path = r1 / "manifest.jsonl", rows = manifest_rows)

        # cpt 清单含 1 条已重合的 v2b-used-0（必须跳过）与 1 条未重合的新样本
        cpt_manifest = root / "cpt_manifest.jsonl"
        write_jsonl(
            path = cpt_manifest,
            rows = [
                {
                    "sample_id": "v2b-used-0",
                    "lang": "ru",
                    "duration_s": 2.0,
                    "audio_path": str(wav_p2),
                    "original": "overlap should be skipped",
                },
                {
                    "sample_id": "v2b-fresh-1",
                    "lang": "en",
                    "duration_s": 2.2,
                    "audio_path": str(wav_cpt),
                    "original": "Fresh audio sentence for cpt.",
                },
            ],
        )
        return rounds_dir, cpt_manifest

    @unittest.skipUnless((MODEL_DIR / "tokenizer_config.json").exists(), "需要阶段 1 模型分词器配置")
    def test_prepare_prompts_sample_dry_run_and_filter_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rounds_dir, cpt_manifest = self._build_synthetic_t84_rounds(root = root)
            prompts_dir = root / "prompts"

            summary = prepare_t88.prepare_prompts(
                reuse_t84_rounds = rounds_dir,
                out_dir = prompts_dir,
                teacher_prompt_style = "clean_v2",
                add_5a_nothink = True,
                seed_5ab_think = True,
                cpt_manifest = cpt_manifest,
                cpt_count = 5,
                model_dir = MODEL_DIR,
            )
            # 3 条非纯音频被剔除；保留 Pool2(1) + 5A think(1) + 5A nothink(1) + 5B think(1) + cpt(1，已自动去重) = 5
            self.assertEqual(summary["skipped_non_audio"], {"av": 1, "image": 1, "text": 1})
            self.assertEqual(summary["chat_prompts"], 4)
            self.assertEqual(summary["cpt_prompts"], 1)
            self.assertEqual(summary["total_prompts"], 5)

            prompt_rows = read_jsonl(path = prompts_dir / "prompts.jsonl")
            by_sid = {r["sample_id"]: r for r in prompt_rows}
            self.assertIn("t84-5a-aud-0__nothink", by_sid)
            self.assertFalse(by_sid["t84-5a-aud-0__nothink"]["thinking"])
            self.assertTrue(by_sid["t84-5a-aud-0"]["seed_think_prefix"])
            self.assertTrue(by_sid["t84-5b-aud-0"]["seed_think_prefix"])
            self.assertEqual(by_sid["t88-cpt-00000"]["v2b_sample_id"], "v2b-fresh-1")
            self.assertEqual(by_sid["t88-cpt-00000"]["prompt_format"], "cpt")
            self.assertTrue(len(by_sid["t88-cpt-00000"]["gen_ids"]) >= 2)

            # 校验全部非 cpt 样本教师输入零音频，且 clean_v2 系统提示不含元提示回声词
            for row in prompt_rows:
                self.assertEqual(row["modality"], "audio")
                if row["prompt_format"] == "chat":
                    media.validate_teacher_content(content = row["teacher_content"])
                    sys_text = str(row.get("teacher_system") or "").lower()
                    self.assertNotIn("internal reasoning", sys_text)
                    self.assertNotIn("final response", sys_text)
                    self.assertNotIn("without mentioning", sys_text)
                    self.assertNotIn("不要提及", sys_text)

            # 测试 sample-teacher --dry-run（K = 3 展开，跳过 cpt）
            cand_dir = root / "cands"
            samp_args = prepare_t88.parse_args(argv = [
                "sample-teacher",
                "--prompts", str(prompts_dir / "prompts.jsonl"),
                "--out-dir", str(cand_dir),
                "--model-dir", str(MODEL_DIR),
                "--candidates-per-prompt", "3",
                "--temperature", "1.0",
                "--top-p", "0.95",
                "--top-k", "20",
                "--presence-penalty", "1.5",
                "--max-tokens", "81920",
                "--dry-run",
            ])
            buf = io.StringIO()
            with contextlib.redirect_stdout(new_target = buf):
                samp_meta = prepare_t88.run_sample_teacher(args = samp_args)
            self.assertEqual(samp_meta["chat_prompts"], 4)
            self.assertEqual(samp_meta["cpt_prompts_skipped"], 1)
            self.assertEqual(samp_meta["total_target_candidates"], 12)
            self.assertTrue((cand_dir / "sample_teacher_meta.json").is_file())

            # 合成多候选 teacher_candidates.jsonl：每道题前几条分别触发循环/穿帮/验证器失败，最后一条干净
            synth_cands = [
                # Pool 2 (ru): 候选 0 含原话豁免词「субтитров」，应通过并记录 exempted_hits
                {
                    "sample_id": "t84-p2-v2b-0",
                    "candidate_index": 0,
                    "gen_ids": [101, 102, 103, 248046],
                    "raw_text": "Упоминается редактор субтитров А.Семкин.",
                    "finish_reason": "stop",
                    "loop_kind": None,
                },
                # 5A think: 候选 0 循环、候选 1 穿帮、候选 2 验证器答错、候选 3 干净过关
                {
                    "sample_id": "t84-5a-aud-0",
                    "candidate_index": 0,
                    "gen_ids": [1, 2, 3],
                    "raw_text": "1. [0.0, 1.0): The\n</think>\nquick brown fox",
                    "finish_reason": "loop",
                    "loop_kind": "exact",
                },
                {
                    "sample_id": "t84-5a-aud-0",
                    "candidate_index": 1,
                    "gen_ids": [10, 11, 12, 248046],
                    "raw_text": "1. [0.0, 0.8): The\nAccording to the transcript it is quick.\n</think>\n\nquick brown fox",
                    "finish_reason": "stop",
                    "loop_kind": None,
                },
                {
                    "sample_id": "t84-5a-aud-0",
                    "candidate_index": 2,
                    "gen_ids": [20, 21, 22, 248046],
                    "raw_text": "1. [0.0, 0.8): The\n2. [1.0, 3.5): quick brown fox\n</think>\n\njumps",
                    "finish_reason": "stop",
                    "loop_kind": None,
                },
                {
                    "sample_id": "t84-5a-aud-0",
                    "candidate_index": 3,
                    "gen_ids": [30, 31, 32, 33, 248046],
                    "raw_text": "1. [0.0, 0.8): The\n2. [1.0, 1.8): quick\n3. [1.8, 2.6): brown\n4. [2.6, 3.5): fox\n</think>\n\nquick brown fox",
                    "finish_reason": "stop",
                    "loop_kind": None,
                },
                # 5A nothink: 候选 0 带机器区间被闸门 2 拦，候选 1 干净过关
                {
                    "sample_id": "t84-5a-aud-0__nothink",
                    "candidate_index": 0,
                    "gen_ids": [40, 41, 248046],
                    "raw_text": "[1.0, 3.5): quick brown fox",
                    "finish_reason": "stop",
                    "loop_kind": None,
                },
                {
                    "sample_id": "t84-5a-aud-0__nothink",
                    "candidate_index": 1,
                    "gen_ids": [50, 51, 52, 248046],
                    "raw_text": "quick brown fox",
                    "finish_reason": "stop",
                    "loop_kind": None,
                },
                # 5B think: 候选 0 长度截断，候选 1 覆盖 2.5..9.8 且正文足够长，干净过关
                {
                    "sample_id": "t84-5b-aud-0",
                    "candidate_index": 0,
                    "gen_ids": [60, 61],
                    "raw_text": "1. [0.0, 2.5): First we check solar panels.",
                    "finish_reason": "length",
                    "loop_kind": None,
                },
                {
                    "sample_id": "t84-5b-aud-0",
                    "candidate_index": 1,
                    "gen_ids": [70, 71, 72, 73, 248046],
                    "raw_text": (
                        "1. [0.0, 2.5): Checking solar panels.\n"
                        "2. [2.5, 9.8): Batteries store energy safely for overnight home power.\n"
                        "</think>\n\n"
                        "Between 2.5 and 9.8 seconds, the speaker explains that batteries store energy safely to provide overnight power for the home."
                    ),
                    "finish_reason": "stop",
                    "loop_kind": None,
                },
            ]
            cand_path = cand_dir / "teacher_candidates.jsonl"
            write_jsonl(path = cand_path, rows = synth_cands)

            replay_dir = root / "replay"
            report = prepare_t88.filter_replay(
                prompts_path = prompts_dir / "prompts.jsonl",
                candidates_path = cand_path,
                out_dir = replay_dir,
                reject_meta_in_think = True,
            )
            self.assertEqual(report["chat_prompts"], 4)
            self.assertEqual(report["chat_kept"], 4)
            self.assertEqual(report["cpt_kept"], 1)
            self.assertEqual(report["rollout_total"], 5)
            self.assertEqual(report["gate_reject_counts"], {"gate1": 2, "gate2": 2, "gate3": 1})
            self.assertGreaterEqual(report["total_exempted_hits"], 1)

            rollout_rows = read_jsonl(path = replay_dir / "rollout.jsonl")
            by_rollout = {r["sample_id"]: r for r in rollout_rows}
            self.assertEqual(by_rollout["t84-5a-aud-0"]["candidate_index"], 3)
            self.assertEqual(by_rollout["t84-5a-aud-0"]["gen_ids"], [30, 31, 32, 33, 248046])
            self.assertEqual(by_rollout["t84-5a-aud-0__nothink"]["candidate_index"], 1)
            self.assertEqual(by_rollout["t84-5b-aud-0"]["candidate_index"], 1)
            self.assertEqual(by_rollout["t88-cpt-00000"]["prompt_format"], "cpt")

            # 严禁任何 teacher_top32 字段写入 rollout.jsonl
            forbidden_keys = {"teacher_top_ids", "teacher_top_logprobs", "teacher_lse", "teacher_ids", "teacher_lp", "teacher_content", "teacher_system"}
            for row in rollout_rows:
                self.assertEqual(set(row.keys()) & forbidden_keys, set())

    def test_clean_v3_prompts_no_prohibitions_and_no_5b_boundary_leak(self):
        self.assertEqual(prepare_t88.TEACHER_PROMPT_STYLES_T88, ("clean_v3", "clean_v2", "v2"))
        forbidden_tokens = (
            "0.1", "0,1", "t0", "t1",
            "numbering", "timestamps", "horaire", "horodatage",
            "numerazione", "orari", "premesse", "前置き", "番号", "時刻", "重複",
            "尋ねられた箇所を特定してください", "нумерованного", "квадратных",
            "numeração", "numeración", "nummerierung", "번호", "不带", "不要",
            "internal reasoning", "final response", "17.4", "48.6",
        )

        for lang in prepare_t88._CLEAN_V2_USER_HEADERS:
            row_5a = {
                "sample_id": f"s-5a-{lang}",
                "pool": 5,
                "task_group": "5A",
                "lang": lang,
                "thinking": True,
                "question": "Repeat 1.0 to 3.0.",
                "causal_table_text": "1. [0.0, 3.0): hello world",
                "tx": 1.0,
                "ty": 3.0,
            }
            sys_5a_th, content_5a_th = prepare_t88.build_t88_teacher_prompt(
                row = row_5a,
                teacher_prompt_style = "clean_v3",
                thinking = True,
            )
            self.assertIsNotNone(sys_5a_th)
            self.assertIn("1. [0.0, ", str(sys_5a_th))
            self.assertEqual(content_5a_th[0]["type"], "text")
            for bad_tok in forbidden_tokens:
                self.assertNotIn(bad_tok, str(sys_5a_th).lower(), msg = f"clean_v3 5A|think({lang}) 含禁词 {bad_tok}")

            sys_5a_nt, _ = prepare_t88.build_t88_teacher_prompt(
                row = row_5a,
                teacher_prompt_style = "clean_v3",
                thinking = False,
            )
            self.assertIsNotNone(sys_5a_nt)
            for bad_tok in forbidden_tokens:
                self.assertNotIn(bad_tok, str(sys_5a_nt).lower(), msg = f"clean_v3 5A|nothink({lang}) 含禁词 {bad_tok}")

            row_5b = {
                "sample_id": f"s-5b-{lang}",
                "pool": 5,
                "task_group": "5B",
                "lang": lang,
                "thinking": True,
                "question": "Summarize 20.0 to 45.0.",
                "causal_table_text": "1. [0.0, 17.4): intro\n2. [17.4, 48.6): main body",
                "t_a": 17.4,
                "t_b": 48.6,
            }
            sys_5b_v3, _ = prepare_t88.build_t88_teacher_prompt(
                row = row_5b,
                teacher_prompt_style = "clean_v3",
                thinking = True,
            )
            self.assertIsNotNone(sys_5b_v3)
            self.assertIn("1. [0.0, ", str(sys_5b_v3))
            # 5B clean_v3 彻底移除 t_a/t_b 隐含答案边界与格式禁令词
            for bad_tok in forbidden_tokens:
                self.assertNotIn(bad_tok, str(sys_5b_v3).lower(), msg = f"clean_v3 5B|think({lang}) 含禁词 {bad_tok}")

            # 对比 clean_v2 仍向后兼容保留原模板
            sys_5b_v2, _ = prepare_t88.build_t88_teacher_prompt(
                row = row_5b,
                teacher_prompt_style = "clean_v2",
                thinking = True,
            )
            self.assertIn("17.4", str(sys_5b_v2))
            self.assertIn("48.6", str(sys_5b_v2))

        # Pool 2：v2b_real 保持极简自然听者口吻，tts_free_chat / tts_stem_oral 强制 system = None
        for kind in ("tts_free_chat", "tts_stem_oral"):
            tts_sys, tts_content = prepare_t88.build_t88_teacher_prompt(
                row = {
                    "sample_id": f"p2-{kind}",
                    "pool": 2,
                    "source_kind": kind,
                    "lang": "en",
                    "thinking": True,
                    "question": "Explain how transformers work.",
                    "teacher_system": "stale system should be ignored in clean_v3",
                },
                teacher_prompt_style = "clean_v3",
                thinking = True,
            )
            self.assertIsNone(tts_sys)
            self.assertEqual(tts_content, [{"type": "text", "text": "Explain how transformers work."}])

        v2b_sys, v2b_content = prepare_t88.build_t88_teacher_prompt(
            row = {
                "sample_id": "p2-v2b",
                "pool": 2,
                "source_kind": "v2b_real",
                "lang": "zh",
                "thinking": False,
                "transcript": "今天天气很好。",
                "question": "录音里提到了什么天气？",
            },
            teacher_prompt_style = "clean_v3",
            thinking = False,
        )
        self.assertEqual(v2b_sys, prepare_t88._CLEAN_V2_SYS_POOL2_V2B["zh"])
        self.assertIn("你听到的内容：", v2b_content[0]["text"])

    def test_build_t88_teacher_prompt_tts_paralinguistic_10_langs_and_empty_fallback(self):
        langs_10 = ("zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es", "it")
        self.assertEqual(set(prepare_t88._CLEAN_V3_SYS_POOL2_PARALINGUISTIC.keys()), set(langs_10))

        expected_prefixes = {
            "zh": "你听到的声音（轻柔耳语）：\n",
            "ja": "聞こえた声（優しいささやき）：\n",
            "ko": "방금 들은 목소리(부드러운 속삭임):\n",
            "en": "What you heard (soft breathy whisper):\n",
            "de": "Was du gehört hast (sanftes Flüstern):\n",
            "fr": "Ce que tu as entendu (chuchotement doux):\n",
            "ru": "То, что вы услышали (мягкий шёпот):\n",
            "pt": "O que você ouviu (sussurro suave):\n",
            "es": "Lo que escuchaste (susurro suave):\n",
            "it": "Ciò che hai sentito (sussurro dolce):\n",
        }
        descs = {
            "zh": "轻柔耳语",
            "ja": "優しいささやき",
            "ko": "부드러운 속삭임",
            "en": "soft breathy whisper",
            "de": "sanftes Flüstern",
            "fr": "chuchotement doux",
            "ru": "мягкий шёпот",
            "pt": "sussurro suave",
            "es": "susurro suave",
            "it": "sussurro dolce",
        }
        for lang in langs_10:
            sys_p, content = prepare_t88.build_t88_teacher_prompt(
                row = {
                    "sample_id": f"para-{lang}",
                    "pool": 2,
                    "source_kind": "tts_paralinguistic",
                    "lang": lang,
                    "thinking": False,
                    "script": "Hello spoken transcript.",
                    "acoustic_desc": descs[lang],
                    "question": "How does the speaker sound?",
                },
                teacher_prompt_style = "clean_v3",
                thinking = False,
            )
            self.assertEqual(sys_p, prepare_t88._CLEAN_V3_SYS_POOL2_PARALINGUISTIC[lang])
            self.assertEqual(
                content,
                [{"type": "text", "text": f"{expected_prefixes[lang]}Hello spoken transcript.\n\nHow does the speaker sound?"}],
            )

        # acoustic_desc 为空时回退至对应语种标准抬头 _CLEAN_V2_USER_HEADERS
        sys_empty, content_empty = prepare_t88.build_t88_teacher_prompt(
            row = {
                "sample_id": "para-zh-empty-desc",
                "pool": 2,
                "source_kind": "tts_paralinguistic",
                "lang": "zh",
                "thinking": True,
                "transcript": "今天辛苦了。",
                "acoustic_desc": "   ",
                "question": "这段话的语气如何？",
            },
            teacher_prompt_style = "clean_v3",
            thinking = True,
        )
        self.assertEqual(sys_empty, prepare_t88._CLEAN_V3_SYS_POOL2_PARALINGUISTIC["zh"])
        self.assertEqual(
            content_empty[0]["text"],
            "你听到的内容：\n今天辛苦了。\n\n这段话的语气如何？",
        )

        # 非 10 语种回退到英文抬头与英文系统提示
        sys_th, content_th = prepare_t88.build_t88_teacher_prompt(
            row = {
                "sample_id": "para-th",
                "pool": 2,
                "source_kind": "tts_paralinguistic",
                "lang": "th",
                "thinking": False,
                "transcript": "สวัสดีตอนเย็น",
                "acoustic_desc": "warm gentle tone",
                "question": "What tone does the speaker use?",
            },
            teacher_prompt_style = "clean_v3",
            thinking = False,
        )
        self.assertEqual(sys_th, prepare_t88._CLEAN_V3_SYS_POOL2_PARALINGUISTIC["en"])
        self.assertEqual(
            content_th[0]["text"],
            "What you heard (warm gentle tone):\nสวัสดีตอนเย็น\n\nWhat tone does the speaker use?",
        )

    @unittest.skipUnless((MODEL_DIR / "tokenizer_config.json").exists(), "需要阶段 1 模型分词器配置")
    def test_prepare_prompts_exclude_sample_ids_and_extra_audio_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rounds_dir, cpt_manifest = self._build_synthetic_t84_rounds(root = root)

            # 1. 排除脏样本（文本格式：含注释、空行；排除 t84-5a-aud-0 应联动跳过 t84-5a-aud-0__nothink）
            exclude_txt = root / "exclude.txt"
            exclude_txt.write_text(
                data = "# dirty items\n\nt84-5a-aud-0\nt84-p2-v2b-0\n",
                encoding = "utf-8",
            )

            # 2. 注入重造干净纯音频清单（支持完整 student_content 与简写 audio_path 两种形式）
            clean_chat_wav = _write_wav(path = root / "extra" / "clean_chat.wav", seconds = 2.0)
            clean_stem_wav = _write_wav(path = root / "extra" / "clean_stem.wav", seconds = 2.5)
            clean_v2b_wav = _write_wav(path = root / "extra" / "clean_v2b.wav", seconds = 3.0)
            extra_manifest = root / "extra" / "clean_extra.jsonl"
            write_jsonl(
                path = extra_manifest,
                rows = [
                    {
                        "sample_id": "t88-clean-ttschat-001",
                        "pool": 2,
                        "source_kind": "tts_free_chat",
                        "lang": "en",
                        "modality": "audio",
                        "thinking": True,
                        "duration_s": 2.0,
                        "audio_path": "clean_chat.wav",
                        "question": "How do you brew green tea properly?",
                    },
                    {
                        "sample_id": "t88-clean-ttsstem-002",
                        "source_kind": "tts_stem_oral",
                        "lang": "zh",
                        "thinking": False,
                        "duration_s": 2.5,
                        "student_content": [{"type": "audio", "path": str(clean_stem_wav)}],
                        "question": "为什么金属通常具有良好的导电性？",
                    },
                    {
                        "sample_id": "t88-clean-v2b-003",
                        "pool": 2,
                        "source_kind": "v2b_real",
                        "lang": "zh",
                        "thinking": False,
                        "duration_s": 3.0,
                        "audio_path": str(clean_v2b_wav),
                        "transcript": "明天上午九点召开项目例会。",
                        "question": "会议几点开始？",
                    },
                ],
            )

            out_dir = root / "prompts_v3"
            summary = prepare_t88.prepare_prompts(
                reuse_t84_rounds = rounds_dir,
                out_dir = out_dir,
                teacher_prompt_style = "clean_v3",
                add_5a_nothink = True,
                exclude_sample_ids = exclude_txt,
                extra_audio_manifest = extra_manifest,
                cpt_manifest = cpt_manifest,
                cpt_count = 5,
                model_dir = MODEL_DIR,
            )
            # 原本 4 条 chat 中排除了 t84-p2-v2b-0、t84-5a-aud-0（及联动 t84-5a-aud-0__nothink），留 5B(1) + extra(3) = 4 chat + cpt(1)
            self.assertEqual(summary["teacher_prompt_style"], "clean_v3")
            self.assertEqual(summary["excluded_sample_count"], 2)
            self.assertEqual(summary["extra_audio_prompts"], 3)
            self.assertEqual(summary["chat_prompts"], 4)
            self.assertEqual(summary["cpt_prompts"], 1)

            rows = read_jsonl(path = out_dir / "prompts.jsonl")
            by_sid = {r["sample_id"]: r for r in rows}
            self.assertNotIn("t84-5a-aud-0", by_sid)
            self.assertNotIn("t84-5a-aud-0__nothink", by_sid)
            self.assertNotIn("t84-p2-v2b-0", by_sid)
            self.assertIn("t84-5b-aud-0", by_sid)
            self.assertIn("t88-clean-ttschat-001", by_sid)
            self.assertIn("t88-clean-ttsstem-002", by_sid)
            self.assertIn("t88-clean-v2b-003", by_sid)
            # 已排除样本的 v2b_sample_id 仍保持对 CPT 互斥
            self.assertEqual(by_sid["t88-cpt-00000"]["v2b_sample_id"], "v2b-fresh-1")
            # 校验 extra 行教师系统提示与相对路径解析
            self.assertIsNone(by_sid["t88-clean-ttschat-001"]["teacher_system"])
            self.assertIsNone(by_sid["t88-clean-ttsstem-002"]["teacher_system"])
            self.assertEqual(by_sid["t88-clean-v2b-003"]["teacher_system"], prepare_t88._CLEAN_V2_SYS_POOL2_V2B["zh"])
            self.assertEqual(by_sid["t88-clean-ttschat-001"]["student_content"][0]["path"], str(clean_chat_wav.resolve()))

            # 3. 验证 JSON 格式的 exclude_sample_ids（含只排除 __nothink 子项）
            exclude_json = root / "exclude.json"
            exclude_json.write_text(
                data = json.dumps(obj = {"exclude_sample_ids": ["t84-5a-aud-0__nothink"]}, ensure_ascii = False),
                encoding = "utf-8",
            )
            out_dir_json = root / "prompts_json_excl"
            prepare_t88.prepare_prompts(
                reuse_t84_rounds = rounds_dir,
                out_dir = out_dir_json,
                teacher_prompt_style = "clean_v3",
                add_5a_nothink = True,
                exclude_sample_ids = exclude_json,
            )
            sids_json = {r["sample_id"] for r in read_jsonl(path = out_dir_json / "prompts.jsonl")}
            self.assertIn("t84-5a-aud-0", sids_json)
            self.assertNotIn("t84-5a-aud-0__nothink", sids_json)

            # 4. extra_audio_manifest 严格拦截缺失音频与非纯音频模态
            bad_missing = root / "bad_missing.jsonl"
            write_jsonl(
                path = bad_missing,
                rows = [{
                    "sample_id": "bad-missing-0",
                    "source_kind": "tts_free_chat",
                    "audio_path": str(root / "does_not_exist.wav"),
                    "question": "Missing file test",
                }],
            )
            with self.assertRaises(FileNotFoundError):
                prepare_t88.prepare_prompts(
                    reuse_t84_rounds = rounds_dir,
                    out_dir = root / "bad_out_1",
                    extra_audio_manifest = bad_missing,
                )

            bad_mod = root / "bad_mod.jsonl"
            write_jsonl(
                path = bad_mod,
                rows = [{
                    "sample_id": "bad-mod-0",
                    "modality": "image",
                    "student_content": [{"type": "image", "path": "/tmp/x.png"}],
                }],
            )
            with self.assertRaises(ValueError):
                prepare_t88.prepare_prompts(
                    reuse_t84_rounds = rounds_dir,
                    out_dir = root / "bad_out_2",
                    extra_audio_manifest = bad_mod,
                )

            # 5. CLI 解析与 run_t88 透传验证
            parsed_prep = prepare_t88.parse_args(argv = [
                "prepare-prompts",
                "--reuse-t84-rounds", str(rounds_dir),
                "--out-dir", str(out_dir),
                "--exclude-sample-ids", str(exclude_txt),
                "--extra-audio-manifest", str(extra_manifest),
            ])
            self.assertEqual(parsed_prep.teacher_prompt_style, "clean_v3")
            self.assertEqual(parsed_prep.exclude_sample_ids, exclude_txt)
            self.assertEqual(parsed_prep.extra_audio_manifest, extra_manifest)

            run_args = run_t88.parse_args(argv = [
                "--model-dir", str(root / "mllm"),
                "--init-checkpoint", str(root / "ckpt"),
                "--reuse-t84-rounds", str(rounds_dir),
                "--work-dir", str(root / "work"),
                "--output-dir", str(root / "out"),
                "--exclude-sample-ids", str(exclude_txt),
                "--extra-audio-manifest", str(extra_manifest),
                "--candidates-per-prompt", "1",
                "--temperature", "1.0",
                "--top-p", "0.95",
                "--top-k", "20",
                "--presence-penalty", "0.0",
                "--max-tokens", "81920",
                "--lr", "5e-6",
                "--language-model-lr", "1e-6",
                "--warmup-steps", "10",
                "--max-steps", "100",
                "--batch-size", "4",
                "--save-every", "50",
                "--audio-timestamp-interval", "1.0",
                "--dry-run",
            ])
            plan = run_t88.build_t88_plan(args = run_args)
            prep_cmd = plan["stages"]["1_prepare_prompts"]
            self.assertIn("--exclude-sample-ids", prep_cmd)
            self.assertIn("--extra-audio-manifest", prep_cmd)
            self.assertEqual(plan["parameters"]["teacher_prompt_style"], "clean_v3")
            parsed_roundtrip = prepare_t88.parse_args(argv = prep_cmd[3:])
            self.assertEqual(parsed_roundtrip.exclude_sample_ids, exclude_txt)
            self.assertEqual(parsed_roundtrip.extra_audio_manifest, extra_manifest)

    def test_run_t88_dry_run_plan_and_mm_local_registration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = run_t88.parse_args(argv = [
                "--run-name", "sft88-audio-ce-1s",
                "--model-dir", str(root / "qwen3.5-2b-mllm"),
                "--init-checkpoint", str(root / "init_ckpt"),
                "--reuse-t84-rounds", str(root / "t84_rounds"),
                "--work-dir", str(root / "work_t88"),
                "--output-dir", str(root / "runs" / "v2b-2b-cpt77-sft88-audio-ce-1s"),
                "--add-5a-nothink",
                "--cpt-manifest", str(root / "v2b.jsonl"),
                "--cpt-count", "200",
                "--candidates-per-prompt", "3",
                "--temperature", "1.0",
                "--top-p", "0.95",
                "--top-k", "20",
                "--presence-penalty", "1.5",
                "--max-tokens", "81920",
                "--lr", "5e-6",
                "--language-model-lr", "1e-6",
                "--warmup-steps", "20",
                "--max-steps", "300",
                "--batch-size", "4",
                "--save-every", "100",
                "--audio-timestamp-interval", "1.0",
                "--eval-optional", "mmau,airbench,sysprompt",
                "--dry-run",
            ])
            buf = io.StringIO()
            with contextlib.redirect_stdout(new_target = buf):
                plan = run_t88.run_pipeline(args = args)
            parsed = json.loads(s = buf.getvalue())
            self.assertTrue(parsed["dry_run"])
            self.assertEqual(plan["eval_label"], "sft88-audio-ce-1s@300")
            self.assertIn("--opd-loss", plan["stages"]["4_train_ce"])
            self.assertIn("ntp", plan["stages"]["4_train_ce"])
            self.assertIn("--dpo-per-step", plan["stages"]["4_train_ce"])
            self.assertIn("--audio-timestamp-interval", plan["stages"]["4_train_ce"])
            self.assertIn("makesense_ts", plan["stages"]["5_eval_commands"])
            self.assertIn("fleurs_18", plan["stages"]["5_eval_commands"])
            self.assertIn("speech_ifeval", plan["stages"]["5_eval_commands"])
            self.assertIn("mmau", plan["stages"]["5_eval_commands"])
            self.assertIn("airbench_audio_suites", plan["stages"]["5_eval_commands"])
            self.assertIn("sysprompt", plan["stages"]["5_eval_commands"])

            # 核对 mm_local.KNOWN_RUNS 与 resolve_model 登记
            self.assertIn("sft88-audio-ce-1s", mm_local.KNOWN_RUNS)
            self.assertEqual(mm_local.KNOWN_RUN_SHORT["sft88-audio-ce-1s"], "#88")


class NativeVllmAndWorkerAudioTest(unittest.TestCase):
    """验证原生直跑 vLLM（零 Docker）、vllm.general_plugins 发现、音频 soundfile 回退与 run_t88 参数透传。"""

    def test_run_mm_job_native_worker_e2e_zero_docker_and_plugin_discovery(self):
        for signum in (signal.SIGTERM, signal.SIGINT):
            self.addCleanup(signal.signal, signum, signal.getsignal(signum))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "fake_model"
            model_dir.mkdir(parents = True, exist_ok = True)
            job_dir = root / "job"
            home_dir = root / "vllm_home"
            mock_pkg_dir = root / "mock_worker_pkg"
            mock_pkg_dir.mkdir(parents = True, exist_ok = True)

            # 模拟 mm_vllm_worker：纯 CPU 校验 PYTHONPATH 含 plugin、发现 vllm.general_plugins 入口点，写出 results.jsonl + engine.json
            (mock_pkg_dir / "mock_mm_vllm_worker.py").write_text(
                data = (
                    "import argparse\n"
                    "import importlib.metadata\n"
                    "import json\n"
                    "import os\n"
                    "import sys\n"
                    "from pathlib import Path\n"
                    "\n"
                    "parser = argparse.ArgumentParser()\n"
                    "parser.add_argument('--job-dir', required = True, type = Path)\n"
                    "args = parser.parse_args()\n"
                    "job_dir = args.job_dir.resolve()\n"
                    "plugin_dir = str(job_dir / 'plugin')\n"
                    "pythonpath = os.environ.get('PYTHONPATH', '').split(os.pathsep)\n"
                    "assert plugin_dir in pythonpath, f'missing plugin dir: {pythonpath}'\n"
                    "eps = list(importlib.metadata.entry_points(group = 'vllm.general_plugins'))\n"
                    "found = {ep.name: ep.value for ep in eps}\n"
                    "assert found.get('t72_qwen3_5_mllm') == 'pipeline.eval.vllm_mllm:register', found\n"
                    "requests = [\n"
                    "    json.loads(line)\n"
                    "    for line in (job_dir / 'requests.jsonl').read_text(encoding = 'utf-8').splitlines()\n"
                    "    if line.strip()\n"
                    "]\n"
                    "rows = [\n"
                    "    {'index': req['index'], 'token_ids': [11, 22, 248046], 'finish_reason': 'stop', 'prompt_len': len(req['prompt_token_ids'])}\n"
                    "    for req in requests\n"
                    "]\n"
                    "(job_dir / 'results.jsonl').write_text(\n"
                    "    data = '\\n'.join(json.dumps(row) for row in rows) + '\\n',\n"
                    "    encoding = 'utf-8',\n"
                    ")\n"
                    "(job_dir / 'engine.json').write_text(\n"
                    "    data = json.dumps({\n"
                    "        'version': 'mock-native-vllm',\n"
                    "        'plugin_value': found['t72_qwen3_5_mllm'],\n"
                    "        'home': os.environ.get('HOME'),\n"
                    "        'hf_hub_offline': os.environ.get('HF_HUB_OFFLINE'),\n"
                    "        'flashinfer_sampler': os.environ.get('VLLM_USE_FLASHINFER_SAMPLER'),\n"
                    "        'python': sys.executable,\n"
                    "    }),\n"
                    "    encoding = 'utf-8',\n"
                    ")\n"
                ),
                encoding = "utf-8",
            )

            orig_native_command = mm_vllm.native_command

            def _mock_native_command(vllm_python, job_dir, module = "pipeline.eval.mm_vllm_worker", home = None):
                self.assertEqual(module, "pipeline.eval.mm_vllm_worker")
                cmd, env = orig_native_command(
                    vllm_python = vllm_python,
                    job_dir = job_dir,
                    module = "mock_mm_vllm_worker",
                    home = home,
                )
                env["PYTHONPATH"] = env["PYTHONPATH"] + os.pathsep + str(mock_pkg_dir)
                return cmd, env

            logs: list[str] = []
            with (
                mock.patch.object(mm_vllm, "native_command", side_effect = _mock_native_command),
                mock.patch.object(gpqa_vllm, "image_info", side_effect = AssertionError("原生模式不应调用 docker image inspect")),
                mock.patch.object(gpqa_vllm, "run_worker", side_effect = AssertionError("原生模式不应调用 docker run_worker")),
            ):
                results, engine = mm_vllm.run_mm_job(
                    model_path = model_dir,
                    requests = [
                        {"index": 0, "seed": 1, "prompt_token_ids": [1, 2, 3], "max_tokens": 16},
                        {"index": 1, "seed": 2, "prompt_token_ids": [4, 5], "max_tokens": 16},
                    ],
                    settings = {"max_tokens": 16, "stop_token_ids": [248044, 248046]},
                    job_dir = job_dir,
                    home = home_dir,
                    mounts = [],
                    kind = "t88-native-test",
                    label = "ref",
                    log = logs.append,
                    vllm_python = Path(sys.executable),
                )

            self.assertEqual(sorted(results.keys()), [0, 1])
            self.assertEqual(results[0]["token_ids"], [11, 22, 248046])
            self.assertEqual(engine["mode"], "native")
            self.assertEqual(engine["vllm_python"], str(Path(sys.executable)))
            self.assertEqual(engine["plugin_value"], "pipeline.eval.vllm_mllm:register")
            self.assertEqual(engine["home"], str(home_dir.resolve()))
            self.assertEqual(engine["hf_hub_offline"], "1")
            self.assertEqual(engine["flashinfer_sampler"], "0")
            self.assertNotIn("image", engine)
            self.assertNotIn("image_id", engine)
            self.assertFalse(job_dir.exists())

            # 校验默认 native_command 构造的真实命令行与环境变量（含继承原有 PYTHONPATH）
            with mock.patch.dict(in_dict = os.environ, values = {"PYTHONPATH": "/extra/site"}):
                cmd, env = orig_native_command(
                    vllm_python = Path("/content/work/envs/mllm-vllm/bin/python"),
                    job_dir = root / "j2",
                    home = home_dir,
                )
            self.assertEqual(
                cmd,
                [
                    "/content/work/envs/mllm-vllm/bin/python",
                    "-m",
                    "pipeline.eval.mm_vllm_worker",
                    "--job-dir",
                    str((root / "j2").resolve()),
                ],
            )
            pp_entries = env["PYTHONPATH"].split(os.pathsep)
            self.assertEqual(pp_entries[:2], [str(mm_vllm.REPO), str((root / "j2").resolve() / "plugin")])
            self.assertEqual(pp_entries[2], "/extra/site")
            self.assertEqual(env["VLLM_NO_USAGE_STATS"], "1")
            self.assertEqual(env["DO_NOT_TRACK"], "1")
            self.assertEqual(env["PYTHONUNBUFFERED"], "1")

            # 校验 MM_VLLM_PYTHON 环境变量自动解析
            with mock.patch.dict(in_dict = os.environ, values = {"MM_VLLM_PYTHON": "/env/vllm/python"}):
                self.assertEqual(mm_vllm.resolve_vllm_python(vllm_python = None), Path("/env/vllm/python"))
                self.assertEqual(mm_vllm.resolve_vllm_python(vllm_python = Path("/arg/py")), Path("/arg/py"))

    def test_run_native_worker_terminates_process_group_on_stop(self):
        # 模拟收到 gpqa_vllm.Stop 时，run_native_worker 必须清理整个子进程组并重抛 Stop
        script = "import time; time.sleep(60)"
        cmd = [sys.executable, "-c", script]
        orig_popen = mm_vllm.subprocess.Popen
        spawned: list = []

        class _InterruptOncePopen(orig_popen):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                spawned.append(self)
                self._raised = False

            def wait(self, timeout = None):
                if not self._raised:
                    self._raised = True
                    raise gpqa_vllm.Stop(signum = signal.SIGTERM)
                return super().wait(timeout = timeout)

        logs: list[str] = []
        with mock.patch.object(mm_vllm.subprocess, "Popen", _InterruptOncePopen):
            with self.assertRaises(gpqa_vllm.Stop):
                mm_vllm.run_native_worker(command = cmd, env = dict(os.environ), log = logs.append)
        self.assertEqual(len(spawned), 1)
        self.assertIsNotNone(spawned[0].poll())

    def test_mm_vllm_worker_load_audio_soundfile_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. 无 torchcodec 时使用 mock soundfile 验证多声道均值与 1D contiguous float32 返回（任意环境均可跑）
            fake_stereo = np.stack(
                arrays = [
                    np.linspace(start = -0.2, stop = 0.2, num = 1600, dtype = np.float32),
                    np.linspace(start = 0.4, stop = 0.0, num = 1600, dtype = np.float32),
                ],
                axis = 1,
            )
            fake_sf = SimpleNamespace(
                read = lambda file, dtype = "float32", always_2d = True: (fake_stereo, 16000),
            )
            with mock.patch.dict(
                in_dict = sys.modules,
                values = {"torchcodec": None, "torchcodec.decoders": None, "soundfile": fake_sf},
            ):
                loaded = mm_vllm_worker.load_audio(path = str(root / "mock.wav"))
            self.assertEqual(loaded.ndim, 1)
            self.assertEqual(loaded.dtype, np.float32)
            self.assertTrue(loaded.flags["C_CONTIGUOUS"])
            np.testing.assert_allclose(actual = loaded, desired = fake_stereo.mean(axis = 1), atol = 1e-6)

            # 非 16kHz 且缺少 scipy 与 torchaudio 时必须报错提示
            fake_sf_24k = SimpleNamespace(
                read = lambda file, dtype = "float32", always_2d = True: (fake_stereo[:, :1], 24000),
            )
            with mock.patch.dict(
                in_dict = sys.modules,
                values = {
                    "torchcodec": None,
                    "torchcodec.decoders": None,
                    "soundfile": fake_sf_24k,
                    "scipy": None,
                    "scipy.signal": None,
                    "torchaudio": None,
                    "torchaudio.functional": None,
                },
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    mm_vllm_worker.load_audio(path = str(root / "mock24k.wav"))
                self.assertIn("24000", str(ctx.exception))

            # 2. 若环境装有真实 soundfile，端到端实测真实 WAV 单声道、双声道与非 16kHz 重采样
            if importlib.util.find_spec(name = "soundfile") is not None:
                mono_path = _write_wav(path = root / "mono16k.wav", seconds = 0.5, freq = 300.0)
                stereo_path = root / "stereo16k.wav"
                t = np.arange(8000, dtype = np.float32) / 16000.0
                ch0 = (0.2 * np.sin(2.0 * np.pi * 220.0 * t) * 32767.0).astype(np.int16)
                ch1 = (0.4 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
                interleaved = np.empty(shape = 16000, dtype = np.int16)
                interleaved[0::2] = ch0
                interleaved[1::2] = ch1
                with wave.open(f = str(stereo_path), mode = "wb") as wf:
                    wf.setnchannels(2)
                    wf.setsampwidth(2)
                    wf.setframerate(16000)
                    wf.writeframes(interleaved.tobytes())

                with mock.patch.dict(in_dict = sys.modules, values = {"torchcodec": None, "torchcodec.decoders": None}):
                    arr_mono = mm_vllm_worker.load_audio(path = str(mono_path))
                    arr_stereo = mm_vllm_worker.load_audio(path = str(stereo_path))
                self.assertEqual(arr_mono.shape, (8000,))
                self.assertEqual(arr_mono.dtype, np.float32)
                self.assertTrue(arr_mono.flags["C_CONTIGUOUS"])
                self.assertEqual(arr_stereo.shape, (8000,))
                self.assertEqual(arr_stereo.dtype, np.float32)
                self.assertTrue(arr_stereo.flags["C_CONTIGUOUS"])

                if (
                    importlib.util.find_spec(name = "scipy") is not None
                    or importlib.util.find_spec(name = "torchaudio") is not None
                ):
                    wav24 = root / "mono24k.wav"
                    pcm24 = (0.15 * np.sin(2.0 * np.pi * 260.0 * np.arange(12000) / 24000.0) * 32767.0).astype(np.int16)
                    with wave.open(f = str(wav24), mode = "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(24000)
                        wf.writeframes(pcm24.tobytes())
                    with mock.patch.dict(in_dict = sys.modules, values = {"torchcodec": None, "torchcodec.decoders": None}):
                        arr_resamp = mm_vllm_worker.load_audio(path = str(wav24))
                    self.assertEqual(arr_resamp.ndim, 1)
                    self.assertEqual(arr_resamp.dtype, np.float32)
                    self.assertTrue(arr_resamp.flags["C_CONTIGUOUS"])
                    self.assertAlmostEqual(arr_resamp.shape[0], 8000, delta = 8)

    def test_prepare_t88_and_mm_local_vllm_python_forwarding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vllm_py = Path("/content/work/envs/mllm-vllm/bin/python")
            # 1. mm_local CLI 解析 --vllm-python，run_vllm（评测与 --check）均透传给 mm_vllm.run_mm_job
            parsed_mm = mm_local.parse_args(argv = [
                "--vllm-python", str(vllm_py),
                "--py-ifeval", "/content/work/envs/mllm-train/bin/python",
                "--tmp-root", str(root / "mm_tmp"),
                "--prep-root", str(root / "prep"),
            ])
            self.assertEqual(parsed_mm.vllm_python, vllm_py)
            self.assertEqual(parsed_mm.py_ifeval, Path("/content/work/envs/mllm-train/bin/python"))

            fake_prompter = SimpleNamespace(
                tokenizer = SimpleNamespace(convert_tokens_to_ids = lambda token: 248046 if token == "<|im_end|>" else 248044),
                render = lambda content, thinking, system = None: "prompt",
                ids = lambda text: [1, 2, 3],
                expected_len = lambda ids, content, audio_timestamp_interval = None: 3,
            )
            fake_model = {
                "label": "ref",
                "projector": root / "proj.safetensors",
                "language_model": None,
                "export": root / "export",
                "audio_timestamp_interval": None,
            }
            bench = mm_bench.variant(name = "ifeval", mode = "nothink")
            reqs = [{"rid": "r0", "content": [{"type": "text", "text": "hello"}]}]
            for is_check in (False, True):
                with (
                    mock.patch.object(mm_vllm, "prepare_export", return_value = root / "export"),
                    mock.patch.object(
                        mm_vllm,
                        "run_mm_job",
                        return_value = ({0: {"index": 0, "token_ids": [10], "finish_reason": "stop", "prompt_len": 3}}, {"mode": "native"}),
                    ) as mocked_run,
                ):
                    mm_local.run_vllm(
                        args = parsed_mm,
                        model = fake_model,
                        bench = bench,
                        requests = reqs,
                        prompter = fake_prompter,
                        job_dir = root / f"job_{int(is_check)}",
                        log = lambda msg: None,
                        check = is_check,
                    )
                self.assertEqual(mocked_run.call_args.kwargs["vllm_python"], vllm_py)

            # 2. prepare_t88 sample-teacher 传入 --vllm-python 且不传 --docker-home 时，自动回落到 job_dir.parent / "vllm-home"
            prompts_path = root / "prompts.jsonl"
            write_jsonl(
                path = prompts_path,
                rows = [{
                    "sample_id": "s0",
                    "prompt_format": "chat",
                    "thinking": False,
                    "modality": "audio",
                    "teacher_system": None,
                    "teacher_content": [{"type": "text", "text": "Say hi."}],
                    "student_content": [{"type": "audio", "path": str(root / "a.wav")}],
                }],
            )
            job_dir = root / "tmp_run" / "teacher_job"
            samp_args = prepare_t88.parse_args(argv = [
                "sample-teacher",
                "--prompts", str(prompts_path),
                "--out-dir", str(root / "cands"),
                "--model-dir", str(root / "mllm"),
                "--export-dir", str(root / "tmp_run" / "export"),
                "--job-dir", str(job_dir),
                "--vllm-python", str(vllm_py),
                "--no-gpu-lock",
                "--candidates-per-prompt", "1",
                "--temperature", "1.0",
                "--top-p", "0.95",
                "--top-k", "20",
                "--presence-penalty", "0.0",
                "--max-tokens", "64",
            ])
            samp_args.gpu_lock = None
            fake_samp_prompter = SimpleNamespace(
                processor = SimpleNamespace(),
                tokenizer = SimpleNamespace(
                    convert_tokens_to_ids = lambda token: 248046 if token == "<|im_end|>" else 248044,
                    decode = lambda token_ids, skip_special_tokens = True: "hi",
                ),
                ids = lambda text: [1, 2, 3],
            )
            with (
                mock.patch.object(mm_local, "Prompter", return_value = fake_samp_prompter),
                mock.patch.object(prepare_t88, "render_messages", return_value = "rendered"),
                mock.patch.object(prepare_t88, "build_seed_prefixes", return_value = {}),
                mock.patch.object(mm_vllm, "prepare_export", return_value = root / "tmp_run" / "export"),
                mock.patch.object(
                    mm_vllm,
                    "run_mm_job",
                    return_value = ({0: {"index": 0, "token_ids": [10, 248046], "finish_reason": "stop"}}, {"mode": "native"}),
                ) as mocked_job,
            ):
                prepare_t88.run_sample_teacher(args = samp_args)
            self.assertEqual(mocked_job.call_args.kwargs["vllm_python"], vllm_py)
            self.assertEqual(mocked_job.call_args.kwargs["home"], job_dir.parent / "vllm-home")

    def test_run_t88_dry_run_colab_native_vllm_forwarding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vllm_py = "/content/work/envs/mllm-vllm/bin/python"
            ifeval_py = "/content/work/envs/mllm-train/bin/python"
            args = run_t88.parse_args(argv = [
                "--run-name", "sft88-audio-ce-1s",
                "--model-dir", str(root / "qwen3.5-2b-mllm"),
                "--init-checkpoint", str(root / "init_ckpt"),
                "--reuse-t84-rounds", str(root / "t84_rounds"),
                "--work-dir", str(root / "work_t88"),
                "--output-dir", str(root / "runs" / "v2b-2b-cpt77-sft88-audio-ce-1s"),
                "--vllm-python", vllm_py,
                "--py-ifeval", ifeval_py,
                "--no-offload-optimizer",
                "--fleurs-batch-size", "32",
                "--prep-root", str(root / "eval" / "prep"),
                "--fleurs-dir", str(root / "eval" / "fleurs"),
                "--candidates-per-prompt", "2",
                "--temperature", "1.0",
                "--top-p", "0.95",
                "--top-k", "20",
                "--presence-penalty", "1.5",
                "--max-tokens", "81920",
                "--lr", "5e-6",
                "--language-model-lr", "1e-6",
                "--warmup-steps", "20",
                "--max-steps", "300",
                "--batch-size", "4",
                "--save-every", "100",
                "--audio-timestamp-interval", "1.0",
                "--eval-optional", "mmau",
                "--dry-run",
            ])
            buf = io.StringIO()
            with contextlib.redirect_stdout(new_target = buf):
                plan = run_t88.run_pipeline(args = args)

            # 1. sample-teacher 收到 --vllm-python 且可被 prepare_t88.parse_args 完整解析
            sample_cmd = plan["stages"]["2_sample_teacher"]
            self.assertIn("--vllm-python", sample_cmd)
            self.assertEqual(sample_cmd[sample_cmd.index("--vllm-python") + 1], vllm_py)
            parsed_sample = prepare_t88.parse_args(argv = sample_cmd[3:])
            self.assertEqual(parsed_sample.vllm_python, Path(vllm_py))

            # 2. --no-offload-optimizer 使 train_cmd 不再包含 --offload-optimizer
            train_cmd = plan["stages"]["4_train_ce"]
            self.assertNotIn("--offload-optimizer", train_cmd)
            self.assertFalse(plan["parameters"]["train"]["offload_optimizer"])

            # 3. mm_local 评测命令全部透传 --vllm-python 与 --py-ifeval 且可被 mm_local.parse_args 完整解析
            for bench_key in ("makesense_ts", "speech_ifeval", "mmau"):
                cmd = plan["stages"]["5_eval_commands"][bench_key]
                self.assertIn("--vllm-python", cmd)
                self.assertEqual(cmd[cmd.index("--vllm-python") + 1], vllm_py)
                self.assertIn("--py-ifeval", cmd)
                self.assertEqual(cmd[cmd.index("--py-ifeval") + 1], ifeval_py)
                parsed_eval = mm_local.parse_args(argv = cmd[3:])
                self.assertEqual(parsed_eval.vllm_python, Path(vllm_py))
                self.assertEqual(parsed_eval.py_ifeval, Path(ifeval_py))

            # 4. fleurs_18 透传 --batch-size 32 且可被 run_eval.parse_args 完整解析
            fleurs_cmd = plan["stages"]["5_eval_commands"]["fleurs_18"]
            self.assertIn("--batch-size", fleurs_cmd)
            self.assertEqual(fleurs_cmd[fleurs_cmd.index("--batch-size") + 1], "32")
            parsed_fleurs = run_eval.parse_args(argv = fleurs_cmd[3:])
            self.assertEqual(parsed_fleurs.batch_size, 32)
            self.assertEqual(parsed_fleurs.engine, "hf")


if __name__ == "__main__":
    unittest.main()
