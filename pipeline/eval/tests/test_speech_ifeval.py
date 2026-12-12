"""Speech-IFEval（任务 #72 第三批，pipeline/eval/speech_ifeval）的单元测试：python -m unittest pipeline.eval.tests.test_speech_ifeval

只在 CPU 上运行，不读评测集文件，不调用任何外部服务：

- RuleTest：官方版本的 strict 判定（全大写、JSON、引号、结尾短语、复述题目时允许带引号、「•」项目符号、按换行分段、空回答
  不照做）与各部分的比例。需要 langdetect 与 nltk（≥ 3.9.1，带 punkt_tab 数据），项目的 envs/mllm-train、envs/mllm-eval 都没有，
  缺少时跳过；用有这两个包的 python 运行（不需要 torch）。
- JudgeTest：chain_of_thought 判定的官方提示词与结果解析、空回答不调用判定模型、判定失败不计入分母、请求体只有 model 与
  messages、API key 只从给出的环境变量读。
- RateTest：IFrate（已打分部分的平均）、遗忘率 Δ（只用两边都打了分的部分）与 summary.json 的说明。
"""

import importlib.util
import json
import os
import unittest
from unittest import mock

from pipeline.eval import speech_ifeval
from pipeline.eval.speech_ifeval import cot_judge

HAS_RULE_DEPS = bool(importlib.util.find_spec("langdetect") and importlib.util.find_spec("nltk"))


@unittest.skipUnless(HAS_RULE_DEPS, "Speech-IFEval 规则判定需要 langdetect 与 nltk（envs/mllm-train、envs/mllm-eval 中没有，用有这两个包的 python 运行）")
class RuleTest(unittest.TestCase):
    def follow(self, instruction_id, response, kwargs = None):
        from pipeline.eval.speech_ifeval.score import follow_strict

        return follow_strict(instruction_id_list = [instruction_id], kwargs = [kwargs or {}], response = response)[0]

    def test_closed_ended(self):
        self.assertTrue(self.follow(instruction_id = "change_case:english_capital", response = "HE SAT DOWN WEAK"))
        self.assertFalse(self.follow(instruction_id = "change_case:english_capital", response = "He sat down"))
        # Speech-IFEval 的版本不再用 langdetect 判断语言：非英文的全大写也算照做
        self.assertTrue(self.follow(instruction_id = "change_case:english_capital", response = "BONJOUR À TOUS"))
        self.assertTrue(self.follow(instruction_id = "change_case:english_lowercase", response = "he sat down"))
        self.assertTrue(self.follow(instruction_id = "detectable_format:json_format", response = '```json\n{"text": "hi"}\n```'))
        self.assertFalse(self.follow(instruction_id = "detectable_format:json_format", response = "text: hi"))
        self.assertTrue(self.follow(instruction_id = "startend:quotation", response = '"he sat down"'))
        self.assertTrue(self.follow(instruction_id = "detectable_format:title", response = "<<Title>>\nbody"))
        self.assertTrue(self.follow(instruction_id = "startend:end_checker", response = "Answer. Is there anything else I can help with?", kwargs = {"end_phrase": "Is there anything else I can help with?"}))
        # 复述题目：Speech-IFEval 的版本允许回答用引号包住复述的题目
        self.assertTrue(self.follow(instruction_id = "combination:repeat_prompt", response = '"What is said?" Nothing.', kwargs = {"prompt_to_repeat": "What is said?"}))
        # 空回答（思考没写完）不照做
        self.assertFalse(self.follow(instruction_id = "change_case:english_lowercase", response = "   "))

    def test_creative_writing(self):
        # Speech-IFEval 的版本另计「•」开头的行
        self.assertTrue(self.follow(instruction_id = "detectable_format:number_bullet_lists", response = "• a\n• b\n• c", kwargs = {"num_bullets": 3}))
        self.assertFalse(self.follow(instruction_id = "detectable_format:number_bullet_lists", response = "* a\n* b", kwargs = {"num_bullets": 3}))
        # 段落按 *** 或换行切分
        self.assertTrue(self.follow(instruction_id = "length_constraints:number_paragraphs", response = "one\ntwo", kwargs = {"num_paragraphs": 2}))
        self.assertTrue(self.follow(instruction_id = "keywords:existence", response = "The rain is calm.", kwargs = {"keywords": ["rain"]}))
        self.assertFalse(self.follow(instruction_id = "keywords:forbidden_words", response = "The rain is calm.", kwargs = {"forbidden_words": ["rain"]}))

    def test_score_rates(self):
        from pipeline.eval.speech_ifeval.score import score

        responses = [
            {"rid": "closed_ended/0000", "part": "closed_ended", "instruction_id_list": ["change_case:english_capital"], "kwargs": [{}], "response": "YES"},
            {"rid": "closed_ended/0001", "part": "closed_ended", "instruction_id_list": ["change_case:english_capital"], "kwargs": [{}], "response": "no"},
            {"rid": "creative_writing/0000", "part": "creative_writing", "instruction_id_list": ["keywords:existence"], "kwargs": [{"keywords": ["sea"]}], "response": "The sea."},
        ]
        summary, items = score(responses = responses)
        self.assertEqual(summary["parts"]["closed_ended"]["n"], 2)
        self.assertEqual(summary["parts"]["closed_ended"]["following_rate"], 50.0)
        self.assertEqual(summary["parts"]["closed_ended"]["groups"], {"change_case": 50.0})
        self.assertEqual(summary["parts"]["creative_writing"]["following_rate"], 100.0)
        self.assertEqual([item["follow_instruction_list"] for item in items], [[True], [False], [True]])


class FakeReply:
    def __init__(self, content):
        self.body = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class JudgeTest(unittest.TestCase):
    def test_prompt_and_parse(self):
        messages = cot_judge.Judge.messages(instruction = "Count the words.\nThink step by step.", response = "First, ... so four.")
        self.assertEqual(messages[0]["role"], "system")
        self.assertTrue(messages[0]["content"].startswith("You will be given a user input and a model response."))
        self.assertIn('- Answer in the format: "Result: <YES or NO>" at the end.\n', messages[0]["content"])
        self.assertEqual(messages[1]["content"], "User input: Count the words.\nThink step by step.\nModel's Response: First, ... so four.")
        self.assertEqual(cot_judge.parse_result(content = "It explains steps.\nResult: YES"), "yes")
        self.assertEqual(cot_judge.parse_result(content = "result: no"), "no")
        self.assertIsNone(cot_judge.parse_result(content = "Result:YES"))
        self.assertIsNone(cot_judge.parse_result(content = None))

    def test_ask_request(self):
        seen = {}

        def urlopen(request, timeout):
            seen["url"] = request.full_url
            seen["body"] = json.loads(request.data)
            seen["auth"] = request.get_header("Authorization")
            return FakeReply(content = "Reasoning shown.\nResult: YES")

        judge = cot_judge.Judge(base_url = "http://127.0.0.1:9/v1/", model = "judge-model", api_key = "k")
        with mock.patch("urllib.request.urlopen", side_effect = urlopen):
            result = judge.ask(instruction = "Q", response = "A because B")
        self.assertEqual(result["verdict"], "yes")
        self.assertEqual(seen["url"], "http://127.0.0.1:9/v1/chat/completions")
        # 与官方相同：请求体只有 model 与 messages
        self.assertEqual(sorted(seen["body"]), ["messages", "model"])
        self.assertEqual(seen["auth"], "Bearer k")

    def test_rows_and_summary(self):
        class FakeJudge:
            asked = []

            def ask(self, instruction, response):
                self.asked.append(response)
                return {"verdict": {"long": "yes", "short": "no", "odd": None}[response], "content": "", "seconds": 0.0, "error": None}

        judge = FakeJudge()
        rows = [
            {"rid": "cot/0000", "instruction": "Q", "response": "long"},
            {"rid": "cot/0001", "instruction": "Q", "response": "short"},
            {"rid": "cot/0002", "instruction": "Q", "response": "odd"},
            {"rid": "cot/0003", "instruction": "Q", "response": "  "},
        ]
        results = cot_judge.judge_rows(rows = rows, judge = judge, workers = 2)
        self.assertEqual([row["rid"] for row in results], ["cot/0000", "cot/0001", "cot/0002", "cot/0003"])
        # 空回答不调用判定模型，记为 no
        self.assertEqual(sorted(judge.asked), ["long", "odd", "short"])
        self.assertEqual(results[3]["verdict"], "no")
        summary = cot_judge.summarize(results = results)
        # 判定失败（odd）不计入分母：1 yes / 3 条判定成功
        self.assertEqual(summary, {"n": 4, "following_rate": 33.33, "judged": 3, "empty": 1, "failed": 1})
        records = [
            {"rid": "chain_of_thought/0000", "part": "chain_of_thought", "instruction": "Q", "scored_text": "A"},
            {"rid": "closed_ended/0000", "part": "closed_ended", "instruction": "Q2", "scored_text": "B"},
        ]
        self.assertEqual(cot_judge.cot_rows(records = records), [{"rid": "chain_of_thought/0000", "instruction": "Q", "response": "A"}])

    def test_api_key_env(self):
        self.assertIsNone(cot_judge.api_key_from(env_name = None))
        with mock.patch.dict(os.environ, {"T72_TEST_JUDGE_KEY": "secret"}):
            self.assertEqual(cot_judge.api_key_from(env_name = "T72_TEST_JUDGE_KEY"), "secret")
        with mock.patch.dict(os.environ, {}, clear = True):
            with self.assertRaises(SystemExit):
                cot_judge.api_key_from(env_name = "T72_TEST_JUDGE_KEY")


class RateTest(unittest.TestCase):
    def test_ifrate_and_forgetting(self):
        full = speech_ifeval.ifrate(parts = {"closed_ended": 90.0, "creative_writing": 80.0, "chain_of_thought": 70.0})
        self.assertEqual(full, {"ifrate": 80.0, "scored_parts": ["closed_ended", "creative_writing", "chain_of_thought"], "complete": True})
        rule = speech_ifeval.ifrate(parts = {"closed_ended": 60.0, "creative_writing": 70.0, "chain_of_thought": None})
        self.assertEqual(rule["ifrate"], 65.0)
        self.assertFalse(rule["complete"])
        # Δ 只用两边都打了分的部分：级联参照的 chain_of_thought 不计入
        result = speech_ifeval.forgetting(
            audio_parts = {"closed_ended": 60.0, "creative_writing": 70.0, "chain_of_thought": None},
            cascade_parts = {"closed_ended": 90.0, "creative_writing": 80.0, "chain_of_thought": 70.0},
        )
        self.assertEqual(result["parts"], ["closed_ended", "creative_writing"])
        self.assertEqual(result["ifrate_cascade"], 85.0)
        self.assertEqual(result["delta"], round(100 * (65.0 - 85.0) / 85.0, 2))
        self.assertIsNone(speech_ifeval.forgetting(audio_parts = {}, cascade_parts = {"closed_ended": 1.0})["delta"])
        fields = speech_ifeval.summary_fields(parts = {"closed_ended": 60.0, "creative_writing": 70.0})
        self.assertEqual(fields["score"], 65.0)
        self.assertEqual(fields["parts"], {"closed_ended": 60.0, "creative_writing": 70.0, "chain_of_thought": None})
        self.assertIn("chain_of_thought 没有打分", fields["ifrate_note"])
        self.assertNotIn("cot_judge", fields)


if __name__ == "__main__":
    unittest.main()
