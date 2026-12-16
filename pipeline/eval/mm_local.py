"""多模态评测（任务 #72）的本机驱动程序：识图、视频、音频问答与指令、音视频混合，按计划表中的（模型，评测集，模式）排队。

    python -m pipeline.eval.mm_local [--plan pipeline/eval/mm_plan.json] [--models ...] [--benches ...] [--modes ...] [--dry-run]
    python -m pipeline.eval.mm_local --plan <冒烟计划> --limit 4 --out-root <冒烟测试目录>   # 冒烟测试
    python -m pipeline.eval.mm_local --models ref --benches mmmu --modes nothink --check 4 --out-root <核对目录>   # 与 transformers 核对

计划表（--plan，JSON）：{模型标签: {评测集: [模式, …]}}，模式为 nothink（非思考）或 think（思考），按模型分别指定评测集与
模式，不做笛卡儿积；--models、--benches、--modes 在计划中再筛选。各模式的采样都取自 Qwen3.5-2B 模型卡（mm_bench.SAMPLING：
识图与视频用模型卡识图、视频评测的设置，语音与音视频用模型卡「文本任务」的设置），生成上限统一 81,920（模型卡建议）。

生成中检测循环（两种模式都启用，--loop-check-every，0 为不检测）：判定用回放数据筛掉循环的规则
（pipeline/replay/degeneration.py，参数用那里的默认值，按 token id 判定原样循环与近似循环），每条每多生成
--loop-check-every 个 token 判定一次。原样循环判出即停；近似循环判出后再生成 --loop-near-wait（N）个 token，到那时最新的
窗口仍达阈值才停（N = 1024，用户 12-11 确定；N 为 0 时判出即停）。写到上限的回答结束时按同样的规则再判定一次。
停下的回答 finish_reason 记为 loop，loop_kind 为 exact（原样）或 near（近似），loop_onset 为判定出的起点
（pipeline/eval/loop_stop.py）。这些回答照常打分：思考模式没写完思考的按答错，非思考模式从截断处之前的文字中抽答案；
是否本可以在之后答完无法判断。

流程：
1. 准备（只用 CPU、不拿 GPU 锁）：还没准备好的评测集交给一个后台的 pipeline/eval/mm_prepare.py 进程，把题目和媒体
   整理到 --prep-root（各模型、两种模式共用，已准备的跳过），日志 <out-root>/prepare.log；GPU 先做已经准备好的评测集。
2. 评测：分两个阶段，先做全部评测集的非思考模式，再做全部评测集的思考模式（用户 12-11 定）。每个阶段内评测集按
   mm_bench.DEFAULT_ORDER，每个评测集把计划中各模型（顺序为 ref、其他运行、只训练 projector 的模型）这一模式的项目做完，
   再做下一个评测集。结果目录 <out-root>/<模型标签>/<评测集>@<模式>/，
   已有 summary.json 时跳过（可续跑），单项失败记下原因、继续下一项。每一项开始前在 <工作目录>/gpu.lock 上排队（与 flock
   命令同一种锁），拿到锁后等上一个任务的显存降到 --busy-mib 以下，结束后释放。四类评测（image、video、audio、av）都用
   vLLM：载入完整的融合模型（树外模型 pipeline/eval/vllm_mllm.py，语言模型与视觉塔是 vLLM 原生的 Qwen3.5，音频塔、
   projector 与音频 / 音视频的预处理用融合模型目录自己的代码），语言模型与 projector 换成要评测的那一份（导出见
   pipeline/eval/mm_vllm.py）。音频与音视频的任务不做 vLLM 的多模态内存估计（skip_mm_profiling），显存占用比例用
   --gpu-memory-utilization-unprofiled。思考模式只拿 </think> 之后的回答打分，没写完思考的按答错算（Video-MME 自己处理）。
3. 汇总：<out-root>/summary.md、summary.json，开头写生成上限与采样设置，分「识图与视频」「语音与音视频」两张表，每个
   （评测集，模式）一行，计划中的各模型一列（计划中没有的格子写「不评测」），识图与视频另加同一模式的模型卡数值，表下
   列出因循环提前结束的条数；每做完一个评测集重写一次。只读 <标签>/<评测集>@<模式>/ 下的结果，其他目录（例如 first-pass/）不读。

每一项的输出：summary.json（主指标 score 与分项、模式、生成设置、推理引擎与用时、提示长度核对）、summary.md、
predictions.jsonl（逐条：题号、答案、回答原文、抽出的答案、是否答对）、run.log。

模型标签：ref 为融合模型自带的原始语言模型，projector 用只训练 projector 时第 2,700 步的检查点（识图、视频的输入不经过
projector，ref 即原始 Qwen3.5-2B；语音、音视频中 ref 是 #80 的起点）；<运行>@<步数> 为 --runs-root/v2b-2b-cpt77-<运行>/
checkpoint-<7 位步数>/ 中的 language_model.safetensors 与 projector.safetensors；cpt-proj-2b@<步数> 为只训练 projector 的
整轮 2B（与 #80 同起点、同 projector 设置，语言模型始终冻结；--cpt-proj-root/checkpoint-<7 位步数>/projector.safetensors，
语言模型为原版），只评测语音、音视频。projector 都用续写格式训练（音频标记后直接接转写和 <|endoftext|>，不套聊天模板）；
评测时语音问答照常用对话格式。检查点文件不存在的模型（例如还没有训练完的 cpt-proj-2b）记为失败并跳过，其他模型照常做。
汇总表只列计划中的模型，列名写明各标签是什么模型（原版 Qwen3.5-2B 不能接收音频），见 model_name。

第三批（计划表 pipeline/eval/mm_plan_t72_extra.json，结果放在单独的 --out-root，免得改写第二轮的汇总表）：ifeval（只有
文字）、speech_ifeval（语音输入）与 speech_ifeval_cascade（官方的级联参照：音频的文字描述代替音频，只有文字）、makesense_ts
（时间段提问）。只有文字的项目（kind 为 text）同样载入完整的融合模型，请求中没有媒体，ref 即原始 Qwen3.5-2B；采样用模型卡
「文本任务」的设置。打分：ifeval 用 pipeline/eval/ifeval（--py-ifeval）；Speech-IFEval 的两个规则部分用官方版本的
pipeline/eval/speech_ifeval（--py-ifeval），chain_of_thought 部分只在给了 --cot-judge-base-url、--cot-judge-model 时由判定
模型打分（pipeline/eval/speech_ifeval/cot_judge.py，也可以事后补判），没有判定时 IFrate 只计规则部分并注明；makesense_ts
在本进程中按 pipeline/eval/scoring.py 打分。汇总表另有「纯文字」一张表与 Speech-IFEval 的遗忘率表。

时间段提问另有三种输入（同样的片段、窗口、提问与打分，共用 makesense_ts 的准备结果）：makesense_ts_json（只有文字：词级
时间戳的 JSON 加提问，ref 即原始 Qwen3.5-2B）、makesense_ts_audiojson（kind 为 audio：音频与 makesense_ts 相同，后面接与
makesense_ts_json 相同的文字）与 makesense_ts_audiojson_answer（kind 为 audio：与 makesense_ts_audiojson 相同，文字最后再接
一个空行与参考答案，英文提问为 "Reference answer: …"、中文提问为「参考答案：…」）。四者都用边界容差规则打分
（pipeline/eval/makesense_ts.py 的 judge，用户 12-13 确定）：回答里能找到该段原文、且找不到窗口外紧挨的词即算找到；
分析、解释等其他文字不计入判断。主指标为找到该段的比例（窗口正常的题，即窗口不含片段的全部词的题；ok_share_proper，
越高越好）；汇总表另有一张把各模型与输入放在一起的表。汇总前，主指标或规则版本不是现在的写法的时间段提问结果按
predictions.jsonl 中的回答与 --prep-root 下准备的题目重新打分、改写 summary.json 与 summary.md（不重新生成，不改 predictions.jsonl；已经是现在的写法的跳过），--summary-only 同样会做。

--check K：对每个评测集取前 K 条，同一份提示与媒体分别用 vLLM（贪心、首步 logits）与 transformers（融合模型自己的
forward / generate，pipeline/eval/mm_hf.py，贪心、首步 logits）生成，比较展开后的提示 token、首步 logits 最大的 5 个 token
与生成结果，写 <out-root>/<模型标签>/<评测集>@<模式>/check.json。transformers 一侧：纯音频用 --py-audio（有 soundfile），
其余用 --py-hf（有 flash-linear-attention，长序列的线性注意力层需要它）；音视频直接读视频文件（融合 processor 自己解码）。
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import traceback
import zlib
from pathlib import Path

from pipeline.audio_anchor import (
    estimate_audio_tokens,
    estimate_av_tokens,
    has_av_timing_metadata,
    resolve_audio_timestamp_interval,
)
from pipeline.eval import mm_bench, mm_media, mm_prepare, mm_score
from pipeline.eval.gpqa_vllm import Stop
from pipeline.eval.mm_bench import BENCHES, CARD, MODES, SAMPLING, SEED

REPO = Path(__file__).resolve().parents[2]
# 只训练 projector 的整轮 2B（与 #80 同起点、同 projector 设置，语言模型始终冻结）的模型标签前缀：cpt-proj-2b@<步数>
CPT_PROJ_PREFIX = "cpt-proj-2b@"
# v2b 训练清单一整轮的步数
CPT_PROJ_STEPS = 317483
BUSY_POLL_SECONDS = 300
RELEASE_WAIT_SECONDS = 180
PREP_RANK = {"belebele": -1, "videomme": 1, "dailyomni": 2, "worldsense": 3}
# 生成中每多生成这么多 token 判定一次循环（用户 12-11 确认；一次判定在 8 万 token 上约 13 毫秒，见 pipeline/eval/loop_stop.py）
LOOP_CHECK_EVERY = 512
# 近似循环判出后再生成这么多 token，到那时最新的窗口仍达阈值才停（N，用户 12-11 确定）
LOOP_NEAR_WAIT = 1024
# 每个（模型，评测集，模式）的 GPU 时间估计（分钟，含约 1.5 分钟的载入），只用于 --dry-run。非思考以 2026-12-11 正式评测
# 第一轮（RTX 5090）的用时为底；思考按每题数千 token 的思考与约 2,000–8,000 token/s 的整体吞吐估计。生成上限 81,920 下，
# 写到上限的回答单条约 200–290 token/s，最后几条单独写完的尾部约 5–7 分钟。生成中检测循环后（冒烟：MMMU 思考的循环在
# 1,536 与 3,584 个 token 处停下，判定本身每 20 秒的生成只占约 0.02 秒），能判定出的循环不再写到上限；规则判定不出的长回答
# 仍会写到上限，所以思考各项只按每项少一条写到上限的尾部（约 5 分钟）估计。
MINUTES = {
    ("mmmu", "nothink"): 15, ("mmmu", "think"): 25,
    ("mmbench", "nothink"): 12, ("mmbench", "think"): 35,
    ("ocrbench", "nothink"): 8, ("ocrbench", "think"): 10,
    ("mathvista", "nothink"): 12, ("mathvista", "think"): 25,
    ("mmau", "nothink"): 6, ("mmau", "think"): 10,
    ("mmar", "nothink"): 6, ("mmar", "think"): 10,
    ("mmsu", "nothink"): 10, ("mmsu", "think"): 35,
    ("vb_openbookqa", "nothink"): 10, ("vb_openbookqa", "think"): 7,
    ("vb_mmsu", "nothink"): 20, ("vb_mmsu", "think"): 30,
    ("vb_ifeval", "nothink"): 10, ("vb_ifeval", "think"): 10,
    ("videomme", "nothink"): 60, ("videomme", "think"): 95,
    ("belebele", "nothink"): 20, ("belebele", "think"): 40,
    ("dailyomni", "nothink"): 40, ("dailyomni", "think"): 55,
    ("worldsense", "nothink"): 120, ("worldsense", "think"): 145,
    # 第三批：12-13 冒烟（ref，每项 8 条）每条的平均生成长度（IFEval 非思考约 300、思考约 5,200 token；Speech-IFEval 非思考
    # 约 1,200–1,600、思考约 5,500–5,900；时间段提问非思考约 60、思考约 3,200）乘条数，按第二轮满载时约 8,000–13,000 token/s
    # 的吞吐、约 1 分钟的载入与写到上限的尾部估计
    ("ifeval", "nothink"): 3, ("ifeval", "think"): 10,
    ("speech_ifeval_cascade", "nothink"): 6, ("speech_ifeval_cascade", "think"): 18,
    ("speech_ifeval", "nothink"): 6, ("speech_ifeval", "think"): 18,
    ("makesense_ts", "nothink"): 2, ("makesense_ts", "think"): 5,
    # 时间段提问的纯文字变体：12-13 冒烟（ref，每项 8 条）每条的平均生成长度（非思考约 1,450、思考约 11,000 token），乘 608 条，
    # 按 makesense_ts 正式评测满载时约 10,000 token/s 的吞吐、约 1 分钟的载入与写到上限的尾部估计
    ("makesense_ts_json", "nothink"): 3, ("makesense_ts_json", "think"): 15,
    # 音频加词级时间戳：12-13 冒烟（#80 最后一步，每项 8 条）每条的平均生成长度（非思考约 230、思考约 8,600 token），乘 608 条；
    # 提示与纯文字变体一样带整段 JSON，吞吐按纯文字变体正式评测的约 6,800 token/s，另加约 1 分钟的载入与写到上限的尾部
    ("makesense_ts_audiojson", "nothink"): 3, ("makesense_ts_audiojson", "think"): 18,
    # 音频、词级时间戳加参考答案：12-13 冒烟（#80 最后一步，每项 8 条）每条的平均生成长度（非思考约 240、思考约 6,100 token）与
    # 音频加词级时间戳的冒烟相当或更短；按音频加词级时间戳正式评测的实测（非思考 3.4 分钟；思考 16.7 分钟，每条平均约 11,800
    # token，约 7,600 token/s）按比例估计
    ("makesense_ts_audiojson_answer", "nothink"): 4, ("makesense_ts_audiojson_answer", "think"): 13,
}
# 时间段提问（边界容差规则）主指标的名称与「找到」的说明（用户 12-13 定的写法），汇总表与对比表都用它们
MAKESENSE_SCORE_LABEL = "找到该段的比例（窗口正常的题）"
MAKESENSE_FOUND_RULE = "回答里能找到该段原文、且找不到窗口外紧挨的词即算找到；分析、解释等其他文字不计入判断。"
METRIC = {
    "mmmu": "acc（validation）",
    "mmbench": "CircularEval acc（dev v1.1）",
    "ocrbench": "答对题数 / 10",
    "mathvista": "acc（规则抽取）",
    "videomme": "acc（全部题目为分母）",
    "mmau": "acc（string_match）",
    "mmar": "acc（string_match）",
    "mmsu": "acc（官方：格式错误不计）",
    "vb_openbookqa": "acc",
    "vb_mmsu": "acc",
    "vb_ifeval": "四项平均（VoiceBench final）",
    "belebele": "各语言 acc 平均",
    "dailyomni": "acc",
    "worldsense": "acc",
    "ifeval": "prompt 级 strict（%）",
    "speech_ifeval": "IFrate（已打分部分遵循率的平均，%）",
    "speech_ifeval_cascade": "IFrate（已打分部分遵循率的平均，%）",
    **{name: MAKESENSE_SCORE_LABEL + "（边界容差规则，%，越高越好）" for name in mm_bench.MAKESENSE_BENCHES},
}


def log_to(path: Path | None):
    def log(message):
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush = True)
        if path is not None:
            with open(file = path, mode = "a", encoding = "utf-8") as handle:
                handle.write(line + "\n")

    return log


def write_json(path: Path, data) -> None:
    mm_media.write_json(path = path, data = data)


def request_seed(rid: str) -> int:
    """每条请求的种子：由请求编号算出，与顺序、条数无关（两个模型同一题用同一个种子）。"""
    return SEED + zlib.crc32(rid.encode("utf-8")) % (1 << 30)


# ---------------------------------------------------------------- 模型


def resolve_model(label: str, args) -> dict:
    """模型标签对应的 projector、language_model（语言模型为原版时为 None）、audio_timestamp_interval 与导出目录。"""
    export = Path(args.tmp_root) / "vllm-full" / label.replace("@", "-")
    explicit_interval = getattr(args, "audio_timestamp_interval", None)
    model_dir = getattr(args, "model_dir", None)
    if label == "ref":
        projector = Path(args.ref_projector)
        language_model = None
    else:
        run, _, step = label.partition("@")
        if not step:
            raise ValueError(f"模型标签 {label} 不是 ref、{CPT_PROJ_PREFIX}<步数> 或 <运行>@<步数>")
        if label.startswith(CPT_PROJ_PREFIX):
            projector = Path(args.cpt_proj_root) / f"checkpoint-{int(step):07d}" / "projector.safetensors"
            language_model = None
        else:
            checkpoint = Path(args.runs_root) / f"v2b-2b-cpt77-{run}" / f"checkpoint-{int(step):07d}"
            projector = checkpoint / "projector.safetensors"
            language_model = checkpoint / "language_model.safetensors"
    interval = resolve_audio_timestamp_interval(
        explicit = explicit_interval,
        model_dir = model_dir,
        language_model = language_model,
        projector = projector,
    )
    return {
        "label": label,
        "projector": projector,
        "language_model": language_model,
        "export": export,
        "audio_timestamp_interval": interval,
    }


# ---------------------------------------------------------------- 提示


class Prompter:
    """用融合模型目录的 processor 展开 chat template、分词（与 transformers 版相同的提示）。"""

    def __init__(self, model_dir: Path, audio_timestamp_interval: float | None = None):
        from pipeline.eval.run_eval import load_processor

        self.processor = load_processor(
            model_dir = model_dir,
            audio_timestamp_interval = audio_timestamp_interval,
        )
        self.tokenizer = self.processor.tokenizer
        self.stamp_cache = {}

    def render(self, content: list, thinking: bool, system: str | None = None) -> str:
        """展开一条请求的提示：用户回合为 content；system 给出时前面另有一条系统消息（Speech-IFEval）。"""
        parts = []
        for part in content:
            if part["type"] == "text":
                parts.append({"type": "text", "text": part["text"]})
            elif part["type"] == "image":
                parts.append({"type": "image"})
            elif part["type"] in ("video", "av"):
                parts.append({"type": "video"})
            elif part["type"] == "audio":
                parts.append({"type": "audio", "audio": part["path"]})
        conversation = [{"role": "user", "content": parts}]
        if system is not None:
            conversation.insert(0, {"role": "system", "content": system})
        text = self.processor.apply_chat_template(
            conversation = conversation,
            tokenize = False,
            add_generation_prompt = True,
            enable_thinking = thinking,
        )
        if any(part["type"] == "video" for part in content):
            # Qwen3.5 / Qwen3-VL 原始的视频写法：每帧自带 <|vision_start|>…<|vision_end|>，外面不再包一层（transformers 5.10
            # 以后只替换 <|video_pad|>、保留外层标记，与原始写法不同；只留 <|video_pad|> 时两种引擎都得到原始写法）。
            # 音视频（av）保持融合 processor 的写法，外层标记保留。
            text = text.replace("<|vision_start|><|video_pad|><|vision_end|>", "<|video_pad|>")
        return text

    def ids(self, text: str) -> list:
        return list(self.tokenizer(text = text, add_special_tokens = False)["input_ids"])

    def label_tokens(self, label: str) -> int:
        if label not in self.stamp_cache:
            self.stamp_cache[label] = len(self.tokenizer.encode(text = label, add_special_tokens = False))
        return self.stamp_cache[label]

    def stamp_tokens(self, seconds: float) -> int:
        return self.label_tokens(label = f"<{seconds:.1f} seconds>")

    def expected_len(
        self,
        ids: list,
        content: list,
        audio_timestamp_interval: float | None = None,
    ) -> int:
        """vLLM 展开占位符后的提示长度（按准备好的尺寸、时长算），用来核对 vLLM 的预处理与准备时一致。"""
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import _get_feat_extract_output_lengths

        processor = getattr(self, "processor", None)
        interval = (
            audio_timestamp_interval
            if audio_timestamp_interval is not None
            else getattr(processor, "audio_timestamp_interval", None)
        )
        n_window = int(getattr(processor, "audio_n_window", 50))
        length = len(ids)
        for part in content:
            if part["type"] == "image":
                length += part["tokens"] - 1
            elif part["type"] == "video":
                meta = part["meta"]
                groups = mm_media.frame_timestamps(indices = meta["frames_indices"], fps = meta["fps"])
                per_frame = (meta["height"] // mm_media.PATCH_FACTOR) * (meta["width"] // mm_media.PATCH_FACTOR)
                length += sum(self.stamp_tokens(seconds = stamp) + 2 + per_frame for stamp in groups) - 1
            elif part["type"] == "audio":
                samples = round(float(part["duration"]) * mm_media.SAMPLING_RATE)
                if interval is None:
                    tokens = int(_get_feat_extract_output_lengths(input_lengths = samples // 160, n_window = n_window))
                else:
                    tokens = estimate_audio_tokens(
                        feature_length = samples // 160,
                        stamp_tokens_fn = self.label_tokens,
                        n_window = n_window,
                        audio_timestamp_interval = interval,
                        processor = processor,
                    )
                length += tokens - 1
            elif part["type"] == "av":
                av_tokens = part.get("tokens")
                if interval is not None:
                    prep = part.get("prep") if isinstance(part.get("prep"), dict) else {}
                    meta = prep.get("meta")
                    if isinstance(meta, (str, Path)) and Path(meta).is_file():
                        meta = json.loads(s = Path(meta).read_text(encoding = "utf-8"))
                    if isinstance(meta, dict):
                        if meta.get("audio_timestamp_interval") != interval and has_av_timing_metadata(meta = meta):
                            av_tokens = estimate_av_tokens(
                                meta = meta,
                                stamp_tokens_fn = self.label_tokens,
                                audio_path = prep.get("audio"),
                                n_window = n_window,
                                audio_timestamp_interval = interval,
                                processor = processor,
                            )
                # prepare_av 记下的长度含外层 <|vision_start|>、<|vision_end|>，提示中已有这两个与一个 <|video_pad|>
                length += int(av_tokens) - 3
        return length


# ---------------------------------------------------------------- GPU 锁


class GpuLock:
    """持有 <工作目录>/gpu.lock（与 flock 命令同一种锁，阻塞等待，即在锁上排队）。拿到锁后等上一个任务的显存释放：
    已用显存在 RELEASE_WAIT_SECONDS 内降到 busy_mib 以下就开始；一直降不下来（锁外的程序占着 GPU，例如 ComfyUI）时放开锁，
    每 5 分钟再来。"""

    def __init__(self, path: Path, busy_mib: int, log):
        self.path = Path(path)
        self.busy_mib = busy_mib
        self.log = log
        self.handle = None

    def __enter__(self):
        from pipeline.eval.c71_local import gpu_used_mib

        while True:
            self.path.parent.mkdir(parents = True, exist_ok = True)
            handle = open(file = self.path, mode = "a")
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self.log("gpu.lock 被其他任务持有，排队等待")
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            deadline = time.monotonic() + RELEASE_WAIT_SECONDS
            while True:
                used = gpu_used_mib()
                if used is None or used <= self.busy_mib:
                    self.handle = handle
                    return self
                if time.monotonic() > deadline:
                    break
                time.sleep(10)
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()
            self.log(f"拿到 gpu.lock 后已用显存仍有 {used} MiB（超过 {self.busy_mib} MiB，锁外的程序占着 GPU），{BUSY_POLL_SECONDS // 60} 分钟后再来")
            time.sleep(BUSY_POLL_SECONDS)

    def __exit__(self, *exc):
        if self.handle is not None:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
            self.handle.close()
            self.handle = None
        return False


# ---------------------------------------------------------------- 推理


def mm_limits(bench) -> dict:
    """每条请求最多几张图、几段视频 / 音频 / 音视频。av 需要视觉塔，video 至少为 1（vLLM 在 image、video 都为 0 时不建视觉塔）。
    只有文字的项目（text）与纯音频相同（载入的模型与纯音频的项目一样，请求中不带媒体）。"""
    limits = {"image": 0, "video": 0, "audio": 0, "av": 0}
    if bench.kind == "image":
        limits["image"] = int(bench.limit_mm.get("image", 1))
    elif bench.kind == "video":
        limits["video"] = 1
    elif bench.kind in ("audio", "text"):
        limits["audio"] = 1
    else:
        limits["video"] = 1
        limits["av"] = 1
    return limits


def worker_request(
    request: dict,
    index: int,
    prompter: Prompter,
    bench,
    max_tokens: int,
    check: bool,
    audio_timestamp_interval: float | None = None,
) -> tuple:
    """一条请求交给容器的写法（提示 token、媒体文件）与预期的展开长度。"""
    text = prompter.render(content = request["content"], thinking = bench.thinking, system = request.get("system"))
    ids = prompter.ids(text = text)
    row = {
        "index": index,
        "seed": request_seed(rid = request["rid"]),
        "prompt_token_ids": ids,
        "max_tokens": max_tokens,
    }
    content = request["content"]
    images = [part["path"] for part in content if part["type"] == "image"]
    videos = [part for part in content if part["type"] == "video"]
    audios = [part["path"] for part in content if part["type"] == "audio"]
    avs = [part["prep"] for part in content if part["type"] == "av"]
    if images:
        row["images"] = images
    if videos:
        row["video"] = {"frames": videos[0]["frames"], "meta": mm_media.vllm_video_metadata(meta = videos[0]["meta"])}
    if audios:
        row["audio"] = audios[0]
    if avs:
        row["av"] = dict(avs[0])
    if check:
        row["logprobs"] = 5
    if audio_timestamp_interval is None:
        expected = prompter.expected_len(ids = ids, content = content)
    else:
        expected = prompter.expected_len(
            ids = ids,
            content = content,
            audio_timestamp_interval = audio_timestamp_interval,
        )
    return row, expected


def run_vllm(args, model: dict, bench, requests: list, prompter: Prompter, job_dir: Path, log, check: bool = False) -> tuple:
    """返回 ({rid: 结果行}, engine 记录, 提示长度与准备时不一致的条数)。"""
    from pipeline.eval import mm_vllm
    from pipeline.eval.vllm_host import stop_ids_of

    interval = model.get("audio_timestamp_interval")
    if interval is None and "audio_timestamp_interval" not in model:
        interval = resolve_audio_timestamp_interval(
            explicit = getattr(args, "audio_timestamp_interval", None),
            model_dir = args.model_dir,
            language_model = model.get("language_model"),
            projector = model.get("projector"),
        )
    export = mm_vllm.prepare_export(
        model_dir = args.model_dir,
        export_dir = model["export"],
        language_model = model["language_model"],
        projector = model["projector"],
        log = log,
        audio_timestamp_interval = interval,
    )
    sampling = SAMPLING["greedy"] if check else SAMPLING[bench.sampling]
    max_tokens = min(bench.max_tokens, args.check_max_tokens) if check else bench.max_tokens
    job_requests = []
    expected = {}
    for index, request in enumerate(requests):
        row, expected[index] = worker_request(
            request = request,
            index = index,
            prompter = prompter,
            bench = bench,
            max_tokens = max_tokens,
            check = check,
            audio_timestamp_interval = interval,
        )
        job_requests.append(row)
    profiled = bench.kind in ("image", "video")
    settings = {
        "max_tokens": max_tokens,
        "stop_token_ids": stop_ids_of(tokenizer = prompter.tokenizer),
        "gpu_memory_utilization": args.gpu_memory_utilization if profiled else args.gpu_memory_utilization_unprofiled,
        "max_model_len": max(expected.values()) + max_tokens + 16,
        "max_num_seqs": 256,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "inflight_factor": 1.25,
        "max_inflight": {
            "image": args.max_inflight_image,
            "video": args.max_inflight_video,
            "audio": args.max_inflight_audio,
            "av": args.max_inflight_av,
            "text": args.max_inflight_text,
        }[bench.kind],
        "seed": SEED,
        "log_every": 60.0,
        "limit_mm_per_prompt": mm_limits(bench = bench),
        "mm_processor_kwargs": {"cap_pixels_per_frame": True} if bench.kind == "video" else {},
        "skip_mm_profiling": not profiled,
        "return_prompt_ids": check,
        "loop_check_every": 0 if check else args.loop_check_every,
        "loop_near_wait": None if check else args.loop_near_wait,
        **sampling,
    }
    llm_bridge = None
    if args.llm_repeat_detection and not check:
        # 任务目录里只写判定点；连接设置（地址、模型、key）只交给宿主机上的转发线程
        settings["llm_repeat"] = {"start": args.llm_start, "every": args.llm_every}
        llm_bridge = {
            "base_url": args.llm_base_url,
            "model": args.llm_model,
            "api_key": args.llm_api_key or (os.environ.get(args.llm_api_key_env) if args.llm_api_key_env else None),
            "reasoning_effort": args.llm_reasoning_effort,
            "workers": args.llm_workers,
            "prompt_version": llm_prompt_version(args = args),
        }
    if check:
        settings.update(max_logprobs = 5, logprobs_mode = "raw_logits", logprob_steps = 1)
    results, engine = mm_vllm.run_mm_job(
        model_path = export,
        requests = job_requests,
        settings = settings,
        job_dir = job_dir,
        home = Path(args.tmp_root) / "vllm-home",
        mounts = [Path(args.prep_root)],
        kind = bench.name,
        label = model["label"],
        log = log,
        image = args.image,
        keep_job = args.keep_job,
        llm_bridge = llm_bridge,
        vllm_python = getattr(args, "vllm_python", None),
    )
    engine.update({key: settings[key] for key in ("gpu_memory_utilization", "max_model_len", "max_num_batched_tokens", "max_inflight", "skip_mm_profiling")})
    outputs = {}
    mismatch = 0
    for index, request in enumerate(requests):
        row = results[index]
        if row.get("prompt_len") != expected[index]:
            mismatch += 1
            if mismatch <= 5:
                log(f"{request['rid']}：vLLM 展开后的提示 {row.get('prompt_len')} 个 token，按准备的尺寸应为 {expected[index]}")
        outputs[request["rid"]] = row
    return outputs, engine, mismatch


def run_hf(args, model: dict, bench, requests: list, prompter: Prompter, work_dir: Path, log, check: bool = True) -> tuple:
    """transformers（融合模型自己的 forward / generate）：在单独的进程中运行 mm_hf，返回 ({rid: 结果行}, 记录)。只做贪心。"""
    work_dir.mkdir(parents = True, exist_ok = True)
    max_tokens = min(bench.max_tokens, args.check_max_tokens) if check else bench.max_tokens
    rows = []
    for request in requests:
        media = {}
        content = request["content"]
        images = [part["path"] for part in content if part["type"] == "image"]
        videos = [part for part in content if part["type"] == "video"]
        audios = [part["path"] for part in content if part["type"] == "audio"]
        avs = [part["path"] for part in content if part["type"] == "av"]
        if images:
            media["images"] = images
        if videos:
            media["video"] = {"frames": videos[0]["frames"], "meta": videos[0]["meta"]}
        if audios:
            media["audio_paths"] = audios
        if avs:
            media["av"] = avs[0]
        rows.append({
            "rid": request["rid"],
            "prompt": prompter.render(content = content, thinking = bench.thinking, system = request.get("system")),
            "media": media,
            "max_tokens": max_tokens,
            "first_logits": 5 if check else 0,
        })
    requests_path = work_dir / "hf-requests.jsonl"
    out_path = work_dir / "hf-results.jsonl"
    requests_path.write_text(data = "\n".join(mm_bench.dumps(record = row) for row in rows) + "\n", encoding = "utf-8")
    out_path.unlink(missing_ok = True)
    python = args.py_audio if bench.kind == "audio" else args.py_hf
    command = [
        str(python), "-m", "pipeline.eval.mm_hf",
        "--model-dir", str(args.model_dir),
        "--projector", str(model["projector"]),
        "--requests", str(requests_path),
        "--out", str(out_path),
    ]
    if model["language_model"] is not None:
        command += ["--language-model", str(model["language_model"])]
    interval = model.get("audio_timestamp_interval")
    if interval is None and "audio_timestamp_interval" not in model:
        interval = resolve_audio_timestamp_interval(
            explicit = getattr(args, "audio_timestamp_interval", None),
            model_dir = args.model_dir,
            language_model = model.get("language_model"),
            projector = model.get("projector"),
        )
    if interval is not None:
        command += ["--audio-timestamp-interval", str(interval)]
    if check:
        command.append("--keep-prompt-ids")
    log(f"transformers：{len(rows)} 条（{python}）")
    start = time.perf_counter()
    with open(file = work_dir / "hf.log", mode = "a", encoding = "utf-8") as handle:
        code = subprocess.run(args = command, cwd = REPO, stdin = subprocess.DEVNULL, stdout = handle, stderr = subprocess.STDOUT, check = False).returncode
    if code != 0:
        raise RuntimeError(f"transformers 进程退出码 {code}，日志 {work_dir / 'hf.log'}")
    from pipeline.eval.mm_hf import read_jsonl

    results = {row["rid"]: row for row in read_jsonl(path = out_path)}
    missing = [row["rid"] for row in rows if row["rid"] not in results]
    if missing:
        raise RuntimeError(f"transformers 有 {len(missing)} 条没有结果：{missing[:5]}")
    return results, {"engine": "transformers", "python": str(python), "seconds": round(number = time.perf_counter() - start, ndigits = 1)}


# ---------------------------------------------------------------- 一项评测


def decode(prompter: Prompter, ids: list) -> str:
    return prompter.tokenizer.decode(token_ids = ids, skip_special_tokens = True)


def response_text(bench, raw: str) -> str:
    """打分用的回答。非思考模式去掉残留的思考块与特殊标记；思考模式只取 </think> 之后的回答（没写完思考时为空，按答错
    算），自己处理思考块的评测集（Video-MME）保留原文。"""
    from pipeline.eval.run_eval import clean_output

    if not bench.thinking:
        return clean_output(text = raw)
    if bench.RAW_THINKING:
        return raw
    answer, finished = mm_score.strip_think(text = raw)
    return clean_output(text = answer) if finished else ""


def unfinished_wrong(record: dict) -> dict:
    """思考模式下没写完思考的回答按答错算：打分用的回答为空时，有的官方规则会随机选一个选项（MMMU），这里把各个 correct
    字段改为 False。MMSU 的官方指标本来就不计格式错误的回答，不改。"""
    if record.get("finished_thinking") is False:
        for key in list(record):
            if key.startswith("correct"):
                record[key] = False
    return record


def item_dir(out_root: Path, label: str, name: str, mode: str) -> Path:
    """一项（模型，评测集，模式）的结果目录 <out-root>/<标签>/<评测集>@<模式>。"""
    return Path(out_root) / label / f"{name}@{mode}"


def bench_requests(args, bench, limit: int | None) -> list:
    """bench 为 mm_bench.variant 给出的一种模式下的设置（Video-MME 的提示随模式不同）。"""
    items = mm_prepare.read_items(prep_dir = Path(args.prep_root) / mm_bench.prep_name(bench = bench.name))
    requests = bench.requests(items = items)
    return requests if limit is None else requests[:limit]


def evaluate(args, model: dict, name: str, mode: str, prompter: Prompter, log) -> dict:
    bench = mm_bench.variant(name = name, mode = mode)
    out_dir = item_dir(out_root = args.out_root, label = model["label"], name = name, mode = mode)
    out_dir.mkdir(parents = True, exist_ok = True)
    requests = bench_requests(args = args, bench = bench, limit = args.limit)
    log(f"{model['label']} {name}@{mode}：{len(requests)} 条请求（{bench.kind}，{'思考' if bench.thinking else '不思考'}，{bench.sampling}）")
    start = time.perf_counter()
    outputs, engine, mismatch = run_vllm(
        args = args,
        model = model,
        bench = bench,
        requests = requests,
        prompter = prompter,
        job_dir = Path(args.job_root) / f"{model['label']}-{name}-{mode}".replace("@", "-"),
        log = log,
    )
    records = []
    texts = {}
    for request in requests:
        row = outputs[request["rid"]]
        raw = decode(prompter = prompter, ids = row["token_ids"])
        texts[request["rid"]] = response_text(bench = bench, raw = raw)
        extra = {"new_tokens": len(row.get("token_ids") or []), "finish_reason": row.get("finish_reason")}
        if row.get("loop_kind") is not None:
            extra["loop_kind"] = row["loop_kind"]
            extra["loop_onset"] = row["loop_onset"]
            if row.get("loop_armed_at") is not None:
                extra["loop_armed_at"] = row["loop_armed_at"]
        if row.get("llm_checks"):
            extra["llm_checks"] = row["llm_checks"]
        if bench.thinking and not bench.RAW_THINKING:
            extra["finished_thinking"] = "</think>" in raw
        records.append(unfinished_wrong(record = mm_bench.record_of(
            bench = bench,
            request = request,
            text = texts[request["rid"]],
            raw = raw,
            extra = extra,
        )))
    with open(file = out_dir / "predictions.jsonl", mode = "w", encoding = "utf-8") as handle:
        for record in records:
            handle.write(mm_bench.dumps(record = record) + "\n")
    summary = {"bench": name, "mode": mode, "model": model["label"], **bench.summarize(records = records)}
    if bench.thinking and "unfinished_thinking" not in summary:
        summary["unfinished_thinking"] = sum(1 for record in records if not record.get("finished_thinking", True))
    if name == "vb_ifeval":
        summary.update(score_ifeval(args = args, requests = requests, records = records, texts = texts, out_dir = out_dir))
    if name == "ifeval":
        summary.update(score_text_ifeval(args = args, requests = requests, records = records, texts = texts, out_dir = out_dir))
    if name in ("speech_ifeval", "speech_ifeval_cascade"):
        summary.update(score_speech_ifeval(args = args, requests = requests, records = records, texts = texts, out_dir = out_dir, log = log))
    tokens = [record["new_tokens"] for record in records]
    summary.update({
        "kind": bench.kind,
        "thinking": bench.thinking,
        "sampling": {"preset": bench.sampling, **SAMPLING[bench.sampling], "seed": "1234 + crc32(请求编号)"},
        "max_tokens": bench.max_tokens,
        "limit": args.limit,
        "capped": sum(1 for record in records if record.get("finish_reason") == "length"),
        "responses": len(records),
        "loop_check_every": args.loop_check_every,
        "loop_near_wait": args.loop_near_wait if args.loop_check_every > 0 else None,
        "loop_stopped": sum(1 for record in records if record.get("finish_reason") == "loop"),
        "loop_stopped_exact": sum(1 for record in records if record.get("loop_kind") == "exact"),
        "loop_stopped_near": sum(1 for record in records if record.get("loop_kind") == "near"),
        "loop_stopped_llm": sum(1 for record in records if record.get("loop_kind") == "llm"),
        "llm_repeat": (
            {
                "start": args.llm_start,
                "every": args.llm_every,
                "prompt_version": llm_prompt_version(args = args),
                **((engine.get("loop_check") or {}).get("llm") or {}),
            }
            if args.llm_repeat_detection else None
        ),
        "mean_new_tokens": round(number = sum(tokens) / max(len(tokens), 1), ndigits = 1),
        "max_new_tokens": max(tokens, default = 0),
        "prompt_len_mismatch": mismatch,
        "engine": engine,
        "minutes": round(number = (time.perf_counter() - start) / 60, ndigits = 1),
        "card": card_value(name = name, mode = mode),
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    write_json(path = out_dir / "summary.json", data = summary)
    (out_dir / "summary.md").write_text(data = bench_markdown(summary = summary), encoding = "utf-8")
    log(f"{model['label']} {name}@{mode}：score {summary['score']}（n {summary['n']}），{summary['minutes']} 分钟")
    return summary


def score_ifeval(args, requests: list, records: list, texts: dict, out_dir: Path) -> dict:
    """VoiceBench ifeval：用 pipeline.eval.ifeval.score（--py-ifeval，装有 langdetect、nltk）判定，主指标为 strict / loose 的
    prompt 级、instruction 级四个比例的平均（VoiceBench 的 final）。kwargs 去掉取值为假的项（与 VoiceBench 相同）。"""
    inputs = []
    responses = []
    for request, record in zip(requests, records):
        q = request["item"]["q"]
        inputs.append({
            "key": q["key"],
            "prompt": q["prompt"],
            "instruction_id_list": q["instruction_id_list"],
            "kwargs": [{key: value for key, value in kwargs.items() if value} for kwargs in q["kwargs"]],
        })
        responses.append({
            "key": q["key"],
            "prompt": q["prompt"],
            "response": texts[request["rid"]],
            "n_new_tokens": record["new_tokens"],
            "capped": record.get("finish_reason") == "length",
        })
    result = run_ifeval_scorer(args = args, inputs = inputs, responses = responses, out_dir = out_dir)
    keys = IFEVAL_KEYS
    return {
        "score": round(number = 100 * sum(result[key] for key in keys) / 4, ndigits = 2),
        "ifeval": {key: result[key] for key in keys},
    }


IFEVAL_KEYS = ("prompt_strict", "inst_strict", "prompt_loose", "inst_loose")


def run_ifeval_scorer(args, inputs: list, responses: list, out_dir: Path) -> dict:
    """写 ifeval_input.jsonl 与 ifeval.responses.jsonl，在 --py-ifeval 中运行 pipeline.eval.ifeval.score，返回 ifeval.json 的内容。"""
    input_path = out_dir / "ifeval_input.jsonl"
    responses_path = out_dir / "ifeval.responses.jsonl"
    input_path.write_text(data = "\n".join(json.dumps(obj = row, ensure_ascii = False) for row in inputs) + "\n", encoding = "utf-8")
    responses_path.write_text(data = "\n".join(json.dumps(obj = row, ensure_ascii = False) for row in responses) + "\n", encoding = "utf-8")
    command = [
        str(args.py_ifeval), "-m", "pipeline.eval.ifeval.score",
        "--input", str(input_path),
        "--responses", str(responses_path),
        "--output", str(out_dir / "ifeval.json"),
    ]
    with open(file = out_dir / "ifeval_score.log", mode = "a", encoding = "utf-8") as handle:
        code = subprocess.run(args = command, cwd = REPO, stdin = subprocess.DEVNULL, stdout = handle, stderr = subprocess.STDOUT, check = False).returncode
    if code != 0:
        raise RuntimeError(f"IFEval 打分退出码 {code}，日志 {out_dir / 'ifeval_score.log'}")
    return json.loads(s = (out_dir / "ifeval.json").read_text(encoding = "utf-8"))


def score_text_ifeval(args, requests: list, records: list, texts: dict, out_dir: Path) -> dict:
    """IFEval（只有文字，google/IFEval）：用 pipeline.eval.ifeval.score 判定，题目字段原样交给官方规则（与 text_bench 相同）。
    主指标为 prompt 级 strict（%）；instruction 级 strict、prompt 级 loose、instruction 级 loose 另列（%）。"""
    inputs = []
    responses = []
    for request, record in zip(requests, records):
        q = request["item"]["q"]
        inputs.append({key: q[key] for key in ("key", "prompt", "instruction_id_list", "kwargs")})
        responses.append({
            "key": q["key"],
            "prompt": q["prompt"],
            "response": texts[request["rid"]],
            "n_new_tokens": record["new_tokens"],
            "capped": record.get("finish_reason") == "length",
        })
    result = run_ifeval_scorer(args = args, inputs = inputs, responses = responses, out_dir = out_dir)
    return {
        "score": round(number = 100 * result["prompt_strict"], ndigits = 2),
        **{key: round(number = 100 * result[key], ndigits = 2) for key in IFEVAL_KEYS if key != "prompt_strict"},
        "ifeval": {key: result[key] for key in IFEVAL_KEYS},
        "tiers": result.get("tiers"),
    }


def score_speech_ifeval(args, requests: list, records: list, texts: dict, out_dir: Path, log) -> dict:
    """Speech-IFEval（语音输入与级联参照相同）：closed_ended、creative_writing 用官方版本的规则（pipeline.eval.speech_ifeval.score，
    在 --py-ifeval 中运行）判定，写 speech_ifeval.responses.jsonl、speech_ifeval.json 与逐条的 speech_ifeval.items.jsonl；
    chain_of_thought 在给了判定模型时由 cot_judge 判定（cot_judge.jsonl），没有时不打分。返回 summary.json 的字段。"""
    from pipeline.eval import speech_ifeval
    from pipeline.eval.speech_ifeval import cot_judge

    rows = []
    for request in requests:
        q = request["item"]["q"]
        if q["part"] in speech_ifeval.RULE_PARTS:
            rows.append({
                "rid": request["rid"],
                "part": q["part"],
                "instruction_id_list": q["instruction_id_list"],
                "kwargs": q["kwargs"],
                "response": texts[request["rid"]],
            })
    parts = {}
    rule = {}
    if rows:
        responses_path = out_dir / "speech_ifeval.responses.jsonl"
        responses_path.write_text(data = "\n".join(json.dumps(obj = row, ensure_ascii = False) for row in rows) + "\n", encoding = "utf-8")
        command = [
            str(args.py_ifeval), "-m", "pipeline.eval.speech_ifeval.score",
            "--responses", str(responses_path),
            "--output", str(out_dir / "speech_ifeval.json"),
        ]
        with open(file = out_dir / "speech_ifeval_score.log", mode = "a", encoding = "utf-8") as handle:
            code = subprocess.run(args = command, cwd = REPO, stdin = subprocess.DEVNULL, stdout = handle, stderr = subprocess.STDOUT, check = False).returncode
        if code != 0:
            raise RuntimeError(f"Speech-IFEval 打分退出码 {code}，日志 {out_dir / 'speech_ifeval_score.log'}")
        rule = json.loads(s = (out_dir / "speech_ifeval.json").read_text(encoding = "utf-8"))["parts"]
        parts.update({part: value["following_rate"] for part, value in rule.items()})
    cot = None
    cot_rows = cot_judge.cot_rows(records = records)
    if cot_rows and args.cot_judge_base_url:
        judge = cot_judge.Judge(
            base_url = args.cot_judge_base_url,
            model = args.cot_judge_model,
            api_key = cot_judge.api_key_from(env_name = args.cot_judge_api_key_env),
        )
        log(f"chain_of_thought：{len(cot_rows)} 条交给判定模型（{args.cot_judge_workers} 个并发）")
        results = cot_judge.judge_rows(rows = cot_rows, judge = judge, workers = args.cot_judge_workers)
        cot_judge.write_results(path = out_dir / "cot_judge.jsonl", results = results)
        cot = cot_judge.summarize(results = results)
        parts[cot_judge.PART] = cot["following_rate"]
    fields = speech_ifeval.summary_fields(parts = parts, cot = cot)
    fields["rule_parts"] = rule
    return fields


def bench_markdown(summary: dict) -> str:
    title = f"{summary['bench']}@{summary['mode']}" if summary.get("mode") else summary["bench"]
    # 主指标只用一部分回答时（时间段提问：窗口正常、计分的题），n 写这部分的条数
    count = f"n = {summary['score_n']}，共 {summary['n']} 条回答" if "score_n" in summary else f"n = {summary['n']}"
    lines = [f"# {summary['model']} — {title}", "", f"主指标 score：{summary['score']}（{count}）", ""]
    for key, value in summary.items():
        if key in ("bench", "mode", "model", "score", "n") or isinstance(value, dict):
            continue
        lines.append(f"- {key}：{value}")
    for key, value in summary.items():
        if isinstance(value, dict) and key not in ("card",):
            lines += ["", f"## {key}", "", "```json", json.dumps(obj = value, ensure_ascii = False, indent = 1), "```"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- 核对


def compare_logits(a: list | None, b: list | None) -> dict:
    """两组首步 [token, logit]：最大的是否同一个、前 5 个是否同一组、共同 token 上 logit 的最大差。"""
    if not a or not b:
        return {"available": False}
    ids_a = [int(token) for token, _ in sorted(a, key = lambda pair: -pair[1])]
    ids_b = [int(token) for token, _ in sorted(b, key = lambda pair: -pair[1])]
    values_a = {int(token): float(value) for token, value in a}
    values_b = {int(token): float(value) for token, value in b}
    shared = sorted(set(values_a) & set(values_b))
    return {
        "available": True,
        "top1_same": ids_a[0] == ids_b[0],
        "top5_same_set": set(ids_a) == set(ids_b),
        "max_abs_diff": round(number = max((abs(values_a[token] - values_b[token]) for token in shared), default = float("nan")), ndigits = 4),
    }


def vllm_first_logits(row: dict) -> list | None:
    """vLLM 结果行的首步 [token, logit]（vllm_generate.logprob_rows 的写法）。"""
    entries = row.get("logprobs")
    if not entries:
        return None
    first = entries[0]
    if isinstance(first, dict):
        return [[int(token), float(value)] for token, value in first.items()]
    return [[int(pair[0]), float(pair[1])] for pair in first]


def check(args, model: dict, name: str, mode: str, prompter: Prompter, log) -> dict:
    """同一批请求分别用 vLLM 与 transformers 贪心生成，比较展开后的提示、首步 logits 与生成结果。"""
    bench = mm_bench.variant(name = name, mode = mode)
    out_dir = item_dir(out_root = args.out_root, label = model["label"], name = name, mode = mode)
    out_dir.mkdir(parents = True, exist_ok = True)
    requests = bench_requests(args = args, bench = bench, limit = args.check)
    vllm_rows, engine, mismatch = run_vllm(
        args = args,
        model = model,
        bench = bench,
        requests = requests,
        prompter = prompter,
        job_dir = Path(args.job_root) / f"check-{model['label']}-{name}-{mode}".replace("@", "-"),
        log = log,
        check = True,
    )
    hf_rows, _ = run_hf(
        args = args,
        model = model,
        bench = bench,
        requests = requests,
        prompter = prompter,
        work_dir = out_dir,
        log = log,
        check = True,
    )
    rows = []
    for request in requests:
        v = vllm_rows[request["rid"]]
        h = hf_rows[request["rid"]]
        if h.get("error"):
            rows.append({"rid": request["rid"], "error": h["error"]})
            continue
        v_ids = [int(token) for token in v["token_ids"]]
        h_ids = [int(token) for token in h["token_ids"]]
        common = 0
        for a, b in zip(v_ids, h_ids):
            if a != b:
                break
            common += 1
        rows.append({
            "rid": request["rid"],
            "prompt_ids_same": v.get("prompt_token_ids") == h.get("prompt_token_ids"),
            "prompt_len": [v.get("prompt_len"), len(h.get("prompt_token_ids") or [])],
            "output_same": v_ids == h_ids,
            "common_prefix": common,
            "lengths": [len(v_ids), len(h_ids)],
            "first_logits": compare_logits(a = vllm_first_logits(row = v), b = h.get("first_logits")),
            "vllm": decode(prompter = prompter, ids = v_ids)[:300],
            "hf": decode(prompter = prompter, ids = h_ids)[:300],
        })
    ok = [row for row in rows if "error" not in row]
    summary = {
        "bench": name,
        "mode": mode,
        "model": model["label"],
        "n": len(rows),
        "prompt_ids_same": sum(1 for row in ok if row["prompt_ids_same"]),
        "output_same": sum(1 for row in ok if row["output_same"]),
        "top1_same": sum(1 for row in ok if row["first_logits"].get("top1_same")),
        "top5_same_set": sum(1 for row in ok if row["first_logits"].get("top5_same_set")),
        "max_first_logit_diff": max((row["first_logits"]["max_abs_diff"] for row in ok if row["first_logits"]["available"]), default = None),
        "prompt_len_mismatch_vs_prepared": mismatch,
        "vllm_engine": engine,
        "rows": rows,
    }
    write_json(path = out_dir / "check.json", data = summary)
    log(
        f"核对 {model['label']} {name}：{len(ok)} 条，提示相同 {summary['prompt_ids_same']}，输出相同 {summary['output_same']}，"
        f"首步 top1 相同 {summary['top1_same']}、top5 同组 {summary['top5_same_set']}，首步 logits 最大差 {summary['max_first_logit_diff']}"
    )
    return summary


# ---------------------------------------------------------------- 汇总表


# 汇总表中另列的分项（summary.json 有这个字段、且不为空时才列；字段可以用 a.b 指嵌套的值）：评测集 → [(字段, 行名, 指标说明)]
SPEECH_IFEVAL_ROWS = [
    ("parts.closed_ended", "（closed_ended）", "遵循率（%，官方规则判定）"),
    ("parts.creative_writing", "（creative_writing）", "遵循率（%，官方规则判定）"),
    ("parts.chain_of_thought", "（chain_of_thought）", "遵循率（%，LLM 判定）"),
]
# 时间段提问（每种输入相同）的分项：主指标为边界容差规则下找到该段的比例（窗口正常的题），这里列全部计分的题中三类的
# 比例、按提问与是否在训练清单中分开的主指标，以及旧的严格规则（改用边界容差规则之前）的只答该段比例与该段错误率（参考）
MAKESENSE_ROWS = [
    ("ok_share", "（全部计分的题：找到该段）", "找到该段的比例（%）"),
    ("leak_share", "（全部计分的题：带出窗口外内容）", "找到该段、也找到窗口外紧挨的词的比例（%）"),
    ("miss_share", "（全部计分的题：没找到该段）", "没找到该段的比例（%，含空回答）"),
    ("by_instruction.segment_en.proper.ok_share", "（英文提问）", MAKESENSE_SCORE_LABEL + "（%）"),
    ("by_instruction.segment_zh.proper.ok_share", "（中文提问）", MAKESENSE_SCORE_LABEL + "（%）"),
    ("by_split.held_out.proper.ok_share", "（不在训练清单中的片段）", MAKESENSE_SCORE_LABEL + "（%）"),
    ("by_split.seen.proper.ok_share", "（训练清单中的片段）", MAKESENSE_SCORE_LABEL + "（%）"),
    (
        "old_strict_rule.segment_share",
        "（旧的严格规则：只答该段）",
        "旧的严格规则下只答该段的比例：与窗口内文字的字符错误率低于 0.3 且不高于与整段的（各语言平均，%）",
    ),
    ("old_strict_rule.rate", "（旧的严格规则：该段错误率）", "旧的严格规则：回答对窗口内文字的 WER / CER（各语言平均，%，越低越好）"),
]
EXTRA_ROWS = {
    "mmmu": [("final_first_acc", "mmmu（结尾答案）", "acc（选择题先取回答结尾明确写出的答案，找不到时用官方规则；开放题同官方）")],
    "ifeval": [
        ("inst_strict", "ifeval（instruction 级 strict）", "照做的指令比例（%）"),
        ("prompt_loose", "ifeval（prompt 级 loose）", "全部指令都照做的提问比例（%，宽松判定）"),
        ("inst_loose", "ifeval（instruction 级 loose）", "照做的指令比例（%，宽松判定）"),
    ],
    "speech_ifeval": [(key, "speech_ifeval" + name, metric) for key, name, metric in SPEECH_IFEVAL_ROWS],
    "speech_ifeval_cascade": [(key, "speech_ifeval_cascade" + name, metric) for key, name, metric in SPEECH_IFEVAL_ROWS],
    **{name: [(key, name + row, metric) for key, row, metric in MAKESENSE_ROWS] for name in mm_bench.MAKESENSE_BENCHES},
}


def field(summary: dict, key: str):
    """summary 中 key 指的值（a.b 为嵌套的值），没有时为 None。"""
    value = summary
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value
MODE_NAME = {"nothink": "非思考", "think": "思考"}


def card_value(name: str, mode: str):
    """模型卡中这个评测集在这种模式下的数值（没有时为 None）。"""
    card = CARD.get(name)
    if card is None:
        return None
    return card["thinking"] if mode == "think" else card["nothink"]


def cap_note(name: str, summaries: dict) -> str:
    """结果所用的生成上限与现在的设置不同时的说明（都是现在的设置时为空）；现在的设置写在汇总表开头。"""
    bench = BENCHES[name]
    old = []
    for label, summary in summaries.items():
        value = summary.get("max_tokens")
        if value != bench.max_tokens:
            old.append(f"{label} 按旧上限 {value} 运行，{summary.get('capped')} 条写到上限")
    return f"（{'；'.join(old)}）" if old else ""


def settings_text(results: dict | None = None) -> str:
    """汇总表开头的设置说明：生成上限、各模式的采样、种子与精度、同时生成的条数、循环检测（含结果所用的 N）。"""
    def text(preset):
        values = SAMPLING[preset]
        return (
            f"temperature {values['temperature']}、top_p {values['top_p']}、top_k {values['top_k']}、min_p {values['min_p']}、"
            f"presence_penalty {values['presence_penalty']}"
        )

    return (
        f"设置：生成上限统一 {mm_bench.CARD_MAX_TOKENS:,}（模型卡建议）。采样取自 Qwen3.5-2B 模型卡。识图与视频用模型卡识图、视频"
        f"评测的设置：非思考模式 {text(preset = 'card_nothink')}；思考模式识图 {text(preset = 'card_think_image')}，"
        f"视频 {text(preset = 'card_think_video')}。语音与音视频（含 Daily-Omni、WorldSense）用模型卡「文本任务」的设置：非思考模式 "
        f"{text(preset = 'card_text_nothink')}；思考模式 {text(preset = 'card_text_think')}。每题采样一次，种子为 1234 + crc32(请求编号)；"
        "vLLM 推理精度 bfloat16；同时交给 vLLM 的请求最多图片、音频 128 条，视频 24 条，音视频 16 条。\n\n"
        "生成中检测循环，两种模式都启用：判定用回放数据筛掉循环的规则（pipeline/replay/degeneration.py，参数用默认值：原样循环看"
        "16-gram，复制长度至少 64 个 token，周期小于 32 时至少 3 份；近似循环看 4-gram 在前 256 个 token 内重复的比例，256 个 token 的"
        f"窗口中达到 0.75 为判出），按 token id 判定，每条每多生成 {LOOP_CHECK_EVERY} 个 token 判定一次。原样循环判出即停；近似循环判出后"
        f"再生成 N 个 token，到那时最新的窗口仍达 0.75 才停（{near_wait_text(results = results)}）。写到上限的回答结束时按同样的规则再判定一次。"
        "停下的回答照常打分：思考模式没写完思考的按答错，非思考模式从截断处之前的文字中抽答案；是否本可以在之后答完无法判断。各表下"
        "列出原样循环、近似循环各停了多少条。以上设置用户 12-11 确认。\n"
        + llm_repeat_text(results = results)
        + extra_settings_text(results = results)
    )


def extra_settings_text(results: dict | None) -> str:
    """有第三批结果时的说明（只有文字的项目的采样、Speech-IFEval 的系统消息）；没有时为空。"""
    names = {name for _, name, _ in (results or {}) if name in mm_bench.EXTRA_BENCHES}
    if not names:
        return ""
    return (
        "\n第三批项目（IFEval、Speech-IFEval、时间段提问）的生成上限、种子、循环检测与上面相同；只有文字的项目（IFEval、Speech-IFEval "
        "的级联参照）与语音项目一样用模型卡「文本任务」的采样。Speech-IFEval 的语音输入与级联参照都按官方示例在前面加系统消息 "
        "\"Follow the given instructions.\"。\n"
    )


def llm_prompt_version(args) -> int:
    """本次运行所用的判定提示词版本（没有指定时用 llm_repeat.PROMPT_VERSION）。"""
    from pipeline.eval.llm_repeat import PROMPT_VERSION

    return int(args.llm_prompt_version) if args.llm_prompt_version is not None else PROMPT_VERSION


def llm_repeat_text(results: dict | None) -> str:
    """用了 LLM 重复判定的项目：判定点与停下的条数说明（不写判定模型与服务的名字）。"""
    used = [summary for summary in (results or {}).values() if summary.get("llm_repeat")]
    if not used:
        return ""
    first = used[0]["llm_repeat"]
    # 12-12 之前的结果没有记版本，用的都是第 1 版
    versions = sorted({int(summary["llm_repeat"].get("prompt_version") or 1) for summary in used})
    return (
        f"\n另加 LLM 重复判定（{len(used)} 项启用；之前做完的项目没有）：回答生成到 {first['start']:,} 个 token 起，每多 {first['every']:,} 个 token "
        "把已生成的全文交给一个外部 LLM，只回答 is_repeating: yes / no，yes 时中止（记为循环，表下的「LLM」）；判定失败时继续生成。"
        f"判定提示词的版本：{'、'.join(f'第 {version} 版' for version in versions)}（第 2 版另把退化成无意义输出的回答也算作重复）。\n"
    )


def near_wait_text(results: dict | None) -> str:
    """结果所用的 N（各项可能不同时都列出）。"""
    values = sorted({str(summary.get("loop_near_wait")) for summary in (results or {}).values() if summary.get("loop_check_every")})
    if not values or values == [str(LOOP_NEAR_WAIT)]:
        return f"N = {LOOP_NEAR_WAIT:,}"
    return f"N 设为 {LOOP_NEAR_WAIT:,}；本表结果所用的 N：" + "、".join(values)


# 汇总表分两张：识图与视频（输入不经过 projector）、语音与音视频。原版 Qwen3.5-2B 不能接收音频，ref 在两张表中是不同的
# 模型，名称分开写清楚；标签名与目录名不变。
VISION_KINDS = ("image", "video")
AUDIO_KINDS = ("audio", "av")
# 第三批的纯文字项目（IFEval、Speech-IFEval 级联参照）另成一张表，ref 为原始 Qwen3.5-2B
TEXT_KINDS = ("text",)
GROUP_KINDS = {"vision": VISION_KINDS, "audio": AUDIO_KINDS, "text": TEXT_KINDS}
# 已知运行的说明：运行名 → (名称, 说明)
KNOWN_RUNS = {
    "c-frmix-kl32tail-lr1e-6-full": (
        "#80（c-frmix 回放，语言模型峰值学习率 1e-6）",
        "从 #80 起点出发放开语言模型，混入 c-frmix 回放（KL损失（top-32，replay）加尾部项），语言模型峰值学习率 1e-6，"
        "在 v2b 训练清单上训练一整轮（317,483 步）",
    ),
    "opd84-cjk-av-rkl32-dpo-800": (
        "#84（全模态纯 OPD + 三路抗重复 DPO，800 步）",
        "从 #80 最后一步（checkpoint-0317483）出发，在 3,200 题多模态自回放池（含中日韩 av 音画联合与因果时间段听音题）"
        "上进行全模态在线蒸馏（rkl32 加尾部项）与三路抗重复 DPO，语言模型峰值学习率 1e-6，共 800 步",
    ),
    "sft88-audio-ce-1s": (
        "#88（1.0 秒音频时间锚点纯音频自回放硬标签 CE 验证）",
        "从 #80 最后一步（checkpoint-0317483）出发，在 1.0 秒物理音频时间锚点（#87）下对经三层穿帮过滤与外部验证器筛选的"
        "纯音频特权教师自回放（可混入 v2b cpt 续写锚点）进行硬标签交叉熵 CE 小规模验证",
    ),
}


# 已知运行在时间段提问对比表中的简称：运行名 → 简称
KNOWN_RUN_SHORT = {
    "c-frmix-kl32tail-lr1e-6-full": "#80",
    "opd84-cjk-av-rkl32-dpo-800": "#84",
    "sft88-audio-ce-1s": "#88",
}


def short_name(label: str, group: str) -> str:
    """时间段提问对比表中模型的简称（全称与说明见 model_name）。ref 在只有文字或识图、视频的输入中为原始 Qwen3.5-2B，有音频时
    为 #80 起点；运行取到一整轮（CPT_PROJ_STEPS 步）的检查点为「<简称> 最后一步」，否则为「<简称> 第 N 步」。"""
    if label == "ref":
        return "#80 起点" if group == "audio" else "原始 Qwen3.5-2B"
    run, _, step = label.partition("@")
    base = "只训练 projector 的整轮 2B" if label.startswith(CPT_PROJ_PREFIX) else KNOWN_RUN_SHORT.get(run, run)
    return f"{base} 最后一步" if int(step) == CPT_PROJ_STEPS else f"{base} 第 {int(step):,} 步"


def audio_only(label: str) -> bool:
    """只评测语音、音视频的模型标签：语言模型为原版、只换 projector 的模型在识图、视频上与原始 Qwen3.5-2B 相同。"""
    return label.startswith(CPT_PROJ_PREFIX)


def model_name(label: str, group: str) -> tuple:
    """(汇总表中的名称, 表下的说明)。group 为 vision（识图、视频）、audio（语音、音视频）或 text（只有文字）。"""
    if label == "ref":
        if group == "vision":
            return "原始 Qwen3.5-2B", "原始的 Qwen3.5-2B（语言模型与视觉塔都是原版；识图、视频的输入不经过 projector）"
        if group == "text":
            return "原始 Qwen3.5-2B", "原始的 Qwen3.5-2B（输入只有文字，不经过音频塔与 projector）"
        return (
            "#80 起点（原始语言模型 + 只训练 2,700 步的 projector）",
            "原始 Qwen3.5-2B 的语言模型（冻结），加上用续写格式从随机初始化只训练 projector 的检查点：峰值学习率 3e-3、预热 12,000 步，"
            "在训练损失突降的临界点第 2,700 步停下（那时还在预热），即 #80 放开语言模型时的起点"
            "（data/T71l/init/v2b-2b-cpt77-projector/checkpoint-0002700）",
        )
    run, _, step = label.partition("@")
    if label.startswith(CPT_PROJ_PREFIX):
        name = "只训练 projector 的整轮 2B（与 #80 同起点、同 projector 设置，语言模型始终冻结）"
        if int(step) != CPT_PROJ_STEPS:
            name += f"第 {int(step):,} 步"
        return (
            name,
            "原始 Qwen3.5-2B 的语言模型（始终冻结），projector 从 #80 的起点（上面的 2,700 步检查点）出发，设置与 #80 相同："
            f"续写格式，projector 学习率 1e-4、预热 1,000 步、余弦降到 0.1 倍，在 v2b 训练清单上训练一整轮（{CPT_PROJ_STEPS:,} 步），"
            f"不加回放，取第 {int(step):,} 步（data/T72/v2b-2b-cpt77-projector-only-full）；与 #80 唯一的差别是语言模型不解冻。"
            "它只学过续写格式；评测时语音问答照常用对话格式，与 #80 起点相同",
        )
    name, description = KNOWN_RUNS.get(run, (run, f"--runs-root 下 v2b-2b-cpt77-{run} 的运行"))
    name = f"{name}第 {int(step):,} 步" if name.endswith("）") else f"{name} 第 {int(step):,} 步"
    if group == "vision":
        return name, f"{description}，取第 {int(step):,} 步的检查点；语言模型换成该检查点（识图、视频的输入不经过 projector）"
    if group == "text":
        return name, f"{description}，取第 {int(step):,} 步的检查点；语言模型换成该检查点（输入只有文字，不经过 projector）"
    return name, f"{description}，取第 {int(step):,} 步的检查点；语言模型与 projector 都换成该检查点"


def collect_results(out_root: Path) -> dict:
    """结果目录中已有的结果：{(标签, 评测集, 模式): summary}，只读 <标签>/<评测集>@<模式>/summary.json。"""
    results = {}
    root = Path(out_root)
    if not root.exists():
        return results
    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue
        for name in BENCHES:
            for mode in MODES:
                path = item_dir(out_root = root, label = directory.name, name = name, mode = mode) / "summary.json"
                if path.exists():
                    results[(directory.name, name, mode)] = json.loads(s = path.read_text(encoding = "utf-8"))
    return results


def label_order(labels) -> list:
    """模型的顺序：ref、其他运行、只训练 projector 的模型（同一类中按首次出现的顺序）。"""
    labels = list(dict.fromkeys(labels))
    return sorted(labels, key = lambda label: 0 if label == "ref" else 2 if audio_only(label = label) else 1)


def loop_table(results: dict, rows: list, labels: list, names: list) -> str:
    """各（评测集，模式）在各模型上生成中因循环提前结束的条数（格子为「条数（原样、近似各几条）/ 回答数」，MMBench 的回答数为 CircularEval
    展开后的请求数；没有结果的为 —，结果中没有这一项的为「未检测」）。没有任何结果时为空。"""
    lines = []
    for name, mode in rows:
        cells = []
        for label in labels:
            summary = results.get((label, name, mode))
            if summary is None:
                cells.append("—")
            elif summary.get("loop_stopped") is None:
                cells.append("未检测")
            else:
                total = summary.get("responses", summary.get("n"))
                if "loop_stopped_exact" in summary:
                    llm_part = f"，LLM {summary['loop_stopped_llm']}" if summary.get("llm_repeat") else ""
                    cells.append(
                        f"{summary['loop_stopped']}（原样 {summary['loop_stopped_exact']}，近似 {summary['loop_stopped_near']}{llm_part}）/ {total}"
                    )
                else:
                    cells.append(f"{summary['loop_stopped']} / {total}")
        if any(cell != "—" for cell in cells):
            lines.append(f"| {name} | {MODE_NAME[mode]} | " + " | ".join(cells) + " |")
    if not lines:
        return ""
    header = "| 评测集 | 模式 | " + " | ".join(names) + " |"
    return "\n".join([header, "|" + " --- |" * (len(labels) + 2)] + lines) + "\n"


def bench_table(results: dict, planned: set, group: str) -> tuple:
    """一张表：每个（评测集，模式）一行，计划中的各模型一列（列名为 model_name 的名称），识图与视频另加模型卡一列。格子中为
    主指标；计划中有、还没有结果的为 —，计划中没有的为「不评测」。表下另有生成中因循环提前结束的条数。计划中没有的模型
    不列。返回 (文字, 分数)。"""
    vision = group == "vision"
    kinds = GROUP_KINDS[group]
    planned_labels = {key[0] for key in planned}
    results = {key: value for key, value in results.items() if key[0] in planned_labels}
    keys = set(planned) | set(results)
    rows = [
        (name, mode)
        for name in mm_bench.DEFAULT_ORDER
        if BENCHES[name].kind in kinds
        for mode in MODES
        if any(key[1] == name and key[2] == mode for key in keys)
    ]
    labels = label_order(labels = [key[0] for key in sorted(keys, key = str) if (key[1], key[2]) in rows])
    if not rows or not labels:
        return "", {}
    names = [model_name(label = label, group = group)[0] for label in labels]
    header = "| 评测集 | 模式 | 主指标 | " + " | ".join(names) + " |" + (" 模型卡 |" if vision else "")
    lines = [header, "|" + " --- |" * (len(labels) + 3 + (1 if vision else 0))]
    data = {}
    for name, mode in rows:
        summaries = {label: results[(label, name, mode)] for label in labels if (label, name, mode) in results}
        cells = []
        for label in labels:
            if label in summaries:
                score = summaries[label]["score"]
                data.setdefault(f"{name}@{mode}", {})[label] = score
                cells.append("" if score is None else f"{score}")
            else:
                cells.append("—" if (label, name, mode) in planned else "不评测")
        card = card_value(name = name, mode = mode)
        card_cell = f" {'--' if card is None else card} |" if vision else ""
        metric = METRIC.get(name, "acc") + cap_note(name = name, summaries = summaries)
        lines.append(f"| {name} | {MODE_NAME[mode]} | {metric} | " + " | ".join(cells) + " |" + card_cell)
        for key, row_name, row_metric in EXTRA_ROWS.get(name, []):
            if any(field(summary = summary, key = key) is not None for summary in summaries.values()):
                values = [field(summary = summaries[label], key = key) if label in summaries else None for label in labels]
                for label, value in zip(labels, values):
                    if value is not None:
                        data.setdefault(f"{name}@{mode}:{key}", {})[label] = value
                cells = ["—" if value is None else f"{value}" for value in values]
                lines.append(f"| {row_name} | {MODE_NAME[mode]} | {row_metric} | " + " | ".join(cells) + " |" + ("  |" if vision else ""))
    notes = []
    for label in labels:
        name, description = model_name(label = label, group = group)
        notes.append(f"- {name}（标签 {label}）：{description}。")
    text = "\n".join(lines) + "\n\n" + "\n".join(notes) + "\n"
    loops = loop_table(results = results, rows = rows, labels = labels, names = names)
    if loops:
        text += "\n生成中判定为循环而提前结束的条数（条数（原样循环、近似循环各几条）/ 回答数；是否本可以在之后答完无法判断）：\n\n" + loops
    return text, data


def summary_table(out_root: Path, plan: list) -> tuple:
    """两张表：识图与视频（只测语音、音视频的标签不列），语音与音视频（表前注明原版 Qwen3.5-2B 不能接收音频）。列为计划中的
    模型（结果目录中其他模型的结果不列），行为这些模型在计划中的与已有结果的（评测集，模式）。"""
    results = collect_results(out_root = out_root)
    planned = set(plan)
    parts = [settings_text(results = results)]
    data = {}
    text, scores = bench_table(results = results, planned = planned, group = "vision")
    if text:
        parts.append("## 识图与视频\n\n" + text)
        data.update(scores)
    text, scores = bench_table(results = results, planned = planned, group = "audio")
    if text:
        parts.append("## 语音与音视频\n\n原版 Qwen3.5-2B 不能接收音频。各 projector 都用续写格式训练（音频标记后直接接转写和 <|endoftext|>，不套聊天"
            "模板）；评测时语音问答照常用对话格式。\n\n" + text)
        data.update(scores)
    text, scores = bench_table(results = results, planned = planned, group = "text")
    if text:
        parts.append("## 纯文字\n\n输入只有文字（请求中没有音频），不经过音频塔与 projector。\n\n" + text)
        data.update(scores)
    text, scores = forgetting_table(results = results, planned = planned)
    if text:
        parts.append(text)
        data.update(scores)
    text = makesense_table(results = results, planned = planned)
    if text:
        parts.append(text)
    return "\n".join(parts), data


# 时间段提问的四种输入在对比表中的写法（接在模型的简称后面）
MAKESENSE_INPUTS = {
    "makesense_ts": "只听音频",
    "makesense_ts_json": "只读词级时间戳 JSON（没有音频）",
    "makesense_ts_audiojson": "听音频并读词级时间戳 JSON",
    "makesense_ts_audiojson_answer": "听音频并读词级时间戳 JSON 和参考答案",
}
# 对比表的列：(summary 中的字段, 列名)
MAKESENSE_COLUMNS = [
    ("score", "主指标：" + MAKESENSE_SCORE_LABEL + "（%）"),
    ("ok_share", "找到该段（全部计分的题，%）"),
    ("leak_share", "带出窗口外内容（全部计分的题，%）"),
    ("miss_share", "没找到该段（全部计分的题，%）"),
]


def makesense_rule_text(results: dict) -> str:
    """对比表前的打分规则说明（数值取自 makesense_ts 的设置），以及结果中不计分的片段数。"""
    from pipeline.eval import makesense_ts

    rule = makesense_ts.SCORE_RULE
    counts = sorted({
        (summary["excluded"]["clips"], summary["excluded"]["answers"])
        for (_, name, _), summary in results.items()
        if name in mm_bench.MAKESENSE_BENCHES and isinstance(summary.get("excluded"), dict)
    })
    if len(counts) == 1:
        excluded = f"，这些结果中有 {counts[0][0]} 个片段、{counts[0][1]} 条回答"
    elif counts:
        excluded = "，各项的数目见各自的 summary.json"
    else:
        excluded = ""
    return (
        f"打分用边界容差规则（第 {rule['version']} 版，用户 12-13 确定，pipeline/eval/makesense_ts.py）。" + MAKESENSE_FOUND_RULE + "只看回答"
        f"（思考模式取 </think> 之后的部分），回答为空算没找到。提问中的 X、Y 是窗口起止取一位小数，与词级时间戳有取整误差，容差 "
        f"τ = {rule['tau']} 秒。比较前做 NFKC 规范化、转小写，把标点、符号与数字换成空格；中文、日语、韩语按字比较，英语按词比较。"
        "该段中必须找到的词是时间区间完全落在 (X + τ, Y − τ) 内的词（没有时用窗口的全部词）；时间区间与 [X − τ, X + τ] 或 "
        "[Y − τ, Y + τ] 相交的边界词找不找得到都可以；窗口外紧挨的词是窗口每一侧完全在 [X − τ, Y + τ] 之外、离窗口最近的 "
        f"{rule['forbidden_words']} 个词，一侧合起来不到 {rule['min_side_units']} 个字或词时不检查这一侧。回答里「找到」一段词指回答中"
        f"有一段能与它对齐，编辑距离除以它的字数或词数低于 {rule['contain_threshold']}，只认原文，改写或翻译不算。每条回答归为三类："
        "没找到该段（回答里找不到必须找到的词）、带出窗口外内容（找到了该段，也找到了某一侧窗口外紧挨的词）、找到该段（其余）。"
        "主指标为" + MAKESENSE_SCORE_LABEL + "，窗口正常指窗口不含片段的全部词；另三列为全部计分的题中"
        f"三类的比例，比例都按回答条数合计（不按语言取平均）。词级时间戳超出音频长度 {rule['overflow_seconds']} 秒以上的片段不计分{excluded}。"
    )


def makesense_table(results: dict, planned: set) -> str:
    """时间段提问的对比表：每个（模型，输入，模式）一行（计划中有的与已有结果的），行名写明是哪个模型、读什么输入（简称见
    short_name，表下列出全称与说明），列为主指标与全部计分的题中三类回答的比例。行的顺序：只读词级时间戳 JSON 的各模型、训练
    过的运行的音频输入、#80 起点的音频输入。没有任何时间段提问时为空。"""
    planned_labels = {key[0] for key in planned}
    keys = {key for key in set(planned) | set(results) if key[1] in mm_bench.MAKESENSE_BENCHES and key[0] in planned_labels}
    if not keys:
        return ""
    labels = label_order(labels = [key[0] for key in sorted(keys, key = str)])

    def group_of(name):
        return "text" if BENCHES[name].kind in TEXT_KINDS else "audio"

    def rank(key):
        label, name, mode = key
        tier = 0 if group_of(name = name) == "text" else 2 if label == "ref" else 1
        return (tier, labels.index(label), mm_bench.MAKESENSE_BENCHES.index(name), MODES.index(mode))

    lines = [
        "| 模型与输入 | 评测集 | 模式 | " + " | ".join(title for _, title in MAKESENSE_COLUMNS) + " |",
        "|" + " --- |" * (len(MAKESENSE_COLUMNS) + 3),
    ]
    groups = {}
    for label, name, mode in sorted(keys, key = rank):
        short = short_name(label = label, group = group_of(name = name))
        groups.setdefault((short, label), set()).add(group_of(name = name))
        summary = results.get((label, name, mode))
        if summary is None:
            cells = ["—"] * len(MAKESENSE_COLUMNS)
        elif summary.get("score_metric") != mm_bench.MakeSenseTS.SCORE_METRIC:
            # 还没有按现在的规则重算汇总的结果（例如找不到准备的题目），不与新规则的数值混在一起
            cells = [f"旧写法（{summary.get('score_metric') or 'rate'}），未重算"] + ["—"] * (len(MAKESENSE_COLUMNS) - 1)
        else:
            cells = ["—" if summary.get(key) is None else f"{summary.get(key)}" for key, _ in MAKESENSE_COLUMNS]
        separator = " " if short[-1].isascii() else ""
        lines.append(f"| {short}{separator}{MAKESENSE_INPUTS[name]} | {name} | {MODE_NAME[mode]} | " + " | ".join(cells) + " |")
    notes = []
    for (short, label), used in groups.items():
        full, description = model_name(label = label, group = "audio" if "audio" in used else "text")
        alias = "" if full == short else f"即「{full}」"
        notes.append(f"- {short}（标签 {label}）{alias}：{description}。")
    return (
        "## 时间段提问（四种输入）\n\n"
        "同样的片段、时间窗口与两条提问（\"What is said between X and Y seconds?\" / \"第 X 秒到第 Y 秒之间说了什么？\"），输入有四种："
        "只听音频（makesense_ts）；只读词级时间戳 JSON、没有音频（makesense_ts_json：用户回合为片段的词级时间戳，即 MakeSense 转写的 "
        "tokens 字段原样写成 JSON，再接一个空行与提问）；听音频并读词级时间戳 JSON（makesense_ts_audiojson：先是与 makesense_ts 相同的"
        "音频，后面接与 makesense_ts_json 相同的文字）；听音频并读词级时间戳 JSON 和参考答案（makesense_ts_audiojson_answer：与 "
        "makesense_ts_audiojson 相同，文字最后再接一个空行与参考答案，即窗口内的文字，英文提问写作 \"Reference answer: …\"，中文提问"
        "写作「参考答案：…」）。\n\n"
        + makesense_rule_text(results = results) + "\n\n"
        + "\n".join(lines) + "\n\n" + "\n".join(notes) + "\n"
    )


def makesense_current(summary: dict) -> bool:
    """时间段提问的 summary.json 是否已经是现在的打分写法（主指标与规则版本都相同）。"""
    from pipeline.eval import makesense_ts

    rule = summary.get("score_rule") or {}
    return summary.get("score_metric") == mm_bench.MakeSenseTS.SCORE_METRIC and rule.get("version") == makesense_ts.SCORE_RULE_VERSION


def rescore_makesense(records: list, items: dict) -> list:
    """按准备的题目（{题号: 题目}）给预测补上（或换成）现在规则的判定 boundary_rule，打分的回答为预测中的 hypothesis（思考
    模式为 </think> 之后的部分）。题目的窗口或语言与预测记下的不同时报错（准备结果在评测之后变过）。"""
    for record in records:
        item = items.get(record["item_id"])
        if item is None:
            raise ValueError(f"准备的题目中没有 {record['item_id']}")
        q = item["q"]
        window = record.get("window") or {}
        if (window.get("start"), window.get("end"), record.get("lang")) != (q["start"], q["end"], q["lang"]):
            raise ValueError(f"{record['item_id']} 的窗口或语言与准备的题目不同（准备结果在评测之后变过）")
        record["boundary_rule"] = mm_bench.MakeSenseTS.boundary_fields(item = item, text = record["hypothesis"])
    return records


def refresh_makesense(out_root: Path, prep_root: Path | None, log = None) -> list:
    """时间段提问的结果按现在的打分写法重算汇总：summary.json 的主指标或规则版本（score_rule.version）不是现在的写法时，用
    predictions.jsonl 中的回答与 prep_root 下准备的题目（词级时间戳与音频时长）重新打分（rescore_makesense），不重新生成，
    也不改 predictions.jsonl。summary.json 先去掉旧写法的打分字段，再写入新的汇总（生成设置、用时等其余字段不变），另记
    rebuilt：重算的时间、规则版本、原来的主指标与 score（之前重算过时，那次的记录放在 earlier 中）；summary.md 随之重写。
    已经是现在的写法的跳过，所以重复运行不会再改动。准备的题目读不到或对不上时记下原因、这一项保持原样。只看
    <标签>/<时间段提问>@<模式>/。返回改写过的结果目录。"""
    from pipeline.eval import makesense_ts

    changed = []
    root = Path(out_root)
    if not root.exists():
        return changed
    cache = {}

    def report(message):
        if log is not None:
            log(message)

    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue
        for name in mm_bench.MAKESENSE_BENCHES:
            for mode in MODES:
                out_dir = item_dir(out_root = root, label = directory.name, name = name, mode = mode)
                path = out_dir / "summary.json"
                predictions = out_dir / "predictions.jsonl"
                if not path.exists() or not predictions.exists():
                    continue
                summary = json.loads(s = path.read_text(encoding = "utf-8"))
                if makesense_current(summary = summary):
                    continue
                bench = mm_bench.variant(name = name, mode = mode)
                try:
                    if prep_root is None:
                        raise ValueError("没有给出准备目录（--prep-root）")
                    prep_dir = Path(prep_root) / mm_bench.prep_name(bench = name)
                    if prep_dir not in cache:
                        cache[prep_dir] = {item["id"]: item for item in mm_prepare.read_items(prep_dir = prep_dir)}
                    with open(file = predictions, encoding = "utf-8") as handle:
                        records = [json.loads(s = line) for line in handle if line.strip()]
                    rescore_makesense(records = records, items = cache[prep_dir])
                    fresh = bench.summarize(records = records)
                except (OSError, KeyError, ValueError) as error:
                    report(f"{directory.name} {name}@{mode}：没有按现在的规则重算汇总，保持原样（{type(error).__name__}: {error}）")
                    continue
                head = {key: summary[key] for key in ("bench", "mode", "model") if key in summary}
                rest = {
                    key: value for key, value in summary.items()
                    if key not in head and key not in fresh and key not in mm_bench.MakeSenseTS.LEGACY_SUMMARY_KEYS and key != "rebuilt"
                }
                rebuilt = {
                    "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "from": "predictions.jsonl 中的回答与准备的题目（词级时间戳、音频时长）",
                    "score_rule_version": makesense_ts.SCORE_RULE_VERSION,
                    "previous_score": summary.get("score"),
                    # 最早的写法没有 score_metric，score 是该段错误率（现在 old_strict_rule 中的 rate）
                    "previous_metric": summary.get("score_metric") or "rate",
                }
                if summary.get("rebuilt"):
                    rebuilt["earlier"] = summary["rebuilt"]
                summary = {**head, **fresh, **rest, "rebuilt": rebuilt}
                write_json(path = path, data = summary)
                (out_dir / "summary.md").write_text(data = bench_markdown(summary = summary), encoding = "utf-8")
                changed.append(out_dir)
                report(
                    f"{directory.name} {name}@{mode}：按边界容差规则（第 {makesense_ts.SCORE_RULE_VERSION} 版）重新打分、重算汇总"
                    f"（原主指标 {rebuilt['previous_metric']} {rebuilt['previous_score']}，现 {bench.SCORE_METRIC} {summary['score']}）"
                )
    return changed


def forgetting_table(results: dict, planned: set) -> tuple:
    """Speech-IFEval 的遗忘率表：每种模式一行，级联参照（ref 的 speech_ifeval_cascade）一列，计划中语音输入（speech_ifeval）的
    各模型各一列，格子为「IFrate（Δ %）」；Δ 只用两边都打了分的部分（pipeline.eval.speech_ifeval.forgetting）。没有
    speech_ifeval 结果时为空。返回 (文字, {"speech_ifeval@<模式>:delta": {标签: Δ}})。"""
    from pipeline.eval import speech_ifeval

    planned_labels = {key[0] for key in planned}
    audio = {key: value for key, value in results.items() if key[1] == "speech_ifeval" and key[0] in planned_labels}
    if not audio:
        return "", {}
    labels = label_order(labels = [key[0] for key in sorted(audio, key = str)])
    names = [model_name(label = label, group = "audio")[0] for label in labels]
    lines = [
        "| 模式 | 级联参照（原始 Qwen3.5-2B 读音频的文字描述） | " + " | ".join(names) + " |",
        "|" + " --- |" * (len(labels) + 2),
    ]
    data = {}
    for mode in MODES:
        if not any(key[2] == mode for key in audio):
            continue
        cascade = results.get(("ref", "speech_ifeval_cascade", mode))
        cells = []
        for label in labels:
            summary = audio.get((label, "speech_ifeval", mode))
            if summary is None:
                cells.append("—")
                continue
            if cascade is None:
                cells.append(f"{summary['score']}（没有级联参照）")
                continue
            result = speech_ifeval.forgetting(audio_parts = summary.get("parts") or {}, cascade_parts = cascade.get("parts") or {})
            data.setdefault(f"speech_ifeval@{mode}:delta", {})[label] = result["delta"]
            only = "" if result["parts"] == cascade.get("scored_parts") else f"，只计 {'、'.join(result['parts'])}"
            cells.append(f"{result['ifrate_audio']}（Δ {result['delta']}%{only}）")
        cascade_cell = "—" if cascade is None else f"{cascade['score']}（{'、'.join(cascade.get('scored_parts') or [])}）"
        lines.append(f"| {MODE_NAME[mode]} | {cascade_cell} | " + " | ".join(cells) + " |")
    text = (
        "## Speech-IFEval 遗忘率\n\n"
        "格子为 IFrate（%），括号中为遗忘率 Δ = (IFrate_语音输入 − IFrate_级联参照) / IFrate_级联参照（%，同一模式）。级联参照为原始 "
        "Qwen3.5-2B 读官方给出的音频文字描述（textual_audio：时间、转写、性别与情绪）后回答同样的指令（官方参照系统的写法）。"
        "IFrate 为已打分部分遵循率的平均：chain_of_thought 需要 LLM 判定，没有判定时只计 closed_ended、creative_writing，"
        "与官方三个部分的平均不能直接比较；Δ 只用两边都打了分的部分。\n\n"
        + "\n".join(lines) + "\n"
    )
    return text, data


def write_summary(args, plan: list, log = None) -> None:
    """重写汇总表 summary.md 与 summary.json；之前先把时间段提问的结果按现在的打分写法重算（refresh_makesense）。"""
    refresh_makesense(out_root = args.out_root, prep_root = getattr(args, "prep_root", None), log = log)
    table, data = summary_table(out_root = args.out_root, plan = plan)
    Path(args.out_root).mkdir(parents = True, exist_ok = True)
    (Path(args.out_root) / "summary.md").write_text(data = "# 多模态评测汇总（任务 #72）\n\n" + table, encoding = "utf-8")
    labels = label_order(labels = [label for label, _, _ in plan])
    models = {}
    groups = ["vision", "audio"] + (["text"] if any(BENCHES[name].kind in TEXT_KINDS for _, name, _ in plan) else [])
    for group in groups:
        shown = [label for label in labels if group == "audio" or not audio_only(label = label)]
        models[group] = {label: model_name(label = label, group = group)[0] for label in shown}
    saved = {"plan": [list(item) for item in plan], "models": models, "scores": data, "card": CARD}
    if any(name in mm_bench.MAKESENSE_BENCHES for _, name, _ in plan):
        from pipeline.eval import makesense_ts

        # 时间段提问的打分规则（各项的 summary.json 中也有 score_rule）
        saved["makesense_score_rule"] = {"score_metric": mm_bench.MakeSenseTS.SCORE_METRIC, **makesense_ts.SCORE_RULE}
    write_json(path = Path(args.out_root) / "summary.json", data = saved)


# ---------------------------------------------------------------- 入口


def parse_args(argv: list | None = None) -> argparse.Namespace:
    work = Path(os.environ.get("WORK_DIR", "/home/luoxiao/workspace/qwen3.5-asr-work"))
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--plan",
        default = REPO / "pipeline" / "eval" / "mm_plan.json",
        type = Path,
        help = "计划文件：{模型标签: {评测集: [模式]}}（模型标签：ref、<运行>@<步数>、cpt-proj-2b@<步数>；模式：nothink、think）",
    )
    parser.add_argument("--models", default = "", help = "只做计划中的这些模型（逗号分隔，默认全部）")
    parser.add_argument("--benches", default = "", help = "只做计划中的这些评测集（逗号分隔，默认全部）：" + ",".join(BENCHES))
    parser.add_argument("--modes", default = "", help = "只做计划中的这些模式（逗号分隔，默认全部）：" + ",".join(MODES))
    parser.add_argument("--model-dir", default = REPO / "qwen3.5-2b-mllm", type = Path, help = "融合模型目录")
    parser.add_argument(
        "--audio-timestamp-interval",
        default = None,
        type = float,
        help = "显式覆盖音频时间锚点间隔（秒）；不给时自动从检查点 processor_config.json / train_config.json / model_dir 读取",
    )
    parser.add_argument("--runs-root", default = Path("/mnt/f/models/qwen3.5-asr/c71-runs"), type = Path)
    parser.add_argument(
        "--cpt-proj-root",
        default = work / "data" / "T72" / "v2b-2b-cpt77-projector-only-full",
        type = Path,
        help = "cpt-proj-2b@<步数> 的检查点目录（只训练 projector 的整轮 2B：与 #80 同起点、同 projector 设置，语言模型始终冻结）",
    )
    parser.add_argument("--ref-projector", default = work / "data" / "T71l" / "init" / "v2b-2b-cpt77-projector" / "checkpoint-0002700" / "projector.safetensors", type = Path)
    parser.add_argument("--data-root", default = Path("/mnt/f/models/qwen3.5-asr/dataset/eval"), type = Path, help = "评测集镜像目录（只读）")
    parser.add_argument("--prep-root", default = Path("/mnt/virtualDisk/tmp/T72/prep"), type = Path)
    parser.add_argument("--raw-root", default = Path("/mnt/virtualDisk/tmp/T72/raw"), type = Path)
    parser.add_argument("--job-root", default = Path("/mnt/virtualDisk/tmp/T72/jobs"), type = Path, help = "vLLM 任务目录")
    parser.add_argument("--tmp-root", default = work / "tmp" / "T72", type = Path, help = "导出的模型目录（vllm-full/）与容器 HOME（vllm-home/）")
    parser.add_argument("--out-root", default = work / "data" / "T72", type = Path)
    parser.add_argument("--gpu-lock", default = work / "gpu.lock", type = Path)
    parser.add_argument("--busy-mib", default = 3000, type = int, help = "已用显存超过这么多 MiB 时等待（其他程序占着 GPU）")
    parser.add_argument("--py-hf", default = work / "envs" / "mllm-train" / "bin" / "python", type = Path, help = "核对时 transformers 一侧的 python（有 flash-linear-attention）")
    parser.add_argument("--py-audio", default = work / "envs" / "mllm-eval" / "bin" / "python", type = Path, help = "纯音频核对时 transformers 一侧的 python（有 soundfile）")
    parser.add_argument("--py-ifeval", default = Path("/home/luoxiao/.miniconda3/envs/py3.12/bin/python"), type = Path, help = "IFEval 打分的 python（langdetect、nltk）")
    parser.add_argument("--image", default = "vllm/vllm-openai:nightly-x86_64")
    parser.add_argument(
        "--vllm-python",
        default = None,
        type = Path,
        help = "在无 Docker 的环境如 Colab GPU 上用本地 vLLM 虚拟环境 Python 直跑 mm_vllm_worker",
    )
    parser.add_argument("--gpu-memory-utilization", default = 0.9, type = float, help = "识图、视频（vLLM 做多模态内存估计）")
    parser.add_argument("--gpu-memory-utilization-unprofiled", default = 0.8, type = float, help = "音频、音视频（不做多模态内存估计，给编码器留出余量）")
    parser.add_argument("--max-num-batched-tokens", default = 16384, type = int)
    # 同时交给 vLLM 的请求数上限（用户 12-11 确认）
    parser.add_argument("--max-inflight-image", default = 128, type = int)
    parser.add_argument("--max-inflight-video", default = 24, type = int, help = "视频请求同时交给 vLLM 的条数（每条的像素张量在内存中约 0.6 GB）")
    parser.add_argument("--max-inflight-audio", default = 128, type = int)
    parser.add_argument("--max-inflight-av", default = 16, type = int)
    parser.add_argument("--max-inflight-text", default = 128, type = int, help = "只有文字的请求同时交给 vLLM 的条数")
    parser.add_argument(
        "--loop-check-every",
        default = LOOP_CHECK_EVERY,
        type = int,
        help = "生成中每多生成这么多 token 判定一次循环（pipeline/eval/loop_stop.py）；0 为不检测",
    )
    parser.add_argument(
        "--loop-near-wait",
        default = LOOP_NEAR_WAIT,
        type = int,
        help = "近似循环判出后再生成这么多 token（N），到那时最新的窗口仍达阈值才停（0 为判出即停）；默认为用户 12-11 确定的 1024",
    )
    parser.add_argument(
        "--llm-repeat-detection",
        action = "store_true",
        help = "另加 LLM 重复判定（显式给出才启用）：生成到 --llm-start 个 token 起、每多 --llm-every 个 token 由判定模型回答 "
        "is_repeating: yes / no，yes 时中止（见 pipeline/eval/llm_repeat.py）；要同时开着循环检测（--loop-check-every 大于 0）",
    )
    parser.add_argument("--llm-base-url", default = None, help = "判定模型的 OpenAI 兼容地址（到 /v1 为止）")
    parser.add_argument("--llm-api-key", default = None, help = "判定模型的 API key（可选，本地模型可以不给）")
    parser.add_argument(
        "--llm-api-key-env",
        default = None,
        help = "从这个环境变量读判定模型的 API key（代替 --llm-api-key，免得 key 出现在进程的命令行里）",
    )
    parser.add_argument("--llm-model", default = None, help = "判定模型名")
    parser.add_argument("--llm-reasoning-effort", default = None, help = "给判定模型的 reasoning_effort（可选，不给就不传）")
    parser.add_argument(
        "--llm-prompt-version",
        default = None,
        type = int,
        help = "判定所用 system 提示词的版本（见 pipeline/eval/llm_repeat.py 的 SYSTEM_PROMPTS；默认为其中的 PROMPT_VERSION）",
    )
    parser.add_argument("--llm-start", default = 32768, type = int, help = "第一次判定时已生成的 token 数")
    parser.add_argument("--llm-every", default = 16384, type = int, help = "之后每多生成这么多 token 再判定一次")
    parser.add_argument("--llm-workers", default = 8, type = int, help = "宿主机上同时进行的判定请求数")
    parser.add_argument(
        "--cot-judge-base-url",
        default = None,
        help = "Speech-IFEval chain_of_thought 部分判定模型的 OpenAI 兼容地址（到 /v1 为止；不给时这一部分不打分）",
    )
    parser.add_argument("--cot-judge-model", default = None, help = "chain_of_thought 判定模型名")
    parser.add_argument("--cot-judge-api-key-env", default = None, help = "存放 chain_of_thought 判定模型 API key 的环境变量名（本地服务可以不给）")
    parser.add_argument("--cot-judge-workers", default = 8, type = int, help = "chain_of_thought 同时进行的判定请求数")
    mm_prepare.add_extra_arguments(parser = parser)
    parser.set_defaults(
        speech_ifeval_data = work / "data" / "T72" / "speech_ifeval" / "src" / "data" / "eval_data",
        makesense_root = Path("/home/luoxiao/workspace/MakeSense-dev/Emilia-Dataset"),
        makesense_audio_roots = "/mnt/virtualDisk/dataset/audio/StreamingTranslation/Emilia-Dataset",
        train_manifest = Path("/mnt/virtualDisk/dataset/audio/qwen3.5-asr/v2/train/manifest-v2b.jsonl"),
    )
    parser.add_argument("--workers", default = 12, type = int, help = "准备数据的进程数")
    parser.add_argument("--limit", default = None, type = int, help = "每个评测集只做前这么多条请求（冒烟测试）")
    parser.add_argument("--check", default = 0, type = int, help = "大于 0 时只做 vLLM 与 transformers 的核对（每个评测集前这么多条）")
    parser.add_argument("--check-max-tokens", default = 64, type = int)
    parser.add_argument("--keep-job", action = "store_true")
    parser.add_argument("--keep-export", action = "store_true", help = "做完一个模型后保留导出的模型目录")
    parser.add_argument("--prepare-only", action = "store_true")
    parser.add_argument("--skip-prepare", action = "store_true")
    parser.add_argument("--summary-only", action = "store_true")
    parser.add_argument("--dry-run", action = "store_true")
    return parser.parse_args(args = argv)


# ---------------------------------------------------------------- 计划


def load_plan(path: Path) -> list:
    """计划文件（JSON）：{模型标签: {评测集: [模式, …]}}，以 _ 开头的键为说明。返回 [(标签, 评测集, 模式)]。"""
    data = json.loads(s = Path(path).read_text(encoding = "utf-8"))
    items = []
    for label, benches in data.items():
        if label.startswith("_"):
            continue
        for name, modes in benches.items():
            if name not in BENCHES:
                raise SystemExit(f"计划 {path} 中有未知的评测集：{name}")
            for mode in modes:
                if mode not in MODES:
                    raise SystemExit(f"计划 {path} 中有未知的模式：{label} {name} {mode}")
                if audio_only(label = label) and BENCHES[name].kind in VISION_KINDS + TEXT_KINDS:
                    raise SystemExit(f"计划 {path} 中 {label} 只评测语音、音视频，不能评测 {name}")
                items.append((label, name, mode))
    return items


def select_plan(plan: list, models: str = "", benches: str = "", modes: str = "") -> list:
    """按 --models、--benches、--modes（逗号分隔，空为不限）筛选计划，并按执行顺序排列：先非思考、后思考（全部评测集的
    非思考做完再做思考），同一模式内评测集按 DEFAULT_ORDER，同一评测集内按模型的顺序（ref、其他运行、只训练 projector 的
    模型）。"""
    wanted = [{value for value in text.split(",") if value} for text in (models, benches, modes)]
    unknown = [name for name in wanted[1] if name not in BENCHES] + [mode for mode in wanted[2] if mode not in MODES]
    if unknown:
        raise SystemExit(f"未知的评测集或模式：{unknown}")
    chosen = [
        item for item in plan
        if all(not values or item[index] in values for index, values in enumerate(wanted))
    ]
    labels = label_order(labels = [label for label, _, _ in plan])
    return sorted(chosen, key = lambda item: (MODES.index(item[2]), mm_bench.DEFAULT_ORDER.index(item[1]), labels.index(item[0])))


def plan_text(args, items: list) -> str:
    lines = [
        "计划（模型 × 评测集 × 模式，按此顺序：先全部评测集的非思考，再全部评测集的思考；同一模式内还在准备的评测集往后排；"
        "已有 summary.json 的跳过；四类都用 vLLM 树外模型）："
    ]
    total = 0
    for label, name, mode in items:
        done = (item_dir(out_root = args.out_root, label = label, name = name, mode = mode) / "summary.json").exists()
        minutes = 0 if done else MINUTES.get((name, mode), 30)
        total += minutes
        state = "已完成" if done else f"约 {minutes} 分钟"
        lines.append(f"  {label:<40} {name:<14} {mode:<8} {BENCHES[name].kind:<6} {state}")
    lines.append(f"合计约 {total / 60:.1f} 小时（GPU；不含准备数据）")
    for prep in dict.fromkeys(mm_bench.prep_name(bench = name) for _, name, _ in items):
        prep_dir = Path(args.prep_root) / prep
        state = "未准备"
        if mm_prepare.is_done(prep_dir = prep_dir):
            done = json.loads(s = (prep_dir / mm_prepare.DONE).read_text(encoding = "utf-8"))
            state = "已准备（全部）" if done.get("limit") is None else f"只准备了前 {done['limit']} 题，会补齐"
        lines.append(f"  准备 {prep:<12} {state}")
    return "\n".join(lines)


def prepared(args, prep: str, limit: int | None) -> bool:
    """准备目录已经写完、且覆盖要做的范围（limit 为 None 时要求完整准备过）；第三批中取决于选项的评测集（Speech-IFEval、
    makesense_ts）另要求 done.json 中记下的设置与这次的选项相同。"""
    config = mm_prepare.prep_config(name = prep, options = mm_prepare.extra_options(args = args))
    return mm_prepare.done_matches(prep_dir = Path(args.prep_root) / prep, limit = limit, config = config)


def start_prepare(args, preps: list, limit: int | None, log):
    """还没准备好的评测集交给一个后台的 mm_prepare 进程（只用 CPU），按评测顺序准备；GPU 先做已经准备好的。"""
    todo = [prep for prep in preps if not prepared(args = args, prep = prep, limit = limit)]
    if not todo:
        return None
    # 准备得快的先做（Belebele 几分钟；视频与音视频要解码上千段视频）
    todo.sort(key = lambda prep: PREP_RANK.get(prep, 0))
    command = [
        sys.executable, "-m", "pipeline.eval.mm_prepare",
        "--data-root", str(args.data_root),
        "--prep-root", str(args.prep_root),
        "--raw-root", str(args.raw_root),
        "--benches", ",".join(todo),
        "--workers", str(args.workers),
        "--model-dir", str(args.model_dir),
    ]
    if limit is not None:
        command += ["--limit", str(limit)]
    command += extra_prepare_flags(args = args)
    log_path = Path(args.out_root) / "prepare.log"
    log(f"后台准备 {','.join(todo)}（日志 {log_path}）")
    handle = open(file = log_path, mode = "a", encoding = "utf-8")
    return subprocess.Popen(args = command, cwd = REPO, stdin = subprocess.DEVNULL, stdout = handle, stderr = subprocess.STDOUT)


def extra_prepare_flags(args) -> list:
    """第三批的选项原样交给后台的 mm_prepare（没有给出的不传）。"""
    flags = []
    for name in (
        "speech_ifeval_data", "makesense_root", "makesense_audio_roots", "train_manifest",
        "makesense_seen_per_lang", "makesense_window", "makesense_seed",
    ):
        value = getattr(args, name, None)
        if value is not None and value != "":
            flags += ["--" + name.replace("_", "-"), str(value)]
    return flags


def next_bench(args, pending: list, limit: int | None, process, log) -> tuple:
    """pending 为按执行顺序排好的 [(模式, 评测集)]。在与第一个相同的模式中按顺序取第一个已经准备好的评测集，GPU 不必等
    排在前面、还在准备的评测集（不跨到下一个模式）。都没准备好时等后台准备；准备进程已经结束时按顺序取第一个（由
    wait_prepared 报错，记为失败）。"""
    announced = False
    current = [group for group in pending if group[0] == pending[0][0]]
    while True:
        for group in current:
            if args.skip_prepare or prepared(args = args, prep = mm_bench.prep_name(bench = group[1]), limit = limit):
                return group
        if process is None or process.poll() is not None:
            return current[0]
        if not announced:
            log(f"等后台准备（还没准备好：{','.join(dict.fromkeys(mm_bench.prep_name(bench = name) for _, name in current))}）")
            announced = True
        time.sleep(30)


def wait_prepared(args, prep: str, limit: int | None, process, log) -> None:
    """等后台准备写完 prep；准备进程已经结束而 prep 仍没有写完时报错（这一项记为失败）。"""
    announced = False
    while not prepared(args = args, prep = prep, limit = limit):
        if process is None or process.poll() is not None:
            raise RuntimeError(f"{prep} 没有准备好（后台准备进程已结束，见 {Path(args.out_root) / 'prepare.log'}）")
        if not announced:
            log(f"等后台准备 {prep}")
            announced = True
        time.sleep(30)


def main(argv: list | None = None) -> int:
    args = parse_args(argv = argv)
    plan = load_plan(path = args.plan)
    items = select_plan(plan = plan, models = args.models, benches = args.benches, modes = args.modes)
    if args.dry_run:
        print(plan_text(args = args, items = items))
        return 0
    Path(args.out_root).mkdir(parents = True, exist_ok = True)
    log = log_to(path = Path(args.out_root) / "mm_local.log")
    if args.summary_only:
        write_summary(args = args, plan = plan, log = log)
        return 0
    if args.llm_repeat_detection and (not args.llm_base_url or not args.llm_model or args.loop_check_every <= 0):
        raise SystemExit("--llm-repeat-detection 需要 --llm-base-url、--llm-model，并且 --loop-check-every 大于 0")
    if args.loop_check_every > 0 and (args.loop_near_wait is None or args.loop_near_wait < 0):
        raise SystemExit(f"--loop-near-wait 必须是不小于 0 的整数（现在为 {args.loop_near_wait}）")
    if bool(args.cot_judge_base_url) != bool(args.cot_judge_model):
        raise SystemExit("--cot-judge-base-url 与 --cot-judge-model 要同时给出（都不给时 chain_of_thought 不打分）")
    limit = args.check or args.limit
    preps = list(dict.fromkeys(mm_bench.prep_name(bench = name) for _, name, _ in items))
    process = None if args.skip_prepare else start_prepare(args = args, preps = preps, limit = limit, log = log)
    if args.prepare_only:
        return 0 if process is None else process.wait()
    try:
        return run_all(args = args, plan = plan, items = items, limit = limit, process = process, log = log)
    except Stop as stop:
        log(f"{stop}，停止（已完成的项目保留，下次运行时跳过）")
        if process is not None and process.poll() is None:
            process.terminate()
        return 128 + stop.signum


def missing_files(model: dict) -> list:
    """模型要用的检查点文件中不存在的（projector，以及要替换时的语言模型）。"""
    paths = [model["projector"], model["language_model"]]
    return [Path(path) for path in paths if path is not None and not Path(path).exists()]


def run_all(args, plan: list, items: list, limit: int | None, process, log) -> int:
    def on_signal(signum, frame):
        raise Stop(signum = signum)

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, on_signal)
    prompter = Prompter(model_dir = args.model_dir)
    labels = list(dict.fromkeys(label for label, _, _ in items))
    models = {label: resolve_model(label = label, args = args) for label in labels}
    failures = []
    for label in labels:
        missing = missing_files(model = models[label])
        if missing:
            skipped = [item for item in items if item[0] == label]
            log(f"{label} 的检查点文件不存在：{'、'.join(str(path) for path in missing)}；跳过它的 {len(skipped)} 项，其他模型照常做")
            failures += [(label, f"{name}@{mode}", f"检查点文件不存在：{missing[0]}") for _, name, mode in skipped]
            items = [item for item in items if item[0] != label]
            del models[label]
    # 启动时已经存在的导出目录可能是另一个同时运行的驱动程序在用（例如正式评测旁的冒烟测试），结束时只删除本次新导出的
    existing = {label for label, model in models.items() if Path(model["export"]).exists()}
    # 先全部评测集的非思考、再全部评测集的思考；每个（模式，评测集）把计划中的模型都做完再做下一个，做完就能比较
    pending = list(dict.fromkeys((mode, name) for _, name, mode in items))
    while pending:
        group = next_bench(args = args, pending = pending, limit = limit, process = process, log = log)
        pending.remove(group)
        name = group[1]
        for label, bench_name, mode in items:
            if (mode, bench_name) != group:
                continue
            model = models[label]
            out_dir = item_dir(out_root = args.out_root, label = label, name = name, mode = mode)
            marker = out_dir / ("check.json" if args.check else "summary.json")
            if marker.exists():
                log(f"{label} {name}@{mode}：已有 {marker.name}，跳过")
                continue
            out_dir.mkdir(parents = True, exist_ok = True)
            item_log = log_to(path = out_dir / "run.log")
            try:
                if not args.skip_prepare:
                    wait_prepared(args = args, prep = mm_bench.prep_name(bench = name), limit = limit, process = process, log = item_log)
                with GpuLock(path = args.gpu_lock, busy_mib = args.busy_mib, log = item_log):
                    if args.check:
                        check(args = args, model = model, name = name, mode = mode, prompter = prompter, log = item_log)
                    else:
                        evaluate(args = args, model = model, name = name, mode = mode, prompter = prompter, log = item_log)
            except Stop:
                raise
            except Exception as error:  # 单项失败不影响其他项
                failures.append((label, f"{name}@{mode}", f"{type(error).__name__}: {error}"))
                item_log(f"失败：{type(error).__name__}: {error}\n{traceback.format_exc()}")
        if not args.check:
            write_summary(args = args, plan = plan, log = log)
    if not args.keep_export:
        from pipeline.eval import mm_vllm

        for label, model in models.items():
            if label in existing:
                log(f"{model['export']} 在启动时已经存在，保留（可能有其他驱动程序在用）")
            elif Path(model["export"]).exists():
                mm_vllm.remove_export(export_dir = model["export"], log = log)
    if process is not None and process.poll() is None:
        log("等后台准备进程结束")
        process.wait()
    for label, name, error in failures:
        log(f"失败的项目：{label} {name}：{error[:300]}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
