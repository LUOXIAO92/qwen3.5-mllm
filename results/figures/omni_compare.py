"""#72：与公开的音频、全模态小模型做横向对比的两张图。

    python results/figures/omni_compare.py --t72 <工作目录>/data/T72 --text-bench <工作目录>/data/T71e/bench --out-dir results/figures

图一（v2-omni-audio-compare.png）：语音、音视频八项评测的分数。我们的三组（#80 最后一步的思考、非思考，#80 起点的思考）
从 #72 的结果目录读 summary.json；其他模型的分数来自各自的论文、模型卡或评测集官方榜（见下面 AUDIO 的注释），口径（版本、
提示词、解码）各不相同，只能看大致差距。2M-Belebele 没有端到端模型的公开分数，不画。

图二（v2-omni-forgetting-compare.png）：加入音频后，文本、图片、视频相对主干的变化（百分点）。我们的是 #80 最后一步对原始
Qwen3.5-2B，同一套评测；其他模型的差值取自各自报告中的主干对照（见 DELTAS 的注释），多数不是同一设置下测的。
数字的完整出处在工作目录 data/T72 的 audio_sota_survey.csv 与 omni_general_survey.csv。
"""

import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use(backend = "Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from pipeline.train.plot_curves import GRID, SURFACE, TEXT_PRIMARY, TEXT_SECONDARY

START = "ref"
FINAL = "c-frmix-kl32tail-lr1e-6-full@317483"
# 我们的三组：（标签、颜色）；颜色经 dataviz 的配色检查（三色全部通过）
OURS = {
    "final_think": ("#80 final (thinking)", "#2a78d6"),
    "final_nothink": ("#80 final (non-thinking)", "#eb6834"),
    "start_think": ("#80 start (thinking)", "#6250d6"),
}
OTHER = "#bdbcb7"
# 图三的柱子：我们用 #80 最后一步的蓝色，其他模型与前两张图一样用灰色
SERIES_OURS = "#2a78d6"

# 图一的评测：（#72 的评测名，图中标题）
AUDIO_BENCHES = [
    ("mmau", "MMAU (test-mini)"),
    ("mmar", "MMAR"),
    ("mmsu", "MMSU"),
    ("vb_openbookqa", "VoiceBench OpenBookQA"),
    ("vb_mmsu", "VoiceBench MMSU"),
    ("vb_ifeval", "VoiceBench IFEval"),
    ("dailyomni", "Daily-Omni"),
    ("worldsense", "WorldSense"),
]
# 其他模型的公开分数（模型方自报或评测集官方榜优先）：
# - WeMM-Video-2B：arXiv 2611.26409 表 5（MMAU、MMAR、MMSU，Instruct）与表 2（Daily-Omni、WorldSense，Thinking）
# - LFM3-Audio-2B：arXiv 2612.00514 表 16（MMAU 为 v05.15.25 test-mini）；LFM3-Omni-2B：同报告与 LiquidAI/LFM3-Omni-2B 模型卡
# - Eureka-Audio-Instruct（1.7B）：模型方报告（MMAU 版本未写）
# - Qwen2.5-Omni-3B：模型卡（MMAU 63.3，推断为原版；VoiceBench 三项）；MMAR、MMSU、Daily-Omni 为各评测集官方榜
#   （Daily-Omni 为论文第二版）；WorldSense 为 LFM3-Omni-2B 模型卡中 Liquid AI 的测量
# - Qwen3-Omni-30B-A3B：技术报告 arXiv 2509.17765（Instruct）；MMAR 为官方榜的 Thinking；Daily-Omni 为官方榜的 Instruct
AUDIO = {
    "mmau": [("WeMM-Video-2B", 72.4), ("LFM3-Audio-2B", 67.5), ("Eureka-Audio-1.7B", 74.67), ("Qwen2.5-Omni-3B", 63.3), ("Qwen3-Omni-30B-A3B (ref.)", 77.5)],
    "mmar": [("WeMM-Video-2B", 56.9), ("LFM3-Audio-2B", 50.6), ("LFM3-Omni-2B", 51.4), ("Eureka-Audio-1.7B", 56.2), ("Qwen2.5-Omni-3B", 53.8), ("Qwen3-Omni-30B-A3B (ref.)", 66.4)],
    "mmsu": [("WeMM-Video-2B", 65.6), ("LFM3-Audio-2B", 58.36), ("Qwen2.5-Omni-3B", 56.83), ("Qwen3-Omni-30B-A3B (ref.)", 69.0)],
    "vb_openbookqa": [("LFM3-Audio-2B", 69.01), ("Eureka-Audio-1.7B", 69.23), ("Qwen2.5-Omni-3B", 74.73), ("Qwen3-Omni-30B-A3B (ref.)", 89.7)],
    "vb_mmsu": [("LFM3-Audio-2B", 55.5), ("Eureka-Audio-1.7B", 55.63), ("Qwen2.5-Omni-3B", 50.23), ("Qwen3-Omni-30B-A3B (ref.)", 68.1)],
    "vb_ifeval": [("LFM3-Audio-2B", 75.39), ("Eureka-Audio-1.7B", 53.21), ("Qwen2.5-Omni-3B", 42.1), ("Qwen3-Omni-30B-A3B (ref.)", 77.8)],
    "dailyomni": [("WeMM-Video-2B", 76.5), ("LFM3-Omni-2B", 70.09), ("Qwen2.5-Omni-3B", 60.23), ("Qwen3-Omni-30B-A3B (ref.)", 71.85)],
    "worldsense": [("WeMM-Video-2B", 52.4), ("LFM3-Omni-2B", 47.1), ("Qwen2.5-Omni-3B", 44.99), ("Qwen3-Omni-30B-A3B (ref.)", 54.0)],
}

# 图二的评测：（键，图中标题，#72 的评测名或 None 表示文本基准）
DELTA_BENCHES = [
    ("mmlu_redux", "MMLU-Redux", None),
    ("ceval", "C-Eval", None),
    ("ifeval", "IFEval", None),
    ("mmmu", "MMMU", "mmmu"),
    ("mmbench", "MMBench v1.1", "mmbench"),
    ("ocrbench", "OCRBench", "ocrbench"),
    ("mathvista", "MathVista", "mathvista"),
    ("videomme", "Video-MME", "videomme"),
]
# 其他模型相对主干的差值（百分点，加入音频后 − 主干）：
# - WeMM-Video-2B：论文表 6、7 对 Qwen3.5-2B 模型卡的思考模式（不是同一报告；WeMM 另加了新知识并做了 RL、多专家 OPD）
# - Qwen2.5-Omni-3B / 7B：模型卡与技术报告中对 Qwen2.5-3B / 7B（文本）、Qwen2.5-VL-7B（图片、视频；Video-MME 无字幕）
# - TLive-Omni-4B：同表对 Qwen3.5-4B，都不开思考
# - LFM3-Omni-2B：同一家对 LFM3-VL-2B（图片、视频，都不思考）；IFEval 对文本模型 LFM3-1.7B（后者推理，模式不同）
# - VITA-1.5、Ola-7B：同一报告中加入音频前后两个阶段的对照
# - Megrez-3B-Omni：对 Megrez-3B-Instruct
# - Qwen3-Omni-30B-A3B-Base：技术报告表 16，对同语料、同训练日程但不加音频的基座（唯一严格受控的对照）
# - Qwen3-Omni-30B-A3B-Instruct：同表对 Qwen3-30B-A3B-Instruct-2507
DELTAS = {
    "mmlu_redux": [("WeMM-Video-2B*", -3.9), ("Qwen2.5-Omni-3B", -3.5), ("Qwen2.5-Omni-7B", -4.4), ("Qwen3-Omni-30B-A3B-Instruct", -2.7), ("Qwen3-Omni-30B-A3B-Base (controlled)", 0.43)],
    "ceval": [("WeMM-Video-2B*", -1.2), ("Megrez-3B-Omni", -0.8)],
    "ifeval": [("WeMM-Video-2B*", 5.7), ("LFM3-Omni-2B†", -14.6), ("Megrez-3B-Omni", -2.1), ("Qwen3-Omni-30B-A3B-Instruct", -3.7)],
    "mmmu": [("WeMM-Video-2B*", -3.0), ("TLive-Omni-4B", -1.2), ("LFM3-Omni-2B", -6.16), ("Qwen2.5-Omni-7B", 0.6), ("VITA-1.5", -1.0), ("Ola-7B", -0.5), ("Qwen3-Omni-30B-A3B-Base (controlled)", 2.11)],
    "mmbench": [("WeMM-Video-2B*", -0.2), ("TLive-Omni-4B", 0.7), ("LFM3-Omni-2B", -2.82), ("Qwen2.5-Omni-7B", -0.8), ("VITA-1.5", -0.4), ("Ola-7B", 0.8)],
    "ocrbench": [("WeMM-Video-2B*", -2.7), ("TLive-Omni-4B", 0.7), ("LFM3-Omni-2B", -1.6), ("VITA-1.5", -2.0), ("Ola-7B", -0.5), ("Qwen3-Omni-30B-A3B-Base (controlled)", 0.2)],
    "mathvista": [("WeMM-Video-2B*", 2.1), ("TLive-Omni-4B", -1.1), ("LFM3-Omni-2B", -6.0), ("Qwen2.5-Omni-7B", -0.3), ("VITA-1.5", 0.0)],
    "videomme": [("WeMM-Video-2B*", -1.4), ("TLive-Omni-4B", -0.3), ("LFM3-Omni-2B", -0.2), ("Qwen2.5-Omni-7B", -0.8), ("VITA-1.5", -0.7), ("Ola-7B", 0.6), ("Qwen3-Omni-30B-A3B-Base (controlled)", 0.03)],
}


def half_up(value: float) -> float:
    """四舍五入到一位小数，与 #72 分析中的写法一致（Python 的格式化按二进制舍入，50.65 会写成 50.6）。"""
    return float(Decimal(repr(round(value, 2))).quantize(exp = Decimal("0.1"), rounding = ROUND_HALF_UP))


def score(t72: Path, label: str, bench: str, mode: str):
    """#72 某项的主分数（百分数）；还没做完时为 None。"""
    path = t72 / label / f"{bench}@{mode}" / "summary.json"
    if not path.exists():
        return None
    return float(json.loads(s = path.read_text(encoding = "utf-8"))["score"])


def text_scores(text_bench: Path, label: str) -> dict:
    """文本基准（#71 的 text_bench，非思考）：MMLU-Redux、C-Eval 的准确率与 IFEval 的 prompt 级严格比例，百分数。"""
    root = text_bench / label
    read = lambda name: json.loads(s = (root / f"{name}.json").read_text(encoding = "utf-8"))
    return {
        "mmlu_redux": 100 * read(name = "mmlu_redux")["accuracy"],
        "ceval": 100 * read(name = "ceval")["accuracy"],
        "ifeval": 100 * read(name = "ifeval")["prompt_strict"],
    }


def ours_audio(t72: Path, bench: str) -> list:
    """我们三组在某项语音、音视频评测上的分数：（标签、分数、颜色）。"""
    rows = []
    for key, label, mode in (("final_think", FINAL, "think"), ("final_nothink", FINAL, "nothink"), ("start_think", START, "think")):
        value = score(
            t72 = t72,
            label = label,
            bench = bench,
            mode = mode,
        )
        rows.append((OURS[key][0], value, OURS[key][1]))
    return rows


def ours_delta(t72: Path, text: dict, key: str, bench) -> list:
    """#80 最后一步相对原始 Qwen3.5-2B 的变化；文本基准只有非思考。"""
    if bench is None:
        return [(OURS["final_nothink"][0], text["final"][key] - text["ref"][key], OURS["final_nothink"][1])]
    rows = []
    for mode, our_key in (("think", "final_think"), ("nothink", "final_nothink")):
        final = score(
            t72 = t72,
            label = FINAL,
            bench = bench,
            mode = mode,
        )
        ref = score(
            t72 = t72,
            label = START,
            bench = bench,
            mode = mode,
        )
        delta = None if final is None or ref is None else final - ref
        rows.append((OURS[our_key][0], delta, OURS[our_key][1]))
    return rows


def panel(axis, title: str, rows: list, xlim: tuple, fmt: str, zero: bool, slots: int) -> None:
    """一个小图：横向条形，最上面是我们的几组（彩色），下面是其他模型（灰色），条形末端写数值。

    slots 为同一张图中各小图的最多行数；纵轴都按它排，行数少的小图下面留空，条形粗细一致。"""
    axis.set_facecolor(color = SURFACE)
    labels = [row[0] for row in rows]
    positions = list(range(len(rows)))[::-1]
    pad = (xlim[1] - xlim[0]) * 0.012
    for position, (label, value, color) in zip(positions, rows):
        if value is None:
            axis.text(
                x = 0.0 if zero else xlim[0] + 1,
                y = position,
                s = "  pending",
                va = "center",
                ha = "left",
                fontsize = 8.5,
                color = TEXT_SECONDARY,
                style = "italic",
            )
            continue
        axis.barh(
            y = position,
            width = value,
            height = 0.62,
            color = color,
            edgecolor = SURFACE,
            linewidth = 1.0,
        )
        axis.text(
            x = value + (pad if value >= 0 else -pad),
            y = position,
            s = fmt.format(half_up(value = value)),
            va = "center",
            ha = "left" if value >= 0 else "right",
            fontsize = 8.5,
            color = TEXT_PRIMARY,
        )
    axis.set_yticks(
        ticks = positions,
        labels = labels,
        fontsize = 8.5,
        color = TEXT_PRIMARY,
    )
    axis.set_xlim(left = xlim[0], right = xlim[1])
    axis.set_ylim(bottom = len(rows) - 0.4 - slots, top = len(rows) - 0.4)
    axis.grid(
        visible = True,
        axis = "x",
        color = GRID,
        linewidth = 0.8,
    )
    axis.set_axisbelow(b = True)
    if zero:
        axis.axvline(x = 0.0, color = TEXT_SECONDARY, linewidth = 1.0)
    axis.tick_params(axis = "x", colors = TEXT_SECONDARY, labelsize = 8.5)
    axis.tick_params(axis = "y", length = 0)
    for side in ("top", "right"):
        axis.spines[side].set_visible(b = False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(c = GRID)
    axis.set_title(
        label = title,
        loc = "left",
        color = TEXT_PRIMARY,
        fontsize = 10.5,
        fontweight = "bold",
    )


def new_figure(height: float):
    """2 行 4 列的小图网格，每格一项评测。"""
    return plt.subplots(
        nrows = 2,
        ncols = 4,
        figsize = (20, height),
        facecolor = SURFACE,
    )


def finish(figure, title: str, note: str, bottom: float, out: Path) -> None:
    """写总标题和底部说明，保存。"""
    figure.suptitle(
        t = title,
        x = 0.01,
        ha = "left",
        color = TEXT_PRIMARY,
        fontsize = 14,
    )
    figure.text(
        x = 0.01,
        y = 0.012,
        s = note,
        color = TEXT_SECONDARY,
        fontsize = 9,
        va = "bottom",
    )
    figure.tight_layout(rect = (0, bottom, 1, 0.95))
    figure.savefig(fname = out, dpi = 130, facecolor = SURFACE)
    plt.close(fig = figure)


def audio_figure(t72: Path, out: Path) -> None:
    figure, axes = new_figure(height = 9.6)
    slots = len(OURS) + max(len(rows) for rows in AUDIO.values())
    for axis, (bench, title) in zip(axes.flat, AUDIO_BENCHES):
        others = sorted(AUDIO[bench], key = lambda row: -row[1])
        rows = ours_audio(t72 = t72, bench = bench) + [(name, value, OTHER) for name, value in others]
        panel(
            axis = axis,
            title = title,
            rows = rows,
            xlim = (0, 100),
            fmt = "{:.1f}",
            zero = False,
            slots = slots,
        )
        axis.set_xlabel(xlabel = "Accuracy, %", color = TEXT_SECONDARY, fontsize = 9)
    note = (
        "Ours (colored): model-card sampling, one sample per item, 81,920-token cap; looping answers that never finish thinking count as wrong. "
        "#80 start = original Qwen3.5-2B LM + projector trained 2,700 steps.\n"
        "Others (gray): self-reported or official-leaderboard numbers; benchmark versions, prompts and decoding differ, so compare roughly. "
        "WeMM-Video-2B: audio = instruct, audio-visual = thinking. Qwen3-Omni-30B-A3B is a larger reference."
    )
    finish(
        figure = figure,
        title = "Audio and audio-visual understanding: our 2B model vs. published small audio / omni models",
        note = note,
        bottom = 0.06,
        out = out,
    )


def forgetting_figure(t72: Path, text_bench: Path, out: Path) -> None:
    text = {
        "ref": text_scores(text_bench = text_bench, label = START),
        "final": text_scores(text_bench = text_bench, label = FINAL),
    }
    figure, axes = new_figure(height = 10.4)
    slots = 2 + max(len(rows) for rows in DELTAS.values())
    for axis, (key, title, bench) in zip(axes.flat, DELTA_BENCHES):
        others = sorted(DELTAS[key], key = lambda row: row[1])
        ours = ours_delta(
            t72 = t72,
            text = text,
            key = key,
            bench = bench,
        )
        panel(
            axis = axis,
            title = title,
            rows = ours + [(name, value, OTHER) for name, value in others],
            xlim = (-19, 8),
            fmt = "{:+.1f}",
            zero = True,
            slots = slots,
        )
        axis.set_xlabel(xlabel = "Change vs. backbone, percentage points", color = TEXT_SECONDARY, fontsize = 9)
    note = (
        "Ours (colored): #80 final vs. original Qwen3.5-2B, same evaluation; text benchmarks are non-thinking only (IFEval = prompt-level strict). "
        "Our training data, including self-generated replay, has no images or video.\n"
        "Others (gray): deltas from each report's backbone comparison; most are not controlled (different reports, modes or decoding). "
        "* WeMM-Video-2B vs. the Qwen3.5-2B model card (thinking); WeMM adds new knowledge and RL / multi-expert OPD post-training.\n"
        "† LFM3-Omni-2B (non-reasoning) vs. the text model LFM3-1.7B in reasoning mode. "
        "\"controlled\" = Qwen3-Omni base vs. the same base trained without audio (same data and schedule)."
    )
    finish(
        figure = figure,
        title = "What adding audio costs: text, image and video scores relative to each model's own backbone",
        note = note,
        bottom = 0.075,
        out = out,
    )


# 图三（v2-omni-data-volume.png）：训练数据量。我们的数字来自 #80 的统计（工作目录 data/T80/data_cost，#80 评论）：
# 第二段送进模型的 token 约 6.06 亿（ASR 一侧 5.49 亿、自回放 0.57 亿），加第一段按比例估算的约 0.05 亿；外部音频 9,044 小时。
# 其他模型按各自报告原文（工作目录 data/T72/omni_data_cost_survey.csv），未换算、未估算；只报了部分阶段的标「≥」：
# - MiMo-Audio-7B：预训练 2.6T + 5T，SFT 100B
# - Qwen3-Omni-30B-A3B：只有 S2 约 2T（S1、S3、后训练未报告）；AuT 编码器另用 2,000 万小时有监督音频
# - Step-Audio 2：持续预训练 1.356T + SFT 4B；全部训练共 800 万小时音频
# - WeMM-Video：全家族共用约 1.2T，未按阶段、尺寸拆分
# - Qwen2.5-Omni-7B：只有 Stage 2 的 300B + 100B + 800B（文本与其他阶段未报告）
# - Kimi-Audio-7B：预训练 585B 音频 + 585B 文本，约 1,300 万小时；SFT 约 30 万小时未给 token
# - Eureka-Audio：对齐约 100B + 联合预训练 "up to approximately 1T" + SFT 约 30B
# - LFM3-Omni-2B：projector 预热 20B + 全模态中训 530B + SFT 42B，起点 LFM3-Audio 的音频中训未给 token
# - LFM3-Audio-2B：中训与 SFT 共 1,125,388 小时（去重）；VITA-1.5：音频对齐 11,000 小时（同文另一处写 110,000 小时）
OUR_TOKENS = 6.1e8
OUR_HOURS = 9044.1
TOKENS = [
    ("LFM3-Omni-2B", 5.92e11, True),
    ("Eureka-Audio-1.7B", 1.13e12, False),
    ("Kimi-Audio-7B", 1.17e12, True),
    ("WeMM-Video (2B / 4B / 9B)", 1.2e12, False),
    ("Qwen2.5-Omni-7B", 1.2e12, True),
    ("Step-Audio 2", 1.36e12, False),
    ("Qwen3-Omni-30B-A3B", 2.0e12, True),
    ("MiMo-Audio-7B", 7.7e12, False),
]
HOURS = [
    ("VITA-1.5", 11000.0, False),
    ("LFM3-Audio-2B", 1125388.0, False),
    ("Step-Audio 2", 8.0e6, False),
    ("Kimi-Audio-7B", 1.3e7, True),
    ("Qwen3-Omni-30B-A3B (encoder)", 2.0e7, True),
]


def amount(value: float, unit: str) -> str:
    """把数量写成 0.61B、1.2T 或 9,044 h 这样的短写法。"""
    if unit == "h":
        return f"{value / 1e6:.3g}M h" if value >= 1e6 else f"{value:,.0f} h"
    if 1e8 <= value < 1e9:
        return f"{value / 1e9:.2g}B"
    for size, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if value >= size:
            return f"{value / size:.3g}{suffix}"
    return f"{value:.3g}"


def break_mark(axis, x: float, y: float, half: float) -> None:
    """在柱子上画一道斜向的裂口：一条底色的斜带，两边各一条细线。x 是裂口左下角的位置（对数横轴上按倍数偏移）。"""
    slant = 1.22
    gap = 1.13
    band = [(x, y - half), (x * slant, y + half), (x * slant * gap, y + half), (x * gap, y - half)]
    axis.add_patch(Polygon(xy = band, closed = True, facecolor = SURFACE, edgecolor = "none", zorder = 4))
    for offset in (1.0, gap):
        axis.plot(
            [x * offset, x * slant * offset],
            [y - half, y + half],
            color = TEXT_SECONDARY,
            linewidth = 1.0,
            zorder = 5,
        )


def bar_panel(axis, title: str, ours: tuple, others: list, unit: str, xlim: tuple, xlabel: str) -> None:
    """对数横轴上的横向柱状图：第一行是我们（蓝色），下面是其他模型（灰色），按数量从小到大。

    柱子都从横轴左端出发；每根柱子靠近起点处有一道裂口，横轴同一位置也断开，表示横轴是对数刻度、每格 10 倍。
    柱子末端写数量和是我们的几倍。"""
    rows = [(ours[0], ours[1], False, SERIES_OURS)] + [(name, value, partial, OTHER) for name, value, partial in sorted(others, key = lambda row: row[1])]
    positions = list(range(len(rows)))[::-1]
    left = xlim[0]
    mark = left * 1.9
    axis.set_facecolor(color = SURFACE)
    axis.set_xscale(value = "log")
    for position, (name, value, partial, color) in zip(positions, rows):
        axis.barh(
            y = position,
            width = value - left,
            left = left,
            height = 0.62,
            color = color,
            edgecolor = SURFACE,
            linewidth = 1.0,
            zorder = 3,
        )
        break_mark(
            axis = axis,
            x = mark,
            y = position,
            half = 0.36,
        )
        ratio = value / ours[1]
        times = "" if color == SERIES_OURS else f"  (~{ratio:,.1f}\u00d7 ours)" if ratio < 10 else f"  (~{ratio:,.0f}\u00d7 ours)"
        axis.text(
            x = value * 1.25,
            y = position,
            s = ("\u2265 " if partial else "") + amount(value = value, unit = unit) + times,
            va = "center",
            ha = "left",
            fontsize = 9,
            color = TEXT_PRIMARY,
        )
    for offset in (1.0, 1.13):
        axis.plot(
            [mark * offset, mark * 1.22 * offset],
            [-0.025, 0.025],
            color = TEXT_SECONDARY,
            linewidth = 1.0,
            transform = axis.get_xaxis_transform(),
            clip_on = False,
            zorder = 5,
        )
    axis.set_yticks(
        ticks = positions,
        labels = [row[0] for row in rows],
        fontsize = 9.5,
        color = TEXT_PRIMARY,
    )
    axis.set_xlim(left = xlim[0], right = xlim[1])
    axis.set_ylim(bottom = -0.6, top = len(rows) - 0.4)
    axis.grid(
        visible = True,
        axis = "x",
        color = GRID,
        linewidth = 0.8,
    )
    axis.set_axisbelow(b = True)
    axis.tick_params(axis = "x", colors = TEXT_SECONDARY, labelsize = 9)
    axis.tick_params(axis = "y", length = 0)
    for side in ("top", "right"):
        axis.spines[side].set_visible(b = False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(c = GRID)
    axis.set_xlabel(xlabel = xlabel, color = TEXT_SECONDARY, fontsize = 9.5)
    axis.set_title(
        label = title,
        loc = "left",
        color = TEXT_PRIMARY,
        fontsize = 11,
        fontweight = "bold",
    )


def data_figure(out: Path) -> None:
    figure, axes = plt.subplots(
        nrows = 1,
        ncols = 2,
        figsize = (20, 6.6),
        facecolor = SURFACE,
        gridspec_kw = {"width_ratios": [1.15, 1.0]},
    )
    bar_panel(
        axis = axes[0],
        title = "Training tokens reported",
        ours = ("Ours: #80 (all tokens, incl. self-replay)", OUR_TOKENS),
        others = TOKENS,
        unit = "tokens",
        xlim = (1e8, 3e14),
        xlabel = "Tokens (log scale: each grid step is 10\u00d7)",
    )
    bar_panel(
        axis = axes[1],
        title = "Audio hours reported",
        ours = ("Ours: #80 (external audio)", OUR_HOURS),
        others = HOURS,
        unit = "h",
        xlim = (1e3, 2e9),
        xlabel = "Hours of audio (log scale: each grid step is 10\u00d7)",
    )
    note = (
        "Ours: #80 stage 2 (one v2b epoch) 0.606B tokens = ASR side 0.549B (audio 0.437B, transcripts 0.102B, markers 0.010B) + self-generated replay 0.057B; "
        "stage 1 adds ~0.005B. No external SFT, no image or video data.\n"
        "Bars start at the left edge ($10^{8}$ tokens, $10^{3}$ hours); the break mark on each bar and on the axis means the scale is logarithmic, not linear.\n"
        "Others: numbers as written in each report, summed over the stages that report them; \u2265 = some stages unreported. "
        "Token counts mix audio, text, image and video, and audio token rates differ (e.g. 6.25 Hz vs. ~13 Hz), so compare orders of magnitude only.\n"
        "Qwen3-Omni hours = supervised audio for its audio encoder; Kimi-Audio = pretraining audio; VITA-1.5 = audio alignment stage (the paper also states 110,000 h)."
    )
    finish(
        figure = figure,
        title = "Training data volume: our 2B model vs. published audio / omni models",
        note = note,
        bottom = 0.17,
        out = out,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__.split(sep = "\n")[0])
    parser.add_argument(
        "--t72",
        required = True,
        type = Path,
        help = "#72 的结果目录（data/T72）",
    )
    parser.add_argument(
        "--text-bench",
        required = True,
        type = Path,
        help = "文本基准的结果目录（data/T71e/bench）",
    )
    parser.add_argument("--out-dir", default = Path("results/figures"), type = Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents = True, exist_ok = True)
    audio_figure(t72 = args.t72, out = args.out_dir / "v2-omni-audio-compare.png")
    forgetting_figure(t72 = args.t72, text_bench = args.text_bench, out = args.out_dir / "v2-omni-forgetting-compare.png")
    data_figure(out = args.out_dir / "v2-omni-data-volume.png")


if __name__ == "__main__":
    main()
