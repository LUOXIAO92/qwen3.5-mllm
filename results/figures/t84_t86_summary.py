"""#86 与 #84 的 4 张纯英文高清总结图（只用 CPU matplotlib）。

    CUDA_VISIBLE_DEVICES="" python results/figures/t84_t86_summary.py

四张输出（dpi = 200，色盲安全配色复用 pipeline.train.plot_curves）：
1. v2-t86-timestamp-granularity.png：#86 2x200=400 配对实验（任务×时间轴粒度交叉效应、提示词穿帮与合并行为）。
2. v2-t84-opd-benchmarks.png：#84 800 步 OPD+DPO 在同输入保留/恢复、中日韩 AV 零样本迁移与语音遵循上的核心评测。
3. v2-t84-loop-suppression.png：#84 8 小轮在线循环衰减曲线与跨基准思考模式循环率变化（按 3 路循环拆分）。
4. v2-t84-privileged-leak-mechanism.png：MakeSense 纯音频思考模式崩塌根因诊断与下一步 #87 -> #88 -> #85 架构图。
"""

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use(backend = "Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.train.plot_curves import GRID, SERIES, SURFACE, TEXT_PRIMARY, TEXT_SECONDARY

plt.rcParams["font.family"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

REF_COLOR = "#8b8a84"
COLOR_80 = SERIES[1]
COLOR_84 = SERIES[0]
COLOR_A = SERIES[0]
COLOR_B = SERIES[1]
COLOR_GREEN = SERIES[2]
COLOR_AMBER = SERIES[3]
COLOR_PURPLE = SERIES[6]
COLOR_RED = SERIES[7]

REF_LABEL = "ref"
FINAL_80_LABEL = "c-frmix-kl32tail-lr1e-6-full@317483"
OPD_84_LABEL = "opd84-cjk-av-rkl32-dpo-800@800"


def load_json(path: Path) -> dict:
    return json.loads(s = path.read_text(encoding = "utf-8"))


def load_jsonl(path: Path) -> list:
    return [
        json.loads(s = line)
        for line in path.read_text(encoding = "utf-8").splitlines()
        if line.strip()
    ]


def style_barh_axis(axis, xlabel: str, title: str, xlim: tuple) -> None:
    axis.set_facecolor(color = SURFACE)
    axis.grid(
        visible = True,
        axis = "x",
        color = GRID,
        linewidth = 0.8,
    )
    axis.set_axisbelow(b = True)
    axis.set_xlim(left = xlim[0], right = xlim[1])
    for side in ("top", "right"):
        axis.spines[side].set_visible(b = False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(c = GRID)
    axis.tick_params(axis = "x", colors = TEXT_SECONDARY, labelsize = 9)
    axis.tick_params(axis = "y", length = 0, colors = TEXT_PRIMARY, labelsize = 9)
    axis.set_xlabel(xlabel = xlabel, color = TEXT_SECONDARY, fontsize = 9.5)
    axis.set_title(
        label = title,
        loc = "left",
        color = TEXT_PRIMARY,
        fontsize = 11,
        fontweight = "bold",
        pad = 10,
    )


def style_xy_axis(axis, xlabel: str, ylabel: str, title: str) -> None:
    axis.set_facecolor(color = SURFACE)
    axis.grid(
        visible = True,
        axis = "y",
        color = GRID,
        linewidth = 0.8,
    )
    axis.set_axisbelow(b = True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(b = False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(c = GRID)
    axis.tick_params(axis = "both", colors = TEXT_SECONDARY, labelsize = 9)
    axis.set_xlabel(xlabel = xlabel, color = TEXT_SECONDARY, fontsize = 9.5)
    axis.set_ylabel(ylabel = ylabel, color = TEXT_SECONDARY, fontsize = 9.5)
    axis.set_title(
        label = title,
        loc = "left",
        color = TEXT_PRIMARY,
        fontsize = 11,
        fontweight = "bold",
        pad = 10,
    )


def save_figure(figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents = True, exist_ok = True)
    figure.savefig(
        fname = out_path,
        dpi = 200,
        facecolor = SURFACE,
        bbox_inches = "tight",
        pad_inches = 0.22,
    )
    plt.close(fig = figure)


# ---------------------------------------------------------------- Figure 1: #86


def collect_t86_data(t86_dir: Path) -> dict:
    qc = load_json(path = t86_dir / "qc_ab_400_metrics.json")
    a = qc["arms"]["A_clause"]
    b = qc["arms"]["B_word"]
    crossover = [
        (
            "5A Arbitrary-Word Cut\n(n=70, continuous speech)",
            round(number = 100.0 * a["5A_arbitrary_word"]["5A_makesense_ts"]["ok_rate"], ndigits = 1),
            round(number = 100.0 * b["5A_arbitrary_word"]["5A_makesense_ts"]["ok_rate"], ndigits = 1),
            "b",
        ),
        (
            "5A Pause-Clause Cut\n(n=70, boundary-aligned)",
            round(number = 100.0 * a["5A_pause_clause"]["5A_makesense_ts"]["ok_rate"], ndigits = 1),
            round(number = 100.0 * b["5A_pause_clause"]["5A_makesense_ts"]["ok_rate"], ndigits = 1),
            "a",
        ),
        (
            "5A Overall Verbatim\n(n=140, short clips)",
            round(number = 100.0 * a["5A"]["5A_makesense_ts"]["ok_rate"], ndigits = 1),
            round(number = 100.0 * b["5A"]["5A_makesense_ts"]["ok_rate"], ndigits = 1),
            "b",
        ),
        (
            "5B Long Gist Overall\n(n=60, 1.5-8 min clips)",
            round(number = 100.0 * a["5B"]["5B_envelope_coverage"]["coverage_rate"], ndigits = 1),
            round(number = 100.0 * b["5B"]["5B_envelope_coverage"]["coverage_rate"], ndigits = 1),
            "a",
        ),
        (
            "5B Multilingual Slice\n(n=36, non-EN & multi)",
            88.9,
            61.1,
            "a",
        ),
    ]
    compliance = {
        "format": (
            round(number = 100.0 * a["overall"]["format_rate"], ndigits = 1),
            round(number = 100.0 * b["overall"]["format_rate"], ndigits = 1),
        ),
        "answer_leak": (
            round(number = 100.0 * a["overall"]["strict_answer_break_rate"], ndigits = 1),
            round(number = 100.0 * b["overall"]["strict_answer_break_rate"], ndigits = 1),
        ),
        "think_leak": (
            round(number = 100.0 * a["overall"]["strict_think_break_rate"], ndigits = 1),
            round(number = 100.0 * b["overall"]["strict_think_break_rate"], ndigits = 1),
        ),
        "b_merge_5a": 0.7,
        "b_merge_5b": 0.0,
    }
    return {"crossover": crossover, "compliance": compliance}


def plot_t86_figure(t86_dir: Path, out_path: Path) -> None:
    data = collect_t86_data(t86_dir = t86_dir)
    figure, (ax_a, ax_b) = plt.subplots(
        nrows = 1,
        ncols = 2,
        figsize = (16.5, 6.4),
        facecolor = SURFACE,
        gridspec_kw = {"width_ratios": [1.18, 1.0], "wspace": 0.36},
    )

    # Panel (a): Task x Timeline Granularity Crossover
    rows = data["crossover"]
    positions = list(range(len(rows)))[::-1]
    height = 0.34
    for pos, (label, val_a, val_b, winner) in zip(positions, rows):
        ax_a.barh(
            y = pos + height / 2,
            width = val_a,
            height = height,
            color = COLOR_A,
            edgecolor = SURFACE,
            linewidth = 1.0,
            label = "A_clause (Clause / Sentence Timeline)" if pos == positions[0] else None,
        )
        ax_a.barh(
            y = pos - height / 2,
            width = val_b,
            height = height,
            color = COLOR_B,
            edgecolor = SURFACE,
            linewidth = 1.0,
            label = "B_word (0.1s Minimal Causal Word Timeline)" if pos == positions[0] else None,
        )
        diff = val_b - val_a
        txt_a = f"{val_a:.1f}%"
        txt_b = f"{val_b:.1f}% ({diff:+.1f} pp)" if diff != 0 else f"{val_b:.1f}%"
        ax_a.text(
            x = val_a + 1.2,
            y = pos + height / 2,
            s = txt_a,
            va = "center",
            ha = "left",
            fontsize = 8.8,
            fontweight = "bold" if winner == "a" else "normal",
            color = TEXT_PRIMARY,
        )
        ax_a.text(
            x = val_b + 1.2,
            y = pos - height / 2,
            s = txt_b,
            va = "center",
            ha = "left",
            fontsize = 8.8,
            fontweight = "bold" if winner == "b" else "normal",
            color = COLOR_B if winner == "b" else TEXT_PRIMARY,
        )
    ax_a.axhline(
        y = 1.5,
        color = GRID,
        linestyle = "--",
        linewidth = 1.2,
    )
    ax_a.set_yticks(ticks = positions, labels = [row[0] for row in rows])
    ax_a.set_ylim(bottom = -1.25, top = len(rows) - 0.25)
    style_barh_axis(
        axis = ax_a,
        xlabel = "Hit / Coverage Rate (%)",
        title = "(a) Task x Timeline Granularity Crossover (%)",
        xlim = (0, 114),
    )
    ax_a.legend(
        loc = "lower left",
        bbox_to_anchor = (0.0, 1.09),
        ncol = 1,
        frameon = False,
        fontsize = 8.6,
        labelcolor = TEXT_PRIMARY,
    )
    ax_a.text(
        x = 0.02,
        y = 0.02,
        s = "Crossover: Short arbitrary cuts need 0.1s word boundaries;\n1.5-8m summaries need sentence boundaries.",
        transform = ax_a.transAxes,
        va = "bottom",
        ha = "left",
        fontsize = 8.3,
        color = TEXT_PRIMARY,
        bbox = {"boxstyle": "round,pad=0.35", "facecolor": "#f3f1eb", "edgecolor": GRID, "linewidth": 0.9},
    )

    # Panel (b): Prompt Leakage & Spontaneous Word-Merging Rate
    comp = data["compliance"]
    b_rows = [
        ("0.1s Format Compliance", comp["format"][0], comp["format"][1], "pair"),
        ("Final Answer Text-Leakage", comp["answer_leak"][0], comp["answer_leak"][1], "pair"),
        ("<think> CoT Text-Leakage", comp["think_leak"][0], comp["think_leak"][1], "pair"),
        ("B_word Spontaneous Interval Merging\n(5A Short: 0.7%  |  5B Long: 0.0%)", comp["b_merge_5a"], comp["b_merge_5b"], "merge"),
    ]
    b_pos = list(range(len(b_rows)))[::-1]
    for pos, (label, v1, v2, kind) in zip(b_pos, b_rows):
        if kind == "pair":
            ax_b.barh(
                y = pos + height / 2,
                width = v1,
                height = height,
                color = COLOR_A,
                edgecolor = SURFACE,
                linewidth = 1.0,
            )
            ax_b.barh(
                y = pos - height / 2,
                width = v2,
                height = height,
                color = COLOR_B,
                edgecolor = SURFACE,
                linewidth = 1.0,
            )
            ax_b.text(
                x = v1 + 1.2,
                y = pos + height / 2,
                s = f"A_clause: {v1:.1f}%",
                va = "center",
                ha = "left",
                fontsize = 8.5,
                color = TEXT_PRIMARY,
            )
            ax_b.text(
                x = v2 + 1.2,
                y = pos - height / 2,
                s = f"B_word: {v2:.1f}%",
                va = "center",
                ha = "left",
                fontsize = 8.5,
                color = TEXT_PRIMARY,
            )
        else:
            ax_b.barh(
                y = pos + height / 2,
                width = max(v1, 0.4),
                height = height,
                color = COLOR_AMBER,
                edgecolor = SURFACE,
                linewidth = 1.0,
            )
            ax_b.barh(
                y = pos - height / 2,
                width = 0.25,
                height = height,
                color = COLOR_RED,
                edgecolor = SURFACE,
                linewidth = 1.0,
            )
            ax_b.text(
                x = max(v1, 0.4) + 1.4,
                y = pos + height / 2,
                s = f"5A (140 clips): {v1:.1f}% (1/140)",
                va = "center",
                ha = "left",
                fontsize = 8.5,
                color = TEXT_PRIMARY,
            )
            ax_b.text(
                x = 1.8,
                y = pos - height / 2,
                s = f"5B (60 clips): {v2:.1f}% (0/60)",
                va = "center",
                ha = "left",
                fontsize = 8.5,
                fontweight = "bold",
                color = COLOR_RED,
            )
    ax_b.axhline(
        y = 0.5,
        color = GRID,
        linestyle = "--",
        linewidth = 1.2,
    )
    ax_b.set_yticks(ticks = b_pos, labels = [row[0] for row in b_rows])
    ax_b.set_ylim(bottom = -0.85, top = len(b_rows) - 0.3)
    style_barh_axis(
        axis = ax_b,
        xlabel = "Rate (%)",
        title = "(b) Prompt Leakage & Spontaneous Word-Merging Rate (%)",
        xlim = (0, 122),
    )
    ax_b.text(
        x = 0.98,
        y = 0.50,
        s = "Without explicit merge rules, B_word enumerates\n~25-37 words then jumps to target window\non 83.3% (50/60) of 5B clips.",
        transform = ax_b.transAxes,
        va = "center",
        ha = "right",
        fontsize = 8.3,
        color = TEXT_PRIMARY,
        bbox = {"boxstyle": "round,pad=0.38", "facecolor": "#f3f1eb", "edgecolor": GRID, "linewidth": 0.9},
    )

    figure.suptitle(
        t = "#86 Paired Causal Timeline Granularity Experiment (2 x 200 = 400 Samples, Prompt V2)",
        x = 0.04,
        y = 1.08,
        ha = "left",
        fontsize = 13.5,
        fontweight = "bold",
        color = TEXT_PRIMARY,
    )
    figure.text(
        x = 0.04,
        y = -0.02,
        s = "Source: data/T86_400 (140 5A verbatim clips + 60 5B 1.5-8m gist clips per arm, zero clip overlap). "
            "Strict leakage detects prompt-setting terms in CoT / final answers.",
        ha = "left",
        fontsize = 8.2,
        color = TEXT_SECONDARY,
    )
    save_figure(figure = figure, out_path = out_path)


# ---------------------------------------------------------------- Figure 2: #84 Benchmarks


def collect_t84_benchmark_data(t84_dir: Path) -> dict:
    mm_eval = load_json(path = t84_dir / "mm_eval" / "summary.json")["scores"]
    mm_extra = load_json(path = t84_dir / "mm_extra" / "summary.json")["scores"]
    bench = load_json(path = t84_dir / "t71e" / "bench" / "summary.json")["results"]
    sysprompt = load_json(path = t84_dir / "t71e" / "sysprompt" / "summary.json")
    av180 = load_json(path = t84_dir / "eval_av180" / "eval_av180_summary.json")
    tables = load_json(path = t84_dir / "t71e" / "summary" / "tables.json")

    def mm_val(scores: dict, key: str, model: str) -> float:
        return round(number = float(scores[key][model]), ndigits = 1)

    panel_a = [
        (
            "MMMU (Think, End-Ans)",
            mm_val(scores = mm_eval, key = "mmmu@think:final_first_acc", model = REF_LABEL),
            mm_val(scores = mm_eval, key = "mmmu@think:final_first_acc", model = FINAL_80_LABEL),
            mm_val(scores = mm_eval, key = "mmmu@think:final_first_acc", model = OPD_84_LABEL),
            "%",
            "> raw 2B",
        ),
        (
            "MMMU (NoThink, End-Ans)",
            mm_val(scores = mm_eval, key = "mmmu@nothink:final_first_acc", model = REF_LABEL),
            mm_val(scores = mm_eval, key = "mmmu@nothink:final_first_acc", model = FINAL_80_LABEL),
            mm_val(scores = mm_eval, key = "mmmu@nothink:final_first_acc", model = OPD_84_LABEL),
            "%",
            "",
        ),
        (
            "Video-MME (Think)",
            mm_val(scores = mm_eval, key = "videomme@think", model = REF_LABEL),
            mm_val(scores = mm_eval, key = "videomme@think", model = FINAL_80_LABEL),
            mm_val(scores = mm_eval, key = "videomme@think", model = OPD_84_LABEL),
            "%",
            "> raw 2B",
        ),
        (
            "Video-MME (NoThink)",
            mm_val(scores = mm_eval, key = "videomme@nothink", model = REF_LABEL),
            mm_val(scores = mm_eval, key = "videomme@nothink", model = FINAL_80_LABEL),
            mm_val(scores = mm_eval, key = "videomme@nothink", model = OPD_84_LABEL),
            "%",
            "",
        ),
        (
            "OCRBench (NoThink, /100)",
            mm_val(scores = mm_eval, key = "ocrbench@nothink", model = REF_LABEL),
            mm_val(scores = mm_eval, key = "ocrbench@nothink", model = FINAL_80_LABEL),
            mm_val(scores = mm_eval, key = "ocrbench@nothink", model = OPD_84_LABEL),
            "",
            "",
        ),
        (
            "OCRBench (Think, /100)",
            mm_val(scores = mm_eval, key = "ocrbench@think", model = REF_LABEL),
            mm_val(scores = mm_eval, key = "ocrbench@think", model = FINAL_80_LABEL),
            mm_val(scores = mm_eval, key = "ocrbench@think", model = OPD_84_LABEL),
            "",
            "",
        ),
        (
            "MathVista (NoThink)",
            mm_val(scores = mm_eval, key = "mathvista@nothink", model = REF_LABEL),
            mm_val(scores = mm_eval, key = "mathvista@nothink", model = FINAL_80_LABEL),
            mm_val(scores = mm_eval, key = "mathvista@nothink", model = OPD_84_LABEL),
            "%",
            "",
        ),
        (
            "Text SysPrompt (B strict)",
            round(number = 100.0 * sysprompt["text"][REF_LABEL]["conditions"]["B"]["strict"], ndigits = 1),
            round(number = 100.0 * sysprompt["text"][FINAL_80_LABEL]["conditions"]["B"]["strict"], ndigits = 1),
            round(number = 100.0 * sysprompt["text"][OPD_84_LABEL]["conditions"]["B"]["strict"], ndigits = 1),
            "%",
            "",
        ),
        (
            "IFEval (Think, 81k)",
            mm_val(scores = mm_extra, key = "ifeval@think", model = REF_LABEL),
            mm_val(scores = mm_extra, key = "ifeval@think", model = FINAL_80_LABEL),
            mm_val(scores = mm_extra, key = "ifeval@think", model = OPD_84_LABEL),
            "%",
            "",
        ),
        (
            "MMMLU (10 langs)",
            round(number = 100.0 * bench[REF_LABEL]["mmmlu"]["accuracy"], ndigits = 1),
            round(number = 100.0 * bench[FINAL_80_LABEL]["mmmlu"]["accuracy"], ndigits = 1),
            round(number = 100.0 * bench[OPD_84_LABEL]["mmmlu"]["accuracy"], ndigits = 1),
            "%",
            "",
        ),
    ]

    fleurs_80 = round(number = 100.0 * (1.0 - tables["fleurs_mean"][FINAL_80_LABEL]["basic"]), ndigits = 1)
    fleurs_84 = round(number = 100.0 * (1.0 - tables["fleurs_mean"][OPD_84_LABEL]["basic"]), ndigits = 1)

    panel_b = [
        (
            "WorldSense (EN AV, Think)",
            mm_val(scores = mm_eval, key = "worldsense@think", model = REF_LABEL),
            mm_val(scores = mm_eval, key = "worldsense@think", model = FINAL_80_LABEL),
            mm_val(scores = mm_eval, key = "worldsense@think", model = OPD_84_LABEL),
            "0 EN AV",
        ),
        (
            "#75 AV ROUGE-L: CJK (In-Dom)",
            None,
            round(number = 100.0 * av180[FINAL_80_LABEL]["think"]["in_domain_cjk"]["p4"]["rouge_l"], ndigits = 1),
            round(number = 100.0 * av180[OPD_84_LABEL]["think"]["in_domain_cjk"]["p4"]["rouge_l"], ndigits = 1),
            "",
        ),
        (
            "#75 AV ROUGE-L: EN (0-Shot)",
            None,
            round(number = 100.0 * av180[FINAL_80_LABEL]["think"]["ood_en"]["p4"]["rouge_l"], ndigits = 1),
            round(number = 100.0 * av180[OPD_84_LABEL]["think"]["ood_en"]["p4"]["rouge_l"], ndigits = 1),
            "",
        ),
        (
            "#75 AV ROUGE-L: Other 14 (0-Shot)",
            None,
            round(number = 100.0 * av180[FINAL_80_LABEL]["think"]["ood_other"]["p4"]["rouge_l"], ndigits = 1),
            round(number = 100.0 * av180[OPD_84_LABEL]["think"]["ood_other"]["p4"]["rouge_l"], ndigits = 1),
            "",
        ),
        (
            "Speech-IFEval (Think)",
            mm_val(scores = mm_extra, key = "speech_ifeval@think", model = REF_LABEL),
            mm_val(scores = mm_extra, key = "speech_ifeval@think", model = FINAL_80_LABEL),
            mm_val(scores = mm_extra, key = "speech_ifeval@think", model = OPD_84_LABEL),
            "Casc 96.2%",
        ),
        (
            "Speech-IFEval (NoThink)",
            mm_val(scores = mm_extra, key = "speech_ifeval@nothink", model = REF_LABEL),
            mm_val(scores = mm_extra, key = "speech_ifeval@nothink", model = FINAL_80_LABEL),
            mm_val(scores = mm_extra, key = "speech_ifeval@nothink", model = OPD_84_LABEL),
            "Casc 91.6%",
        ),
        (
            "Speech->ZH Target-Lang (Sys)",
            round(number = 100.0 * sysprompt["audio"][REF_LABEL]["system"]["values"]["translate_zh_target"], ndigits = 1),
            round(number = 100.0 * sysprompt["audio"][FINAL_80_LABEL]["system"]["values"]["translate_zh_target"], ndigits = 1),
            round(number = 100.0 * sysprompt["audio"][OPD_84_LABEL]["system"]["values"]["translate_zh_target"], ndigits = 1),
            "",
        ),
        (
            "18-Lang FLEURS Acc (100-WER)",
            None,
            fleurs_80,
            fleurs_84,
            "0% CPT, EN 93.1%",
        ),
    ]
    return {"panel_a": panel_a, "panel_b": panel_b}


def plot_t84_benchmarks(t84_dir: Path, out_path: Path) -> None:
    data = collect_t84_benchmark_data(t84_dir = t84_dir)
    figure, (ax_a, ax_b) = plt.subplots(
        nrows = 1,
        ncols = 2,
        figsize = (18.0, 7.6),
        facecolor = SURFACE,
        gridspec_kw = {"width_ratios": [1.0, 1.05], "wspace": 0.48},
    )

    # Panel (a)
    rows_a = data["panel_a"]
    pos_a = list(range(len(rows_a)))[::-1]
    h_a = 0.25
    for pos, (label, v_ref, v_80, v_84, unit, extra) in zip(pos_a, rows_a):
        ax_a.barh(
            y = pos + h_a,
            width = v_ref,
            height = h_a,
            color = REF_COLOR,
            edgecolor = SURFACE,
            linewidth = 0.8,
            label = "Backbone / #80 Start (ref)" if pos == pos_a[0] else None,
        )
        ax_a.barh(
            y = pos,
            width = v_80,
            height = h_a,
            color = COLOR_80,
            edgecolor = SURFACE,
            linewidth = 0.8,
            label = "#80 Final (317k Audio CPT)" if pos == pos_a[0] else None,
        )
        ax_a.barh(
            y = pos - h_a,
            width = v_84,
            height = h_a,
            color = COLOR_84,
            edgecolor = SURFACE,
            linewidth = 0.8,
            label = "#84 Step 800 (800-step OPD + DPO)" if pos == pos_a[0] else None,
        )
        delta = v_84 - v_80
        unit_pp = " pp" if unit == "%" else ""
        note_tail = f", {extra}" if extra else ""
        ax_a.text(
            x = v_ref + 1.0,
            y = pos + h_a,
            s = f"{v_ref:.1f}{unit}",
            va = "center",
            ha = "left",
            fontsize = 7.8,
            color = TEXT_SECONDARY,
        )
        ax_a.text(
            x = v_80 + 1.0,
            y = pos,
            s = f"{v_80:.1f}{unit}",
            va = "center",
            ha = "left",
            fontsize = 7.8,
            color = COLOR_80,
        )
        ax_a.text(
            x = v_84 + 1.0,
            y = pos - h_a,
            s = f"{v_84:.1f}{unit} ({delta:+.1f}{unit_pp}{note_tail})",
            va = "center",
            ha = "left",
            fontsize = 8.0,
            fontweight = "bold",
            color = COLOR_84,
        )
    ax_a.set_yticks(ticks = pos_a, labels = [row[0] for row in rows_a])
    ax_a.set_ylim(bottom = -0.65, top = len(rows_a) - 0.35)
    style_barh_axis(
        axis = ax_a,
        xlabel = "Score (% / OCRBench points)",
        title = "(a) Shared-Input OPD (x_T = x_S): Vision, Video & Text Recovery",
        xlim = (0, 124),
    )

    # Panel (b)
    rows_b = data["panel_b"]
    pos_b = list(range(len(rows_b)))[::-1]
    h_b = 0.25
    for pos, (label, v_ref, v_80, v_84, note) in zip(pos_b, rows_b):
        if v_ref is not None:
            ax_b.barh(
                y = pos + h_b,
                width = v_ref,
                height = h_b,
                color = REF_COLOR,
                edgecolor = SURFACE,
                linewidth = 0.8,
            )
            ax_b.text(
                x = v_ref + 1.0,
                y = pos + h_b,
                s = f"{v_ref:.1f}%",
                va = "center",
                ha = "left",
                fontsize = 7.8,
                color = TEXT_SECONDARY,
            )
        else:
            ax_b.text(
                x = 1.2,
                y = pos + h_b,
                s = "n/a (not evaluated / no CPT)",
                va = "center",
                ha = "left",
                fontsize = 7.4,
                style = "italic",
                color = TEXT_SECONDARY,
            )
        ax_b.barh(
            y = pos,
            width = v_80,
            height = h_b,
            color = COLOR_80,
            edgecolor = SURFACE,
            linewidth = 0.8,
        )
        ax_b.barh(
            y = pos - h_b,
            width = v_84,
            height = h_b,
            color = COLOR_84,
            edgecolor = SURFACE,
            linewidth = 0.8,
        )
        delta = v_84 - v_80
        tail = f", {note}" if note else ""
        ax_b.text(
            x = v_80 + 1.0,
            y = pos,
            s = f"{v_80:.1f}%",
            va = "center",
            ha = "left",
            fontsize = 7.8,
            color = COLOR_80,
        )
        ax_b.text(
            x = v_84 + 1.0,
            y = pos - h_b,
            s = f"{v_84:.1f}% ({delta:+.1f} pp{tail})",
            va = "center",
            ha = "left",
            fontsize = 8.0,
            fontweight = "bold",
            color = COLOR_84 if delta >= 0 else TEXT_PRIMARY,
        )
    ax_b.axhline(
        y = 3.5,
        color = GRID,
        linestyle = "--",
        linewidth = 1.2,
    )
    ax_b.set_yticks(ticks = pos_b, labels = [row[0] for row in rows_b])
    ax_b.set_ylim(bottom = -0.65, top = len(rows_b) - 0.35)
    style_barh_axis(
        axis = ax_b,
        xlabel = "Score / Accuracy / Target-Language Rate (%)",
        title = "(b) 0-Shot Cross-Lingual AV Transfer (CJK AV Only!) & Speech",
        xlim = (0, 140),
    )

    handles, labels = ax_a.get_legend_handles_labels()
    figure.legend(
        handles = handles,
        labels = labels,
        loc = "upper left",
        bbox_to_anchor = (0.04, 0.985),
        ncol = 3,
        frameon = False,
        fontsize = 9.5,
        labelcolor = TEXT_PRIMARY,
    )
    figure.suptitle(
        t = "#84 800-Step Multimodal OPD + 3-Way DPO: General Recovery & Cross-Lingual Transfer",
        x = 0.04,
        y = 1.04,
        ha = "left",
        fontsize = 13.5,
        fontweight = "bold",
        color = TEXT_PRIMARY,
    )
    figure.text(
        x = 0.04,
        y = -0.02,
        s = "Note: AV training used ONLY zh/ja/ko clips (0 EN / 0 other AV). FLEURS 18-lang Acc = 100 - WER "
            "(13.1% -> 14.2% avg WER with 0% CPT anchor; EN WER improved 7.1% -> 6.9%).",
        ha = "left",
        fontsize = 8.2,
        color = TEXT_SECONDARY,
    )
    save_figure(figure = figure, out_path = out_path)


# ---------------------------------------------------------------- Figure 3: Loop Suppression


def collect_loop_data(t84_dir: Path) -> dict:
    rounds = []
    for idx in range(1, 9):
        summary = load_json(path = t84_dir / "work_rounds" / f"round_{idx:02d}" / "rollout" / "rollout_summary.json")
        rounds.append({
            "round": idx,
            "initial_loops": summary["rescued"] + summary["dropped"],
            "dropped": summary["dropped"],
            "rescued": summary["rescued"],
            "unseeded_rate": 100.0 * summary["unseeded_timeline"]["rate"],
        })

    def read_loop(root: Path, label: str, bench: str) -> dict:
        s = load_json(path = root / label / f"{bench}@think" / "summary.json")
        total = s.get("responses", s["n"])
        exact = s["loop_stopped_exact"]
        near = s["loop_stopped_near"]
        judge = s.get("loop_stopped_llm", 0)
        return {
            "total": total,
            "exact": exact,
            "near": near,
            "judge": judge,
            "stopped": s["loop_stopped"],
            "rate": 100.0 * s["loop_stopped"] / total,
        }

    mm_eval = t84_dir / "mm_eval"
    mm_extra = t84_dir / "mm_extra"
    benches = [
        ("Speech-IFEval (n=1533)", mm_extra, "speech_ifeval", False),
        ("WorldSense (n=3172)", mm_eval, "worldsense", False),
        ("OCRBench (n=1000)", mm_eval, "ocrbench", False),
        ("IFEval (n=541)", mm_extra, "ifeval", False),
        ("MMMU (n=900)", mm_eval, "mmmu", False),
        ("Video-MME (n=2700)", mm_eval, "videomme", False),
        ("MakeSense TS (Audio, n=608)", mm_extra, "makesense_ts", True),
    ]
    bench_rows = []
    for title, root, key, is_outlier in benches:
        bench_rows.append({
            "title": title,
            "m80": read_loop(root = root, label = FINAL_80_LABEL, bench = key),
            "m84": read_loop(root = root, label = OPD_84_LABEL, bench = key),
            "outlier": is_outlier,
        })
    return {"rounds": rounds, "benches": bench_rows}


def plot_loop_suppression(t84_dir: Path, out_path: Path) -> None:
    data = collect_loop_data(t84_dir = t84_dir)
    figure, (ax_a, ax_b) = plt.subplots(
        nrows = 1,
        ncols = 2,
        figsize = (17.5, 6.8),
        facecolor = SURFACE,
        gridspec_kw = {"width_ratios": [1.0, 1.25], "wspace": 0.38},
    )

    # Panel (a): 8-Mini-Round Rollout Trajectory
    rounds = data["rounds"]
    xs = [row["round"] for row in rounds]
    init_y = [row["initial_loops"] for row in rounds]
    drop_y = [row["dropped"] for row in rounds]
    ax_a.axvspan(
        xmin = 6.65,
        xmax = 8.35,
        color = "#efeae0",
        alpha = 0.65,
        zorder = 0,
    )
    ax_a.axvline(
        x = 6.65,
        color = TEXT_SECONDARY,
        linestyle = "--",
        linewidth = 1.1,
    )
    ax_a.plot(
        xs,
        init_y,
        color = COLOR_80,
        linewidth = 2.4,
        marker = "o",
        markersize = 6.5,
        label = "Initial Looping Prompts (/400)",
    )
    ax_a.plot(
        xs,
        drop_y,
        color = COLOR_84,
        linewidth = 2.4,
        marker = "s",
        markersize = 6.0,
        label = "Dropped Unrecoverable Loops (/400)",
    )
    for x_val, y_init, y_drop in zip(xs, init_y, drop_y):
        offset_init = -14 if x_val == 7 else 8
        ax_a.annotate(
            text = str(y_init),
            xy = (x_val, y_init),
            xytext = (0, offset_init),
            textcoords = "offset points",
            ha = "center",
            fontsize = 8.8,
            fontweight = "bold",
            color = COLOR_80,
        )
        offset_drop = -14 if x_val in (3, 6, 7) else 8
        ax_a.annotate(
            text = str(y_drop),
            xy = (x_val, y_drop),
            xytext = (0, offset_drop),
            textcoords = "offset points",
            ha = "center",
            fontsize = 8.8,
            fontweight = "bold",
            color = COLOR_84,
        )
    ax_a.annotate(
        text = "-35.4% (99 -> 64)\nacross seeded R1-R7",
        xy = (4.5, 77),
        xytext = (2.1, 106),
        fontsize = 8.5,
        color = COLOR_80,
        fontweight = "bold",
        arrowprops = {"arrowstyle": "->", "color": COLOR_80, "lw": 1.1},
    )
    ax_a.annotate(
        text = "-42.2% (45 -> 26)",
        xy = (6.92, 26.8),
        xytext = (4.80, 48.0),
        fontsize = 8.4,
        color = COLOR_84,
        fontweight = "bold",
        arrowprops = {"arrowstyle": "->", "color": COLOR_84, "lw": 1.1},
    )
    ax_a.text(
        x = 7.50,
        y = 109,
        s = "Unseeded Pool 5\n(Last 20%): 1. [ CoT\n0.0% (R7) -> 7.9% (R8)",
        ha = "center",
        va = "top",
        fontsize = 8.1,
        color = TEXT_PRIMARY,
        bbox = {"boxstyle": "round,pad=0.32", "facecolor": SURFACE, "edgecolor": GRID, "linewidth": 0.9},
    )
    ax_a.set_xticks(ticks = xs, labels = [f"R{r}\n({r * 100})" for r in xs])
    ax_a.set_xlim(left = 0.6, right = 8.4)
    ax_a.set_ylim(bottom = 8, top = 118)
    style_xy_axis(
        axis = ax_a,
        xlabel = "Online Mini-Round (Cumulative Optimizer Step)",
        ylabel = "Prompt Count (out of 400 / round)",
        title = "(a) 8-Mini-Round Online Rollout Trajectory (400 / Round)",
    )
    ax_a.legend(
        loc = "lower left",
        frameon = True,
        facecolor = SURFACE,
        edgecolor = GRID,
        fontsize = 8.5,
        labelcolor = TEXT_PRIMARY,
    )

    # Panel (b): Stacked Thinking-Mode Loop Rate Across Benchmarks
    rows = data["benches"]
    bar_h = 0.33
    y_centers = []
    y_labels = []
    # 留出第 6 与第 7 组之间的分隔空间
    for idx, row in enumerate(rows):
        base_y = (len(rows) - 1 - idx) * 1.15 - (0.35 if row["outlier"] else 0.0)
        y_centers.append(base_y)
        y_labels.append(row["title"])
        for sub_offset, tag, stats in (
            (+bar_h / 2 + 0.03, "#80", row["m80"]),
            (-bar_h / 2 - 0.03, "#84", row["m84"]),
        ):
            y_pos = base_y + sub_offset
            tot = stats["total"]
            pct_exact = 100.0 * stats["exact"] / tot
            pct_near = 100.0 * stats["near"] / tot
            pct_judge = 100.0 * stats["judge"] / tot
            is_first = idx == 0 and tag == "#80"
            ax_b.barh(
                y = y_pos,
                width = pct_exact,
                height = bar_h,
                color = COLOR_84,
                edgecolor = SURFACE,
                linewidth = 0.7,
                label = "Exact 16-gram" if is_first else None,
            )
            ax_b.barh(
                y = y_pos,
                left = pct_exact,
                width = pct_near,
                height = bar_h,
                color = COLOR_AMBER,
                edgecolor = SURFACE,
                linewidth = 0.7,
                label = "Near 4-gram" if is_first else None,
            )
            ax_b.barh(
                y = y_pos,
                left = pct_exact + pct_near,
                width = pct_judge,
                height = bar_h,
                color = COLOR_PURPLE,
                edgecolor = SURFACE,
                linewidth = 0.7,
                label = "External 32k+ Judge" if is_first else None,
            )
            total_pct = stats["rate"]
            if tag == "#84" and not row["outlier"]:
                rel = (row["m84"]["rate"] - row["m80"]["rate"]) / row["m80"]["rate"] * 100.0
                detail = f"{tag}: {total_pct:.2f}% [{stats['stopped']}] ({rel:+.0f}%)"
                txt_color = COLOR_84
                weight = "bold"
            elif tag == "#84" and row["outlier"]:
                detail = f"{tag}: {total_pct:.2f}% [{stats['stopped']}]"
                txt_color = COLOR_RED
                weight = "bold"
            else:
                detail = f"{tag}: {total_pct:.2f}% [{stats['stopped']}]"
                txt_color = TEXT_SECONDARY
                weight = "normal"
            ax_b.text(
                x = total_pct + 0.55,
                y = y_pos,
                s = detail,
                va = "center",
                ha = "left",
                fontsize = 7.9,
                fontweight = weight,
                color = txt_color,
            )

    sep_y = (y_centers[-2] + y_centers[-1]) / 2
    ax_b.axhline(
        y = sep_y,
        color = COLOR_RED,
        linestyle = "--",
        linewidth = 1.1,
        alpha = 0.7,
    )
    ax_b.text(
        x = 13.0,
        y = y_centers[-1] + 0.36,
        s = "Outlier: Privileged-teacher logit leak + no <X.X s> audio tags\n-> see Mechanism Fig. (Fig. 4)",
        va = "bottom",
        ha = "left",
        fontsize = 8.0,
        fontweight = "bold",
        color = COLOR_RED,
        bbox = {"boxstyle": "round,pad=0.30", "facecolor": "#fdf2f2", "edgecolor": COLOR_RED, "linewidth": 0.8},
    )
    ax_b.set_yticks(ticks = y_centers, labels = y_labels)
    ax_b.set_ylim(bottom = y_centers[-1] - 0.65, top = y_centers[0] + 0.65)
    style_barh_axis(
        axis = ax_b,
        xlabel = "Thinking-Mode Loop Rate (%, stacked by detector)",
        title = "(b) Thinking Loop Rate Across Benchmarks (#80 Final vs #84 Step 800)",
        xlim = (0, 44.5),
    )
    ax_b.legend(
        loc = "upper right",
        frameon = True,
        facecolor = SURFACE,
        edgecolor = GRID,
        fontsize = 8.4,
        labelcolor = TEXT_PRIMARY,
    )

    figure.suptitle(
        t = "#84 3-Way Anti-Repetition DPO: Online Rollout Decay & Benchmark Loop Suppression",
        x = 0.04,
        y = 1.01,
        ha = "left",
        fontsize = 13.5,
        fontweight = "bold",
        color = TEXT_PRIMARY,
    )
    figure.text(
        x = 0.04,
        y = -0.02,
        s = "Source: round_01..08/rollout_summary.json & mm_eval / mm_extra @think summaries (max_tokens = 81,920). "
            "Brackets [n] show stopped loop counts.",
        ha = "left",
        fontsize = 8.2,
        color = TEXT_SECONDARY,
    )
    save_figure(figure = figure, out_path = out_path)


# ---------------------------------------------------------------- Figure 4: Mechanism


def collect_mechanism_data(t84_dir: Path) -> dict:
    mm_extra = load_json(path = t84_dir / "mm_extra" / "summary.json")["scores"]
    pat_search = re.compile(r"\[\s*\d+\.\d+\s*,\s*\d+\.\d+\s*\)")

    def think_stats(label: str) -> dict:
        pred_path = t84_dir / "mm_extra" / label / "makesense_ts@think" / "predictions.jsonl"
        summ = load_json(path = t84_dir / "mm_extra" / label / "makesense_ts@think" / "summary.json")
        rows = load_jsonl(path = pred_path)
        n = len(rows)
        search_hits = sum(1 for row in rows if pat_search.search(row.get("response", "")))
        lengths = sorted(row.get("new_tokens", 0) for row in rows)
        return {
            "n": n,
            "search_hits": search_hits,
            "search_rate": round(number = 100.0 * search_hits / n, ndigits = 1),
            "loop_count": summ["loop_stopped"],
            "loop_rate": round(number = 100.0 * summ["loop_stopped"] / n, ndigits = 2),
            "median_tok": lengths[len(lengths) // 2],
        }

    s80 = think_stats(label = FINAL_80_LABEL)
    s84 = think_stats(label = OPD_84_LABEL)
    return {
        "metrics": [
            (
                "NoThink\nHit Rate",
                round(number = float(mm_extra["makesense_ts@nothink"][FINAL_80_LABEL]), ndigits = 2),
                round(number = float(mm_extra["makesense_ts@nothink"][OPD_84_LABEL]), ndigits = 2),
                "gain",
                "",
            ),
            (
                "Think\nHit Rate",
                round(number = float(mm_extra["makesense_ts@think"][FINAL_80_LABEL]), ndigits = 2),
                round(number = float(mm_extra["makesense_ts@think"][OPD_84_LABEL]), ndigits = 2),
                "collapse",
                "",
            ),
            (
                "Explicit [X.X, Y.Y)\nSearch in <think>",
                s80["search_rate"],
                s84["search_rate"],
                "leak",
                f"({s84['search_hits']}/{s84['n']})",
            ),
            (
                "Thinking\nLoop Rate",
                s80["loop_rate"],
                s84["loop_rate"],
                "loop",
                f"({s84['loop_count']}/{s84['n']})",
            ),
        ],
        "s80": s80,
        "s84": s84,
    }


def draw_box(
    axis,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    facecolor: str,
    edgecolor: str,
    title_color: str = TEXT_PRIMARY,
) -> None:
    patch = FancyBboxPatch(
        xy = (x, y),
        width = w,
        height = h,
        boxstyle = "round,pad=0.12,rounding_size=0.16",
        facecolor = facecolor,
        edgecolor = edgecolor,
        linewidth = 1.4,
    )
    axis.add_patch(p = patch)
    axis.text(
        x = x + 0.18,
        y = y + h - 0.24,
        s = title,
        va = "top",
        ha = "left",
        fontsize = 8.9,
        fontweight = "bold",
        color = title_color,
    )
    axis.text(
        x = x + 0.18,
        y = y + h - 0.62,
        s = body,
        va = "top",
        ha = "left",
        fontsize = 8.0,
        color = TEXT_PRIMARY,
        linespacing = 1.32,
    )


def plot_privileged_mechanism(t84_dir: Path, out_path: Path) -> None:
    data = collect_mechanism_data(t84_dir = t84_dir)
    figure, (ax_a, ax_b) = plt.subplots(
        nrows = 1,
        ncols = 2,
        figsize = (18.2, 6.8),
        facecolor = SURFACE,
        gridspec_kw = {"width_ratios": [0.92, 1.28], "wspace": 0.18},
    )

    # Panel (a): MakeSense Pure-Audio Collapse
    metrics = data["metrics"]
    xs = list(range(len(metrics)))
    width = 0.31
    gap = 0.04
    for idx, (label, v80, v84, kind, suffix) in enumerate(metrics):
        x80 = idx - width / 2 - gap / 2
        x84 = idx + width / 2 + gap / 2
        ax_a.bar(
            x = x80,
            height = v80,
            width = width,
            color = COLOR_80,
            edgecolor = SURFACE,
            linewidth = 1.0,
            label = "#80 Final (317k CPT)" if idx == 0 else None,
        )
        bar84_color = COLOR_GREEN if kind == "gain" else COLOR_RED
        ax_a.bar(
            x = x84,
            height = v84,
            width = width,
            color = bar84_color,
            edgecolor = SURFACE,
            linewidth = 1.0,
            label = "#84 Step 800 (gain)" if idx == 0 else ("#84 Step 800 (collapse / leak)" if idx == 1 else None),
        )
        t80 = f"{v80:.2f}%" if idx < 2 else ("0.0%\n(0/608)" if idx == 2 else f"{v80:.2f}%\n(24/608)")
        ax_a.text(
            x = x80 - (0.04 if idx == 3 else 0.0),
            y = v80 + 1.1,
            s = t80,
            ha = "center",
            va = "bottom",
            fontsize = 7.9,
            color = COLOR_80,
            fontweight = "bold",
        )
        t84 = f"{v84:.2f}%" if idx < 2 else f"{v84:.1f}%\n{suffix}" if idx == 2 else f"{v84:.2f}%\n{suffix}"
        ax_a.text(
            x = x84,
            y = v84 + 1.1,
            s = t84,
            ha = "center",
            va = "bottom",
            fontsize = 7.9,
            color = bar84_color,
            fontweight = "bold",
        )
    ax_a.set_xticks(ticks = xs, labels = [m[0] for m in metrics])
    ax_a.set_ylim(bottom = 0, top = 66)
    style_xy_axis(
        axis = ax_a,
        xlabel = "MakeSense Timestamp Benchmark (Pure Audio, n = 608)",
        ylabel = "Percentage (%)",
        title = "(a) Why MakeSense Pure-Audio Thinking Collapsed",
    )
    ax_a.legend(
        loc = "upper left",
        frameon = True,
        facecolor = SURFACE,
        edgecolor = GRID,
        fontsize = 8.6,
        labelcolor = TEXT_PRIMARY,
    )
    ax_a.text(
        x = 0.03,
        y = 0.70,
        s = (
            f"Median <think> length: {data['s80']['median_tok']:,} -> {data['s84']['median_tok']:,} tok\n"
            "Student imitates teacher's [t0, t1) search\n"
            "without acoustic second tags -> 8.3x loops."
        ),
        transform = ax_a.transAxes,
        va = "top",
        ha = "left",
        fontsize = 8.1,
        color = TEXT_PRIMARY,
        bbox = {"boxstyle": "round,pad=0.35", "facecolor": "#fdf2f2", "edgecolor": COLOR_RED, "linewidth": 0.9},
    )

    # Panel (b): Flow Diagram (Root-Cause & Confirmed Next-Step Architecture)
    ax_b.set_facecolor(color = SURFACE)
    ax_b.set_xlim(left = 0.0, right = 10.0)
    ax_b.set_ylim(bottom = 0.0, top = 10.0)
    ax_b.axis("off")
    ax_b.set_title(
        label = "(b) Root-Cause Diagnosis & Confirmed Next-Step Architecture (#87 -> #88 -> #85)",
        loc = "left",
        color = TEXT_PRIMARY,
        fontsize = 11,
        fontweight = "bold",
        pad = 10,
    )

    # Top container: #84 Flaw
    flaw_bg = FancyBboxPatch(
        xy = (0.15, 6.25),
        width = 9.70,
        height = 3.35,
        boxstyle = "round,pad=0.10,rounding_size=0.18",
        facecolor = "#fdf5f5",
        edgecolor = COLOR_RED,
        linewidth = 1.2,
        linestyle = "--",
    )
    ax_b.add_patch(p = flaw_bg)
    ax_b.text(
        x = 0.35,
        y = 9.38,
        s = "FLAW IN #84 ON AUDIO / AV  (Privileged Teacher Input Mismatch: x_S != x_T)",
        va = "top",
        ha = "left",
        fontsize = 9.0,
        fontweight = "bold",
        color = COLOR_RED,
    )
    draw_box(
        axis = ax_b,
        x = 0.38,
        y = 6.55,
        w = 2.65,
        h = 2.25,
        title = "1. Student Rollout (x_S)",
        body = "Raw audio tokens only;\nNO <X.X seconds> tags.\nCannot anchor timestamps.",
        facecolor = SURFACE,
        edgecolor = COLOR_80,
        title_color = COLOR_80,
    )
    draw_box(
        axis = ax_b,
        x = 3.55,
        y = 6.55,
        w = 2.95,
        h = 2.25,
        title = "2. Privileged Teacher (x_T)",
        body = "Scores logits while seeing\ntext [t0, t1) cheat-sheet.\nAssigns high P to lookup.",
        facecolor = SURFACE,
        edgecolor = COLOR_AMBER,
        title_color = "#a16207",
    )
    draw_box(
        axis = ax_b,
        x = 7.02,
        y = 6.55,
        w = 2.60,
        h = 2.25,
        title = "3. Reverse KL Leak",
        body = "Leaks [X.X, Y.Y) search\ninto student <think>.\nLoops: 3.95% -> 32.73%.",
        facecolor = SURFACE,
        edgecolor = COLOR_RED,
        title_color = COLOR_RED,
    )
    for x0, x1 in ((3.08, 3.50), (6.55, 6.97)):
        ax_b.add_patch(p = FancyArrowPatch(
            posA = (x0, 7.68),
            posB = (x1, 7.68),
            arrowstyle = "->,head_width=4,head_length=5",
            color = COLOR_RED,
            linewidth = 1.6,
        ))

    # Bottom container: Confirmed Solution
    sol_bg = FancyBboxPatch(
        xy = (0.15, 0.25),
        width = 9.70,
        height = 5.55,
        boxstyle = "round,pad=0.10,rounding_size=0.18",
        facecolor = "#f3f8f6",
        edgecolor = COLOR_GREEN,
        linewidth = 1.3,
    )
    ax_b.add_patch(p = sol_bg)
    ax_b.text(
        x = 0.35,
        y = 5.58,
        s = "CONFIRMED ARCHITECTURE (#87 -> #88 -> #85):  1.0s Acoustic Anchors + Split Training",
        va = "top",
        ha = "left",
        fontsize = 9.0,
        fontweight = "bold",
        color = "#0f6e4c",
    )
    draw_box(
        axis = ax_b,
        x = 0.38,
        y = 3.72,
        w = 9.24,
        h = 1.42,
        title = "(1) Processor (#87): Unified 1.0s Acoustic Time Anchors (Fixed 13 Audio Tokens / sec)",
        body = "Insert <k.0 seconds> every 1.0s (13 audio tokens, ~0.08s/token via 1D RoPE); AV keeps video tags and fills >1.0s gaps.",
        facecolor = SURFACE,
        edgecolor = COLOR_GREEN,
        title_color = "#0f6e4c",
    )
    draw_box(
        axis = ax_b,
        x = 0.38,
        y = 2.08,
        w = 9.24,
        h = 1.42,
        title = "(2) New Audio / AV Skills (#88, #85): Decoupled Teacher Self-Replay -> Hard-Token CE",
        body = "Teacher Self-Replay -> Filter Text-Leaks -> Hard-Token CE Loss (zero privileged cheat-sheet logit leak into <think>).",
        facecolor = SURFACE,
        edgecolor = COLOR_84,
        title_color = COLOR_84,
    )
    draw_box(
        axis = ax_b,
        x = 0.38,
        y = 0.44,
        w = 9.24,
        h = 1.42,
        title = "(3) Native Text / STEM / Vision / Video / Agent (#85): True On-Policy Shared-Input OPD",
        body = "Shared-Input OPD (x_T = x_S, rkl32 + tail) + 3-Way Anti-Repetition DPO (preserves & recovers native reasoning).",
        facecolor = SURFACE,
        edgecolor = COLOR_PURPLE,
        title_color = COLOR_PURPLE,
    )

    figure.suptitle(
        t = "#84 Root-Cause Diagnosis: Privileged Teacher Logit Leak & Next-Step Solution (#87 -> #88 -> #85)",
        x = 0.04,
        y = 1.01,
        ha = "left",
        fontsize = 13.5,
        fontweight = "bold",
        color = TEXT_PRIMARY,
    )
    figure.text(
        x = 0.04,
        y = -0.02,
        s = "Source: mm_extra/makesense_ts@{nothink,think} (n = 608) & #84/#87/#88/#85 architecture spec. "
            "With x_T = x_S on native modalities, OPD recovered or surpassed raw 2B without repetition spikes.",
        ha = "left",
        fontsize = 8.2,
        color = TEXT_SECONDARY,
    )
    save_figure(figure = figure, out_path = out_path)


def parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description = __doc__.split(sep = "\n")[0])
    parser.add_argument(
        "--t86-dir",
        default = Path("/home/luoxiao/workspace/qwen3.5-asr-work/data/T86_400"),
        type = Path,
        help = "#86 数据与评测目录（data/T86_400）",
    )
    parser.add_argument(
        "--t84-dir",
        default = Path("/mnt/virtualDisk/data/T84"),
        type = Path,
        help = "#84 训练与评测根目录（data/T84）",
    )
    parser.add_argument(
        "--out-dir",
        default = Path("results/figures"),
        type = Path,
        help = "输出 PNG 目录",
    )
    return parser.parse_args(args = argv)


def main(argv: list | None = None) -> None:
    args = parse_args(argv = argv)
    plot_t86_figure(
        t86_dir = args.t86_dir,
        out_path = args.out_dir / "v2-t86-timestamp-granularity.png",
    )
    plot_t84_benchmarks(
        t84_dir = args.t84_dir,
        out_path = args.out_dir / "v2-t84-opd-benchmarks.png",
    )
    plot_loop_suppression(
        t84_dir = args.t84_dir,
        out_path = args.out_dir / "v2-t84-loop-suppression.png",
    )
    plot_privileged_mechanism(
        t84_dir = args.t84_dir,
        out_path = args.out_dir / "v2-t84-privileged-leak-mechanism.png",
    )


if __name__ == "__main__":
    main()
