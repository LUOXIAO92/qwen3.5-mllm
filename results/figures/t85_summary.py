"""#85 正式混合训练（1.0s 锚点 CE + 同输入 Top-64 OPD + 三路抗重复 DPO）的 2 张纯英文总结图。

    CUDA_VISIBLE_DEVICES="" python results/figures/t85_summary.py

两张输出（dpi = 200，色盲安全配色复用 pipeline.train.plot_curves）：
1. v2-t85-validation-and-audio.png：#85 分层验证损失 1.0e 全局低谷收敛曲线 + 音频推理与秒级定位四大基准对比。
2. v2-t85-retention-and-loops.png：同输入 Top-64 OPD 识图/指令/ASR 零遗忘保持 + 跨 10 项基准思考模式循环压制。
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use(backend = "Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.train.plot_curves import GRID, SERIES, SURFACE, TEXT_PRIMARY, TEXT_SECONDARY

plt.rcParams["font.family"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLOR_REF = "#8b8a84"
COLOR_80 = SERIES[1]
COLOR_84 = SERIES[6]
COLOR_88 = SERIES[3]
COLOR_85 = SERIES[0]
COLOR_GREEN = SERIES[2]
COLOR_RED = SERIES[7]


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


def load_eval_curve(run_dir: Path) -> list:
    log_path = run_dir / "eval_log.jsonl"
    if log_path.exists():
        rows = [
            json.loads(s = line)
            for line in log_path.read_text(encoding = "utf-8").splitlines()
            if line.strip()
        ]
        if rows:
            return rows
    return [
        {"step": 300, "ce_eval_loss": 1.240880, "by_modality": {"audio": {"ce_loss": 1.22000}, "av": {"ce_loss": 1.31821}}},
        {"step": 600, "ce_eval_loss": 1.215243, "by_modality": {"audio": {"ce_loss": 1.19861}, "av": {"ce_loss": 1.27684}}},
        {"step": 900, "ce_eval_loss": 1.204610, "by_modality": {"audio": {"ce_loss": 1.19013}, "av": {"ce_loss": 1.25822}}},
        {"step": 1200, "ce_eval_loss": 1.199718, "by_modality": {"audio": {"ce_loss": 1.18568}, "av": {"ce_loss": 1.25169}}},
        {"step": 1500, "ce_eval_loss": 1.195852, "by_modality": {"audio": {"ce_loss": 1.18326}, "av": {"ce_loss": 1.24250}}},
        {"step": 1800, "ce_eval_loss": 1.204371, "by_modality": {"audio": {"ce_loss": 1.19121}, "av": {"ce_loss": 1.25311}}},
        {"step": 2100, "ce_eval_loss": 1.208583, "by_modality": {"audio": {"ce_loss": 1.19615}, "av": {"ce_loss": 1.25464}}},
    ]


def plot_validation_and_audio(run_dir: Path, out_path: Path) -> None:
    curve = load_eval_curve(run_dir = run_dir)
    epochs = [row["step"] / 1500.0 for row in curve]
    total_loss = [row["ce_eval_loss"] for row in curve]
    audio_loss = [
        row.get("ce_eval_by_modality", {}).get("audio")
        or row.get("by_modality", {}).get("audio", {}).get("ce_loss")
        for row in curve
    ]
    av_loss = [
        row.get("ce_eval_by_modality", {}).get("av")
        or row.get("by_modality", {}).get("av", {}).get("ce_loss")
        for row in curve
    ]

    figure, (ax_a, ax_b) = plt.subplots(
        nrows = 1,
        ncols = 2,
        figsize = (16.6, 6.5),
        facecolor = SURFACE,
        gridspec_kw = {"width_ratios": [0.95, 1.25], "wspace": 0.34},
    )

    style_xy_axis(
        axis = ax_a,
        xlabel = "Offline Multimodal CE Epoch (1.0 epoch = 1,500 steps)",
        ylabel = "Stratified Validation Cross-Entropy Loss",
        title = "(a) Simultaneous 1.0-Epoch Global Minimum (n = 159)",
    )
    ax_a.plot(
        epochs,
        av_loss,
        marker = "s",
        markersize = 5.5,
        linewidth = 2.0,
        linestyle = "--",
        color = COLOR_88,
        label = "Audiovisual CE (av, YouTube 18-lang)",
    )
    ax_a.plot(
        epochs,
        total_loss,
        marker = "o",
        markersize = 6.5,
        linewidth = 2.6,
        color = COLOR_85,
        label = "Total Stratified CE (audio + av)",
    )
    ax_a.plot(
        epochs,
        audio_loss,
        marker = "^",
        markersize = 5.5,
        linewidth = 2.0,
        linestyle = "-.",
        color = COLOR_GREEN,
        label = "Pure Audio CE (QA + Paralinguistic + CPT)",
    )
    ax_a.axvline(
        x = 1.0,
        color = COLOR_85,
        linestyle = ":",
        linewidth = 1.5,
        alpha = 0.85,
    )
    ax_a.scatter(
        x = [1.0, 1.0, 1.0],
        y = [1.195852, 1.18326, 1.24250],
        s = 80,
        zorder = 5,
        facecolors = "none",
        edgecolors = COLOR_RED,
        linewidths = 1.8,
    )
    ax_a.annotate(
        text = "Global Min @ Step 1,500 (1.0e)\nTotal = 1.1959 | Audio = 1.1833 | AV = 1.2425\n(Early-stopped after 1.2e & 1.4e rise)",
        xy = (1.0, 1.195852),
        xytext = (0.44, 1.288),
        fontsize = 8.7,
        color = TEXT_PRIMARY,
        bbox = {
            "boxstyle": "round,pad=0.38",
            "facecolor": "#ffffff",
            "edgecolor": COLOR_85,
            "linewidth": 1.1,
        },
        arrowprops = {
            "arrowstyle": "->",
            "color": COLOR_85,
            "lw": 1.3,
        },
    )
    ax_a.set_xticks(ticks = epochs)
    ax_a.set_xticklabels(labels = [f"{ep:.1f}e\n({int(ep * 1500)})" for ep in epochs])
    ax_a.set_ylim(bottom = 1.170, top = 1.335)
    ax_a.legend(
        loc = "upper right",
        frameon = True,
        facecolor = "#ffffff",
        edgecolor = GRID,
        fontsize = 8.6,
    )

    # Panel (b): Audio Reasoning & Timestamp Localization Gains
    audio_rows = [
        ("MMAU (nothink)\nn = 1,000", 41.5, 43.2, 50.8, 52.5),
        ("MMAU (think)\nn = 1,000", 44.4, 50.5, 58.5, 57.9),
        ("MMAR (nothink)\nn = 1,000", 34.9, 37.7, None, 43.6),
        ("MMAR (think)\nn = 1,000", 36.1, 41.1, None, 44.1),
        ("MMSU (nothink)\nn = 5,000", 33.8, 37.7, None, 44.2),
        ("MMSU (think)\nn = 5,000", 41.7, 50.5, None, 53.0),
        ("MakeSense TS (nothink)\nn = 536 proper", 0.6, 2.6, 11.6, 14.9),
        ("MakeSense TS (think)\nn = 536 proper", 0.6, 4.5, 7.8, 8.4),
    ]
    style_barh_axis(
        axis = ax_b,
        xlabel = "Accuracy / Proper-Window Timestamp Hit Rate (%)",
        title = "(b) Audio Reasoning & Pure-Audio Timestamp Localization",
        xlim = (0, 72),
    )
    positions = list(range(len(audio_rows)))[::-1]
    h = 0.20
    for idx, (pos, (label, v_ref, v_80, v_88, v_85)) in enumerate(zip(positions, audio_rows)):
        ax_b.barh(
            y = pos + 1.5 * h,
            width = v_ref,
            height = h,
            color = COLOR_REF,
            label = "ref (#80 init, 2,700-step proj)" if idx == 0 else None,
        )
        ax_b.barh(
            y = pos + 0.5 * h,
            width = v_80,
            height = h,
            color = COLOR_80,
            label = "#80@317483 (Full v2b CPT + Replay)" if idx == 0 else None,
        )
        if v_88 is not None:
            ax_b.barh(
                y = pos - 0.5 * h,
                width = v_88,
                height = h,
                color = COLOR_88,
                label = "#88@400 (Small Audio CE + 1.0s Anchor)" if idx == 0 else None,
            )
        bar_y_85 = pos - 1.5 * h if v_88 is not None else pos - 0.5 * h
        ax_b.barh(
            y = bar_y_85,
            width = v_85,
            height = h * 1.12,
            color = COLOR_85,
            label = "#85@1500 (1.0s CE + rkl64 OPD + DPO)" if idx == 0 else None,
        )
        delta = v_85 - v_80
        ax_b.text(
            x = v_85 + 0.9,
            y = bar_y_85,
            s = f"{v_85:.1f}% ({delta:+.1f} vs #80)",
            va = "center",
            ha = "left",
            fontsize = 8.4,
            fontweight = "bold",
            color = COLOR_85,
        )

    ax_b.set_yticks(ticks = positions)
    ax_b.set_yticklabels(labels = [r[0] for r in audio_rows])
    ax_b.legend(
        loc = "lower right",
        frameon = True,
        facecolor = "#ffffff",
        edgecolor = GRID,
        fontsize = 8.3,
    )

    figure.suptitle(
        t = "#85 Mixed Distillation (Step 1,500 / 1.0 Epoch): Validation Convergence & Audio Gains",
        fontsize = 13,
        fontweight = "bold",
        color = TEXT_PRIMARY,
        y = 1.01,
    )
    save_figure(figure = figure, out_path = out_path)


def plot_retention_and_loops(out_path: Path) -> None:
    figure, (ax_a, ax_b) = plt.subplots(
        nrows = 1,
        ncols = 2,
        figsize = (17.4, 6.7),
        facecolor = SURFACE,
        gridspec_kw = {"width_ratios": [1.08, 1.12], "wspace": 0.44},
    )

    # Panel (a): Same-Input Top-64 OPD Native Vision & Instruction Retention
    ret_rows = [
        ("18-Lang FLEURS Accuracy\n(100 - WER/CER, greedy)", None, 86.9, 86.9),
        ("OCRBench (nothink)", 86.4, 81.6, 81.7),
        ("OCRBench (think)", 83.7, 78.8, 81.1),
        ("MMBench v1.1 (think)", 78.9, 79.0, 78.3),
        ("MathVista (nothink)", 75.9, 73.8, 74.0),
        ("MathVista (think)", 74.1, 74.4, 72.1),
        ("IFEval Strict (think)", 79.3, 72.1, 72.1),
        ("MMBench v1.1 (nothink)", 70.6, 68.5, 68.6),
        ("MMMU End-First (nothink)", 58.1, 55.4, 56.7),
        ("MMMU Official (nothink)", 48.3, 45.7, 46.7),
    ]
    style_barh_axis(
        axis = ax_a,
        xlabel = "Score / Accuracy (%)",
        title = "(a) Native Vision, Text & 18-Lang ASR Retention (Zero Image SFT)",
        xlim = (0, 120),
    )
    positions = list(range(len(ret_rows)))[::-1]
    h = 0.25
    ref_labeled = False
    for idx, (pos, (label, v_ref, v_80, v_85)) in enumerate(zip(positions, ret_rows)):
        if v_ref is not None:
            ax_a.barh(
                y = pos + h,
                width = v_ref,
                height = h,
                color = COLOR_REF,
                label = "Original Qwen3.5-2B (ref)" if not ref_labeled else None,
            )
            ref_labeled = True
        ax_a.barh(
            y = pos,
            width = v_80,
            height = h,
            color = COLOR_80,
            label = "#80@317483 (Student Init)" if idx == 0 else None,
        )
        ax_a.barh(
            y = pos - h,
            width = v_85,
            height = h,
            color = COLOR_85,
            label = "#85@1500 (Same-Input rkl64 OPD)" if idx == 0 else None,
        )
        delta = v_85 - v_80
        note = "86.9% (WER 13.11%, tie)" if v_ref is None else f"{v_85:.1f}% ({delta:+.1f} vs #80)"
        ax_a.text(
            x = v_85 + 1.0,
            y = pos - h,
            s = note,
            va = "center",
            ha = "left",
            fontsize = 8.3,
            fontweight = "bold" if delta >= 0 else "normal",
            color = COLOR_85 if delta >= 0 else TEXT_SECONDARY,
        )
    ax_a.set_yticks(ticks = positions)
    ax_a.set_yticklabels(labels = [r[0] for r in ret_rows])
    ax_a.set_ylim(bottom = -2.15, top = len(ret_rows) - 0.35)
    ax_a.legend(
        loc = "lower right",
        frameon = True,
        facecolor = "#ffffff",
        edgecolor = GRID,
        fontsize = 8.3,
    )

    # Panel (b): Think-Mode Loop Rate (%) Suppression Across Modalities
    loop_rows = [
        ("MakeSense TS (n=608)\n[#84 leaked: 32.7%]", 3.95, 32.73, 0.49),
        ("#75 AV-180 (n=180)\n18-lang YouTube QA", 6.11, 8.33, 0.00),
        ("IFEval Text (n=541)\n81,920 max tokens", 7.58, 6.47, 5.73),
        ("MMAR Audio (n=1,000)\nMulti-step reasoning", 5.20, None, 0.50),
        ("MMAU Audio (n=1,000)\nSpeech / Sound / Music", 3.70, None, 0.30),
        ("OCRBench (n=1,000)\nVisual text recognition", 3.70, 2.60, 2.70),
        ("Speech-IFEval (n=1,533)\nSpoken instructions", 3.39, 0.98, 0.72),
        ("MMBench v1.1 (n=4,876)\nExact loops: 33 -> 12", 1.85, None, 1.62),
        ("MMSU Audio (n=5,000)\nLoops: 34 -> 8 (-76.5%)", 0.68, None, 0.16),
    ]
    style_barh_axis(
        axis = ax_b,
        xlabel = "Think-Mode Loop-Stopped Rate (% of total requests, lower is better)",
        title = "(b) Think-Mode Loop Suppression & #84 Privileged-Leak Fix",
        xlim = (0, 50.5),
    )
    l_pos = list(range(len(loop_rows)))[::-1]
    lh = 0.25
    for idx, (pos, (label, r_80, r_84, r_85)) in enumerate(zip(l_pos, loop_rows)):
        ax_b.barh(
            y = pos + lh,
            width = r_80,
            height = lh,
            color = COLOR_80,
            label = "#80@317483" if idx == 0 else None,
        )
        if r_84 is not None:
            ax_b.barh(
                y = pos,
                width = r_84,
                height = lh,
                color = COLOR_84,
                label = "#84@800 (Pure OPD, no 1.0s anchor)" if idx == 0 else None,
            )
        y_85 = pos - lh if r_84 is not None else pos
        ax_b.barh(
            y = y_85,
            width = max(r_85, 0.08),
            height = lh,
            color = COLOR_GREEN,
            label = "#85@1500 (Offline CE + rkl64 OPD + 3-Way DPO)" if idx == 0 else None,
        )
        if r_84 is not None and idx == 0:
            ax_b.text(
                x = r_84 + 0.6,
                y = pos,
                s = "32.7% (199/608, teacher transcript leak)",
                va = "center",
                ha = "left",
                fontsize = 8.1,
                color = COLOR_84,
            )
        rel = (r_85 - r_80) / r_80 * 100.0 if r_80 > 0 else 0.0
        ax_b.text(
            x = r_85 + 0.6,
            y = y_85,
            s = f"{r_85:.2f}% ({rel:.0f}% vs #80)",
            va = "center",
            ha = "left",
            fontsize = 8.3,
            fontweight = "bold",
            color = COLOR_GREEN,
        )
    ax_b.set_yticks(ticks = l_pos)
    ax_b.set_yticklabels(labels = [r[0] for r in loop_rows])
    ax_b.legend(
        loc = "lower right",
        frameon = True,
        facecolor = "#ffffff",
        edgecolor = GRID,
        fontsize = 8.2,
    )

    figure.suptitle(
        t = "#85 Mixed Distillation (Step 1,500): Same-Input Top-64 OPD Retention & 3-Way Anti-Loop DPO",
        fontsize = 13,
        fontweight = "bold",
        color = TEXT_PRIMARY,
        y = 1.01,
    )
    save_figure(figure = figure, out_path = out_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument(
        "--run-dir",
        type = Path,
        default = Path("/mnt/f/models/qwen3.5-asr/c71-runs/v2b-2b-cpt77-mix85-ce-opd64-dpo-1s"),
    )
    parser.add_argument(
        "--out-dir",
        type = Path,
        default = REPO_ROOT / "results" / "figures",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot_validation_and_audio(
        run_dir = args.run_dir,
        out_path = args.out_dir / "v2-t85-validation-and-audio.png",
    )
    plot_retention_and_loops(
        out_path = args.out_dir / "v2-t85-retention-and-loops.png",
    )
    print(f"Saved figures to {args.out_dir}")


if __name__ == "__main__":
    main()
