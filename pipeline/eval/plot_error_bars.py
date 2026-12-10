"""把 FLEURS test 各语言的错误率画成分组柱状图（需要 matplotlib；在单独的画图环境 envs/plot 中运行）。

读取 pipeline.eval.report 写出的 tables.json（fleurs 下按「语言 → 模型 → 指标」存每种语言的错误率，fleurs_mean 下是 18 种语言的
平均）。每种语言一组柱子，每个模型一根，颜色按 --model 的顺序固定；最后一组是平均，平均值写在图例里。图中文字（标题、坐标轴、图例、语言名）都用英语。

用法::

    python -m pipeline.eval.plot_error_bars --tables <报告目录>/tables.json \\
        --model v1b-20k=v1b-20k --model 0.8B=v2b-0.8b --model 2B=v2b-2b --model 4B=v2b-4b \\
        --out results/figures/v2b-fleurs-error.png

--metric 选错误率的算法：numeric（默认，数词统一）、basic（基础规范化）、stripped（去括注）、numeric_no_runaway（数词统一后
去掉解码失控的句子）。
"""

import argparse
import json
from pathlib import Path

from pipeline.train.plot_curves import SURFACE, TEXT_PRIMARY, TEXT_SECONDARY, GRID

# 颜色跟着模型走：与 plot_curves 中 0.8B、2B、4B 的颜色一致（分类色第 1–3 位），v1 对照用第 4 位。
# 按柱子的排列顺序（v1、0.8B、2B、4B）检查过色盲安全：相邻两色 CVD ΔE ≥ 9.2，常规视觉 ΔE ≥ 27.6
MODEL_COLORS = {
    "v1b-20k": "#eda100",
    "0.8B": "#2a78d6",
    "2B": "#eb6834",
    "4B": "#1baf7a",
}
FALLBACK = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

LANG_NAMES = {
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "de": "German",
    "fr": "French",
    "ru": "Russian",
    "pt": "Portuguese",
    "es": "Spanish",
    "it": "Italian",
    "id": "Indonesian",
    "ms": "Malay",
    "th": "Thai",
    "vi": "Vietnamese",
    "fil": "Filipino",
    "ar": "Arabic",
    "tr": "Turkish",
    "fa": "Persian",
}

METRIC_LABELS = {
    "numeric": "Error rate (%, numbers normalized)",
    "basic": "Error rate (%, basic normalization)",
    "stripped": "Error rate (%, bracketed notes removed)",
    "numeric_no_runaway": "Error rate (%, numbers normalized, runaway outputs removed)",
}


def plot(tables: dict, models: list, metric: str, out: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    langs = list(tables["fleurs"])
    groups = langs + ["mean"]
    labels = [f"{LANG_NAMES.get(lang, lang)}\n{lang}" for lang in langs] + ["Mean"]
    width = 0.8 / len(models)
    figure, axis = plt.subplots(figsize = (15, 6.2), facecolor = SURFACE)
    axis.set_facecolor(SURFACE)
    top = 0.0
    for index, (label, key) in enumerate(models):
        color = MODEL_COLORS.get(label, FALLBACK[index % len(FALLBACK)])
        values = [tables["fleurs"][lang][key][metric] * 100 for lang in langs] + [tables["fleurs_mean"][key][metric] * 100]
        top = max(top, max(values))
        positions = [group + (index - (len(models) - 1) / 2) * width for group in range(len(groups))]
        # 柱子之间留出约 2 像素的底色缝隙；平均值写进图例，柱顶不标数字（各语言的数值见结果文件中的表）
        axis.bar(
            positions,
            values,
            width = width,
            color = color,
            edgecolor = SURFACE,
            linewidth = 1.0,
            label = f"{label} (mean {values[-1]:.1f}%)",
            zorder = 2,
        )
    # 平均一组与各语言之间画一条分隔线
    axis.axvline(x = len(langs) - 0.5, color = GRID, linewidth = 1.0, zorder = 1)
    axis.set_xticks(range(len(groups)))
    axis.set_xticklabels(labels, fontsize = 9, color = TEXT_PRIMARY)
    axis.set_xlim(-0.6, len(groups) - 0.4)
    axis.set_ylim(0, top * 1.08)
    axis.grid(visible = True, axis = "y", color = GRID, linewidth = 0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID)
    axis.tick_params(axis = "y", colors = TEXT_SECONDARY, labelsize = 9)
    axis.tick_params(axis = "x", length = 0)
    axis.set_ylabel(METRIC_LABELS[metric], color = TEXT_SECONDARY, fontsize = 10)
    axis.legend(loc = "upper left", ncols = len(models), frameon = False, fontsize = 9.5, labelcolor = TEXT_PRIMARY)
    figure.suptitle(title, x = 0.06, ha = "left", color = TEXT_PRIMARY, fontsize = 13)
    figure.tight_layout()
    out.parent.mkdir(parents = True, exist_ok = True)
    figure.savefig(out, dpi = 150, facecolor = SURFACE)


def main() -> None:
    parser = argparse.ArgumentParser(description = "画 FLEURS test 各语言错误率的分组柱状图")
    parser.add_argument("--tables", required = True, type = Path, help = "pipeline.eval.report 写出的 tables.json")
    parser.add_argument("--model", action = "append", required = True, help = "图例名=tables.json 中的模型键，可重复，按柱子顺序")
    parser.add_argument("--metric", default = "numeric", choices = sorted(METRIC_LABELS))
    parser.add_argument("--out", required = True, type = Path)
    parser.add_argument("--title", default = "FLEURS test error rate by language")
    args = parser.parse_args()
    tables = json.loads(s = args.tables.read_text(encoding = "utf-8"))
    models = [tuple(item.split(sep = "=", maxsplit = 1)) for item in args.model]
    plot(tables = tables, models = models, metric = args.metric, out = args.out, title = args.title)
    for label, key in models:
        print(f"{label}（{key}）：平均 {tables['fleurs_mean'][key][args.metric] * 100:.1f}%")


if __name__ == "__main__":
    main()
