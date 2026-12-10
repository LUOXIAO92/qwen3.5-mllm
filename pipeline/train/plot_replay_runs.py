"""带回放的全量微调运行（任务 #79、#80）的损失曲线，几个运行画在同一张图中比较（需要 matplotlib；在单独的画图环境
envs/plot 中运行）。图中文字（标题、坐标轴、图例、语言名）都用英语。

用法::

    python -m pipeline.train.plot_replay_runs \\
        --run "LM peak LR 1e-6 (#80)=<运行目录>" --run "LM peak LR 5e-6 (#79)=<运行目录>" \\
        --out-prefix results/figures/v2-c-frmix-full [--train-window 1000]

写出两张图：

- <前缀>-losses.png：四幅，横轴都是训练步数。训练目标（train_log 的 objective，每一步实际优化的损失：转写损失与
  KL损失（top-32，replay）按训练设置合在一起）、训练批上的转写损失（train_log 的 loss，只统计 ASR 的 token）、
  KL损失（top-32，replay）（train_log 的 replay_loss）、FLEURS dev 损失（eval_log 的 overall.loss，所有 token 一起平均）。
  训练日志每 100 步一条，按 --train-window 步一段取平均（pipeline.train.plot_curves.window_mean）；dev 损失每 2,500 步一个点。
- <前缀>-fleurs-dev-by-lang.png：FLEURS dev 各语言的损失（eval_log 的 per_lang），18 种语言各一幅，纵轴各自缩放。

运行目录中要有 train_log.jsonl 与 eval_log.jsonl（训练程序写的原样）。颜色按 --run 的顺序取 plot_curves.SERIES。
"""

import argparse
from pathlib import Path

from pipeline.eval.plot_error_bars import LANG_NAMES
from pipeline.train.plot_curves import (
    GRID,
    SERIES,
    SURFACE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    clip_note,
    loss_top,
    place_end_labels,
    read_jsonl,
    style,
    window_mean,
)

PANELS = (
    ("objective", "Training objective\n(loss optimized per step)"),
    ("loss", "Transcription loss\non training batches"),
    ("replay_loss", "KL loss (top-32, replay)"),
    ("dev", "FLEURS dev loss"),
)


def step_axis(axis, bins: int = 7) -> None:
    """横轴为训练步数：刻度写成 100k 这样的千步数，避免长数字挤在一起。"""
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    axis.xaxis.set_major_locator(MaxNLocator(nbins = bins, integer = True))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:.0f}k" if value else "0"))


def load(directory: Path) -> dict:
    """返回 {objective, loss, replay_loss: [(步数, 值)], dev: [(步数, 值)], per_lang: {语言: [(步数, 值)]}}；同一步有多行时取最后一行。"""
    train = {}
    for row in read_jsonl(path = directory / "train_log.jsonl"):
        train[row["step"]] = row
    evals = {}
    for row in read_jsonl(path = directory / "eval_log.jsonl"):
        evals[row["step"]] = row
    result = {}
    for key in ("objective", "loss", "replay_loss"):
        result[key] = [(step, row[key]) for step, row in sorted(train.items()) if row.get(key) is not None]
    result["dev"] = [(step, row["overall"]["loss"]) for step, row in sorted(evals.items())]
    per_lang = {}
    for step, row in sorted(evals.items()):
        for lang, values in row.get("per_lang", {}).items():
            per_lang.setdefault(lang, []).append((step, values["loss"]))
    result["per_lang"] = per_lang
    return result


def plot_losses(runs: list, window: int, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(nrows = 2, ncols = 2, figsize = (14, 8.4), sharex = True, facecolor = SURFACE)
    for axis, (key, title) in zip(axes.flat, PANELS):
        style(axis = axis, ylabel = "Loss per token")
        axis.set_title(title, loc = "left", color = TEXT_PRIMARY, fontsize = 11)
        series = []
        for index, (label, data) in enumerate(runs):
            points = data[key] if key == "dev" else window_mean(points = data[key], window = window)
            series.append((points, label))
            axis.plot(
                [step for step, _ in points],
                [value for _, value in points],
                color = SERIES[index],
                linewidth = 2,
                marker = "o" if key == "dev" else None,
                markersize = 3,
                label = label,
            )
        if key != "replay_loss":
            # 开头的损失很高（projector 刚接上语言模型），会把其余部分压扁：截掉最开头的 2% 再定上限
            top = loss_top(series = [points for points, _ in series])
            low = min(value for points, _ in series for _, value in points)
            axis.set_ylim(bottom = max(0.0, low - 0.1 * (top - low)), top = top)
            before = len(axis.texts)
            clip_note(axis = axis, series = [points for points, _ in series], top = top, what = "loss")
            # 这几幅的左上角是开头陡降的曲线，说明挪到右上角
            for note in axis.texts[before:]:
                note.set_x(0.99)
                note.set_horizontalalignment("right")
        axis.set_xlim(left = 0)
        step_axis(axis = axis)
    for axis in axes[1]:
        axis.set_xlabel("Training step", color = TEXT_SECONDARY, fontsize = 10)
    figure.suptitle(
        f"Training and validation losses (training curves: mean per {window:,} steps; FLEURS dev every 2,500 steps)",
        x = 0.01,
        ha = "left",
        color = TEXT_PRIMARY,
        fontsize = 13,
    )
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc = "upper right", ncols = len(runs), frameon = False, fontsize = 10, labelcolor = TEXT_PRIMARY)
    figure.tight_layout(rect = (0, 0, 0.93, 0.95))
    # 末端标签在纵轴范围定好之后再放（坐标按当前范围换算），右侧留出位置
    for axis, (key, _) in zip(axes.flat, PANELS):
        items = []
        for index, (label, data) in enumerate(runs):
            points = data[key] if key == "dev" else window_mean(points = data[key], window = window)
            items.append((points, label.split(" (")[0].replace("LM peak LR ", "")))
        place_end_labels(axis = axis, items = items)
    out.parent.mkdir(parents = True, exist_ok = True)
    figure.savefig(out, dpi = 140, facecolor = SURFACE)
    plt.close(figure)


def plot_by_lang(runs: list, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    langs = [lang for lang in LANG_NAMES if all(lang in data["per_lang"] for _, data in runs)]
    columns = 6
    rows = (len(langs) + columns - 1) // columns
    figure, axes = plt.subplots(nrows = rows, ncols = columns, figsize = (18, 3.0 * rows + 0.8), sharex = True, facecolor = SURFACE)
    for axis, lang in zip(axes.flat, langs):
        style(axis = axis, ylabel = "")
        axis.set_title(f"{LANG_NAMES[lang]} ({lang})", loc = "left", color = TEXT_PRIMARY, fontsize = 10)
        for index, (label, data) in enumerate(runs):
            points = data["per_lang"][lang]
            axis.plot(
                [step for step, _ in points],
                [value for _, value in points],
                color = SERIES[index],
                linewidth = 1.6,
                label = label,
            )
        # 第一个点（第 2,500 步）远高于其余，纵轴从第二个点起定范围
        later = [value for _, data in runs for step, value in data["per_lang"][lang] if step > 2500]
        if later:
            span = max(later) - min(later)
            axis.set_ylim(bottom = min(later) - 0.08 * span, top = max(later) + 0.15 * span)
        axis.tick_params(labelsize = 8)
        step_axis(axis = axis, bins = 4)
    for axis in list(axes.flat)[len(langs):]:
        axis.set_visible(False)
    for axis in axes[-1]:
        axis.set_xlabel("Training step", color = TEXT_SECONDARY, fontsize = 9)
    for row in axes:
        row[0].set_ylabel("Loss per token", color = TEXT_SECONDARY, fontsize = 9)
    figure.suptitle(
        "FLEURS dev loss by language (every 2,500 steps; y-axis scaled per language from step 5,000 on)",
        x = 0.01,
        ha = "left",
        color = TEXT_PRIMARY,
        fontsize = 13,
    )
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc = "upper right", ncols = len(runs), frameon = False, fontsize = 10, labelcolor = TEXT_PRIMARY)
    figure.tight_layout(rect = (0, 0, 1, 0.95))
    out.parent.mkdir(parents = True, exist_ok = True)
    figure.savefig(out, dpi = 120, facecolor = SURFACE)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description = "画带回放的全量微调运行的损失曲线（几个运行比较）")
    parser.add_argument("--run", action = "append", required = True, help = "图例名=运行目录，可重复，按颜色顺序")
    parser.add_argument("--out-prefix", required = True, type = Path, help = "输出文件名前缀，写 <前缀>-losses.png 与 <前缀>-fleurs-dev-by-lang.png")
    parser.add_argument("--train-window", type = int, default = 1000, help = "训练曲线按这么多步一段取平均")
    args = parser.parse_args()
    runs = []
    for item in args.run:
        label, directory = item.split(sep = "=", maxsplit = 1)
        runs.append((label, load(directory = Path(directory))))
    prefix = args.out_prefix
    plot_losses(runs = runs, window = args.train_window, out = prefix.with_name(prefix.name + "-losses.png"))
    plot_by_lang(runs = runs, out = prefix.with_name(prefix.name + "-fleurs-dev-by-lang.png"))
    for label, data in runs:
        print(f"{label}：训练日志到第 {data['loss'][-1][0]:,} 步，dev 损失 {len(data['dev'])} 个点，最后 {data['dev'][-1][1]:.4f}")


if __name__ == "__main__":
    main()
