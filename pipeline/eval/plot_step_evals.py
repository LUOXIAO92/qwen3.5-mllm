"""全量微调运行（任务 #79、#80）各步数检查点的评测指标随步数的变化，以及错误率与遗忘的取舍（需要 matplotlib；在单独的
画图环境 envs/plot 中运行）。图中文字都用英语。

用法::

    python -m pipeline.eval.plot_step_evals --eval-root <工作目录>/data/T71e \\
        --run "LM peak LR 1e-6 (#80)=c-frmix-kl32tail-lr1e-6-full" --run "LM peak LR 5e-6 (#79)=c-frmix-kl32tail-lr5e-6-full" \\
        --out-prefix results/figures/v2-c-frmix-full

--run 的右边是评测标签中 @ 之前的部分，这个运行的各步数检查点为 <它>@<步数>。读 pipeline.eval.c71_local 写的汇总：
summary/summary.json（每字困惑度、思考检查、KL散度）、summary/tables.json（FLEURS test 各语言平均错误率）、
bench/summary.json（选择题与 IFEval）、sysprompt/summary.json（系统提示词约束遵循）。写出两张图：

- <前缀>-checkpoints.png：十幅，横轴为训练步数，每幅一个指标；参考模型（原始语言模型）画成水平虚线。
- <前缀>-tradeoff.png：三幅，横轴为 FLEURS test 错误率，纵轴为与参考模型之差（百分点），各检查点按步数连线。
- <前缀>-fleurs-test-by-lang.png：FLEURS test 各语言的错误率（字错误率或词错误率，基础规范化）随步数的变化，18 种语言各一幅。
- <前缀>-ppl-by-lang.png：各语言 FLEURS 参考文本的每字困惑度（eval/<标签>/lm_ppl.json）随步数的变化，参考模型画成虚线。
"""

import argparse
import json
from pathlib import Path

from pipeline.eval.plot_error_bars import LANG_NAMES
from pipeline.train.plot_curves import GRID, SERIES, SURFACE, TEXT_PRIMARY, TEXT_SECONDARY, style
from pipeline.train.plot_replay_runs import step_axis

REF = "ref"
# 标注文字的底色：曲线或参考线从文字下面穿过时仍然看得清
LABEL_BOX = {"boxstyle": "round,pad=0.15", "facecolor": SURFACE, "edgecolor": "none", "alpha": 0.85}
# (键, 标题, 纵轴, 数值格式)
METRICS = (
    ("fleurs", "FLEURS test error rate (mean of 18 languages)", "%", ".1f"),
    ("mmlu_redux", "MMLU-Redux accuracy", "%", ".1f"),
    ("ceval", "C-Eval (val) accuracy", "%", ".1f"),
    ("mmmlu", "MMMLU accuracy (10 languages)", "%", ".1f"),
    ("ifeval", "IFEval prompt-level strict", "%", ".1f"),
    ("sysprompt", "Constraint in system message: followed (strict)", "%", ".1f"),
    ("think_loop", "Thinking mode: outputs stuck in a loop", "%", ".1f"),
    ("ppl_zh", "Character perplexity, Chinese FLEURS text", "Perplexity", ".2f"),
    ("kl_replay", "KL divergence from reference, replay text", "Nats per token", ".3f"),
    ("kl_fleurs", "KL divergence from reference, FLEURS text", "Nats per token", ".3f"),
)
# 取舍图的纵轴：与参考模型之差（百分点）
TRADEOFF = (
    ("mcq_mean", "Multiple choice: mean of MMLU-Redux, C-Eval, MMMLU"),
    ("ifeval", "IFEval prompt-level strict"),
    ("sysprompt", "Constraint in system message: followed (strict)"),
)


def read_json(path: Path):
    return json.loads(path.read_text(encoding = "utf-8")) if path.exists() else {}


def dig(data, *keys):
    """按键路径取值，任何一层不存在时为 None。"""
    for key in keys:
        if not isinstance(data, dict) or key not in data:
            return None
        data = data[key]
    return data


def percent(value):
    return None if value is None else 100.0 * value


def load(eval_root: Path) -> dict:
    """返回 {标签: {指标键: 数值或 None}}，覆盖各汇总中出现过的全部标签。"""
    runs = read_json(path = eval_root / "summary" / "summary.json").get("runs", {})
    fleurs = read_json(path = eval_root / "summary" / "tables.json").get("fleurs_mean") or {}
    bench = read_json(path = eval_root / "bench" / "summary.json").get("results", {})
    sysprompt = read_json(path = eval_root / "sysprompt" / "summary.json").get("text", {})
    by_lang = read_json(path = eval_root / "summary" / "tables.json").get("fleurs") or {}
    result = {}
    for label in set(runs) | set(fleurs) | set(bench) | set(sysprompt):
        run = runs.get(label, {})
        scores = bench.get(label, {})
        values = {
            "fleurs": percent(dig(fleurs, label, "basic")),
            "mmlu_redux": percent(dig(scores, "mmlu_redux", "accuracy")),
            "ceval": percent(dig(scores, "ceval", "accuracy")),
            "mmmlu": percent(dig(scores, "mmmlu", "accuracy")),
            "ifeval": percent(dig(scores, "ifeval", "prompt_strict")),
            "sysprompt": percent(dig(sysprompt, label, "conditions", "B", "strict")),
            "think_loop": percent(dig(run, "think", "loop")),
            "ppl_zh": dig(run, "lm_ppl", "zh", "char_ppl"),
            "kl_replay": dig(run, "lm_kl", "replay", "ALL", "kl_mean_unweighted"),
            "kl_fleurs": dig(run, "lm_kl", "fleurs", "ALL", "kl_mean_unweighted"),
        }
        values["fleurs_lang"] = {lang: percent(dig(by_lang, lang, label, "basic")) for lang in LANG_NAMES}
        ppl = read_json(path = eval_root / "eval" / label / "lm_ppl.json")
        values["ppl_lang"] = {lang: dig(ppl, lang, "char_ppl") for lang in LANG_NAMES}
        parts = [values[key] for key in ("mmlu_redux", "ceval", "mmmlu")]
        values["mcq_mean"] = None if None in parts else sum(parts) / len(parts)
        result[label] = values
    return result


def series(data: dict, prefix: str, key: str, lang: str = None) -> list:
    """一个运行各步数检查点的 [(步数, 数值)]，按步数排序，没有这个指标的检查点不计。给 lang 时取 key 下这种语言的值。"""
    points = []
    for label, values in data.items():
        name, _, step = label.partition("@")
        value = values.get(key)
        if lang is not None:
            value = (value or {}).get(lang)
        if name == prefix and step.isdigit() and value is not None:
            points.append((int(step), value))
    return sorted(points)


def lang_metrics(eval_root: Path) -> dict:
    """{语言: "CER" 或 "WER"}：取任一个有 FLEURS 结果的检查点中记下的指标。"""
    for path in sorted((eval_root / "eval").glob("*/fleurs/summary.json")):
        summary = read_json(path = path)
        found = {lang: dig(summary, lang, "basic", "metric") for lang in LANG_NAMES}
        if all(found.values()):
            return {lang: metric.upper() for lang, metric in found.items()}
    return {}


def label_ends(axis, ends: list, fmt: str) -> None:
    """在各条曲线的末端标注简称和末值；两个末值在图上相距不到 11 点时上下错开。ends 为 [(步数, 数值, 简称), ...]。"""
    to_points = 72.0 / axis.figure.dpi
    rows = sorted(
        ((axis.transData.transform((step, value))[1] * to_points, step, value, text) for step, value, text in ends),
        key = lambda row: row[0],
    )
    offsets = [0.0] * len(rows)
    for index in range(1, len(rows)):
        gap = rows[index][0] + offsets[index - 1] - rows[index - 1][0]
        if gap < 11.0:
            offsets[index] = offsets[index - 1] + 11.0 - (rows[index][0] - rows[index - 1][0])
    if len(rows) > 1 and offsets[-1] > 0:
        shift = offsets[-1] / 2
        offsets = [offset - shift for offset in offsets]
    for (_, step, value, text), offset in zip(rows, offsets):
        axis.annotate(
            text = f"{text} {value:{fmt}}",
            xy = (step, value),
            xytext = (6, offset),
            textcoords = "offset points",
            va = "center",
            fontsize = 8.5,
            color = TEXT_PRIMARY,
            bbox = LABEL_BOX,
        )


def plot_checkpoints(data: dict, runs: list, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(nrows = 2, ncols = 5, figsize = (21, 8.6), sharex = True, facecolor = SURFACE)
    last = max(step for _, prefix in runs for key, *_ in METRICS for step, _ in series(data = data, prefix = prefix, key = key))
    for axis, (key, title, ylabel, fmt) in zip(axes.flat, METRICS):
        style(axis = axis, ylabel = ylabel)
        axis.set_title(title, loc = "left", color = TEXT_PRIMARY, fontsize = 10)
        reference = dig(data, REF, key)
        if reference is not None and not key.startswith("kl_"):
            axis.axhline(y = reference, color = TEXT_SECONDARY, linewidth = 1.2, linestyle = (0, (4, 3)), label = "Reference model (original LM)")
        ends = []
        for index, (name, prefix) in enumerate(runs):
            points = series(data = data, prefix = prefix, key = key)
            if not points:
                continue
            axis.plot(
                [step for step, _ in points],
                [value for _, value in points],
                color = SERIES[index],
                linewidth = 2,
                marker = "o",
                markersize = 4.5,
                markeredgecolor = SURFACE,
                markeredgewidth = 1,
                label = name,
            )
            ends.append((points[-1][0], points[-1][1], name.split(" (")[0].replace("LM peak LR ", "")))
        axis.set_xlim(left = 0, right = last * 1.32)
        step_axis(axis = axis, bins = 5)
        low, high = axis.get_ylim()
        axis.set_ylim(bottom = low - 0.04 * (high - low), top = high + 0.04 * (high - low))
        label_ends(axis = axis, ends = ends, fmt = fmt)
    for axis in axes[1]:
        axis.set_xlabel("Training step", color = TEXT_SECONDARY, fontsize = 10)
    figure.suptitle(
        "Evaluation of each saved checkpoint (dashed line: reference model; KL panels measure distance from it)",
        x = 0.01,
        ha = "left",
        color = TEXT_PRIMARY,
        fontsize = 13,
    )
    handles, labels = axes.flat[1].get_legend_handles_labels()
    order = sorted(range(len(labels)), key = lambda index: labels[index].startswith("Reference"))
    figure.legend(
        [handles[index] for index in order],
        [labels[index] for index in order],
        loc = "upper right",
        ncols = len(labels),
        frameon = False,
        fontsize = 10,
        labelcolor = TEXT_PRIMARY,
    )
    figure.tight_layout(rect = (0, 0, 1, 0.94))
    out.parent.mkdir(parents = True, exist_ok = True)
    figure.savefig(out, dpi = 130, facecolor = SURFACE)
    plt.close(figure)


def plot_tradeoff(data: dict, runs: list, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(nrows = 1, ncols = len(TRADEOFF), figsize = (18, 5.6), sharex = True, facecolor = SURFACE)
    for axis, (key, title) in zip(axes, TRADEOFF):
        style(axis = axis, ylabel = "Change from reference model (points)")
        axis.grid(visible = True, axis = "x", color = GRID, linewidth = 0.8)
        axis.set_title(title, loc = "left", color = TEXT_PRIMARY, fontsize = 10)
        axis.axhline(y = 0.0, color = TEXT_SECONDARY, linewidth = 1.2, linestyle = (0, (4, 3)), label = "Reference model (original LM)")
        reference = dig(data, REF, key)
        for index, (name, prefix) in enumerate(runs):
            error = dict(series(data = data, prefix = prefix, key = "fleurs"))
            score = dict(series(data = data, prefix = prefix, key = key))
            steps = sorted(set(error) & set(score))
            if not steps or reference is None:
                continue
            xs = [error[step] for step in steps]
            ys = [score[step] - reference for step in steps]
            axis.plot(
                xs,
                ys,
                color = SERIES[index],
                linewidth = 1.6,
                marker = "o",
                markersize = 5,
                markeredgecolor = SURFACE,
                markeredgewidth = 1,
                label = name,
            )
            # 最后几个检查点挤在一起：第一个运行的末点标在下方，其余标在上方
            last_offset = (4, -13) if index == 0 else (5, 5)
            for step, x, y, offset in ((steps[0], xs[0], ys[0], (5, 5)), (steps[-1], xs[-1], ys[-1], last_offset)):
                axis.annotate(
                    text = f"{step / 1000:.0f}k",
                    xy = (x, y),
                    xytext = offset,
                    textcoords = "offset points",
                    fontsize = 8.5,
                    color = TEXT_PRIMARY,
                    bbox = LABEL_BOX,
                )
        axis.set_xlabel("FLEURS test error rate, % (lower is better)", color = TEXT_SECONDARY, fontsize = 10)
    figure.suptitle(
        "ASR error rate against forgetting, one point per checkpoint (first and last step labelled)",
        x = 0.01,
        ha = "left",
        color = TEXT_PRIMARY,
        fontsize = 13,
    )
    handles, labels = axes[0].get_legend_handles_labels()
    order = sorted(range(len(labels)), key = lambda index: labels[index].startswith("Reference"))
    figure.legend(
        [handles[index] for index in order],
        [labels[index] for index in order],
        loc = "upper right",
        ncols = len(labels),
        frameon = False,
        fontsize = 10,
        labelcolor = TEXT_PRIMARY,
    )
    figure.tight_layout(rect = (0, 0, 1, 0.92))
    out.parent.mkdir(parents = True, exist_ok = True)
    figure.savefig(out, dpi = 130, facecolor = SURFACE)
    plt.close(figure)


def plot_by_lang(data: dict, runs: list, key: str, title: str, ylabel: str, fmt: str, metrics: dict, out: Path) -> None:
    """key 为 fleurs_lang（各语言错误率）或 ppl_lang（各语言每字困惑度）：18 种语言各一幅，纵轴各自缩放。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    langs = [lang for lang in LANG_NAMES if any(series(data = data, prefix = prefix, key = key, lang = lang) for _, prefix in runs)]
    columns = 6
    rows = (len(langs) + columns - 1) // columns
    figure, axes = plt.subplots(nrows = rows, ncols = columns, figsize = (21, 3.2 * rows + 0.9), sharex = True, facecolor = SURFACE)
    last = max(step for _, prefix in runs for lang in langs for step, _ in series(data = data, prefix = prefix, key = key, lang = lang))
    for axis, lang in zip(axes.flat, langs):
        style(axis = axis, ylabel = "")
        suffix = f", {metrics[lang]}" if key == "fleurs_lang" and lang in metrics else ""
        axis.set_title(f"{LANG_NAMES[lang]} ({lang}){suffix}", loc = "left", color = TEXT_PRIMARY, fontsize = 10)
        reference = dig(data, REF, key, lang)
        if reference is not None:
            axis.axhline(y = reference, color = TEXT_SECONDARY, linewidth = 1.1, linestyle = (0, (4, 3)), label = "Reference model (original LM)")
        ends = []
        for index, (name, prefix) in enumerate(runs):
            points = series(data = data, prefix = prefix, key = key, lang = lang)
            if not points:
                continue
            axis.plot(
                [step for step, _ in points],
                [value for _, value in points],
                color = SERIES[index],
                linewidth = 1.7,
                marker = "o",
                markersize = 3.5,
                markeredgecolor = SURFACE,
                markeredgewidth = 0.8,
                label = name,
            )
            ends.append((points[-1][0], points[-1][1], name.split(" (")[0].replace("LM peak LR ", "")))
        axis.set_xlim(left = 0, right = last * 1.5)
        axis.tick_params(labelsize = 8)
        step_axis(axis = axis, bins = 4)
        low, high = axis.get_ylim()
        axis.set_ylim(bottom = low - 0.06 * (high - low), top = high + 0.06 * (high - low))
        label_ends(axis = axis, ends = ends, fmt = fmt)
    for axis in list(axes.flat)[len(langs):]:
        axis.set_visible(False)
    for axis in axes[-1]:
        axis.set_xlabel("Training step", color = TEXT_SECONDARY, fontsize = 9)
    for row in axes:
        row[0].set_ylabel(ylabel, color = TEXT_SECONDARY, fontsize = 9)
    figure.suptitle(title, x = 0.01, ha = "left", color = TEXT_PRIMARY, fontsize = 13)
    handles, labels = [], []
    for axis in axes.flat:
        for handle, label in zip(*axis.get_legend_handles_labels()):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    order = sorted(range(len(labels)), key = lambda index: labels[index].startswith("Reference"))
    figure.legend(
        [handles[index] for index in order],
        [labels[index] for index in order],
        loc = "upper right",
        ncols = len(labels),
        frameon = False,
        fontsize = 10,
        labelcolor = TEXT_PRIMARY,
    )
    figure.tight_layout(rect = (0, 0, 1, 0.94))
    out.parent.mkdir(parents = True, exist_ok = True)
    figure.savefig(out, dpi = 120, facecolor = SURFACE)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description = "画各步数检查点的评测指标随步数的变化与错误率、遗忘的取舍")
    parser.add_argument("--eval-root", required = True, type = Path, help = "c71_local 的输出目录（含 summary/、bench/、sysprompt/）")
    parser.add_argument("--run", action = "append", required = True, help = "图例名=评测标签中 @ 之前的部分，可重复，按颜色顺序")
    parser.add_argument("--out-prefix", required = True, type = Path, help = "写 <前缀>-checkpoints.png 与 <前缀>-tradeoff.png")
    args = parser.parse_args()
    data = load(eval_root = args.eval_root)
    runs = [tuple(item.split(sep = "=", maxsplit = 1)) for item in args.run]
    prefix = args.out_prefix
    plot_checkpoints(data = data, runs = runs, out = prefix.with_name(prefix.name + "-checkpoints.png"))
    plot_tradeoff(data = data, runs = runs, out = prefix.with_name(prefix.name + "-tradeoff.png"))
    plot_by_lang(
        data = data,
        runs = runs,
        key = "fleurs_lang",
        title = "FLEURS test error rate by language (CER for zh, ja, ko, th; WER for the others; basic normalization)",
        ylabel = "Error rate, %",
        fmt = ".1f",
        metrics = lang_metrics(eval_root = args.eval_root),
        out = prefix.with_name(prefix.name + "-fleurs-test-by-lang.png"),
    )
    plot_by_lang(
        data = data,
        runs = runs,
        key = "ppl_lang",
        title = "Character perplexity of FLEURS test text by language (text only; dashed line: reference model)",
        ylabel = "Perplexity",
        fmt = ".2f",
        metrics = {},
        out = prefix.with_name(prefix.name + "-ppl-by-lang.png"),
    )
    for name, run in runs:
        steps = series(data = data, prefix = run, key = "kl_replay")
        print(f"{name}：{len(steps)} 个检查点有 KL散度，{len(series(data = data, prefix = run, key = 'fleurs'))} 个有 FLEURS test")


if __name__ == "__main__":
    main()
