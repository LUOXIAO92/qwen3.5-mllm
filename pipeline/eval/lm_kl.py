"""KL散度（任务 #80，用户 2026-12-08 决定在训练后的评测中对每 2.5 万步的检查点测）：参考模型到训练后模型的逐 token
KL散度 KL(p_ref ‖ p_θ)，按全词表计算。

    flock <gpu.lock> python -m pipeline.eval.lm_kl --model-dir <融合模型目录> \\
        [--language-model <检查点>/language_model.safetensors] \\
        --replay-dir <回放目录> --manifest-dir <含 <lang>/test.jsonl 的 FLEURS 评测清单目录> --output-dir <输出目录>

在两种文本上测：

- replay 评测集：回放目录中每组 --split（默认 eval，不参与任何训练）的样本，参考模型自己采样的文本。每组按固定的打乱顺序
  整条取样，直到计损失的 token 达到 --replay-tokens-per-group；计损失的位置与训练相同（labels 不为 -100 的位置，
  pipeline/train/replay.py）。
- FLEURS test 原文：每种语言 test.jsonl 的 raw_transcription，人写的文本，分词与 lm_ppl 相同（不加特殊标记），
  第一个 token 之后的每个位置。

每个位置分别用参考模型（--model-dir 中的原始语言模型）和训练后模型（换上 --language-model）算出全词表的对数概率
（bfloat16 前向，词表投影与 log_softmax 用 float32），KL散度 = Σ_v p_ref(v) (log p_ref(v) − log p_θ(v))，另记两个
模型概率最高的 token 是否相同。replay 评测集上再用 pipeline/train/model.py 的 LinearTopKL（加尾部项）和回放目录中
保存的参考模型 top-32（teacher/），在同一批位置上算训练所用的 KL损失（top-32，replay），看它比 KL散度低多少。
不给 --language-model 时训练后模型就是参考模型本身，KL散度为 0，可以用来核对。

输出 summary.json 与 summary.md：每组、每种语言的 token 数，KL散度的平均、中位数、99 分位，最高概率 token 相同的比例，
replay 各组另有 KL损失（top-32，replay）的平均。replay 与 FLEURS 各有一行 ALL：平均为各组（各语言）平均的无权重平均，
另给按 token 加权的平均；中位数、99 分位和相同比例按全部位置合在一起算。
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from pipeline.eval.lm_ppl import LANGS
from pipeline.eval.replay_gap import PAD_ID, batches_by_tokens

REPLAY_GROUPS = ("free_raw", "free_chat", "cont_raw", "cont_chat", "free_chat_think", "free_sys_chat", "free_sys_chat_think")
TOP_K = 32


def kl_chunk(ref_hidden, hidden, ref_weight, weight):
    """一块位置的 KL散度与最高概率 token 是否相同（float32 的全词表 log_softmax）。"""
    import torch
    import torch.nn.functional as F

    ref_lp = torch.log_softmax(input = F.linear(input = ref_hidden, weight = ref_weight).float(), dim = -1)
    lp = torch.log_softmax(input = F.linear(input = hidden, weight = weight).float(), dim = -1)
    kl = (ref_lp.exp() * (ref_lp - lp)).sum(dim = -1)
    same = ref_lp.argmax(dim = -1) == lp.argmax(dim = -1)
    return kl, same


def language_model_hidden(model, input_ids, rows, columns):
    """一批右填充的 input_ids 经语言模型后，在 (rows, columns) 位置上的最后一层隐状态。"""
    hidden = model.model.language_model(input_ids = input_ids, use_cache = False).last_hidden_state
    longest = input_ids.shape[1]
    return hidden.reshape(-1, hidden.shape[-1]).index_select(dim = 0, index = rows * longest + columns)


def score_batch(ref_model, model, sequences, chunk_size, teacher = None):
    """一批序列的逐位置 KL散度、最高概率 token 是否相同，以及给出 teacher 时的 KL损失（top-32，replay）。

    sequences 为 [(ids, positions)]：ids 为 int64 的整条 token，positions 为要算的位置（由前一个位置的隐状态预测）。
    teacher 为 [(top_ids, top_lp, targets)]，与 positions 按顺序一一对应。返回按序列依次排列的 numpy 数组。
    """
    import numpy as np
    import torch

    from pipeline.train.model import LinearTopKL

    device = next(model.parameters()).device
    longest = max(len(ids) for ids, _ in sequences)
    input_ids = torch.full(size = (len(sequences), longest), fill_value = PAD_ID, dtype = torch.long)
    rows, columns = [], []
    for row, (ids, positions) in enumerate(sequences):
        input_ids[row, : len(ids)] = torch.from_numpy(ids)
        positions = torch.from_numpy(positions)
        rows.append(torch.full(size = (len(positions),), fill_value = row, dtype = torch.long))
        columns.append(positions - 1)
    input_ids = input_ids.to(device = device)
    rows = torch.cat(tensors = rows).to(device = device)
    columns = torch.cat(tensors = columns).to(device = device)
    with torch.inference_mode():
        ref_flat = language_model_hidden(
            model = ref_model,
            input_ids = input_ids,
            rows = rows,
            columns = columns,
        )
        flat = ref_flat
        if model is not ref_model:
            flat = language_model_hidden(
                model = model,
                input_ids = input_ids,
                rows = rows,
                columns = columns,
            )
        count = len(rows)
        kl = torch.empty(size = (count,), dtype = torch.float32, device = device)
        same = torch.empty(size = (count,), dtype = torch.bool, device = device)
        for start in range(0, count, chunk_size):
            end = min(start + chunk_size, count)
            kl[start:end], same[start:end] = kl_chunk(
                ref_hidden = ref_flat[start:end],
                hidden = flat[start:end],
                ref_weight = ref_model.lm_head.weight,
                weight = model.lm_head.weight,
            )
        top_kl = None
        if teacher is not None:
            top_ids = torch.from_numpy(np.concatenate([item[0] for item in teacher])).to(device = device)
            top_lp = torch.from_numpy(np.concatenate([item[1] for item in teacher])).to(device = device)
            targets = torch.from_numpy(np.concatenate([item[2] for item in teacher])).to(device = device)
            top_kl, _, _ = LinearTopKL.apply(flat, model.lm_head.weight, top_ids, top_lp, targets, True, chunk_size)
            top_kl = top_kl.cpu().numpy()
    kl, same = kl.cpu().numpy(), same.cpu().numpy()
    out = []
    start = 0
    for _, positions in sequences:
        end = start + len(positions)
        out.append((kl[start:end], same[start:end], None if top_kl is None else top_kl[start:end]))
        start = end
    return out


def replay_samples(root, group, split, tokens, seed):
    """一组按 (seed, 组) 固定打乱的顺序整条取样，直到计损失的 token 达到 tokens；样本带 teacher 的 top-32。"""
    from pipeline.train.replay import ReplayGroup

    reader = ReplayGroup(root = root, group = group, split = split)
    order = list(range(len(reader)))
    random.Random(x = f"{seed}-{group}").shuffle(x = order)
    picked = []
    total = 0
    for index in order:
        if total >= tokens:
            break
        sample = reader.sample(index = index, teacher = True)
        picked.append(sample)
        total += sample["n_loss"]
    return picked


def stats(kl, same, top_kl = None):
    import numpy as np

    result = {
        "tokens": int(len(kl)),
        "kl_mean": round(number = float(kl.mean()), ndigits = 5),
        "kl_median": round(number = float(np.median(a = kl)), ndigits = 5),
        "kl_p99": round(number = float(np.percentile(a = kl, q = 99)), ndigits = 5),
        "same_top1": round(number = float(same.mean()), ndigits = 4),
    }
    if top_kl is not None:
        result["top32_kl_loss_mean"] = round(number = float(top_kl.mean()), ndigits = 5)
    return result


def summarize(parts):
    """{名称: (kl, same, top_kl)} → 各项的统计，加 ALL（平均为各项的无权重平均与按 token 加权的平均，其余按全部位置）。"""
    import numpy as np

    result = {name: stats(kl = kl, same = same, top_kl = top_kl) for name, (kl, same, top_kl) in parts.items()}
    kl = np.concatenate([value[0] for value in parts.values()])
    same = np.concatenate([value[1] for value in parts.values()])
    with_top = [value[2] for value in parts.values() if value[2] is not None]
    overall = stats(
        kl = kl,
        same = same,
        top_kl = np.concatenate(with_top) if len(with_top) == len(parts) else None,
    )
    overall["kl_mean_unweighted"] = round(number = sum(item["kl_mean"] for item in result.values()) / len(result), ndigits = 5)
    if "top32_kl_loss_mean" in overall:
        overall["top32_kl_loss_mean_unweighted"] = round(
            number = sum(item["top32_kl_loss_mean"] for item in result.values()) / len(result),
            ndigits = 5,
        )
    result["ALL"] = overall
    return result


def evaluate_replay(ref_model, model, args, log):
    import numpy as np

    parts = {}
    for group in args.groups:
        samples = replay_samples(
            root = args.replay_dir,
            group = group,
            split = args.split,
            tokens = args.replay_tokens_per_group,
            seed = args.seed,
        )
        lengths = [len(sample["ids"]) for sample in samples]
        kl, same, top_kl = [], [], []
        for indices in batches_by_tokens(lengths = lengths, max_batch_tokens = args.max_batch_tokens):
            batch = [samples[index] for index in indices]
            sequences = [(sample["ids"], np.nonzero(a = sample["labels"] != -100)[0]) for sample in batch]
            teacher = [(sample["teacher_ids"], sample["teacher_lp"], sample["ids"][sample["labels"] != -100]) for sample in batch]
            for item_kl, item_same, item_top in score_batch(
                ref_model = ref_model,
                model = model,
                sequences = sequences,
                chunk_size = args.chunk_size,
                teacher = teacher,
            ):
                kl.append(item_kl)
                same.append(item_same)
                top_kl.append(item_top)
        parts[group] = (np.concatenate(kl), np.concatenate(same), np.concatenate(top_kl))
        log(f"replay {group}：{len(samples)} 条，{len(parts[group][0])} 个位置，KL散度平均 {parts[group][0].mean():.5f}")
    return summarize(parts = parts)


def evaluate_fleurs(ref_model, model, tokenizer, args, log):
    import numpy as np

    parts = {}
    for lang in args.langs:
        with open(file = args.manifest_dir / lang / "test.jsonl", encoding = "utf-8") as handle:
            texts = [json.loads(s = line)["raw_transcription"] for line in handle if line.strip()]
        if args.limit is not None:
            texts = texts[: args.limit]
        encoded = [np.asarray(a = tokenizer(text = text, add_special_tokens = False)["input_ids"], dtype = np.int64) for text in texts]
        encoded = [ids for ids in encoded if len(ids) >= 2]
        kl, same = [], []
        for indices in batches_by_tokens(lengths = [len(ids) for ids in encoded], max_batch_tokens = args.max_batch_tokens):
            sequences = [(encoded[index], np.arange(start = 1, stop = len(encoded[index]))) for index in indices]
            for item_kl, item_same, _ in score_batch(
                ref_model = ref_model,
                model = model,
                sequences = sequences,
                chunk_size = args.chunk_size,
            ):
                kl.append(item_kl)
                same.append(item_same)
        parts[lang] = (np.concatenate(kl), np.concatenate(same), None)
        log(f"FLEURS {lang}：{len(encoded)} 句，{len(parts[lang][0])} 个位置，KL散度平均 {parts[lang][0].mean():.5f}")
    return summarize(parts = parts)


def format_markdown(summary):
    lines = [f"模型：{summary['model']}（参考模型：{summary['reference']}）", ""]
    for title, key, first in (("replay 评测集", "replay", "组"), ("FLEURS test 原文", "fleurs", "语言")):
        if key not in summary:
            continue
        lines += [
            f"**{title}**：",
            "",
            f"| {first} | 位置数 | KL散度 平均 | 中位数 | 99 分位 | 最高概率 token 相同 % |" + (" KL损失（top-32，replay） |" if key == "replay" else ""),
            "| --- | ---: | ---: | ---: | ---: | ---: |" + (" ---: |" if key == "replay" else ""),
        ]
        for name, item in summary[key].items():
            label = name
            mean = f"{item['kl_mean']:.5f}"
            if name == "ALL":
                label = "ALL（平均为各项平均 / 按位置加权）"
                mean = f"{item['kl_mean_unweighted']:.5f} / {item['kl_mean']:.5f}"
            row = f"| {label} | {item['tokens']} | {mean} | {item['kl_median']:.5f} | {item['kl_p99']:.5f} | {100 * item['same_top1']:.2f} |"
            if key == "replay":
                top = item.get("top32_kl_loss_mean")
                if name == "ALL" and top is not None:
                    row += f" {item['top32_kl_loss_mean_unweighted']:.5f} / {top:.5f} |"
                else:
                    row += f" {top:.5f} |" if top is not None else "  |"
            lines.append(row)
        lines.append("")
    return "\n".join(lines)


def main(argv = None):
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-dir",
        required = True,
        type = Path,
        help = "融合模型目录（其中的语言模型是参考模型）",
    )
    parser.add_argument(
        "--language-model",
        default = None,
        type = Path,
        help = "全量微调检查点中的 language_model.safetensors；不给时训练后模型就是参考模型（核对用）",
    )
    parser.add_argument(
        "--replay-dir",
        default = None,
        type = Path,
        help = "回放数据目录（replay-noloop）；不给时不测 replay 评测集",
    )
    parser.add_argument(
        "--groups",
        nargs = "+",
        default = list(REPLAY_GROUPS),
        choices = REPLAY_GROUPS,
    )
    parser.add_argument("--split", default = "eval", choices = ("eval", "train"))
    parser.add_argument(
        "--replay-tokens-per-group",
        type = int,
        default = 150000,
        help = "每组取到计损失的 token 达到这个数为止（整条样本）",
    )
    parser.add_argument(
        "--seed",
        type = int,
        default = 0,
        help = "replay 评测集取样顺序的种子",
    )
    parser.add_argument(
        "--manifest-dir",
        default = None,
        type = Path,
        help = "FLEURS 评测清单目录；不给时不测 FLEURS",
    )
    parser.add_argument("--langs", nargs = "+", default = LANGS)
    parser.add_argument(
        "--limit",
        type = int,
        default = None,
        help = "FLEURS 每种语言只用前若干句（快速核对用）",
    )
    parser.add_argument(
        "--max-batch-tokens",
        type = int,
        default = 16384,
        help = "每批填充后的 token 上限",
    )
    parser.add_argument(
        "--chunk-size",
        type = int,
        default = 512,
        help = "词表投影每块的位置数",
    )
    parser.add_argument("--device", default = "cuda")
    parser.add_argument("--output-dir", required = True, type = Path)
    args = parser.parse_args(args = argv)
    if args.replay_dir is None and args.manifest_dir is None:
        parser.error("--replay-dir 与 --manifest-dir 至少给一个")

    def log(message):
        print(f"{time.strftime('%H:%M:%S')} {message}", flush = True)

    from pipeline.eval.run_eval import load_model

    start = time.perf_counter()
    ref_model, processor = load_model(model_dir = args.model_dir, projector_path = None, device = args.device)
    model = ref_model
    if args.language_model is not None:
        model, _ = load_model(
            model_dir = args.model_dir,
            projector_path = None,
            language_model_path = args.language_model,
            device = args.device,
        )
    summary = {"model": str(args.language_model or args.model_dir), "reference": str(args.model_dir)}
    if args.replay_dir is not None:
        summary["replay"] = evaluate_replay(
            ref_model = ref_model,
            model = model,
            args = args,
            log = log,
        )
        summary["replay_split"] = args.split
        summary["replay_tokens_per_group"] = args.replay_tokens_per_group
    if args.manifest_dir is not None:
        summary["fleurs"] = evaluate_fleurs(
            ref_model = ref_model,
            model = model,
            tokenizer = processor.tokenizer,
            args = args,
            log = log,
        )
    summary["seconds"] = round(number = time.perf_counter() - start, ndigits = 1)
    args.output_dir.mkdir(parents = True, exist_ok = True)
    (args.output_dir / "summary.json").write_text(data = json.dumps(obj = summary, ensure_ascii = False, indent = 1) + "\n", encoding = "utf-8")
    (args.output_dir / "summary.md").write_text(data = format_markdown(summary = summary), encoding = "utf-8")
    print(json.dumps(obj = {key: summary[key]["ALL"] for key in ("replay", "fleurs") if key in summary} | {"seconds": summary["seconds"]}), flush = True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
