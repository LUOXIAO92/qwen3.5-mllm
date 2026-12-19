"""特权教师预填充打分：加载无音频参考模型，拼接学生生成 token ID，单次前向写出 Top-32 分布（任务 #83）。

教师提示 x_T 只允许 text、image、video（如音视频题目在教师侧转为视频+转写文字），绝不接入音频。
学生生成的助手轮 token ID 直接拼接在 x_T 的提示 token ID 之后，不经过解码与重分词。
输出格式与 pipeline/replay/teacher.py 完全兼容：
    teacher/shard-<编号>.top_ids.i32
    teacher/shard-<编号>.top_lp.f16
    teacher/shard-<编号>.lse.f32
    teacher/shard-<编号>.lp.f32
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pipeline.opd.media import build_teacher_inputs, content_has_vision, model_hidden_states, move_multimodal_inputs
from pipeline.opd.store import MemmapReader, read_jsonl, teacher_suffixes_for_k
from pipeline.replay.teacher import TOP, teacher_paths
from pipeline.tokenizer_fix import check_tokenizer


def score_hidden_head(
    states: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    head_chunk: int = 4096,
    top_k: int = TOP,
) -> tuple:
    """在隐状态 states [T, H] 上分块做词表投影（bfloat16 输入、float32 logits），返回 Top-K 与全词表归一化统计。"""
    outputs = []
    with torch.inference_mode():
        for start in range(0, states.shape[0], head_chunk):
            chunk = states[start: start + head_chunk]
            if chunk.device.type == "cuda" and chunk.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16:
                logits = torch.mm(input = chunk, mat2 = weight.t(), out_dtype = torch.float32)
            else:
                logits = F.linear(input = chunk, weight = weight).float()
            lse = torch.logsumexp(input = logits, dim = -1)
            top = torch.topk(input = logits, k = top_k, dim = -1)
            target_logit = logits.gather(dim = 1, index = targets[start: start + head_chunk, None])[:, 0]
            outputs.append((
                top.indices.int(),
                (top.values - lse[:, None]).half(),
                lse,
                target_logit - lse,
            ))
            del logits
    return tuple(torch.cat(tensors = [part[k] for part in outputs]).cpu().numpy() for k in range(4))


def load_teacher_model(
    model_dir: Path,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    need_vision: bool = True,
):
    """加载特权教师模型（原始 Qwen3.5-2B 或保留未训练视觉+语言权重的模型目录），绝不使用音频模块。"""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(
        pretrained_model_name_or_path = str(model_dir),
        trust_remote_code = True,
    )
    check_tokenizer(tokenizer = processor, source = model_dir)
    model = AutoModelForImageTextToText.from_pretrained(
        pretrained_model_name_or_path = str(model_dir),
        trust_remote_code = True,
        dtype = dtype,
        attn_implementation = "sdpa",
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(requires_grad = False)
    inner = model.model
    if getattr(inner, "audio_tower", None) is not None:
        inner.audio_tower.to(device = "cpu")
    if getattr(inner, "audio_projector", None) is not None:
        inner.audio_projector.to(device = "cpu")
    if getattr(inner, "visual", None) is not None:
        inner.visual.to(device = device if need_vision else "cpu")
    inner.language_model.to(device = device)
    model.lm_head.to(device = device)
    return model, processor


def score_trajectories(
    opd_dir: Path,
    model,
    processor,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    head_chunk: int = 4096,
    model_name: str = "teacher",
    top_k: int = TOP,
) -> dict:
    """对 opd_dir/trajectories.jsonl 中的干净轨迹计算参考教师 Top-K（默认 32，支持 64），写出 teacher/ 分片。"""
    opd_dir = Path(opd_dir)
    rows = read_jsonl(path = opd_dir / "trajectories.jsonl")
    if not rows:
        raise SystemExit(f"{opd_dir / 'trajectories.jsonl'} 中没有轨迹可打分。")

    resolved_k = int(top_k)
    suffixes = teacher_suffixes_for_k(top_k = resolved_k)
    bytes_per_token = sum(
        int(width) * int(np.dtype(np_dtype).itemsize)
        for _, np_dtype, width in suffixes.values()
    )

    teacher_dir = opd_dir / "teacher"
    teacher_dir.mkdir(parents = True, exist_ok = True)
    raw_dir = opd_dir / "raw"
    shards = sorted({int(row["shard"]) for row in rows})
    for number in shards:
        raw_path = raw_dir / f"shard-{number:05d}.ids.i32"
        n_tokens = raw_path.stat().st_size // 4
        for name, path in teacher_paths(teacher_dir = teacher_dir, number = number).items():
            _, np_dtype, width = suffixes[name]
            size = n_tokens * width * np.dtype(np_dtype).itemsize
            with open(file = path, mode = "wb") as handle:
                handle.truncate(size)

    reader = MemmapReader(root = opd_dir)
    outputs = {}
    for number in shards:
        arrays = {}
        for name, path in teacher_paths(teacher_dir = teacher_dir, number = number).items():
            _, np_dtype, width = suffixes[name]
            data = np.memmap(filename = path, dtype = np_dtype, mode = "r+")
            arrays[name] = data.reshape(-1, width) if width > 1 else data
        outputs[number] = arrays

    meta = {
        "top_k": resolved_k,
        "files": {
            name: {"suffix": suffix, "dtype": np.dtype(np_dtype).name, "width": width}
            for name, (suffix, np_dtype, width) in suffixes.items()
        },
        "bytes_per_token": bytes_per_token,
        "top_lp": "logit - lse，按概率从高到低",
        "model": model_name,
        "dtype": "bfloat16 前向，输出层 bfloat16 输入、float32 输出",
    }
    (teacher_dir / "meta.json").write_text(
        data = json.dumps(obj = meta, ensure_ascii = False, indent = 2) + "\n",
        encoding = "utf-8",
    )

    total_tokens = 0
    progress_rows = []
    with torch.inference_mode():
        for row in rows:
            shard = int(row["shard"])
            offset = int(row["offset"])
            length = int(row["length"])
            gen_ids = reader.raw_ids(shard = shard, offset = offset, length = length)
            inputs, _, loss_index, loss_targets = build_teacher_inputs(
                processor = processor,
                content = row["teacher_content"],
                thinking = bool(row.get("thinking", False)),
                gen_ids = gen_ids,
                system = row.get("teacher_system"),
            )
            moved = move_multimodal_inputs(inputs = inputs, device = device, float_dtype = dtype)
            hidden_states = model_hidden_states(model = model, inputs = moved)
            pred_states = hidden_states.index_select(dim = 0, index = loss_index.to(device = device))
            top_ids, top_lp, lse, lp = score_hidden_head(
                states = pred_states,
                targets = loss_targets.to(device = device),
                weight = model.lm_head.weight,
                head_chunk = head_chunk,
                top_k = resolved_k,
            )
            arrays = outputs[shard]
            arrays["top_ids"][offset: offset + length] = top_ids
            arrays["top_lp"][offset: offset + length] = top_lp
            arrays["lse"][offset: offset + length] = lse
            arrays["lp"][offset: offset + length] = lp
            total_tokens += length
            progress_rows.append({"sample_ids": [row["sample_id"]]})
            del moved, hidden_states, pred_states

    for arrays in outputs.values():
        for data in arrays.values():
            data.flush()
    (teacher_dir / "progress.jsonl").write_text(
        data = "".join(json.dumps(obj = item, ensure_ascii = False) + "\n" for item in progress_rows),
        encoding = "utf-8",
    )
    return {"samples": len(rows), "tokens": total_tokens}


def parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--teacher-model",
        required = True,
        type = Path,
        help = "参考模型目录（原始 Qwen3.5-2B 或融合模型原版）",
    )
    parser.add_argument(
        "--opd-dir",
        required = True,
        type = Path,
        help = "rollout 输出目录（含 trajectories.jsonl 与 raw/）",
    )
    parser.add_argument(
        "--head-chunk",
        type = int,
        default = 4096,
        help = "输出层分块位置数",
    )
    parser.add_argument(
        "--top-k",
        type = int,
        default = TOP,
        help = "教师保存的 Top-K logits 宽度（默认 32，#85 在线蒸馏用 64）",
    )
    parser.add_argument(
        "--device",
        default = "cuda",
        choices = ("cuda", "cpu"),
    )
    return parser.parse_args(args = argv)


def main(argv: list | None = None) -> int:
    args = parse_args(argv = argv)
    rows = read_jsonl(path = args.opd_dir / "trajectories.jsonl")
    need_vision = any(content_has_vision(content = row["teacher_content"]) for row in rows)
    run_dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    start = time.perf_counter()
    model, processor = load_teacher_model(
        model_dir = args.teacher_model,
        device = args.device,
        dtype = run_dtype,
        need_vision = need_vision,
    )
    stats = score_trajectories(
        opd_dir = args.opd_dir,
        model = model,
        processor = processor,
        device = args.device,
        dtype = run_dtype,
        head_chunk = args.head_chunk,
        model_name = args.teacher_model.name,
        top_k = int(args.top_k),
    )
    stats["top_k"] = int(args.top_k)
    stats["seconds"] = round(number = time.perf_counter() - start, ndigits = 2)
    print(json.dumps(obj = stats, ensure_ascii = False), flush = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
