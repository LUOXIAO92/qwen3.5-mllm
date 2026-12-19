"""全模态学生轨迹采样、三路循环检测与重采样，以及 DPO 参考对数概率计算（任务 #83）。

支持五种学生输入模态（text、audio、image、video、av），经 pipeline.eval.mm_vllm 调用 vLLM 树外模型
采样。遇到循环时执行三路抗重复重采样策略：
- 路径 A（16-gram 原样循环）：前退 rollback_tokens（默认 32）后，把提示与 y_{<t_fork} 直接拼接分支重采；
- 路径 B（<32k 4-gram 近似循环）：提前停下留作负例，回到原始提示 x_S 从头重采；
- 路径 C（32k + n*16k 外部判定退化）：记下前序最近一次判定为未循环的位置 prev_clean_tokens，留作负例并回到 x_S 重采。

外部重复判定模型的 URL、API Key 环境变量名与模型名只通过命令行参数传入，不在仓库代码或默认值中出现。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from pipeline.audio_anchor import (
    estimate_av_tokens,
    has_av_timing_metadata,
    resolve_audio_timestamp_interval,
)
from pipeline.eval import mm_bench, mm_local, mm_media, mm_vllm
from pipeline.eval.vllm_generate import RAW_POLICY_SAMPLING
from pipeline.eval.vllm_host import stop_ids_of
from pipeline.opd import STUDENT_MODALITIES, THINK_SEED_PREFIXES
from pipeline.opd.dpo import build_dpo_labels, pair_mask_prefixes, sequence_log_probs, validate_fork_pair
from pipeline.opd.media import build_student_inputs, move_multimodal_inputs, render_messages, validate_student_content, validate_teacher_content
from pipeline.opd.store import ArrayShardWriter, MemmapReader, read_jsonl, write_jsonl
from pipeline.replay.degeneration import degeneration_onset
from pipeline.train.checkpoint import read_language_model, read_projector
from pipeline.train.model import load_language_model, load_model, load_projector


def last_clean_checkpoint(llm_checks: list | None) -> int:
    """从外部重复判定的记录 llm_checks 中取出触发 yes 之前最后一次 verdict == 'no' 的位置（没有时为 0）。"""
    if not llm_checks:
        return 0
    clean = 0
    for check in llm_checks:
        verdict = check.get("verdict")
        if verdict == "yes":
            break
        if verdict == "no" and check.get("at") is not None:
            clean = int(check["at"])
    return clean


def classify_loop_failure(
    token_ids: list,
    loop_kind: str,
    loop_onset: int | None = None,
    llm_checks: list | None = None,
    rollback_tokens: int = 32,
) -> dict:
    """把一次循环截断归类到三路策略（A/B/C），返回路径、分叉位置、前序干净长度与前缀 token ID。"""
    ids = [int(token) for token in token_ids]
    if loop_kind == "exact":
        onset = int(loop_onset) if loop_onset is not None else degeneration_onset(ids = ids)
        if onset is None:
            onset = len(ids)
        t_fork = max(0, min(onset, len(ids)) - int(rollback_tokens))
        return {
            "path": "A",
            "t_fork": t_fork,
            "prev_clean_tokens": 0,
            "prefix_ids": ids[:t_fork],
        }
    if loop_kind == "near":
        return {
            "path": "B",
            "t_fork": 0,
            "prev_clean_tokens": 0,
            "prefix_ids": [],
        }
    if loop_kind == "llm":
        prev_clean = last_clean_checkpoint(llm_checks = llm_checks)
        if prev_clean >= len(ids):
            prev_clean = 0
        return {
            "path": "C",
            "t_fork": 0,
            "prev_clean_tokens": prev_clean,
            "prefix_ids": [],
        }
    raise ValueError(f"未知的循环类型：{loop_kind}")


def build_media_fields(content: list) -> dict:
    """提取交给 mm_vllm_worker 的多模态媒体字段。"""
    fields = {}
    images = [part["path"] for part in content if part["type"] == "image"]
    videos = [part for part in content if part["type"] == "video"]
    audios = [part["path"] for part in content if part["type"] == "audio"]
    avs = [part for part in content if part["type"] == "av"]
    if images:
        fields["images"] = [str(path) for path in images]
    if videos:
        video = videos[0]
        fields["video"] = {
            "frames": str(video["frames"]),
            "meta": mm_media.vllm_video_metadata(meta = video["meta"]),
        }
    if audios:
        fields["audio"] = str(audios[0])
    if avs:
        av = avs[0]
        if av.get("prep") is None:
            raise ValueError("vLLM av 采样需要事先准备好的 prep 字段（mm_media.prepare_av 输出）")
        fields["av"] = dict(av["prep"])
    return fields


def collect_mounts(items: list) -> list:
    """收集需要只读挂载进 vLLM 容器的媒体目录。"""
    mounts = set()
    for item in items:
        for part in item["student_content"]:
            kind = part["type"]
            if kind in ("image", "audio"):
                mounts.add(Path(part["path"]).resolve().parent)
            elif kind == "video":
                mounts.add(Path(part["frames"]).resolve().parent)
            elif kind == "av" and part.get("prep"):
                for key in ("frames", "audio"):
                    if key in part["prep"]:
                        mounts.add(Path(part["prep"][key]).resolve().parent)
    return sorted(mounts)


def rollout_mm_limits(items: list) -> dict:
    """根据本批样本包含的模态设置 vLLM limit_mm_per_prompt。"""
    limits = {"image": 0, "video": 0, "audio": 0, "av": 0}
    for item in items:
        img_count = sum(1 for part in item["student_content"] if part["type"] == "image")
        if img_count > limits["image"]:
            limits["image"] = img_count
        if any(part["type"] == "video" for part in item["student_content"]):
            limits["video"] = max(limits["video"], 1)
        if any(part["type"] == "audio" for part in item["student_content"]):
            limits["audio"] = max(limits["audio"], 1)
        if any(part["type"] == "av" for part in item["student_content"]):
            limits["video"] = max(limits["video"], 1)
            limits["av"] = max(limits["av"], 1)
    # 没有任何多模态时也留 audio = 1，避免某些引擎路径下限全为 0
    if sum(limits.values()) == 0:
        limits["audio"] = 1
    return limits


def resolve_think_prefix(item: dict) -> str:
    """当样本处于 think 模式且开启 seed_think_prefix（或显式给出 think_prefix）时，返回对应语种首行引导前缀。"""
    if not bool(item.get("thinking", False)):
        return ""
    explicit = item.get("think_prefix")
    if explicit:
        return str(explicit)
    if bool(item.get("seed_think_prefix", False)):
        lang = str(item.get("lang") or "en")
        return THINK_SEED_PREFIXES.get(lang, THINK_SEED_PREFIXES["en"])
    return ""


def build_seed_prefixes(items: list, prompter: mm_local.Prompter) -> dict[str, list[int]]:
    """在 CPU 上为开启引导前缀的思考样本编码 prefix token ID（保留在助手序列开头，训练时不标 IGNORE_INDEX）。"""
    prefixes: dict[str, list[int]] = {}
    for item in items:
        text = resolve_think_prefix(item = item)
        prefixes[item["sample_id"]] = prompter.ids(text = text) if text else []
    return prefixes


def resolve_rollout_sampling(args: argparse.Namespace) -> dict:
    """解析采样参数；开启 --raw-policy-sampling 时自动补全原始策略分布设置（含 top_k = -1）。"""
    keys = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty")
    if getattr(args, "raw_policy_sampling", False):
        resolved = {}
        for k in keys:
            val = getattr(args, k, None)
            resolved[k] = RAW_POLICY_SAMPLING[k] if val is None else val
        return resolved
    missing = [f"--{k.replace('_', '-')}" for k in keys if getattr(args, k, None) is None]
    if missing:
        raise SystemExit(f"未开启 --raw-policy-sampling 时必须显式传入：{'、'.join(missing)}")
    return {k: getattr(args, k) for k in keys}


class RolloutStateMachine:
    """纯 CPU 状态机：管理初始采样与多轮三路重采样，生成干净轨迹与救活 DPO 对。"""

    def __init__(
        self,
        items: list,
        base_prompt_ids: dict,
        max_tokens: int,
        max_resamples: int,
        rollback_tokens: int,
        seed_base: int,
        seed_step: int,
        temperature: float | None = None,
        top_p: float | None = None,
        nothink_temperature: float | None = None,
        nothink_top_p: float | None = None,
        seed_prefixes: dict | None = None,
    ):
        self.items = {item["sample_id"]: item for item in items}
        self.order = [item["sample_id"] for item in items]
        self.base_prompt_ids = {sid: list(ids) for sid, ids in base_prompt_ids.items()}
        self.max_tokens = int(max_tokens)
        self.max_resamples = int(max_resamples)
        self.rollback_tokens = int(rollback_tokens)
        self.seed_base = int(seed_base)
        self.seed_step = int(seed_step)
        self.temperature = temperature
        self.top_p = top_p
        self.nothink_temperature = nothink_temperature
        self.nothink_top_p = nothink_top_p
        self.seed_prefixes = {
            sid: [int(t) for t in ((seed_prefixes or {}).get(sid) or [])]
            for sid in self.order
        }

        self.attempt = {sid: 0 for sid in self.order}
        self.pending = {
            sid: {
                "prefix_ids": list(self.seed_prefixes[sid]),
                "seed": self._seed_for(sample_id = sid, attempt = 0),
                "max_tokens": max(1, self.max_tokens - len(self.seed_prefixes[sid])),
            }
            for sid in self.order
        }
        self.active_neg = {}
        self.clean = {}
        self.dpo_pairs = {}
        self.dropped = {}
        self.near_loop_exemptions = {sid: 0 for sid in self.order}

    def _seed_for(self, sample_id: str, attempt: int) -> int:
        base = mm_local.request_seed(rid = sample_id) + (self.seed_base - mm_local.SEED)
        return base + self.seed_step * attempt

    def has_pending(self) -> bool:
        return bool(self.pending)

    def _sampling_overrides(self, item: dict) -> dict:
        thinking = bool(item.get("thinking", False))
        overrides = {}
        temp = self.temperature if thinking or self.nothink_temperature is None else self.nothink_temperature
        top_p = self.top_p if thinking or self.nothink_top_p is None else self.nothink_top_p
        if temp is not None:
            overrides["temperature"] = float(temp)
        if top_p is not None:
            overrides["top_p"] = float(top_p)
        return overrides

    def current_requests(self) -> list:
        requests = []
        for index, sample_id in enumerate(self.order):
            if sample_id not in self.pending:
                continue
            state = self.pending[sample_id]
            item = self.items[sample_id]
            prompt_ids = self.base_prompt_ids[sample_id] + state["prefix_ids"]
            requests.append({
                "index": index,
                "sample_id": sample_id,
                "seed": state["seed"],
                "prompt_token_ids": prompt_ids,
                "max_tokens": state["max_tokens"],
                **self._sampling_overrides(item = item),
                **build_media_fields(content = item["student_content"]),
            })
        return requests

    def step(self, results_by_sample_id: dict) -> None:
        next_pending = {}
        for sample_id, state in self.pending.items():
            row = results_by_sample_id[sample_id]
            prefix_ids = state["prefix_ids"]
            seed_ids = self.seed_prefixes[sample_id]
            seed_len = len(seed_ids)
            cont_ids = [int(token) for token in (row.get("token_ids") or [])]
            full_ids = prefix_ids + cont_ids
            reason = row.get("finish_reason")
            self.near_loop_exemptions[sample_id] = self.near_loop_exemptions.get(sample_id, 0) + int(row.get("near_loop_exemptions") or 0)

            if reason == "stop" and len(full_ids) > 0:
                self.clean[sample_id] = {
                    "sample_id": sample_id,
                    "gen_ids": full_ids,
                    "seed_prefix_len": seed_len,
                    "attempts": self.attempt[sample_id] + 1,
                    "rescued_from_loop": sample_id in self.active_neg,
                    "near_loop_exemptions": self.near_loop_exemptions[sample_id],
                }
                if sample_id in self.active_neg:
                    neg = self.active_neg[sample_id]
                    pair_path = neg["path"]
                    pair_t_fork = neg["t_fork"]
                    if pair_path == "A" and len(full_ids) <= pair_t_fork:
                        # 极端情形：分叉前缀后 0 新增 token 即停止，退化为整段路径 B 避免空监督区间
                        pair_path = "B"
                        pair_t_fork = 0
                    if pair_path == "A":
                        validate_fork_pair(
                            pos_ids = full_ids,
                            neg_ids = neg["neg_ids"],
                            t_fork = pair_t_fork,
                        )
                    self.dpo_pairs[sample_id] = {
                        "sample_id": sample_id,
                        "path": pair_path,
                        "t_fork": pair_t_fork,
                        "prev_clean_tokens": neg["prev_clean_tokens"],
                        "pos_ids": full_ids,
                        "neg_ids": neg["neg_ids"],
                    }
                continue

            if reason == "loop" and len(full_ids) > 0:
                loop_kind = row.get("loop_kind")
                raw_onset = row.get("loop_onset")
                adjusted_onset = (len(prefix_ids) + int(raw_onset)) if raw_onset is not None else None
                raw_checks = row.get("llm_checks") or []
                adjusted_checks = [
                    {**check, "at": len(prefix_ids) + int(check["at"])}
                    if check.get("at") is not None else dict(check)
                    for check in raw_checks
                ]
                classified = classify_loop_failure(
                    token_ids = full_ids,
                    loop_kind = loop_kind,
                    loop_onset = adjusted_onset,
                    llm_checks = adjusted_checks,
                    rollback_tokens = self.rollback_tokens,
                )
                if classified["path"] == "A" and classified["t_fork"] < seed_len:
                    classified["t_fork"] = seed_len
                    classified["prefix_ids"] = list(seed_ids)
                prev_neg = self.active_neg.get(sample_id)
                # 若本次从已有分叉继续重采但新切点不晚于旧分叉，保留旧分叉前缀确保共享前缀不变量成立
                if prefix_ids and classified["path"] == "A" and prev_neg is not None and prev_neg["path"] == "A":
                    if classified["t_fork"] <= prev_neg["t_fork"]:
                        classified["t_fork"] = prev_neg["t_fork"]
                        classified["prefix_ids"] = list(prefix_ids)
                if classified["path"] == "A" and classified["t_fork"] >= len(full_ids):
                    classified["path"] = "B"
                    classified["t_fork"] = 0
                    classified["prefix_ids"] = []
                self.active_neg[sample_id] = {
                    "path": classified["path"],
                    "t_fork": classified["t_fork"],
                    "prev_clean_tokens": classified["prev_clean_tokens"],
                    "neg_ids": full_ids,
                    "near_loop_exemptions": self.near_loop_exemptions[sample_id],
                }
                if self.attempt[sample_id] >= self.max_resamples:
                    self.dropped[sample_id] = f"max_resamples:{loop_kind}"
                    continue
                self.attempt[sample_id] += 1
                new_prefix = classified["prefix_ids"] if classified["path"] == "A" else list(seed_ids)
                remaining = self.max_tokens - len(new_prefix)
                if remaining <= 0:
                    new_prefix = list(seed_ids)
                    remaining = max(1, self.max_tokens - seed_len)
                    self.active_neg[sample_id]["path"] = "B"
                    self.active_neg[sample_id]["t_fork"] = 0
                next_pending[sample_id] = {
                    "prefix_ids": new_prefix,
                    "seed": self._seed_for(sample_id = sample_id, attempt = self.attempt[sample_id]),
                    "max_tokens": remaining,
                }
                continue

            # finish_reason == "length" 或空输出等非 stop 状态：在允许重采次数内从头（含引导前缀）再试；
            # 若此前记有路径 A 分叉负例，因下一轮不再沿用 t_fork 前缀，须降级为整段路径 B 以保持前后缀自洽
            if self.attempt[sample_id] >= self.max_resamples:
                self.dropped[sample_id] = f"max_resamples:{reason}"
                continue
            if sample_id in self.active_neg and self.active_neg[sample_id]["path"] == "A":
                self.active_neg[sample_id]["path"] = "B"
                self.active_neg[sample_id]["t_fork"] = 0
            self.attempt[sample_id] += 1
            next_pending[sample_id] = {
                "prefix_ids": list(seed_ids),
                "seed": self._seed_for(sample_id = sample_id, attempt = self.attempt[sample_id]),
                "max_tokens": max(1, self.max_tokens - seed_len),
            }
        self.pending = next_pending


def load_rollout_manifest(path: Path) -> list:
    """读取并校验 rollout 输入清单 JSONL。"""
    items = read_jsonl(path = path)
    seen = set()
    for item in items:
        sample_id = item["sample_id"]
        if sample_id in seen:
            raise ValueError(f"清单中 sample_id 重复：{sample_id}")
        seen.add(sample_id)
        modality = item.get("modality")
        if modality is not None and modality not in STUDENT_MODALITIES:
            raise ValueError(f"{sample_id} 的 modality 无效：{modality}")
        validate_student_content(content = item["student_content"], modality = modality)
        validate_teacher_content(content = item["teacher_content"])
    return items


def build_base_prompts(items: list, prompter: mm_local.Prompter) -> dict:
    """在 CPU 上为所有样本渲染并分词初始学生提示。"""
    base_prompts = {}
    for item in items:
        text = render_messages(
            processor = prompter.processor,
            content = item["student_content"],
            thinking = bool(item.get("thinking", False)),
            system = item.get("system"),
        )
        base_prompts[item["sample_id"]] = prompter.ids(text = text)
    return base_prompts


def _prompter_label_tokens(prompter: mm_local.Prompter, label: str) -> int:
    if hasattr(prompter, "label_tokens"):
        return int(prompter.label_tokens(label = label))
    cache = getattr(prompter, "stamp_cache", None)
    if cache is None:
        return len(prompter.tokenizer.encode(text = label, add_special_tokens = False))
    if label not in cache:
        cache[label] = len(prompter.tokenizer.encode(text = label, add_special_tokens = False))
    return int(cache[label])


def _estimate_av_tokens(
    prompter: mm_local.Prompter,
    part: dict,
    audio_timestamp_interval: float | None = None,
) -> int:
    """估算 av 片段展开后的 token 数；优先复用同锚点配置的 prep.meta.av_tokens，否则按时间轴精确重算。"""
    processor = getattr(prompter, "processor", None)
    interval = (
        audio_timestamp_interval
        if audio_timestamp_interval is not None
        else getattr(processor, "audio_timestamp_interval", None)
    )
    prep = part.get("prep") or {}
    meta = prep.get("meta") if isinstance(prep, dict) else {}
    if isinstance(meta, (str, Path)):
        meta = json.loads(s = Path(meta).read_text(encoding = "utf-8"))
    meta = meta or {}
    if meta.get("av_tokens") is not None:
        if interval is None or meta.get("audio_timestamp_interval") == interval or not has_av_timing_metadata(meta = meta):
            return int(meta["av_tokens"])

    from pipeline.opd import SAMPLING_RATE

    return estimate_av_tokens(
        meta = meta,
        stamp_tokens_fn = lambda label: _prompter_label_tokens(prompter = prompter, label = label),
        audio_path = prep.get("audio") if isinstance(prep, dict) else None,
        n_window = int(getattr(processor, "audio_n_window", 50)),
        sampling_rate = SAMPLING_RATE,
        audio_timestamp_interval = interval,
        processor = processor,
    )


def _estimate_image_tokens(part: dict) -> int:
    """当 image 片段缺少顶层 tokens 时，按图片尺寸与 smart_resize 规则估算视觉 token 数。"""
    meta = part.get("meta")
    if isinstance(meta, dict) and meta.get("tokens") is not None:
        return int(meta["tokens"])
    from PIL import Image

    with Image.open(fp = part["path"]) as handle:
        target_h, target_w = mm_media.image_target_size(height = handle.height, width = handle.width)
    return mm_media.image_tokens(height = target_h, width = target_w)


def expected_prompt_len(
    prompter: mm_local.Prompter,
    ids: list,
    content: list,
    audio_timestamp_interval: float | None = None,
) -> int:
    """估算展开多模态占位符后的提示长度；缺少 duration / tokens 或切换音频时间锚点时自动重算。"""
    from pipeline.opd import SAMPLING_RATE
    from pipeline.train.data import load_audio

    processor = getattr(prompter, "processor", None)
    interval = (
        audio_timestamp_interval
        if audio_timestamp_interval is not None
        else getattr(processor, "audio_timestamp_interval", None)
    )
    normalized = []
    for part in content:
        kind = part["type"]
        if kind == "audio" and "duration" not in part:
            wave = load_audio(path = part["path"])
            normalized.append({**part, "duration": len(wave) / SAMPLING_RATE})
        elif kind == "av" and "tokens" not in part:
            normalized.append({
                **part,
                "tokens": _estimate_av_tokens(
                    prompter = prompter,
                    part = part,
                    audio_timestamp_interval = interval,
                ),
            })
        elif kind == "image" and "tokens" not in part:
            normalized.append({**part, "tokens": _estimate_image_tokens(part = part)})
        else:
            normalized.append(part)
    if audio_timestamp_interval is None:
        return prompter.expected_len(ids = ids, content = normalized)
    return prompter.expected_len(
        ids = ids,
        content = normalized,
        audio_timestamp_interval = audio_timestamp_interval,
    )


def score_dpo_ref_lp(
    pairs: list,
    items_by_id: dict,
    model_dir: Path,
    language_model: Path | None,
    projector: Path | None,
    out_dir: Path,
    chunk_size: int = 1024,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    audio_timestamp_interval: float | None = None,
) -> list:
    """用学生起点/当前检查点计算 DPO (y^+, y^-) 计损失位置上的参考对数概率，写出 .ids.i32 与 .lp.f32。"""
    out_dir = Path(out_dir)
    dpo_dir = out_dir / "dpo"
    if not pairs:
        write_jsonl(path = out_dir / "dpo_pairs.jsonl", rows = [])
        return []

    resolved_interval = resolve_audio_timestamp_interval(
        explicit = audio_timestamp_interval,
        model_dir = model_dir,
        language_model = language_model,
        projector = projector,
    )
    model, processor = load_model(
        model_dir = model_dir,
        device = device,
        dtype = dtype,
        attn_implementation = "sdpa",
        train_language_model = False,
        audio_timestamp_interval = resolved_interval,
    )
    if projector is not None:
        load_projector(model = model, state = read_projector(path = projector))
    if language_model is not None:
        load_language_model(model = model, state = read_language_model(path = language_model))
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(requires_grad = False)

    records = []
    with (
        ArrayShardWriter(directory = dpo_dir, suffix = ".ids.i32", dtype = np.int32) as id_writer,
        ArrayShardWriter(directory = dpo_dir, suffix = ".lp.f32", dtype = np.float32) as lp_writer,
        torch.inference_mode(),
    ):
        for pair in pairs:
            sample_id = pair["sample_id"]
            item = items_by_id[sample_id]
            thinking = bool(item.get("thinking", False))
            system = item.get("system")
            pos_mask_prefix, neg_mask_prefix = pair_mask_prefixes(
                path = pair["path"],
                t_fork = pair["t_fork"],
                prev_clean_tokens = pair["prev_clean_tokens"],
            )

            pos_inputs, pos_prompt_len = build_student_inputs(
                processor = processor,
                content = item["student_content"],
                thinking = thinking,
                gen_ids = pair["pos_ids"],
                system = system,
            )
            _, pos_loss_index, pos_loss_targets = build_dpo_labels(
                prompt_len = pos_prompt_len,
                gen_ids = pair["pos_ids"],
                mask_prefix = pos_mask_prefix,
            )
            pos_moved = move_multimodal_inputs(inputs = pos_inputs, device = device, float_dtype = dtype)
            pos_lp = sequence_log_probs(
                model = model,
                inputs = pos_moved,
                loss_index = pos_loss_index.to(device = device),
                loss_targets = pos_loss_targets.to(device = device),
                chunk_size = chunk_size,
            ).cpu().numpy()
            del pos_moved, pos_inputs

            neg_inputs, neg_prompt_len = build_student_inputs(
                processor = processor,
                content = item["student_content"],
                thinking = thinking,
                gen_ids = pair["neg_ids"],
                system = system,
            )
            _, neg_loss_index, neg_loss_targets = build_dpo_labels(
                prompt_len = neg_prompt_len,
                gen_ids = pair["neg_ids"],
                mask_prefix = neg_mask_prefix,
            )
            neg_moved = move_multimodal_inputs(inputs = neg_inputs, device = device, float_dtype = dtype)
            neg_lp = sequence_log_probs(
                model = model,
                inputs = neg_moved,
                loss_index = neg_loss_index.to(device = device),
                loss_targets = neg_loss_targets.to(device = device),
                chunk_size = chunk_size,
            ).cpu().numpy()
            del neg_moved, neg_inputs

            shard_id, pos_offset, pos_length = id_writer.append(values = pair["pos_ids"])
            _, neg_offset, neg_length = id_writer.append(values = pair["neg_ids"])
            lp_shard, pos_lp_offset, pos_lp_length = lp_writer.append(values = pos_lp)
            _, neg_lp_offset, neg_lp_length = lp_writer.append(values = neg_lp)
            if shard_id != lp_shard:
                raise RuntimeError("DPO ids 与 lp 分片编号不一致")

            records.append({
                "sample_id": sample_id,
                "path": pair["path"],
                "modality": item.get("modality"),
                "thinking": thinking,
                "student_content": item["student_content"],
                "system": system,
                "t_fork": pair["t_fork"],
                "prev_clean_tokens": pair["prev_clean_tokens"],
                "shard": shard_id,
                "pos_offset": pos_offset,
                "pos_length": pos_length,
                "pos_mask_prefix": pos_mask_prefix,
                "pos_lp_offset": pos_lp_offset,
                "pos_lp_length": pos_lp_length,
                "neg_offset": neg_offset,
                "neg_length": neg_length,
                "neg_mask_prefix": neg_mask_prefix,
                "neg_lp_offset": neg_lp_offset,
                "neg_lp_length": neg_lp_length,
            })
    write_jsonl(path = out_dir / "dpo_pairs.jsonl", rows = records)
    return records


def save_rollout_outputs(
    out_dir: Path,
    items_by_id: dict,
    state_machine: RolloutStateMachine,
) -> tuple:
    """把干净轨迹写到 raw/ 与 trajectories.jsonl，并返回待写 ref_lp 的 DPO 对列表。"""
    out_dir = Path(out_dir)
    traj_rows = []
    with ArrayShardWriter(directory = out_dir / "raw", suffix = ".ids.i32", dtype = np.int32) as writer:
        for sample_id in state_machine.order:
            if sample_id not in state_machine.clean:
                continue
            entry = state_machine.clean[sample_id]
            item = items_by_id[sample_id]
            shard, offset, length = writer.append(values = entry["gen_ids"])
            traj_rows.append({
                "sample_id": sample_id,
                "modality": item.get("modality"),
                "thinking": bool(item.get("thinking", False)),
                "student_content": item["student_content"],
                "teacher_content": item["teacher_content"],
                "system": item.get("system"),
                "teacher_system": item.get("teacher_system", item.get("system")),
                "shard": shard,
                "offset": offset,
                "length": length,
                "seed_prefix_len": entry.get("seed_prefix_len", 0),
                "attempts": entry["attempts"],
                "rescued_from_loop": entry["rescued_from_loop"],
            })
    write_jsonl(path = out_dir / "trajectories.jsonl", rows = traj_rows)
    dropped_rows = [
        {"sample_id": sid, "reason": state_machine.dropped[sid]}
        for sid in state_machine.order
        if sid in state_machine.dropped
    ]
    write_jsonl(path = out_dir / "dropped.jsonl", rows = dropped_rows)
    pairs = [
        state_machine.dpo_pairs[sid]
        for sid in state_machine.order
        if sid in state_machine.dpo_pairs
    ]
    return traj_rows, pairs


def compute_unseeded_timeline_stats(
    traj_rows: list,
    items_by_id: dict,
    clean_by_id: dict,
    tokenizer,
) -> dict:
    """统计第 5 类无前缀引导（seed_think_prefix 为假）干净轨迹在 <think> 中自主触发 1. [ 的条数与比例。"""
    total = 0
    triggered = 0
    for row in traj_rows:
        sid = row["sample_id"]
        item = items_by_id.get(sid) or {}
        is_pool5 = item.get("pool") in (5, "5") or item.get("task_group") in ("5A", "5B")
        if not is_pool5 or bool(item.get("seed_think_prefix", False)):
            continue
        entry = clean_by_id.get(sid)
        if not entry:
            continue
        total += 1
        decoded = tokenizer.decode(token_ids = entry["gen_ids"], skip_special_tokens = True)
        think_part = decoded.split("</think>", 1)[0] if "</think>" in decoded else decoded
        if "1. [" in think_part:
            triggered += 1
    return {
        "total": total,
        "triggered": triggered,
        "rate": round(number = triggered / total, ndigits = 4) if total > 0 else 0.0,
    }


def parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--manifest",
        required = True,
        type = Path,
        help = "输入样本清单 JSONL",
    )
    parser.add_argument(
        "--model-dir",
        required = True,
        type = Path,
        help = "融合模型目录",
    )
    parser.add_argument(
        "--language-model",
        default = None,
        type = Path,
        help = "language_model.safetensors（不给时用融合模型自带）",
    )
    parser.add_argument(
        "--projector",
        default = None,
        type = Path,
        help = "projector.safetensors（不给时用融合模型自带）",
    )
    parser.add_argument(
        "--ref-language-model",
        default = None,
        type = Path,
        help = "计算 DPO 参考对数概率使用的 language_model.safetensors（不给时回退 --language-model）",
    )
    parser.add_argument(
        "--ref-projector",
        default = None,
        type = Path,
        help = "计算 DPO 参考对数概率使用的 projector.safetensors（不给时回退 --projector）",
    )
    parser.add_argument(
        "--out-dir",
        required = True,
        type = Path,
        help = "输出目录（写 trajectories.jsonl、raw/、dpo_pairs.jsonl、dpo/）",
    )
    parser.add_argument(
        "--export-dir",
        required = True,
        type = Path,
        help = "vLLM 导出模型目录",
    )
    parser.add_argument(
        "--job-dir",
        required = True,
        type = Path,
        help = "vLLM 临时任务目录",
    )
    parser.add_argument(
        "--docker-home",
        default = None,
        type = Path,
        help = "vLLM 容器 HOME 缓存目录（使用 --vllm-python 原生模式时可省略）",
    )
    parser.add_argument("--image", default = "vllm/vllm-openai:nightly-x86_64", help = "vLLM Docker 镜像")
    parser.add_argument(
        "--vllm-python",
        default = None,
        type = Path,
        help = "可选原生 vLLM 虚拟环境 Python 路径（如 Colab $WORK_DIR/envs/mllm-vllm/bin/python，传入时跳过 Docker）",
    )
    parser.add_argument("--keep-export", action = "store_true", help = "完成后保留导出目录")
    parser.add_argument("--keep-job", action = "store_true", help = "完成后保留任务目录")
    parser.add_argument(
        "--audio-timestamp-interval",
        default = None,
        type = float,
        help = "显式覆盖音频时间锚点间隔（秒）；不给时自动从检查点 / train_config.json / model_dir 读取",
    )

    # 采样与三路重采样参数
    parser.add_argument(
        "--max-tokens",
        required = True,
        type = int,
        help = "单条生成上限",
    )
    parser.add_argument(
        "--raw-policy-sampling",
        action = "store_true",
        help = "使用原始策略分布采样（T=1.0, top_p=1.0, top_k=-1, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0）",
    )
    parser.add_argument("--temperature", default = None, type = float)
    parser.add_argument("--top-p", default = None, type = float)
    parser.add_argument(
        "--nothink-temperature",
        type = float,
        default = None,
        help = "非思考样本（thinking == False）使用的采样温度，未给时沿用 --temperature",
    )
    parser.add_argument(
        "--nothink-top-p",
        type = float,
        default = None,
        help = "非思考样本（thinking == False）使用的 top_p，未给时沿用 --top-p",
    )
    parser.add_argument("--top-k", default = None, type = int)
    parser.add_argument("--min-p", default = None, type = float)
    parser.add_argument("--presence-penalty", default = None, type = float)
    parser.add_argument("--repetition-penalty", default = None, type = float)
    parser.add_argument(
        "--max-resamples",
        type = int,
        default = 4,
        help = "单条最大重采次数（默认 4）",
    )
    parser.add_argument(
        "--rollback-tokens",
        type = int,
        default = 32,
        help = "路径 A 16-gram 原样循环回退 token 数（默认 32）",
    )
    parser.add_argument(
        "--loop-check-every",
        type = int,
        default = 512,
        help = "生成中循环检测间隔 token 数",
    )
    parser.add_argument(
        "--loop-near-wait",
        type = int,
        default = 1024,
        help = "路径 B 近似循环判出后等待 token 数",
    )
    parser.add_argument("--seed-base", type = int, default = mm_bench.SEED)
    parser.add_argument("--seed-step", type = int, default = 10000)

    # 外部重复判定（URL、API Key 环境变量名与模型名只通过命令行传入，不设任何默认值）
    parser.add_argument("--llm-repeat-detection", action = "store_true")
    parser.add_argument("--llm-base-url", default = None, help = "外部重复判定服务 OpenAI 兼容 URL")
    parser.add_argument("--llm-api-key-env", default = None, help = "存放外部重复判定 API Key 的环境变量名")
    parser.add_argument("--llm-model", default = None, help = "外部重复判定模型名称")
    parser.add_argument("--llm-reasoning-effort", default = None)
    parser.add_argument("--llm-prompt-version", type = int, default = None)
    parser.add_argument("--llm-start", type = int, default = 32768)
    parser.add_argument("--llm-every", type = int, default = 16384)
    parser.add_argument("--llm-workers", type = int, default = 8)

    # vLLM 引擎资源与 ref_lp
    parser.add_argument("--gpu-memory-utilization", type = float, default = 0.8)
    parser.add_argument("--max-num-seqs", type = int, default = 128)
    parser.add_argument("--max-num-batched-tokens", type = int, default = 16384)
    parser.add_argument("--max-inflight", type = int, default = 16)
    parser.add_argument("--inflight-factor", type = float, default = 1.25)
    parser.add_argument("--loss-chunk-size", type = int, default = 1024)
    parser.add_argument("--skip-ref-lp", action = "store_true", help = "跳过 DPO 参考对数概率计算")
    parser.add_argument("--dry-run", action = "store_true", help = "只做 CPU 清单解析与请求构造预览")
    return parser.parse_args(args = argv)


def run_rollout(args: argparse.Namespace, log = print) -> dict:
    if args.llm_repeat_detection and (not args.llm_base_url or not args.llm_model):
        raise SystemExit("--llm-repeat-detection 必须同时通过命令行传入 --llm-base-url 和 --llm-model。")

    items = load_rollout_manifest(path = args.manifest)
    if not items:
        raise SystemExit("rollout 输入清单为空。")
    items_by_id = {item["sample_id"]: item for item in items}
    sampling = resolve_rollout_sampling(args = args)
    interval = resolve_audio_timestamp_interval(
        explicit = getattr(args, "audio_timestamp_interval", None),
        model_dir = args.model_dir,
        language_model = args.language_model,
        projector = args.projector,
    )
    if interval is None:
        prompter = mm_local.Prompter(model_dir = args.model_dir)
    else:
        prompter = mm_local.Prompter(
            model_dir = args.model_dir,
            audio_timestamp_interval = interval,
        )
    base_prompts = build_base_prompts(items = items, prompter = prompter)
    seed_prefixes = build_seed_prefixes(items = items, prompter = prompter)

    state_machine = RolloutStateMachine(
        items = items,
        base_prompt_ids = base_prompts,
        max_tokens = args.max_tokens,
        max_resamples = args.max_resamples,
        rollback_tokens = args.rollback_tokens,
        seed_base = args.seed_base,
        seed_step = args.seed_step,
        temperature = sampling["temperature"],
        top_p = sampling["top_p"],
        nothink_temperature = args.nothink_temperature,
        nothink_top_p = args.nothink_top_p,
        seed_prefixes = seed_prefixes,
    )

    if args.dry_run:
        requests = state_machine.current_requests()
        summary = {
            "dry_run": True,
            "samples": len(items),
            "initial_requests": len(requests),
            "mm_limits": rollout_mm_limits(items = items),
        }
        log(json.dumps(obj = summary, ensure_ascii = False))
        return summary

    export_dir = mm_vllm.prepare_export(
        model_dir = args.model_dir,
        export_dir = args.export_dir,
        language_model = args.language_model,
        projector = args.projector,
        log = log,
        audio_timestamp_interval = interval,
    )
    limits = rollout_mm_limits(items = items)
    mounts = collect_mounts(items = items)
    stop_ids = stop_ids_of(tokenizer = prompter.tokenizer)
    has_unprofiled = any(
        any(part["type"] in ("audio", "av") for part in item["student_content"])
        for item in items
    )

    llm_bridge = None
    if args.llm_repeat_detection:
        api_key = os.environ.get(args.llm_api_key_env) if args.llm_api_key_env else None
        llm_bridge = {
            "base_url": args.llm_base_url,
            "model": args.llm_model,
            "api_key": api_key,
            "reasoning_effort": args.llm_reasoning_effort,
            "workers": args.llm_workers,
            **({"prompt_version": args.llm_prompt_version} if args.llm_prompt_version is not None else {}),
        }

    try:
        round_idx = 0
        while state_machine.has_pending():
            requests = state_machine.current_requests()
            max_prompt = max(
                expected_prompt_len(
                    prompter = prompter,
                    ids = req["prompt_token_ids"],
                    content = items_by_id[req["sample_id"]]["student_content"],
                    audio_timestamp_interval = interval,
                )
                for req in requests
            )
            settings = {
                "max_tokens": args.max_tokens,
                "stop_token_ids": stop_ids,
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "max_model_len": min(262144, max_prompt + args.max_tokens + 32),
                "max_num_seqs": args.max_num_seqs,
                "max_num_batched_tokens": args.max_num_batched_tokens,
                "inflight_factor": args.inflight_factor,
                "max_inflight": args.max_inflight,
                "seed": args.seed_base,
                "log_every": 30.0,
                "limit_mm_per_prompt": limits,
                "mm_processor_kwargs": {"cap_pixels_per_frame": True} if limits["video"] > 0 else {},
                "skip_mm_profiling": has_unprofiled or limits["audio"] > 0 or limits["av"] > 0,
                "return_prompt_ids": False,
                "loop_check_every": args.loop_check_every,
                "loop_near_wait": args.loop_near_wait,
                "temperature": sampling["temperature"],
                "top_p": sampling["top_p"],
                "top_k": sampling["top_k"],
                "min_p": sampling["min_p"],
                "presence_penalty": sampling["presence_penalty"],
                "repetition_penalty": sampling["repetition_penalty"],
            }
            if args.llm_repeat_detection:
                settings["llm_repeat"] = {"start": args.llm_start, "every": args.llm_every}
            round_job_dir = Path(args.job_dir) / f"round-{round_idx}"
            round_job_dir.parent.mkdir(parents = True, exist_ok = True)
            docker_home = (
                Path(args.docker_home)
                if args.docker_home is not None
                else (Path(args.job_dir) / "vllm-home")
            )
            results, _ = mm_vllm.run_mm_job(
                model_path = export_dir,
                requests = requests,
                settings = settings,
                job_dir = round_job_dir,
                home = docker_home,
                mounts = mounts,
                kind = f"opd-r{round_idx}",
                label = "student",
                log = log,
                image = args.image,
                keep_job = args.keep_job,
                llm_bridge = llm_bridge,
                vllm_python = args.vllm_python,
            )
            by_sid = {req["sample_id"]: results[req["index"]] for req in requests}
            state_machine.step(results_by_sample_id = by_sid)
            log(
                f"[rollout 第 {round_idx} 轮] 完成 {len(state_machine.clean)}/{len(items)}，"
                f"DPO 对 {len(state_machine.dpo_pairs)}，待重采 {len(state_machine.pending)}，丢弃 {len(state_machine.dropped)}",
            )
            round_idx += 1
    finally:
        if not args.keep_export and Path(export_dir).exists():
            mm_vllm.remove_export(export_dir = export_dir, log = log)

    traj_rows, pairs = save_rollout_outputs(
        out_dir = args.out_dir,
        items_by_id = items_by_id,
        state_machine = state_machine,
    )
    if not args.skip_ref_lp:
        ref_language_model = args.ref_language_model if args.ref_language_model is not None else args.language_model
        ref_projector = args.ref_projector if args.ref_projector is not None else args.projector
        dpo_records = score_dpo_ref_lp(
            pairs = pairs,
            items_by_id = items_by_id,
            model_dir = args.model_dir,
            language_model = ref_language_model,
            projector = ref_projector,
            out_dir = args.out_dir,
            chunk_size = args.loss_chunk_size,
            audio_timestamp_interval = interval,
        )
    else:
        dpo_records = []
    unseeded_timeline = compute_unseeded_timeline_stats(
        traj_rows = traj_rows,
        items_by_id = items_by_id,
        clean_by_id = state_machine.clean,
        tokenizer = prompter.tokenizer,
    )
    summary = {
        "total": len(items),
        "clean": len(traj_rows),
        "rescued": sum(1 for row in traj_rows if row["rescued_from_loop"]),
        "dpo_pairs": len(dpo_records),
        "dropped": len(state_machine.dropped),
        "unseeded_timeline": unseeded_timeline,
    }
    (Path(args.out_dir) / "rollout_summary.json").write_text(
        data = json.dumps(obj = summary, ensure_ascii = False, indent = 2) + "\n",
        encoding = "utf-8",
    )
    log(json.dumps(obj = summary, ensure_ascii = False))
    return summary


def main(argv: list | None = None) -> int:
    args = parse_args(argv = argv)

    def log(message):
        print(f"{time.strftime('%H:%M:%S')} {message}", flush = True)

    run_rollout(args = args, log = log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
