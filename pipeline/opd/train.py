"""OPD（rkl32 带尾部桶）与三路抗重复 DPO 联合小轮次训练（任务 #83）。

特性：
- 从融合模型（--model-dir）与起点检查点（--init-checkpoint，例如 #80 checkpoint-0317483）加载，
  冻结音频塔与视觉塔，同时训练 audio_projector（float32）与语言模型（bfloat16 计算）。
- 完整支持梯度检查点（--gradient-checkpointing / --checkpoint-layers）、激活值卸载（--offload-activations）、
  优化器主机卸载（--offload-optimizer）、流式层交换（--lm-blocks-to-swap）、HostAdamW 梯度累加与断点续训。
- 单步内按微批累计 OPD（rkl32 / kl32 / ntp）与抗重复 DPO（路径 A Fork-DPO、路径 B 4-gram 重启、
  路径 C 32k+n*16k 窗口掩码，双微批精确链式反传支持 81,920 token 长负样本）。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from pipeline.audio_anchor import resolve_audio_timestamp_interval
from pipeline.opd import OPD_LOSSES, OPD_LOSS_TO_TOPK
from pipeline.opd.dpo import build_dpo_labels, dpo_dual_microbatch_step, pair_mask_prefixes, validate_fork_pair
from pipeline.opd.media import (
    build_student_inputs,
    content_has_vision,
    model_hidden_states,
    move_multimodal_inputs,
)
from pipeline.opd.store import MemmapReader, read_jsonl
from pipeline.train import lora, muon, precision
from pipeline.train.checkpoint import (
    STATE_FILE,
    latest_checkpoint,
    read_language_model,
    read_projector,
    save_checkpoint,
)
from pipeline.train.master import DirectWeights, MasterWeights
from pipeline.train.model import (
    LANGUAGE_MODEL_PREFIXES,
    PROJECTOR_PREFIX,
    frozen_fingerprint,
    language_model_parameters,
    linear_cross_entropy,
    linear_reverse_top_kl,
    linear_top_kl,
    load_language_model,
    load_model,
    load_projector,
    projector_parameters,
)
from pipeline.train.optimize import add_arguments as add_optimize_arguments
from pipeline.train.optimize import apply as apply_optimizations
from pipeline.train.optimize import options_from_args
from pipeline.train.placement import LanguageModelUpdate
from pipeline.train.progress import Progress
from pipeline.train.train import (
    EXIT_STOPPED,
    HOST_RNG_KEY,
    host_rss_bytes,
    lr_lambda_factory,
    make_optimizer,
    peak_lrs,
    restore_rng_state,
    rng_state,
)

RESUME_KEYS = (
    "opd_dir",
    "ce_dir",
    "dpo_dir",
    "opd_loss",
    "opd_kl_tail",
    "opd_weight",
    "ce_weight",
    "dpo_beta",
    "dpo_weight",
    "opd_batch_size",
    "ce_batch_size",
    "dpo_per_step",
    "lr",
    "language_model_lr",
    "min_lr_ratio",
    "warmup_steps",
    "max_steps",
    "weight_decay",
    "max_grad_norm",
    "seed",
    "audio_timestamp_interval",
    *precision.KEYS,
    *muon.KEYS,
)
_OPTIONAL_RESUME_DEFAULTS = {
    "ce_dir": None,
    "ce_weight": 1.0,
    "ce_batch_size": 0,
}
NEW_ROUND_SKIP_RESUME_KEYS = frozenset({"opd_dir", "dpo_dir", "dpo_per_step"})
RUN_ONLY_KEYS = (
    "resume",
    "new_round",
    "stop_after_minutes",
    "stop_at_step",
    "device",
    "ce_eval_dir",
    "eval_every",
)


def validate_resume_config(saved_cfg: dict, config: dict, new_round: bool = False) -> list:
    """核对续训配置；开启 --new-round 时跳过 opd_dir、dpo_dir、dpo_per_step 三项（保留固定 ce_dir 连续遍历）。"""
    skip = NEW_ROUND_SKIP_RESUME_KEYS if new_round else frozenset()
    mismatches = []
    for key in RESUME_KEYS:
        if key in skip:
            continue
        if key in _OPTIONAL_RESUME_DEFAULTS and key not in saved_cfg:
            saved_val = _OPTIONAL_RESUME_DEFAULTS[key]
        else:
            saved_val = saved_cfg.get(key)
        if saved_val != config.get(key):
            mismatches.append(key)
    return mismatches


def build_round_samplers(
    opd_size: int,
    dpo_size: int,
    seed: int,
    step: int,
    new_round: bool,
    trainer_state: dict | None,
) -> tuple:
    """构造 OPD 与 DPO 抽样游标；--new-round 续训时用 831 + step / 832 + step 从 cursor = 0 打乱采样。"""
    if trainer_state is not None and new_round:
        return (
            CursorSampler(size = opd_size, seed = seed, stream_id = 831 + int(step)),
            CursorSampler(size = dpo_size, seed = seed, stream_id = 832 + int(step)),
        )
    opd_sampler = CursorSampler(size = opd_size, seed = seed, stream_id = 831)
    dpo_sampler = CursorSampler(size = dpo_size, seed = seed, stream_id = 832)
    if trainer_state is not None:
        opd_sampler.load_state_dict(state = trainer_state["opd_sampler"])
        dpo_sampler.load_state_dict(state = trainer_state["dpo_sampler"])
    return opd_sampler, dpo_sampler


def build_ce_sampler(
    ce_size: int,
    seed: int,
    trainer_state: dict | None,
) -> CursorSampler:
    """构造离线硬标签 CE 抽样游标；即使跨 --new-round 续训也保持 epoch/cursor 连续无放回遍历。"""
    ce_sampler = CursorSampler(size = ce_size, seed = seed, stream_id = 833)
    if trainer_state is not None and "ce_sampler" in trainer_state and ce_size > 0:
        ce_sampler.load_state_dict(state = trainer_state["ce_sampler"])
    return ce_sampler


class CursorSampler:
    """确定性按轮次打乱并取样，状态可序列化保存于 trainer_state.pt。"""

    def __init__(self, size: int, seed: int, stream_id: int):
        self.size = int(size)
        self.seed = int(seed)
        self.stream_id = int(stream_id)
        self.epoch = 0
        self.cursor = 0
        self._order = None

    def _ensure_order(self) -> np.ndarray:
        if self._order is None:
            rng = np.random.default_rng(seed = [self.seed, self.stream_id, self.epoch])
            self._order = rng.permutation(self.size)
        return self._order

    def next_indices(self, count: int) -> list:
        if self.size == 0 or count <= 0:
            return []
        picked = []
        for _ in range(count):
            order = self._ensure_order()
            picked.append(int(order[self.cursor]))
            self.cursor += 1
            if self.cursor >= self.size:
                self.epoch += 1
                self.cursor = 0
                self._order = None
        return picked

    def state_dict(self) -> dict:
        return {"size": self.size, "epoch": self.epoch, "cursor": self.cursor}

    def load_state_dict(self, state: dict) -> None:
        if int(state["size"]) != self.size:
            raise ValueError(f"续训数据集大小不一致：保存 {state['size']}，当前 {self.size}")
        self.epoch = int(state["epoch"])
        self.cursor = int(state["cursor"])
        self._order = None


def _load_trajectory_source(source: Path | None) -> tuple[Path | None, list[dict], MemmapReader | None]:
    if source is None:
        return None, [], None
    src_path = Path(source)
    if src_path.is_file():
        root_dir = src_path.parent
        rows = read_jsonl(path = src_path)
    else:
        root_dir = src_path
        traj_path = root_dir / "trajectories.jsonl"
        rollout_path = root_dir / "rollout.jsonl"
        if traj_path.is_file():
            rows = read_jsonl(path = traj_path)
        else:
            rows = read_jsonl(path = rollout_path)
    return root_dir, rows, MemmapReader(root = root_dir)


class OPDDPODataset:
    """按需从磁盘分片或 JSONL 轨迹清单读取在线 OPD（含 Top-32/Top-64）、离线硬标签 CE 与 DPO 偏好对。"""

    def __init__(
        self,
        opd_dir: Path | None,
        dpo_dir: Path | None,
        opd_loss: str,
        ce_dir: Path | None = None,
        ce_eval_dir: Path | None = None,
    ):
        self.opd_dir, self.opd_rows, self.opd_reader = _load_trajectory_source(source = opd_dir)
        self.ce_dir, self.ce_rows, self.ce_reader = _load_trajectory_source(source = ce_dir)
        self.ce_eval_dir, self.ce_eval_rows, self.ce_eval_reader = _load_trajectory_source(source = ce_eval_dir)
        self.dpo_rows = []
        self.dpo_reader = None
        if dpo_dir is not None:
            self.dpo_dir = Path(dpo_dir)
            self.dpo_rows = read_jsonl(path = self.dpo_dir / "dpo_pairs.jsonl")
            self.dpo_reader = MemmapReader(root = self.dpo_dir)
        self.opd_loss = opd_loss

    def has_vision(self) -> bool:
        for group in (self.opd_rows, self.ce_rows, self.ce_eval_rows, self.dpo_rows):
            if any(content_has_vision(content = row["student_content"]) for row in group):
                return True
        return False

    @staticmethod
    def _extract_base_item(row: dict, reader: MemmapReader | None) -> dict:
        if row.get("gen_ids") is not None:
            gen_ids = [int(token) for token in row["gen_ids"]]
        else:
            assert reader is not None
            gen_ids = reader.raw_ids(
                shard = row["shard"],
                offset = row["offset"],
                length = row["length"],
            )
        return {
            "sample_id": row["sample_id"],
            "modality": str(row.get("modality") or ""),
            "thinking": bool(row.get("thinking", False)),
            "student_content": row["student_content"],
            "system": row.get("system"),
            "prompt_format": str(row.get("prompt_format") or "chat"),
            "gen_ids": gen_ids,
        }

    def get_opd(self, index: int) -> dict:
        row = self.opd_rows[index]
        item = self._extract_base_item(row = row, reader = self.opd_reader)
        if self.opd_loss in OPD_LOSS_TO_TOPK:
            assert self.opd_reader is not None
            req_k = OPD_LOSS_TO_TOPK[self.opd_loss]
            teacher = self.opd_reader.teacher_slice(
                shard = row["shard"],
                offset = row["offset"],
                length = row["length"],
                top_k = req_k,
            )
            item["teacher_ids"] = teacher["top_ids"]
            item["teacher_lp"] = teacher["top_lp"]
        return item

    def get_ce(self, index: int) -> dict:
        return self._extract_base_item(row = self.ce_rows[index], reader = self.ce_reader)

    def get_ce_eval(self, index: int) -> dict:
        return self._extract_base_item(row = self.ce_eval_rows[index], reader = self.ce_eval_reader)

    def get_dpo(self, index: int) -> dict:
        row = self.dpo_rows[index]
        shard = int(row["shard"])
        pos_ids = self.dpo_reader.dpo_ids(shard = shard, offset = row["pos_offset"], length = row["pos_length"])
        neg_ids = self.dpo_reader.dpo_ids(shard = shard, offset = row["neg_offset"], length = row["neg_length"])
        pos_ref_lp = self.dpo_reader.dpo_lp(shard = shard, offset = row["pos_lp_offset"], length = row["pos_lp_length"])
        neg_ref_lp = self.dpo_reader.dpo_lp(shard = shard, offset = row["neg_lp_offset"], length = row["neg_lp_length"])
        path = row["path"]
        t_fork = int(row.get("t_fork", 0))
        prev_clean = int(row.get("prev_clean_tokens", 0))
        if path == "A":
            validate_fork_pair(pos_ids = pos_ids, neg_ids = neg_ids, t_fork = t_fork)
        pos_mask_prefix, neg_mask_prefix = pair_mask_prefixes(
            path = path,
            t_fork = t_fork,
            prev_clean_tokens = prev_clean,
        )
        return {
            "sample_id": row["sample_id"],
            "path": path,
            "thinking": bool(row.get("thinking", False)),
            "student_content": row["student_content"],
            "system": row.get("system"),
            "pos_ids": pos_ids,
            "neg_ids": neg_ids,
            "pos_ref_lp": pos_ref_lp,
            "neg_ref_lp": neg_ref_lp,
            "pos_mask_prefix": pos_mask_prefix,
            "neg_mask_prefix": neg_mask_prefix,
        }


def compute_opd_item_loss(
    model,
    moved_inputs: dict,
    prompt_len: int,
    gen_ids: list,
    opd_loss: str,
    kl_tail: bool,
    chunk_size: int,
    loss_impl: str,
    teacher_ids: torch.Tensor | None = None,
    teacher_lp: torch.Tensor | None = None,
    forward_context = None,
) -> tuple:
    """计算单条 OPD 轨迹在助手生成位置上的逐 token 损失、NLL 与准确率。"""
    import contextlib

    device = moved_inputs["input_ids"].device
    length = len(gen_ids)
    targets = torch.arange(
        prompt_len,
        prompt_len + length,
        device = device,
        dtype = torch.long,
    )
    loss_index = targets - 1
    loss_targets = torch.tensor(data = gen_ids, device = device, dtype = torch.long)

    context = forward_context() if forward_context is not None else contextlib.nullcontext()
    with context:
        hidden_states = model_hidden_states(model = model, inputs = moved_inputs)
        flat = hidden_states.index_select(dim = 0, index = loss_index)
        weight = model.lm_head.weight
        if opd_loss == "ntp":
            losses, correct = linear_cross_entropy(
                hidden_states = flat,
                weight = weight,
                targets = loss_targets,
                chunk_size = chunk_size,
                impl = loss_impl,
            )
            return losses, losses.detach(), correct
        if opd_loss in ("kl32", "kl64"):
            return linear_top_kl(
                hidden_states = flat,
                weight = weight,
                top_ids = teacher_ids.to(device = device),
                top_lp = teacher_lp.to(device = device),
                targets = loss_targets,
                tail = kl_tail,
                chunk_size = chunk_size,
            )
        if opd_loss in ("rkl32", "rkl64"):
            return linear_reverse_top_kl(
                hidden_states = flat,
                weight = weight,
                top_ids = teacher_ids.to(device = device),
                top_lp = teacher_lp.to(device = device),
                targets = loss_targets,
                tail = kl_tail,
                chunk_size = chunk_size,
            )
        raise ValueError(f"未知 OPD 损失类型：{opd_loss}")


def parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-dir",
        required = True,
        type = Path,
        help = "阶段 1 融合模型目录",
    )
    parser.add_argument(
        "--init-checkpoint",
        default = None,
        type = Path,
        help = "起点检查点目录（如 #80 checkpoint-0317483）",
    )
    parser.add_argument(
        "--init-projector",
        default = None,
        type = Path,
        help = "单独指定起点 projector.safetensors",
    )
    parser.add_argument(
        "--init-language-model",
        default = None,
        type = Path,
        help = "单独指定起点 language_model.safetensors",
    )
    parser.add_argument(
        "--opd-dir",
        default = None,
        type = Path,
        help = "OPD/CE 轨迹目录或 JSONL 文件（含 trajectories.jsonl、raw/，或含内联 gen_ids 的 rollout.jsonl）",
    )
    parser.add_argument(
        "--ce-dir",
        default = None,
        type = Path,
        help = "可选独立离线硬标签 CE 轨迹目录或 rollout.jsonl（与 --opd-dir 同训时按 ntp 计算交叉熵，跨 --new-round 保持连续无放回遍历）",
    )
    parser.add_argument(
        "--ce-eval-dir",
        default = None,
        type = Path,
        help = "可选离线 CE 验证集目录或 rollout.jsonl（按 --eval-every 评估 ce_eval_loss 并写入 eval_log.jsonl）",
    )
    parser.add_argument(
        "--dpo-dir",
        default = None,
        type = Path,
        help = "抗重复 DPO 目录（含 dpo_pairs.jsonl、dpo/）",
    )
    parser.add_argument(
        "--output-dir",
        required = True,
        type = Path,
        help = "输出目录",
    )

    # 损失与训练参数
    parser.add_argument("--opd-loss", choices = OPD_LOSSES, default = "rkl32")
    parser.add_argument("--opd-kl-tail", action = argparse.BooleanOptionalAction, default = True)
    parser.add_argument("--opd-weight", type = float, default = 1.0)
    parser.add_argument("--ce-weight", type = float, default = 1.0)
    parser.add_argument("--dpo-beta", type = float, default = 0.1)
    parser.add_argument("--dpo-weight", type = float, default = 1.0)
    parser.add_argument(
        "--opd-batch-size",
        type = int,
        default = 1,
        help = "每步参与在线 OPD 的轨迹条数",
    )
    parser.add_argument(
        "--ce-batch-size",
        type = int,
        default = 0,
        help = "每步配入的离线硬标签 CE 轨迹条数（默认 0）",
    )
    parser.add_argument(
        "--dpo-per-step",
        type = int,
        default = 0,
        help = "每步配入的 DPO 对数",
    )
    parser.add_argument(
        "--eval-every",
        type = int,
        default = 0,
        help = "提供 --ce-eval-dir 时每隔多少步运行一次离线 CE 验证评估（默认 0 表示不自动评估）",
    )
    parser.add_argument("--max-steps", required = True, type = int)
    parser.add_argument(
        "--lr",
        required = True,
        type = float,
        help = "projector 参数组峰值学习率",
    )
    parser.add_argument(
        "--language-model-lr",
        required = True,
        type = float,
        help = "语言模型参数组峰值学习率",
    )
    parser.add_argument("--min-lr-ratio", type = float, default = 0.1)
    parser.add_argument("--warmup-steps", type = int, default = 0)
    parser.add_argument("--weight-decay", type = float, default = 0.0)
    parser.add_argument("--max-grad-norm", type = float, default = 1.0)
    parser.add_argument("--loss-chunk-size", type = int, default = 1024)
    parser.add_argument("--seed", type = int, default = 1234)
    parser.add_argument("--log-every", type = int, default = 1)
    parser.add_argument("--save-every", type = int, default = 100)
    parser.add_argument("--keep-trainer-states", type = int, default = 1)
    parser.add_argument("--keep-language-model-every", type = int, default = 0)
    parser.add_argument("--resume", action = "store_true")
    parser.add_argument(
        "--new-round",
        action = "store_true",
        help = "跨小轮换新采样目录续训：跳过 opd_dir/dpo_dir/dpo_per_step 核对，从 cursor = 0 按 831+step/832+step 重排",
    )
    parser.add_argument("--stop-after-minutes", type = float, default = None)
    parser.add_argument("--stop-at-step", type = int, default = None)
    parser.add_argument("--device", default = "cuda", choices = ("cuda", "cpu"))
    parser.add_argument("--no-frozen-check", action = "store_true")
    parser.add_argument("--deterministic", action = "store_true")
    parser.add_argument(
        "--keep-visual",
        action = argparse.BooleanOptionalAction,
        default = None,
        help = "是否保留视觉塔在显存（默认按数据集自动判断）",
    )
    parser.add_argument(
        "--audio-timestamp-interval",
        default = None,
        type = float,
        help = "显式启用音频时间锚点间隔（秒）；不给时自动从起点检查点 / model_dir 读取，历史配置默认 None",
    )

    precision.add_arguments(parser = parser)
    muon.add_arguments(parser = parser)
    add_optimize_arguments(parser = parser)
    return parser.parse_args(args = argv)


def _config_dict(args: argparse.Namespace) -> dict:
    out = {}
    for key, value in vars(args).items():
        if key in RUN_ONLY_KEYS:
            continue
        out[key] = str(value) if isinstance(value, Path) else value
    return out


def main(argv: list | None = None) -> int:
    args = parse_args(argv = argv)
    args.train_language_model = True
    args.language_model_lora_rank = 0
    args.language_model_lora_alpha = None
    args.language_model_lora_targets = "all"
    args.language_model_lora_lr = None
    args.language_model_lora_keep_merged = 0

    try:
        precision.validate(options = precision.options_from_args(args = args), train_language_model = True)
        muon.validate(args = args)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    if args.opd_batch_size <= 0 and args.ce_batch_size <= 0 and args.dpo_per_step <= 0:
        raise SystemExit("--opd-batch-size、--ce-batch-size 与 --dpo-per-step 不能同时为 0。")
    if args.opd_batch_size > 0 and args.opd_dir is None:
        raise SystemExit("--opd-batch-size > 0 时必须给出 --opd-dir。")
    if args.ce_batch_size > 0 and args.ce_dir is None:
        raise SystemExit("--ce-batch-size > 0 时必须给出 --ce-dir。")
    if args.dpo_per_step > 0 and args.dpo_dir is None:
        raise SystemExit("--dpo-per-step > 0 时必须给出 --dpo-dir。")

    os.environ.setdefault(key = "TOKENIZERS_PARALLELISM", value = "false")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if args.deterministic:
        os.environ.setdefault(key = "CUBLAS_WORKSPACE_CONFIG", value = ":4096:8")
        torch.use_deterministic_algorithms(mode = True)

    device = args.device
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents = True, exist_ok = True)
    resolved_interval = resolve_audio_timestamp_interval(
        explicit = args.audio_timestamp_interval,
        model_dir = args.model_dir,
        checkpoint_dir = args.init_checkpoint,
        run_dir = output_dir if args.resume else None,
        language_model = args.init_language_model,
        projector = args.init_projector,
    )
    args.audio_timestamp_interval = resolved_interval
    config = _config_dict(args = args)

    dataset = OPDDPODataset(
        opd_dir = args.opd_dir if args.opd_batch_size > 0 else None,
        dpo_dir = args.dpo_dir if args.dpo_per_step > 0 else None,
        opd_loss = args.opd_loss,
        ce_dir = args.ce_dir if args.ce_batch_size > 0 else None,
        ce_eval_dir = args.ce_eval_dir,
    )
    if args.opd_batch_size > 0 and not dataset.opd_rows:
        raise SystemExit("OPD 轨迹列表为空。")
    if args.ce_batch_size > 0 and not dataset.ce_rows:
        raise SystemExit("离线 CE 轨迹列表为空。")
    if args.dpo_per_step > 0 and not dataset.dpo_rows:
        raise SystemExit("DPO 偏好对列表为空。")

    keep_visual = dataset.has_vision() if args.keep_visual is None else bool(args.keep_visual)
    host_offloaded = args.offload_optimizer or args.lm_blocks_to_swap > 0
    resume_dir = latest_checkpoint(output_dir = output_dir) if args.resume else None
    trainer_state = None
    if resume_dir is not None:
        trainer_state = torch.load(
            f = resume_dir / STATE_FILE,
            weights_only = False,
            map_location = "cpu" if (host_offloaded or device == "cpu") else None,
        )
        saved_cfg = trainer_state["config"]
        mismatches = validate_resume_config(
            saved_cfg = saved_cfg,
            config = config,
            new_round = bool(args.new_round),
        )
        if mismatches:
            raise SystemExit(f"续训配置与原训练不一致：{mismatches}")
    elif args.resume:
        print("没有找到可续训的检查点，从头开始。", flush = True)

    random.seed(a = args.seed)
    np.random.seed(seed = args.seed)
    torch.manual_seed(seed = args.seed)

    attn_impl = {"": "sdpa", "text_config": "flash_attention_2", "audio_config": "sdpa", "vision_config": "sdpa"}
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        attn_impl = "sdpa"

    model, processor = load_model(
        model_dir = args.model_dir,
        device = device,
        attn_implementation = attn_impl,
        train_language_model = True,
        audio_timestamp_interval = resolved_interval,
    )

    if trainer_state is None:
        proj_path = args.init_projector or (args.init_checkpoint / "projector.safetensors" if args.init_checkpoint else None)
        lm_path = args.init_language_model or (args.init_checkpoint / "language_model.safetensors" if args.init_checkpoint else None)
        if proj_path is not None:
            load_projector(model = model, state = read_projector(path = proj_path))
        if lm_path is not None:
            load_language_model(model = model, state = read_language_model(path = lm_path))

    optimized = apply_optimizations(
        model = model,
        options = options_from_args(args = args),
        device = device,
        train_language_model = True,
        host_problem = precision.host_problem(options = precision.options_from_args(args = args)),
        stream_problem = muon.stream_problem(optimizer = args.optimizer, train_language_model = True),
        keep_visual = keep_visual,
    )

    params = projector_parameters(model = model)
    language_named = language_model_parameters(model = model)
    language_names = [name for name, _ in language_named]
    projector_names = [name for name, _ in model.named_parameters() if name.startswith(PROJECTOR_PREFIX)]
    muon_settings = muon.settings_from_args(
        args = args,
        model = model,
        projector_names = projector_names,
        language_model_names = language_names,
    )

    weights_class = MasterWeights if args.language_model_master_weights == "fp32" else DirectWeights
    saved_weights = trainer_state.pop(weights_class.STATE_KEY, None) if trainer_state is not None else None
    language = LanguageModelUpdate(
        named_parameters = language_named,
        projector_params = params,
        options = precision.options_from_args(args = args),
        lr = args.lr,
        language_model_lr = args.language_model_lr,
        weight_decay = args.weight_decay,
        applied = optimized,
        offload_optimizer = args.offload_optimizer,
        seed = args.seed,
        state = saved_weights,
        muon_settings = muon_settings,
    )
    del saved_weights

    optimizer = make_optimizer(
        args = args,
        params = params,
        language = language,
        muon_settings = muon_settings,
        lora_params = (),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer = optimizer,
        lr_lambda = lr_lambda_factory(
            warmup_steps = args.warmup_steps,
            total_steps = args.max_steps,
            min_lr_ratio = args.min_lr_ratio,
        ),
    )

    step = 0
    if trainer_state is not None:
        load_projector(model = model, state = read_projector(path = resume_dir))
        language.copy_to_model()
        optimizer.load_state_dict(state_dict = trainer_state.pop("optimizer"))
        scheduler.load_state_dict(state_dict = trainer_state["scheduler"])
        restore_rng_state(state = trainer_state["rng"])
        if HOST_RNG_KEY in trainer_state["rng"]:
            language.context.rng = trainer_state["rng"][HOST_RNG_KEY]
        step = int(trainer_state["step"])
        opd_sampler, dpo_sampler = build_round_samplers(
            opd_size = len(dataset.opd_rows),
            dpo_size = len(dataset.dpo_rows),
            seed = args.seed,
            step = step,
            new_round = bool(args.new_round),
            trainer_state = trainer_state,
        )
        ce_sampler = build_ce_sampler(
            ce_size = len(dataset.ce_rows),
            seed = args.seed,
            trainer_state = trainer_state,
        )
        mode_note = "（新小轮重置 OPD/DPO 游标，保留 CE 游标）" if args.new_round else ""
        print(f"从 {resume_dir.name} 续训{mode_note}：第 {step} 步。", flush = True)
    else:
        opd_sampler, dpo_sampler = build_round_samplers(
            opd_size = len(dataset.opd_rows),
            dpo_size = len(dataset.dpo_rows),
            seed = args.seed,
            step = 0,
            new_round = False,
            trainer_state = None,
        )
        ce_sampler = build_ce_sampler(
            ce_size = len(dataset.ce_rows),
            seed = args.seed,
            trainer_state = None,
        )
        (output_dir / "train_config.json").write_text(
            data = json.dumps(obj = config, ensure_ascii = False, indent = 2) + "\n",
            encoding = "utf-8",
        )

    before = None
    if not args.no_frozen_check:
        before = frozen_fingerprint(model = model, trainable = language_names)

    stop = {"reason": None}

    def request_stop(signum, frame):
        stop["reason"] = signal.Signals(signum).name

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    progress = Progress(
        path = output_dir / "progress.json",
        total_steps = args.max_steps,
        start_step = step,
        previous_seconds = trainer_state.get("wall_seconds", 0.0) if trainer_state else 0.0,
    )
    progress.write(
        step = step,
        status = "running",
        target = "opd-dpo",
        output_dir = str(output_dir),
    )

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    max_mem_gib = 0.0
    last_saved = step
    run_start = time.perf_counter()

    def save(current_step: int) -> Path:
        state = {
            "step": current_step,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": rng_state(),
            "config": config,
            "opd_sampler": opd_sampler.state_dict(),
            "ce_sampler": ce_sampler.state_dict(),
            "dpo_sampler": dpo_sampler.state_dict(),
            "wall_seconds": progress.elapsed(),
        }
        state[language.STATE_KEY] = language.weights_state()
        state["rng"][HOST_RNG_KEY] = language.context.rng
        info = {
            "target": "opd-dpo",
            "config": config,
            "saved_at": datetime.now(tz = timezone.utc).isoformat(timespec = "seconds"),
        }
        directory = save_checkpoint(
            output_dir = output_dir,
            step = current_step,
            model = model,
            info = info,
            trainer_state = state,
            keep_trainer_states = args.keep_trainer_states,
            language_model = language.model_state(),
            keep_language_model_every = args.keep_language_model_every,
        )
        progress.write(step = current_step, last_checkpoint = directory.name)
        print(f"已保存 {directory}", flush = True)
        return directory

    def attempt_step(opd_items: list, ce_items: list, dpo_items: list) -> dict:
        opd_total_tokens = sum(len(item["gen_ids"]) for item in opd_items)
        opd_loss_sum = 0.0
        opd_nll_sum = 0.0
        opd_correct = 0
        ce_total_tokens = sum(len(item["gen_ids"]) for item in ce_items)
        ce_loss_sum = 0.0
        ce_correct = 0
        dpo_losses = []
        dpo_deltas = []
        dpo_rho_pos = []
        dpo_rho_neg = []
        for item in opd_items:
            inputs, prompt_len = build_student_inputs(
                processor = processor,
                content = item["student_content"],
                thinking = item["thinking"],
                gen_ids = item["gen_ids"],
                system = item["system"],
                prompt_format = str(item.get("prompt_format") or "chat"),
            )
            moved = move_multimodal_inputs(inputs = inputs, device = device, float_dtype = torch.bfloat16)
            losses, nll, correct = compute_opd_item_loss(
                model = model,
                moved_inputs = moved,
                prompt_len = prompt_len,
                gen_ids = item["gen_ids"],
                opd_loss = args.opd_loss,
                kl_tail = args.opd_kl_tail,
                chunk_size = args.loss_chunk_size,
                loss_impl = args.loss_impl,
                teacher_ids = torch.from_numpy(item["teacher_ids"]) if "teacher_ids" in item else None,
                teacher_lp = torch.from_numpy(item["teacher_lp"]) if "teacher_lp" in item else None,
                forward_context = optimized.forward_context,
            )
            (float(args.opd_weight) * losses.sum() / opd_total_tokens).backward()
            language.end_micro_batch()
            opd_loss_sum += float(losses.detach().sum())
            opd_nll_sum += float(nll.sum())
            opd_correct += int(correct.sum())
            del moved, inputs, losses, nll, correct

        for item in ce_items:
            inputs, prompt_len = build_student_inputs(
                processor = processor,
                content = item["student_content"],
                thinking = item["thinking"],
                gen_ids = item["gen_ids"],
                system = item["system"],
                prompt_format = str(item.get("prompt_format") or "chat"),
            )
            moved = move_multimodal_inputs(inputs = inputs, device = device, float_dtype = torch.bfloat16)
            losses, _, correct = compute_opd_item_loss(
                model = model,
                moved_inputs = moved,
                prompt_len = prompt_len,
                gen_ids = item["gen_ids"],
                opd_loss = "ntp",
                kl_tail = False,
                chunk_size = args.loss_chunk_size,
                loss_impl = args.loss_impl,
                forward_context = optimized.forward_context,
            )
            (float(args.ce_weight) * losses.sum() / ce_total_tokens).backward()
            language.end_micro_batch()
            ce_loss_sum += float(losses.detach().sum())
            ce_correct += int(correct.sum())
            del moved, inputs, losses, correct

        per_pair_weight = float(args.dpo_weight) / len(dpo_items) if dpo_items else 0.0
        for pair in dpo_items:
            pos_inputs, pos_prompt_len = build_student_inputs(
                processor = processor,
                content = pair["student_content"],
                thinking = pair["thinking"],
                gen_ids = pair["pos_ids"],
                system = pair["system"],
            )
            _, pos_loss_index, pos_loss_targets = build_dpo_labels(
                prompt_len = pos_prompt_len,
                gen_ids = pair["pos_ids"],
                mask_prefix = pair["pos_mask_prefix"],
            )
            neg_inputs, neg_prompt_len = build_student_inputs(
                processor = processor,
                content = pair["student_content"],
                thinking = pair["thinking"],
                gen_ids = pair["neg_ids"],
                system = pair["system"],
            )
            _, neg_loss_index, neg_loss_targets = build_dpo_labels(
                prompt_len = neg_prompt_len,
                gen_ids = pair["neg_ids"],
                mask_prefix = pair["neg_mask_prefix"],
            )
            pos_moved = move_multimodal_inputs(inputs = pos_inputs, device = device, float_dtype = torch.bfloat16)
            neg_moved = move_multimodal_inputs(inputs = neg_inputs, device = device, float_dtype = torch.bfloat16)
            dpo_stats = dpo_dual_microbatch_step(
                model = model,
                pos_inputs = pos_moved,
                pos_loss_index = pos_loss_index.to(device = device),
                pos_loss_targets = pos_loss_targets.to(device = device),
                pos_ref_lp = torch.from_numpy(pair["pos_ref_lp"]),
                neg_inputs = neg_moved,
                neg_loss_index = neg_loss_index.to(device = device),
                neg_loss_targets = neg_loss_targets.to(device = device),
                neg_ref_lp = torch.from_numpy(pair["neg_ref_lp"]),
                beta = args.dpo_beta,
                weight = per_pair_weight,
                chunk_size = args.loss_chunk_size,
                loss_impl = args.loss_impl,
                forward_context = optimized.forward_context,
                after_backward = language.end_micro_batch,
            )
            dpo_losses.append(dpo_stats["loss"])
            dpo_deltas.append(dpo_stats["delta"])
            dpo_rho_pos.append(dpo_stats["rho_pos"])
            dpo_rho_neg.append(dpo_stats["rho_neg"])
            del pos_moved, neg_moved, pos_inputs, neg_inputs

        out_stats = {
            "opd_tokens": opd_total_tokens,
            "opd_loss": (opd_loss_sum / opd_total_tokens) if opd_total_tokens > 0 else None,
            "opd_nll": (opd_nll_sum / opd_total_tokens) if opd_total_tokens > 0 else None,
            "opd_acc": (opd_correct / opd_total_tokens) if opd_total_tokens > 0 else None,
            "dpo_pairs": len(dpo_items),
            "dpo_loss": sum(dpo_losses) if dpo_losses else None,
            "dpo_delta": (sum(dpo_deltas) / len(dpo_deltas)) if dpo_deltas else None,
            "dpo_rho_pos": (sum(dpo_rho_pos) / len(dpo_rho_pos)) if dpo_rho_pos else None,
            "dpo_rho_neg": (sum(dpo_rho_neg) / len(dpo_rho_neg)) if dpo_rho_neg else None,
        }
        if ce_items:
            out_stats["ce_tokens"] = ce_total_tokens
            out_stats["ce_loss"] = (ce_loss_sum / ce_total_tokens) if ce_total_tokens > 0 else None
            out_stats["ce_acc"] = (ce_correct / ce_total_tokens) if ce_total_tokens > 0 else None
        return out_stats

    def run_step(opd_items: list, ce_items: list, dpo_items: list) -> dict:
        total_micro_batches = len(opd_items) + len(ce_items) + 2 * len(dpo_items)
        while True:
            language.begin_step(micro_batches = total_micro_batches)
            try:
                stats = attempt_step(
                    opd_items = opd_items,
                    ce_items = ce_items,
                    dpo_items = dpo_items,
                )
            except torch.OutOfMemoryError:
                stats = None
            if stats is not None:
                return stats
            optimizer.zero_grad(set_to_none = True)
            language.zero_model_grads()
            torch.cuda.empty_cache()
            change = optimized.degrade()
            if change is None:
                raise RuntimeError("显存不足：梯度检查点和全部层的流式加载都已打开")
            if "lm_blocks_to_swap" in change:
                language.rebuild()
            print(f"第 {step + 1} 步显存不足，改为 {change}，重试同一步。", flush = True)

    eval_log_path = output_dir / "eval_log.jsonl"
    last_eval_record: dict | None = None

    def run_ce_eval(current_step: int) -> dict | None:
        nonlocal last_eval_record
        if not dataset.ce_eval_rows:
            return None
        eval_start = time.perf_counter()
        prev_modes = {name: mod.training for name, mod in model.named_modules()}
        model.eval()
        total_tok = 0
        total_loss = 0.0
        total_corr = 0
        by_mod_tok: dict[str, int] = {}
        by_mod_loss: dict[str, float] = {}
        try:
            with torch.no_grad():
                for idx in range(len(dataset.ce_eval_rows)):
                    item = dataset.get_ce_eval(index = idx)
                    inputs, prompt_len = build_student_inputs(
                        processor = processor,
                        content = item["student_content"],
                        thinking = item["thinking"],
                        gen_ids = item["gen_ids"],
                        system = item["system"],
                        prompt_format = str(item.get("prompt_format") or "chat"),
                    )
                    moved = move_multimodal_inputs(
                        inputs = inputs,
                        device = device,
                        float_dtype = torch.bfloat16,
                    )
                    losses, _, correct = compute_opd_item_loss(
                        model = model,
                        moved_inputs = moved,
                        prompt_len = prompt_len,
                        gen_ids = item["gen_ids"],
                        opd_loss = "ntp",
                        kl_tail = False,
                        chunk_size = args.loss_chunk_size,
                        loss_impl = args.loss_impl,
                        forward_context = optimized.forward_context,
                    )
                    n_tok = len(item["gen_ids"])
                    l_sum = float(losses.detach().sum())
                    total_tok += n_tok
                    total_loss += l_sum
                    total_corr += int(correct.sum())
                    mod_tag = str(item.get("modality") or "other")
                    by_mod_tok[mod_tag] = by_mod_tok.get(mod_tag, 0) + n_tok
                    by_mod_loss[mod_tag] = by_mod_loss.get(mod_tag, 0.0) + l_sum
                    del moved, inputs, losses, correct
        finally:
            for name, mod in model.named_modules():
                if name in prev_modes:
                    mod.train(mode = prev_modes[name])

        ce_epoch_now = (
            round(number = ce_sampler.epoch + (ce_sampler.cursor / ce_sampler.size), ndigits = 4)
            if ce_sampler.size > 0
            else None
        )
        eval_record = {
            "event": "eval",
            "step": current_step,
            "ce_epoch": ce_epoch_now,
            "eval_items": len(dataset.ce_eval_rows),
            "ce_eval_tokens": total_tok,
            "ce_eval_loss": round(number = total_loss / total_tok, ndigits = 6) if total_tok > 0 else None,
            "ce_eval_acc": round(number = total_corr / total_tok, ndigits = 6) if total_tok > 0 else None,
            "ce_eval_by_modality": {
                m: round(number = by_mod_loss[m] / by_mod_tok[m], ndigits = 6)
                for m in sorted(by_mod_tok)
                if by_mod_tok[m] > 0
            },
            "eval_seconds": round(number = time.perf_counter() - eval_start, ndigits = 2),
        }
        with open(file = eval_log_path, mode = "a", encoding = "utf-8") as handle:
            handle.write(json.dumps(obj = eval_record, ensure_ascii = False) + "\n")
        print(json.dumps(obj = eval_record, ensure_ascii = False), flush = True)
        last_eval_record = eval_record
        return eval_record

    log_path = output_dir / "train_log.jsonl"
    try:
        while step < args.max_steps:
            opd_indices = opd_sampler.next_indices(count = args.opd_batch_size)
            ce_indices = ce_sampler.next_indices(count = args.ce_batch_size)
            dpo_indices = dpo_sampler.next_indices(count = args.dpo_per_step)
            opd_items = [dataset.get_opd(index = idx) for idx in opd_indices]
            ce_items = [dataset.get_ce(index = idx) for idx in ce_indices]
            dpo_items = [dataset.get_dpo(index = idx) for idx in dpo_indices]

            stats = run_step(
                opd_items = opd_items,
                ce_items = ce_items,
                dpo_items = dpo_items,
            )
            if ce_sampler.size > 0 and args.ce_batch_size > 0:
                stats["ce_epoch"] = round(
                    number = ce_sampler.epoch + (ce_sampler.cursor / ce_sampler.size),
                    ndigits = 5,
                )
            grad_norm = language.clip_grad_norm(max_norm = args.max_grad_norm)
            if not torch.isfinite(input = grad_norm):
                optimizer.zero_grad(set_to_none = True)
                raise RuntimeError(f"第 {step + 1} 步梯度非有限值")
            optimizer.step()
            language.copy_to_model()
            scheduler.step()
            optimizer.zero_grad(set_to_none = True)
            step += 1

            if device == "cuda" and torch.cuda.is_available():
                mem_gib = torch.cuda.max_memory_allocated() / 2 ** 30
                reserved_gib = torch.cuda.max_memory_reserved() / 2 ** 30
            else:
                mem_gib = 0.0
                reserved_gib = 0.0
            max_mem_gib = max(max_mem_gib, mem_gib)

            if step % args.log_every == 0 or step == args.max_steps:
                record = {
                    "step": step,
                    "max_steps": args.max_steps,
                    "lr": float(scheduler.get_last_lr()[0]),
                    "lm_lr": float(scheduler.get_last_lr()[1]),
                    "grad_norm": round(number = float(grad_norm), ndigits = 5),
                    "max_memory_allocated_gib": round(number = mem_gib, ndigits = 3),
                    "max_memory_reserved_gib": round(number = reserved_gib, ndigits = 3),
                    "host_rss_gib": round(number = host_rss_bytes() / 2 ** 30, ndigits = 3),
                    **stats,
                }
                with open(file = log_path, mode = "a", encoding = "utf-8") as handle:
                    handle.write(json.dumps(obj = record, ensure_ascii = False) + "\n")
                print(json.dumps(obj = record, ensure_ascii = False), flush = True)
                progress.mark(step = step)
                progress.write(step = step, status = "running", max_mem_gb = round(number = max_mem_gib, ndigits = 3))

            if dataset.ce_eval_rows and args.eval_every > 0 and step % args.eval_every == 0:
                run_ce_eval(current_step = step)

            if args.save_every and step % args.save_every == 0:
                save(current_step = step)
                last_saved = step

            timed_out = (
                args.stop_after_minutes is not None
                and time.perf_counter() - run_start > args.stop_after_minutes * 60
            )
            reached = args.stop_at_step is not None and step >= args.stop_at_step
            if (stop["reason"] or timed_out or reached) and step < args.max_steps:
                if last_saved != step:
                    save(current_step = step)
                progress.write(step = step, status = "stopped")
                return EXIT_STOPPED

        frozen_check = None
        if before is not None:
            after = frozen_fingerprint(model = model, trainable = language_names)
            changed = sorted(name for name in before if before[name] != after.get(name))
            frozen_check = {"tensors": len(before), "changed": changed, "unchanged": not changed}
            (output_dir / "frozen_check.json").write_text(
                data = json.dumps(obj = frozen_check, ensure_ascii = False, indent = 2) + "\n",
                encoding = "utf-8",
            )
        if last_saved != step:
            save(current_step = step)
        summary = {
            "steps": step,
            "max_memory_allocated_gib": round(number = max_mem_gib, ndigits = 3),
            "frozen_check": frozen_check,
            "last_eval": last_eval_record,
        }
        (output_dir / "summary.json").write_text(
            data = json.dumps(obj = summary, ensure_ascii = False, indent = 2) + "\n",
            encoding = "utf-8",
        )
        progress.write(step = step, status = "finished")
        return 0
    except BaseException as error:
        progress.write(step = step, status = "failed", error = repr(error)[:500])
        raise


if __name__ == "__main__":
    sys.exit(main())
