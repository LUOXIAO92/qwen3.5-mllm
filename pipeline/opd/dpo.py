"""长度归一化与窗口掩码抗重复 DPO 损失，支持三路策略与 81,920 token 双微批精确反传（任务 #83）。

三路掩码规则（设助手生成起始于 prompt_len，生成序列长度为 |y|）：
- 路径 A（16-gram 原样循环 Fork-DPO）：共享前缀 y_{< t_fork} 在 y^+ 与 y^- 中均标为 IGNORE_INDEX，
  仅对 [t_fork, |y^+|) 与 [t_fork, |y^-|) 计算损失；
- 路径 B（<32k 4-gram 近似循环）：从头重采，y^+ 与 y^- 均对完整助手轮 [0, |y|) 计算损失；
- 路径 C（32k + n*16k 外部判别退化）：从头重采，y^+ 对完整助手轮计损失；若 prev_clean_tokens > 0，
  y^- 完整序列仍送入前向以还原精确 KV 与 Gated DeltaNet 状态，但前 prev_clean_tokens 个生成位置标为
  IGNORE_INDEX，只对退化窗口 [prev_clean_tokens, |y^-|) 计算平均负样本对数概率比。

长度归一化 DPO：
    rho_bar^+ = (1 / |M^+|) * sum_{t in M^+} (log pi_theta(y_t^+) - log pi_ref(y_t^+))
    rho_bar^- = (1 / |M^-|) * sum_{t in M^-} (log pi_theta(y_t^-) - log pi_ref(y_t^-))
    L_DPO = -log sigma(beta * (rho_bar^+ - rho_bar^-))

双微批精确链式反传（不让 y^+ 与 81,920 token y^- 的激活图同时驻留显存）：
1. 对较短 y^+ 做 torch.no_grad() 前向得到标量 rho_bar^+；
2. 对长负样本 y^- 做带梯度检查点的前向得到 rho_bar^-，计算标量权重
   w = weight * beta * sigma(-beta * (rho_bar^+ - rho_bar^-))，对 (+w * rho_bar^-) 调用 backward()，
   再调用 after_backward()（HostContext / LanguageModelUpdate.end_micro_batch）释放显存激活；
3. 对 y^+ 做带梯度前向并对 (-w * rho_bar^+) 调用 backward()，再调用 after_backward()。
"""

from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F

from pipeline.opd.media import model_hidden_states
from pipeline.train.data import IGNORE_INDEX
from pipeline.train.model import linear_cross_entropy


def validate_fork_pair(pos_ids: list, neg_ids: list, t_fork: int) -> None:
    """确认 Fork-DPO 正负轨迹在 t_fork 之前的前缀完全一致。"""
    if t_fork < 0:
        raise ValueError(f"t_fork 不能为负：{t_fork}")
    if len(pos_ids) <= t_fork or len(neg_ids) <= t_fork:
        raise ValueError(
            f"Fork-DPO 分叉点 {t_fork} 超出轨迹长度：pos={len(pos_ids)}, neg={len(neg_ids)}",
        )
    if list(pos_ids[:t_fork]) != list(neg_ids[:t_fork]):
        raise ValueError(f"Fork-DPO 正负轨迹在分叉点 {t_fork} 之前的前缀不一致")


def build_dpo_labels(prompt_len: int, gen_ids: list, mask_prefix: int = 0) -> tuple:
    """构造单条轨迹的 DPO 标签与计损失索引。

    返回 (labels [1, prompt_len + len(gen_ids)], loss_index, loss_targets)。
    其中前 prompt_len 个提示位置及生成起始处 mask_prefix 个位置均标为 IGNORE_INDEX。
    """
    if prompt_len < 1:
        raise ValueError(f"prompt_len 至少为 1，实际为 {prompt_len}")
    if mask_prefix < 0 or mask_prefix >= len(gen_ids):
        raise ValueError(
            f"mask_prefix 必须满足 0 <= mask_prefix < len(gen_ids)，实际 mask_prefix={mask_prefix}, len={len(gen_ids)}",
        )
    total = prompt_len + len(gen_ids)
    labels = torch.full(size = (1, total), fill_value = IGNORE_INDEX, dtype = torch.long)
    supervised_start = prompt_len + mask_prefix
    labels[0, supervised_start:] = torch.tensor(data = gen_ids[mask_prefix:], dtype = torch.long)
    targets = (labels[0] != IGNORE_INDEX).nonzero(as_tuple = True)[0]
    loss_index = targets - 1
    loss_targets = labels[0, targets]
    return labels, loss_index, loss_targets


def pair_mask_prefixes(
    path: str,
    t_fork: int = 0,
    prev_clean_tokens: int = 0,
) -> tuple:
    """按三路策略返回 (pos_mask_prefix, neg_mask_prefix)。"""
    if path == "A":
        return int(t_fork), int(t_fork)
    if path == "B":
        return 0, 0
    if path == "C":
        return 0, int(prev_clean_tokens)
    raise ValueError(f"未知的 DPO 路径：{path}，可选 ('A', 'B', 'C')")


def sequence_log_probs(
    model,
    inputs: dict,
    loss_index: torch.Tensor,
    loss_targets: torch.Tensor,
    chunk_size: int = 1024,
    loss_impl: str = "chunked",
    forward_context = None,
) -> torch.Tensor:
    """单条序列前向并分块计算计损失位置的 log pi_theta(y_t | x, y_{<t})（float32）。"""
    context = forward_context() if forward_context is not None else contextlib.nullcontext()
    with context:
        hidden_states = model_hidden_states(model = model, inputs = inputs)
        selected = hidden_states.index_select(dim = 0, index = loss_index)
        nll, _ = linear_cross_entropy(
            hidden_states = selected,
            weight = model.lm_head.weight,
            targets = loss_targets,
            chunk_size = chunk_size,
            impl = loss_impl,
        )
    return -nll


def mean_log_prob_ratio(log_probs: torch.Tensor, ref_lp: torch.Tensor) -> torch.Tensor:
    """计算长度归一化的对数概率比均值 rho_bar = mean(log_probs - ref_lp)。"""
    if log_probs.numel() == 0:
        raise ValueError("DPO 监督位置数不能为 0")
    ref = ref_lp.to(device = log_probs.device, dtype = torch.float32)
    if tuple(log_probs.shape) != tuple(ref.shape):
        raise ValueError(f"log_probs 形状 {tuple(log_probs.shape)} 与 ref_lp 形状 {tuple(ref.shape)} 不一致")
    return (log_probs - ref).mean()


def dpo_joint_loss(
    model,
    pos_inputs: dict,
    pos_loss_index: torch.Tensor,
    pos_loss_targets: torch.Tensor,
    pos_ref_lp: torch.Tensor,
    neg_inputs: dict,
    neg_loss_index: torch.Tensor,
    neg_loss_targets: torch.Tensor,
    neg_ref_lp: torch.Tensor,
    beta: float,
    weight: float = 1.0,
    chunk_size: int = 1024,
    loss_impl: str = "chunked",
    forward_context = None,
) -> tuple:
    """同时构图计算联合 DPO 损失（用于短序列对照测试，长序列请使用 dpo_dual_microbatch_step）。"""
    pos_lp = sequence_log_probs(
        model = model,
        inputs = pos_inputs,
        loss_index = pos_loss_index,
        loss_targets = pos_loss_targets,
        chunk_size = chunk_size,
        loss_impl = loss_impl,
        forward_context = forward_context,
    )
    neg_lp = sequence_log_probs(
        model = model,
        inputs = neg_inputs,
        loss_index = neg_loss_index,
        loss_targets = neg_loss_targets,
        chunk_size = chunk_size,
        loss_impl = loss_impl,
        forward_context = forward_context,
    )
    rho_pos = mean_log_prob_ratio(log_probs = pos_lp, ref_lp = pos_ref_lp)
    rho_neg = mean_log_prob_ratio(log_probs = neg_lp, ref_lp = neg_ref_lp)
    delta = rho_pos - rho_neg
    loss = float(weight) * F.softplus(input = -float(beta) * delta)
    return loss, delta.detach(), rho_pos.detach(), rho_neg.detach()


def dpo_dual_microbatch_step(
    model,
    pos_inputs: dict,
    pos_loss_index: torch.Tensor,
    pos_loss_targets: torch.Tensor,
    pos_ref_lp: torch.Tensor,
    neg_inputs: dict,
    neg_loss_index: torch.Tensor,
    neg_loss_targets: torch.Tensor,
    neg_ref_lp: torch.Tensor,
    beta: float,
    weight: float = 1.0,
    chunk_size: int = 1024,
    loss_impl: str = "chunked",
    forward_context = None,
    after_backward = None,
) -> dict:
    """双微批精确链式反传：先 no_grad 算 rho_pos，再反传 y^-，释放显存后再反传 y^+。

    全部参数梯度与联合反传 weight * (-log sigmoid(beta * (rho_pos - rho_neg))) 逐元素一致。
    """
    beta_val = float(beta)
    weight_val = float(weight)

    with torch.no_grad():
        pos_lp_ref = sequence_log_probs(
            model = model,
            inputs = pos_inputs,
            loss_index = pos_loss_index,
            loss_targets = pos_loss_targets,
            chunk_size = chunk_size,
            loss_impl = loss_impl,
            forward_context = None,
        )
        rho_pos_scalar = mean_log_prob_ratio(log_probs = pos_lp_ref, ref_lp = pos_ref_lp).detach()
        del pos_lp_ref

    neg_lp = sequence_log_probs(
        model = model,
        inputs = neg_inputs,
        loss_index = neg_loss_index,
        loss_targets = neg_loss_targets,
        chunk_size = chunk_size,
        loss_impl = loss_impl,
        forward_context = forward_context,
    )
    rho_neg = mean_log_prob_ratio(log_probs = neg_lp, ref_lp = neg_ref_lp)
    delta = rho_pos_scalar - rho_neg.detach()
    grad_weight = weight_val * beta_val * torch.sigmoid(input = -beta_val * delta)
    loss_value = weight_val * F.softplus(input = -beta_val * delta)
    (grad_weight * rho_neg).backward()
    if after_backward is not None:
        after_backward()
    rho_neg_val = float(rho_neg.detach())
    del neg_lp, rho_neg

    pos_lp = sequence_log_probs(
        model = model,
        inputs = pos_inputs,
        loss_index = pos_loss_index,
        loss_targets = pos_loss_targets,
        chunk_size = chunk_size,
        loss_impl = loss_impl,
        forward_context = forward_context,
    )
    rho_pos = mean_log_prob_ratio(log_probs = pos_lp, ref_lp = pos_ref_lp)
    (-grad_weight * rho_pos).backward()
    if after_backward is not None:
        after_backward()
    del pos_lp, rho_pos

    return {
        "loss": float(loss_value),
        "delta": float(delta),
        "rho_pos": float(rho_pos_scalar),
        "rho_neg": rho_neg_val,
        "grad_weight": float(grad_weight),
        "pos_tokens": int(pos_loss_targets.numel()),
        "neg_tokens": int(neg_loss_targets.numel()),
    }
