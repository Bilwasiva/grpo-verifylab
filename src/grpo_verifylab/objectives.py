"""Exact GRPO, Dr. GRPO, Schulman k3 KL penalty, and DPO post-training RL objectives."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


def grpo_advantages(rewards: Sequence[float], eps: float = 1e-8) -> list[float]:
    """DeepSeekMath/R1 GRPO group-normalized advantages: A_i = (r_i - mean) / (std + eps)."""
    n = len(rewards)
    if n == 0:
        raise ValueError("rewards must be non-empty.")
    mean = sum(rewards) / n
    var = sum((r - mean) ** 2 for r in rewards) / n
    std = math.sqrt(var)
    if std < 1e-12:
        return [0.0] * n
    return [(r - mean) / (std + eps) for r in rewards]


def dr_grpo_advantages(rewards: Sequence[float]) -> list[float]:
    """Dr. GRPO (Liu et al. 2025) difficulty-unbiased advantages: A_i = r_i - mean (no std division)."""
    n = len(rewards)
    if n == 0:
        raise ValueError("rewards must be non-empty.")
    mean = sum(rewards) / n
    return [r - mean for r in rewards]


def schulman_k3_kl(logp_policy: float, logp_ref: float) -> float:
    """Unbiased nonnegative k3 KL estimator: (pi_ref / pi_theta) - log(pi_ref / pi_theta) - 1 >= 0."""
    log_ratio = max(-40.0, min(40.0, logp_ref - logp_policy))
    return math.exp(log_ratio) - log_ratio - 1.0


@dataclass(frozen=True)
class GRPOLossBreakdown:
    surrogate_loss: float
    kl_penalty: float
    total_loss: float
    clip_fraction: float
    mean_ratio: float


def clipped_grpo_loss(
    logp_new: Sequence[float],
    logp_old: Sequence[float],
    logp_ref: Sequence[float],
    advantages: Sequence[float],
    lengths: Sequence[int] | None = None,
    *,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
    use_dr_grpo_length_norm: bool = False,
    max_tokens_const: int = 512,
) -> GRPOLossBreakdown:
    """Compute clipped GRPO / Dr. GRPO policy-gradient loss with Schulman k3 KL regularization."""
    n = len(advantages)
    if not (len(logp_new) == len(logp_old) == len(logp_ref) == n) or n == 0:
        raise ValueError("All sequence inputs must be non-empty and identical length.")
    lens = list(lengths) if lengths is not None else [1] * n

    surr_terms: list[float] = []
    kl_terms: list[float] = []
    ratios: list[float] = []
    clipped = 0

    for lp_n, lp_o, lp_r, adv, length in zip(logp_new, logp_old, logp_ref, advantages, lens):
        ratio = math.exp(max(-20.0, min(20.0, lp_n - lp_o)))
        ratios.append(ratio)
        clipped_ratio = max(1.0 - clip_eps, min(1.0 + clip_eps, ratio))
        if abs(clipped_ratio - ratio) > 1e-12:
            clipped += 1
        unclipped_obj = ratio * adv
        clipped_obj = clipped_ratio * adv
        obj = min(unclipped_obj, clipped_obj)
        # Standard GRPO divides each sequence by its own length |o_i|, biasing negative advantages toward longer outputs;
        # Dr. GRPO divides by a fixed constant max_tokens_const so length cannot shrink negative penalties.
        weight = (length / max_tokens_const) if use_dr_grpo_length_norm else 1.0
        surr_terms.append(-obj * weight)
        kl_terms.append(schulman_k3_kl(lp_n, lp_r))

    surr = sum(surr_terms) / n
    kl = sum(kl_terms) / n
    return GRPOLossBreakdown(
        surrogate_loss=round(surr, 6),
        kl_penalty=round(kl, 6),
        total_loss=round(surr + kl_beta * kl, 6),
        clip_fraction=round(clipped / n, 4),
        mean_ratio=round(sum(ratios) / n, 4),
    )


@dataclass(frozen=True)
class DPOLossResult:
    loss: float
    chosen_implicit_reward: float
    rejected_implicit_reward: float
    reward_margin: float
    preference_accurate: bool


def dpo_loss(
    logp_chosen: float,
    logp_rejected: float,
    ref_chosen: float,
    ref_rejected: float,
    beta: float = 0.1,
) -> DPOLossResult:
    """Exact Direct Preference Optimization (Rafailov et al. 2023) loss and implicit reward margin."""
    r_w = beta * (logp_chosen - ref_chosen)
    r_l = beta * (logp_rejected - ref_rejected)
    margin = r_w - r_l
    # Numerically stable -log(sigmoid(margin)) = log(1 + exp(-margin))
    if margin >= 0.0:
        loss = math.log1p(math.exp(-margin))
    else:
        loss = -margin + math.log1p(math.exp(margin))
    return DPOLossResult(
        loss=round(loss, 6),
        chosen_implicit_reward=round(r_w, 6),
        rejected_implicit_reward=round(r_l, 6),
        reward_margin=round(margin, 6),
        preference_accurate=margin > 0.0,
    )
