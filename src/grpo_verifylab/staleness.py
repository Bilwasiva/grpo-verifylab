"""Async off-policy staleness bounds, length-hacking vs Dr. GRPO, and verifier Goodhart diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Sequence

from .objectives import dr_grpo_advantages, grpo_advantages


@dataclass(frozen=True)
class StalenessProfile:
    """Off-policy staleness diagnostics for decoupled SGLang rollout -> FSDP2 trainer architectures."""

    staleness_steps: int
    n_samples: int
    mean_is_weight: float
    p95_is_weight: float
    clip_fraction: float
    ess_ratio: float
    within_trust_region: bool


def simulate_async_staleness(
    staleness_steps: int,
    *,
    logp_drift_std_per_step: float = 0.09,
    n_samples: int = 1000,
    clip_eps: float = 0.20,
    min_ess_ratio: float = 0.65,
    seed: int = 2026,
) -> StalenessProfile:
    """Model importance-weight decay as rollout workers lag `staleness_steps` behind the trainer policy."""
    rng = random.Random(seed + staleness_steps * 31)
    sigma = logp_drift_std_per_step * math.sqrt(max(0, staleness_steps))
    weights: list[float] = []
    clipped = 0
    for _ in range(n_samples):
        # Log-ratio centered at -0.5*sigma^2 so E[pi_new / pi_old] = 1 under Gaussian log-ratio drift.
        log_r = rng.gauss(-0.5 * sigma * sigma, sigma) if sigma > 0.0 else 0.0
        w = math.exp(max(-15.0, min(15.0, log_r)))
        weights.append(w)
        if w < (1.0 - clip_eps) or w > (1.0 + clip_eps):
            clipped += 1

    sum_w = sum(weights)
    sum_w2 = sum(w * w for w in weights)
    ess = (sum_w * sum_w / sum_w2) if sum_w2 > 1e-15 else 0.0
    ess_ratio = ess / n_samples
    sorted_w = sorted(weights)
    p95 = sorted_w[int(0.95 * (n_samples - 1))]
    clip_frac = clipped / n_samples

    return StalenessProfile(
        staleness_steps=staleness_steps,
        n_samples=n_samples,
        mean_is_weight=round(sum_w / n_samples, 4),
        p95_is_weight=round(p95, 4),
        clip_fraction=round(clip_frac, 4),
        ess_ratio=round(ess_ratio, 4),
        within_trust_region=(ess_ratio >= min_ess_ratio and clip_frac <= 0.30),
    )


@dataclass(frozen=True)
class LengthBiasComparison:
    """Demonstrates how standard per-length GRPO shrinks penalties on wrong verbose outputs vs Dr. GRPO."""

    wrong_short_len: int
    wrong_long_len: int
    vanilla_grpo_short_penalty_per_token: float
    vanilla_grpo_long_penalty_per_token: float
    vanilla_grpo_long_to_short_penalty_ratio: float
    dr_grpo_short_penalty_per_token: float
    dr_grpo_long_penalty_per_token: float
    dr_grpo_long_to_short_penalty_ratio: float


def audit_grpo_length_bias(
    group_rewards: Sequence[float] = (1.0, 1.0, 0.0, 0.0),
    wrong_short_len: int = 128,
    wrong_long_len: int = 1024,
    max_tokens_const: int = 1024,
) -> LengthBiasComparison:
    """Quantify the per-token penalty distortion that drives verbose response inflation in vanilla GRPO."""
    v_adv = grpo_advantages(group_rewards)
    d_adv = dr_grpo_advantages(group_rewards)
    # Wrong completions are indices 2 (short) and 3 (long).
    v_short = abs(v_adv[2]) / wrong_short_len
    v_long = abs(v_adv[3]) / wrong_long_len
    d_short = abs(d_adv[2]) / max_tokens_const
    d_long = abs(d_adv[3]) / max_tokens_const
    return LengthBiasComparison(
        wrong_short_len=wrong_short_len,
        wrong_long_len=wrong_long_len,
        vanilla_grpo_short_penalty_per_token=round(v_short, 6),
        vanilla_grpo_long_penalty_per_token=round(v_long, 6),
        vanilla_grpo_long_to_short_penalty_ratio=round(v_long / v_short, 4),
        dr_grpo_short_penalty_per_token=round(d_short, 6),
        dr_grpo_long_penalty_per_token=round(d_long, 6),
        dr_grpo_long_to_short_penalty_ratio=round(d_long / d_short, 4),
    )


@dataclass(frozen=True)
class VerifierGoodhartPoint:
    n_samples: int
    oracle_pass_at_n: float
    rlvr_execution_verifier_acc: float
    noisy_rm_best_of_n_acc: float
    goodhart_gap: float


def simulate_verifier_goodhart(
    n_grid: Sequence[int] = (1, 4, 8, 16, 32, 64),
    *,
    true_solve_prob: float = 0.20,
    noisy_rm_tp: float = 0.85,
    noisy_rm_fp: float = 0.12,
    n_trials: int = 2000,
    seed: int = 2026,
) -> list[VerifierGoodhartPoint]:
    """Compare Oracle pass@N, Execution-Verified RLVR (FP=0), and Noisy Reward-Model Best-of-N."""
    rng = random.Random(seed)
    points: list[VerifierGoodhartPoint] = []
    for n in n_grid:
        oracle_hits = 0
        exec_hits = 0
        noisy_hits = 0
        for _ in range(n_trials):
            candidates = [1 if rng.random() < true_solve_prob else 0 for _ in range(n)]
            has_correct = any(candidates)
            if has_correct:
                oracle_hits += 1
                exec_hits += 1  # Deterministic execution verifier (FP = 0, TP = 1) selects a passing rollout.

            # Noisy scalar reward model scores: correct ~ N(mu_pos, 1), wrong ~ N(0, 1) calibrated to TP/FP.
            # Model noisy binary acceptance + random tie-breaking among accepted candidates.
            scored: list[tuple[float, int]] = []
            for is_ok in candidates:
                if is_ok:
                    s = (1.0 if rng.random() < noisy_rm_tp else 0.0) + rng.gauss(0.0, 0.35)
                else:
                    s = (1.0 if rng.random() < noisy_rm_fp else 0.0) + rng.gauss(0.0, 0.35)
                scored.append((s, is_ok))
            best_is_ok = max(scored, key=lambda x: x[0])[1]
            noisy_hits += best_is_ok

        oracle_acc = oracle_hits / n_trials
        exec_acc = exec_hits / n_trials
        noisy_acc = noisy_hits / n_trials
        points.append(
            VerifierGoodhartPoint(
                n_samples=n,
                oracle_pass_at_n=round(oracle_acc, 4),
                rlvr_execution_verifier_acc=round(exec_acc, 4),
                noisy_rm_best_of_n_acc=round(noisy_acc, 4),
                goodhart_gap=round(oracle_acc - noisy_acc, 4),
            )
        )
    return points
