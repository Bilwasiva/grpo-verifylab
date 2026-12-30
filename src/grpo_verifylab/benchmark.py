"""Reproducible 4-pillar Post-Training RLVR, Dr. GRPO, Staleness & Critical Periods benchmark."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from .critical_periods import run_critical_period_sweep
from .objectives import clipped_grpo_loss, dpo_loss, dr_grpo_advantages, grpo_advantages
from .staleness import audit_grpo_length_bias, simulate_async_staleness, simulate_verifier_goodhart


def run_benchmark(seed: int = 2026) -> dict[str, Any]:
    # 1. GRPO vs Dr. GRPO length-bias audit + exact objective check.
    length_audit = audit_grpo_length_bias(
        group_rewards=(1.0, 1.0, 0.0, 0.0),
        wrong_short_len=128,
        wrong_long_len=1024,
        max_tokens_const=1024,
    )
    rewards = [1.0, 1.0, 0.0, 0.0]
    loss_dr = clipped_grpo_loss(
        logp_new=[-1.1, -1.2, -1.5, -1.6],
        logp_old=[-1.15, -1.18, -1.45, -1.55],
        logp_ref=[-1.2, -1.25, -1.4, -1.5],
        advantages=dr_grpo_advantages(rewards),
        lengths=[160, 180, 128, 1024],
        use_dr_grpo_length_norm=True,
        max_tokens_const=1024,
    )
    dpo = dpo_loss(logp_chosen=-1.1, logp_rejected=-2.4, ref_chosen=-1.4, ref_rejected=-2.0, beta=0.1)

    # 2. Async SGLang -> FSDP2 off-policy staleness sweep across lag k = 0, 1, 2, 4, 8 steps.
    staleness_sweep = [
        asdict(simulate_async_staleness(lag, n_samples=1500, seed=seed))
        for lag in (0, 1, 2, 4, 8)
    ]
    max_safe_lag = max(
        (s["staleness_steps"] for s in staleness_sweep if s["within_trust_region"]),
        default=0,
    )

    # 3. Verifier Goodhart saturation vs Execution-Verified RLVR across N = 1..64.
    goodhart = [
        asdict(pt)
        for pt in simulate_verifier_goodhart(
            n_grid=(1, 4, 8, 16, 32, 64),
            true_solve_prob=0.20,
            noisy_rm_tp=0.85,
            noisy_rm_fp=0.12,
            n_trials=2000,
            seed=seed,
        )
    ]

    # 4. Measured Critical Periods exhaustive freeze sweep (k = 0..8, exact 0.0 drift verification).
    cp = run_critical_period_sweep(total_epochs=8, seed=seed)

    return {
        "seed": seed,
        "grpo_vs_dr_grpo": {
            "length_bias_audit": asdict(length_audit),
            "dr_grpo_objective": asdict(loss_dr),
            "dpo_check": asdict(dpo),
            "grpo_sample_advantages": [round(a, 4) for a in grpo_advantages(rewards)],
            "dr_grpo_sample_advantages": [round(a, 4) for a in dr_grpo_advantages(rewards)],
        },
        "async_staleness_sweep": {
            "max_safe_staleness_steps": max_safe_lag,
            "steps": staleness_sweep,
        },
        "verifier_goodhart": {
            "points": goodhart,
            "n64_oracle_pass": goodhart[-1]["oracle_pass_at_n"],
            "n64_rlvr_exec_acc": goodhart[-1]["rlvr_execution_verifier_acc"],
            "n64_noisy_rm_acc": goodhart[-1]["noisy_rm_best_of_n_acc"],
            "n64_goodhart_gap": goodhart[-1]["goodhart_gap"],
        },
        "measured_critical_periods": asdict(cp),
    }
