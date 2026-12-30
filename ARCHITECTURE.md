# GRPO-VerifyLab Architecture

GRPO-VerifyLab provides a transparent, zero-dependency mathematical sandbox for diagnosing failure modes in LLM post-training RL and representation plasticity.

```text
Rollout Groups / Off-Policy Lag / Verifier Precision / Freeze-Epoch Schedule
        │
        ├──► [1] Policy Objectives (`objectives.py`)
        │       ├── GRPO vs Dr. GRPO unbiased advantage & fixed-constant length normalization
        │       ├── Schulman k3 nonnegative KL estimator: exp(log r) - log r - 1 >= 0
        │       └── Direct Preference Optimization (DPO) margin & numerically stable loss
        │
        ├──► [2] Async SGLang <-> FSDP2 Staleness Bounds (`staleness.py`)
        │       └── Models importance-ratio drift, PPO/GRPO clip fraction, and Kish ESS across lag k
        │
        ├──► [3] Verifier Goodhart Diagnostics (`staleness.py`)
        │       └── Contrasts Oracle pass@N & Execution-Verified RLVR (FP=0) against Noisy Reward Models
        │
        └──► [4] Measured Critical Periods Sweep (`critical_periods.py`)
                └── Companion to NeurIPS 2026 DevAI workshop paper: sweeps freeze epoch k=0..8 with
                    exact 0.0 frozen-weight L2 drift verification
```
