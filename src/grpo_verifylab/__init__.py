"""GRPO-VerifyLab: Post-training RLVR, GRPO/Dr. GRPO, async staleness & critical-period research sandbox."""

from .benchmark import run_benchmark
from .critical_periods import CriticalPeriodReport, FreezeEpochResult, run_critical_period_sweep
from .objectives import (
    DPOLossResult,
    GRPOLossBreakdown,
    clipped_grpo_loss,
    dpo_loss,
    dr_grpo_advantages,
    grpo_advantages,
    schulman_k3_kl,
)
from .staleness import (
    LengthBiasComparison,
    StalenessProfile,
    VerifierGoodhartPoint,
    audit_grpo_length_bias,
    simulate_async_staleness,
    simulate_verifier_goodhart,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "CriticalPeriodReport",
    "DPOLossResult",
    "FreezeEpochResult",
    "GRPOLossBreakdown",
    "LengthBiasComparison",
    "StalenessProfile",
    "VerifierGoodhartPoint",
    "audit_grpo_length_bias",
    "clipped_grpo_loss",
    "dpo_loss",
    "dr_grpo_advantages",
    "grpo_advantages",
    "run_benchmark",
    "run_critical_period_sweep",
    "schulman_k3_kl",
    "simulate_async_staleness",
    "simulate_verifier_goodhart",
]
