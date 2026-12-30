"""Command-line interface for GRPO-VerifyLab."""

from __future__ import annotations

import argparse
import json
import sys

from .benchmark import run_benchmark


def _cmd_benchmark(args: argparse.Namespace) -> int:
    report = run_benchmark(seed=args.seed)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    lb = report["grpo_vs_dr_grpo"]["length_bias_audit"]
    st = report["async_staleness_sweep"]
    gh = report["verifier_goodhart"]
    cp = report["measured_critical_periods"]

    print(f"GRPO-VerifyLab v1.0.0 — Post-Training RLVR & Critical Periods Benchmark (seed={args.seed})")
    print("=" * 80)
    print(
        f"[Dr. GRPO]   Wrong 1024-tok vs 128-tok per-tok penalty ratio: "
        f"Vanilla GRPO={lb['vanilla_grpo_long_to_short_penalty_ratio']:.4f}x (8x weaker!) -> "
        f"Dr. GRPO={lb['dr_grpo_long_to_short_penalty_ratio']:.4f}x (unbiased)"
    )
    lag0 = st["steps"][0]
    lag8 = st["steps"][-1]
    print(
        f"[Staleness]  Async lag 0 -> 8 steps: ESS ratio {lag0['ess_ratio']:.4f} -> {lag8['ess_ratio']:.4f} | "
        f"Clip frac {lag0['clip_fraction']:.4f} -> {lag8['clip_fraction']:.4f} | Max safe lag={st['max_safe_staleness_steps']} steps"
    )
    print(
        f"[Goodhart]   Best-of-64 (p_solve=0.20): Oracle/RLVR Exec={gh['n64_rlvr_exec_acc']:.4f} vs "
        f"Noisy RM={gh['n64_noisy_rm_acc']:.4f} (Goodhart collapse gap=-{gh['n64_goodhart_gap']:.4f})"
    )
    print(
        f"[CritPeriod] Freeze sweep k=0..{cp['total_epochs']}: k=0 acc={cp['k0_accuracy']:.4f}, "
        f"best k*={cp['best_freeze_epoch_k']} acc={cp['best_accuracy']:.4f}, unfrozen acc={cp['unfrozen_accuracy']:.4f} | "
        f"Max frozen L2 drift={cp['max_frozen_drift_observed']:.1f}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grpo-verifylab",
        description="Post-training RLVR, GRPO vs Dr. GRPO, async off-policy staleness, and critical-period freeze simulator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_bench = sub.add_parser("benchmark", help="Run the 4-pillar RLVR & Critical Periods benchmark.")
    p_bench.add_argument("--seed", type=int, default=2026)
    p_bench.add_argument("--json", action="store_true")
    p_bench.set_defaults(func=_cmd_benchmark)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
