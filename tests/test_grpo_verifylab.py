"""Unit and invariant tests for GRPO-VerifyLab."""

from __future__ import annotations

import unittest

from grpo_verifylab import (
    audit_grpo_length_bias,
    clipped_grpo_loss,
    dpo_loss,
    dr_grpo_advantages,
    grpo_advantages,
    run_benchmark,
    schulman_k3_kl,
    simulate_async_staleness,
)
from grpo_verifylab.cli import main as cli_main


class TestGRPOVerifyLab(unittest.TestCase):
    def test_objectives_and_nonnegative_k3_kl(self) -> None:
        # Identical group rewards yield zero advantages without divide-by-zero.
        self.assertEqual(grpo_advantages([1.0, 1.0, 1.0, 1.0]), [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(dr_grpo_advantages([1.0, 1.0, 0.0, 0.0]), [0.5, 0.5, -0.5, -0.5])

        # Schulman k3 KL is always >= 0 and equals 0 iff logp_policy == logp_ref.
        self.assertAlmostEqual(schulman_k3_kl(-1.5, -1.5), 0.0, places=12)
        for lp in (-5.0, -2.0, -0.5, 0.0):
            self.assertGreaterEqual(schulman_k3_kl(lp, -1.5), 0.0)

        dpo = dpo_loss(-1.0, -2.5, -1.3, -2.0, beta=0.1)
        self.assertTrue(dpo.preference_accurate)
        self.assertGreater(dpo.reward_margin, 0.0)

        loss = clipped_grpo_loss([-1.0, -2.0], [-1.0, -2.0], [-1.0, -2.0], [0.5, -0.5])
        self.assertEqual(loss.clip_fraction, 0.0)
        self.assertEqual(loss.kl_penalty, 0.0)

    def test_length_bias_eliminated_by_dr_grpo(self) -> None:
        lb = audit_grpo_length_bias(wrong_short_len=128, wrong_long_len=1024)
        self.assertAlmostEqual(lb.vanilla_grpo_long_to_short_penalty_ratio, 0.125, places=4)
        self.assertAlmostEqual(lb.dr_grpo_long_to_short_penalty_ratio, 1.0, places=4)

    def test_async_staleness_monotonic_ess_decay(self) -> None:
        s0 = simulate_async_staleness(0, seed=2026)
        s8 = simulate_async_staleness(8, seed=2026)
        self.assertEqual(s0.ess_ratio, 1.0)
        self.assertTrue(s0.within_trust_region)
        self.assertLess(s8.ess_ratio, s0.ess_ratio)
        self.assertGreater(s8.clip_fraction, s0.clip_fraction)

    def test_full_benchmark_and_zero_frozen_drift(self) -> None:
        report = run_benchmark(seed=2026)
        cp = report["measured_critical_periods"]
        self.assertEqual(cp["max_frozen_drift_observed"], 0.0)
        self.assertGreater(cp["best_accuracy"], cp["k0_accuracy"])
        gh = report["verifier_goodhart"]
        self.assertGreater(gh["n64_rlvr_exec_acc"], gh["n64_noisy_rm_acc"])
        self.assertEqual(cli_main(["benchmark", "--seed", "2026", "--json"]), 0)


if __name__ == "__main__":
    unittest.main()
