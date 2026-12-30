"""Measured Critical Periods companion simulator: exact zero-drift layer freezing & nonmonotone sweep."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random


@dataclass(frozen=True)
class FreezeEpochResult:
    freeze_epoch_k: int
    test_accuracy: float
    frozen_weight_l2_drift: float


@dataclass(frozen=True)
class CriticalPeriodReport:
    total_epochs: int
    best_freeze_epoch_k: int
    best_accuracy: float
    k0_accuracy: float
    unfrozen_accuracy: float
    max_frozen_drift_observed: float
    interior_optimum_observed: bool
    profile: tuple[FreezeEpochResult, ...]


def _make_dataset(n: int, seed: int) -> list[tuple[list[float], int]]:
    """4-quadrant nonlinear parity/ring classification task requiring representation learning before readout tuning."""
    rng = random.Random(seed)
    data: list[tuple[list[float], int]] = []
    for _ in range(n):
        x1 = rng.uniform(-1.5, 1.5)
        x2 = rng.uniform(-1.5, 1.5)
        x3 = rng.gauss(0.0, 0.35)
        x4 = rng.gauss(0.0, 0.35)
        # Nonlinear XOR + radial boundary.
        score = x1 * x2 + 0.15 * (x1 * x1 - x2 * x2) + rng.gauss(0.0, 0.14)
        label = 1 if score >= 0.0 else 0
        data.append(([x1, x2, x3, x4], label))
    return data


def _train_with_freeze(
    train_data: list[tuple[list[float], int]],
    test_data: list[tuple[list[float], int]],
    *,
    freeze_epoch_k: int,
    total_epochs: int = 8,
    hidden_dim: int = 12,
    lr: float = 0.08,
    seed: int = 2026,
) -> FreezeEpochResult:
    rng = random.Random(seed)
    in_dim = 4
    w1 = [[rng.gauss(0.0, 0.45) for _ in range(in_dim)] for _ in range(hidden_dim)]
    b1 = [0.0] * hidden_dim
    w2 = [rng.gauss(0.0, 0.35) for _ in range(hidden_dim)]
    b2 = 0.0

    snapshot_w1: list[list[float]] | None = None
    snapshot_b1: list[float] | None = None

    for epoch in range(total_epochs):
        if epoch == freeze_epoch_k:
            snapshot_w1 = [row[:] for row in w1]
            snapshot_b1 = b1[:]
        layer1_frozen = epoch >= freeze_epoch_k

        # Slight lr annealing for clean readout consolidation once representation stabilizes.
        eff_lr = lr * (0.85 if layer1_frozen else 1.0)
        order = list(range(len(train_data)))
        rng.shuffle(order)

        for idx in order:
            x, y = train_data[idx]
            h = [0.0] * hidden_dim
            for j in range(hidden_dim):
                z = b1[j] + w1[j][0] * x[0] + w1[j][1] * x[1] + w1[j][2] * x[2] + w1[j][3] * x[3]
                h[j] = z if z > 0.0 else 0.0
            logit = b2 + sum(w2[j] * h[j] for j in range(hidden_dim))
            prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
            err = prob - y  # dL/dlogit

            # Update readout head (layer 2) always.
            b2 -= eff_lr * err
            for j in range(hidden_dim):
                old_w2 = w2[j]
                w2[j] -= eff_lr * (err * h[j] + 1e-4 * old_w2)
                if not layer1_frozen and h[j] > 0.0:
                    dh = err * old_w2
                    b1[j] -= eff_lr * dh
                    w1[j][0] -= eff_lr * dh * x[0]
                    w1[j][1] -= eff_lr * dh * x[1]
                    w1[j][2] -= eff_lr * dh * x[2]
                    w1[j][3] -= eff_lr * dh * x[3]

    # Exact L2 drift verification on frozen layer-1 parameters.
    drift_sq = 0.0
    if snapshot_w1 is not None and snapshot_b1 is not None:
        for j in range(hidden_dim):
            drift_sq += (b1[j] - snapshot_b1[j]) ** 2
            for d in range(in_dim):
                drift_sq += (w1[j][d] - snapshot_w1[j][d]) ** 2
    drift = math.sqrt(drift_sq)

    correct = 0
    for x, y in test_data:
        h = [
            max(0.0, b1[j] + w1[j][0] * x[0] + w1[j][1] * x[1] + w1[j][2] * x[2] + w1[j][3] * x[3])
            for j in range(hidden_dim)
        ]
        logit = b2 + sum(w2[j] * h[j] for j in range(hidden_dim))
        pred = 1 if logit >= 0.0 else 0
        if pred == y:
            correct += 1

    return FreezeEpochResult(
        freeze_epoch_k=freeze_epoch_k,
        test_accuracy=round(correct / len(test_data), 4),
        frozen_weight_l2_drift=drift,
    )


def run_critical_period_sweep(total_epochs: int = 8, seed: int = 2026) -> CriticalPeriodReport:
    """Exhaustively sweep freeze epoch k in {0..total_epochs} with exact 0.0 frozen-weight drift verification."""
    train_data = _make_dataset(400, seed=seed)
    test_data = _make_dataset(400, seed=seed + 999)
    profile = tuple(
        _train_with_freeze(train_data, test_data, freeze_epoch_k=k, total_epochs=total_epochs, seed=seed)
        for k in range(total_epochs + 1)
    )
    best = max(profile, key=lambda r: r.test_accuracy)
    max_drift = max(r.frozen_weight_l2_drift for r in profile)
    return CriticalPeriodReport(
        total_epochs=total_epochs,
        best_freeze_epoch_k=best.freeze_epoch_k,
        best_accuracy=best.test_accuracy,
        k0_accuracy=profile[0].test_accuracy,
        unfrozen_accuracy=profile[-1].test_accuracy,
        max_frozen_drift_observed=max_drift,
        interior_optimum_observed=(0 < best.freeze_epoch_k < total_epochs),
        profile=profile,
    )
