# GRPO-VerifyLab

[![CI](https://github.com/Bilwasiva/grpo-verifylab/actions/workflows/ci.yml/badge.svg)](https://github.com/Bilwasiva/grpo-verifylab/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20stdlib%20only-0d9488.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

**Zero-dependency Post-Training RLVR, GRPO vs Dr. GRPO, async off-policy staleness, verifier Goodhart diagnostics, and Measured Critical Periods research sandbox.**

Pure Python 3.10–3.13 standard library—including the companion zero-drift freeze-timing sweep simulator for *Measured Critical Periods: Freeze Timing Produces a Nonmonotone Accuracy Profile* (NeurIPS 2026 DevAI Workshop).

---

## Executed Benchmark Results (`grpo-verifylab benchmark --seed 2026`)

| Research Diagnostic Pillar | Measured Result |
|---|---|
| **GRPO vs Dr. GRPO Length-Bias Audit** (`1024` vs `128` tok wrong outputs) | Vanilla GRPO shrinks per-token penalty to **`0.1250×`** (`8×` weaker, driving verbose wrong completions) -> **Dr. GRPO restores exact `1.0000×` unbiased penalty** |
| **Async SGLang → FSDP2 Off-Policy Staleness** (`lag = 0..8` steps) | Clip fraction rises `0.0000 -> 0.4333`, ESS ratio drops `1.0000 -> 0.9340` -> identifies **max safe off-policy lag = `4` steps** |
| **Verifier Goodhart Collapse (`Best-of-64`, `p_solve = 0.20`)** | Execution-Verified RLVR (`FP=0`): **`1.0000`** vs Noisy RM Best-of-N peaking at `0.6500` (`N=32`) and **degrading to `0.6345` at `N=64`** (**`-0.3655` Goodhart collapse**) |
| **Measured Critical Periods Freeze Sweep (`k = 0..8`)** | `k=0`: `0.8350` -> **interior optimum `k* = 3` (`0.9125`)** -> unfrozen `k=8`: `0.8925` · **exact `0.0` frozen-weight L2 drift verified** |

---

## Installation & CLI Quickstart

```bash
pip install git+https://github.com/Bilwasiva/grpo-verifylab.git

# Run the complete 4-pillar post-training RLVR & Critical Periods benchmark
grpo-verifylab benchmark --seed 2026
```

---

## Architecture & Citation

See [ARCHITECTURE.md](ARCHITECTURE.md) and [CITATION.cff](CITATION.cff).

**Author:** Bilwasiva Basu Mallick — [Portfolio](https://bilwasiva.github.io/) · [System Spec](https://bilwasiva.github.io/projects/#spec=grpo-verifylab-oss) · [Open-Source Hub](https://bilwasiva.github.io/opensource/) · [GitHub](https://github.com/Bilwasiva)
