# Subspace Under-Coverage in Amortized In-Context Models

Official reproduction repository and preprint archive for:

> **Subspace Under-Coverage in Amortized In-Context Models: A Local Optimization Analysis and Empirical Study**  
> Zhenyu Wang (2026)  
> Preprint PDF: [`paper/preprint.pdf`](paper/preprint.pdf)

<p align="center">
  <img src="assets/fig0_intuition_geometry.png" alt="Geometric intuition for subspace under-coverage" width="96%">
</p>

## Overview

Amortized probabilistic models—including tabular prior-data fitted networks (TabPFN), in-context learning (ICL) Transformers, and neural posterior estimators (NPEs)—return predictive intervals in a single forward pass. Because pretraining draws context points and test queries **exchangeably** from the same distribution, deployment can fail silently when a test query has completely normal Euclidean norm yet points along a feature direction that barely varied in the training context.

Across controlled Pre-LN softmax and linear-attention Transformers, frozen **TabPFN v2.0**, and a coherent joint-posterior 1D heat-diffusion NPE, empirical 95% coverage collapses from >95% inside the observed context subspace to **43–59%** in unobserved orthogonal directions (72% on an RMSNorm Riemann head) at unchanged query norm.

This repository provides:
1. **Symbolic verification** of Theorem 1 (invertible leverage invariance & exact multi-D $O(\lambda_j^2)$ gradient decay) and Proposition 1 (coordinate-rescaling-invariant $O(\lambda_j)$ gradient SNR) via SymPy.
2. **Controlled 5-seed Transformer experiments** (distribution-matched Pre-LN softmax, ELU linear attention, RMSNorm Riemann head, 4,000-step budget curves, and width-matched constant-inflation controls).
3. **Frozen foundation model audits** on **TabPFN v2.0**, residual wild bootstrapping (`WildBoot-15`), and closed-form Student-$t$ process conditioning (**EpICL**) across synthetic phase transitions, orthogonal rotations, nonlinear targets, and **6 real-world scientific regime benchmarks** (`Energy`, `Concrete`, `Housing`, `Airfoil`, `CPU-Act`, `Superconductivity`).
4. **Post-hoc safeguard (`SqrtLevFloor`)** and **1D Heat-PDE coherent joint-posterior NPE** experiments with $2\times 2$ mean-vs.-covariance decomposition.

---

## Quick Verification (Zero GPU Required)

All reported paper tables, raw per-query archives, nested monotonicity invariants, and live SymPy symbolic identities can be verified end-to-end in under 5 seconds on CPU:

```bash
pip install numpy scipy sympy
python3 verify_all_tables.py
```

Expected output:
```text
ALL LIVE SYMPY CHECKS, NESTED MONOTONICITY INVARIANTS, AND RAW PER-TASK TABLES VERIFIED (0 ERRORS).
```

---

## Repository Structure

```text
├── verify_all_tables.py      # End-to-end SymPy + raw JSON table verifier
├── requirements.txt          # Minimal Python dependencies
├── paper/
│   └── preprint.pdf          # Full preprint manuscript (with complete proofs & protocols)
├── assets/
│   └── fig0_intuition_geometry.png
├── raw_results/              # Archived per-seed / per-task / per-query JSON outputs (12 files)
└── scripts/                  # Experiment & symbolic verification scripts (17 files)
    ├── verify_theory_v3.py                  # Live SymPy check for Theorem 1 & Proposition 1
    ├── run_prop1_exact_snr.py               # 500k-sample MC & 500-step joint-Adam SNR test
    ├── run_matched_causation.py             # 5-seed distribution-matched Transformer control
    ├── run_domain1_full_suite.py            # Cross-architecture (Pre-LN / RMSNorm / LinAttn)
    ├── run_tmlr_param_and_budget.py         # 4,000-step training-budget persistence control
    ├── kaggle_tabpfn_epicl_rigorous_v3.py   # TabPFN v2.0 phase transition & EpICL rotation audit
    ├── epicl_and_nonlinear_audit.py         # High-dim exchangeable (N<d) & nonlinear controls
    ├── colab_phase4_final_6datasets.py      # 6 real-world scientific regime benchmarks (3 seeds)
    ├── run_coherent_npe_heat.py             # 5-seed coherent joint-posterior 1D Heat-PDE NPE
    └── run_heat_2x2_fast.py                 # 2x2 mean-vs.-covariance blind-sector decomposition
```

---

## Citation

```bibtex
@misc{wang2026subspace,
  title  = {Subspace Under-Coverage in Amortized In-Context Models: A Local Optimization Analysis and Empirical Study},
  author = {Zhenyu Wang},
  year   = {2026},
  url    = {https://github.com/zhenyu-02/SubspaceFloor}
}
```

## License

Released under the [MIT License](LICENSE).
