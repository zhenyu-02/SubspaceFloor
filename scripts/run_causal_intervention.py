"""
Phase 1 Causal Mechanism Test (Local MPS, ~90s):
Tests the EXACT causal prediction of the Exchangeability Cancellation Theorem:
  Holding architecture, capacity, optimizer, and total steps 100% IDENTICAL:
  - Control A (Exchangeable Anisotropic Pretraining): x_ctx, x_q i.i.d. from correlated Sigma_T.
  - Intervention B (Non-Exchangeable Leverage-Exposing Pretraining): in 30% of training episodes,
    x_ctx lies in a random subspace / correlated Sigma_T while x_q is rotated by a random angle
    theta into the orthogonal complement (EXACT SAME NORM!).
Prediction:
  If Exchangeability (NOT architecture capacity or LayerNorm) is the root cause,
  Intervention B will ELIMINATE Epistemic Leverage Blindness and restore Bayes-optimal std & ~95% coverage
  across ALL angles deg in [0, 30, 60, 90]!
"""
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn

from run_probe_h2 import ICLTransformer, exact_bayes_linear, DEVICE
from run_anisotropic_control import eval_ortho

OUT_DIR = "./phase0_probe_h2"


def sample_nonexchangeable_batch(B, N, d_x, p_nonexch=0.3, sigma_noise=0.25):
    w = torch.randn(B, d_x, 1, device=DEVICE)
    # Random orthogonal basis on CPU -> MPS
    Q, _ = torch.linalg.qr(torch.randn(B, d_x, d_x))
    Q = Q.to(DEVICE)

    # Anisotropic context covariance
    scales = torch.exp(torch.linspace(0.0, -1.5, d_x, device=DEVICE)).unsqueeze(0).unsqueeze(0)
    z_all = torch.randn(B, N + 1, d_x, device=DEVICE) * scales
    x_all = torch.bmm(z_all, Q.transpose(1, 2))
    rms = torch.sqrt((x_all ** 2).mean(dim=(1, 2), keepdim=True) + 1e-6)
    x_all = x_all / rms

    x_ctx = x_all[:, :N, :].clone()
    x_q = x_all[:, N:, :].clone()

    # For p_nonexch fraction of batch, make context lie in a random rank-r subspace and rotate query out!
    n_ne = int(B * p_nonexch)
    if n_ne > 0:
        r = np.random.randint(2, d_x - 1)
        Q_s = Q[:n_ne, :, :r]
        Q_o = Q[:n_ne, :, r:]
        c_ctx = torch.randn(n_ne, N, r, device=DEVICE)
        c_ctx = c_ctx / (c_ctx.norm(dim=-1, keepdim=True) + 1e-8) * math.sqrt(d_x)
        x_ctx[:n_ne] = torch.bmm(c_ctx, Q_s.transpose(1, 2))

        theta = torch.rand(n_ne, 1, 1, device=DEVICE) * (math.pi / 2.0)
        c_qs = torch.randn(n_ne, 1, r, device=DEVICE)
        c_qs = c_qs / (c_qs.norm(dim=-1, keepdim=True) + 1e-8) * math.sqrt(d_x)
        c_qo = torch.randn(n_ne, 1, d_x - r, device=DEVICE)
        c_qo = c_qo / (c_qo.norm(dim=-1, keepdim=True) + 1e-8) * math.sqrt(d_x)
        x_q[:n_ne] = torch.cos(theta) * torch.bmm(c_qs, Q_s.transpose(1, 2)) + torch.sin(theta) * torch.bmm(c_qo, Q_o.transpose(1, 2))

    y_ctx = torch.bmm(x_ctx, w) + sigma_noise * torch.randn(B, N, 1, device=DEVICE)
    y_q = torch.bmm(x_q, w).squeeze(-1).squeeze(-1) + sigma_noise * torch.randn(B, device=DEVICE)
    return x_ctx, y_ctx, x_q, y_q


def train_and_test(p_nonexch, seeds=(0, 1, 2), steps=1800):
    d_x = 8
    seed_res = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = ICLTransformer(d_x=d_x, d_model=128, n_heads=4, n_layers=4, norm_type="layernorm", out_type="gaussian").to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        for _ in range(steps):
            N = np.random.randint(8, 33)
            x_ctx, y_ctx, x_q, y_q = sample_nonexchangeable_batch(128, N, d_x, p_nonexch=p_nonexch)
            mu, var, _ = model(x_ctx, y_ctx, x_q)
            loss = 0.5 * (torch.log(var) + (y_q - mu) ** 2 / var).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        model.eval()
        seed_res.append(eval_ortho(model))
    return seed_res


def main():
    t0 = time.time()
    res = {}
    for label, p_ne in [("Exchangeable (p=0.0)", 0.0), ("Non-Exchangeable (p=0.3)", 0.3)]:
        sr = train_and_test(p_ne, seeds=(0, 1, 2), steps=1800)
        res[label] = sr
        print(f"\n=== {label} (3 seeds, identical arch/steps) ===")
        for deg in ["0", "30", "60", "90"]:
            m_rmse = np.mean([r[deg]["m_rmse"] for r in sr])
            m_std = np.mean([r[deg]["m_std"] for r in sr])
            m_cov = np.mean([r[deg]["m_cov95"] for r in sr])
            m_cov_sd = np.std([r[deg]["m_cov95"] for r in sr], ddof=1)
            b_std = np.mean([r[deg]["b_std"] for r in sr])
            b_cov = np.mean([r[deg]["b_cov95"] for r in sr])
            print(
                f"  deg={int(deg):2d} | RMSE={m_rmse:.3f} | std={m_std:.3f} (Bayes {b_std:.3f}) | cov95={100*m_cov:5.1f}±{100*m_cov_sd:3.1f}% (Bayes {100*b_cov:5.1f}%)"
            )
    with open(os.path.join(OUT_DIR, "causal_exchangeability_intervention.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
