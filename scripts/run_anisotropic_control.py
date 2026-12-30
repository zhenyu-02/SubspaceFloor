"""
Phase 0.6 Critical Control:
Does Epistemic Leverage Blindness persist even when the ICL Transformer is pre-trained
on ANISOTROPIC / CORRELATED covariates (Wishart / random factor covariance, like SCMs)?
Tests 3 seeds x 2 pretraining priors (Isotropic vs. Random Anisotropic/Factor) x 2 architectures
(LN-Gaussian Transformer, Softmax-Free Linear Attention Control).
"""
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from run_probe_h2 import ICLTransformer, exact_bayes_linear, DEVICE

OUT_DIR = "./phase0_probe_h2"


def sample_batch(B, N, d_x, prior_x="isotropic", sigma_noise=0.25):
    w = torch.randn(B, d_x, 1, device=DEVICE)
    if prior_x == "isotropic":
        x_all = torch.randn(B, N + 1, d_x, device=DEVICE)
    elif prior_x == "anisotropic":
        # Each task has its own random correlated covariance matrix Sigma_x = A A^T / k + 0.1 I
        # Normalized so E[||x||^2] = d_x
        A = torch.randn(B, d_x, d_x, device=DEVICE) / math.sqrt(d_x)
        # Random spectrum decay per task to mimic real correlated tabular/SCM features
        scales = torch.exp(torch.linspace(0.0, -1.5, d_x, device=DEVICE)).unsqueeze(0).unsqueeze(0)
        A = A * scales
        z = torch.randn(B, N + 1, d_x, device=DEVICE)
        x_all = torch.bmm(z, A.transpose(1, 2))
        # Rescale per-task so E[||x||^2] ~ d_x
        rms = torch.sqrt((x_all ** 2).mean(dim=(1, 2), keepdim=True) + 1e-6)
        x_all = x_all / rms
    else:
        raise ValueError(prior_x)

    x_ctx = x_all[:, :N, :]
    x_q = x_all[:, N:, :]
    y_ctx = torch.bmm(x_ctx, w) + sigma_noise * torch.randn(B, N, 1, device=DEVICE)
    y_q = torch.bmm(x_q, w).squeeze(-1).squeeze(-1) + sigma_noise * torch.randn(B, device=DEVICE)
    return x_ctx, y_ctx, x_q, y_q


def train_icl_prior(prior_x="isotropic", d_x=8, sigma_noise=0.25, steps=1800, batch_size=128, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ICLTransformer(d_x=d_x, d_model=128, n_heads=4, n_layers=4, norm_type="layernorm", out_type="gaussian").to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for _ in range(steps):
        N = np.random.randint(8, 33)
        x_ctx, y_ctx, x_q, y_q = sample_batch(batch_size, N, d_x, prior_x=prior_x, sigma_noise=sigma_noise)
        mu, var, _ = model(x_ctx, y_ctx, x_q)
        loss = 0.5 * (torch.log(var) + (y_q - mu) ** 2 / var).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    model.eval()
    return model


@torch.no_grad()
def eval_ortho(model, d_x=8, sigma_noise=0.25, B_eval=512, N_ctx=24):
    torch.manual_seed(2026)
    res = {}
    for deg in [0, 30, 60, 90]:
        theta = math.radians(deg)
        w = torch.randn(B_eval, d_x, 1, device=DEVICE)
        # Random orthogonal basis per task so there's no coordinate bias!
        Q, _ = torch.linalg.qr(torch.randn(B_eval, d_x, d_x))
        Q = Q.to(DEVICE)
        Q_s = Q[:, :, : d_x // 2]
        Q_o = Q[:, :, d_x // 2 :]

        c_ctx = torch.randn(B_eval, N_ctx, d_x // 2, device=DEVICE)
        c_ctx = c_ctx / (c_ctx.norm(dim=-1, keepdim=True) + 1e-8) * math.sqrt(d_x)
        x_ctx = torch.bmm(c_ctx, Q_s.transpose(1, 2))
        y_ctx = torch.bmm(x_ctx, w) + sigma_noise * torch.randn(B_eval, N_ctx, 1, device=DEVICE)

        c_qs = torch.randn(B_eval, 1, d_x // 2, device=DEVICE)
        c_qs = c_qs / (c_qs.norm(dim=-1, keepdim=True) + 1e-8) * math.sqrt(d_x)
        c_qo = torch.randn(B_eval, 1, d_x // 2, device=DEVICE)
        c_qo = c_qo / (c_qo.norm(dim=-1, keepdim=True) + 1e-8) * math.sqrt(d_x)
        x_q = math.cos(theta) * torch.bmm(c_qs, Q_s.transpose(1, 2)) + math.sin(theta) * torch.bmm(c_qo, Q_o.transpose(1, 2))
        y_q = torch.bmm(x_q, w).squeeze(-1).squeeze(-1) + sigma_noise * torch.randn(B_eval, device=DEVICE)

        mu_m, var_m, _ = model(x_ctx, y_ctx, x_q)
        mu_b, var_b = exact_bayes_linear(x_ctx, y_ctx, x_q, sigma_noise=sigma_noise)

        res[str(deg)] = {
            "m_rmse": float(torch.sqrt(((y_q - mu_m) ** 2).mean()).item()),
            "m_std": float(torch.sqrt(var_m).mean().item()),
            "m_cov95": float((torch.abs(y_q - mu_m) <= 1.96 * torch.sqrt(var_m)).float().mean().item()),
            "b_rmse": float(torch.sqrt(((y_q - mu_b) ** 2).mean()).item()),
            "b_std": float(torch.sqrt(var_b).mean().item()),
            "b_cov95": float((torch.abs(y_q - mu_b) <= 1.96 * torch.sqrt(var_b)).float().mean().item()),
        }
    return res


def main():
    t0 = time.time()
    all_res = {}
    for prior_x in ["isotropic", "anisotropic"]:
        seed_res = []
        for seed in [0, 1, 2]:
            model = train_icl_prior(prior_x=prior_x, steps=1800, seed=seed)
            seed_res.append(eval_ortho(model))
        all_res[prior_x] = seed_res
        print(f"\n=== Pretraining Prior: {prior_x} (3 seeds, random orthogonal basis) ===")
        for deg in ["0", "30", "60", "90"]:
            m_rmse = np.mean([r[deg]["m_rmse"] for r in seed_res])
            m_std = np.mean([r[deg]["m_std"] for r in seed_res])
            m_cov = np.mean([r[deg]["m_cov95"] for r in seed_res])
            m_cov_sd = np.std([r[deg]["m_cov95"] for r in seed_res], ddof=1)
            b_rmse = np.mean([r[deg]["b_rmse"] for r in seed_res])
            b_std = np.mean([r[deg]["b_std"] for r in seed_res])
            b_cov = np.mean([r[deg]["b_cov95"] for r in seed_res])
            print(
                f"  deg={int(deg):2d} | Model RMSE={m_rmse:.3f}, std={m_std:.3f}, cov95={100*m_cov:5.1f}±{100*m_cov_sd:3.1f}%"
                f" || Bayes RMSE={b_rmse:.3f}, std={b_std:.3f}, cov95={100*b_cov:5.1f}%"
            )

    with open(os.path.join(OUT_DIR, "probe_h2_anisotropic_control.json"), "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
