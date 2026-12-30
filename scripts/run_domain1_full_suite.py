"""
Phase 2 Publication-Grade Domain 1 Full Suite (5 seeds, Local M4 MPS):
Evaluates 3 distinct ICL architectures:
  1. Pre-LN Softmax Transformer (Gaussian head)
  2. RMSNorm Softmax Transformer (Riemann / Bar-distribution head, TabPFN-style)
  3. Softmax-Free Linear-Attention Transformer (Gaussian head)
Under:
  (A) Exchangeable anisotropic pretraining (p=0.0)
  (B) Causal Non-Exchangeable pretraining (p=0.3, identical arch/capacity/steps)
  (C) Frozen Exchangeable + Refined Pure-Epistemic Spectral Leverage Floor (zero retraining)
  (D) Exact Bayesian Posterior & Closed-Form Theorem 2 Prediction
Across:
  - 7 fixed-norm orthogonal rotation angles: deg in [0, 15, 30, 45, 60, 75, 90]
  - 8 minor-axis observability values: lam in [0, 1e-4, 1e-3, 5e-3, 2e-2, 1e-1, 0.5, 1.0] (at deg=60)
Saves complete per-seed raw JSON for zero-tolerance verify_all_tables.py and Figure 1/2/3 generation.
"""
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(os.path.dirname(__file__))
from run_probe_h2 import ICLTransformer, exact_bayes_linear, DEVICE
from run_cross_arch import LinearAttnICL
from run_causal_intervention import sample_nonexchangeable_batch

OUT_DIR = "./phase2_domain1_full"
os.makedirs(OUT_DIR, exist_ok=True)


def refined_epistemic_floor(x_ctx, y_ctx, x_q, model_var_ctx_med):
    """
    Refined Pure-Epistemic Spectral Leverage Floor (parameter-free, zero retraining):
    Uses the model's OWN in-context median variance (model_var_ctx_med) as the noise scale,
    avoiding linear-misspecification noise inflation on nonlinear tasks.
    Returns var_epi_floor = tau2_hat * x_q^T (I + (tau2_hat / sig2) X^T X)^{-1} x_q.
    """
    B, N, d = x_ctx.shape
    var_y = y_ctx.var(dim=1).squeeze(-1)  # (B,)
    tr_cov = (x_ctx ** 2).sum(dim=-1).mean(dim=-1)  # (B,)
    sig2 = torch.clamp(model_var_ctx_med, min=1e-4)
    tau2_hat = torch.clamp((var_y - sig2) / (tr_cov + 1e-8), min=1e-4)

    eye = torch.eye(d, device=x_ctx.device).unsqueeze(0).expand(B, d, d)
    A = eye + (tau2_hat / sig2).view(B, 1, 1) * torch.bmm(x_ctx.transpose(1, 2), x_ctx)
    A_inv = torch.linalg.inv(A)
    var_epi = tau2_hat * torch.bmm(torch.bmm(x_q, A_inv), x_q.transpose(1, 2)).squeeze(-1).squeeze(-1)
    return sig2 + var_epi


def train_model(arch_name, p_ne, seed, d_x=8, steps=1800, batch_size=128):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if arch_name == "PreLN_Gauss":
        model = ICLTransformer(d_x=d_x, d_model=128, n_heads=4, n_layers=4, norm_type="layernorm", out_type="gaussian").to(DEVICE)
    elif arch_name == "RMS_Riemann":
        model = ICLTransformer(d_x=d_x, d_model=128, n_heads=4, n_layers=4, norm_type="rmsnorm", out_type="riemann").to(DEVICE)
    elif arch_name == "LinearAttn":
        model = LinearAttnICL(d_x=d_x, d_model=128, n_heads=4, n_layers=4).to(DEVICE)
    else:
        raise ValueError(arch_name)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for _ in range(steps):
        N = np.random.randint(8, 33)
        x_ctx, y_ctx, x_q, y_q = sample_nonexchangeable_batch(batch_size, N, d_x, p_nonexch=p_ne)
        mu, var, logits = model(x_ctx, y_ctx, x_q)
        if arch_name == "RMS_Riemann":
            idx = torch.clamp(((y_q + model.y_range) / (2 * model.y_range) * model.n_bins).long(), 0, model.n_bins - 1)
            loss = F.cross_entropy(logits, idx)
        else:
            loss = 0.5 * (torch.log(var) + (y_q - mu) ** 2 / var).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    model.eval()
    return model


@torch.no_grad()
def eval_model_full(model, d_x=8, N_ctx=24, sigma_noise=0.25, B_eval=512):
    torch.manual_seed(20261229)
    out = {"angle_sweep": {}, "lambda_sweep": {}}

    # Pre-generate random orthogonal bases on CPU -> MPS
    Q_all, _ = torch.linalg.qr(torch.randn(B_eval, d_x, d_x))
    Q_all = Q_all.to(DEVICE)
    Q_s, Q_o = Q_all[:, :, : d_x // 2], Q_all[:, :, d_x // 2 :]
    w_all = torch.randn(B_eval, d_x, 1, device=DEVICE)

    # 1. Angle sweep (lam = 0, exact fixed norm sqrt(d_x))
    c_ctx = torch.randn(B_eval, N_ctx, d_x // 2, device=DEVICE)
    c_ctx = c_ctx / (c_ctx.norm(dim=-1, keepdim=True) + 1e-8) * math.sqrt(d_x)
    x_ctx = torch.bmm(c_ctx, Q_s.transpose(1, 2))
    y_ctx = torch.bmm(x_ctx, w_all) + sigma_noise * torch.randn(B_eval, N_ctx, 1, device=DEVICE)

    # Estimate model's own in-context variance on a held-out in-subspace probe (deg=0)
    c_id = torch.randn(B_eval, 1, d_x // 2, device=DEVICE)
    c_id = c_id / (c_id.norm(dim=-1, keepdim=True) + 1e-8) * math.sqrt(d_x)
    _, var_id_ref, _ = model(x_ctx, y_ctx, torch.bmm(c_id, Q_s.transpose(1, 2)))

    c_qs = torch.randn(B_eval, 1, d_x // 2, device=DEVICE)
    c_qs = c_qs / (c_qs.norm(dim=-1, keepdim=True) + 1e-8) * math.sqrt(d_x)
    c_qo = torch.randn(B_eval, 1, d_x // 2, device=DEVICE)
    c_qo = c_qo / (c_qo.norm(dim=-1, keepdim=True) + 1e-8) * math.sqrt(d_x)
    eps_q = sigma_noise * torch.randn(B_eval, device=DEVICE)

    for deg in [0, 15, 30, 45, 60, 75, 90]:
        theta = math.radians(deg)
        x_q = math.cos(theta) * torch.bmm(c_qs, Q_s.transpose(1, 2)) + math.sin(theta) * torch.bmm(c_qo, Q_o.transpose(1, 2))
        y_q = torch.bmm(x_q, w_all).squeeze(-1).squeeze(-1) + eps_q

        mu_m, var_m, _ = model(x_ctx, y_ctx, x_q)
        mu_b, var_b = exact_bayes_linear(x_ctx, y_ctx, x_q, sigma_noise=sigma_noise)
        var_fl = refined_epistemic_floor(x_ctx, y_ctx, x_q, var_id_ref)
        var_cal = torch.maximum(var_m, var_fl)

        out["angle_sweep"][str(deg)] = {
            "m_rmse": float(torch.sqrt(((y_q - mu_m) ** 2).mean()).item()),
            "m_std": float(torch.sqrt(var_m).mean().item()),
            "m_cov95": float((torch.abs(y_q - mu_m) <= 1.96 * torch.sqrt(var_m)).float().mean().item()),
            "cal_std": float(torch.sqrt(var_cal).mean().item()),
            "cal_cov95": float((torch.abs(y_q - mu_m) <= 1.96 * torch.sqrt(var_cal)).float().mean().item()),
            "blind_idx": float((torch.sqrt(var_fl) / torch.sqrt(var_m)).mean().item()),
            "b_rmse": float(torch.sqrt(((y_q - mu_b) ** 2).mean()).item()),
            "b_std": float(torch.sqrt(var_b).mean().item()),
            "b_cov95": float((torch.abs(y_q - mu_b) <= 1.96 * torch.sqrt(var_b)).float().mean().item()),
        }

    # 2. Minor-axis observability lambda_min sweep at deg=60
    theta60 = math.radians(60.0)
    x_q60 = math.cos(theta60) * torch.bmm(c_qs, Q_s.transpose(1, 2)) + math.sin(theta60) * torch.bmm(c_qo, Q_o.transpose(1, 2))
    y_q60 = torch.bmm(x_q60, w_all).squeeze(-1).squeeze(-1) + eps_q

    z_s = torch.randn(B_eval, N_ctx, d_x // 2, device=DEVICE)
    z_o = torch.randn(B_eval, N_ctx, d_x // 2, device=DEVICE)
    eps_ctx = sigma_noise * torch.randn(B_eval, N_ctx, 1, device=DEVICE)

    for lam in [0.0, 1e-4, 1e-3, 5e-3, 2e-2, 1e-1, 0.5, 1.0]:
        xc = torch.bmm(z_s, Q_s.transpose(1, 2)) + math.sqrt(lam) * torch.bmm(z_o, Q_o.transpose(1, 2))
        rms = torch.sqrt((xc ** 2).mean(dim=(1, 2), keepdim=True) + 1e-8)
        xc = xc / rms
        yc = torch.bmm(xc, w_all) + eps_ctx

        _, var_id_l, _ = model(xc, yc, torch.bmm(c_id, Q_s.transpose(1, 2)))
        mu_m, var_m, _ = model(xc, yc, x_q60)
        mu_b, var_b = exact_bayes_linear(xc, yc, x_q60, sigma_noise=sigma_noise)
        var_fl = refined_epistemic_floor(xc, yc, x_q60, var_id_l)
        var_cal = torch.maximum(var_m, var_fl)

        out["lambda_sweep"][str(lam)] = {
            "m_rmse": float(torch.sqrt(((y_q60 - mu_m) ** 2).mean()).item()),
            "m_std": float(torch.sqrt(var_m).mean().item()),
            "m_cov95": float((torch.abs(y_q60 - mu_m) <= 1.96 * torch.sqrt(var_m)).float().mean().item()),
            "cal_cov95": float((torch.abs(y_q60 - mu_m) <= 1.96 * torch.sqrt(var_cal)).float().mean().item()),
            "blind_idx": float((torch.sqrt(var_fl) / torch.sqrt(var_m)).mean().item()),
            "b_std": float(torch.sqrt(var_b).mean().item()),
            "b_cov95": float((torch.abs(y_q60 - mu_b) <= 1.96 * torch.sqrt(var_b)).float().mean().item()),
        }
    return out


def main():
    t0 = time.time()
    seeds = [0, 1, 2, 3, 4]
    all_res = {}
    for arch in ["PreLN_Gauss", "RMS_Riemann", "LinearAttn"]:
        for regime, p_ne in [("Exch", 0.0), ("NonExch", 0.3)]:
            key = f"{arch}_{regime}"
            sr = []
            for s in seeds:
                m = train_model(arch, p_ne, s, steps=1500)
                sr.append(eval_model_full(m))
            all_res[key] = sr
            c0 = np.mean([r["angle_sweep"]["0"]["m_cov95"] for r in sr])
            c60 = np.mean([r["angle_sweep"]["60"]["m_cov95"] for r in sr])
            c60_sd = np.std([r["angle_sweep"]["60"]["m_cov95"] for r in sr], ddof=1)
            c90 = np.mean([r["angle_sweep"]["90"]["m_cov95"] for r in sr])
            c90_sd = np.std([r["angle_sweep"]["90"]["m_cov95"] for r in sr], ddof=1)
            fl90 = np.mean([r["angle_sweep"]["90"]["cal_cov95"] for r in sr])
            print(f"[{key:18s}] 5-seed | deg0={100*c0:5.1f}% | deg60={100*c60:5.1f}±{100*c60_sd:3.1f}% | deg90={100*c90:5.1f}±{100*c90_sd:3.1f}% | +Floor90={100*fl90:5.1f}%")

    with open(os.path.join(OUT_DIR, "domain1_5seed_full.json"), "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nSaved domain1_5seed_full.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
