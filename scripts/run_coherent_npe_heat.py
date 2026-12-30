"""
True Domain 3 (Fixes Codex Gate 2 P0.6!):
COHERENT PARAMETER-POSTERIOR Amortized NPE for the 1D Heat-Diffusion PDE Inverse Problem:
  u(x, t; theta) = sum_{k=1}^K theta_k * exp(-nu * (k*pi)^2 * t) * sin(k*pi*x),  x in [0, 1], t in [0, 0.25]
  Latent physical initial-condition modes: theta ~ N(0, I_K), K = 6.
  Sensors at (x_i, t_i) observe u_i = u(x_i, t_i; theta) + eps_i (eps_i ~ N(0, sigma^2)).

CRITICAL ARCHITECTURAL FIX (P0.6):
  The Amortized NPE takes ONLY sensor observations {(x_i, t_i, u_i)}_{i=1}^N (ZERO query input!)
  and outputs a COHERENT JOINT GAUSSIAN POSTERIOR q_phi(theta | D) = N(mu_theta, L_theta L_theta^T)
  over the K=6 latent physical parameters theta (via Cholesky factor L_theta with positive diagonal!).
  Predictions at ANY new physical space-time coordinate (x_q, t_q) are induced strictly coherently:
    mu(x_q, t_q) = phi(x_q, t_q)^T mu_theta
    var(x_q, t_q) = phi(x_q, t_q)^T (L_theta L_theta^T) phi(x_q, t_q)

Deployment Regime Shift (Blind Physical Sensor Sector):
  - Full-domain exchangeable pretraining: sensors placed across x in [0, 1].
  - Blind-sector deployment: sensors restricted to x in [0, 0.45] (left half of rod),
    evaluating coherent field reconstruction at x_q in [0.1, 0.9] (crossing into the unmonitored right half!).
  - Evaluates (5 seeds): Exchangeable NPE, Non-Exchangeable NPE (30% blind-sector pretraining),
    Frozen Exchangeable NPE + Zero-Retraining Empirical-Bayes Spectral Leverage Floor, and Exact Bayes!
"""
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
OUT_DIR = "./domain3_coherent_npe_heat"
os.makedirs(OUT_DIR, exist_ok=True)

K_MODES = 6
NU = 0.05


def heat_basis(x, t, K=K_MODES, nu=NU):
    """Exact analytical Green's / eigenfunction basis of 1D Heat PDE: (B, N, K)."""
    ks = torch.arange(1, K + 1, device=x.device, dtype=x.dtype).view(1, 1, K)
    decay = torch.exp(-nu * (ks * math.pi) ** 2 * t.unsqueeze(-1))
    spatial = torch.sin(ks * math.pi * x.unsqueeze(-1))
    return decay * spatial  # (B, N, K)


class CoherentHeatNPE(nn.Module):
    """
    Outputs a coherent joint Gaussian posterior q_phi(theta | D) = N(mu_theta, L L^T)
    over latent physical PDE modes theta in R^K. ZERO query input!
    """
    def __init__(self, K=K_MODES, hidden=192):
        super().__init__()
        self.K = K
        # Permutation-invariant DeepSets + Set-Transformer-free encoder over (x_i, t_i, u_i, phi_i)
        self.pt_enc = nn.Sequential(
            nn.Linear(3 + K, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        # Summary head combines mean/std/max pooled sensor embeddings + exact sensor Gram features
        self.post_net = nn.Sequential(
            nn.Linear(2 * hidden + K * K + K + 1, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, K + K * (K + 1) // 2),  # mu_theta (K) + lower-triangular Cholesky L
        )
        tril_idx = torch.tril_indices(K, K)
        self.register_buffer("tril_r", tril_idx[0])
        self.register_buffer("tril_c", tril_idx[1])

    def forward(self, x_s, t_s, u_s):
        # x_s, t_s, u_s: (B, N)
        B, N = x_s.shape
        Phi = heat_basis(x_s, t_s, self.K)  # (B, N, K)
        pt_in = torch.cat([x_s.unsqueeze(-1), t_s.unsqueeze(-1), u_s.unsqueeze(-1), Phi], dim=-1)
        h = self.pt_enc(pt_in)
        h_mean = h.mean(dim=1)
        h_std = h.std(dim=1, unbiased=False)
        gram = (torch.bmm(Phi.transpose(1, 2), Phi) / N).reshape(B, -1)
        xy = torch.bmm(Phi.transpose(1, 2), u_s.unsqueeze(-1)).squeeze(-1) / N
        logN = torch.full((B, 1), math.log(N), device=x_s.device)
        out = self.post_net(torch.cat([h_mean, h_std, gram, xy, logN], dim=-1))

        mu_theta = out[:, : self.K]
        L_flat = out[:, self.K :]
        L = torch.zeros(B, self.K, self.K, device=x_s.device)
        L[:, self.tril_r, self.tril_c] = L_flat
        # Enforce strictly positive diagonal for valid SPD covariance Sigma = L L^T
        diag_idx = torch.arange(self.K, device=x_s.device)
        L[:, diag_idx, diag_idx] = F.softplus(L[:, diag_idx, diag_idx]) + 1e-3
        Sigma_theta = torch.bmm(L, L.transpose(1, 2))
        return mu_theta, L, Sigma_theta


def exact_bayes_heat(x_s, t_s, u_s, sigma_noise=0.1):
    B, N = x_s.shape
    Phi = heat_basis(x_s, t_s, K_MODES)
    eye = torch.eye(K_MODES, device=x_s.device).unsqueeze(0).expand(B, K_MODES, K_MODES)
    prec = eye + (1.0 / sigma_noise**2) * torch.bmm(Phi.transpose(1, 2), Phi)
    cov = torch.linalg.inv(prec)
    rhs = (1.0 / sigma_noise**2) * torch.bmm(Phi.transpose(1, 2), u_s.unsqueeze(-1))
    mu = torch.bmm(cov, rhs).squeeze(-1)
    return mu, cov


def sample_heat_batch(B, N, p_blind=0.0, sigma_noise=0.1):
    theta = torch.randn(B, K_MODES, device=DEVICE)
    x_s = torch.rand(B, N, device=DEVICE)  # full rod [0, 1]
    t_s = torch.rand(B, N, device=DEVICE) * 0.15
    n_b = int(B * p_blind)
    if n_b > 0:
        # Random blind sector: sensors restricted to [0, cut] or [1-cut, 1] with cut in [0.35, 0.65]
        cut = 0.35 + 0.30 * torch.rand(n_b, 1, device=DEVICE)
        x_s[:n_b] = torch.rand(n_b, N, device=DEVICE) * cut
    Phi = heat_basis(x_s, t_s, K_MODES)
    u_s = torch.bmm(Phi, theta.unsqueeze(-1)).squeeze(-1) + sigma_noise * torch.randn(B, N, device=DEVICE)
    return x_s, t_s, u_s, theta


def train_heat_npe(p_blind, seed, steps=2000, batch_size=128):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CoherentHeatNPE().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for _ in range(steps):
        N = np.random.randint(20, 61)
        x_s, t_s, u_s, theta = sample_heat_batch(batch_size, N, p_blind=p_blind)
        mu, L, _ = model(x_s, t_s, u_s)
        # Exact multivariate Gaussian NLL over latent physical parameters theta!
        diff = (theta - mu).unsqueeze(-1)
        z = torch.linalg.solve_triangular(L, diff, upper=False).squeeze(-1)
        logdet = torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(dim=-1)
        loss = (0.5 * (z ** 2).sum(dim=-1) + logdet).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
    model.eval()
    return model


@torch.no_grad()
def eval_blind_sector(model, sigma_noise=0.1, B_eval=512, N=40):
    """Evaluate coherent field predictions u(x_q, t_q=0.02) when sensors ONLY monitor x in [0, 0.45]."""
    torch.manual_seed(9090)
    theta = torch.randn(B_eval, K_MODES, device=DEVICE)
    x_s = torch.rand(B_eval, N, device=DEVICE) * 0.45  # Left half monitored ONLY!
    t_s = torch.rand(B_eval, N, device=DEVICE) * 0.15
    Phi_s = heat_basis(x_s, t_s, K_MODES)
    u_s = torch.bmm(Phi_s, theta.unsqueeze(-1)).squeeze(-1) + sigma_noise * torch.randn(B_eval, N, device=DEVICE)

    mu_m, _, Sig_m = model(x_s, t_s, u_s)
    mu_b, Sig_b = exact_bayes_heat(x_s, t_s, u_s, sigma_noise=sigma_noise)

    # Empirical-Bayes Spectral Leverage Floor in eigenfunction space Phi_s (parameter-free, zero retraining!)
    # Estimate tau2_hat from u_s variance and Phi_s energy; estimate sig2_hat from leave-in-context residual of mu_m
    u_hat_s = torch.bmm(Phi_s, mu_m.unsqueeze(-1)).squeeze(-1)
    sig2_hat = torch.clamp(((u_s - u_hat_s) ** 2).mean(dim=1), min=1e-4)
    tr_cov = (Phi_s ** 2).sum(dim=-1).mean(dim=-1)
    tau2_hat = torch.clamp((u_s.var(dim=1) - sig2_hat) / (tr_cov + 1e-8), min=1e-3)
    eye = torch.eye(K_MODES, device=DEVICE).unsqueeze(0).expand(B_eval, K_MODES, K_MODES)
    A = eye + (tau2_hat / sig2_hat).view(B_eval, 1, 1) * torch.bmm(Phi_s.transpose(1, 2), Phi_s)
    Sig_floor = tau2_hat.view(B_eval, 1, 1) * torch.linalg.inv(A)

    res = {}
    for xq_val in [0.20, 0.40, 0.55, 0.70, 0.85]:
        x_q = torch.full((B_eval, 1), xq_val, device=DEVICE)
        t_q = torch.full((B_eval, 1), 0.02, device=DEVICE)
        phi_q = heat_basis(x_q, t_q, K_MODES)  # (B, 1, K)
        u_true = torch.bmm(phi_q, theta.unsqueeze(-1)).squeeze(-1).squeeze(-1)

        pred_m = torch.bmm(phi_q, mu_m.unsqueeze(-1)).squeeze(-1).squeeze(-1)
        var_m = torch.bmm(torch.bmm(phi_q, Sig_m), phi_q.transpose(1, 2)).squeeze(-1).squeeze(-1)
        var_fl = torch.bmm(torch.bmm(phi_q, Sig_floor), phi_q.transpose(1, 2)).squeeze(-1).squeeze(-1)
        var_cal = torch.maximum(var_m, var_fl)

        pred_b = torch.bmm(phi_q, mu_b.unsqueeze(-1)).squeeze(-1).squeeze(-1)
        var_b = torch.bmm(torch.bmm(phi_q, Sig_b), phi_q.transpose(1, 2)).squeeze(-1).squeeze(-1)

        def winkler(y, m, v):
            sd = torch.sqrt(torch.clamp(v, min=1e-8))
            lo, hi = m - 1.96 * sd, m + 1.96 * sd
            return float(((hi - lo) + 40.0 * torch.clamp(lo - y, min=0.0) + 40.0 * torch.clamp(y - hi, min=0.0)).mean().item())

        res[f"{xq_val:.2f}"] = {
            "m_rmse": float(torch.sqrt(((u_true - pred_m) ** 2).mean()).item()),
            "m_std": float(torch.sqrt(var_m).mean().item()),
            "m_cov95": float((torch.abs(u_true - pred_m) <= 1.96 * torch.sqrt(var_m)).float().mean().item()),
            "m_winkler95": winkler(u_true, pred_m, var_m),
            "cal_cov95": float((torch.abs(u_true - pred_m) <= 1.96 * torch.sqrt(var_cal)).float().mean().item()),
            "cal_winkler95": winkler(u_true, pred_m, var_cal),
            "b_rmse": float(torch.sqrt(((u_true - pred_b) ** 2).mean()).item()),
            "b_std": float(torch.sqrt(var_b).mean().item()),
            "b_cov95": float((torch.abs(u_true - pred_b) <= 1.96 * torch.sqrt(var_b)).float().mean().item()),
            "b_winkler95": winkler(u_true, pred_b, var_b),
        }
    return res


def main():
    t0 = time.time()
    out = {}
    for label, p_b in [("HeatNPE_Exch", 0.0), ("HeatNPE_NonExch", 0.3)]:
        sr = []
        for s in [0, 1, 2, 3, 4]:
            m = train_heat_npe(p_b, seed=s)
            sr.append({"seed": s, "positions": eval_blind_sector(m)})
        out[label] = sr
        print(f"\n=== Domain 3 (Coherent Joint Posterior NPE on 1D Heat PDE): {label} (5 seeds) ===")
        for xp in ["0.20", "0.40", "0.55", "0.70", "0.85"]:
            c = np.mean([r["positions"][xp]["m_cov95"] * 100 for r in sr])
            c_sd = np.std([r["positions"][xp]["m_cov95"] * 100 for r in sr], ddof=1)
            cf = np.mean([r["positions"][xp]["cal_cov95"] * 100 for r in sr])
            wi = np.mean([r["positions"][xp]["m_winkler95"] for r in sr])
            wif = np.mean([r["positions"][xp]["cal_winkler95"] for r in sr])
            bc = np.mean([r["positions"][xp]["b_cov95"] * 100 for r in sr])
            print(f"  x_q={xp} | NPE cov95={c:5.1f}±{c_sd:3.1f}% (IS={wi:5.2f}) | +Floor={cf:5.1f}% (IS={wif:5.2f}) | Bayes={bc:5.1f}%")

    with open(os.path.join(OUT_DIR, "coherent_heat_npe_5seed.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved coherent_heat_npe_5seed.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
