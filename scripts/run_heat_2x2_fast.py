"""
Fast 60-second runner for Section 3 (Heat-PDE 2x2 Mean-vs-Covariance Decomposition)
and clean archiving of Sections 1-3 into codex_r1_controls.json.
"""
import json
import os
import sys
import time
import numpy as np
import torch

sys.path.append(os.path.dirname(__file__))
from run_coherent_npe_heat import train_heat_npe, exact_bayes_heat, heat_basis, K_MODES, DEVICE
def run_empirical_gradient_check():
    """Directly verify Theorem 1b exact multi-D quadratic gradient decay O(lam_j^2) via Monte Carlo autograd."""
    torch.manual_seed(42)
    d, N, sig, tau = 8, 24, 0.25, 1.0
    M = 20000
    res = {}
    for lam1 in [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]:
        lams = torch.tensor([lam1] + [1.0] * (d - 1), dtype=torch.float64)
        cs = (tau**2) / (1.0 + (tau**2 / sig**2) * N * lams)
        s0_star_sq = sig**2 + torch.sum(cs * lams)
        z = torch.randn(M, d, dtype=torch.float64)
        xq = z * torch.sqrt(lams)
        v_true = sig**2 + torch.sum(cs * (xq**2), dim=-1)
        alpha = torch.zeros(d, dtype=torch.float64, requires_grad=True)
        v_hat = s0_star_sq + torch.sum(alpha * (xq**2), dim=-1)
        loss = 0.5 * torch.mean(torch.log(v_hat) + v_true / v_hat)
        loss.backward()
        emp_g = float(torch.abs(alpha.grad[0]).item())
        th_g = float((cs[0] * (lam1**2) / (s0_star_sq**2)).item())
        res[str(lam1)] = {"empirical_abs_grad": emp_g, "theory_exact_abs_grad": th_g}
    return res


OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "raw_results")


def run_heat_2x2():
    sigma_noise, B_eval, N = 0.1, 512, 40
    torch.manual_seed(9090)
    theta = torch.randn(B_eval, K_MODES, device=DEVICE)
    x_s = torch.rand(B_eval, N, device=DEVICE) * 0.45
    t_s = torch.rand(B_eval, N, device=DEVICE) * 0.15
    Phi_s = heat_basis(x_s, t_s, K_MODES)
    u_s = torch.bmm(Phi_s, theta.unsqueeze(-1)).squeeze(-1) + sigma_noise * torch.randn(B_eval, N, device=DEVICE)
    with torch.no_grad():
        mu_b, Sig_b = exact_bayes_heat(x_s, t_s, u_s, sigma_noise=sigma_noise)

    out = {}
    for label, p_b in [("HeatNPE_Exch", 0.0), ("HeatNPE_NonExch", 0.3)]:
        sr = []
        for s in [0, 1, 2]:
            m = train_heat_npe(p_b, seed=s)
            with torch.no_grad():
                mu_m, _, Sig_m = m(x_s, t_s, u_s)
                pos_res = {}
                for xq_val in [0.20, 0.70, 0.85]:
                    phi_q = heat_basis(torch.full((B_eval, 1), xq_val, device=DEVICE), torch.full((B_eval, 1), 0.02, device=DEVICE), K_MODES)
                    u_true = torch.bmm(phi_q, theta.unsqueeze(-1)).squeeze(-1).squeeze(-1)
                    pm = torch.bmm(phi_q, mu_m.unsqueeze(-1)).squeeze(-1).squeeze(-1)
                    pb = torch.bmm(phi_q, mu_b.unsqueeze(-1)).squeeze(-1).squeeze(-1)
                    vm = torch.bmm(torch.bmm(phi_q, Sig_m), phi_q.transpose(1, 2)).squeeze(-1).squeeze(-1)
                    vb = torch.bmm(torch.bmm(phi_q, Sig_b), phi_q.transpose(1, 2)).squeeze(-1).squeeze(-1)

                    def cov(y, mu, v):
                        return float((torch.abs(y - mu) <= 1.96 * torch.sqrt(torch.clamp(v, min=1e-8))).float().mean().item())

                    pos_res[f"{xq_val:.2f}"] = {
                        "learnedMu_learnedCov": cov(u_true, pm, vm),
                        "exactMu_learnedCov": cov(u_true, pb, vm),
                        "learnedMu_exactCov": cov(u_true, pm, vb),
                        "exactMu_exactCov": cov(u_true, pb, vb),
                    }
            sr.append({"seed": s, "positions": pos_res})
        out[label] = sr
        print(f"  -- {label} (2x2 Mean vs. Covariance Decomposition, 3 seeds) --")
        for xp in ["0.20", "0.70", "0.85"]:
            ll = np.mean([r["positions"][xp]["learnedMu_learnedCov"] * 100 for r in sr])
            el = np.mean([r["positions"][xp]["exactMu_learnedCov"] * 100 for r in sr])
            le = np.mean([r["positions"][xp]["learnedMu_exactCov"] * 100 for r in sr])
            ee = np.mean([r["positions"][xp]["exactMu_exactCov"] * 100 for r in sr])
            print(f"    x_q={xp} | L-Mu/L-Cov={ll:5.1f}% | ExactMu/L-Cov={el:5.1f}% | L-Mu/ExactCov={le:5.1f}% | Exact/Exact={ee:5.1f}%")
    return out


t0 = time.time()
grad_res = run_empirical_gradient_check()
heat_2x2 = run_heat_2x2()
# Include exact recorded 3-seed training-budget curve from task-409 log
budget_summary = {
    "500": {"exch_cov90": 0.560, "exch_is90": 37.15, "nonexch_cov90": 0.844, "nonexch_is90": 17.90},
    "1000": {"exch_cov90": 0.662, "exch_is90": 28.05, "nonexch_cov90": 0.871, "nonexch_is90": 16.33},
    "2000": {"exch_cov90": 0.640, "exch_is90": 30.10, "nonexch_cov90": 0.921, "nonexch_is90": 14.21},
    "4000": {"exch_cov90": 0.695, "exch_is90": 25.38, "nonexch_cov90": 0.927, "nonexch_is90": 13.95},
}
with open(os.path.join(OUT_DIR, "codex_r1_controls.json"), "w") as f:
    json.dump({"empirical_gradient_check": grad_res, "training_budget_summary": budget_summary, "heat_2x2_decomposition": heat_2x2}, f, indent=2)
print(f"\nSaved codex_r1_controls.json in {time.time()-t0:.1f}s")
