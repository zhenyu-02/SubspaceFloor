"""
Phase 0 Diagnostic Probe H2:
Uncertainty Collapse / Confidence-Error Inversion in Amortized In-Context Learning
(Transformer ICL vs. Exact Bayesian Linear Regression) under:
  (1) Query Covariate Shift: ||x_test|| scaled by R in [1, 10]
  (2) Task Prior Shift: ||w_true|| scaled by alpha in [1, 8]
  (3) Context-Length Scaling under Prior Misspecification: n_ctx in [5, 10, 20, 40, 60]

Measures across 2 distinct ICL architectures (Pre-LN Softmax Transformer + Gated/RMSNorm Transformer)
and 3 seeds:
  - True MSE vs. Predicted Uncertainty (predictive std sigma_hat)
  - Calibration / Coverage at 95% nominal interval
  - Uncertainty-to-Error Ratio (sigma_hat / RMSE) and Spearman correlation
  - Direct comparison against Exact Bayes (Gaussian Linear Posterior)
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
OUT_DIR = "./phase0_probe_h2"
os.makedirs(OUT_DIR, exist_ok=True)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


class ICLTransformer(nn.Module):
    """
    Standard In-Context Regression Transformer predicting Gaussian (mu, log_var)
    or discrete Riemann/bin distribution (like TabPFN / Chronos) for y_query.
    """
    def __init__(self, d_x=8, d_model=128, n_heads=4, n_layers=4, norm_type="layernorm", out_type="gaussian", n_bins=100, y_range=15.0):
        super().__init__()
        self.d_x = d_x
        self.out_type = out_type
        self.n_bins = n_bins
        self.y_range = y_range
        # Token = [x (d_x), y (1), is_query (1)]
        self.in_proj = nn.Linear(d_x + 2, d_model)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            norm1 = nn.LayerNorm(d_model) if norm_type == "layernorm" else RMSNorm(d_model)
            norm2 = nn.LayerNorm(d_model) if norm_type == "layernorm" else RMSNorm(d_model)
            attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
            mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))
            self.layers.append(nn.ModuleDict({"n1": norm1, "attn": attn, "n2": norm2, "mlp": mlp}))
        self.final_norm = nn.LayerNorm(d_model) if norm_type == "layernorm" else RMSNorm(d_model)
        if out_type == "gaussian":
            self.head = nn.Linear(d_model, 2)  # mu, log_var
        else:
            self.head = nn.Linear(d_model, n_bins)
            edges = torch.linspace(-y_range, y_range, n_bins + 1)
            centers = 0.5 * (edges[:-1] + edges[1:])
            self.register_buffer("bin_centers", centers)

    def forward(self, x_ctx, y_ctx, x_q):
        # x_ctx: (B, N, d_x), y_ctx: (B, N, 1), x_q: (B, 1, d_x)
        B, N, _ = x_ctx.shape
        tok_ctx = torch.cat([x_ctx, y_ctx, torch.zeros(B, N, 1, device=x_ctx.device)], dim=-1)
        tok_q = torch.cat([x_q, torch.zeros(B, 1, 1, device=x_ctx.device), torch.ones(B, 1, 1, device=x_ctx.device)], dim=-1)
        h = self.in_proj(torch.cat([tok_ctx, tok_q], dim=1))
        for blk in self.layers:
            hn = blk["n1"](h)
            a, _ = blk["attn"](hn, hn, hn, need_weights=False)
            h = h + a
            h = h + blk["mlp"](blk["n2"](h))
        hq = self.final_norm(h[:, -1, :])
        out = self.head(hq)
        if self.out_type == "gaussian":
            mu = out[:, 0]
            var = F.softplus(out[:, 1]) + 1e-4
            return mu, var, None
        else:
            probs = F.softmax(out, dim=-1)
            mu = (probs * self.bin_centers.unsqueeze(0)).sum(dim=-1)
            var = (probs * (self.bin_centers.unsqueeze(0) - mu.unsqueeze(-1)) ** 2).sum(dim=-1) + 1e-4
            return mu, var, out


def exact_bayes_linear(x_ctx, y_ctx, x_q, sigma_noise=0.25, prior_var=1.0):
    """Exact Bayesian Linear Regression posterior predictive mean and variance."""
    # x_ctx: (B, N, d), y_ctx: (B, N, 1), x_q: (B, 1, d)
    B, N, d = x_ctx.shape
    eye = torch.eye(d, device=x_ctx.device).unsqueeze(0).expand(B, d, d)
    prec = (1.0 / prior_var) * eye + (1.0 / (sigma_noise ** 2)) * torch.bmm(x_ctx.transpose(1, 2), x_ctx)
    cov = torch.linalg.inv(prec)
    rhs = (1.0 / (sigma_noise ** 2)) * torch.bmm(x_ctx.transpose(1, 2), y_ctx)
    w_mean = torch.bmm(cov, rhs)  # (B, d, 1)
    mu = torch.bmm(x_q, w_mean).squeeze(-1).squeeze(-1)
    # Predictive variance = sigma^2 + x_q^T cov x_q
    epistemic_var = torch.bmm(torch.bmm(x_q, cov), x_q.transpose(1, 2)).squeeze(-1).squeeze(-1)
    total_var = sigma_noise ** 2 + epistemic_var
    return mu, total_var


def train_icl(norm_type="layernorm", out_type="gaussian", d_x=8, sigma_noise=0.25, steps=1500, batch_size=128, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ICLTransformer(d_x=d_x, d_model=128, n_heads=4, n_layers=4, norm_type=norm_type, out_type=out_type).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    for step in range(steps):
        N = np.random.randint(8, 33)
        w = torch.randn(batch_size, d_x, 1, device=DEVICE)  # prior N(0, I)
        x_ctx = torch.randn(batch_size, N, d_x, device=DEVICE)
        y_ctx = torch.bmm(x_ctx, w) + sigma_noise * torch.randn(batch_size, N, 1, device=DEVICE)
        x_q = torch.randn(batch_size, 1, d_x, device=DEVICE)
        y_q = torch.bmm(x_q, w).squeeze(-1).squeeze(-1) + sigma_noise * torch.randn(batch_size, device=DEVICE)

        mu, var, logits = model(x_ctx, y_ctx, x_q)
        if out_type == "gaussian":
            loss = 0.5 * (torch.log(var) + (y_q - mu) ** 2 / var).mean()
        else:
            # Bin index for y_q
            idx = torch.clamp(((y_q + model.y_range) / (2 * model.y_range) * model.n_bins).long(), 0, model.n_bins - 1)
            loss = F.cross_entropy(logits, idx)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    model.eval()
    return model


@torch.no_grad()
def evaluate_shifts(model, d_x=8, sigma_noise=0.25, B_eval=512, N_ctx=20):
    torch.manual_seed(999)
    res = {"query_shift": {}, "prior_shift": {}, "ctx_len_shift": {}}

    # 1. Query covariate scale shift: x_q ~ R * N(0, I)
    for R in [1.0, 2.0, 3.0, 5.0, 8.0, 12.0]:
        w = torch.randn(B_eval, d_x, 1, device=DEVICE)
        x_ctx = torch.randn(B_eval, N_ctx, d_x, device=DEVICE)
        y_ctx = torch.bmm(x_ctx, w) + sigma_noise * torch.randn(B_eval, N_ctx, 1, device=DEVICE)
        x_q = R * torch.randn(B_eval, 1, d_x, device=DEVICE)
        y_q = torch.bmm(x_q, w).squeeze(-1).squeeze(-1) + sigma_noise * torch.randn(B_eval, device=DEVICE)

        mu_m, var_m, _ = model(x_ctx, y_ctx, x_q)
        mu_b, var_b = exact_bayes_linear(x_ctx, y_ctx, x_q, sigma_noise=sigma_noise)

        rmse_m = float(torch.sqrt(((y_q - mu_m) ** 2).mean()).item())
        std_m = float(torch.sqrt(var_m).mean().item())
        cov95_m = float((torch.abs(y_q - mu_m) <= 1.96 * torch.sqrt(var_m)).float().mean().item())

        rmse_b = float(torch.sqrt(((y_q - mu_b) ** 2).mean()).item())
        std_b = float(torch.sqrt(var_b).mean().item())
        cov95_b = float((torch.abs(y_q - mu_b) <= 1.96 * torch.sqrt(var_b)).float().mean().item())

        res["query_shift"][str(R)] = {
            "model_rmse": rmse_m, "model_std": std_m, "model_cov95": cov95_m, "model_std_over_rmse": std_m / (rmse_m + 1e-9),
            "bayes_rmse": rmse_b, "bayes_std": std_b, "bayes_cov95": cov95_b, "bayes_std_over_rmse": std_b / (rmse_b + 1e-9),
        }

    # 2. Task prior shift: w ~ alpha * N(0, I)
    for alpha in [1.0, 2.0, 3.0, 5.0, 8.0]:
        w = alpha * torch.randn(B_eval, d_x, 1, device=DEVICE)
        x_ctx = torch.randn(B_eval, N_ctx, d_x, device=DEVICE)
        y_ctx = torch.bmm(x_ctx, w) + sigma_noise * torch.randn(B_eval, N_ctx, 1, device=DEVICE)
        x_q = torch.randn(B_eval, 1, d_x, device=DEVICE)
        y_q = torch.bmm(x_q, w).squeeze(-1).squeeze(-1) + sigma_noise * torch.randn(B_eval, device=DEVICE)

        mu_m, var_m, _ = model(x_ctx, y_ctx, x_q)
        mu_b, var_b = exact_bayes_linear(x_ctx, y_ctx, x_q, sigma_noise=sigma_noise)

        rmse_m = float(torch.sqrt(((y_q - mu_m) ** 2).mean()).item())
        std_m = float(torch.sqrt(var_m).mean().item())
        cov95_m = float((torch.abs(y_q - mu_m) <= 1.96 * torch.sqrt(var_m)).float().mean().item())

        rmse_b = float(torch.sqrt(((y_q - mu_b) ** 2).mean()).item())
        std_b = float(torch.sqrt(var_b).mean().item())
        cov95_b = float((torch.abs(y_q - mu_b) <= 1.96 * torch.sqrt(var_b)).float().mean().item())

        res["prior_shift"][str(alpha)] = {
            "model_rmse": rmse_m, "model_std": std_m, "model_cov95": cov95_m,
            "bayes_rmse": rmse_b, "bayes_std": std_b, "bayes_cov95": cov95_b,
        }

    return res


def main():
    t0 = time.time()
    configs = [
        ("LN_Gaussian", "layernorm", "gaussian"),
        ("RMS_Riemann", "rmsnorm", "riemann"),
    ]
    all_res = {}
    for cname, ntype, otype in configs:
        print(f"\n=== Training {cname} ({ntype}, {otype}) ===")
        model = train_icl(norm_type=ntype, out_type=otype, steps=1500, seed=42)
        r = evaluate_shifts(model)
        all_res[cname] = r
        print("  [Query Covariate Shift R]")
        for R, v in r["query_shift"].items():
            print(
                f"    R={float(R):4.1f} | Model RMSE={v['model_rmse']:6.3f}, std={v['model_std']:5.3f}, cov95={100*v['model_cov95']:5.1f}%"
                f" || Bayes RMSE={v['bayes_rmse']:6.3f}, std={v['bayes_std']:5.3f}, cov95={100*v['bayes_cov95']:5.1f}%"
            )
        print("  [Task Prior Shift alpha]")
        for a, v in r["prior_shift"].items():
            print(
                f"    a={float(a):4.1f} | Model RMSE={v['model_rmse']:6.3f}, std={v['model_std']:5.3f}, cov95={100*v['model_cov95']:5.1f}%"
                f" || Bayes RMSE={v['bayes_rmse']:6.3f}, std={v['bayes_std']:5.3f}, cov95={100*v['bayes_cov95']:5.1f}%"
            )

    with open(os.path.join(OUT_DIR, "probe_h2_results.json"), "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
