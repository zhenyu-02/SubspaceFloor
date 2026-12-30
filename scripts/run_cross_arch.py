"""
Phase 0/1 Cross-Architecture Verification (Local MPS):
Verifies that the Exchangeability Cancellation Law & Causal Elimination hold across
a NON-TRANSFORMER amortized architecture (Conditional Neural Process / DeepSets-MLP)
and a Softmax-Free Linear Attention Transformer (3 seeds each).
"""
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from run_probe_h2 import exact_bayes_linear, DEVICE
from run_anisotropic_control import eval_ortho
from run_causal_intervention import sample_nonexchangeable_batch

OUT_DIR = "./phase0_probe_h2"


class ConditionalNeuralProcess(nn.Module):
    """Canonical DeepSets / Conditional Neural Process (Garnelo et al. 2018): NO self-attention."""
    def __init__(self, d_x=8, d_h=256):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(d_x + 1, d_h), nn.GELU(),
            nn.Linear(d_h, d_h), nn.GELU(),
            nn.Linear(d_h, d_h),
        )
        # Second-order + first-order DeepSets pooling (mean + std of embeddings)
        self.dec = nn.Sequential(
            nn.Linear(2 * d_h + d_x, d_h), nn.GELU(),
            nn.Linear(d_h, d_h), nn.GELU(),
            nn.Linear(d_h, 2),
        )

    def forward(self, x_ctx, y_ctx, x_q):
        h = self.enc(torch.cat([x_ctx, y_ctx], dim=-1))  # (B, N, d_h)
        r_mean = h.mean(dim=1)
        r_std = h.std(dim=1, unbiased=False)
        out = self.dec(torch.cat([r_mean, r_std, x_q.squeeze(1)], dim=-1))
        mu = out[:, 0]
        var = F.softplus(out[:, 1]) + 1e-4
        return mu, var, None


class LinearAttentionBlock(nn.Module):
    """Softmax-free linear kernel attention block: phi(Q) (phi(K)^T V) / (phi(Q) sum phi(K)^T)."""
    def __init__(self, d_model=128, n_heads=4):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.n1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.n2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x):
        B, T, C = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = F.elu(q) + 1.0
        k = F.elu(k) + 1.0
        kv = torch.einsum("bhtd,bhte->bhde", k, v)
        z = torch.einsum("bhtd,bhd->bht", q, k.sum(dim=2)).clamp_min(1e-6)
        out = torch.einsum("bhtd,bhde->bhte", q, kv) / z.unsqueeze(-1)
        out = out.transpose(1, 2).reshape(B, T, C)
        x = x + self.proj(out)
        x = x + self.mlp(self.n2(x))
        return x


class LinearAttnICL(nn.Module):
    def __init__(self, d_x=8, d_model=128, n_heads=4, n_layers=4):
        super().__init__()
        self.in_proj = nn.Linear(d_x + 2, d_model)
        self.blocks = nn.ModuleList([LinearAttentionBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 2)

    def forward(self, x_ctx, y_ctx, x_q):
        B, N, _ = x_ctx.shape
        tok_ctx = torch.cat([x_ctx, y_ctx, torch.zeros(B, N, 1, device=x_ctx.device)], dim=-1)
        tok_q = torch.cat([x_q, torch.zeros(B, 1, 1, device=x_ctx.device), torch.ones(B, 1, 1, device=x_ctx.device)], dim=-1)
        h = self.in_proj(torch.cat([tok_ctx, tok_q], dim=1))
        for blk in self.blocks:
            h = blk(h)
        out = self.head(self.norm(h[:, -1, :]))
        return out[:, 0], F.softplus(out[:, 1]) + 1e-4, None


def run_arch(arch_name, p_ne, seeds=(0, 1, 2), steps=1800):
    d_x = 8
    sr = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = ConditionalNeuralProcess(d_x=d_x).to(DEVICE) if arch_name == "CNP" else LinearAttnICL(d_x=d_x).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        for _ in range(steps):
            N = np.random.randint(8, 33)
            x_ctx, y_ctx, x_q, y_q = sample_nonexchangeable_batch(128, N, d_x, p_nonexch=p_ne)
            mu, var, _ = model(x_ctx, y_ctx, x_q)
            loss = 0.5 * (torch.log(var) + (y_q - mu) ** 2 / var).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        model.eval()
        sr.append(eval_ortho(model))
    return sr


def main():
    t0 = time.time()
    out = {}
    for arch in ["CNP", "LinearAttn"]:
        for label, p_ne in [("Exch", 0.0), ("NonExch", 0.3)]:
            key = f"{arch}_{label}"
            sr = run_arch(arch, p_ne)
            out[key] = sr
            print(f"\n=== {key} (3 seeds) ===")
            for deg in ["0", "30", "60", "90"]:
                m_rmse = np.mean([r[deg]["m_rmse"] for r in sr])
                m_std = np.mean([r[deg]["m_std"] for r in sr])
                m_cov = np.mean([r[deg]["m_cov95"] for r in sr])
                m_sd = np.std([r[deg]["m_cov95"] for r in sr], ddof=1)
                print(f"  deg={int(deg):2d} | RMSE={m_rmse:.3f} | std={m_std:.3f} | cov95={100*m_cov:5.1f}±{100*m_sd:3.1f}%")
    with open(os.path.join(OUT_DIR, "cross_arch_control.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
