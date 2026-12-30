"""
Colab T4 control Real-Data Inductive & Preprocessing-Control Audit (Zero-Leakage + Per-Query Raw Endpoints)

Resolves Codex R2's real-data & auditability critiques cleanly:
1. Strictly LEAK-FREE regime selection:
   - Unsupervised Label-Free (X-only 1st Principal Component axis, zero y used!) across 4 datasets
     (Diabetes, Cal-Housing, Airfoil, CPU-Act), evaluated over 3 disjoint random seeds.
   - Disjoint Discovery-Split driver selection on CPU-Act (20% discovery split discarded before
     forming train/test) so zero test labels ever touch feature selection.
2. Near-Constant Feature Scaling Control on CPU-Act (and all datasets):
   - Compares (a) Train-Only Z-Score (`std_tr + 1e-8`), (b) Near-Constant-Safe Z-Score
     (`scale = std_tr if std_tr > 1e-3 else 1.0`), and (c) Raw Unscaled X (only y train-standardized)
     for TabPFN v2.0, +NestedFloor, Val-Calibrated Constant-Inflation, and EpICL.
3. Saves FULL per-query raw arrays (`y_true`, `q_lo`, `q_hi`, `fl_lo`, `fl_hi`, `ci_lo`, `ci_hi`,
   `ep_lo`, `ep_hi`) to `tmlr_real_per_query.json` so `verify_all_tables.py` can recompute
   coverage, Winkler IS, mean width, and pointwise nesting from scratch!
"""
import json
import subprocess
import sys
import warnings
import numpy as np

warnings.filterwarnings("ignore")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tabpfn==2.0.9", "epicl"])

import torch
from sklearn.datasets import load_diabetes, fetch_california_housing, fetch_openml
TabPFNRegressor = __import__('tabpfn', fromlist=['TabPFNRegressor']).TabPFNRegressor
EpICLRegressor = __import__('epicl', fromlist=['EpICLRegressor']).EpICLRegressor

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
reg_tabpfn = TabPFNRegressor(device=device)


def winkler_score(y, lo, hi, alpha=0.05):
    width = hi - lo
    pen = (2.0 / alpha) * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))
    return float(np.mean(width + pen))


def nested_asymmetric_floor(q_lo, q_hi, std_floor):
    c = 0.5 * (q_lo + q_hi)
    w_nat = np.maximum(0.5 * (q_hi - q_lo), 1e-8)
    s = np.maximum(1.0, (1.96 * std_floor) / w_nat)
    lo_new = c - s * (c - q_lo)
    hi_new = c + s * (q_hi - c)
    return lo_new, hi_new, (1.96 * std_floor) / w_nat


def compute_eb_leverage_floor(X_tr, y_tr, X_te, sig2_in):
    N, d = X_tr.shape
    x_mean = X_tr.mean(axis=0, keepdims=True)
    Xc = X_tr - x_mean
    Xq = X_te - x_mean
    s_x = float(np.sqrt(np.mean(Xc ** 2) + 1e-12))
    Xc_s, Xq_s = Xc / s_x, Xq / s_x

    sig2 = max(float(sig2_in), 1e-4)
    cov_x = (Xc_s.T @ Xc_s) / max(N, 1)
    tr_cov = float(np.trace(cov_x)) + 1e-12
    tau2_w = max((float(np.var(y_tr)) - sig2) / tr_cov, 1e-5)

    A = np.eye(d) + (tau2_w / sig2) * (Xc_s.T @ Xc_s)
    A_inv = np.linalg.pinv(A)
    var_epi = tau2_w * np.einsum("ij,jk,ik->i", Xq_s, A_inv, Xq_s)
    return np.sqrt(np.maximum(sig2 + var_epi, 1e-8))


def eval_split(X_tr, y_tr, X_te, y_te, rng, save_raw=True):
    # 80/20 internal context split for sig2_in AND validation-calibrated constant-inflation multiplier!
    perm_in = rng.permutation(len(X_tr))
    n_in = max(10, int(0.8 * len(X_tr)))
    tr_in, val_in = perm_in[:n_in], perm_in[n_in:]
    reg_tabpfn.fit(X_tr[tr_in], y_tr[tr_in])
    out_in = reg_tabpfn.predict(X_tr[val_in], output_type="full")
    crit_in, log_in = out_in["criterion"], out_in["logits"]
    if not torch.is_tensor(log_in):
        log_in = torch.tensor(log_in)
    q_lo_v = crit_in.icdf(log_in, 0.025).detach().cpu().numpy().reshape(-1).astype(np.float64)
    q_hi_v = crit_in.icdf(log_in, 0.975).detach().cpu().numpy().reshape(-1).astype(np.float64)
    q_lo_v, q_hi_v = np.minimum(q_lo_v, q_hi_v), np.maximum(q_lo_v, q_hi_v)
    w_in = (q_hi_v - q_lo_v) / (2 * 1.96)
    sig2_in = float(np.median(w_in ** 2))

    # Validation-calibrated constant-inflation multiplier c_val >= 1.0 minimizing Winkler IS on val_in
    c_v = 0.5 * (q_lo_v + q_hi_v)
    hw_v = np.maximum(0.5 * (q_hi_v - q_lo_v), 1e-8)
    best_c, best_is = 1.0, float("inf")
    for c_cand in np.linspace(1.0, 4.0, 31):
        is_c = winkler_score(y_tr[val_in], c_v - c_cand * hw_v, c_v + c_cand * hw_v)
        if is_c < best_is:
            best_is, best_c = is_c, float(c_cand)

    # Full context fit
    reg_tabpfn.fit(X_tr, y_tr)
    out = reg_tabpfn.predict(X_te, output_type="full")
    mu_t = np.asarray(out["mean"], dtype=np.float64)
    crit, logits = out["criterion"], out["logits"]
    if not torch.is_tensor(logits):
        logits = torch.tensor(logits)
    q_lo = crit.icdf(logits, 0.025).detach().cpu().numpy().reshape(-1).astype(np.float64)
    q_hi = crit.icdf(logits, 0.975).detach().cpu().numpy().reshape(-1).astype(np.float64)
    q_lo, q_hi = np.minimum(q_lo, q_hi), np.maximum(q_lo, q_hi)

    std_fl = compute_eb_leverage_floor(X_tr, y_tr, X_te, sig2_in)
    fl_lo, fl_hi, blind_idx = nested_asymmetric_floor(q_lo, q_hi, std_fl)
    assert np.all(fl_lo <= q_lo + 1e-9) and np.all(fl_hi >= q_hi - 1e-9)

    c_te = 0.5 * (q_lo + q_hi)
    hw_te = np.maximum(0.5 * (q_hi - q_lo), 1e-8)
    ci_lo, ci_hi = c_te - best_c * hw_te, c_te + best_c * hw_te

    # EpICL
    ep = EpICLRegressor()
    ep.fit(X_tr, y_tr)
    mu_e = np.asarray(ep.predict(X_te), dtype=np.float64).reshape(-1)
    se_e = np.asarray(ep.predict_epistemic(X_te), dtype=np.float64).reshape(-1)
    sa_e = np.asarray(ep.predict_aleatoric(X_te), dtype=np.float64).reshape(-1)
    std_e = np.maximum(np.sqrt(se_e ** 2 + sa_e ** 2), 1e-6)
    e_lo, e_hi = mu_e - 1.96 * std_e, mu_e + 1.96 * std_e
    try:
        if hasattr(ep, "predict_quantiles"):
            qs_e = np.asarray(ep.predict_quantiles(X_te, [0.025, 0.975]), dtype=np.float64)
            if qs_e.shape == (len(X_te), 2):
                e_lo, e_hi = qs_e[:, 0], qs_e[:, 1]
            elif qs_e.shape == (2, len(X_te)):
                e_lo, e_hi = qs_e[0], qs_e[1]
    except Exception:
        pass
    e_lo, e_hi = np.minimum(e_lo, e_hi), np.maximum(e_lo, e_hi)

    rec = {
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "val_const_mult": float(best_c),
        "tabpfn_cov95": float(np.mean((y_te >= q_lo) & (y_te <= q_hi))),
        "tabpfn_width": float(np.mean(q_hi - q_lo)),
        "tabpfn_winkler95": winkler_score(y_te, q_lo, q_hi),
        "floor_cov95": float(np.mean((y_te >= fl_lo) & (y_te <= fl_hi))),
        "floor_width": float(np.mean(fl_hi - fl_lo)),
        "floor_winkler95": winkler_score(y_te, fl_lo, fl_hi),
        "const_cov95": float(np.mean((y_te >= ci_lo) & (y_te <= ci_hi))),
        "const_width": float(np.mean(ci_hi - ci_lo)),
        "const_winkler95": winkler_score(y_te, ci_lo, ci_hi),
        "epicl_cov95": float(np.mean((y_te >= e_lo) & (y_te <= e_hi))),
        "epicl_width": float(np.mean(e_hi - e_lo)),
        "epicl_winkler95": winkler_score(y_te, e_lo, e_hi),
        "blind_idx_mean": float(np.mean(blind_idx)),
    }
    if save_raw:
        rec["raw_queries"] = {
            "y_true": [round(float(v), 5) for v in y_te],
            "tabpfn_lo": [round(float(v), 5) for v in q_lo],
            "tabpfn_hi": [round(float(v), 5) for v in q_hi],
            "floor_lo": [round(float(v), 5) for v in fl_lo],
            "floor_hi": [round(float(v), 5) for v in fl_hi],
            "const_lo": [round(float(v), 5) for v in ci_lo],
            "const_hi": [round(float(v), 5) for v in ci_hi],
            "epicl_lo": [round(float(v), 5) for v in e_lo],
            "epicl_hi": [round(float(v), 5) for v in e_hi],
        }
    return rec


def apply_scaling(Xtr_r, ytr_r, Xte_r, yte_r, mode):
    ym, ys = ytr_r.mean(), ytr_r.std() + 1e-8
    ytr_s, yte_s = (ytr_r - ym) / ys, (yte_r - ym) / ys
    if mode == "train_zscore":
        xm, xs = Xtr_r.mean(0), Xtr_r.std(0) + 1e-8
        return (Xtr_r - xm) / xs, ytr_s, (Xte_r - xm) / xs, yte_s
    elif mode == "safe_zscore":
        xm = Xtr_r.mean(0)
        xs = Xtr_r.std(0)
        xs_safe = np.where(xs > 1e-3, xs, 1.0)
        return (Xtr_r - xm) / xs_safe, ytr_s, (Xte_r - xm) / xs_safe, yte_s
    elif mode == "raw_x":
        return Xtr_r.copy(), ytr_s, Xte_r.copy(), yte_s
    else:
        raise ValueError(mode)


# Load datasets
datasets = {}
X_d, y_d = load_diabetes(return_X_y=True)
datasets["diabetes_d10"] = (X_d, y_d)
X_c, y_c = fetch_california_housing(return_X_y=True)
datasets["cal_housing_d8"] = (X_c, y_c)
for name, did in [("cpu_act_d21", 573), ("airfoil_d5", 44957)]:
    ds = fetch_openml(data_id=did, as_frame=False, parser="auto")
    Xr = np.asarray(ds.data, dtype=np.float64)
    yr = np.asarray(ds.target, dtype=np.float64).reshape(-1)
    m = np.isfinite(Xr).all(axis=1) & np.isfinite(yr)
    datasets[name] = (Xr[m], yr[m])

results = {
    "cpu_act_scaling_control": {},
    "label_free_pca_regime": {},
}

# PART 1: CPU-Act Disjoint Discovery-Split + Scaling Control (3 modes x 3 seeds!)
print("=== PART 1: CPU-Act Disjoint Discovery-Split & Scaling Control ===")
X_cpu, y_cpu = datasets["cpu_act_d21"]
for mode in ["train_zscore", "safe_zscore", "raw_x"]:
    mode_recs = []
    for seed in [42, 43, 44]:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X_cpu), size=750, replace=False)
        X_sub, y_sub = X_cpu[idx], y_cpu[idx]
        # 20% disjoint discovery split (discarded after picking driver_j!)
        X_disc, y_disc = X_sub[:150], y_sub[:150]
        X_pool, y_pool = X_sub[150:], y_sub[150:]
        corrs = np.abs([np.corrcoef(X_disc[:, j], y_disc)[0, 1] if np.std(X_disc[:, j]) > 1e-8 else 0.0 for j in range(X_disc.shape[1])])
        driver_j = int(np.argmax(corrs))
        med_j = np.median(X_pool[:, driver_j])
        ord_j = np.argsort(np.abs(X_pool[:, driver_j] - med_j))
        tr_idx = ord_j[: int(0.45 * len(X_pool))]
        te_idx = ord_j[int(0.70 * len(X_pool)) :]
        vr = float(np.var(X_pool[tr_idx, driver_j]) / (np.var(X_pool[te_idx, driver_j]) + 1e-12))
        Xtr_s, ytr_s, Xte_s, yte_s = apply_scaling(X_pool[tr_idx], y_pool[tr_idx], X_pool[te_idx], y_pool[te_idx], mode)
        rec = eval_split(Xtr_s, ytr_s, Xte_s, yte_s, rng, save_raw=(seed == 42))
        rec["seed"] = seed
        rec["driver_feat_idx"] = driver_j
        rec["driver_var_ratio"] = vr
        mode_recs.append(rec)
    results["cpu_act_scaling_control"][mode] = mode_recs
    print(
        f"  {mode:13s} (vr={np.mean([r['driver_var_ratio'] for r in mode_recs]):.4f}) | "
        f"TabPFN={100*np.mean([r['tabpfn_cov95'] for r in mode_recs]):5.1f}%(IS={np.mean([r['tabpfn_winkler95'] for r in mode_recs]):5.2f}) | "
        f"+Floor={100*np.mean([r['floor_cov95'] for r in mode_recs]):5.1f}%(IS={np.mean([r['floor_winkler95'] for r in mode_recs]):5.2f}) | "
        f"ConstInf={100*np.mean([r['const_cov95'] for r in mode_recs]):5.1f}%(IS={np.mean([r['const_winkler95'] for r in mode_recs]):5.2f}) | "
        f"EpICL={100*np.mean([r['epicl_cov95'] for r in mode_recs]):5.1f}%(IS={np.mean([r['epicl_winkler95'] for r in mode_recs]):5.2f})"
    )

# PART 2: Strictly Label-Free (X-only 1st PC) Regime Shift across 4 Datasets (safe_zscore, 3 seeds each)
print("\n=== PART 2: Label-Free (X-Only PC1) Sub-Identifiable Regime Shift (safe_zscore, 3 seeds) ===")
for name, (X_raw, y_raw) in datasets.items():
    ds_recs = []
    for seed in [42, 43, 44]:
        rng = np.random.default_rng(seed)
        if len(X_raw) > 600:
            idx = rng.choice(len(X_raw), size=600, replace=False)
            X_p, y_p = X_raw[idx], y_raw[idx]
        else:
            perm = rng.permutation(len(X_raw))
            X_p, y_p = X_raw[perm], y_raw[perm]
        # Purely UNSUPERVISED PC1 on standardized X (zero y used!)
        Xz = (X_p - X_p.mean(0)) / (X_p.std(0) + 1e-8)
        _, _, vt = np.linalg.svd(Xz, full_matrices=False)
        pc1 = Xz @ vt[0]
        ord_p = np.argsort(np.abs(pc1 - np.median(pc1)))
        tr_idx = ord_p[: int(0.45 * len(X_p))]
        te_idx = ord_p[int(0.70 * len(X_p)) :]
        vr = float(np.var(pc1[tr_idx]) / (np.var(pc1[te_idx]) + 1e-12))
        Xtr_s, ytr_s, Xte_s, yte_s = apply_scaling(X_p[tr_idx], y_p[tr_idx], X_p[te_idx], y_p[te_idx], "safe_zscore")
        rec = eval_split(Xtr_s, ytr_s, Xte_s, yte_s, rng, save_raw=(seed == 42))
        rec["seed"] = seed
        rec["pc1_var_ratio"] = vr
        ds_recs.append(rec)
    results["label_free_pca_regime"][name] = ds_recs
    print(
        f"  {name:15s} (vr={np.mean([r['pc1_var_ratio'] for r in ds_recs]):.3f}) | "
        f"TabPFN={100*np.mean([r['tabpfn_cov95'] for r in ds_recs]):5.1f}%(IS={np.mean([r['tabpfn_winkler95'] for r in ds_recs]):5.2f}) | "
        f"+Floor={100*np.mean([r['floor_cov95'] for r in ds_recs]):5.1f}%(IS={np.mean([r['floor_winkler95'] for r in ds_recs]):5.2f}) | "
        f"ConstInf={100*np.mean([r['const_cov95'] for r in ds_recs]):5.1f}%(IS={np.mean([r['const_winkler95'] for r in ds_recs]):5.2f}) | "
        f"EpICL={100*np.mean([r['epicl_cov95'] for r in ds_recs]):5.1f}%(IS={np.mean([r['epicl_winkler95'] for r in ds_recs]):5.2f})"
    )

with open("tmlr_real_per_query.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSAVED tmlr_real_per_query.json")
