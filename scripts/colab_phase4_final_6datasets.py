"""
Phase 4 Final Zero-Leakage 6-Dataset Real-World Benchmark (Colab T4, ~4 min):
Evaluates our upgraded C^1 Concave-Damped Nested Spectral Leverage Floor (`SqrtLev-Floor`:
exact Bayesian ridge variance for u <= 1, 2*sqrt(u) - 1 for u > 1) against:
  - TabPFN v2.0 (native)
  - Iso-Floor (legacy unbounded linear-ridge ablation)
  - Val-ConstInf (internal 20% validation-calibrated constant-inflation baseline)
  - EpICL (logging exact quantile branch on every split!)
Across 6 ZERO-LEAKAGE Natural Physical / Spatial / Regime Scientific Benchmarks (3 seeds each,
safe_zscore, saving ALL 18 splits' raw per-query endpoints for 100% bottom-up verification!):
  1. Energy Efficiency (OpenML 1472): Height=3.5m (natural vr=0) -> Height=7.0m
  2. Concrete Strength (OpenML 44959): Curing age <=28d -> >28d
  3. California Housing (sklearn): Spatial latitude <=34.5 -> >37.5
  4. Airfoil Self-Noise (OpenML 44957): Angle of attack <=5 deg -> >12 deg
  5. CPU-Act (OpenML 573): Disjoint 20% discovery split (discarded)
  6. Superconductivity (OpenML 43174, d=81): High-dim collinear safety stress test
"""
import json
import subprocess
import sys
import warnings
import numpy as np

warnings.filterwarnings("ignore")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tabpfn==2.0.9", "epicl"])

import torch
from sklearn.datasets import fetch_california_housing, fetch_openml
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
    b_idx = (1.96 * std_floor) / w_nat
    s = np.maximum(1.0, b_idx)
    lo_new = np.where(b_idx <= 1.0, q_lo, c - s * (c - q_lo))
    hi_new = np.where(b_idx <= 1.0, q_hi, c + s * (q_hi - c))
    return lo_new, hi_new, b_idx


def compute_floors(X_tr, y_tr, X_te, sig2_in):
    """Returns (std_iso, std_sqrtlev) in a single O(d^3) solve."""
    N, dim = X_tr.shape
    x_mean = X_tr.mean(axis=0, keepdims=True)
    Xc = X_tr - x_mean
    Xq = X_te - x_mean
    s_x = float(np.sqrt(np.mean(Xc ** 2) + 1e-12))
    Xc_s, Xq_s = Xc / s_x, Xq / s_x

    sig2 = max(float(sig2_in), 1e-4)
    v_sig = max(float(np.var(y_tr)) - sig2, 1e-5)
    tr_cov = float(np.trace((Xc_s.T @ Xc_s) / max(N, 1))) + 1e-12
    tau2_w = v_sig / tr_cov

    A = np.eye(dim) + (tau2_w / sig2) * (Xc_s.T @ Xc_s)
    A_inv = np.linalg.pinv(A)
    var_epi_iso = tau2_w * np.einsum("ij,jk,ik->i", Xq_s, A_inv, Xq_s)

    # C^1 Concave-Damped (Huber-sqrt) Spectral Leverage Floor:
    # u = var_epi_iso / v_sig; psi(u) = u for u <= 1 (exact Bayes!), 2*sqrt(u) - 1 for u > 1
    u = var_epi_iso / v_sig
    psi_u = np.where(u <= 1.0, u, 2.0 * np.sqrt(np.maximum(u, 1.0)) - 1.0)
    var_epi_sqrt = v_sig * psi_u

    return np.sqrt(np.maximum(sig2 + var_epi_iso, 1e-8)), np.sqrt(np.maximum(sig2 + var_epi_sqrt, 1e-8))


def eval_split(X_tr, y_tr, X_te, y_te, rng):
    # Internal 80/20 context split for exact sig2_in and Val-ConstInf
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

    # Val-ConstInf multiplier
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
    crit, logits = out["criterion"], out["logits"]
    if not torch.is_tensor(logits):
        logits = torch.tensor(logits)
    q_lo = crit.icdf(logits, 0.025).detach().cpu().numpy().reshape(-1).astype(np.float64)
    q_hi = crit.icdf(logits, 0.975).detach().cpu().numpy().reshape(-1).astype(np.float64)
    q_lo, q_hi = np.minimum(q_lo, q_hi), np.maximum(q_lo, q_hi)

    std_iso, std_sqrt = compute_floors(X_tr, y_tr, X_te, sig2_in)
    iso_lo, iso_hi, _ = nested_asymmetric_floor(q_lo, q_hi, std_iso)
    sq_lo, sq_hi, sq_b = nested_asymmetric_floor(q_lo, q_hi, std_sqrt)
    assert np.all(iso_lo <= q_lo + 1e-12) and np.all(iso_hi >= q_hi - 1e-12)
    assert np.all(sq_lo <= q_lo + 1e-12) and np.all(sq_hi >= q_hi - 1e-12)

    c_te = 0.5 * (q_lo + q_hi)
    hw_te = np.maximum(0.5 * (q_hi - q_lo), 1e-8)
    ci_lo, ci_hi = c_te - best_c * hw_te, c_te + best_c * hw_te

    # EpICL (with explicit branch logging!)
    ep = EpICLRegressor()
    ep.fit(X_tr, y_tr)
    mu_e = np.asarray(ep.predict(X_te), dtype=np.float64).reshape(-1)
    se_e = np.asarray(ep.predict_epistemic(X_te), dtype=np.float64).reshape(-1)
    sa_e = np.asarray(ep.predict_aleatoric(X_te), dtype=np.float64).reshape(-1)
    std_e = np.maximum(np.sqrt(se_e ** 2 + sa_e ** 2), 1e-6)
    e_lo, e_hi = mu_e - 1.96 * std_e, mu_e + 1.96 * std_e
    ep_mode = "gaussian_1.96sd"
    try:
        if hasattr(ep, "predict_quantiles"):
            qs_e = np.asarray(ep.predict_quantiles(X_te, [0.025, 0.975]), dtype=np.float64)
            if qs_e.shape == (len(X_te), 2):
                e_lo, e_hi = qs_e[:, 0], qs_e[:, 1]
                ep_mode = "native_student_t_quantiles"
            elif qs_e.shape == (2, len(X_te)):
                e_lo, e_hi = qs_e[0], qs_e[1]
                ep_mode = "native_student_t_quantiles"
    except Exception:
        pass
    e_lo, e_hi = np.minimum(e_lo, e_hi), np.maximum(e_lo, e_hi)

    return {
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "sig2_in": float(sig2_in),
        "val_const_mult": float(best_c),
        "epicl_q_mode": ep_mode,
        "tabpfn_cov95": float(np.mean((y_te >= q_lo) & (y_te <= q_hi))),
        "tabpfn_winkler95": winkler_score(y_te, q_lo, q_hi),
        "iso_cov95": float(np.mean((y_te >= iso_lo) & (y_te <= iso_hi))),
        "iso_winkler95": winkler_score(y_te, iso_lo, iso_hi),
        "sqrt_cov95": float(np.mean((y_te >= sq_lo) & (y_te <= sq_hi))),
        "sqrt_winkler95": winkler_score(y_te, sq_lo, sq_hi),
        "sqrt_blind_idx": float(np.mean(sq_b)),
        "const_cov95": float(np.mean((y_te >= ci_lo) & (y_te <= ci_hi))),
        "const_winkler95": winkler_score(y_te, ci_lo, ci_hi),
        "epicl_cov95": float(np.mean((y_te >= e_lo) & (y_te <= e_hi))),
        "epicl_winkler95": winkler_score(y_te, e_lo, e_hi),
        "raw_queries": {
            "y_true": [round(float(v), 5) for v in y_te],
            "tabpfn_lo": [round(float(v), 5) for v in q_lo],
            "tabpfn_hi": [round(float(v), 5) for v in q_hi],
            "iso_lo": [round(float(v), 5) for v in iso_lo],
            "iso_hi": [round(float(v), 5) for v in iso_hi],
            "sqrt_lo": [round(float(v), 5) for v in sq_lo],
            "sqrt_hi": [round(float(v), 5) for v in sq_hi],
            "const_lo": [round(float(v), 5) for v in ci_lo],
            "const_hi": [round(float(v), 5) for v in ci_hi],
            "epicl_lo": [round(float(v), 5) for v in e_lo],
            "epicl_hi": [round(float(v), 5) for v in e_hi],
        },
    }


def safe_zscore(Xtr_r, ytr_r, Xte_r, yte_r):
    ym, ys = ytr_r.mean(), ytr_r.std() + 1e-8
    xm, xs = Xtr_r.mean(0), Xtr_r.std(0)
    xs_safe = np.where(xs > 1e-3, xs, 1.0)
    return (Xtr_r - xm) / xs_safe, (ytr_r - ym) / ys, (Xte_r - xm) / xs_safe, (yte_r - ym) / ys


def load_openml_xy(did):
    ds = fetch_openml(data_id=did, as_frame=False, parser="auto")
    Xr = np.asarray(ds.data, dtype=np.float64)
    yr = np.asarray(ds.target, dtype=np.float64).reshape(-1)
    m = np.isfinite(Xr).all(axis=1) & np.isfinite(yr)
    return Xr[m], yr[m]


natural_specs = [
    ("energy_height_d9", *load_openml_xy(1472), ("binary_split", 4, 3.5)),
    ("concrete_age_d8", *load_openml_xy(44959), ("thresh_split", 7, 28.0)),
    ("housing_lat_d8", *fetch_california_housing(return_X_y=True), ("band_split", 6, 34.5, 37.5)),
    ("airfoil_aoa_d5", *load_openml_xy(44957), ("band_split", 1, 5.0, 12.0)),
    ("cpu_act_d21", *load_openml_xy(573), ("disjoint_discovery",)),
    ("superconduct_d81", *load_openml_xy(43174), ("pc1_natural",)),
]

results = {"natural_6datasets_3seed": {}}
print("=== Final 6 Zero-Leakage Natural Scientific Benchmarks (3 seeds, ALL raw queries saved!) ===")
for name, X_all, y_all, spec in natural_specs:
    ds_recs = []
    for seed in [42, 43, 44]:
        rng = np.random.default_rng(seed)
        kind = spec[0]
        if kind == "binary_split":
            _, col, val = spec
            tr_pool = np.where(np.isclose(X_all[:, col], val))[0]
            te_pool = np.where(~np.isclose(X_all[:, col], val))[0]
            tr_idx = rng.choice(tr_pool, size=min(250, len(tr_pool)), replace=False)
            te_idx = rng.choice(te_pool, size=min(200, len(te_pool)), replace=False)
            vr = float(np.var(X_all[tr_idx, col]) / (np.var(X_all[te_idx, col]) + 1e-12))
            Xtr_r, ytr_r, Xte_r, yte_r = X_all[tr_idx], y_all[tr_idx], X_all[te_idx], y_all[te_idx]
        elif kind == "thresh_split":
            _, col, thr = spec
            tr_pool = np.where(X_all[:, col] <= thr)[0]
            te_pool = np.where(X_all[:, col] > thr)[0]
            tr_idx = rng.choice(tr_pool, size=min(300, len(tr_pool)), replace=False)
            te_idx = rng.choice(te_pool, size=min(200, len(te_pool)), replace=False)
            vr = float(np.var(X_all[tr_idx, col]) / (np.var(X_all[te_idx, col]) + 1e-12))
            Xtr_r, ytr_r, Xte_r, yte_r = X_all[tr_idx], y_all[tr_idx], X_all[te_idx], y_all[te_idx]
        elif kind == "band_split":
            _, col, lo_v, hi_v = spec
            tr_pool = np.where(X_all[:, col] <= lo_v)[0]
            te_pool = np.where(X_all[:, col] > hi_v)[0]
            tr_idx = rng.choice(tr_pool, size=min(300, len(tr_pool)), replace=False)
            te_idx = rng.choice(te_pool, size=min(200, len(te_pool)), replace=False)
            vr = float(np.var(X_all[tr_idx, col]) / (np.var(X_all[te_idx, col]) + 1e-12))
            Xtr_r, ytr_r, Xte_r, yte_r = X_all[tr_idx], y_all[tr_idx], X_all[te_idx], y_all[te_idx]
        elif kind == "disjoint_discovery":
            idx = rng.choice(len(X_all), size=750, replace=False)
            X_sub, y_sub = X_all[idx], y_all[idx]
            X_disc, y_disc = X_sub[:150], y_sub[:150]
            X_pool, y_pool = X_sub[150:], y_sub[150:]
            corrs = np.abs([np.corrcoef(X_disc[:, j], y_disc)[0, 1] if np.std(X_disc[:, j]) > 1e-8 else 0.0 for j in range(X_disc.shape[1])])
            driver_j = int(np.argmax(corrs))
            ord_j = np.argsort(np.abs(X_pool[:, driver_j] - np.median(X_pool[:, driver_j])))
            tr_idx, te_idx = ord_j[:270], ord_j[420:]
            vr = float(np.var(X_pool[tr_idx, driver_j]) / (np.var(X_pool[te_idx, driver_j]) + 1e-12))
            Xtr_r, ytr_r, Xte_r, yte_r = X_pool[tr_idx], y_pool[tr_idx], X_pool[te_idx], y_pool[te_idx]
        elif kind == "pc1_natural":
            idx = rng.choice(len(X_all), size=600, replace=False)
            X_p, y_p = X_all[idx], y_all[idx]
            Xz = (X_p - X_p.mean(0)) / (X_p.std(0) + 1e-8)
            _, _, vt = np.linalg.svd(Xz, full_matrices=False)
            pc1 = Xz @ vt[0]
            ord_p = np.argsort(np.abs(pc1 - np.median(pc1)))
            tr_idx, te_idx = ord_p[:270], ord_p[420:]
            vr = float(np.var(pc1[tr_idx]) / (np.var(pc1[te_idx]) + 1e-12))
            Xtr_r, ytr_r, Xte_r, yte_r = X_p[tr_idx], y_p[tr_idx], X_p[te_idx], y_p[te_idx]

        Xtr_s, ytr_s, Xte_s, yte_s = safe_zscore(Xtr_r, ytr_r, Xte_r, yte_r)
        rec = eval_split(Xtr_s, ytr_s, Xte_s, yte_s, rng)
        rec["seed"] = seed
        rec["axis_var_ratio"] = vr
        ds_recs.append(rec)

    results["natural_6datasets_3seed"][name] = ds_recs
    print(
        f"  {name:18s} (vr={np.mean([r['axis_var_ratio'] for r in ds_recs]):.3f}) | "
        f"TabPFN={100*np.mean([r['tabpfn_cov95'] for r in ds_recs]):5.1f}%(IS={np.mean([r['tabpfn_winkler95'] for r in ds_recs]):5.2f}) | "
        f"IsoFl={100*np.mean([r['iso_cov95'] for r in ds_recs]):5.1f}%(IS={np.mean([r['iso_winkler95'] for r in ds_recs]):6.2f}) | "
        f"SqrtLev={100*np.mean([r['sqrt_cov95'] for r in ds_recs]):5.1f}%(IS={np.mean([r['sqrt_winkler95'] for r in ds_recs]):5.2f}) | "
        f"Const={100*np.mean([r['const_cov95'] for r in ds_recs]):5.1f}%(IS={np.mean([r['const_winkler95'] for r in ds_recs]):5.2f}) | "
        f"EpICL={100*np.mean([r['epicl_cov95'] for r in ds_recs]):5.1f}%(IS={np.mean([r['epicl_winkler95'] for r in ds_recs]):5.2f}, {ds_recs[0]['epicl_q_mode']})"
    )

with open("phase4_final_6datasets.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSAVED phase4_final_6datasets.json")
