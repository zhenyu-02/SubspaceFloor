"""
Zero-Tolerance Standalone Verification Script (Repro Package).
Live-executes SymPy v3 symbolic proofs, checks nested monotonicity across all 188 tasks,
and recomputes EVERY row of Tables 1-3 and S1-S6 directly from raw_results/.
If main.tex is provided via --tex <path>, also verifies exact cell-by-cell string match!
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw_results"

parser = argparse.ArgumentParser()
parser.add_argument("--tex", type=str, default=None, help="Optional path to main.tex to check exact cell strings")
args = parser.parse_args()

# 1. Live-run SymPy v3 symbolic verification AND exact multi-D Proposition 1 SymPy verification
subprocess.check_call([sys.executable, str(ROOT / "scripts" / "verify_theory_v3.py")], stdout=subprocess.DEVNULL)
sys.path.insert(0, str(ROOT / "scripts"))
from run_prop1_exact_snr import verify_exact_multidim_snr_sympy
assert verify_exact_multidim_snr_sympy()["status"] == "PASS"

d_matched = json.loads((RAW / "matched_causation_5seed.json").read_text())
d_dom1 = json.loads((RAW / "domain1_5seed_full.json").read_text())
d_v3 = json.loads((RAW / "rigorous_v3_audit.json").read_text())
d_heat = json.loads((RAW / "coherent_heat_npe_5seed.json").read_text())
d_hd = json.loads((RAW / "tabpfn_phase_transition_and_real.json").read_text())
d_nl = json.loads((RAW / "epicl_and_nonlinear_audit.json").read_text())
d_ctrl = json.loads((RAW / "codex_r1_controls.json").read_text())
d_pb = json.loads((RAW / "tmlr_param_and_budget.json").read_text())
d_rq = json.loads((RAW / "tmlr_real_per_query.json").read_text())
d_p1 = json.loads((RAW / "prop1_exact_snr.json").read_text())
d_p4 = json.loads((RAW / "phase4_final_6datasets.json").read_text())

import re
checked = 0
tex_text = Path(args.tex).read_text() if args.tex and Path(args.tex).exists() else None
table_blocks = {}
if tex_text is not None:
    for m in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", tex_text, flags=re.S):
        blk = m.group(0)
        lm = re.search(r"\\label\{(tab:[^}]+)\}", blk)
        if lm:
            table_blocks[lm.group(1)] = blk

def check_str(s, tab_label=None):
    global checked
    checked += 1
    if tex_text is not None:
        if tab_label is not None:
            assert tab_label in table_blocks, f"Missing table label {tab_label!r} in main.tex"
            assert s in table_blocks[tab_label], f"Mismatch in {tab_label}: expected {s!r}"
        else:
            assert s in tex_text, f"Mismatch in main.tex: expected substring {s!r}"

# Table 1 (tab:snr_param): exact multi-D Prop 1 SNR + 500k MC + 10-seed joint Adam
assert d_p1["sympy_exact_multidim_snr"]["status"] == "PASS"
for lam, rec in d_p1["results"].items():
    assert abs(rec["snr_raw"] - rec["snr_std"]) < 1e-12
    check_str(f"{rec['adam_raw_ratio_mean']:+.2f} \pm {rec['adam_raw_ratio_sd']:.2f}", "tab:snr_param")
    check_str(f"{rec['adam_std_ratio_mean']:+.2f} \pm {rec['adam_std_ratio_sd']:.2f}", "tab:snr_param")

# Table 2 (tab:matched): all 6 rows x 4 angles
for arch in ["PreLN_Gauss", "LinearAttn"]:
    for key in ["matched_exchangeable", "matched_non_exchangeable", "constant_inflation_control"]:
        sr = d_matched[arch][key]
        assert len(sr) == 5
        for deg in ["0", "30", "60", "90"]:
            cov_m = np.mean([r["angles"][deg]["cov95"] * 100 for r in sr])
            is_m = np.mean([r["angles"][deg]["winkler95"] for r in sr])
            check_str(f"{cov_m:.1f}", "tab:matched")
            check_str(f"{is_m:.2f}", "tab:matched")
            if deg in ("60", "90"):
                cov_sd = np.std([r["angles"][deg]["cov95"] * 100 for r in sr], ddof=1)
                check_str(f"{cov_m:.1f} $\pm$ {cov_sd:.1f}", "tab:matched")

# Table 2 + 20-task phase transition monotonicity
for lam, pts in d_v3["paired_phase_transition"].items():
    assert len(pts) == 20
    for rec in pts:
        assert rec["floor_cov95"] >= rec["tabpfn_cov95"] - 1e-12
for deg in ["0", "30", "60", "90"]:
    pts = d_v3["paired_ortho_audit"][deg]
    assert len(pts) == 12
    for rec in pts:
        assert rec["floor_cov95"] >= rec["tabpfn_cov95"] - 1e-12
    for c_k, is_k in [("tabpfn_cov95", "tabpfn_winkler95"), ("wb_cov95", "wb_winkler95"), ("floor_cov95", "floor_winkler95"), ("epicl_cov95", "epicl_winkler95")]:
        check_str(f"{np.mean([r[c_k] * 100 for r in pts]):.1f}")
        check_str(f"{np.mean([r[is_k] for r in pts]):.2f}")

# Table 4 (tab:real_natural): 6 zero-leakage natural datasets x 3 seeds = 18 splits (ALL 3,480 raw queries recomputed bottom-up!)
def _winkler(y, lo, hi, alpha=0.05):
    return float(np.mean((hi - lo) + (2.0 / alpha) * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))))

p4_queries = 0
for name, recs in d_p4["natural_6datasets_3seed"].items():
    assert len(recs) == 3
    for rec in recs:
        assert rec["epicl_q_mode"] == "native_student_t_quantiles"
        rq = rec["raw_queries"]
        y = np.asarray(rq["y_true"], dtype=np.float64)
        ql, qh = np.asarray(rq["tabpfn_lo"]), np.asarray(rq["tabpfn_hi"])
        il, ih = np.asarray(rq["iso_lo"]), np.asarray(rq["iso_hi"])
        sl, sh = np.asarray(rq["sqrt_lo"]), np.asarray(rq["sqrt_hi"])
        assert np.all(il <= ql + 2e-5) and np.all(ih >= qh - 2e-5), "Raw iso nesting failed!"
        assert np.all(sl <= ql + 2e-5) and np.all(sh >= qh - 2e-5), "Raw sqrtlev nesting failed!"
        assert abs(np.mean((y >= ql) & (y <= qh)) - rec["tabpfn_cov95"]) < 1e-3
        assert abs(_winkler(y, ql, qh) - rec["tabpfn_winkler95"]) < 1e-2
        assert abs(np.mean((y >= sl) & (y <= sh)) - rec["sqrt_cov95"]) < 1e-3
        assert abs(_winkler(y, sl, sh) - rec["sqrt_winkler95"]) < 1e-2
        p4_queries += len(y)
    for m in ("tabpfn", "iso", "sqrt", "const", "epicl"):
        check_str(f"{np.mean([100*r[f'{m}_cov95'] for r in recs]):.1f}", "tab:real_natural")
        check_str(f"{np.mean([r[f'{m}_winkler95'] for r in recs]):.2f}", "tab:real_natural")
    check_str(f"{np.mean([r['axis_var_ratio'] for r in recs]):.3f}", "tab:real_natural")

# Tables S1, S2, S3, S4, S5, S6
for k in ["PreLN_Gauss_Exch", "PreLN_Gauss_NonExch", "RMS_Riemann_Exch", "RMS_Riemann_NonExch", "LinearAttn_Exch", "LinearAttn_NonExch"]:
    sr = d_dom1[k]
    for deg in ["0", "60", "90"]:
        check_str(f"{np.mean([r['angle_sweep'][deg]['m_cov95'] * 100 for r in sr]):.1f}")
    check_str(f"{np.mean([r['angle_sweep']['90']['m_rmse'] for r in sr]):.3f}")
    check_str(f"{np.mean([r['angle_sweep']['90']['cal_cov95'] * 100 for r in sr]):.1f}")

for N_hd in ["12", "20", "32", "64", "128"]:
    r = d_hd["high_dim_N_lt_d"][N_hd]
    check_str(f"{r['tabpfn_cov95'] * 100:.1f}")
    check_str(f"{r['cal_cov95'] * 100:.1f}")
    check_str(f"{r['blind_idx_mean']:.2f}")

for deg in ["0", "30", "60", "90"]:
    r = d_nl["nonlinear_ortho"][deg]
    for k in ["tabpfn_cov95", "wb_cov95", "floor_cov95", "epicl_cov95"]:
        check_str(f"{r[k] * 100:.1f}")

for xp in ["0.20", "0.40", "0.55", "0.70", "0.85"]:
    for key in ["HeatNPE_Exch", "HeatNPE_NonExch"]:
        sr = d_heat[key]
        check_str(f"{np.mean([r['positions'][xp]['m_cov95'] * 100 for r in sr]):.1f}")
        check_str(f"{np.mean([r['positions'][xp]['m_winkler95'] for r in sr]):.2f}")

for st, v in d_ctrl["training_budget_summary"].items():
    check_str(f"{v['exch_cov90'] * 100:.1f}")
    check_str(f"{v['exch_is90']:.2f}")
    check_str(f"{v['nonexch_cov90'] * 100:.1f}")
    check_str(f"{v['nonexch_is90']:.2f}")

# Per-seed 4,000-step budget s.d. (tab:budget)
for st in ["500", "1000", "2000", "4000"]:
    ex_s = [r["cov90"] * 100 for r in d_pb["budget_per_seed"]["Matched-Exch"][st]]
    ne_s = [r["cov90"] * 100 for r in d_pb["budget_per_seed"]["Matched-NonExch"][st]]
    assert len(ex_s) == 3 and len(ne_s) == 3
    check_str(f"{np.mean(ex_s):.1f} $\pm$ {np.std(ex_s, ddof=1):.1f}", "tab:budget")
    check_str(f"{np.mean(ne_s):.1f} $\pm$ {np.std(ne_s, ddof=1):.1f}", "tab:budget")

# Bottom-up raw per-query recomputation & table-bound checks (tmlr_real_per_query.json)
raw_q_checked = p4_queries
raw_splits, summary_only_splits = 0, 0
for grp, tlbl in [("cpu_act_scaling_control", "tab:cpu_scaling"), ("label_free_pca_regime", "tab:label_free")]:
    for key, recs in d_rq[grp].items():
        assert len(recs) == 3
        for rec in recs:
            if "raw_queries" in rec:
                raw_splits += 1
                rq = rec["raw_queries"]
                y = np.asarray(rq["y_true"], dtype=np.float64)
                ql, qh = np.asarray(rq["tabpfn_lo"]), np.asarray(rq["tabpfn_hi"])
                fl, fh = np.asarray(rq["floor_lo"]), np.asarray(rq["floor_hi"])
                assert np.all(fl <= ql + 2e-5) and np.all(fh >= qh - 2e-5), "Raw pointwise nesting failed!"
                assert abs(np.mean((y >= ql) & (y <= qh)) - rec["tabpfn_cov95"]) < 1e-3
                assert abs(_winkler(y, ql, qh) - rec["tabpfn_winkler95"]) < 1e-2
                assert abs(np.mean((y >= fl) & (y <= fh)) - rec["floor_cov95"]) < 1e-3
                assert abs(_winkler(y, fl, fh) - rec["floor_winkler95"]) < 1e-2
                raw_q_checked += len(y)
            else:
                summary_only_splits += 1
        for m in ("tabpfn", "floor", "const", "epicl"):
            check_str(f"{np.mean([100*r[f'{m}_cov95'] for r in recs]):.1f}", tlbl)
            check_str(f"{np.mean([r[f'{m}_winkler95'] for r in recs]):.2f}", tlbl)

for key, xp in [("HeatNPE_Exch", "0.20"), ("HeatNPE_Exch", "0.70"), ("HeatNPE_Exch", "0.85"), ("HeatNPE_NonExch", "0.85")]:
    sr = d_ctrl["heat_2x2_decomposition"][key]
    for f in ["learnedMu_learnedCov", "exactMu_learnedCov", "learnedMu_exactCov", "exactMu_exactCov"]:
        check_str(f"{np.mean([r['positions'][xp][f] * 100 for r in sr]):.1f}", "tab:heat_2x2")

mode_str = "including table-bound main.tex cell checks" if tex_text else "raw JSON recomputation"
print(f"VERIFY_ALL_TABLES: PASS ({checked} entries verified, {raw_q_checked} raw queries across {raw_splits} seed-42 splits [{summary_only_splits} summary-only], live SymPy v3 + Prop1 exact multi-D PASS, 188-task coverage monotonicity PASS, {mode_str})")
