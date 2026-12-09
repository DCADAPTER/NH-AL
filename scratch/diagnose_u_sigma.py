import json
from pathlib import Path
import numpy as np
import pandas as pd
from metamodels.ordinary_kriging import OrdinaryKriging

sigma_comp = []
for rep in ["rep_001", "rep_002", "rep_003", "rep_004", "rep_005"]:
    p_ng = Path(f"runs/AK-MCS-U/{rep}/nh/g_calls.jsonl")
    p_ns = Path(f"runs/AK-MCS-U/{rep}/nh/selection.jsonl")
    p_ne = Path(f"runs/AK-MCS-U/{rep}/nh/evaluation.jsonl")
    with open(p_ng) as f: g_recs = [json.loads(l) for l in f if l.strip()]
    with open(p_ns) as f: s_recs = [json.loads(l) for l in f if l.strip()]
    with open(p_ne) as f: e_recs = [json.loads(l) for l in f if l.strip()]

    X_all = np.array([r["x"] for r in g_recs], dtype=float)
    Y_all = np.array([r["y"] for r in g_recs], dtype=float)
    n_init = sum(1 for r in g_recs if r.get("role") == "initial")

    for idx in range(0, min(len(s_recs), len(e_recs)), 5):
        sr = s_recs[idx]
        er = e_recs[idx]
        xr = np.asarray(sr["x_reference"], dtype=float)
        xs = np.asarray(sr["x_selected"], dtype=float)
        if np.linalg.norm(xs - xr) <= 1e-8:
            continue
        tlog = er.get("training_log", {})
        n_train = n_init + idx
        if n_train > len(X_all):
            break
        ok = OrdinaryKriging({"theta": tlog["theta"], "nugget": tlog.get("nugget", 1e-6), "optimize": False})
        ok.fit(X_all[:n_train], Y_all[:n_train])
        pr = ok.predict(xr)
        ps = ok.predict(xs)
        sr_sig = np.sqrt(pr.require("epistemic_variance"))
        ss_sig = np.sqrt(ps.require("epistemic_variance"))
        sr_mu = abs(pr.require("mean"))
        ss_mu = abs(ps.require("mean"))
        sigma_comp.append({
            "rep": rep, "iter": idx, "n_train": n_train,
            "mu_ref": sr_mu, "mu_sel": ss_mu,
            "sig_ref": sr_sig, "sig_sel": ss_sig,
            "sig_ratio": ss_sig / sr_sig if sr_sig > 0 else np.nan,
            "sig_dropped": ss_sig < sr_sig,
            "sig_dropped_gt10pct": (ss_sig < 0.9 * sr_sig),
            "mu_dropped": ss_mu < sr_mu,
            "u_ref": sr_mu / sr_sig, "u_sel": ss_mu / ss_sig,
            "d_ref": float(np.linalg.norm(X_all[:n_train] - xr, axis=1).min()),
            "d_sel": float(np.linalg.norm(X_all[:n_train] - xs, axis=1).min()),
            "r_ref": float(np.linalg.norm(xr)), "r_sel": float(np.linalg.norm(xs)),
        })

df_sig = pd.DataFrame(sigma_comp)
print(f"=== Direct Kriging (|mu|, sigma) at x_reference vs x_selected in AK-MCS-U NH (5 reps, N={len(df_sig)} moved steps) ===")
print(f"  |mu| decreased by NH:         {df_sig['mu_dropped'].mean()*100:.1f}%  (mean |mu|: {df_sig['mu_ref'].mean():.4f} -> {df_sig['mu_sel'].mean():.4f})")
print(f"  sigma DECREASED by NH:        {df_sig['sig_dropped'].mean()*100:.1f}%  (mean sigma: {df_sig['sig_ref'].mean():.4f} -> {df_sig['sig_sel'].mean():.4f}, mean ratio={df_sig['sig_ratio'].mean():.4f})")
print(f"  sigma dropped >10% by NH:     {df_sig['sig_dropped_gt10pct'].mean()*100:.1f}%")
print(f"  U = |mu|/sigma:               {df_sig['u_ref'].mean():.4f} -> {df_sig['u_sel'].mean():.4f}")
print(f"  d_min to training set:        {df_sig['d_ref'].mean():.4f} -> {df_sig['d_sel'].mean():.4f}")
df_sig["phase"] = pd.cut(df_sig["n_train"], bins=[0, 150, 300, 450, 600], labels=["10-150", "151-300", "301-450", "451-600"])
print("\nBy Training Call Phase:")
print(df_sig.groupby("phase", observed=False)[["mu_ref", "mu_sel", "sig_ref", "sig_sel", "sig_dropped", "sig_dropped_gt10pct", "d_ref", "d_sel"]].mean().round(4).to_string())
