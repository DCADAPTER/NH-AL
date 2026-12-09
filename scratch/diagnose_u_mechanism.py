import json
from pathlib import Path
import numpy as np
import pandas as pd
from metamodels.ordinary_kriging import OrdinaryKriging

# 1. Check across ALL 66 reps: how many distinct Rastrigin failure islands (y <= 0 in core R<=2.5)
#    are discovered at n=350, 400, 450 in Reference vs NH?
#    AND check |y| distribution (is NH over-exploiting exact boundary g(x)≈0 instead of exploring new islands?)
reps = sorted([p.name for p in Path("runs/AK-MCS-U").glob("rep_*")])

island_rows = []
for rep in reps:
    p_rg = Path(f"runs/AK-MCS-U/{rep}/reference/g_calls.jsonl")
    p_ng = Path(f"runs/AK-MCS-U/{rep}/nh/g_calls.jsonl")
    if not (p_rg.is_file() and p_ng.is_file()):
        continue
    for mode, pg in [("reference", p_rg), ("nh", p_ng)]:
        with open(pg, "r") as f:
            recs = [json.loads(l) for l in f if l.strip()]
        xs = np.array([r["x"] for r in recs], dtype=float)
        ys = np.array([r["y"] for r in recs], dtype=float)
        ccs = np.array([r["cumulative_calls"] for r in recs], dtype=int)
        rs = np.linalg.norm(xs, axis=1)
        # In Rastrigin 2D, failure islands are centered near (k + 0.5, m + 0.5) => floor(x) identifies each unit cell!
        cells = [tuple(np.floor(pt).astype(int)) for pt in xs]
        for ckpt in (100, 200, 300, 350, 400, 450, 500):
            m = ccs <= ckpt
            core = m & (rs <= 2.5)
            core_fail = core & (ys <= 0)
            all_fail = m & (ys <= 0)
            island_rows.append({
                "rep": rep, "mode": mode, "ckpt": ckpt,
                "n_core_pts": int(core.sum()),
                "n_core_fail_pts": int(core_fail.sum()),
                "n_core_fail_islands": len(set(c for c, f in zip(cells, core_fail) if f)),
                "n_all_fail_islands": len(set(c for c, f in zip(cells, all_fail) if f)),
                "frac_near_zero_y": float((np.abs(ys[m]) < 0.5).mean() * 100),
                "mean_abs_y": float(np.abs(ys[m]).mean()),
            })

df_isl = pd.DataFrame(island_rows)
print("=== Failure Island Discovery & Exploitation vs Exploration (66 paired AK-MCS-U reps) ===")
agg = df_isl.groupby(["ckpt", "mode"]).mean(numeric_only=True).unstack("mode")
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 190)
print(agg.round(3).to_string())

# 2. Direct sigma(x_selected) vs sigma(x_reference) test on rep_001 (every 10th iter from iter 10 to 500)
p_ng = Path("runs/AK-MCS-U/rep_001/nh/g_calls.jsonl")
p_ns = Path("runs/AK-MCS-U/rep_001/nh/selection.jsonl")
p_ne = Path("runs/AK-MCS-U/rep_001/nh/evaluation.jsonl")
with open(p_ng) as f: g_recs = [json.loads(l) for l in f if l.strip()]
with open(p_ns) as f: s_recs = [json.loads(l) for l in f if l.strip()]
with open(p_ne) as f: e_recs = [json.loads(l) for l in f if l.strip()]

X_all = np.array([r["x"] for r in g_recs], dtype=float)
Y_all = np.array([r["y"] for r in g_recs], dtype=float)
n_init = sum(1 for r in g_recs if r.get("role") == "initial")

sigma_comp = []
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
    ok = OrdinaryKriging(theta=tlog["theta"], nugget=tlog.get("nugget", 1e-6), optimize=False)
    ok.fit(X_all[:n_train], Y_all[:n_train])
    pr = ok.predict(xr)
    ps = ok.predict(xs)
    sr_sig = np.sqrt(pr.require("epistemic_variance"))
    ss_sig = np.sqrt(ps.require("epistemic_variance"))
    sr_mu = abs(pr.require("mean"))
    ss_mu = abs(ps.require("mean"))
    sigma_comp.append({
        "iter": idx, "n_train": n_train,
        "mu_ref": sr_mu, "mu_sel": ss_mu,
        "sig_ref": sr_sig, "sig_sel": ss_sig,
        "sig_ratio": ss_sig / sr_sig if sr_sig > 0 else np.nan,
        "sig_dropped": ss_sig < sr_sig,
        "mu_dropped": ss_mu < sr_mu,
        "u_ref": sr_mu / sr_sig, "u_sel": ss_mu / ss_sig,
        "d_ref": float(np.linalg.norm(X_all[:n_train] - xr, axis=1).min()),
        "d_sel": float(np.linalg.norm(X_all[:n_train] - xs, axis=1).min()),
    })

df_sig = pd.DataFrame(sigma_comp)
print(f"\n=== Direct Kriging (|mu|, sigma) at x_reference vs x_selected in AK-MCS-U/rep_001/nh (N={len(df_sig)} moved steps) ===")
print(f"  |mu| decreased by NH:   {df_sig['mu_dropped'].mean()*100:.1f}%  (mean |mu|: {df_sig['mu_ref'].mean():.4f} -> {df_sig['mu_sel'].mean():.4f})")
print(f"  sigma DECREASED by NH:  {df_sig['sig_dropped'].mean()*100:.1f}%  (mean sigma: {df_sig['sig_ref'].mean():.4f} -> {df_sig['sig_sel'].mean():.4f}, median ratio={df_sig['sig_ratio'].median():.4f})")
print(f"  U = |mu|/sigma:         {df_sig['u_ref'].mean():.4f} -> {df_sig['u_sel'].mean():.4f}")
print(f"  d_min to training set:  {df_sig['d_ref'].mean():.4f} -> {df_sig['d_sel'].mean():.4f}")
df_sig["phase"] = pd.cut(df_sig["n_train"], bins=[0, 200, 400, 600], labels=["Early(<=200)", "Mid(201-400)", "Late(401-600)"])
print(df_sig.groupby("phase", observed=False)[["mu_ref", "mu_sel", "sig_ref", "sig_sel", "sig_dropped", "d_ref", "d_sel"]].mean().round(4).to_string())
