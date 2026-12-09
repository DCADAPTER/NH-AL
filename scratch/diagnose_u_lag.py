import json
import glob
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

# Compare AK-MCS-U reference vs nh across all available paired reps (up to 30 for speed)
reps = sorted([p.name for p in Path("runs/AK-MCS-U").glob("rep_*")])
print(f"Found {len(reps)} reps in AK-MCS-U. Analyzing first 30 paired reps...")

rows_calls = []
rows_sel = []

n_paired = 0
for rep in reps:
    p_ref_g = Path(f"runs/AK-MCS-U/{rep}/reference/g_calls.jsonl")
    p_nh_g = Path(f"runs/AK-MCS-U/{rep}/nh/g_calls.jsonl")
    p_nh_s = Path(f"runs/AK-MCS-U/{rep}/nh/selection.jsonl")
    p_ref_s = Path(f"runs/AK-MCS-U/{rep}/reference/selection.jsonl")
    if not (p_ref_g.is_file() and p_nh_g.is_file() and p_nh_s.is_file() and p_ref_s.is_file()):
        continue
    n_paired += 1
    if n_paired > 30:
        break

    for mode, pg, ps in [("reference", p_ref_g, p_ref_s), ("nh", p_nh_g, p_nh_s)]:
        with open(pg, "r") as f:
            g_recs = [json.loads(l) for l in f if l.strip()]
        with open(ps, "r") as f:
            s_recs = [json.loads(l) for l in f if l.strip()]

        X_hist = []
        for idx, gr in enumerate(g_recs):
            x = np.asarray(gr["x"], dtype=float)
            y = float(gr["y"])
            cc = int(gr["cumulative_calls"])
            r = float(np.linalg.norm(x))
            if len(X_hist) > 0:
                dists = np.linalg.norm(np.asarray(X_hist) - x, axis=1)
                d_min = float(dists.min())
            else:
                d_min = np.nan
            X_hist.append(x)
            if gr.get("role") != "initial":
                rows_calls.append({
                    "rep": rep, "mode": mode, "call": cc,
                    "r": r, "abs_y": abs(y), "is_fail": y <= 0,
                    "d_min": d_min,
                    "cell": (int(np.floor(x[0])), int(np.floor(x[1]))),
                })

        # For NH, compare x_reference vs x_selected relative to X_hist BEFORE that step!
        if mode == "nh":
            X_init = [np.asarray(gr["x"], dtype=float) for gr in g_recs if gr.get("role") == "initial"]
            X_train = list(X_init)
            for s_idx, sr in enumerate(s_recs):
                xr = np.asarray(sr["x_reference"], dtype=float)
                xs = np.asarray(sr["x_selected"], dtype=float)
                T = np.asarray(X_train)
                d_ref = float(np.linalg.norm(T - xr, axis=1).min())
                d_sel = float(np.linalg.norm(T - xs, axis=1).min())
                rr = float(np.linalg.norm(xr))
                rs = float(np.linalg.norm(xs))
                disp = float(np.linalg.norm(xs - xr))
                rows_sel.append({
                    "rep": rep,
                    "call": len(X_train) + 1,
                    "a_ref": float(sr["a_reference"]),
                    "a_sel": float(sr["a_selected"]),
                    "r_ref": rr, "r_sel": rs, "dr": rs - rr,
                    "d_ref": d_ref, "d_sel": d_sel, "dd": d_sel - d_ref,
                    "disp": disp, "moved": disp > 1e-8,
                })
                X_train.append(xs)

df_c = pd.DataFrame(rows_calls)
df_s = pd.DataFrame(rows_sel)

df_c["bin"] = pd.cut(df_c["call"], bins=[10, 100, 200, 300, 400, 500, 605], labels=["11-100", "101-200", "201-300", "301-400", "401-500", "501-600"])
pd.set_option("display.max_columns", 25)
pd.set_option("display.width", 190)

print("\n=== 1. AK-MCS-U: Reference vs NH by Call Window ===")
g1 = df_c.groupby(["bin", "mode"], observed=False).agg(
    mean_r=("r", "mean"),
    pct_r_gt35=("r", lambda s: (s > 3.5).mean()*100),
    pct_r_gt40=("r", lambda s: (s > 4.0).mean()*100),
    mean_d_min=("d_min", "mean"),
    med_d_min=("d_min", "median"),
    pct_d_lt_005=("d_min", lambda s: (s < 0.05).mean()*100),
    pct_d_lt_010=("d_min", lambda s: (s < 0.10).mean()*100),
    pct_d_lt_020=("d_min", lambda s: (s < 0.20).mean()*100),
    mean_abs_y=("abs_y", "mean"),
    med_abs_y=("abs_y", "median"),
)
print(g1.round(4).to_string())

print("\n=== 2. Inside AK-MCS-U (NH): Did NH move CLOSER to existing training points (dd = d_sel - d_ref)? ===")
df_s["bin"] = pd.cut(df_s["call"], bins=[10, 100, 200, 300, 400, 500, 605], labels=["11-100", "101-200", "201-300", "301-400", "401-500", "501-600"])
mv = df_s[df_s["moved"]].copy()
g2 = mv.groupby("bin", observed=False).agg(
    n_mv=("dd", "count"),
    mean_a_ref=("a_ref", "mean"),
    mean_a_sel=("a_sel", "mean"),
    mean_d_ref=("d_ref", "mean"),
    mean_d_sel=("d_sel", "mean"),
    mean_dd=("dd", "mean"),
    pct_closer=("dd", lambda s: (s < 0).mean()*100),
    pct_d_sel_lt_005=("d_sel", lambda s: (s < 0.05).mean()*100),
    pct_d_ref_lt_005=("d_ref", lambda s: (s < 0.05).mean()*100),
    mean_dr=("dr", "mean"),
    mean_disp=("disp", "mean"),
)
print(g2.round(4).to_string())

print("\n=== 3. Cumulative Calls in R>3.5, R>4.0, and d_min<0.10 up to Call 450 (Mean per Run) ===")
c450 = df_c[df_c["call"] <= 450]
per_run = c450.groupby(["rep", "mode"]).agg(
    n_r_gt35=("r", lambda s: (s > 3.5).sum()),
    n_r_gt40=("r", lambda s: (s > 4.0).sum()),
    n_d_lt005=("d_min", lambda s: (s < 0.05).sum()),
    n_d_lt010=("d_min", lambda s: (s < 0.10).sum()),
    n_d_lt015=("d_min", lambda s: (s < 0.15).sum()),
    n_cells_in_r3=("cell", lambda s: s[c450.loc[s.index, "r"] <= 3.0].nunique()),
    n_pts_in_r25=("r", lambda s: (s <= 2.5).sum()),
    n_pts_in_r30=("r", lambda s: (s <= 3.0).sum()),
).groupby("mode").mean()
print(per_run.round(2).to_string())
