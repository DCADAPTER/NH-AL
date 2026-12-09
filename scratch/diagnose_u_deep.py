import json
from pathlib import Path
import numpy as np
import pandas as pd

reps = sorted([p.name for p in Path("runs/AK-MCS-U").glob("rep_*")])

# 1. Exact call budget accounting up to call 450 across ALL 66 paired reps
budget_rows = []
eval_rows = []

for rep in reps:
    p_rg = Path(f"runs/AK-MCS-U/{rep}/reference/g_calls.jsonl")
    p_ng = Path(f"runs/AK-MCS-U/{rep}/nh/g_calls.jsonl")
    p_re = Path(f"runs/AK-MCS-U/{rep}/reference/evaluation.jsonl")
    p_ne = Path(f"runs/AK-MCS-U/{rep}/nh/evaluation.jsonl")
    if not (p_rg.is_file() and p_ng.is_file() and p_re.is_file() and p_ne.is_file()):
        continue

    for mode, pg, pe in [("reference", p_rg, p_re), ("nh", p_ng, p_ne)]:
        with open(pg, "r") as f:
            g_recs = [json.loads(l) for l in f if l.strip()]
        X_hist = []
        pts = []
        for gr in g_recs:
            x = np.asarray(gr["x"], dtype=float)
            cc = int(gr["cumulative_calls"])
            if len(X_hist) > 0:
                d_min = float(np.linalg.norm(np.asarray(X_hist) - x, axis=1).min())
            else:
                d_min = np.nan
            X_hist.append(x)
            if gr.get("role") != "initial" and cc <= 450:
                pts.append((float(np.linalg.norm(x)), d_min, abs(float(gr["y"]))))
        if not pts:
            continue
        arr = np.asarray(pts)
        r, dm, ay = arr[:, 0], arr[:, 1], arr[:, 2]
        budget_rows.append({
            "rep": rep, "mode": mode,
            "r_0_2": (r <= 2.0).sum(),
            "r_2_25": ((r > 2.0) & (r <= 2.5)).sum(),
            "r_25_3": ((r > 2.5) & (r <= 3.0)).sum(),
            "r_3_35": ((r > 3.0) & (r <= 3.5)).sum(),
            "r_35_4": ((r > 3.5) & (r <= 4.0)).sum(),
            "r_gt4": (r > 4.0).sum(),
            "d_lt_005": (dm < 0.05).sum(),
            "d_005_015": ((dm >= 0.05) & (dm < 0.15)).sum(),
            "d_gt_015": (dm >= 0.15).sum(),
            "mean_d_min": dm.mean(),
            "mean_r": r.mean(),
        })

        # Sample evaluation.jsonl at specific checkpoints
        with open(pe, "r") as f:
            for line in f:
                if not line.strip(): continue
                rec = json.loads(line)
                nc = rec.get("n_true_calls")
                if nc in (50, 100, 200, 300, 350, 400, 450, 500, 550):
                    tlog = rec.get("training_log", {})
                    th = tlog.get("theta", [np.nan, np.nan])
                    eval_rows.append({
                        "rep": rep, "mode": mode, "n_calls": nc,
                        "min_u": rec.get("criterion", np.nan),
                        "pf_surr": rec.get("pf_surrogate", np.nan),
                        "theta_mean": float(np.mean(th)),
                        "sigma2": tlog.get("process_variance", np.nan),
                    })

df_b = pd.DataFrame(budget_rows)
print(f"Analyzed {df_b['rep'].nunique()} paired AK-MCS-U reps.")
print("\n=== Exact Call Allocation up to Call 450 (Mean Calls per Run, Sum of radial bins = 440) ===")
b_agg = df_b.groupby("mode").mean(numeric_only=True)
b_agg.loc["diff (nh - ref)"] = b_agg.loc["nh"] - b_agg.loc["reference"]
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 180)
print(b_agg.round(2).to_string())

df_e = pd.DataFrame(eval_rows)
print("\n=== AK-MCS-U Evaluation Dynamics (min_U, theta_mean, sigma2, pf_surr) ===")
e_agg = df_e.groupby(["n_calls", "mode"]).mean(numeric_only=True).unstack("mode")
print(e_agg.round(4).to_string())
