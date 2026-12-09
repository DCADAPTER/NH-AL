import json
import glob
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

# 1. Check exact intermediate performance curve of AK-MCS-U in bootstrap_by_checkpoint.csv
boot_csv = Path("artifacts/analyze/bootstrap/bootstrap_by_checkpoint.csv")
df_boot = pd.read_csv(boot_csv)
u_boot = df_boot[df_boot["experiment"] == "AK-MCS-U"].sort_values(["metric", "n_true_calls"])
print("=== AK-MCS-U Bootstrap Improvement Curve (Reference - NH, positive = NH wins, negative = NH loses) ===")
cols = ["metric", "n_true_calls", "n_pairs", "reference_mean", "nh_mean", "mean_improvement_scaled", "ci_low_scaled", "ci_high_scaled"]
avail_cols = [c for c in cols if c in u_boot.columns]
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 180)
print(u_boot[avail_cols].to_string(index=False))

# 2. Check all_metrics.csv for AK-MCS-U
all_m = pd.read_csv("artifacts/analyze/all_in_one/all_metrics.csv")
u_m = all_m[all_m["experiment"] == "AK-MCS-U"].copy()
u_m["abs_error"] = u_m["error"].abs()
piv = u_m[np.isfinite(u_m["abs_error"])].groupby(["metric", "n_true_calls", "mode"])["abs_error"].mean().unstack("mode")
piv["diff_ref_minus_nh"] = piv["reference"] - piv["nh"]
print("\n=== AK-MCS-U Mean |Error| by n_true_calls (from all_metrics.csv) ===")
print(piv.round(5).to_string())
