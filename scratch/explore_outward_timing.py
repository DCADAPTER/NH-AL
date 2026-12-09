import json
import glob
from pathlib import Path
import numpy as np
import pandas as pd

# Check fixed_samples.json max radius in rep_001
fs_path = Path("runs/AK-MCS-C2/rep_001/nh/fixed_samples.json")
if fs_path.is_file():
    with open(fs_path, "r") as f:
        fs = json.load(f)
    print("fixed_samples keys:", list(fs.keys()) if isinstance(fs, dict) else type(fs))
    for k in (fs.keys() if isinstance(fs, dict) else []):
        val = fs[k]
        if isinstance(val, list) and len(val) > 0 and isinstance(val[0], list):
            arr = np.asarray(val, dtype=float)
            r = np.linalg.norm(arr, axis=1)
            print(f"  {k}: shape={arr.shape}, mean_r={r.mean():.3f}, p95={np.percentile(r,95):.3f}, p99={np.percentile(r,99):.3f}, max_r={r.max():.3f}, pct>4.0={(r>4.0).mean()*100:.4f}%")

# Check iteration-stage evolution of r_sel and outward drift for AK-MCS-C2 & EFF & U
for method in ['AK-MCS-C2', 'AK-MCS-EFF', 'AK-MCS-U']:
    for mode in ['reference', 'nh']:
        rows = []
        for fpath in sorted(glob.glob(f'runs/{method}/rep_*/{mode}/selection.jsonl'))[:20]:
            with open(fpath, 'r') as f:
                lines = [json.loads(l) for l in f if l.strip()]
            n_tot = len(lines)
            for idx, rec in enumerate(lines):
                frac = idx / max(n_tot - 1, 1)
                x_s = rec.get('x_selected', rec.get('x'))
                x_r = rec.get('x_reference', x_s)
                if x_s is None: continue
                rs = float(np.linalg.norm(x_s))
                rr = float(np.linalg.norm(x_r))
                rows.append((frac, rr, rs, rs - rr))
        df_m = pd.DataFrame(rows, columns=['frac', 'rr', 'rs', 'dr'])
        df_m['stage'] = pd.cut(df_m['frac'], bins=[-0.01, 0.25, 0.5, 0.75, 1.01], labels=['Q1(0-25%)', 'Q2(25-50%)', 'Q3(50-75%)', 'Q4(75-100%)'])
        g = df_m.groupby('stage', observed=False).agg(
            mean_r=('rs', 'mean'),
            gt4_pct=('rs', lambda s: (s > 4.0).mean()*100),
            mean_dr=('dr', 'mean'),
        )
        print(f"\n=== {method} ({mode}) by Progress Quartile ===")
        print(g.round(3).to_string())
