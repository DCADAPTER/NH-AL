import json
import glob
import time
from pathlib import Path
import numpy as np
import pandas as pd

t0 = time.time()

# Load collapse flags from previous artifact if available
collapse_csv = Path("artifacts/analyze/collapse/collapse_per_iteration.csv")
df_col = pd.read_csv(collapse_csv)
col_lookup = {}
for row in df_col.itertuples(index=False):
    col_lookup[(row.raw_method, row.repetition, row.mode, row.iteration)] = bool(row.is_collapsed)
print(f"Loaded {len(col_lookup):,} collapse flags in {time.time()-t0:.2f}s.")

# Scan selection.jsonl for Rastrigin2 runs
sel_files = sorted(glob.glob('runs/**/selection.jsonl', recursive=True))
records = []

for fpath in sel_files:
    parts = Path(fpath).parts
    if len(parts) < 5:
        continue
    raw_method, rep, mode = parts[1], parts[2], parts[3]
    if 'Rastrigin100' in raw_method:
        continue
    
    with open(fpath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            it = rec.get('iteration', 0)
            is_col = col_lookup.get((raw_method, rep, mode, it), False)
            lf = rec.get('learning_function', None)
            
            # Check child box boundary hit in nh_diagnostics
            diags = rec.get('nh_diagnostics')
            if isinstance(diags, dict):
                diags_list = [diags]
            elif isinstance(diags, list):
                diags_list = diags
            else:
                diags_list = []

            if 'x_selected_batch' in rec and 'x_references' in rec:
                xs_sel = rec['x_selected_batch']
                xs_ref = rec['x_references']
            else:
                x_s = rec.get('x_selected', rec.get('x'))
                x_r = rec.get('x_reference', x_s)
                if x_s is None:
                    continue
                xs_sel = [x_s]
                xs_ref = [x_r if x_r is not None else x_s]
            
            for idx, (x_r, x_s) in enumerate(zip(xs_ref, xs_sel)):
                xr = np.asarray(x_r, dtype=float)
                xs = np.asarray(x_s, dtype=float)
                rr = float(np.linalg.norm(xr))
                rs = float(np.linalg.norm(xs))
                diff = xs - xr
                disp = float(np.linalg.norm(diff))
                dr = rs - rr
                moved = disp > 1e-8
                
                if moved and rr > 1e-8:
                    cos_rad = float(np.dot(diff, xr) / (disp * rr))
                else:
                    cos_rad = np.nan
                
                # Check if child hit box boundary (±0.5)
                hit_bound = False
                if idx < len(diags_list) and isinstance(diags_list[idx], dict):
                    children = diags_list[idx].get('children', [])
                    for ch in children:
                        if 'x_final' in ch and 'bounds' in ch:
                            xf = ch['x_final']
                            bnds = ch['bounds']
                            # Check if x_final matches xs
                            if xf is not None and bnds is not None and np.linalg.norm(np.asarray(xf, dtype=float) - xs) < 1e-5:
                                for val, (lo, hi) in zip(xf, bnds):
                                    if abs(val - lo) < 1e-4 or abs(val - hi) < 1e-4:
                                        hit_bound = True
                                        break
                
                records.append({
                    'method': raw_method,
                    'rep': rep,
                    'mode': mode,
                    'iteration': it,
                    'is_collapsed': is_col,
                    'lf': lf,
                    'r_ref': rr,
                    'r_sel': rs,
                    'dr': dr,
                    'disp': disp,
                    'moved': moved,
                    'cos_rad': cos_rad,
                    'hit_bound': hit_bound,
                    'log_pdf_ratio': -0.5 * (rs**2 - rr**2),
                })

df = pd.DataFrame(records)
print(f"Extracted {len(df):,} point selections in {time.time()-t0:.2f}s.")

# 1. Compare Clean (non-collapsed) vs Collapsed for NH mode!
nh = df[df['mode'] == 'nh'].copy()
print("\n=== NH Mode: NON-COLLAPSED vs COLLAPSED Iterations ===")
grp = nh.groupby(['method', 'is_collapsed']).agg(
    n_pts=('r_sel', 'count'),
    move_pct=('moved', lambda s: s.mean()*100),
    outward_mv_pct=('dr', lambda s: (s[nh.loc[s.index, 'moved']] > 0).mean()*100 if nh.loc[s.index, 'moved'].any() else np.nan),
    mean_dr_mv=('dr', lambda s: s[nh.loc[s.index, 'moved']].mean() if nh.loc[s.index, 'moved'].any() else 0.0),
    mean_cos_rad=('cos_rad', 'mean'),
    hit_bound_mv_pct=('hit_bound', lambda s: s[nh.loc[s.index, 'moved']].mean()*100 if nh.loc[s.index, 'moved'].any() else np.nan),
    mean_r_ref=('r_ref', 'mean'),
    mean_r_sel=('r_sel', 'mean'),
    gt_4_0_pct=('r_sel', lambda s: (s > 4.0).mean()*100),
    gt_4_5_pct=('r_sel', lambda s: (s > 4.5).mean()*100),
    mean_log_pdf_drop=('log_pdf_ratio', 'mean'),
)
pd.set_option('display.max_columns', 25)
pd.set_option('display.width', 190)
print(grp.round(3).to_string())

# 2. Check outward push by radial zone of x_reference (r_ref bins) in NON-COLLAPSED NH!
print("\n=== NON-COLLAPSED NH: Outward Drift by Starting Radius r_ref ===")
nh_clean = nh[(~nh['is_collapsed']) & (nh['moved'])].copy()
nh_clean['r_bin'] = pd.cut(nh_clean['r_ref'], bins=[0, 1.5, 2.5, 3.5, 4.0, 10.0], labels=['[0,1.5]', '(1.5,2.5]', '(2.5,3.5]', '(3.5,4.0]', '>4.0'])
for m in ['AK-MCS-C2', 'AK-MCS-EFF', 'AK-MCS-U', 'ABSVR-Epsilon']:
    sub = nh_clean[nh_clean['method'] == m]
    g = sub.groupby('r_bin', observed=False).agg(
        n=('dr', 'count'),
        outward_pct=('dr', lambda s: (s > 0).mean()*100),
        mean_dr=('dr', 'mean'),
        mean_cos=('cos_rad', 'mean'),
        hit_bound_pct=('hit_bound', lambda s: s.mean()*100),
        mean_log_pdf_drop=('log_pdf_ratio', 'mean'),
    )
    print(f"\n--- {m} (Clean Moved NH Points) ---")
    print(g.round(3).to_string())

# 3. Check SSIS by learning function!
ssis_nh = nh[(nh['method'] == 'ABSVR-SSIS-Epsilon') & (nh['moved'])].copy()
if not ssis_nh.empty:
    print("\n=== ABSVR-SSIS-Epsilon (NH Moved) by Learning Function ===")
    print(ssis_nh.groupby('lf').agg(
        n=('dr', 'count'),
        outward_pct=('dr', lambda s: (s > 0).mean()*100),
        mean_dr=('dr', 'mean'),
        mean_cos=('cos_rad', 'mean'),
        gt_4_0_pct=('r_sel', lambda s: (s > 4.0).mean()*100),
        hit_bound_pct=('hit_bound', lambda s: s.mean()*100),
    ).round(3).to_string())
