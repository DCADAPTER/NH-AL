import json
import glob
import time
from pathlib import Path
import numpy as np
import pandas as pd

t0 = time.time()
sel_files = sorted(glob.glob('runs/**/selection.jsonl', recursive=True))
print(f"Found {len(sel_files)} selection.jsonl files.")

run_stats = []
move_samples = []

for fpath in sel_files:
    parts = Path(fpath).parts
    if len(parts) < 5:
        continue
    method = parts[1]
    rep = parts[2]
    mode = parts[3]
    
    r_refs = []
    r_sels = []
    drs = []
    disps = []
    moved_flags = []
    outward_flags = []
    density_ratios = []
    max_r_sel = 0.0
    
    with open(fpath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            
            # Handle batch vs single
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
                
            for x_r, x_s in zip(xs_ref, xs_sel):
                xr = np.asarray(x_r, dtype=float)
                xs = np.asarray(x_s, dtype=float)
                rr = float(np.linalg.norm(xr))
                rs = float(np.linalg.norm(xs))
                disp = float(np.linalg.norm(xs - xr))
                dr = rs - rr
                moved = disp > 1e-8
                
                r_refs.append(rr)
                r_sels.append(rs)
                drs.append(dr)
                disps.append(disp)
                moved_flags.append(moved)
                outward_flags.append(dr > 1e-8)
                # log density ratio for standard normal: -0.5 * (rs^2 - rr^2)
                log_ratio = -0.5 * (rs**2 - rr**2)
                density_ratios.append(log_ratio)
                if rs > max_r_sel:
                    max_r_sel = rs

    if not r_sels:
        continue
    r_sels_arr = np.array(r_sels)
    r_refs_arr = np.array(r_refs)
    drs_arr = np.array(drs)
    disps_arr = np.array(disps)
    moved_arr = np.array(moved_flags)
    
    n_tot = len(r_sels_arr)
    n_moved = int(moved_arr.sum())
    
    if n_moved > 0:
        moved_drs = drs_arr[moved_arr]
        moved_outward_pct = float((moved_drs > 0).mean() * 100)
        mean_dr_moved = float(moved_drs.mean())
        median_dr_moved = float(np.median(moved_drs))
        mean_disp_moved = float(disps_arr[moved_arr].mean())
        max_dr = float(moved_drs.max())
        min_dr = float(moved_drs.min())
    else:
        moved_outward_pct = np.nan
        mean_dr_moved = 0.0
        median_dr_moved = 0.0
        mean_disp_moved = 0.0
        max_dr = 0.0
        min_dr = 0.0

    run_stats.append({
        'method': method,
        'rep': rep,
        'mode': mode,
        'n_points': n_tot,
        'n_moved': n_moved,
        'move_rate_pct': n_moved / n_tot * 100,
        'outward_among_moved_pct': moved_outward_pct,
        'mean_r_ref': float(r_refs_arr.mean()),
        'mean_r_sel': float(r_sels_arr.mean()),
        'p95_r_sel': float(np.percentile(r_sels_arr, 95)),
        'max_r_sel': float(r_sels_arr.max()),
        'pct_r_gt_3_5': float((r_sels_arr > 3.5).mean() * 100),
        'pct_r_gt_4_0': float((r_sels_arr > 4.0).mean() * 100),
        'pct_r_gt_4_5': float((r_sels_arr > 4.5).mean() * 100),
        'pct_r_gt_5_0': float((r_sels_arr > 5.0).mean() * 100),
        'mean_dr_all': float(drs_arr.mean()),
        'mean_dr_moved': mean_dr_moved,
        'median_dr_moved': median_dr_moved,
        'max_dr': max_dr,
        'mean_disp_moved': mean_disp_moved,
        'mean_log_pdf_drop': float(np.mean(density_ratios)),
    })

df = pd.DataFrame(run_stats)
print(f"Done in {time.time() - t0:.2f}s. Total runs: {len(df)}")

pd.set_option('display.max_columns', 25)
pd.set_option('display.width', 180)

agg = df.groupby(['method', 'mode']).agg(
    n_runs=('rep', 'count'),
    move_pct=('move_rate_pct', 'mean'),
    outward_pct=('outward_among_moved_pct', 'mean'),
    mean_r_ref=('mean_r_ref', 'mean'),
    mean_r_sel=('mean_r_sel', 'mean'),
    p95_r_sel=('p95_r_sel', 'mean'),
    max_r=('max_r_sel', 'max'),
    gt_4_0_pct=('pct_r_gt_4_0', 'mean'),
    gt_4_5_pct=('pct_r_gt_4_5', 'mean'),
    gt_5_0_pct=('pct_r_gt_5_0', 'mean'),
    mean_dr_mv=('mean_dr_moved', 'mean'),
    max_dr=('max_dr', 'max'),
    mean_disp=('mean_disp_moved', 'mean'),
    log_pdf_drop=('mean_log_pdf_drop', 'mean'),
)
print(agg.round(3).to_string())
