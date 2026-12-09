from pathlib import Path
import json
import glob
import time
import numpy as np
import pandas as pd

t0 = time.time()
print("Scanning runs for hyperparameter collapse...")

THETA_MIN_THRESHOLD = 0.0011
SIGMA2_MAX_THRESHOLD = 1e4
BETA_MAX_THRESHOLD = 100.0

records_per_iter = []
records_per_run = []

eval_files = glob.glob('runs/**/evaluation.jsonl', recursive=True)
print(f"Found {len(eval_files)} evaluation files.")

for fpath in eval_files:
    parts = Path(fpath).parts
    # Expected structure: runs / <method> / <rep> / <mode> / evaluation.jsonl
    if len(parts) < 5:
        continue
    method = parts[1]
    rep = parts[2]
    mode = parts[3]
    
    iters = []
    thetas = []
    sigma2s = []
    betas = []
    collapsed_flags = []
    n_true_calls_list = []
    
    with open(fpath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            iteration = rec.get('iteration', 0)
            n_calls = rec.get('n_true_calls', 0)
            tlog = rec.get('training_log', {})
            
            # Check model type
            is_kriging = 'theta' in tlog and 'process_variance' in tlog
            is_svr = 'loss' in tlog
            
            theta = tlog.get('theta')
            sigma2 = tlog.get('process_variance')
            beta = tlog.get('beta')
            opt_success = tlog.get('optimizer_success', True)
            
            is_collapsed = False
            min_th = None
            if theta is not None and len(theta) > 0:
                min_th = min(theta)
                if min_th <= THETA_MIN_THRESHOLD:
                    is_collapsed = True
            
            if sigma2 is not None:
                if sigma2 >= SIGMA2_MAX_THRESHOLD:
                    is_collapsed = True
                    
            if beta is not None:
                if abs(beta) >= BETA_MAX_THRESHOLD:
                    is_collapsed = True
                    
            if is_svr and not opt_success:
                is_collapsed = True
                
            iters.append(iteration)
            n_true_calls_list.append(n_calls)
            thetas.append(min_th)
            sigma2s.append(sigma2)
            betas.append(beta)
            collapsed_flags.append(is_collapsed)
            
            records_per_iter.append({
                'method': method,
                'rep': rep,
                'mode': mode,
                'iteration': iteration,
                'n_true_calls': n_calls,
                'min_theta': min_th,
                'sigma2': sigma2,
                'beta': beta,
                'is_collapsed': is_collapsed,
            })
            
    # Per run statistics
    total_calls = n_true_calls_list[-1] if n_true_calls_list else 0
    total_collapsed = sum(collapsed_flags)
    has_collapsed = total_collapsed > 0
    
    # Calculate streak (max consecutive collapsed)
    max_streak = 0
    cur_streak = 0
    episodes = 0
    in_collapse = False
    first_collapse = None
    for i, flag in enumerate(collapsed_flags):
        if flag:
            cur_streak += 1
            if cur_streak > max_streak:
                max_streak = cur_streak
            if not in_collapse:
                episodes += 1
                in_collapse = True
                if first_collapse is None:
                    first_collapse = n_true_calls_list[i]
        else:
            in_collapse = False
            cur_streak = 0
            
    valid_thetas = [t for t in thetas if t is not None]
    valid_sigma2s = [s for s in sigma2s if s is not None]
    valid_betas = [abs(b) for b in betas if b is not None]
    
    records_per_run.append({
        'method': method,
        'rep': rep,
        'mode': mode,
        'total_calls': total_calls,
        'has_collapsed': has_collapsed,
        'episodes': episodes,
        'collapsed_calls': total_collapsed,
        'max_streak': max_streak,
        'first_collapse_call': first_collapse,
        'min_theta': min(valid_thetas) if valid_thetas else None,
        'max_sigma2': max(valid_sigma2s) if valid_sigma2s else None,
        'max_abs_beta': max(valid_betas) if valid_betas else None,
    })

df_runs = pd.DataFrame(records_per_run)
print(f"Extraction done in {time.time() - t0:.2f}s.")
print(f"Total runs analyzed: {len(df_runs)}")
print("\nSummary by Method and Mode:")
grouped = df_runs.groupby(['method', 'mode']).agg(
    n_runs=('rep', 'count'),
    collapse_rate=('has_collapsed', lambda x: f"{x.mean()*100:.1f}%"),
    mean_collapsed_calls=('collapsed_calls', 'mean'),
    max_collapsed_calls=('collapsed_calls', 'max'),
    mean_max_streak=('max_streak', 'mean'),
    max_streak=('max_streak', 'max'),
    max_sigma2=('max_sigma2', 'max'),
)
print(grouped.to_string())
