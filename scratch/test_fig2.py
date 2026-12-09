import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

out_dir = Path("artifacts/analyze/collapse")

# Load per-run data from test_collapse_analysis
# Let's run a clean computation
from test_collapse_analysis import df_runs

# Map method labels
def method_display(m):
    if m == 'ABSVR-Epsilon': return 'ABSVR-ε'
    if m == 'ABSVR-SSIS-Epsilon': return 'ABSVR-SSIS-ε'
    return m

df_runs_filtered = df_runs[~df_runs['method'].str.contains('Rastrigin100')].copy()
df_runs_filtered['method_clean'] = df_runs_filtered['method'].apply(method_display)

methods_order = ['AK-MCS-C2', 'AK-MCS-EFF', 'AK-MCS-U', 'ABSVR-ε', 'ABSVR-SSIS-ε', 'ABSVR-LS']
df_runs_filtered = df_runs_filtered[df_runs_filtered['method_clean'].isin(methods_order)]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)

# Prepare aggregate data
agg_calls = df_runs_filtered.groupby(['method_clean', 'mode'])['collapsed_calls'].agg(['mean', 'sem']).unstack('mode')
agg_rate = df_runs_filtered.groupby(['method_clean', 'mode'])['has_collapsed'].agg(['mean']).unstack('mode') * 100

agg_calls = agg_calls.reindex(methods_order)
agg_rate = agg_rate.reindex(methods_order)

x = np.arange(len(methods_order))
width = 0.35

# Panel 1: Wasted Calls
ref_mean = agg_calls['mean']['reference'].fillna(0)
ref_err = agg_calls['sem']['reference'].fillna(0)
nh_mean = agg_calls['mean']['nh'].fillna(0)
nh_err = agg_calls['sem']['nh'].fillna(0)

bars1 = ax1.bar(x - width/2, ref_mean, width, yerr=ref_err, capsize=4, label='Reference (Standard AL)', color='#64748b', alpha=0.85, edgecolor='black', lw=0.5)
bars2 = ax1.bar(x + width/2, nh_mean, width, yerr=nh_err, capsize=4, label='NH (Neighborhood AL)', color='#2563eb', alpha=0.85, edgecolor='black', lw=0.5)

ax1.set_xticks(x)
ax1.set_xticklabels(methods_order, rotation=15, weight='semibold')
ax1.set_ylabel('Mean Wasted True-g Calls in Collapse')
ax1.set_title('(a) Wasted Active Learning Calls by Method and Mode', fontsize=13, weight='bold')
ax1.legend(loc='upper right', framealpha=0.9)
ax1.grid(True, alpha=0.25, axis='y')

# Annotate values
for bar in bars1:
    h = bar.get_height()
    if h > 0:
        ax1.annotate(f'{h:.1f}', (bar.get_x() + bar.get_width()/2, h),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)
for bar in bars2:
    h = bar.get_height()
    if h > 0:
        ax1.annotate(f'{h:.1f}', (bar.get_x() + bar.get_width()/2, h),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, weight='bold', color='#1d4ed8')

# Panel 2: Incident Rate
ref_rate = agg_rate['mean']['reference'].fillna(0)
nh_rate = agg_rate['mean']['nh'].fillna(0)

bars3 = ax2.bar(x - width/2, ref_rate, width, label='Reference (Standard AL)', color='#64748b', alpha=0.85, edgecolor='black', lw=0.5)
bars4 = ax2.bar(x + width/2, nh_rate, width, label='NH (Neighborhood AL)', color='#dc2626', alpha=0.85, edgecolor='black', lw=0.5)

ax2.set_xticks(x)
ax2.set_xticklabels(methods_order, rotation=15, weight='semibold')
ax2.set_ylabel('Collapse Incident Rate (%)')
ax2.set_ylim(0, 115)
ax2.set_title('(b) Collapse Incident Rate across Repetitions', fontsize=13, weight='bold')
ax2.legend(loc='lower right', framealpha=0.9)
ax2.grid(True, alpha=0.25, axis='y')

for bar in bars3:
    h = bar.get_height()
    if h > 0:
        ax2.annotate(f'{h:.0f}%', (bar.get_x() + bar.get_width()/2, h),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)
for bar in bars4:
    h = bar.get_height()
    if h > 0:
        ax2.annotate(f'{h:.0f}%', (bar.get_x() + bar.get_width()/2, h),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, weight='bold', color='#b91c1c')

fig.suptitle('Empirical Quantification of Numerical Explosion: Reference vs NH Comparison', fontsize=15, weight='bold')
fig.savefig(out_dir / "fig2_method_comparison.png", dpi=150)
plt.close(fig)
print("Saved fig2_method_comparison.png successfully!")
