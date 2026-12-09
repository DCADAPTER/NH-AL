import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from test_collapse_analysis import df_runs

out_dir = Path("artifacts/analyze/collapse")

term_df = pd.read_csv("artifacts/analyze/all_in_one/terminal_metrics.csv")
term_pf = term_df[term_df['metric'] == 'pf_log10_ratio'][['experiment', 'mode', 'repetition', 'n_true_calls', 'error']].rename(
    columns={'error': 'log10_pf_ratio', 'n_true_calls': 'terminal_calls'}
)
term_mis = term_df[term_df['metric'] == 'region_error_relative_to_failure'][['experiment', 'mode', 'repetition', 'error']].rename(
    columns={'error': 'misclassification_pp'}
)
term_joined = term_pf.merge(term_mis, on=['experiment', 'mode', 'repetition'])

# df_runs rep is 'rep_001', match exactly
df_runs['repetition'] = df_runs['rep']
df_runs['experiment'] = df_runs['method']

merged = df_runs.merge(term_joined, on=['experiment', 'mode', 'repetition'], how='inner')
print(f"Merged {len(merged)} terminal runs with collapse data.")
merged['abs_log10_pf_ratio'] = merged['log10_pf_ratio'].abs()

c2_nh = merged[(merged['experiment'] == 'AK-MCS-C2') & (merged['mode'] == 'nh')]
print("AK-MCS-C2 NH correlation with terminal calls:")
print(f"Correlation(collapsed_calls, terminal_calls): {c2_nh['collapsed_calls'].corr(c2_nh['terminal_calls']):.3f}")
print(f"Correlation(collapsed_calls, abs_log10_pf_ratio): {c2_nh['collapsed_calls'].corr(c2_nh['abs_log10_pf_ratio']):.3f}")
print(f"Mean terminal calls: {c2_nh['terminal_calls'].mean():.1f}, mean collapsed calls: {c2_nh['collapsed_calls'].mean():.1f}")

# Plot Figure 4
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)

# Scatter of collapsed calls vs total calls for AK-MCS-C2 & EFF
for exp, col in [('AK-MCS-C2', '#2563eb'), ('AK-MCS-EFF', '#df7623'), ('AK-MCS-U', '#b88a13')]:
    sub = merged[(merged['experiment'] == exp) & (merged['mode'] == 'nh')]
    ax1.scatter(sub['collapsed_calls'], sub['terminal_calls'], label=f"{exp} (NH)", color=col, alpha=0.6, s=40)

ax1.set_xlabel('Wasted Calls in Hyperparameter Collapse')
ax1.set_ylabel('Total Final True-g Calls to Convergence')
ax1.set_title('(a) Total Computational Budget Inflation by Collapse', fontsize=13, weight='bold')
ax1.legend(loc='lower right', framealpha=0.9)
ax1.grid(True, alpha=0.25)

# Boxplot comparing final calls for collapsed vs non-collapsed runs in C2
c2_all = merged[merged['experiment'] == 'AK-MCS-C2'].copy()

data_to_plot = [
    c2_all[(c2_all['mode'] == 'reference') & (~c2_all['has_collapsed'])]['terminal_calls'],
    c2_all[(c2_all['mode'] == 'reference') & (c2_all['has_collapsed'])]['terminal_calls'],
    c2_all[(c2_all['mode'] == 'nh') & (~c2_all['has_collapsed'])]['terminal_calls'],
    c2_all[(c2_all['mode'] == 'nh') & (c2_all['has_collapsed'])]['terminal_calls'],
]
labels = ['Ref (Clean)', 'Ref (Collapsed)', 'NH (Clean)', 'NH (Collapsed)']
bp = ax2.boxplot(data_to_plot, tick_labels=labels, patch_artist=True)
colors_box = ['#94a3b8', '#64748b', '#93c5fd', '#2563eb']
for patch, color in zip(bp['boxes'], colors_box):
    patch.set_facecolor(color)
    patch.set_alpha(0.8)

ax2.set_ylabel('Final True-g Calls')
ax2.set_title('(b) Call Penalty of Collapse in AK-MCS-C2', fontsize=13, weight='bold')
ax2.grid(True, alpha=0.25, axis='y')

fig.suptitle('Impact of Hyperparameter Collapse on Computational Budget and Sampling Overhead', fontsize=15, weight='bold')
fig.savefig(out_dir / "fig4_impact_on_budget.png", dpi=150)
plt.close(fig)
print("Saved fig4_impact_on_budget.png successfully!")
