import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

out_dir = Path("artifacts/analyze/collapse")

calls_data = []
with open("runs/AK-MCS-C2/rep_001/nh/g_calls.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        calls_data.append(json.loads(line))

df_calls = pd.DataFrame(calls_data)
df_calls['x1'] = df_calls['x'].apply(lambda x: x[0])
df_calls['x2'] = df_calls['x'].apply(lambda x: x[1])
df_calls['radius'] = np.sqrt(df_calls['x1']**2 + df_calls['x2']**2)
df_calls['is_collapse'] = df_calls['cumulative_calls'].between(151, 177)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={'width_ratios': [1.2, 1]}, constrained_layout=True)

# Generate true Rastrigin grid
gx = np.linspace(-4, 4, 300)
gy = np.linspace(-4, 4, 300)
GX, GY = np.meshgrid(gx, gy)
G_true = 10 - (GX**2 + GY**2) + 10 * np.cos(2 * np.pi * GX) + 10 * np.cos(2 * np.pi * GY)

# Plot true boundary
cs = ax1.contour(GX, GY, G_true, levels=[0], colors='#333333', linewidths=1.5)
# Plot macro circle R = sqrt(10)
circle = plt.Circle((0, 0), np.sqrt(10), color='#dc2626', fill=False, ls='--', lw=2.2, label=r'Macro Trend Circle $x_1^2+x_2^2=10$ ($R \approx 3.16$)')
ax1.add_patch(circle)

# Plot normal points before call 151
normal_pts = df_calls[~df_calls['is_collapse'] & (df_calls['cumulative_calls'] <= 200)]
ax1.scatter(normal_pts['x1'], normal_pts['x2'], c='#2563eb', s=20, alpha=0.5, label=r'Normal Calls (Calls $\leq 200$, normal)')

# Plot collapsed points (calls 151-177)
collapse_pts = df_calls[df_calls['is_collapse']]
ax1.scatter(collapse_pts['x1'], collapse_pts['x2'], c='#dc2626', s=80, marker='*', edgecolors='black', lw=0.5, zorder=5, label=f'Collapsed Calls 151–177 (N={len(collapse_pts)})')

ax1.set_xlim(-4, 4)
ax1.set_ylim(-4, 4)
ax1.set_aspect('equal')
ax1.set_xlabel('$x_1$')
ax1.set_ylabel('$x_2$')
ax1.set_title('(a) Spatial Clustering on Macro Circular Ring', fontsize=13, weight='bold')
ax1.legend(loc='upper right', fontsize=9.5, framealpha=0.9)
ax1.grid(True, alpha=0.25)

# Subplot 2: Radial distance distribution
ax2.hist(normal_pts['radius'], bins=25, range=(0, 4.5), density=True, alpha=0.5, color='#2563eb', label=r'Normal Samples (Calls $\leq 200$)')
ax2.hist(collapse_pts['radius'], bins=25, range=(0, 4.5), density=True, alpha=0.7, color='#dc2626', label='Collapsed Samples (Calls 151–177)')
ax2.axvline(np.sqrt(10), color='#dc2626', ls='--', lw=2, label=r'Macro Trend $R = \sqrt{10} \approx 3.162$')
ax2.set_xlabel(r'Radial Distance $R = \sqrt{x_1^2 + x_2^2}$')
ax2.set_ylabel('Probability Density')
ax2.set_title('(b) Radial Distance Collapse Signature', fontsize=13, weight='bold')
ax2.legend(loc='upper left', fontsize=10, framealpha=0.9)
ax2.grid(True, alpha=0.25)

fig.suptitle('Spatial Signature: How Kriging Collapse Trapped NH-AL into a Circular Ring', fontsize=15, weight='bold')
fig.savefig(out_dir / "fig3_spatial_collapse.png", dpi=150)
plt.close(fig)
print("Saved fig3_spatial_collapse.png successfully!")
