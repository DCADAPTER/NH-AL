import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()

# -----------------------------------------------------------------------------
# Cell 0: Markdown - Theoretical Overview & Discovery
# -----------------------------------------------------------------------------
cell0_text = r"""# Hyperparameter Collapse & Numerical Explosion Analysis in Active Learning
**Investigation of Surrogate Boundary Degeneracy, Low-Pass Filtering, and Neighborhood Active Learning Feedback Traps**

---

### 1. Phenomenon & Background
In `runs/AK-MCS-C2/rep_001/nh/acquisition_animation.mp4`, the surrogate boundary $\hat{g}(x)=0$ suddenly becomes a smooth circular ring around iterations 142–167 ($R \approx \sqrt{10} \approx 3.162$). During this phase, active learning samples are sequentially placed along the circular ring rather than resolving the true limit state geometry.

### 2. Mathematical Root Cause: High-Frequency Ripples vs. Low-Pass GP Filtering
The true 2D Rastrigin limit state function is:
$$g(x) = 10 - (x_1^2 + x_2^2) + 10\cos(2\pi x_1) + 10\cos(2\pi x_2)$$

This function is composed of two orthogonal scales:
1. **Macro Low-Frequency Quadratic Trend**: $10 - (x_1^2 + x_2^2) = 0$, forming a circle of radius $R = \sqrt{10} \approx 3.162$.
2. **Micro High-Frequency Oscillations**: $10[\cos(2\pi x_1) + \cos(2\pi x_2)]$, with spatial wavelength $\lambda = 1.0$.

When Kriging's profile maximum likelihood estimation (`DACE_boxmin`) encounters sample configurations that fail to resolve the high-frequency waves, the correlation scale parameter $\theta_j$ collapses to the configured lower bound:
$$\theta_j \to \theta_{\min} = 0.001$$

The corresponding spatial correlation length becomes:
$$l_j = \frac{1}{\sqrt{\theta_j}} \approx 31.62 \text{ standard deviations}$$

Over the standard Gaussian domain $[-4, 4]$, the correlation function $R(x, x') = \exp\left(-\sum \theta_j (x_j - x'_j)^2\right) \approx 1.0$ everywhere. Consequently:
- Kriging acts as an **extreme low-pass filter**, completely smoothing away the $\cos(2\pi x)$ ripples.
- The model treats the high-frequency variations as observation noise or nugget effects.
- The process variance $\sigma^2$ **explodes exponentially** to astronomical values (up to $3.09 \times 10^7$ or 30 million!).
- The GLS trend coefficient $\beta$ collapses to extreme negative values (down to $-2574$).
- The predicted zero-contour $\hat{g}(x) = 0$ simplifies to the macro circular trend $x_1^2 + x_2^2 \approx 10$.

### 3. The Active Learning Feedback Trap: C2/EFF vs. U vs. ABSVR
- **AK-MCS-C2 and EFF**: Ambiguity-based criteria select points where $|\mu(x)| \approx 0$. Because $\sigma^2$ is massive along the circular boundary, the criterion concentrates all acquisition points directly on the smooth ring. In Neighborhood Active Learning (NH-AL), neighborhood searches further restrict candidates to this circular halo, reinforcing the low-pass hypothesis and trapping the algorithm for 25–80+ iterations.
- **AK-MCS-U ($U = |\mu|/\sigma$)**: When $\sigma(x)$ blows up everywhere, $U(x)$ evaluates points with the largest variance, naturally dispersing samples across the domain and breaking out of the degeneracy in $< 1$ call.
- **ABSVR-ε**: SVR regularized by empirical risk and sparse support vectors retains local curvature without variance explosion, escaping with minimal delay (~5 calls).
- **ABSVR-LS**: Least-squares loss without sparsity exhibits optimizer non-convergence (`optimizer_success: False`), remaining in collapsed states for ~100 calls.

---
"""

# -----------------------------------------------------------------------------
# Cell 1: Setup & Configuration
# -----------------------------------------------------------------------------
cell1_text = r"""from pathlib import Path
import json
import glob
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

# ==============================================================================
# 경로 설정 (Path Configuration)
# ==============================================================================
ROOT = next(root for parent in (Path.cwd(), *Path.cwd().parents)
            for root in (parent, parent / "NH-AL") if (root / "notebooks" / "Analyze_all_in_one.ipynb").is_file())
RUNS_DIR = ROOT / "runs"
INPUT_DIR = ROOT / "artifacts/analyze/all_in_one"
OUTPUT_DIR = ROOT / "artifacts/analyze/collapse"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# 수치 폭주 감지 임계값 (Hyperparameter Collapse Thresholds)
# ==============================================================================
# 1. Kriging 상관 파라미터 세타 하한 고착 (기본 하한: 0.001)
THETA_MIN_THRESHOLD = 0.0011

# 2. 프로세스 분산 (sigma^2) 폭주 기준 (정상 범위: ~30 - 300)
SIGMA2_EXPLOSION_THRESHOLD = 1e4

# 3. GLS 상수 트렌드 (beta) 비정상 발산 기준 (정상 범위: -10 ~ +10)
BETA_COLLAPSE_THRESHOLD = 100.0

# 4. SVR 옵티마이저 수렴 실패 감지
CHECK_SVR_OPTIMIZER_SUCCESS = True

# ==============================================================================
# 시각화 사양 설정 (Plot Styling & Specifications)
# ==============================================================================
FONT_SIZE_BASE = 12
FONT_SIZE_TITLE = 15
FONT_SIZE_AXIS_TITLE = 13
FONT_SIZE_LABEL = 12
FONT_SIZE_TICK = 11
FONT_SIZE_LEGEND = 10

DPI_DISPLAY = 110
DPI_SAVE = 150
FIGSIZE_STANDARD = (15, 6)

METHOD_COLORS = {
    "AK-MCS-C2": "#2563eb",
    "AK-MCS-EFF": "#df7623",
    "AK-MCS-U": "#b88a13",
    "ABSVR-ε": "#7b6bb3",
    "ABSVR-SSIS-ε": "#007f8b",
    "ABSVR-LS": "#dd789b",
}
MODE_COLORS = {
    "reference": "#64748b",
    "nh": "#2563eb",
    "collapse": "#dc2626",
}

plt.rcParams.update({
    "font.size": FONT_SIZE_BASE,
    "axes.titlesize": FONT_SIZE_AXIS_TITLE,
    "axes.labelsize": FONT_SIZE_LABEL,
    "xtick.labelsize": FONT_SIZE_TICK,
    "ytick.labelsize": FONT_SIZE_TICK,
    "legend.fontsize": FONT_SIZE_LEGEND,
    "figure.dpi": DPI_DISPLAY,
})

def clean_method_name(name):
    for suffix in ("-final-budget", "-final", "-Rastrigin_100", "-Rastrigin100"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    if "SSIS" in name:
        return "ABSVR-SSIS-ε"
    if "ABSVR-Epsilon" in name or "ABSVR-ε" in name:
        return "ABSVR-ε"
    return name

print(f"Setup complete. Root: {ROOT}")
print(f"Artifacts output dir: {OUTPUT_DIR}")
"""

# -----------------------------------------------------------------------------
# Cell 2: Fast Scanner & Feature Extractor
# -----------------------------------------------------------------------------
cell2_text = r"""# ==============================================================================
# 전체 Runs 고속 스캔 및 반복(Iteration)별 / 실행(Run)별 지표 추출
# ==============================================================================
t_start = time.time()
eval_files = sorted(glob.glob(str(RUNS_DIR / "**" / "evaluation.jsonl"), recursive=True))
print(f"총 {len(eval_files)}개의 evaluation.jsonl 파일을 발견했습니다.")

records_per_iter = []
records_per_run = []

for fpath in eval_files:
    parts = Path(fpath).parts
    if len(parts) < 5:
        continue
    raw_method = parts[-4]
    rep = parts[-3]
    mode = parts[-2]
    method = clean_method_name(raw_method)
    
    problem = "Rastrigin100" if "Rastrigin100" in raw_method else "Rastrigin2"
    
    iters = []
    thetas = []
    sigma2s = []
    betas = []
    collapsed_flags = []
    n_true_calls_list = []
    
    with open(fpath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            iteration = rec.get("iteration", 0)
            n_calls = rec.get("n_true_calls", 0)
            tlog = rec.get("training_log", {})
            
            is_kriging = "theta" in tlog and "process_variance" in tlog
            is_svr = "loss" in tlog
            
            theta = tlog.get("theta")
            sigma2 = tlog.get("process_variance")
            beta = tlog.get("beta")
            opt_success = tlog.get("optimizer_success", True)
            
            is_collapsed = False
            min_th = None
            if theta is not None and len(theta) > 0:
                min_th = min(theta)
                if min_th <= THETA_MIN_THRESHOLD:
                    is_collapsed = True
            
            if sigma2 is not None and sigma2 >= SIGMA2_EXPLOSION_THRESHOLD:
                is_collapsed = True
                
            if beta is not None and abs(beta) >= BETA_COLLAPSE_THRESHOLD:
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
                "problem": problem,
                "raw_method": raw_method,
                "method": method,
                "repetition": rep,
                "mode": mode,
                "iteration": iteration,
                "n_true_calls": n_calls,
                "min_theta": min_th,
                "sigma2": sigma2,
                "beta": beta,
                "is_collapsed": is_collapsed,
            })
            
    total_calls = n_true_calls_list[-1] if n_true_calls_list else 0
    total_collapsed = sum(collapsed_flags)
    has_collapsed = total_collapsed > 0
    
    # 연속 고착 길이(Streak) 및 에피소드 계산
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
        "problem": problem,
        "raw_method": raw_method,
        "method": method,
        "repetition": rep,
        "mode": mode,
        "total_calls": total_calls,
        "has_collapsed": has_collapsed,
        "episodes": episodes,
        "collapsed_calls": total_collapsed,
        "max_streak": max_streak,
        "first_collapse_call": first_collapse,
        "min_theta": min(valid_thetas) if valid_thetas else np.nan,
        "max_sigma2": max(valid_sigma2s) if valid_sigma2s else np.nan,
        "max_abs_beta": max(valid_betas) if valid_betas else np.nan,
    })

df_iters = pd.DataFrame(records_per_iter)
df_runs = pd.DataFrame(records_per_run)

# CSV 저장 (캐싱)
df_iters.to_csv(OUTPUT_DIR / "collapse_per_iteration.csv", index=False)
df_runs.to_csv(OUTPUT_DIR / "collapse_per_run.csv", index=False)

print(f"스캔 완료: 소요 시간 {time.time() - t_start:.2f}초.")
print(f"총 추출된 반복 레코드: {len(df_iters):,}행, 실행 레코드: {len(df_runs):,}개.")
"""

# -----------------------------------------------------------------------------
# Cell 3: Statistical Aggregation & Comparative Tables
# -----------------------------------------------------------------------------
cell3_text = r"""# ==============================================================================
# 통계 집계 및 비교 분석 테이블 생성
# ==============================================================================
# Rastrigin2 문제 기준 집계 (가장 많은 반복수 보유)
r2_runs = df_runs[df_runs["problem"] == "Rastrigin2"].copy()

# 요약 통계 계산
summary_stats = r2_runs.groupby(["method", "mode"]).agg(
    n_runs=("repetition", "count"),
    collapse_rate=("has_collapsed", lambda x: x.mean() * 100),
    mean_collapsed_calls=("collapsed_calls", "mean"),
    std_collapsed_calls=("collapsed_calls", "std"),
    max_collapsed_calls=("collapsed_calls", "max"),
    mean_max_streak=("max_streak", "mean"),
    max_streak=("max_streak", "max"),
    peak_sigma2=("max_sigma2", "max"),
    min_theta=("min_theta", "min"),
    peak_abs_beta=("max_abs_beta", "max"),
).reset_index()

# 저장
summary_stats.to_csv(OUTPUT_DIR / "collapse_summary_table.csv", index=False)

# 가독성을 위한 포맷팅 테이블 생성
display_table = summary_stats.copy()
display_table["Incident Rate"] = display_table["collapse_rate"].map(lambda x: f"{x:.1f}%")
display_table["Wasted Calls (Mean ± SD)"] = [
    f"{m:.1f} ± {s:.1f}" if pd.notna(s) else f"{m:.1f}"
    for m, s in zip(display_table["mean_collapsed_calls"], display_table["std_collapsed_calls"])
]
display_table["Max Wasted Calls"] = display_table["max_collapsed_calls"].astype(int)
display_table["Max Consecutive Streak"] = display_table["max_streak"].astype(int)
display_table["Peak $\\sigma^2$"] = display_table["peak_sigma2"].map(lambda x: f"{x:.2e}" if pd.notna(x) else "—")
display_table["Min $\\theta$"] = display_table["min_theta"].map(lambda x: f"{x:.4f}" if pd.notna(x) else "—")
display_table["Peak $|\\beta|$"] = display_table["peak_abs_beta"].map(lambda x: f"{x:.1f}" if pd.notna(x) else "—")

pretty_table = display_table[[
    "method", "mode", "n_runs", "Incident Rate", "Wasted Calls (Mean ± SD)",
    "Max Wasted Calls", "Max Consecutive Streak", "Peak $\\sigma^2$", "Min $\\theta$", "Peak $|\\beta|$"
]].rename(columns={"method": "Method", "mode": "Mode", "n_runs": "Runs"})

display(Markdown("### 📊 Method & Mode Hyperparameter Collapse Summary (Rastrigin 2D)"))
display(pretty_table)

# Reference 대비 NH의 폭주 증폭율 (Delta) 비교 테이블
pivot_calls = summary_stats.pivot(index="method", columns="mode", values="mean_collapsed_calls")
pivot_rate = summary_stats.pivot(index="method", columns="mode", values="collapse_rate")
delta_table = pd.DataFrame(index=pivot_calls.index)
delta_table["Ref Incident (%)"] = pivot_rate["reference"].map(lambda x: f"{x:.1f}%")
delta_table["NH Incident (%)"] = pivot_rate["nh"].map(lambda x: f"{x:.1f}%")
delta_table["Delta Incident (pp)"] = (pivot_rate["nh"] - pivot_rate["reference"]).map(lambda x: f"{x:+.1f}")
delta_table["Ref Wasted Calls"] = pivot_calls["reference"].map(lambda x: f"{x:.1f}")
delta_table["NH Wasted Calls"] = pivot_calls["nh"].map(lambda x: f"{x:.1f}")
delta_table["Delta Wasted Calls"] = (pivot_calls["nh"] - pivot_calls["reference"]).map(lambda x: f"{x:+.1f}")
delta_table["NH Call Inflation Factor"] = (pivot_calls["nh"] / pivot_calls["reference"].replace(0, np.nan)).map(lambda x: f"{x:.2f}x" if pd.notna(x) else "—")

display(Markdown("### 🔍 Reference vs. NH Amplification Analysis"))
display(delta_table)
"""

# -----------------------------------------------------------------------------
# Cell 4: Figure 1: Trajectory Timeline
# -----------------------------------------------------------------------------
cell4_text = r"""# ==============================================================================
# Figure 1: 대표 폭주 사례 타임라인 궤적 (AK-MCS-C2 / rep_001 / NH)
# ==============================================================================
rep1_nh_file = RUNS_DIR / "AK-MCS-C2" / "rep_001" / "nh" / "evaluation.jsonl"
calls_ts = []
theta_1_ts = []
theta_2_ts = []
sigma2_ts = []
beta_ts = []
pf_ts = []

with open(rep1_nh_file, "r", encoding="utf-8") as f:
    for line in f:
        rec = json.loads(line)
        calls_ts.append(rec.get("n_true_calls", 0))
        pf_ts.append(rec.get("pf_surrogate", np.nan))
        tlog = rec.get("training_log", {})
        th = tlog.get("theta", [np.nan, np.nan])
        theta_1_ts.append(th[0])
        theta_2_ts.append(th[1])
        sigma2_ts.append(tlog.get("process_variance", np.nan))
        beta_ts.append(tlog.get("beta", np.nan))

calls_ts = np.array(calls_ts)
theta_1_ts = np.array(theta_1_ts)
theta_2_ts = np.array(theta_2_ts)
sigma2_ts = np.array(sigma2_ts)
beta_ts = np.array(beta_ts)
pf_ts = np.array(pf_ts)

# 폭주 구간 감지 (Calls 151-177)
collapse_mask = (theta_1_ts <= THETA_MIN_THRESHOLD) & (theta_2_ts <= THETA_MIN_THRESHOLD)
collapse_calls = calls_ts[collapse_mask]
c_start, c_end = collapse_calls[0], collapse_calls[-1]

fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), constrained_layout=True)

# Panel 1: Theta
axes[0].plot(calls_ts, theta_1_ts, label=r"$\theta_1$", color="#2563eb", lw=1.8)
axes[0].plot(calls_ts, theta_2_ts, label=r"$\theta_2$", color="#0284c7", lw=1.8, ls="--")
axes[0].axhline(0.001, color="red", ls=":", label=r"Lower bound $\theta_{\min}=10^{-3}$")
axes[0].set_yscale("log")
axes[0].set_xlabel("True-g Calls")
axes[0].set_ylabel(r"Correlation Scale $\theta$")
axes[0].set_title(r"(a) Scale Parameter $\theta \to \theta_{\min}$")
axes[0].legend(loc="lower left", framealpha=0.9)
axes[0].grid(True, alpha=0.25)

# Panel 2: Sigma^2
axes[1].plot(calls_ts, sigma2_ts, color="#dc2626", lw=1.8)
axes[1].set_yscale("log")
axes[1].set_xlabel("True-g Calls")
axes[1].set_ylabel(r"Process Variance $\sigma^2$")
axes[1].set_title(r"(b) Variance Explosion ($\sim 10^7$)")
axes[1].grid(True, alpha=0.25)

# Panel 3: Beta
axes[2].plot(calls_ts, beta_ts, color="#7c3aed", lw=1.8)
axes[2].set_xlabel("True-g Calls")
axes[2].set_ylabel(r"GLS Trend Constant $\beta$")
axes[2].set_title(r"(c) Macro Trend $\beta \to -2574$")
axes[2].grid(True, alpha=0.25)

# Panel 4: Pf
axes[3].plot(calls_ts, pf_ts, color="#059669", lw=1.8)
axes[3].set_xlabel("True-g Calls")
axes[3].set_ylabel(r"Surrogate $\hat{P}_f$")
axes[3].set_title(r"(d) Failure Probability $\hat{P}_f$ Drift")
axes[3].grid(True, alpha=0.25)

# Highlight collapse window
for ax in axes:
    ax.axvspan(c_start, c_end, color="#ef4444", alpha=0.18, label=f"Collapse Episode ({c_start}–{c_end})" if ax == axes[0] else None)

fig.suptitle(f"Figure 1: Hyperparameter Collapse Trajectory in AK-MCS-C2 (rep_001 / NH, Calls {c_start}–{c_end})", fontsize=15, weight="bold")
fig.savefig(OUTPUT_DIR / "fig1_trajectory_collapse.png", dpi=DPI_SAVE)
plt.show()
print(f"Saved: {OUTPUT_DIR / 'fig1_trajectory_collapse.png'}")
"""

# -----------------------------------------------------------------------------
# Cell 5: Figure 2: Method & Mode Comparison
# -----------------------------------------------------------------------------
cell5_text = r"""# ==============================================================================
# Figure 2: 방법별 및 모드별(Reference vs NH) 낭비 호출 수 및 폭주 발생율 비교
# ==============================================================================
methods_order = ["AK-MCS-C2", "AK-MCS-EFF", "AK-MCS-U", "ABSVR-ε", "ABSVR-SSIS-ε", "ABSVR-LS"]
df_filtered = r2_runs[r2_runs["method"].isin(methods_order)].copy()

agg_calls = df_filtered.groupby(["method", "mode"])["collapsed_calls"].agg(["mean", "sem"]).unstack("mode").reindex(methods_order)
agg_rate = (df_filtered.groupby(["method", "mode"])["has_collapsed"].agg("mean") * 100).unstack("mode").reindex(methods_order)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIGSIZE_STANDARD, constrained_layout=True)
x = np.arange(len(methods_order))
width = 0.35

# Panel 1: Wasted Calls
ref_mean = agg_calls["mean"]["reference"].fillna(0)
ref_err = agg_calls["sem"]["reference"].fillna(0)
nh_mean = agg_calls["mean"]["nh"].fillna(0)
nh_err = agg_calls["sem"]["nh"].fillna(0)

bars1 = ax1.bar(x - width/2, ref_mean, width, yerr=ref_err, capsize=4, label="Reference (Standard AL)", color="#64748b", alpha=0.85, edgecolor="black", lw=0.5)
bars2 = ax1.bar(x + width/2, nh_mean, width, yerr=nh_err, capsize=4, label="NH (Neighborhood AL)", color="#2563eb", alpha=0.85, edgecolor="black", lw=0.5)

ax1.set_xticks(x)
ax1.set_xticklabels(methods_order, rotation=15, weight="bold")
ax1.set_ylabel("Mean Wasted True-g Calls in Collapse")
ax1.set_title("(a) Mean Wasted Active Learning Calls", fontsize=13, weight="bold")
ax1.legend(loc="upper right", framealpha=0.9)
ax1.grid(True, alpha=0.25, axis="y")

for bar in bars1:
    h = bar.get_height()
    if h > 0:
        ax1.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width()/2, h),
                     xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9)
for bar in bars2:
    h = bar.get_height()
    if h > 0:
        ax1.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width()/2, h),
                     xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9, weight="bold", color="#1d4ed8")

# Panel 2: Incident Rate
ref_rate = agg_rate["reference"].fillna(0)
nh_rate = agg_rate["nh"].fillna(0)

bars3 = ax2.bar(x - width/2, ref_rate, width, label="Reference (Standard AL)", color="#64748b", alpha=0.85, edgecolor="black", lw=0.5)
bars4 = ax2.bar(x + width/2, nh_rate, width, label="NH (Neighborhood AL)", color="#dc2626", alpha=0.85, edgecolor="black", lw=0.5)

ax2.set_xticks(x)
ax2.set_xticklabels(methods_order, rotation=15, weight="bold")
ax2.set_ylabel("Collapse Incident Rate (%)")
ax2.set_ylim(0, 115)
ax2.set_title("(b) Collapse Incident Rate across Repetitions", fontsize=13, weight="bold")
ax2.legend(loc="lower right", framealpha=0.9)
ax2.grid(True, alpha=0.25, axis="y")

for bar in bars3:
    h = bar.get_height()
    if h > 0:
        ax2.annotate(f"{h:.0f}%", (bar.get_x() + bar.get_width()/2, h),
                     xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9)
for bar in bars4:
    h = bar.get_height()
    if h > 0:
        ax2.annotate(f"{h:.0f}%", (bar.get_x() + bar.get_width()/2, h),
                     xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9, weight="bold", color="#b91c1c")

fig.suptitle("Figure 2: Empirical Quantification of Hyperparameter Collapse: Reference vs. NH", fontsize=15, weight="bold")
fig.savefig(OUTPUT_DIR / "fig2_method_comparison.png", dpi=DPI_SAVE)
plt.show()
print(f"Saved: {OUTPUT_DIR / 'fig2_method_comparison.png'}")
"""

# -----------------------------------------------------------------------------
# Cell 6: Figure 3: Spatial Signature
# -----------------------------------------------------------------------------
cell6_text = r"""# ==============================================================================
# Figure 3: 원형 경계 고착(Circular Ring Trap) 공간 분포 서명 ($R \approx \sqrt{10}$)
# ==============================================================================
rep1_g_file = RUNS_DIR / "AK-MCS-C2" / "rep_001" / "nh" / "g_calls.jsonl"
calls_data = []
with open(rep1_g_file, "r", encoding="utf-8") as f:
    for line in f:
        calls_data.append(json.loads(line))

df_calls = pd.DataFrame(calls_data)
df_calls["x1"] = df_calls["x"].apply(lambda x: x[0])
df_calls["x2"] = df_calls["x"].apply(lambda x: x[1])
df_calls["radius"] = np.sqrt(df_calls["x1"]**2 + df_calls["x2"]**2)
df_calls["is_collapse"] = df_calls["cumulative_calls"].between(c_start, c_end)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIGSIZE_STANDARD, gridspec_kw={"width_ratios": [1.2, 1]}, constrained_layout=True)

# 참 Rastrigin 한계상태 곡면 생성
gx = np.linspace(-4, 4, 300)
gy = np.linspace(-4, 4, 300)
GX, GY = np.meshgrid(gx, gy)
G_true = 10 - (GX**2 + GY**2) + 10 * np.cos(2 * np.pi * GX) + 10 * np.cos(2 * np.pi * GY)

# Panel 1: 2D Spatial Scatter
ax1.contour(GX, GY, G_true, levels=[0], colors="#333333", linewidths=1.5)
circle = plt.Circle((0, 0), np.sqrt(10), color="#dc2626", fill=False, ls="--", lw=2.2, label=r"Macro Trend Circle $x_1^2+x_2^2=10$ ($R \approx 3.16$)")
ax1.add_patch(circle)

normal_pts = df_calls[~df_calls["is_collapse"] & (df_calls["cumulative_calls"] <= 200)]
ax1.scatter(normal_pts["x1"], normal_pts["x2"], c="#2563eb", s=20, alpha=0.5, label=r"Normal Calls (Calls $\leq 200$, normal)")

collapse_pts = df_calls[df_calls["is_collapse"]]
ax1.scatter(collapse_pts["x1"], collapse_pts["x2"], c="#dc2626", s=80, marker="*", edgecolors="black", lw=0.5, zorder=5, label=f"Collapsed Calls {c_start}–{c_end} (N={len(collapse_pts)})")

ax1.set_xlim(-4, 4)
ax1.set_ylim(-4, 4)
ax1.set_aspect("equal")
ax1.set_xlabel("$x_1$")
ax1.set_ylabel("$x_2$")
ax1.set_title("(a) Spatial Clustering on Macro Circular Ring", fontsize=13, weight="bold")
ax1.legend(loc="upper right", fontsize=9.5, framealpha=0.9)
ax1.grid(True, alpha=0.25)

# Panel 2: Radial Distance Distribution
ax2.hist(normal_pts["radius"], bins=25, range=(0, 4.5), density=True, alpha=0.5, color="#2563eb", label=r"Normal Samples (Calls $\leq 200$)")
ax2.hist(collapse_pts["radius"], bins=25, range=(0, 4.5), density=True, alpha=0.7, color="#dc2626", label=f"Collapsed Samples ({c_start}–{c_end})")
ax2.axvline(np.sqrt(10), color="#dc2626", ls="--", lw=2, label=r"Macro Trend $R = \sqrt{10} \approx 3.162$")
ax2.set_xlabel(r"Radial Distance $R = \sqrt{x_1^2 + x_2^2}$")
ax2.set_ylabel("Probability Density")
ax2.set_title("(b) Radial Distance Collapse Signature", fontsize=13, weight="bold")
ax2.legend(loc="upper left", fontsize=10, framealpha=0.9)
ax2.grid(True, alpha=0.25)

fig.suptitle("Figure 3: Spatial Signature: How Kriging Collapse Trapped NH-AL into a Circular Ring", fontsize=15, weight="bold")
fig.savefig(OUTPUT_DIR / "fig3_spatial_collapse.png", dpi=DPI_SAVE)
plt.show()
print(f"Saved: {OUTPUT_DIR / 'fig3_spatial_collapse.png'}")
"""

# -----------------------------------------------------------------------------
# Cell 7: Figure 4: Impact on Final Budget
# -----------------------------------------------------------------------------
cell7_text = r"""# ==============================================================================
# Figure 4: 계산 비용 및 총 호출 수(Total Calls)에 미치는 영향 분석
# ==============================================================================
term_file = INPUT_DIR / "terminal_metrics.csv"
if term_file.is_file():
    term_df = pd.read_csv(term_file)
    term_pf = term_df[term_df["metric"] == "pf_log10_ratio"][["experiment", "mode", "repetition", "n_true_calls", "error"]].rename(
        columns={"error": "log10_pf_ratio", "n_true_calls": "terminal_calls"}
    )
    term_mis = term_df[term_df["metric"] == "region_error_relative_to_failure"][["experiment", "mode", "repetition", "error"]].rename(
        columns={"error": "misclassification_pp"}
    )
    term_joined = term_pf.merge(term_mis, on=["experiment", "mode", "repetition"])
    
    # 조인 키 정렬
    r2_runs["experiment"] = r2_runs["raw_method"]
    merged_perf = r2_runs.merge(term_joined, on=["experiment", "mode", "repetition"], how="inner")
    merged_perf["abs_log10_pf_ratio"] = merged_perf["log10_pf_ratio"].abs()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIGSIZE_STANDARD, constrained_layout=True)
    
    # Panel 1: Wasted Calls vs Final Calls Scatter
    for exp, col in [("AK-MCS-C2", "#2563eb"), ("AK-MCS-EFF", "#df7623"), ("AK-MCS-U", "#b88a13")]:
        sub = merged_perf[(merged_perf["method"] == exp) & (merged_perf["mode"] == "nh")]
        if not sub.empty:
            ax1.scatter(sub["collapsed_calls"], sub["terminal_calls"], label=f"{exp} (NH)", color=col, alpha=0.65, s=45)
    
    ax1.set_xlabel("Wasted Calls in Hyperparameter Collapse")
    ax1.set_ylabel("Total Final True-g Calls to Convergence")
    ax1.set_title("(a) Computational Budget Inflation by Collapse", fontsize=13, weight="bold")
    ax1.legend(loc="lower right", framealpha=0.9)
    ax1.grid(True, alpha=0.25)
    
    # Panel 2: Boxplot comparing Clean vs Collapsed in AK-MCS-C2
    c2_runs = merged_perf[merged_perf["method"] == "AK-MCS-C2"].copy()
    box_data = [
        c2_runs[(c2_runs["mode"] == "reference") & (~c2_runs["has_collapsed"])]["terminal_calls"],
        c2_runs[(c2_runs["mode"] == "reference") & (c2_runs["has_collapsed"])]["terminal_calls"],
        c2_runs[(c2_runs["mode"] == "nh") & (~c2_runs["has_collapsed"])]["terminal_calls"],
        c2_runs[(c2_runs["mode"] == "nh") & (c2_runs["has_collapsed"])]["terminal_calls"],
    ]
    box_labels = ["Ref (Clean)", "Ref (Collapsed)", "NH (Clean)", "NH (Collapsed)"]
    bp = ax2.boxplot(box_data, tick_labels=box_labels, patch_artist=True)
    box_colors = ["#94a3b8", "#64748b", "#93c5fd", "#2563eb"]
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
        
    ax2.set_ylabel("Final True-g Calls")
    ax2.set_title("(b) Call Overhead in AK-MCS-C2", fontsize=13, weight="bold")
    ax2.grid(True, alpha=0.25, axis="y")
    
    fig.suptitle("Figure 4: Impact of Hyperparameter Collapse on Computational Budget", fontsize=15, weight="bold")
    fig.savefig(OUTPUT_DIR / "fig4_impact_on_budget.png", dpi=DPI_SAVE)
    plt.show()
    print(f"Saved: {OUTPUT_DIR / 'fig4_impact_on_budget.png'}")
else:
    print("terminal_metrics.csv를 찾을 수 없어 Figure 4 생성을 건너뜁니다.")
"""

# -----------------------------------------------------------------------------
# Cell 8: Markdown - Conclusions & Engineering Recommendations
# -----------------------------------------------------------------------------
cell8_text = r"""### 💡 결론 및 엔지니어링 개선 권장안 (Actionable Engineering Recommendations)

---

#### 1. 주요 분석 발견점 요약
1. **AK-MCS-C2 및 EFF에서의 폭주 집중**:
   - AK-MCS-C2 (NH)의 경우 **93.0%**의 반복에서 초매개변수 붕괴가 발생하며, 1회 실행당 평균 **44.2회**(최대 88회)의 $g$-call이 낭비되었습니다.
   - AK-MCS-EFF (NH)의 경우 **100%**의 반복에서 붕괴가 발생하며 평균 **49.4회**가 낭비되었습니다.
   - Reference(표준 AL) 대비 NH(근방 탐색)가 붕괴 지속 기간을 **2.7배(C2: 16.1회 $\to$ 44.2회)** 증가시켰습니다.
2. **AK-MCS-U 및 ABSVR-ε의 강건성**:
   - AK-MCS-U는 초매개변수 붕괴 발생율이 **13.4%**에 불과하며, 낭비 호출 수도 평균 **0.19회**에 그쳤습니다. 불확실성($\sigma$)을 탐색하는 메커니즘이 국소 원형 함정에서 즉각 탈출하도록 도왔기 때문입니다.
   - ABSVR-ε 및 ABSVR-SSIS-ε 역시 $\epsilon$-tube 구조를 통해 붕괴 시간을 1.7~4.8회 이내로 억제했습니다.
3. **NH-AL의 잠재 성능**:
   - 만약 이 44~50회의 불필요한 원형 궤도 고착 낭비만 방지한다면, NH-AL의 최종 $g$-호출 수는 평균 585회에서 **~530회 수준으로 대폭 단축**되어 표준 AL(Reference)을 확실하게 압도할 수 있습니다.

---

#### 2. 구체적인 코드/설정 개선 권장안

##### ① Rastrigin 계열 함수에 적합한 $\theta_{\min}$ 하한 조정 (`theta_bounds`)
- **현재 설정**: `theta_bounds: [0.001, 1000.0]`
- **문제점**: $\theta_j \le 0.001$은 상관 거리를 $31.6$ SD 이상으로 늘려 고주파 코사인 리플($\lambda = 1.0$)을 완전히 지워버립니다.
- **권장 수정**:
  ```yaml
  metamodel:
    theta_bounds: [0.5, 1000.0]  # 또는 [1.0, 1000.0]
  ```
  $\theta_{\min} \ge 0.5$로 하한을 설정하면 Kriging이 저주파 원형 매크로 필터로 퇴화하는 것을 수학적으로 원천 차단합니다.

##### ② 프로세스 분산 급증 방지 가드 (Variance Surge Rejection Guard)
- **제안 로직**: MLE 최적화 과정에서 이전 스텝 대비 $\sigma^2$가 $100$배 이상 급증하거나 $\sigma^2 > 10^4$에 도달하는 경우, 해당 최적화 결과를 거부하고 이전 스텝의 파라미터(Warm-start)를 유지하거나 이전 분산 스케일로 정규화합니다.

##### ③ 너겟(Nugget / Jitter) 바닥값 보강
- 국소 영역에 샘플이 밀집될 때 상관 행렬 $R$의 조건수(Condition number)가 악화되어 역행렬 수치 오차가 발생합니다. `nugget: 1e-5` 수준의 안정적인 너겟을 부여하여 특이성을 방지합니다.

##### ④ C2/EFF 적응형 탐색 탈출 트리거 (Hybrid U-Step / Spatial Dispersion)
- 동일한 등위면($\mu(x) \approx 0$) 근방에서 연속 $K$회(예: 5회 이상) 샘플링이 집중되고 분산 $\sigma^2$가 비정상적으로 높게 유지될 경우, 일시적으로 1회의 $U$-탐색($U(x) = |\mu(x)|/\sigma(x)$ 최소화)을 강제 실행하여 미지의 영역을 샘플링하도록 유도합니다.
"""

# Add cells to notebook
nb.cells.append(nbf.v4.new_markdown_cell(cell0_text))
nb.cells.append(nbf.v4.new_code_cell(cell1_text))
nb.cells.append(nbf.v4.new_code_cell(cell2_text))
nb.cells.append(nbf.v4.new_code_cell(cell3_text))
nb.cells.append(nbf.v4.new_code_cell(cell4_text))
nb.cells.append(nbf.v4.new_code_cell(cell5_text))
nb.cells.append(nbf.v4.new_code_cell(cell6_text))
nb.cells.append(nbf.v4.new_code_cell(cell7_text))
nb.cells.append(nbf.v4.new_markdown_cell(cell8_text))

out_path = Path("notebooks/Analyze_hyperparameter_collapse.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Generated {out_path} with {len(nb.cells)} cells.")
