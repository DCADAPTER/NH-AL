import nbformat
from nbclient import NotebookClient
from pathlib import Path
import time

nb_path = Path("notebooks/Analyze_bootstrap.ipynb")
nb = nbformat.read(nb_path, as_version=4)

# Cell 0: Markdown
nb.cells[0].source = """# 결과 지표의 Paired Bootstrap 통계적 추론

`Analyze_all_in_one.ipynb`에서 저장한 **run별 지표**를 사용합니다. 모델을 다시 학습하지 않습니다.
정상 종료한 run의 reference/NH 마지막 평가를 반복별로 짝지어 10,000번 재표집합니다. 두 모드의 종료 호출 수는 달라도 됩니다.
문제별 결과 표, 평균 개선량의 95% CI 그림, 시점별 CI 곡선과 재사용 가능한 통계 캐시를 저장합니다.

- **Absolute logarithmic $P_f$ error**: $E_{P_f}=\\left|\\log_{10}(\\hat P_f/P_f)\\right|$; 0 예측은 $-\\infty$로 표기 후 유한성 검사에서 제외.
- **유한한 run별 개선량**: $\\Delta_i=E_{P_f,i}^{AL}-E_{P_f,i}^{NH}$.
  **양수는 NH의 오차 감소**, 음수는 reference의 오차가 더 작음을 뜻합니다.

지표는 run별 절댓값을 적용하여 계산하며, 테이블과 플롯 모두 $E_{P_f}$ 절대오차 지표로 일관되게 진행합니다."""

# Cell 1: Markdown
nb.cells[1].source = """## 1. 추론 범위와 설정

### 비교 단위와 가정

독립 표본 단위는 **run pair**입니다. 한 run의 여러 체크포인트를 독립 표본으로 세지 않습니다.
paired bootstrap은 reference/NH에 **같은 재표집 인덱스**를 사용합니다.
기본 CI는 bias-corrected and accelerated (**BCa**) 방식입니다. `CI_METHOD="percentile"`도 가능합니다.

최종 표는 두 모드 모두 `summary.json`으로 정상 종료한 run의 **각 모드 마지막 평가**를 사용합니다.
조기 종료도 포함하며 호출 수를 맞추거나 종료 후 값을 연장하지 않습니다.
최종 결과는 방법별 실제 종료 시점이 다른 정책 비교입니다. 같은 예산에서의 성능 비교로 해석하지 않습니다.
진행 곡선만 같은 호출 수의 관측 pair를 사용합니다.

CI는 저장된 평가표본에 조건부입니다. 평가점 자체를 재표집하거나 MC 오차를 별도로 전파하지 않습니다.
시점별 CI는 **pointwise**이며 다중 비교 보정이나 동시 신뢰대역이 아닙니다.
10,000회 재표집이 원래 run 수를 늘리지는 않습니다. 작은 표본과 퇴화 구간은 해석에 주의하세요.

참고: [SciPy bootstrap: paired resampling, BCa 및 percentile CI](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).
$E_{P_f}$가 유한하지 않은($\\hat P_f=0$, $-\\infty$) run은 $E_{P_f}$ 평균·CI에서 제외합니다."""

# Cell 2: METRICS = ["pf_log10_ratio"] only
c2 = nb.cells[2].source
c2 = c2.replace(
    'METRICS = ["pf_log10_ratio", "region_error_relative_to_failure"]',
    'METRICS = ["pf_log10_ratio"]',
)
c2 = c2.replace(
    'METRIC_LABELS = {METRICS[0]: "Absolute log10 Pf ratio", METRICS[1]: "Misclassification / failure mass (pp)"}',
    'METRIC_LABELS = {METRICS[0]: "Absolute logarithmic Pf error"}',
)
nb.cells[2].source = c2

# Cell 4: guard metrics[1] for generic tests + match EXPERIMENTS by method_label too
c4 = nb.cells[4].source
c4 = c4.replace(
    '    if subset.loc[subset.metric.eq(metrics[1]), "error"].lt(0).any():',
    '    if len(metrics) > 1 and subset.loc[subset.metric.eq(metrics[1]), "error"].lt(0).any():',
)
old_exp_filter = '''if EXPERIMENTS is not None:
    metrics = metrics.loc[metrics.experiment.isin(EXPERIMENTS)]
    terminal_metrics = terminal_metrics.loc[terminal_metrics.experiment.isin(EXPERIMENTS)]'''
new_exp_filter = '''if EXPERIMENTS is not None:
    wanted_experiments = set(EXPERIMENTS) | {method_label(name) for name in EXPERIMENTS}
    metrics = metrics.loc[metrics.experiment.isin(wanted_experiments) | metrics.experiment.map(method_label).isin(wanted_experiments)]
    terminal_metrics = terminal_metrics.loc[terminal_metrics.experiment.isin(wanted_experiments) | terminal_metrics.experiment.map(method_label).isin(wanted_experiments)]'''
assert old_exp_filter in c4, "EXPERIMENTS filter not found in Cell 4"
c4 = c4.replace(old_exp_filter, new_exp_filter, 1)
nb.cells[4].source = c4

# Cell 7: Markdown (before Cell 8)
nb.cells[7].source = nb.cells[7].source.replace(
    "제외하되 오분류율 통계에는 유지합니다.",
    "추론에서 제외합니다.",
)

# Cell 9: Markdown
nb.cells[9].source = """## 5. 발표용 결과 표

예측 $P_f$는 전체 완료 pair의 평균입니다. $E_{P_f}$의 평균·CI는 유한한 pair만 사용하며,
$-\\infty$ run은 별도 개수로 표시합니다.
$\\Delta_i=E_{P_f,i}^{AL}-E_{P_f,i}^{NH}$ (단위: $\\log_{10}$)."""

# Cell 10: Presentation & slide table (E_Pf only, no E_mis)
nb.cells[10].source = '''presentation_tables = {}
confidence_label = f"{CONFIDENCE:.0%}"
for problem, rows in endpoint_summary.groupby("problem", sort=True):
    present = {method_label(name): name for name in rows.experiment.unique()}
    if len(present) != rows.experiment.nunique():
        raise ValueError("표시 방법명이 중복됩니다. method_label을 구별되게 수정하세요.")
    columns = EXPECTED_METHODS + sorted(set(present) - set(EXPECTED_METHODS))
    table = pd.DataFrame("—", index=[
        "n completed pairs", "n finite Pf pairs", "Final calls [AL / NH]", "P_hat_f mean (%) [AL / NH]",
        "E_Pf mean (log10) [AL / NH]",
        f"Delta E_Pf mean [{confidence_label} CI] (log10)",
    ], columns=columns)
    for label, experiment in present.items():
        by_metric = rows.loc[rows.experiment.eq(experiment)].set_index("metric")
        pf = by_metric.loc[METRICS[0]] if METRICS[0] in by_metric.index else None
        selected = terminal_pairs.loc[terminal_pairs.problem.eq(problem) & terminal_pairs.experiment.eq(experiment)]
        table.loc["n completed pairs", label] = str(len(selected))
        table.loc["n finite Pf pairs", label] = str(0 if pf is None else int(pf.n_pairs))
        table.loc["Final calls [AL / NH]", label] = (f"{selected.reference_final_calls.min():.0f}–{selected.reference_final_calls.max():.0f} / "
                                                        f"{selected.nh_final_calls.min():.0f}–{selected.nh_final_calls.max():.0f}")
        table.loc["P_hat_f mean (%) [AL / NH]", label] = (f"{100*selected.reference_pf_prediction.mean():.4f} / "
                                                          f"{100*selected.nh_pf_prediction.mean():.4f}")
        if pf is not None:
            table.loc["E_Pf mean (log10) [AL / NH]", label] = f"{pf.mean_reference_scaled:.4f} / {pf.mean_nh_scaled:.4f}"
            suffix = " *" if pf.status != "ok" else ""
            table.loc[f"Delta E_Pf mean [{confidence_label} CI] (log10)", label] = (
                f"{pf.mean_improvement_scaled:+.4f} [{pf.ci_low_scaled:+.4f}, {pf.ci_high_scaled:+.4f}]{suffix}"
            )
        else:
            table.loc["E_Pf mean (log10) [AL / NH]", label] = "−∞ present; 0 finite pairs"
    display(Markdown(f"### {problem_label(problem)} — 각 run의 실제 최종 평가"))
    display(table.style.set_properties(**{"white-space": "nowrap", "text-align": "center"}))
    slug = hashlib.sha256(problem.encode()).hexdigest()[:10]
    table.to_csv(OUTPUT_DIR / f"{slug}_presentation_table.csv")
    slide = table.loc[["P_hat_f mean (%) [AL / NH]", "E_Pf mean (log10) [AL / NH]",
                       f"Delta E_Pf mean [{confidence_label} CI] (log10)"]].copy()
    slide.index = ["P_hat_f (%) [AL / NH]", "E_Pf (log10) [AL / NH]",
                   f"Delta E_Pf (log10) [{confidence_label} CI]"]
    slide.to_csv(OUTPUT_DIR / f"{slug}_slide_table.csv")
    presentation_tables[problem] = table
print("*: 퇴화 구간 또는 percentile fallback. 상세 status/ci_method_used 열을 확인하세요.")'''

# Cell 11: Markdown
nb.cells[11].source = """## 6. 평균 개선량과 95% CI

점은 평균 개선량, 가로선은 paired bootstrap CI입니다. 오른쪽(+)은 NH 개선($\\log_{10}$ 단위)입니다."""

# Cell 12: Endpoint CI plot (linear scale for E_Pf even without ABSVR-LS outlier!)
nb.cells[12].source = '''colors = METHOD_COLORS
figure_paths = []
from matplotlib.ticker import FuncFormatter

def draw_wave_break(ax, x_center, y_center, dx, dy, color, lw=2.2):
    t = np.linspace(-1.5 * np.pi, 1.5 * np.pi, 80)
    for offset in (-dx * 0.45, dx * 0.45):
        x = x_center + offset + (dx * 0.45) * np.sin(t)
        y = y_center + dy * (t / (1.5 * np.pi))
        ax.plot(x, y, color=color, lw=lw, solid_capstyle='round', zorder=5)

for problem, rows in endpoint_summary.groupby("problem", sort=True):
    methods = sorted(rows.experiment.unique(), key=lambda name: (EXPECTED_METHODS.index(method_label(name))
                     if method_label(name) in EXPECTED_METHODS else len(EXPECTED_METHODS), name))
    slug = hashlib.sha256(problem.encode()).hexdigest()[:10]
    for metric in METRICS:
        fig, ax = plt.subplots(figsize=FIGSIZE_ENDPOINT)
        panel = rows.loc[rows.metric.eq(metric)]
        
        # Outlier check for pf_log10_ratio (e.g. ABSVR-LS range is ~200x wider than others)
        outlier_methods = [name for name in methods if "ABSVR-LS" in name or
                           panel.loc[panel.experiment.eq(name), "ci_high_scaled"].iloc[0] > 0.01]
        
        if outlier_methods and len(outlier_methods) < len(methods):
            normal_rows = panel.loc[~panel.experiment.isin(outlier_methods)]
            low_normal = normal_rows.ci_low_scaled.min()
            high_normal = normal_rows.ci_high_scaled.max()
            span = high_normal - min(0, low_normal)
            x_min = min(0, low_normal) - span * 0.35
            x_break = high_normal + span * 0.25
            x_max = x_break + span * 1.15
            
            for index, experiment in enumerate(methods):
                selected = rows.loc[rows.experiment.eq(experiment) & rows.metric.eq(metric)]
                if selected.empty:
                    continue
                row = selected.iloc[0]
                color = colors.get(method_label(experiment), DEFAULT_METHOD_COLOR)
                
                if experiment in outlier_methods:
                    left_val = max(row.ci_low_scaled, x_min + span * 0.05)
                    ax.hlines(index, left_val, x_break, color=color, lw=CI_LINE_WIDTH)
                    if row.ci_low_scaled < x_min:
                        draw_wave_break(ax, left_val, index, span * 0.035, 0.22, color)
                    else:
                        ax.plot([row.ci_low_scaled], [index], '|', color=color, ms=CAP_MARKER_SIZE)
                    draw_wave_break(ax, x_break, index, span * 0.035, 0.22, color)
                    ax.text(x_break + span * 0.08, index,
                            f" mean = {row.mean_improvement_scaled:+.4f}   [95% CI: {row.ci_low_scaled:+.4f}, {row.ci_high_scaled:+.4f}]",
                            va='center', ha='left', fontsize=FONT_SIZE_LABEL, fontweight='bold', color=color)
                else:
                    ax.hlines(index, row.ci_low_scaled, row.ci_high_scaled, color=color, lw=CI_LINE_WIDTH)
                    ax.plot([row.ci_low_scaled, row.ci_high_scaled], [index, index], "|", color=color, ms=CAP_MARKER_SIZE)
                    ax.scatter(row.mean_improvement_scaled, index, color=color, s=SCATTER_MARKER_SIZE,
                               marker="o" if row.status == "ok" else "D", zorder=3)
            ax.set_xlim(x_min, x_max)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: "0" if value == 0 else f"{value:+g}"))
        else:
            for index, experiment in enumerate(methods):
                selected = rows.loc[rows.experiment.eq(experiment) & rows.metric.eq(metric)]
                if selected.empty:
                    continue
                row = selected.iloc[0]
                color = colors.get(method_label(experiment), DEFAULT_METHOD_COLOR)
                ax.hlines(index, row.ci_low_scaled, row.ci_high_scaled, color=color, lw=CI_LINE_WIDTH)
                ax.plot([row.ci_low_scaled, row.ci_high_scaled], [index, index], "|", color=color, ms=CAP_MARKER_SIZE)
                ax.scatter(row.mean_improvement_scaled, index, color=color, s=SCATTER_MARKER_SIZE,
                           marker="o" if row.status == "ok" else "D", zorder=3)
            low = min(0., panel.ci_low_scaled.min(), panel.mean_improvement_scaled.min())
            high = max(0., panel.ci_high_scaled.max(), panel.mean_improvement_scaled.max())
            margin = max((high - low) * 0.12, 1e-5)
            ax.set_xlim(low - margin, high + margin)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: "0" if abs(value) < 1e-12 else f"{value:+g}"))
                
        counts = [rows.loc[rows.experiment.eq(name) & rows.metric.eq(metric), "n_pairs"] for name in methods]
        ax.set_yticks(range(len(methods)), [f"{method_label(name)} (n={int(count.iloc[0]) if not count.empty else 0})" for name, count in zip(methods, counts)])
        ax.invert_yaxis()
        ax.axvline(0, color=ZERO_LINE_COLOR, ls="--", lw=ZERO_LINE_WIDTH)
        ax.set_xlabel("Mean improvement in E_Pf (AL − NH), log10")
        ax.set_title(f"Positive favors NH | B={N_RESAMPLES:,}, {CI_METHOD} | pointwise, no multiplicity correction", fontsize=FONT_SIZE_SUBTITLE, color="#444444", pad=8)
        ax.text(0.5, 1.08, f"{problem_label(problem)} — {METRIC_LABELS[metric]} | actual final calls | {CONFIDENCE:.0%} paired bootstrap CI",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=FONT_SIZE_TITLE)
        ax.grid(axis="x", alpha=GRID_ALPHA)
        fig.tight_layout()
        destination = OUTPUT_DIR / f"{slug}_endpoint_ci_{metric}.png"
        fig.savefig(destination, dpi=DPI_SAVE, bbox_inches="tight")
        figure_paths.append(destination)
        fig.savefig(OUTPUT_DIR / f"{slug}_endpoint_ci.png", dpi=DPI_SAVE, bbox_inches="tight")
        display(fig)
        plt.close(fig)'''

# Cell 14: Checkpoint curves (E_Pf only)
nb.cells[14].source = '''if SHOW_CURVES:
    for problem, rows in bootstrap_results.groupby("problem", sort=True):
        slug = hashlib.sha256(problem.encode()).hexdigest()[:10]
        for metric in METRICS:
            fig, ax = plt.subplots(figsize=FIGSIZE_CURVES)
            for experiment, group in rows.loc[rows.metric.eq(metric)].groupby("experiment", sort=True):
                group = group.sort_values("n_true_calls")
                color = METHOD_COLORS.get(method_label(experiment), DEFAULT_METHOD_COLOR)
                ax.plot(group.n_true_calls, group.mean_improvement_scaled, "-o", ms=POINT_MARKER_SIZE, color=color, label=method_label(experiment))
                ax.fill_between(group.n_true_calls, group.ci_low_scaled, group.ci_high_scaled, color=color, alpha=CI_FILL_ALPHA)
            ax.axhline(0, color=ZERO_LINE_COLOR, ls="--", lw=ZERO_LINE_WIDTH)
            ax.set(xlabel="Training true-g calls", ylabel="Mean improvement in E_Pf (log10)")
            ax.set_title("Positive favors NH; observed run pairs and n vary by checkpoint", fontsize=FONT_SIZE_SUBTITLE, color="#444444", pad=8)
            ax.text(0.5, 1.08, f"{problem_label(problem)} — {METRIC_LABELS[metric]} | pointwise {CONFIDENCE:.0%} paired bootstrap CI",
                    transform=ax.transAxes, ha="center", va="bottom", fontsize=FONT_SIZE_TITLE)
            ax.grid(alpha=GRID_ALPHA)
            ax.legend(fontsize=FONT_SIZE_LEGEND)
            fig.tight_layout()
            destination = OUTPUT_DIR / f"{slug}_improvement_curves_{metric}.png"
            fig.savefig(destination, dpi=DPI_SAVE, bbox_inches="tight")
            figure_paths.append(destination)
            fig.savefig(OUTPUT_DIR / f"{slug}_improvement_curves.png", dpi=DPI_SAVE, bbox_inches="tight")
            display(fig)
            plt.close(fig)'''

# Cell 16: Manifest & summary print (E_Pf only)
c16 = nb.cells[16].source
c16 = c16.replace(
    'units="Pf log error and its improvement in log10 units; misclassification levels in percent and improvements in pp",',
    'units="E_Pf = |log10(Pf_hat / Pf)| and its improvement in log10 units",',
)
c16 = c16.replace(
    '        label = "|Pf log error| (절대오차)" if row.metric == METRICS[0] else "고장영역 대비 오분류율"\n        unit = "log10" if row.metric == METRICS[0] else "pp"',
    '        label = "E_Pf = |log10(Pf_hat / Pf)|"\n        unit = "log10"',
)
nb.cells[16].source = c16

nbformat.write(nb, nb_path)
print("Updated Analyze_bootstrap.ipynb cleanly!")

# Remove stale region_error PNGs so no leftover E_mis plots remain
out_dir = Path("artifacts/analyze/bootstrap")
for stale in out_dir.glob("*region_error_relative_to_failure*.png"):
    stale.unlink()
    print(f"Removed stale E_mis plot: {stale.name}")

t0 = time.time()
client = NotebookClient(nb, timeout=600, kernel_name="python3")
client.execute()
nbformat.write(nb, nb_path)
print(f"Executed Analyze_bootstrap.ipynb in {time.time() - t0:.2f}s!")
