import nbformat as nbf
from pathlib import Path

# ==============================================================================
# 1. Update Analyze_all_in_one.ipynb
# ==============================================================================
aio_path = Path("notebooks/Analyze_all_in_one.ipynb")
aio = nbf.read(aio_path, as_version=4)

aio_user_config_cell = nbf.v4.new_code_cell(
"""# ==============================================================================
# [사용자 설정 셀] 문제 선택 · 캐시/재검수 모드 · 플롯 사양
# ==============================================================================

# 1) 분석 대상 문제 및 실험 선택
#    - TARGET_PROBLEM:
#        None 또는 "all"          -> 2차원(Rastrigin2) + 100차원(Rastrigin100) 모두 한 번에 분석
#        "Rastrigin2"             -> 2차원 Rastrigin만
#        "Rastrigin100"           -> 100차원 Rastrigin만
#        ["Rastrigin2", "Rastrigin100"] -> 원하는 문제 리스트 지정
TARGET_PROBLEM = None
EXPERIMENTS = None              # None: 전체, 또는 ["AK-MCS-C2", "AK-MCS-EFF", "AK-MCS-U", "ABSVR-ε", "ABSVR-SSIS-ε"]
RUN_DIR_NAME = "runs"           # 보관 실험 탐색 시 "Legacy_runs"
INCLUDE_NHSVM = False

# 2) 캐시 사용 / 재검수 / 재계산 모드 설정
#    - "use_cache"     : 기존 저장된 캐시만 빠르게 읽음 (신규 계산·재검수 생략)
#    - "check_missing" : 캐시를 재검수하여 비어 있거나 변경/누락된 pair만 자동 계산 (권장)
#    - "recompute_all" : 모든 완료 pair를 처음부터 강제 재계산
CACHE_MODE = "check_missing"
REFRESH_TARGETS = ["*"]         # CACHE_MODE != "use_cache"일 때 갱신 대상 (["*"]: 대상 문제 전체, 또는 폴더명 리스트)
REFRESH_CALL_STEP = 50          # 캐시 갱신 시 체크포인트 간격
CALL_STEP = 10                  # 곡선 표시 호출 간격
MAX_CALLS = None                # 최대 호출 수 제한 (None: 전체)
VERIFY_RUN_HASHES = True        # 원본 실행 파일 해시 일치 검증 여부

# 3) 플롯 시각화 사양 (Plot Specifications & Styling)
PLOT_VALUE = "error"            # "error" (원래 오차) 또는 "remaining" (초기 오차 대비 %)
SHOW_SD = False                 # run 간 ±1 표본 표준편차 음영 표시 여부
PF_LINTHRESH = 0.1              # signed log10(Pf_pred/Pf_true) symlog 임계값

FONT_SIZE_BASE = 12             # 기본 폰트 크기
FONT_SIZE_TITLE = 15            # 전체 그림 제목 크기
FONT_SIZE_AXIS_TITLE = 13       # 서브플롯 제목 크기
FONT_SIZE_LABEL = 12            # 축 라벨 크기
FONT_SIZE_TICK = 11             # 축 눈금 크기
FONT_SIZE_LEGEND = 10           # 범례 폰트 크기

DPI_DISPLAY = 110               # 노트북 인라인 표시 DPI
DPI_SAVE = 150                  # 저장 PNG DPI
FIGSIZE_WIDTH = 15              # 플롯 가로 길이 (inch)
FIGSIZE_HEIGHT = 5.8            # 플롯 기본 세로 길이 (범례 줄 수에 따라 자동 가산)

LINE_WIDTH = 1.6                # 곡선 두께
MARKER_SIZE = 3.5               # 마커 크기
GRID_ALPHA = 0.18               # 그리드 투명도
SD_FILL_ALPHA = 0.055           # SD 음영 투명도

METHOD_COLORS = {
    "AK-MCS-C2": "#2563eb",
    "AK-MCS-EFF": "#df7623",
    "AK-MCS-U": "#b88a13",
    "ASVM-MCS": "#111827",
    "ABSVR-ε": "#7b6bb3",
    "ABSVR-SSIS-ε": "#007f8b",
    "ABSVR-LS": "#dd789b",
    "AL-BNN-PDD": "#688334",
}
DEFAULT_METHOD_COLOR = "#697586"

assert CACHE_MODE in {"use_cache", "check_missing", "recompute_all"}, f"Invalid CACHE_MODE: {CACHE_MODE}"
assert PLOT_VALUE in {"error", "remaining"} and CALL_STEP > 0
"""
)

# Check if Cell 1 is already a user config cell or original markdown cell
if aio.cells[1].cell_type == "code" and "[사용자 설정 셀]" in aio.cells[1].source:
    aio.cells[1] = aio_user_config_cell
    setup_idx = 3
    refresh_idx = 5
    load_idx = 7
    plot_idx = 14
else:
    aio.cells.insert(1, aio_user_config_cell)
    setup_idx = 3
    refresh_idx = 5
    load_idx = 7
    plot_idx = 14

# Update Setup cell (now index 3) to consume top user parameters without overriding them
c_setup = aio.cells[setup_idx].source
old_setup_block = '''ROOT = next(root for parent in (Path.cwd(), *Path.cwd().parents)
            for root in (parent, parent / "NH-AL") if (root / "notebooks" / "Analyze.ipynb").is_file())
RUN_DIR = ROOT / "runs"  # 보관 실험: ROOT / "Legacy_runs"
SOURCE_DIR = ROOT / "artifacts/analyze"
OUTPUT_DIR = SOURCE_DIR / "all_in_one"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EXPERIMENTS = None
REFRESH_EXPERIMENTS = ["*"]  # ["*"]: 모든 paired 실험의 캐시 재계산 검사
REFRESH_FORCE = False
REFRESH_CALL_STEP = 50
CALL_STEP = 10
MAX_CALLS = None
INCLUDE_NHSVM = False
SHOW_SD = False
PLOT_VALUE = "error"  # "error" or "remaining"
VERIFY_RUN_HASHES = True
PF_LINTHRESH = 0.1  # signed log10(Pf_pred/Pf_true) 축
assert PLOT_VALUE in {"error", "remaining"} and CALL_STEP > 0
plt.rcParams.update({"font.size": 11, "figure.dpi": 110})'''

new_setup_block = '''ROOT = next(root for parent in (Path.cwd(), *Path.cwd().parents)
            for root in (parent, parent / "NH-AL") if (root / "notebooks" / "Analyze.ipynb").is_file())
RUN_DIR = ROOT / RUN_DIR_NAME
SOURCE_DIR = ROOT / "artifacts/analyze"
OUTPUT_DIR = SOURCE_DIR / "all_in_one"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REFRESH_EXPERIMENTS = [] if CACHE_MODE == "use_cache" else list(REFRESH_TARGETS)
REFRESH_FORCE = (CACHE_MODE == "recompute_all")

plt.rcParams.update({
    "font.size": FONT_SIZE_BASE,
    "axes.titlesize": FONT_SIZE_AXIS_TITLE,
    "axes.labelsize": FONT_SIZE_LABEL,
    "xtick.labelsize": FONT_SIZE_TICK,
    "ytick.labelsize": FONT_SIZE_TICK,
    "legend.fontsize": FONT_SIZE_LEGEND,
    "figure.dpi": DPI_DISPLAY,
})

def method_label(experiment):
    name = str(experiment)
    for suffix in (
        "-Darcy-paired_small_MC", "-Darcy-paired",
        "-Rastrigin_100-adj-theta", "-Rastrigin_100", "-Rastrigin100", "-Rasrigin100",
        "-final-budget", "-final",
    ):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    if name in ("ABSVR-SSIS-Epsilon", "ABSVR-SSIS-epsilon", "ABSVR-SSIS-ε", "ABSVR-SIS-ε"):
        return "ABSVR-SSIS-ε"
    if name in ("ABSVR-Epsilon", "ABSVR-epsilon", "ABSVR-ε"):
        return "ABSVR-ε"
    name = name.replace("ABSVR-SSIS-epsilon", "ABSVR-SSIS-ε").replace("ABSVR-SSIS-Epsilon", "ABSVR-SSIS-ε")
    name = name.replace("ABSVR-epsilon", "ABSVR-ε").replace("ABSVR-Epsilon", "ABSVR-ε")
    return name

def matches_target_problem(prob_spec, target):
    if target is None:
        return True
    if isinstance(target, (list, tuple, set)):
        return any(matches_target_problem(prob_spec, item) for item in target)
    target_str = str(target).strip().lower().replace(" ", "").replace("_", "").replace("-", "")
    if target_str in ("", "all", "none", "*"):
        return True
    try:
        cfg = json.loads(prob_spec) if isinstance(prob_spec, str) else dict(prob_spec)
    except Exception:
        return target_str in str(prob_spec).lower()
    prob_type = str(cfg.get("type", "")).lower()
    factory = str(cfg.get("factory", "")).lower()
    dim = cfg.get("dimension")
    if "rastrigin" in target_str or "rasrigin" in target_str:
        is_rastrigin = "rastrigin" in prob_type or "prob6" in factory or "rastrigin" in factory
        if not is_rastrigin:
            return False
        if "100" in target_str:
            return dim == 100
        if "2" in target_str:
            return dim == 2
        return True
    if target_str in ("2", "2d", "d=2", "d2"):
        return dim == 2
    if target_str in ("100", "100d", "d=100", "d100"):
        return dim == 100
    if "darcy" in target_str:
        return "darcy" in factory or "darcy" in prob_type
    return target_str in str(prob_spec).lower()

def matches_experiments(name, selected):
    if selected is None:
        return True
    wanted = set(selected) | {method_label(item) for item in selected}
    return name in wanted or method_label(name) in wanted

print(f"설정 적용 완료 | TARGET_PROBLEM={TARGET_PROBLEM} | CACHE_MODE={CACHE_MODE!r} | RUN_DIR={RUN_DIR.relative_to(ROOT)}")'''

assert old_setup_block in c_setup, "old_setup_block not found in Analyze_all_in_one"
aio.cells[setup_idx].source = c_setup.replace(old_setup_block, new_setup_block, 1)

# Update Refresh cell (now index 5) to respect TARGET_PROBLEM & EXPERIMENTS & CACHE_MODE
c_ref = aio.cells[refresh_idx].source
old_ref_tail = '''discovered = sorted(folder.name for folder in RUN_DIR.iterdir()
                    if folder.is_dir() and any(folder.glob("rep_*/reference/effective_config.json")))
refresh_names = discovered if REFRESH_EXPERIMENTS == ["*"] else REFRESH_EXPERIMENTS
if not refresh_names:
    print("캐시 갱신 비활성: REFRESH_EXPERIMENTS=[] — 기존 캐시만 읽습니다.")
for name in refresh_names:
    if name not in discovered:
        raise ValueError(f"paired 실험이 아닙니다: {name}")
    refresh_experiment(name)'''

new_ref_tail = '''def experiment_problem_config(folder):
    for cfg_path in sorted(folder.glob("rep_*/reference/effective_config.json")):
        return read_json(cfg_path).get("problem", {})
    return None

discovered = sorted(
    folder.name for folder in RUN_DIR.iterdir()
    if folder.is_dir()
    and (prob := experiment_problem_config(folder)) is not None
    and matches_target_problem(prob, TARGET_PROBLEM)
    and matches_experiments(folder.name, EXPERIMENTS)
)
refresh_names = discovered if REFRESH_EXPERIMENTS == ["*"] else [
    name for name in REFRESH_EXPERIMENTS if name in discovered
]
if CACHE_MODE == "use_cache" or not refresh_names:
    print(f"캐시 갱신 비활성 (CACHE_MODE={CACHE_MODE!r}) — 기존 저장된 캐시만 사용합니다. (대상 실험 {len(discovered)}개)")
else:
    print(f"캐시 재검수/갱신 시작 (CACHE_MODE={CACHE_MODE!r}, force={REFRESH_FORCE}): {refresh_names}")
    for name in refresh_names:
        refresh_experiment(name)'''

assert old_ref_tail in c_ref, "old_ref_tail not found in Analyze_all_in_one"
aio.cells[refresh_idx].source = c_ref.replace(old_ref_tail, new_ref_tail, 1)

# Update Load cell (now index 7): filter by matches_experiments, respect CACHE_MODE, and compute fingerprints safely
c_load = aio.cells[load_idx].source
old_exp_loop = '''for experiment in discovered:
    if EXPERIMENTS is not None and experiment not in EXPERIMENTS:
        continue'''
new_exp_loop = '''for experiment in discovered:
    if not matches_experiments(experiment, EXPERIMENTS):
        continue'''
assert old_exp_loop in c_load, "old_exp_loop not found in Analyze_all_in_one"
c_load = c_load.replace(old_exp_loop, new_exp_loop, 1)

old_fallback = '        elif config["problem"].get("type") == "rastrigin":'
new_fallback = '        elif config["problem"].get("type") == "rastrigin" and CACHE_MODE != "use_cache":'
assert old_fallback in c_load, "old_fallback not found in Analyze_all_in_one"
c_load = c_load.replace(old_fallback, new_fallback, 1)

# Ensure fingerprints is defined even if VERIFY_RUN_HASHES=False
old_fp_block = '''        if VERIFY_RUN_HASHES:
            fingerprints = {mode: {name: file_hash(pair_folder / mode / name) for name in fingerprint_files}
                            for mode in ("reference", "nh")}
            candidates = cache_index.get(pair_fingerprint(fingerprints), [])
        else:
            path = SOURCE_DIR / experiment / f"{pair_folder.name}_metrics.json"
            candidates = [(path, read_json(path))] if path.exists() else []'''
new_fp_block = '''        fingerprints = {mode: {name: file_hash(pair_folder / mode / name) for name in fingerprint_files}
                        for mode in ("reference", "nh")}
        if VERIFY_RUN_HASHES:
            candidates = cache_index.get(pair_fingerprint(fingerprints), [])
        else:
            path = SOURCE_DIR / experiment / f"{pair_folder.name}_metrics.json"
            candidates = [(path, read_json(path))] if path.exists() else []'''
assert old_fp_block in c_load, "old_fp_block not found in Analyze_all_in_one"
c_load = c_load.replace(old_fp_block, new_fp_block, 1)
aio.cells[load_idx].source = c_load

# Update Plot cell (now index 14) to use top-cell plot styling parameters and METHOD_COLORS
c_plot = aio.cells[plot_idx].source
old_color_block = '''palette = ["#2563eb", "#d99b16", "#7b6bb3", "#111827", "#dd789b",
           "#688334", "#df7623", "#007f8b", "#936144", "#697586"]
experiments = sorted(aggregate.experiment.unique())
color_map = {name: palette[index % len(palette)] for index, name in enumerate(experiments)}
color_map.update({
    "AK-MCS-C2": "#2563eb", "AK-MCS-EFF": "#df7623", "AK-MCS-U": "#d99b16",
    "AL-BNN-PDD_nontruncated": "#dd789b", "AL-BNN-PDD": "#dd789b", "ASVM-MCS": "#111827",
    "ASVM-MCS_150_C1e4": "#688334", "ASVM-MCS_gamma_1": "#007f8b", "ASVM-MCS_gamma_scale": "#7b6bb3",
    "AK-MCS-C2-Darcy-paired": "#2563eb", "AK-MCS-C2-Darcy-paired_small_MC": "#6a9ed8",
    "AK-MCS-EFF-Darcy-paired": "#df7623", "AK-MCS-EFF-Darcy-paired_small_MC": "#b39b6a",
    "AK-MCS-U-Darcy-paired": "#7b6bb3", "AK-MCS-U-Darcy-paired_small_MC": "#688334",
})'''
new_color_block = '''palette = ["#2563eb", "#d99b16", "#7b6bb3", "#111827", "#dd789b",
           "#688334", "#df7623", "#007f8b", "#936144", "#697586"]
experiments = sorted(aggregate.experiment.unique())
color_map = {
    name: METHOD_COLORS.get(method_label(name), palette[index % len(palette)])
    for index, name in enumerate(experiments)
}'''
assert old_color_block in c_plot, "old_color_block not found in Analyze_all_in_one"
c_plot = c_plot.replace(old_color_block, new_color_block, 1)
c_plot = c_plot.replace(
    'fig, axes = plt.subplots(1, 2, figsize=(15, 5.8 + .28 * legend_rows))',
    'fig, axes = plt.subplots(1, 2, figsize=(FIGSIZE_WIDTH, FIGSIZE_HEIGHT + .28 * legend_rows))',
)
c_plot = c_plot.replace(
    'line, = ax.plot(x, y, style, color=color_map[experiment], label=method, lw=1.5,\n                            marker="s" if mode == "nh" else "o", ms=3, markevery=max(1, len(x) // 14))',
    'line, = ax.plot(x, y, style, color=color_map[experiment], label=method, lw=LINE_WIDTH,\n                            marker="s" if mode == "nh" else "o", ms=MARKER_SIZE, markevery=max(1, len(x) // 14))',
)
c_plot = c_plot.replace('alpha=.055)', 'alpha=SD_FILL_ALPHA)')
c_plot = c_plot.replace('ax.grid(alpha=.18)', 'ax.grid(alpha=GRID_ALPHA)')
c_plot = c_plot.replace('fontsize=15)', 'fontsize=FONT_SIZE_TITLE)')
c_plot = c_plot.replace('ncol=3, fontsize=9,', 'ncol=3, fontsize=FONT_SIZE_LEGEND,')
c_plot = c_plot.replace('fig.savefig(destination, dpi=150, bbox_inches="tight")', 'fig.savefig(destination, dpi=DPI_SAVE, bbox_inches="tight")')
c_plot = c_plot.replace(
    '        # elif has_values:\n        #     ax.set_yscale("log")\n        else:\n            ax.text(.5, .5, "No positive error values", transform=ax.transAxes, ha="center")',
    '        elif not has_values:\n            ax.text(.5, .5, "No positive error values", transform=ax.transAxes, ha="center")',
)
aio.cells[plot_idx].source = c_plot

nbf.write(aio, aio_path)
print(f"Updated {aio_path} ({len(aio.cells)} cells).")


# ==============================================================================
# 2. Update Analyze_bootstrap.ipynb
# ==============================================================================
boot_path = Path("notebooks/Analyze_bootstrap.ipynb")
boot = nbf.read(boot_path, as_version=4)

boot_user_config_cell = nbf.v4.new_code_cell(
"""# ==============================================================================
# [사용자 설정 셀] 문제 선택 · 캐시/재검수 모드 · 부트스트랩 · 플롯 사양
# ==============================================================================

# 1) 분석 대상 문제 및 실험 선택
#    - TARGET_PROBLEM:
#        None 또는 "all"                -> 2차원(Rastrigin2) + 100차원(Rastrigin100) 모두 한 번에 분석
#        "Rastrigin2"                   -> 2차원 Rastrigin만
#        "Rastrigin100"                 -> 100차원 Rastrigin만
#        ["Rastrigin2", "Rastrigin100"] -> 원하는 문제 리스트 지정
TARGET_PROBLEM = None
EXPERIMENTS = ["AK-MCS-C2", "ABSVR-Epsilon", "ABSVR-SSIS-Epsilon", "AK-MCS-U", "AK-MCS-EFF"]  # None: 전체
EXPECTED_METHODS = ["AK-MCS-EFF", "AK-MCS-U", "AK-MCS-C2", "ABSVR-ε", "ABSVR-SSIS-ε"]

# 2) 캐시 사용 / 재검수 / 재계산 모드 설정
#    - "use_cache"     : 저장된 bootstrap 캐시 재사용 (입력 CSV·설정이 일치하면 즉시 로드)
#    - "check_missing" : 캐시 재검수하여 비어 있거나 입력/설정이 바뀐 경우 자동 재계산 (권장)
#    - "recompute_all" : 기존 캐시 무시하고 10,000회 부트스트랩 강제 재계산
CACHE_MODE = "check_missing"

# 3) 부트스트랩 통계 추론 파라미터
N_RESAMPLES = 10_000
CONFIDENCE = 0.95
CI_METHOD = "BCa"               # "BCa" 또는 "percentile"
BOOTSTRAP_SEED = 20261114
MIN_PAIRS = 2
SHOW_CURVES = True

# 4) 플롯 시각화 사양 (Plot Specifications & Styling)
FONT_SIZE_BASE = 14             # 기본 폰트 크기
FONT_SIZE_TITLE = 16            # 전체 그림 제목 크기
FONT_SIZE_SUBTITLE = 12         # 부제목 / 주석 크기
FONT_SIZE_AXIS_TITLE = 14       # 서브플롯 축 제목 크기
FONT_SIZE_LABEL = 12            # 축 라벨 크기
FONT_SIZE_TICK = 11             # 축 눈금 크기
FONT_SIZE_LEGEND = 11           # 범례 폰트 크기

DPI_DISPLAY = 110               # 노트북 인라인 표시 DPI
DPI_SAVE = 150                  # 저장 PNG DPI
FIGSIZE_ENDPOINT = (15, 6)      # 엔드포인트 CI 플롯 크기 (inch)
FIGSIZE_CURVES = (15, 6)        # 호출 수별 개선 곡선 플롯 크기 (inch)

GRID_ALPHA = 0.20               # 그리드 투명도
CI_FILL_ALPHA = 0.12            # 신뢰대역 채우기 투명도
CI_LINE_WIDTH = 2.0             # CI 선 두께
ZERO_LINE_WIDTH = 1.0           # 0 기준선 두께
ZERO_LINE_COLOR = "#555555"     # 0 기준선 색상
POINT_MARKER_SIZE = 3           # 곡선 포인트 마커 크기
SCATTER_MARKER_SIZE = 45        # CI 점 마커 크기
CAP_MARKER_SIZE = 9             # CI 캡(|) 마커 크기

METHOD_COLORS = {
    "AK-MCS-C2": "#2563eb",
    "AK-MCS-EFF": "#df7623",
    "AK-MCS-U": "#b88a13",
    "ASVM-MCS": "#333333",
    "ABSVR-ε": "#7b6bb3",
    "ABSVR-SSIS-ε": "#007f8b",
    "ABSVR-LS": "#dd789b",
    "AL-BNN-PDD": "#688334",
}
DEFAULT_METHOD_COLOR = "#7b6bb3"

assert CACHE_MODE in {"use_cache", "check_missing", "recompute_all"}, f"Invalid CACHE_MODE: {CACHE_MODE}"
assert N_RESAMPLES >= 2 and 0 < CONFIDENCE < 1 and MIN_PAIRS >= 2
assert CI_METHOD in {"BCa", "percentile"}
"""
)

if boot.cells[1].cell_type == "code" and "[사용자 설정 셀]" in boot.cells[1].source:
    boot.cells[1] = boot_user_config_cell
    b_setup_idx = 3
    b_pairs_idx = 5
    b_boot_idx = 9
    b_table_idx = 11
    b_plot_idx = 13
    b_curve_idx = 15
else:
    boot.cells.insert(1, boot_user_config_cell)
    b_setup_idx = 3
    b_pairs_idx = 5
    b_boot_idx = 9
    b_table_idx = 11
    b_plot_idx = 13
    b_curve_idx = 15

# Cell 3 (Setup & Utilities — clean, reads from Cell 1)
boot.cells[b_setup_idx].source = '''from pathlib import Path
import hashlib
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy
from scipy.stats import bootstrap
from IPython.display import display, Markdown

ROOT = next(root for parent in (Path.cwd(), *Path.cwd().parents)
            for root in (parent, parent / "NH-AL") if (root / "notebooks" / "Analyze_all_in_one.ipynb").is_file())
INPUT_DIR = ROOT / "artifacts/analyze/all_in_one"
OUTPUT_DIR = ROOT / "artifacts/analyze/bootstrap"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RECOMPUTE = (CACHE_MODE == "recompute_all")
CACHE_VERSION = 3
METRICS = ["pf_log10_ratio"]
METRIC_LABELS = {METRICS[0]: "Absolute logarithmic Pf error"}

plt.rcParams.update({
    "font.size": FONT_SIZE_BASE,
    "axes.titlesize": FONT_SIZE_AXIS_TITLE,
    "axes.labelsize": FONT_SIZE_LABEL,
    "xtick.labelsize": FONT_SIZE_TICK,
    "ytick.labelsize": FONT_SIZE_TICK,
    "legend.fontsize": FONT_SIZE_LEGEND,
    "figure.dpi": DPI_DISPLAY,
})

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)

def problem_label(problem):
    config = json.loads(problem) if isinstance(problem, str) else dict(problem)
    if config.get("factory") == "darcy_problem:DarcyProblem":
        return "Darcy"
    label = f"{config.get('type', 'Problem').capitalize()} (d={config.get('dimension', 2)})"
    if "truncation_sigma" in config:
        label += f"; truncated ±{config['truncation_sigma']} SD"
    return label

def method_label(experiment):
    name = str(experiment)
    for suffix in (
        "-Darcy-paired_small_MC", "-Darcy-paired",
        "-Rastrigin_100-adj-theta", "-Rastrigin_100", "-Rastrigin100", "-Rasrigin100",
        "-final-budget", "-final",
    ):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    if name in ("ABSVR-SSIS-Epsilon", "ABSVR-SSIS-epsilon", "ABSVR-SSIS-ε", "ABSVR-SIS-ε"):
        return "ABSVR-SSIS-ε"
    if name in ("ABSVR-Epsilon", "ABSVR-epsilon", "ABSVR-ε"):
        return "ABSVR-ε"
    name = name.replace("ABSVR-SSIS-epsilon", "ABSVR-SSIS-ε").replace("ABSVR-SSIS-Epsilon", "ABSVR-SSIS-ε")
    name = name.replace("ABSVR-SIS-epsilon", "ABSVR-SSIS-ε").replace("ABSVR-SIS-Epsilon", "ABSVR-SSIS-ε")
    name = name.replace("ABSVR-epsilon", "ABSVR-ε").replace("ABSVR-Epsilon", "ABSVR-ε")
    return name

print(f"설정 적용 완료 | TARGET_PROBLEM={TARGET_PROBLEM} | CACHE_MODE={CACHE_MODE!r} | EXPERIMENTS={EXPERIMENTS}")'''

# Cell 5 (Pair construction): support TARGET_PROBLEM = None / "all" / string / list
c_pairs = boot.cells[b_pairs_idx].source
old_filter_fn = '''def filter_by_target_problem(frame, target):
    if target is None:
        return frame
    target_str = str(target).strip().lower().replace(" ", "").replace("_", "").replace("-", "")
    def matches(prob_str):
        try:
            cfg = json.loads(prob_str) if isinstance(prob_str, str) else dict(prob_str)
        except Exception:
            return target_str in str(prob_str).lower()
        prob_type = str(cfg.get("type", "")).lower()
        factory = str(cfg.get("factory", "")).lower()
        dim = cfg.get("dimension")
        if "rastrigin" in target_str:
            is_rastrigin = "rastrigin" in prob_type or "prob6" in factory or "rastrigin" in factory
            if not is_rastrigin:
                return False
            if "100" in target_str:
                return dim == 100
            elif "2" in target_str:
                return dim == 2
            return True
        elif target_str in ("2", "2d", "d=2", "d2"):
            return dim == 2
        elif target_str in ("100", "100d", "d=100", "d100"):
            return dim == 100
        elif "darcy" in target_str:
            return "darcy" in factory or "darcy" in prob_type
        return target_str in str(prob_str).lower()
    mask = frame["problem"].map(matches)
    return frame.loc[mask].copy()'''

new_filter_fn = '''def filter_by_target_problem(frame, target):
    if target is None:
        return frame
    targets = list(target) if isinstance(target, (list, tuple, set)) else [target]
    normalized = [str(t).strip().lower().replace(" ", "").replace("_", "").replace("-", "") for t in targets]
    if any(t in ("", "all", "none", "*") for t in normalized):
        return frame
    def matches_one(prob_str, target_str):
        try:
            cfg = json.loads(prob_str) if isinstance(prob_str, str) else dict(prob_str)
        except Exception:
            return target_str in str(prob_str).lower()
        prob_type = str(cfg.get("type", "")).lower()
        factory = str(cfg.get("factory", "")).lower()
        dim = cfg.get("dimension")
        if "rastrigin" in target_str or "rasrigin" in target_str:
            is_rastrigin = "rastrigin" in prob_type or "prob6" in factory or "rastrigin" in factory
            if not is_rastrigin:
                return False
            if "100" in target_str:
                return dim == 100
            if "2" in target_str:
                return dim == 2
            return True
        if target_str in ("2", "2d", "d=2", "d2"):
            return dim == 2
        if target_str in ("100", "100d", "d=100", "d100"):
            return dim == 100
        if "darcy" in target_str:
            return "darcy" in factory or "darcy" in prob_type
        return target_str in str(prob_str).lower()
    mask = frame["problem"].map(lambda p: any(matches_one(p, t) for t in normalized))
    return frame.loc[mask].copy()'''

assert old_filter_fn in c_pairs, "old_filter_fn not found in Analyze_bootstrap"
boot.cells[b_pairs_idx].source = c_pairs.replace(old_filter_fn, new_filter_fn, 1)

# Cell 9 (Bootstrap cache): hash only stats functions (so font/plot edits keep cache!) and support 3 CACHE_MODE options
c_boot = boot.cells[b_boot_idx].source
old_sig_block = '''notebook_code = [cell["source"] for cell in read_json(ROOT / "notebooks" / "Analyze_bootstrap.ipynb")["cells"] if cell["cell_type"] == "code"]
signature = dict(version=CACHE_VERSION, inputs=input_hashes,
                 code_sha256=hashlib.sha256(json.dumps(notebook_code, sort_keys=True).encode()).hexdigest(),
                 n_resamples=N_RESAMPLES, confidence=CONFIDENCE, method=CI_METHOD, seed=BOOTSTRAP_SEED,
                 min_pairs=MIN_PAIRS, endpoint="actual final calls per mode", experiments=EXPERIMENTS, target_problem=TARGET_PROBLEM, show_curves=SHOW_CURVES,
                 numpy=np.__version__, scipy=scipy.__version__)
result_path, draws_path = OUTPUT_DIR / "bootstrap_cache.json", OUTPUT_DIR / "bootstrap_draws.npz"
saved = read_json(result_path) if result_path.exists() and draws_path.exists() and not RECOMPUTE else None
if saved and saved.get("signature") == signature:
    bootstrap_results = pd.DataFrame(saved["results"])
    with np.load(draws_path, allow_pickle=False) as arrays:
        if any(row.draw_key not in arrays or arrays[row.draw_key].shape != (N_RESAMPLES,)
               for row in bootstrap_results.itertuples()):
            raise ValueError("저장된 bootstrap draw 캐시가 불완전합니다. RECOMPUTE=True로 실행하세요.")
    print(f"Bootstrap cache reused: {len(bootstrap_results)} metric/checkpoint results")
else:'''

new_sig_block = '''import inspect
stats_code = [inspect.getsource(fn) for fn in (build_pairs, build_terminal_pairs, improvement_statistic, paired_bootstrap)]
signature = dict(version=CACHE_VERSION, inputs=input_hashes,
                 code_sha256=hashlib.sha256(json.dumps(stats_code, sort_keys=True).encode()).hexdigest(),
                 n_resamples=N_RESAMPLES, confidence=CONFIDENCE, method=CI_METHOD, seed=BOOTSTRAP_SEED,
                 min_pairs=MIN_PAIRS, endpoint="actual final calls per mode", experiments=EXPERIMENTS, target_problem=TARGET_PROBLEM, show_curves=SHOW_CURVES,
                 numpy=np.__version__, scipy=scipy.__version__)
result_path, draws_path = OUTPUT_DIR / "bootstrap_cache.json", OUTPUT_DIR / "bootstrap_draws.npz"
cache_files_exist = result_path.exists() and draws_path.exists()
saved = read_json(result_path) if cache_files_exist and CACHE_MODE != "recompute_all" else None

use_saved = False
if saved is not None:
    if CACHE_MODE == "use_cache":
        use_saved = True
        if saved.get("signature") != signature:
            print("⚠ CACHE_MODE='use_cache': 입력/설정이 캐시 시점과 다르지만 기존 캐시를 그대로 재사용합니다.")
    elif CACHE_MODE == "check_missing":
        if saved.get("signature") == signature:
            candidate_df = pd.DataFrame(saved["results"])
            with np.load(draws_path, allow_pickle=False) as arrays:
                draws_complete = not any(
                    row.draw_key not in arrays or arrays[row.draw_key].shape != (N_RESAMPLES,)
                    for row in candidate_df.itertuples()
                )
            if draws_complete:
                use_saved = True
            else:
                print("캐시 재검수 결과: draw 캐시에 누락이 있어 재계산합니다.")
        else:
            print("캐시 재검수 결과: 입력 또는 설정 변경/누락 감지 → 부트스트랩 재계산합니다.")

if use_saved:
    bootstrap_results = pd.DataFrame(saved["results"])
    print(f"Bootstrap cache reused ({CACHE_MODE}): {len(bootstrap_results)} metric/checkpoint results")
else:'''

assert old_sig_block in c_boot, "old_sig_block not found in Analyze_bootstrap"
c_boot = c_boot.replace(old_sig_block, new_sig_block, 1)

old_ep_tail = '''endpoint_summary = bootstrap_results.loc[bootstrap_results.endpoint.eq("terminal")].copy()
endpoint_summary = endpoint_summary.merge(coverage, on=["problem", "experiment"], validate="many_to_one")
bootstrap_results = bootstrap_results.loc[bootstrap_results.endpoint.eq("checkpoint")].copy()'''

new_ep_tail = '''if bootstrap_results.empty:
    bootstrap_results = pd.DataFrame(columns=[
        "endpoint", "problem", "experiment", "n_true_calls", "metric", "draw_key", "bootstrap_seed",
        "n_pairs", "mean_reference_scaled", "mean_nh_scaled", "mean_abs_reference_scaled",
        "mean_abs_nh_scaled", "mean_improvement_scaled", "ci_low_scaled", "ci_high_scaled",
        "bootstrap_se_scaled", "nh_wins", "ties", "nh_losses", "ci_method_used", "status", "interpretation",
    ])
endpoint_summary = bootstrap_results.loc[bootstrap_results.endpoint.eq("terminal")].copy()
endpoint_summary = endpoint_summary.merge(coverage, on=["problem", "experiment"], validate="many_to_one")
bootstrap_results = bootstrap_results.loc[bootstrap_results.endpoint.eq("checkpoint")].copy()'''

assert old_ep_tail in c_boot, "old_ep_tail not found in Analyze_bootstrap"
boot.cells[b_boot_idx].source = c_boot.replace(old_ep_tail, new_ep_tail, 1)

# Cell 11 (Table): iterate over terminal_pairs problems (not just finite endpoint_summary!) so 100D with 0 finite Pf pairs STILL shows up cleanly in table!
boot.cells[b_table_idx].source = '''presentation_tables = {}
confidence_label = f"{CONFIDENCE:.0%}"
for problem, term_rows in terminal_pairs.groupby("problem", sort=True):
    rows = endpoint_summary.loc[endpoint_summary.problem.eq(problem)]
    present = {method_label(name): name for name in term_rows.experiment.unique()}
    if len(present) != term_rows.experiment.nunique():
        raise ValueError("표시 방법명이 중복됩니다. method_label을 구별되게 수정하세요.")
    columns = EXPECTED_METHODS + sorted(set(present) - set(EXPECTED_METHODS))
    table = pd.DataFrame("—", index=[
        "n completed pairs", "n finite Pf pairs", "Final calls [AL / NH]", "P_hat_f mean (%) [AL / NH]",
        "E_Pf mean (log10) [AL / NH]",
        f"Delta E_Pf mean [{confidence_label} CI] (log10)",
    ], columns=columns)
    for label, experiment in present.items():
        by_metric = rows.loc[rows.experiment.eq(experiment)].set_index("metric") if not rows.empty else pd.DataFrame()
        pf = by_metric.loc[METRICS[0]] if METRICS[0] in by_metric.index else None
        selected = term_rows.loc[term_rows.experiment.eq(experiment)]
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
            table.loc["E_Pf mean (log10) [AL / NH]", label] = "−∞ present; <2 finite pairs"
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

nbf.write(boot, boot_path)
print(f"Updated {boot_path} ({len(boot.cells)} cells).")
