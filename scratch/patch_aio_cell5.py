import nbformat as nbf
from pathlib import Path

path = Path("notebooks/Analyze_all_in_one.ipynb")
nb = nbf.read(path, as_version=4)

cell5 = nb.cells[5].source
old_tail = '''if CACHE_MODE == "use_cache" or not refresh_names:
    print(f"캐시 갱신 비활성 (CACHE_MODE={CACHE_MODE!r}) — 기존 저장된 캐시만 사용합니다. (대상 실험 {len(discovered)}개)")
else:
    print(f"캐시 재검수/갱신 시작 (CACHE_MODE={CACHE_MODE!r}, force={REFRESH_FORCE}): {refresh_names}")
    for name in refresh_names:
        refresh_experiment(name)'''

new_tail = '''def build_cache_fingerprints():
    known = set()
    paths = sorted(SOURCE_DIR.glob("*/rep_*_metrics.json")) + sorted((OUTPUT_DIR / "pairs").glob("*/*.json"))
    for path in paths:
        cached = read_json(path)
        if "signature" in cached and "metrics" in cached:
            prob = problem_key(cached["signature"].get("truth", {}).get("problem", {}))
            known.add((pair_fingerprint(cached["signature"].get("runs", {})), prob))
    return known

def count_missing_pairs(name, known_caches):
    fp_files = ("effective_config.json", "evaluation.jsonl", "g_calls.jsonl", "initial_design.json")
    completed, missing = 0, 0
    for pair_folder in sorted((RUN_DIR / name).glob("rep_*")):
        if not all((pair_folder / mode / "summary.json").is_file() for mode in ("reference", "nh")):
            continue
        completed += 1
        prob = problem_key(read_json(pair_folder / "reference" / "effective_config.json")["problem"])
        fps = {mode: {f: file_hash(pair_folder / mode / f) for f in fp_files} for mode in ("reference", "nh")}
        if (pair_fingerprint(fps), prob) not in known_caches:
            missing += 1
    return completed, missing

if CACHE_MODE == "use_cache" or not refresh_names:
    print(f"캐시만 사용 (CACHE_MODE={CACHE_MODE!r}) — 재검수·신규 계산을 생략합니다. (대상 실험 {len(discovered)}개)")
elif CACHE_MODE == "check_missing":
    print(f"캐시 재검수 시작 (CACHE_MODE='check_missing'): 대상 {len(refresh_names)}개 실험")
    known_caches = build_cache_fingerprints()
    for name in refresh_names:
        completed, missing = count_missing_pairs(name, known_caches)
        if completed == 0:
            print(f"  SKIP {name}: 완료된 paired run 없음 (0 pairs)")
        elif missing == 0:
            print(f"  OK   {name}: 캐시 완비 ({completed}/{completed} pairs) — 재계산 스킵")
        else:
            print(f"  MISS {name}: 누락/변경 {missing}/{completed} pairs 감지 → 갱신 실행")
            refresh_experiment(name)
else:
    print(f"전체 강제 재계산 시작 (CACHE_MODE='recompute_all'): {refresh_names}")
    for name in refresh_names:
        refresh_experiment(name)'''

assert old_tail in cell5, "old_tail not found in Cell 5"
nb.cells[5].source = cell5.replace(old_tail, new_tail, 1)
nbf.write(nb, path)
print("Patched Analyze_all_in_one.ipynb Cell 5 cleanly.")
