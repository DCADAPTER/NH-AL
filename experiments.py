"""Sequential repeated runs with reusable true-function observations."""
import copy
import json
import math
import os
import time
from pathlib import Path
from uuid import uuid4

from metamodels.base import integer
from pipeline import prepare_runs


def repetition_config(cfg, index):
    integer(cfg.get('repetitions', 1), 'repetitions')
    result = copy.deepcopy(cfg)
    result.pop('repetitions', None)
    offset = index * 100_000
    result['seed'] = int(cfg['seed']) + offset
    design = result['initial_design']
    design['seed'] = int(cfg['initial_design'].get('seed', int(cfg['seed'])+11)) + offset
    if 'seed' in result['metamodel']:
        result['metamodel']['seed'] += offset
    if 'response_seed' in result['problem']:
        result['problem']['response_seed'] += offset
    return result


def save_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    # Windows indexers can briefly hold the destination without FILE_SHARE_DELETE.
    for attempt in range(6):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if os.name != 'nt' or attempt == 5:
                raise
            time.sleep(0.05 * 2**attempt)


def observations(path):
    """Only a complete successful prefix is reusable; tolerate a torn final line."""
    if not path.exists():
        return []
    lines = path.read_text(encoding='utf-8').splitlines()
    rows = []
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines)-1:
                break
            raise
        if row['status'] != 'ok':
            if i != len(lines)-1:
                raise ValueError(f'Nonterminal failed observation in {path}')
            break
        if row['cumulative_calls'] != len(rows)+1 or not math.isfinite(row['y']):
            raise ValueError(f'Invalid observation in {path}')
        rows.append(row)
    return rows


def budget_extension(previous, current):
    """Allow only a new budget-only stop policy over identical experiment inputs."""
    previous, current = copy.deepcopy(previous), copy.deepcopy(current)
    for config in (previous, current):
        config.pop('output', None)
        config.pop('repetitions', None)
    old_stop = previous.get('evaluation', previous)['stop']
    new_stop = current.get('evaluation', current)['stop']
    if old_stop.get('budget_only', False) or new_stop.get('budget_only') is not True:
        return False
    new_stop.pop('budget_only')
    return previous == current


def resume_compatible(previous, current):
    """Allow resume when configs match or only optimize_every / max_true_calls changed."""
    previous, current = copy.deepcopy(previous), copy.deepcopy(current)
    for config in (previous, current):
        config.pop('output', None)
        config.pop('repetitions', None)
    if previous == current:
        return True
    prev_m, curr_m = previous.get('metamodel'), current.get('metamodel')
    if (isinstance(prev_m, dict) and isinstance(curr_m, dict)
            and prev_m.get('optimize', True) and curr_m.get('optimize', True)):
        prev_m.pop('optimize_every', None)
        curr_m.pop('optimize_every', None)
    if 'max_true_calls' in previous and 'max_true_calls' in current:
        previous.pop('max_true_calls')
        current.pop('max_true_calls')
    prev_e, curr_e = previous.get('evaluation'), current.get('evaluation')
    if (isinstance(prev_e, dict) and isinstance(curr_e, dict)
            and 'max_true_calls' in prev_e and 'max_true_calls' in curr_e):
        prev_e.pop('max_true_calls')
        curr_e.pop('max_true_calls')
    return previous == current


def longer_observations(first, second):
    for a, b in zip(first, second):
        if any(a[k] != b[k] for k in ('x', 'y', 'iteration', 'role')):
            raise ValueError('Conflicting resume observations')
    return first if len(first) >= len(second) else second


def kriging_checkpoint_ready(folder, pipeline, replay):
    """Resume a fixed-population comparison only at a complete observation boundary."""
    cfg = pipeline.config
    if (cfg.get('sample_storage') != 'seeded_problem_sample' or
            cfg['problem'].get('factory') != 'g:ArrayNormalProblem' or
            cfg['evaluation'].get('factory') != 'evaluation:PluginMCEvaluation' or
            cfg['evaluation']['stop']['factory'] not in
            ('stop.AK-MCS-EFF:Stop', 'stop.AK-MCS-U:Stop', 'stop.AK-MCS-C2:Stop') or
            (folder/'mc_population.json').exists()):
        return False
    initial = len(pipeline.initial_points)
    try:
        def rows(name):
            return [json.loads(line) for line in (folder/name).read_text(encoding='utf-8').splitlines()]
        selections = rows('selection.jsonl')
        evaluations = rows('evaluation.jsonl')
        if not selections or len(selections) != len(replay) - initial:
            return False
        if len(evaluations) == len(selections) + 1 and evaluations[-1]['n_true_calls'] == len(replay):
            evaluations.pop()  # The pipeline reevaluates the pending iteration.
        return (len(evaluations) == len(selections) and rows('g_calls.jsonl') == replay and
                all(ev['iteration'] == sel['iteration'] == i and ev['n_true_calls'] == initial+i
                    and ev['population_size'] == cfg['evaluation']['integration_size']
                    and ev['model_snapshot'] == sel['snapshot'] and ev['training_log']['theta']
                    and sel['x_selected'] == call['x'] and call['iteration'] == i+1
                    and call['role'] == 'selected'
                    for i, (ev, sel, call) in enumerate(zip(evaluations, selections, replay[initial:]))))
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        return False


def completed_summary(target, cfg, mode):
    summary = json.loads((target/'summary.json').read_text(encoding='utf-8'))
    design = cfg['initial_design']
    if str(design.get('input_file', '')).endswith('.npz'):
        import numpy as np
        effective = json.loads((target/'effective_config.json').read_text(encoding='utf-8'))
        recorded = json.loads((target/'initial_design.json').read_text(encoding='utf-8'))
        with np.load(design['input_file'], allow_pickle=False) as archive:
            points = archive[str(design['seed'])]
        if (effective['seed'] != cfg['seed'] or summary['mode'] != mode
                or not np.array_equal(recorded['X'], points)):
            raise ValueError(f'Completed repetition has a different seed, mode or initial design: {target}')
    return summary


def repeat(cfg, mode, out, resume=False, source=None):
    count = integer(cfg.get('repetitions', 1), 'repetitions')
    out = Path(out)
    baseline = repetition_config(cfg, 0)
    baseline.pop('output', None)
    baseline['mode'] = mode
    manifest = out/'experiment.json'
    source = Path(source) if source is not None else None
    if source is not None:
        if source.resolve() == out.resolve():
            raise ValueError('Resume source and output must differ')
        old_manifest = source/'experiment.json'
        if not old_manifest.exists() or not budget_extension(
                json.loads(old_manifest.read_text(encoding='utf-8')), baseline):
            raise ValueError('Resume source is not the matching pre-budget experiment')
    if out.exists():
        if not resume:
            raise FileExistsError('Output exists; use --resume or a new output directory')
        if not manifest.exists() or not resume_compatible(
                json.loads(manifest.read_text(encoding='utf-8')), baseline):
            raise ValueError('Resume configuration differs; only repetitions/output may change')
    # Paired preflight before creating output or calling g.
    first = prepare_runs(repetition_config(cfg, 0), mode)
    out.mkdir(parents=True, exist_ok=True)
    if not manifest.exists():
        save_json(manifest, baseline)
    summaries = []
    for i in range(count):
        pipelines = first if i == 0 else prepare_runs(repetition_config(cfg, i), mode)
        first = None
        folder = out/f'rep_{i+1:03d}'
        folder.mkdir(exist_ok=True)
        for name, pipeline in pipelines.items():
            target = folder/name
            completed = target/'summary.json'
            if completed.exists():
                summary = completed_summary(target, pipeline.config, name)
                print(f'[skip] {target}', flush=True)
            else:
                saved = folder/f'.{name}_replay.json'
                replay = json.loads(saved.read_text(encoding='utf-8')) if saved.exists() else []
                fast_source = None
                source_run = source/f'rep_{i+1:03d}'/name if source is not None else None
                source_rows = observations(source_run/'g_calls.jsonl') if source_run is not None else []
                replay = longer_observations(replay, source_rows)
                archived = None
                if target.exists():
                    current = observations(target/'g_calls.jsonl')
                    replay = longer_observations(replay, current)
                    # Durable replay survives another interruption while rebuilding a prefix.
                    save_json(saved, replay)
                    archived = target.rename(folder/f'.{name}_interrupted_{uuid4().hex[:12]}')
                factory_name = pipeline.config['metamodel'].get('factory')
                if replay and factory_name in (
                        'metamodels.bayesian_svr:BayesianSVR',
                        'metamodels.ordinary_kriging:OrdinaryKriging'):
                    candidates = ([archived] if archived is not None else []) + list(folder.glob(f'.{name}_interrupted_*'))
                    new_opt_every = int(pipeline.config['metamodel'].get('optimize_every', 1))
                    for candidate in candidates:
                        if not ((candidate/'evaluation.jsonl').exists() and
                                (candidate/'selection.jsonl').exists() and
                                (candidate/'effective_config.json').exists() and
                                observations(candidate/'g_calls.jsonl') == replay):
                            continue
                        if factory_name == 'metamodels.ordinary_kriging:OrdinaryKriging':
                            old_cfg = json.loads((candidate/'effective_config.json').read_text(encoding='utf-8'))
                            old_opt_every = int(old_cfg.get('metamodel', {}).get('optimize_every', 1))
                            if old_opt_every == new_opt_every and not (
                                    old_cfg == dict(pipeline.config, mode=name) and
                                    kriging_checkpoint_ready(candidate, pipeline, replay)):
                                continue
                        fast_source = candidate
                        break
                if (fast_source is None and source_run is not None and replay == source_rows and
                        (source_run/'evaluation.jsonl').exists() and
                        (source_run/'selection.jsonl').exists() and
                        (source_run/'selection.jsonl').stat().st_size):
                    fast_source = source_run
                action = 'restore checkpoint at' if fast_source is not None else 'reuse'
                print(f'[run {i+1}/{count}] {name}; {action} {len(replay)} g calls', flush=True)
                summary = pipeline.run(target, replay=replay, resume_from=fast_source)
            summaries.append(dict(repetition=i+1, seed=pipeline.config['seed'],
                                  output=str(target), summary=summary))
        save_json(out/'results.json', summaries)
    return summaries
