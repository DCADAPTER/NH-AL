"""Subset-level orchestration for ABSVR-SSIS on the shared reliability problem."""
import argparse
import json
import random
import shutil
import time
from pathlib import Path
from uuid import uuid4

import numpy as np

from g import Evaluator
from adaptive_ssis import SSISLearningFunction
from experiments import budget_extension, completed_summary, longer_observations, observations, repetition_config, resume_compatible, save_json
from initial_design import initial_design
from metamodels import create_metamodel
from metamodels.bayesian_svr import BayesianSVR
from pipeline import factory, read_config, sample_recipe, write_training


def evaluation_config(cfg):
    if 'evaluation' in cfg:
        return cfg['evaluation']
    return dict(factory='evaluation:SSISEvaluation', stop=cfg['stop'],
                max_true_calls=cfg['max_true_calls'])


def validate(cfg, model=None):
    if cfg['problem'].get('truncation_sigma') is not None or cfg['problem'].get('search_bound') is not None:
        raise ValueError('SSIS needs an untruncated standard-normal problem')
    model_cfg = cfg['metamodel']
    if model is None:
        model = create_metamodel(model_cfg)
    if not isinstance(model, BayesianSVR):
        raise ValueError('SSIS requires the BayesianSVR metamodel plugin')
    if model_cfg.get('loss') not in ('least_squares', 'epsilon_squared'):
        raise ValueError('SSIS BSVR loss must be least_squares or epsilon_squared')
    if model_cfg['loss'] == 'epsilon_squared' and float(model_cfg.get('epsilon', 0)) <= 0:
        raise ValueError('epsilon_squared requires epsilon > 0')
    p0 = float(cfg['sampling']['p0'])
    n = int(cfg['sampling']['level_size'])
    if not 0 < p0 < 1 or n*p0 < 3 or int(cfg['sampling']['is_size']) < 1:
        raise ValueError('Require 0<p0<1, at least three level seeds, and positive IS size')
    if int(cfg['initial_design']['size']) < 2:
        raise ValueError('SSIS initial design requires at least two points')
    evaluation = evaluation_config(cfg)
    if int(evaluation['max_true_calls']) < int(cfg['initial_design']['size']):
        raise ValueError('True-call cap is smaller than initial design')
    if 'integration_size' in evaluation and int(evaluation['integration_size']) < 1:
        raise ValueError('integration_size must be positive')
    problem_spec = {'factory': 'g:Problem', **cfg['problem']}
    return factory(problem_spec, problem_spec)


def _fast_resume_rows(source, cfg, replay, mode):
    """A completed level-one selection is enough to restore SSIS state."""
    if mode not in ('reference', 'nh'):
        return None
    try:
        source = Path(source)
        previous = json.loads((source/'effective_config.json').read_text(encoding='utf-8'))
        previous.setdefault('mode', mode)
        current = dict(cfg, mode=mode)
        ignore = ('output', 'repetitions', 'nh') if mode == 'reference' else ('output', 'repetitions')
        for key in ignore:
            previous.pop(key, None)
            current.pop(key, None)
        if not resume_compatible(previous, current) and not budget_extension(previous, current):
            return None
        calls = observations(source/'g_calls.jsonl')
        if calls != list(replay):
            return None
        selections = [json.loads(line) for line in
                      (source/'selection.jsonl').read_text(encoding='utf-8').splitlines()]
        evaluations = [json.loads(line) for line in
                       (source/'evaluation.jsonl').read_text(encoding='utf-8').splitlines()]
        if evaluations and evaluations[-1]['phase'] == 'final_is':
            evaluations.pop()
        n_initial = int(cfg['initial_design']['size'])
        if (len(calls) != n_initial+len(selections) or not selections or
                len(evaluations) not in (len(selections), len(selections)+1) or
                any(row.get('mode', 'reference') != mode for row in selections) or
                any(row['level'] != 1 for row in selections+evaluations) or
                any(row['phase'] != 'learning' for row in evaluations) or
                selections[-1]['n_true_calls'] != len(calls)):
            return None
        if mode == 'nh':
            state = json.loads((source/'nh_rng.json').read_text(encoding='utf-8'))
            if state['selections'] != len(selections):
                return None
        return calls, selections, evaluations
    except (OSError, ValueError, KeyError, TypeError):
        return None


def run_one(cfg, out, mode='reference', replay=(), resume_from=None):
    started = time.perf_counter()
    model = create_metamodel(cfg['metamodel'])
    problem = validate(cfg, model)
    eval_cfg = evaluation_config(cfg)
    seed = int(cfg['seed'])
    integration = (np.asarray(problem.sample(random.Random(seed+22), eval_cfg['integration_size']))
                   if 'integration_size' in eval_cfg else None)
    evaluator = factory(eval_cfg, eval_cfg, integration)
    stopper = evaluator.stop_plugin
    out = Path(out)
    saved = (_fast_resume_rows(resume_from, cfg, replay, mode)
             if resume_from is not None else None)
    if resume_from is not None and saved is None:
        raise ValueError('SSIS fast-resume source is incomplete or incompatible')
    if saved is None:
        out.mkdir(parents=True, exist_ok=False)
    else:
        shutil.copytree(resume_from, out)
        (out/'summary.json').unlink(missing_ok=True)
    save_json(out/'effective_config.json', dict(cfg, mode=mode))
    rng = np.random.default_rng(seed)
    oracle = Evaluator(problem, out/'g_calls.jsonl', replay=() if saved else replay)
    points, design_meta = initial_design(cfg['initial_design'], problem, seed, [])
    design = dict(design_meta, X=points)
    if saved is None:
        save_json(out/'initial_design.json', design)
        X = np.asarray(points)
        Y = np.asarray([oracle.evaluate(x, 0, 'initial') for x in points])
    else:
        calls, selections, evaluations = saved
        if [row['x'] for row in calls[:len(points)]] != points:
            raise ValueError('SSIS checkpoint initial coordinates differ')
        X = np.asarray([row['x'] for row in calls])
        Y = np.asarray([row['y'] for row in calls])
        oracle.cache = {tuple(row['x']): row['y'] for row in calls}
        oracle.n_calls = len(calls)
        oracle.total_seconds = sum(row['seconds'] for row in calls)
        (out/'evaluation.jsonl').write_text(
            ''.join(json.dumps(row)+'\n' for row in evaluations[:len(selections)]), encoding='utf-8')
    save_json(out/'initial_design.json', dict(design, Y=Y[:len(points)].tolist()))
    if integration is not None:
        save_json(out/'fixed_samples.json', sample_recipe(cfg))
    # Match the independent adaptive pool RNG stream in the common pipeline.
    candidates = np.asarray(problem.sample(random.Random(seed+55), cfg['sampling']['level_size']))
    portfolio = factory(cfg['acquisition'], cfg['acquisition'])
    sampler = factory(cfg['sampling'], cfg['sampling'])
    refiner = factory(cfg['nh'], cfg['nh']) if mode == 'nh' else None
    nh_rng = random.Random(seed+77)
    p0 = float(cfg['sampling']['p0'])
    level, iteration = 1, 0
    reason = 'max_true_calls'
    history = []
    total_fit_seconds = 0.
    total_evaluation_seconds = 0.
    total_selection_seconds = 0.
    if saved is not None:
        iteration = len(selections)
        if mode == 'nh':
            state = json.loads((out/'nh_rng.json').read_text(encoding='utf-8'))['state']
            nh_rng.setstate((state[0], tuple(state[1]), state[2]))
        history = evaluations[:iteration]
        total_fit_seconds = sum(row['fit_seconds'] for row in history)
        total_evaluation_seconds = sum(row['evaluation_seconds'] for row in history)
        total_selection_seconds = sum(row['selection_seconds'] for row in selections)
        portfolio.rewards = np.asarray(selections[-1]['rewards'], dtype=float)
        stopper.prediction_errors = [row['relative_prediction_error'] for row in selections]
        stopper.probabilities = [row['fraction'] for row in history]
        for _ in selections:
            rng.choice(len(candidates), min(len(candidates), portfolio.max_points), replace=False)
        log = history[-1]['training_log']
        model.response_scale = log['response_scale']
        parameters = [*log['theta'], log['regularization_lambda']]
        if log['loss'] == 'epsilon_squared':
            parameters.append(log['epsilon'])
        model._previous_parameters = np.log(parameters)
    while oracle.n_calls < int(eval_cfg['max_true_calls']):
        fit_start = time.perf_counter()
        model.fit(X, Y)
        fit_seconds = time.perf_counter()-fit_start
        total_fit_seconds += fit_seconds
        evaluation_start = time.perf_counter()
        mean, variance, metrics = evaluator.evaluate(model, candidates, level, p0)
        threshold = metrics['threshold']
        evaluation_seconds = time.perf_counter()-evaluation_start
        total_evaluation_seconds += evaluation_seconds
        row = {'phase': 'learning', 'iteration': iteration, 'level': level,
               'n_true_calls': oracle.n_calls,
               'fit_seconds': fit_seconds, 'evaluation_seconds': evaluation_seconds,
               'model_snapshot': model.snapshot,
               'model_capabilities': sorted(model.capabilities),
               'training_log': dict(model.training_log),
               'stop_plugin': eval_cfg['stop']['factory'], **metrics}
        history.append(row)
        with (out/'evaluation.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row)+'\n')
        if metrics['level_complete']:
            if threshold <= 0:
                reason = metrics['stop_reason']
                break
            seed_count = max(3, int(round(p0*len(candidates))))
            seeds = candidates[np.argsort(mean)[:seed_count]]
            candidates = sampler.conditional(model, seeds, threshold, len(candidates), rng)
            level += 1
            stopper.prediction_errors.clear()
            stopper.probabilities.clear()
            continue
        selection_start = time.perf_counter()
        selected, info = portfolio.select(model, X, Y, candidates, mean, variance, threshold, rng)
        point = candidates[selected].tolist()
        nh_info = None
        if refiner is not None:
            acquisition = SSISLearningFunction(model, info['learning_function'], threshold)
            proposals, nh_info = refiner.refine(point, acquisition, problem, nh_rng)
            used = {tuple(row) for row in X}
            eligible = [p for p in proposals if problem.admissible(p) and tuple(p) not in used]
            if eligible:
                point = min([point, *eligible], key=acquisition.energy)
        selection_seconds = time.perf_counter()-selection_start
        total_selection_seconds += selection_seconds
        observed = oracle.evaluate(point, iteration+1, 'selected')
        prediction, point_variance = model.predict_moments(np.asarray(point)[None, :])
        stopper.record_prediction(float(prediction[0]), observed)
        X, Y = np.vstack([X, point]), np.r_[Y, observed]
        with (out/'selection.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'iteration': iteration, 'level': level,
                                     'n_true_calls': oracle.n_calls, 'x': point,
                                     'x_selected': point, 'x_selected_batch': [point],
                                     'snapshot': model.snapshot, 'sampling_seconds': selection_seconds,
                                     'candidate_index': selected,
                                     'candidate_variance': float(point_variance[0]),
                                     'prediction': float(prediction[0]), 'y': observed,
                                     'mode': mode, 'x_reference': candidates[selected].tolist(),
                                     'nh_diagnostics': nh_info,
                                     'relative_prediction_error': stopper.prediction_errors[-1],
                                     'selection_seconds': selection_seconds,
                                     **info})+'\n')
        iteration += 1
        if mode == 'nh':
            save_json(out/'nh_rng.json', dict(selections=iteration, state=nh_rng.getstate()))
    # Refit after the last observation, including a budget-limited run.
    final_fit_start = time.perf_counter()
    model.fit(X, Y)
    final_fit_seconds = time.perf_counter()-final_fit_start
    total_fit_seconds += final_fit_seconds
    evaluation_start = time.perf_counter()
    metrics = evaluator.final(model, candidates, sampler, rng)
    evaluation_seconds = time.perf_counter() - evaluation_start
    total_evaluation_seconds += evaluation_seconds
    final_row = {'phase': 'final_is', 'iteration': iteration, 'level': level,
                 **metrics, 'n_true_calls': oracle.n_calls, 'stop': True,
                 'evaluation_seconds': evaluation_seconds,
                 'fit_seconds': final_fit_seconds, 'model_snapshot': model.snapshot,
                 'model_capabilities': sorted(model.capabilities),
                 'training_log': dict(model.training_log),
                 'stop_plugin': eval_cfg['stop']['factory'],
                 'stop_reason': 'budget_exhausted' if reason == 'max_true_calls' else reason,
                 'converged': reason != 'max_true_calls'}
    with (out/'evaluation.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(final_row)+'\n')
    method = ('ABSVR-SSIS-Epsilon' if cfg['metamodel']['loss'] == 'epsilon_squared'
              else 'ABSVR-SSIS-LS-adaptation')
    summary = {'method': method, 'paper_reproduction_verified': False,
               'mode': mode, 'profile': cfg.get('profile', 'metamodel_demo'), 'target': problem.target,
               'n_selected': oracle.n_calls-len(points), 'final': final_row,
               'replayed_true_calls': min(oracle.n_calls, len(replay)),
               'fast_resumed_true_calls': len(replay) if saved is not None else 0,
               'n_true_calls': oracle.n_calls, 'levels': level, 'stop_reason': reason,
               'converged': final_row['converged'], 'estimate': metrics['is_estimate'],
               'final_level_failure_fraction': metrics['conditional_failure_fraction'],
               'history_rows': len(history), 'fit_seconds': total_fit_seconds,
               'evaluation_seconds': total_evaluation_seconds,
               'selection_seconds': total_selection_seconds,
               'is_seconds': metrics['is_seconds'], 'true_seconds': oracle.total_seconds,
               'wall_seconds': time.perf_counter()-started}
    write_training(out, X, Y, problem.d)
    save_json(out/'summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description='Run ABSVR-SSIS')
    parser.add_argument('--config', default='configs/rastrigin_2d/ABSVR-SSIS-LS.yaml')
    parser.add_argument('--output')
    parser.add_argument('--mode', choices=('reference', 'nh', 'paired'))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--resume-from')
    parser.add_argument('--check-config', action='store_true')
    args = parser.parse_args(argv)
    return run_config(read_config(args.config), args)


def run_config(cfg, args):
    args.mode = args.mode or cfg.get('mode', 'reference')
    validate(cfg)
    modes = ('reference', 'nh') if args.mode == 'paired' else (args.mode,)
    if 'nh' in modes and 'nh' not in cfg:
        raise ValueError('NH mode requires an nh plugin in the SSIS config')
    if args.check_config:
        spec = evaluation_config(cfg)
        factory(spec, spec, None)
        for key in ('acquisition', 'sampling'):
            factory(cfg[key], cfg[key])
        if 'nh' in modes:
            factory(cfg['nh'], cfg['nh'])
        method = ('ABSVR-SSIS-Epsilon' if cfg['metamodel']['loss'] == 'epsilon_squared'
                  else 'ABSVR-SSIS-LS-adaptation')
        print(json.dumps({'valid': True, 'method': method,
                          'repetitions': cfg.get('repetitions', 1), 'modes': modes}))
        return
    root = Path(args.output or cfg['output'])
    count = int(cfg.get('repetitions', 1))
    if count < 1:
        raise ValueError('repetitions must be positive')
    baseline = repetition_config(cfg, 0)
    baseline.pop('output', None)
    baseline['mode'] = args.mode
    manifest = root/'experiment.json'
    source = Path(args.resume_from) if args.resume_from else None
    if source is not None:
        if source.resolve() == root.resolve():
            raise ValueError('Resume source and output must differ')
        old_manifest = source/'experiment.json'
        if not old_manifest.exists() or not budget_extension(
                json.loads(old_manifest.read_text(encoding='utf-8')), baseline):
            raise ValueError('Resume source is not the matching pre-budget experiment')
    if root.exists() and not args.resume:
        raise FileExistsError(f'Output exists: {root}; use --resume')
    if manifest.exists() and not resume_compatible(
            json.loads(manifest.read_text(encoding='utf-8')), baseline):
        raise ValueError('Resume configuration differs; only repetitions/output may change')
    if root.exists() and args.resume and not manifest.exists():
        # Adopt the original flat rep_NNN layout without discarding its observations.
        for i in range(count):
            folder = root/f'rep_{i+1:03d}'
            effective = folder/'effective_config.json'
            if not effective.exists():
                continue
            old = json.loads(effective.read_text(encoding='utf-8'))
            current = repetition_config(cfg, i)
            for key in ('output', 'repetitions', 'nh', 'mode'):
                old.pop(key, None)
                current.pop(key, None)
            if not resume_compatible(old, current):
                raise ValueError(f'Existing SSIS repetition differs from current config: {folder}')
            target = folder/'reference'
            target.mkdir(exist_ok=False)
            for item in list(folder.iterdir()):
                if item != target:
                    item.rename(target/item.name)
    root.mkdir(parents=True, exist_ok=True)
    if not manifest.exists():
        save_json(manifest, baseline)
    results = []
    for i in range(count):
        one = repetition_config(cfg, i)
        folder = root/f'rep_{i+1:03d}'
        folder.mkdir(exist_ok=True)
        for mode in modes:
            target = folder/mode
            if (target/'summary.json').exists():
                result = completed_summary(target, one, mode)
                print(f'[skip] {target}', flush=True)
            else:
                saved = folder/f'.{mode}_replay.json'
                replay = json.loads(saved.read_text(encoding='utf-8')) if saved.exists() else []
                source_run = source/f'rep_{i+1:03d}'/mode if source is not None else None
                source_rows = observations(source_run/'g_calls.jsonl') if source_run is not None else []
                replay = longer_observations(replay, source_rows)
                if target.exists():
                    current = observations(target/'g_calls.jsonl')
                    replay = longer_observations(replay, current)
                    save_json(saved, replay)
                    target.rename(folder/f'.{mode}_interrupted_{uuid4().hex[:12]}')
                fast_source = next((candidate for candidate in folder.glob(f'.{mode}_interrupted_*')
                                    if _fast_resume_rows(candidate, one, replay, mode) is not None), None)
                if (fast_source is None and source_run is not None and replay == source_rows and
                        _fast_resume_rows(source_run, one, replay, mode) is not None):
                    fast_source = source_run
                print(f'[run {i+1}/{count}] {mode}; reuse {len(replay)} g calls', flush=True)
                result = run_one(one, target, mode=mode, replay=replay, resume_from=fast_source)
            results.append({'repetition': i+1, 'seed': one['seed'],
                            'output': str(target), 'summary': result})
            save_json(root/'results.json', results)
            print(json.dumps({'repetition': i+1, 'mode': mode, 'n_calls': result['n_true_calls'],
                              'stop': result['stop_reason']}), flush=True)


if __name__ == '__main__':
    main()
