"""Prepare and run the 30 paired Rastrigin repetitions from the repository root."""
import argparse
import hashlib
import json
import platform
import random
import shutil
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np

from evaluation import _mc_metrics
from experiments import observations, repetition_config, save_json
from g import Problem
from initial_design import initial_design
from metamodels import create_metamodel
from pipeline import factory, sample_recipe, write_training
from run import COMPARISON_METHODS, comparison_config, main as run


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def legacy_match(source, cfg, mode, points):
    """Require saved inputs, numerical settings and evidence of the requested backend."""
    if not (source/'summary.json').is_file():
        return False
    old = read(source/'effective_config.json')
    problem = dict(old['problem'])
    problem.setdefault('threshold', 10)
    if cfg['problem']['factory'] == 'g:ArrayNormalProblem' and problem['factory'] == 'g:Problem':
        problem['factory'] = 'g:ArrayNormalProblem'
    if (problem != cfg['problem'] or old['seed'] != cfg['seed'] or
            old.get('mode', mode) != mode or old['sampling'] != cfg['sampling'] or
            old['acquisition'] != cfg['acquisition'] or
            (mode == 'nh' and old['nh'] != cfg['nh'])):
        return False
    model = dict(old['metamodel'])
    model.setdefault('kernel_device', 'cpu')
    expected = dict(cfg['metamodel'])
    if expected['kernel_device'] == 'cuda':
        with (source/'evaluation.jsonl').open(encoding='utf-8') as stream:
            logs = [json.loads(line)['training_log'] for line in stream]
        if not logs or not all(str(log.get('kernel_device', log.get('device', ''))).startswith('cuda')
                               and len(set(log['theta'])) == 1 for log in logs):
            return False
        model['kernel_device'] = 'cuda'
        if model['factory'] == 'metamodels.bayesian_svr_cuda:BayesianSVRCUDA':
            model['factory'] = 'metamodels.bayesian_svr:BayesianSVR'
            model.pop('cuda_device', None)
            # Prediction block size changes memory use without changing the fitted equations.
            model['batch_size'] = expected['batch_size']
    if 'evaluation' in old:
        expected.setdefault('seed', cfg['seed'])
        evaluation = old['evaluation']
    else:
        evaluation = dict(factory='evaluation:SSISEvaluation', stop=old['stop'],
                          max_true_calls=old['max_true_calls'],
                          integration_size=cfg['evaluation']['integration_size'])
    return (model == expected and evaluation == cfg['evaluation'] and
            read(source/'initial_design.json')['X'] == points)


def import_run(source, target, cfg, points, metadata):
    """Publish the copy only after checking observations and finishing the holdout rows."""
    summary = read(source/'summary.json')
    calls = observations(source/'g_calls.jsonl')
    X = [r['x'] for r in calls]
    Y = [r['y'] for r in calls]
    problem = factory(cfg['problem'], cfg['problem'])
    if (len(calls) != summary['n_true_calls'] or X[:len(points)] != points or
            not all(r['role'] == 'initial' for r in calls[:len(points)]) or
            not np.allclose(Y, [problem.g(x) for x in X], rtol=0, atol=1e-10)):
        raise ValueError(f'Inconsistent observation history in {source}')
    ssis = cfg['evaluation']['factory'] == 'evaluation:SSISEvaluation'
    holdout_size = cfg['evaluation']['integration_size']
    integration = (np.asarray(problem.sample(random.Random(cfg['seed']+22), holdout_size))
                   if ssis else None)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp)/target.name
        stage.mkdir()
        for name in ('effective_config.json', 'g_calls.jsonl', 'fixed_samples.json'):
            if (source/name).exists():
                shutil.copyfile(source/name, stage/name)
        save_json(stage/'initial_design.json', dict(metadata, X=points, Y=Y[:len(points)]))
        write_training(stage, X, Y, problem.d)
        if ssis or (cfg.get('sample_storage') and not (stage/'fixed_samples.json').exists()):
            save_json(stage/'fixed_samples.json', sample_recipe(cfg))
        snapshots = {}
        with (source/'evaluation.jsonl').open(encoding='utf-8') as rows, (stage/'evaluation.jsonl').open('w', encoding='utf-8') as output:
            for line in rows:
                row = json.loads(line)
                if ssis:
                    n = row['n_true_calls']
                    model = create_metamodel(dict(cfg['metamodel'], **row['training_log']['replay_parameters']))
                    model.fit(X[:n], Y[:n])
                    row['pf_holdout'] = _mc_metrics(model, integration)['pf_surrogate']
                    if row['phase'] == 'learning':
                        snapshots[(row['iteration'], row['level'])] = row['model_snapshot']
                        row['level_complete'] = row['stop']
                        row['stop'] = row['converged'] = row['level_complete'] and row['threshold'] == 0
                        if row.get('maximum_error') is not None and not np.isfinite(row['maximum_error']):
                            row['maximum_error'] = None
                    else:
                        row['stop'] = True
                        row.setdefault('evaluation_seconds', None)
                        if row['stop_reason'] == 'max_true_calls':
                            row['stop_reason'] = 'budget_exhausted'
                else:
                    if row.get('population_mode') != 'holdout' or row['population_size'] != holdout_size:
                        raise ValueError(f'Historical integration population differs in {source}')
                    row['pf_holdout'] = row['pf_surrogate']
                row['holdout_size'] = holdout_size
                output.write(json.dumps(row, allow_nan=False)+'\n')
        if row['n_true_calls'] != len(X) or not row['stop']:
            raise ValueError(f'Missing terminal evaluation in {source}')
        summary.update(final=row, n_selected=len(X)-len(points), reused_from=str(source),
                       target=problem.target, profile=cfg['profile'])
        if ssis:
            with (source/'selection.jsonl').open(encoding='utf-8') as rows, (stage/'selection.jsonl').open('w', encoding='utf-8') as output:
                for line in rows:
                    selection = json.loads(line)
                    selection.update(x_selected=selection['x'], x_selected_batch=[selection['x']],
                                     snapshot=snapshots[selection['iteration'], selection['level']],
                                     sampling_seconds=selection['selection_seconds'])
                    selection['pseudo_errors'] = [v if v is None or np.isfinite(v) else None
                                                  for v in selection['pseudo_errors']]
                    output.write(json.dumps(selection, allow_nan=False)+'\n')
        else:
            shutil.copyfile(source/'selection.jsonl', stage/'selection.jsonl')
        save_json(stage/'summary.json', summary)
        stage.rename(target)


def prepare_method(method, dimension):
    cfg = comparison_config(method, dimension)
    root = Path(cfg['output'])
    baseline = repetition_config(cfg, 0)
    baseline.pop('output')
    manifest = root/'experiment.json'
    if manifest.exists() and read(manifest) != baseline:
        raise ValueError(f'Comparison config differs in {root}')
    root.mkdir(parents=True, exist_ok=True)
    if not manifest.exists():
        save_json(manifest, baseline)
    legacy_folder = 'Rastrigin10_A_5_c_5' if dimension == 2 else 'Rastrigin100_A_0_15_c_5'
    if method == 'ABSVR-SSIS-Epsilon' or (method == 'AK-MCS-U' and dimension == 100):
        legacy_folder = 'Misconditioned'
    legacy = Path('runs')/legacy_folder/(method if dimension == 2 else method+'-Rastrigin100')
    for i in range(cfg['repetitions']):
        one = repetition_config(cfg, i)
        points, metadata = initial_design(one['initial_design'], Problem(one['problem']), one['seed'], [])
        rep = f'rep_{i+1:03d}'
        for mode in ('reference', 'nh'):
            target = root/rep/mode
            source = legacy/rep/mode
            if not target.exists() and legacy_match(source, one, mode, points):
                print(f'[reuse] {source}', flush=True)
                import_run(source, target, one, points, metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dimension', type=int, choices=(2, 100))
    parser.add_argument('--method', choices=COMPARISON_METHODS)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    for method in ([args.method] if args.method else COMPARISON_METHODS):
        cfg = comparison_config(method, args.dimension)
        if args.dimension == 100 and not args.prepare_only:
            create_metamodel(cfg['metamodel'])  # Check CUDA before creating a run.
        prepare_method(method, args.dimension)
        root = Path(cfg['output'])
        code = hashlib.sha256()
        for folder in (Path('.'), Path('metamodels'), Path('stop')):
            for path in sorted(folder.glob('*.py')):
                code.update(path.as_posix().encode() + b'\0' + path.read_bytes())
        runtime = dict(python=platform.python_version(), platform=platform.platform(),
                       packages={k: version(k) for k in ('numpy', 'scipy', 'torch')},
                       code_sha256=code.hexdigest(), design_file_sha256=hashlib.sha256(
                           Path(cfg['initial_design']['input_file']).read_bytes()).hexdigest())
        if args.dimension == 100 and not args.prepare_only:
            import torch
            runtime.update(gpu=torch.cuda.get_device_name(), cuda_runtime=torch.version.cuda)
        save_json(root/f"runtime_{code.hexdigest()[:12]}.json", runtime)
        if not args.prepare_only:
            run(['--comparison', method, '--dimension', str(args.dimension), '--resume'])


if __name__ == '__main__':
    main()
