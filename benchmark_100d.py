"""Time repeat AK-MCS-EFF updates on the frozen first 100D design, outside the experiment."""
import argparse
import json
import math
from statistics import median
from time import perf_counter

from threadpoolctl import threadpool_limits

from experiments import repetition_config
from pipeline import factory, prepare
from run import comparison_config


def measure_step(pipeline, cfg, x):
    start = perf_counter()
    acquisition = factory(cfg['acquisition'], pipeline.model)
    metrics = pipeline.evaluator.evaluate(pipeline.model, acquisition, len(x))
    evaluated = perf_counter()
    point, score, index = pipeline.selector.select_with_index(
        pipeline.adaptive_population, acquisition, x, pipeline.problem)
    y = pipeline.problem.g(point)
    end = perf_counter()
    return (metrics, point, score, index, y,
            dict(evaluation=evaluated-start, selection=end-evaluated, total=end-start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--population', type=int, default=16384)
    parser.add_argument('--compare-gpu', action='store_true',
                        help='Compare bulk CUDA moments against the original CUDA/SciPy path on each fitted model')
    args = parser.parse_args()
    if args.compare_gpu and (args.device != 'cuda' or args.population < 256):
        parser.error('--compare-gpu requires CUDA and at least 256 population points')
    cfg = repetition_config(comparison_config('AK-MCS-EFF', 100), 0)
    cfg['evaluation']['integration_size'] = cfg['sampling']['pool_size'] = args.population
    cfg['metamodel']['kernel_device'] = args.device
    if not args.compare_gpu:
        cfg['metamodel']['optimize'] = False
    pipeline = prepare(cfg, 'reference')
    if args.compare_gpu and not pipeline.model.cuda_bulk_moments:
        parser.error('--compare-gpu requires the Linux CUDA/Triton backend')
    X = list(pipeline.initial_points)
    Y = [pipeline.problem.g(x) for x in X]
    measured = []
    baseline = []
    decisions = []
    with threadpool_limits(limits=1, user_api='blas'):
        for iteration in range(6):
            start = perf_counter()
            pipeline.model.fit(X, Y)
            fitted = perf_counter()
            if args.compare_gpu:
                results = {}
                for bulk in ((False, True) if iteration % 2 == 0 else (True, False)):
                    pipeline.model.cuda_bulk_moments = bulk
                    results[bulk] = measure_step(pipeline, cfg, X)
                old, _, old_score, old_index, _, old_time = results[False]
                result = results[True]
                if iteration:
                    baseline.append(old_time['total'] + fitted-start)
            else:
                result = measure_step(pipeline, cfg, X)
            metrics, point, score, index, y, timing = result
            if args.compare_gpu and (
                    old_index != index or old['stop_reason'] != metrics['stop_reason'] or
                    old['pf_surrogate'] != metrics['pf_surrogate'] or
                    not math.isclose(old_score, score, rel_tol=1e-9, abs_tol=1e-11) or
                    not math.isclose(old['population_max_eff'], metrics['population_max_eff'],
                                     rel_tol=1e-9, abs_tol=1e-11)):
                raise RuntimeError(f'GPU comparison disagreed at {len(X)} training points')
            X.append(point)
            Y.append(y)
            decisions.append(dict(candidate_index=index, selected_score=score, pf=metrics['pf_surrogate'],
                                  max_eff=metrics['population_max_eff'], stop=metrics['stop_reason']))
            if iteration:
                timing['fit'] = fitted-start
                timing['total'] += timing['fit']
                measured.append(timing)
    comparison = {} if not baseline else dict(original_seconds=median(baseline),
        speedup=median(baseline)/median(r['total'] for r in measured))
    print(json.dumps(dict(device=args.device, population=args.population, measured_rounds=len(measured), **comparison,
                          median_seconds={k: median(r[k] for r in measured) for k in measured[0]},
                          decisions=decisions), indent=2))


if __name__ == '__main__':
    main()
