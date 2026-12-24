"""Command-line entry point; components and the AL loop live in pipeline.py."""
import argparse
import json
import sys
from pathlib import Path

from metamodels import list_metamodels
from pipeline import DEFAULT_CONFIG, ROOT, execute, prepare_runs, read_config


COMPARISON_METHODS = ('AK-MCS-EFF', 'AK-MCS-U', 'AK-MCS-C2', 'ABSVR-Epsilon',
                      'ABSVR-SSIS-Epsilon')


def comparison_config(method, dimension):
    if method not in COMPARISON_METHODS or dimension not in (2, 100):
        raise ValueError('Choose one of the five comparison methods and dimension 2 or 100')
    subdir = 'rastrigin_100d' if dimension == 100 else 'rastrigin_2d'
    suffix = '-Rastrigin_100' if dimension == 100 else ('-final' if method.startswith('ABSVR') else '')
    cfg = read_config(ROOT / 'configs' / subdir / f'{method}{suffix}.yaml')
    size = 10 if dimension == 2 else 50
    population = 60_000 if dimension == 2 else 1_000_000
    cfg.update(seed=20261015, repetitions=30, mode='paired',
               output=f'runs/comparison_v1/rastrigin{dimension}d/{method}')
    cfg['problem'] = dict(factory='g:Problem', type='rastrigin', dimension=dimension,
                          threshold=10 if dimension == 2 else 150, search_bound=None)
    cfg['initial_design'] = dict(size=size, seed=20261026, method='optimal_lhd',
                                 input_file=f'designs/rastrigin{dimension}d_olhd30.npz')
    cfg['metamodel']['kernel_device'] = 'cpu' if dimension == 2 else 'cuda'
    if dimension == 100:
        cfg['metamodel'].update(kernel='additive', isotropic=True)
        cfg['problem']['factory'] = 'g:ArrayNormalProblem'
        cfg['sample_storage'] = 'seeded_problem_sample'
    if method == 'ABSVR-SSIS-Epsilon':
        cfg['sampling']['level_size'] = population
        cfg['evaluation'] = dict(factory='evaluation:SSISEvaluation', stop=cfg.pop('stop'),
                                 max_true_calls=cfg.pop('max_true_calls'))
    else:
        cfg['sampling']['pool_size'] = population
    cfg['evaluation'].update(integration_size=population, max_true_calls=600)
    return cfg


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a configured adaptive-learning method")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config", default=str(DEFAULT_CONFIG))
    source.add_argument("--comparison", choices=COMPARISON_METHODS)
    parser.add_argument("--dimension", type=int, choices=(2, 100))
    parser.add_argument("--mode", choices=["reference", "nh", "paired"], default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--resume", action="store_true", help="Resume a repeated experiment")
    parser.add_argument("--resume-from", help="Reuse observations from an earlier experiment directory")
    parser.add_argument("--list-metamodels", action="store_true")
    parser.add_argument("--check-config", action="store_true",
                        help="Validate requested modes without fitting or calling true g")
    parser.add_argument("--list-papers", action="store_true")
    parser.add_argument("--paper", default=None, help="Print a specification, e.g. P16")
    args = parser.parse_args(argv)

    if args.list_metamodels:
        print(json.dumps(list_metamodels(), indent=2))
        return
    if args.list_papers or args.paper:
        papers = read_config(ROOT / "papers.yaml")["profiles"]
        if args.list_papers:
            for row in papers:
                print(row["id"], row["name"], row["implementation"]["status"])
        else:
            found = next((row for row in papers if row["id"] == args.paper), None)
            if found is None:
                parser.error("Unknown paper id")
            print(json.dumps(found, ensure_ascii=False, indent=2))
        return

    if bool(args.comparison) != bool(args.dimension):
        parser.error('--comparison and --dimension must be supplied together')
    cfg = (comparison_config(args.comparison, args.dimension) if args.comparison
           else read_config(args.config))
    if cfg.get('sampling', {}).get('factory') == 'sampling_ssis:SSISSampler':
        from run_ssis import run_config
        return run_config(cfg, args)
    mode = args.mode or cfg["mode"]
    from experiments import repeat, repetition_config
    if args.check_config:
        pipelines = prepare_runs(repetition_config(cfg, 0), mode)
        print(json.dumps({
            "valid": True,
            "runs": {name: {"model": type(pipeline.model).__name__,
                            "capabilities": sorted(pipeline.model.capabilities)}
                     for name, pipeline in pipelines.items()}
        }))
        return
    if 'repetitions' in cfg or args.resume:
        repeat(cfg, mode, Path(args.output or cfg['output']),
               resume=args.resume, source=args.resume_from)
    else:
        execute(cfg, mode, Path(args.output or cfg["output"]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

