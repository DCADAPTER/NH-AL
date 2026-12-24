import contextlib
import io
import json
from importlib.util import find_spec
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiments import observations, repeat, repetition_config
from g import Problem
from adaptive import BatchedPoolSelector
from adaptive_ssis import SSISLearningFunction
from g import ArrayNormalProblem
from initial_design import initial_design
from metamodels import create_metamodel
from metamodels.base import additive_rbf, torch_additive_rbf
from pipeline import prepare
from run import COMPARISON_METHODS, comparison_config
from run_ssis import run_one


class ComparisonTests(unittest.TestCase):
    def test_bulk_moments_match_scipy_and_keep_eff_selection(self):
        from metamodels.kriging_bulk import additive_tensor, compiled_kernel, predict_moments

        cfg = repetition_config(comparison_config('AK-MCS-EFF', 100), 0)
        cfg['metamodel'].update(kernel_device='cpu', optimize=False, batch_size=128)
        cfg['evaluation']['integration_size'] = cfg['sampling']['pool_size'] = 260
        p = prepare(cfg, 'reference')
        x = p.initial_points
        y = [p.problem.g(row) for row in x]
        for n in (50, 51):
            if n == 51:
                x = [*x, p.adaptive_population[0].tolist()]
                y = [*y, p.problem.g(x[-1])]
            p.model.fit(x, y)
            points = np.vstack((p.integration, x[:1]))
            expected = p.model.predict_moments(points)
            for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
                can_compile = device == 'cuda' and sys.platform == 'linux' and find_spec('triton') is not None
                kernel = compiled_kernel() if can_compile else additive_tensor
                actual = predict_moments(p.model, points, device, kernel)
                np.testing.assert_allclose(actual[0], expected[0], rtol=1e-11, atol=1e-9)
                np.testing.assert_allclose(actual[1], expected[1], rtol=1e-10, atol=1e-9)
                self.assertEqual(np.argmax(p.acquisition.score_from_moments(*expected)),
                                 np.argmax(p.acquisition.score_from_moments(*actual)))

    def test_kriging_checkpoint_skips_old_evaluations_and_preserves_trajectory(self):
        from evaluation import PluginMCEvaluation

        cfg = comparison_config('AK-MCS-EFF', 100)
        cfg['repetitions'] = 1
        cfg['metamodel'].update(kernel_device='cpu', optimize_every=2)
        cfg['sampling']['pool_size'] = 64
        cfg['evaluation'].update(integration_size=64, max_true_calls=54)
        cfg['nh'].update(steps=1, max_paths=1)
        evaluate = PluginMCEvaluation.evaluate
        for mode in ('reference', 'nh'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp:
                clean, resumed = Path(temp)/'clean', Path(temp)/'resumed'
                repeat(cfg, mode, clean)
                def interrupt(evaluator, model, acquisition, n_calls):
                    if n_calls == 52:
                        raise RuntimeError('interrupt evaluation')
                    return evaluate(evaluator, model, acquisition, n_calls)
                with patch.object(PluginMCEvaluation, 'evaluate', interrupt), self.assertRaises(RuntimeError):
                    repeat(cfg, mode, resumed)
                with patch.object(PluginMCEvaluation, 'evaluate', autospec=True, side_effect=evaluate) as calls:
                    result = repeat(cfg, mode, resumed, resume=True)
                self.assertEqual(result[0]['summary']['fast_resumed_true_calls'], 52)
                self.assertEqual([args.args[-1] for args in calls.call_args_list], [52, 53, 54])
                a, b = (folder/'rep_001'/mode for folder in (clean, resumed))
                self.assertEqual([(r['x'], r['y']) for r in observations(a/'g_calls.jsonl')],
                                 [(r['x'], r['y']) for r in observations(b/'g_calls.jsonl')])
                def snapshots(folder):
                    return [json.loads(line)['model_snapshot'] for line in
                            (folder/'evaluation.jsonl').read_text().splitlines()]
                self.assertEqual(snapshots(a), snapshots(b))

    def test_single_holdout_pass_preserves_metrics_after_expansion(self):
        for method in ('AK-MCS-EFF', 'AK-MCS-U', 'AK-MCS-C2'):
            cfg = repetition_config(comparison_config(method, 100), 0)
            cfg['metamodel'].update(kernel_device='cpu', optimize=False, batch_size=512)
            cfg['sampling']['pool_size'] = cfg['evaluation']['integration_size'] = 100
            pipeline = prepare(cfg, 'reference')
            x = pipeline.initial_points
            pipeline.model.fit(x, [pipeline.problem.g(row) for row in x])
            evaluator = pipeline.evaluator
            evaluator.integration = np.concatenate((evaluator.integration, pipeline.adaptive_population[:40]))
            with patch.object(pipeline.model, '_moments', wraps=pipeline.model._moments) as kernel:
                actual = evaluator.evaluate(pipeline.model, pipeline.acquisition, len(x))
                self.assertEqual(kernel.call_count, 1)
            evaluator.reuse_population_predictions = False
            expected = evaluator.evaluate(pipeline.model, pipeline.acquisition, len(x))
            for metrics in (actual, expected):
                metrics.pop('evaluation_seconds')
            self.assertEqual(actual, expected)

    def test_distance_filter_keeps_strict_boundary_and_tie_order(self):
        class ConstantScore:
            direction = 'max'
            def score_many(self, points):
                return np.ones(len(points))

        problem = ArrayNormalProblem(dict(type='rastrigin', dimension=2, search_bound=2))
        for radius in (0., 1e-6, 1.):
            points = [[0., 0.], [radius, 0.], [3., 0.], [np.nextafter(radius, np.inf), 0.], [-2., 0.]]
            selector = BatchedPoolSelector(dict(min_distance=radius))
            _, _, selected = selector.select_with_index(points, ConstantScore(), [[0., 0.]], problem)
            # The smallest subnormal squared underflows to zero in the legacy L2 distance.
            self.assertEqual(selected, 4 if radius == 0 else 3)

    def test_ssis_batched_gradient_matches_coordinate_differences(self):
        class Moments:
            cfg = {'kernel_device': 'cuda'}
            def predict_moments(self, points):
                return np.sin(points).sum(axis=1), np.ones(len(points))

        x = np.random.default_rng(13).normal(size=100)
        for name in ('U', 'FNEIF', 'H'):
            rule = SSISLearningFunction(Moments(), name, .3)
            shifts = np.eye(100)*1e-4
            expected = [(rule.energy(x+s)-rule.energy(x-s))/2e-4 for s in shifts]
            with patch.object(rule.model, 'predict_moments', wraps=rule.model.predict_moments) as predict:
                np.testing.assert_allclose(rule.energy_gradient(x), expected, atol=1e-10)
                self.assertEqual(predict.call_count, 1)

    def test_all_thirty_designs_are_shared(self):
        for d, size in ((2, 10), (100, 50)):
            seen = {}
            for method in COMPARISON_METHODS:
                base = comparison_config(method, d)
                self.assertEqual((base['repetitions'], base['mode']), (30, 'paired'))
                self.assertEqual(base['problem']['threshold'], 10 if d == 2 else 150)
                for i in range(30):
                    cfg = repetition_config(base, i)
                    x, meta = initial_design(cfg['initial_design'], Problem(cfg['problem']), cfg['seed'], [])
                    self.assertEqual(np.shape(x), (size, d))
                    self.assertEqual(meta['coordinates_sha256'], seen.setdefault(i, meta['coordinates_sha256']))
            self.assertEqual(len(set(seen.values())), 30)

    def test_cpu_runs_share_design_and_holdout_for_both_dimensions(self):
        for d in (2, 100):
            initial = []
            for method in COMPARISON_METHODS:
                cfg = repetition_config(comparison_config(method, d), 0)
                model = cfg['metamodel']
                if d == 100:
                    self.assertEqual((model['kernel_device'], model['kernel'], model['isotropic']),
                                     ('cuda', 'additive', True))
                    if not torch.cuda.is_available():
                        with self.assertRaisesRegex(RuntimeError, 'visible GPU'):
                            create_metamodel(model)
                        model['kernel_device'] = 'cpu'  # Exercise the pipeline on a CPU-only host.
                model['optimize'] = False
                n = cfg['initial_design']['size']
                cfg['evaluation'].update(max_true_calls=n+1, integration_size=100)
                with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
                    out = Path(temp)/'run'
                    if 'level_size' in cfg['sampling']:
                        cfg['sampling'].update(p0=.1, level_size=100, is_size=100)
                        summary = run_one(cfg, out)
                    else:
                        cfg['sampling']['pool_size'] = 100
                        summary = prepare(cfg, 'reference').run(out)
                    initial.append(json.loads((out/'initial_design.json').read_text()))
                    final = summary['final']
                    self.assertEqual(final['holdout_size'], 100)
                    self.assertTrue(0 <= final['pf_holdout'] <= 1)
                    self.assertEqual(final['training_log']['kernel_device'], model['kernel_device'])
                    self.assertEqual(len((out/'training.csv').read_text().splitlines()), summary['n_true_calls']+1)
                    self.assertEqual(final, json.loads((out/'evaluation.jsonl').read_text().splitlines()[-1]))
            self.assertTrue(all(record == initial[0] for record in initial))

    def test_torch_additive_kernel_matches_numpy(self):
        rng = np.random.default_rng(28)
        a, b = rng.normal(size=(40, 100)), rng.normal(size=(9, 100))
        scales = np.full(100, 12.)
        expected = additive_rbf(a, b, scales)
        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            np.testing.assert_allclose(torch_additive_rbf(a, b, scales, device), expected, rtol=1e-13)
