import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments import repeat, repetition_config, resume_compatible
from metamodels.bayesian_svr import BayesianSVR
from metamodels.ordinary_kriging import OrdinaryKriging
from pipeline import read_config
import run_ssis


class OptimizeEveryTests(unittest.TestCase):
    def _sample_data(self, n=12):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(n, 2))
        Y = 10.0 - np.sum(X**2, axis=1) + 2.0 * np.cos(X[:, 0])
        return X, Y

    def test_ordinary_kriging_optimize_every_and_validation(self):
        for bad in (0, -2, True, 1.5):
            with self.assertRaises(ValueError):
                OrdinaryKriging({'optimize_every': bad})

        X, Y = self._sample_data(12)
        model = OrdinaryKriging({
            'theta': 1.0, 'theta_bounds': [1e-3, 1e3], 'nugget': 1e-6,
            'optimize': True, 'optimize_every': 5, 'optimizer_restarts': 1,
        })
        # Initial fit (n=8): no previous theta -> must optimize
        model.fit(X[:8], Y[:8])
        self.assertEqual(model.training_log['optimizer'], 'DACE_boxmin')
        self.assertFalse(model.training_log['optimization_skipped'])
        theta_after_8 = list(model.training_log['theta'])

        # n=9 (9 % 5 != 0): must skip optimization and reuse cached theta
        model.fit(X[:9], Y[:9])
        self.assertEqual(model.training_log['optimizer'], 'cached_theta')
        self.assertTrue(model.training_log['optimization_skipped'])
        self.assertEqual(model.training_log['theta'], theta_after_8)

        # n=10 (10 % 5 == 0): must optimize again
        model.fit(X[:10], Y[:10])
        self.assertEqual(model.training_log['optimizer'], 'DACE_boxmin')
        self.assertFalse(model.training_log['optimization_skipped'])

    def test_bayesian_svr_optimize_every_and_validation(self):
        for bad in (0, -1, False, 2.5):
            with self.assertRaises(ValueError):
                BayesianSVR({'optimize_every': bad})

        X, Y = self._sample_data(12)
        model = BayesianSVR({
            'loss': 'epsilon_squared', 'theta': 1.0, 'theta_bounds': [1e-3, 100.0],
            'lambda': 100.0, 'lambda_bounds': [1.0, 1e6],
            'epsilon': 0.01, 'epsilon_bounds': [1e-5, 0.5],
            'optimize': True, 'optimize_every': 5, 'optimizer_maxfev': 60,
        })
        # Initial fit (n=8): no previous parameters -> must optimize
        model.fit(X[:8], Y[:8])
        self.assertFalse(model.training_log['optimization_skipped'])
        self.assertGreater(model.training_log['optimizer_evaluations'], 0)
        theta_after_8 = list(model.training_log['theta'])

        # n=9 (9 % 5 != 0): must skip Powell and reuse cached parameters
        model.fit(X[:9], Y[:9])
        self.assertTrue(model.training_log['optimization_skipped'])
        self.assertEqual(model.training_log['optimizer_evaluations'], 0)
        self.assertTrue(np.allclose(model.training_log['theta'], theta_after_8))

        # n=10 (10 % 5 == 0): must run Powell again
        model.fit(X[:10], Y[:10])
        self.assertFalse(model.training_log['optimization_skipped'])
        self.assertGreater(model.training_log['optimizer_evaluations'], 0)

    def test_resume_compatible_allows_only_optimize_every_and_max_true_calls(self):
        base = {
            'seed': 1, 'mode': 'paired', 'output': 'runs/a', 'repetitions': 2,
            'max_true_calls': 600,
            'metamodel': {'factory': 'metamodels.bayesian_svr:BayesianSVR', 'optimize': True, 'theta': 0.001},
            'evaluation': {'max_true_calls': 600, 'integration_size': 100},
        }
        updated = copy.deepcopy(base)
        updated['metamodel']['optimize_every'] = 10
        updated['max_true_calls'] = 500
        updated['evaluation']['max_true_calls'] = 500
        updated['output'] = 'runs/b'
        updated['repetitions'] = 5
        self.assertTrue(resume_compatible(base, updated))
        self.assertTrue(resume_compatible(updated, base))

        # Changing any other metamodel or evaluation parameter must be rejected
        bad_theta = copy.deepcopy(updated)
        bad_theta['metamodel']['theta'] = 0.01
        self.assertFalse(resume_compatible(base, bad_theta))

        bad_eval = copy.deepcopy(updated)
        bad_eval['evaluation']['integration_size'] = 200
        self.assertFalse(resume_compatible(base, bad_eval))

        # Changing optimize=False must be rejected
        bad_opt = copy.deepcopy(updated)
        bad_opt['metamodel']['optimize'] = False
        self.assertFalse(resume_compatible(base, bad_opt))

    def test_pipeline_resume_from_legacy_run_with_optimize_every(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'ok_resume'
            base_cfg = {
                'profile': 'metamodel_demo', 'mode': 'reference', 'seed': 123, 'repetitions': 1,
                'problem': {'factory': 'g:Problem', 'type': 'rastrigin', 'dimension': 2, 'search_bound': None},
                'initial_design': {'size': 6, 'method': 'optimal_lhd', 'seed': 124, 'restarts': 1, 'iterations': 5},
                'metamodel': {
                    'factory': 'metamodels.ordinary_kriging:OrdinaryKriging',
                    'theta': 1.0, 'theta_bounds': [1e-3, 1e3], 'nugget': 1e-6,
                    'optimize': True, 'optimizer_restarts': 0, 'batch_size': 256,
                },
                'acquisition': {'factory': 'adaptive:UAcquisition', 'type': 'U', 'direction': 'min'},
                'sampling': {'factory': 'adaptive:BatchedPoolSelector', 'population': 'independent', 'pool_size': 200},
                'evaluation': {
                    'factory': 'evaluation:PluginMCEvaluation',
                    'integration_size': 200, 'audit_size': 1, 'max_true_calls': 8,
                    'population_increment': 100, 'max_population_size': 200,
                    'stop': {
                        'factory': 'stop.AK-MCS-U:Stop', 'budget_only': True,
                        'population_mode': 'holdout', 'min_u': 2.0, 'max_mc_cov': 0.05,
                    },
                },
            }
            repeat(base_cfg, 'reference', out, resume=False)
            # Simulate an interrupted run by removing summary.json
            ref_dir = out / 'rep_001' / 'reference'
            (ref_dir / 'summary.json').unlink()
            # Resume with optimize_every=10 and higher budget
            resumed_cfg = copy.deepcopy(base_cfg)
            resumed_cfg['metamodel']['optimize_every'] = 10
            # Keep max_true_calls same? Wait: max_true_calls must match manifest; simulate interruption before budget!
            # Truncate 1 call from g_calls/selection/evaluation to simulate mid-run interruption at 7 calls
            for fname, keep in (('g_calls.jsonl', 7), ('selection.jsonl', 1), ('evaluation.jsonl', 1)):
                lines = (ref_dir / fname).read_text(encoding='utf-8').splitlines()
                (ref_dir / fname).write_text('\n'.join(lines[:keep]) + '\n', encoding='utf-8')
            repeat(resumed_cfg, 'reference', out, resume=True)
            eval_rows = [json.loads(l) for l in (ref_dir / 'evaluation.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
            self.assertEqual(eval_rows[-1]['n_true_calls'], 8)
            # Step at n=7 (7 % 10 != 0) and n=8 (8 % 10 != 0) must have skipped optimization!
            self.assertEqual(eval_rows[-1]['training_log']['optimizer'], 'cached_theta')
            self.assertTrue(eval_rows[-1]['training_log']['optimization_skipped'])

            # Also verify pipeline resume when saved calls (8) already exceed lowered max_true_calls (7)
            (ref_dir / 'summary.json').unlink()
            resumed_lower = copy.deepcopy(resumed_cfg)
            resumed_lower['evaluation']['max_true_calls'] = 7
            repeat(resumed_lower, 'reference', out, resume=True)
            summary_low = json.loads((ref_dir / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary_low['n_true_calls'], 7)
            self.assertEqual(summary_low['final']['stop_reason'], 'budget_exhausted')

    def test_ssis_resume_from_legacy_run_with_optimize_every(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'ssis_resume'
            cfg_path = Path(tmp) / 'ssis.yaml'
            cfg = read_config(Path(__file__).resolve().parent.parent / 'configs' / 'rastrigin_2d' / 'ABSVR-SSIS-Epsilon.yaml')
            cfg['output'] = str(out)
            cfg['repetitions'] = 1
            cfg['initial_design'].update(size=6, restarts=1, iterations=5)
            cfg['metamodel'].update(optimizer_maxfev=40, restart_on_underfit=False, restart_every=0)
            cfg['metamodel'].pop('optimize_every', None)
            cfg['sampling'].update(level_size=120, is_size=50, p0=0.1)
            cfg['acquisition'].update(reward_sample_size=40)
            cfg['stop']['budget_only'] = True
            cfg['max_true_calls'] = 9
            cfg_path.write_text(json.dumps(cfg), encoding='utf-8')
            run_ssis.main(['--config', str(cfg_path), '--output', str(out), '--mode', 'reference'])
            ref_dir = out / 'rep_001' / 'reference'
            (ref_dir / 'summary.json').unlink()
            # Simulate interruption at 7 calls (initial 6 + 1 selection)
            for fname, keep in (('g_calls.jsonl', 7), ('selection.jsonl', 1), ('evaluation.jsonl', 1)):
                lines = (ref_dir / fname).read_text(encoding='utf-8').splitlines()
                (ref_dir / fname).write_text('\n'.join(lines[:keep]) + '\n', encoding='utf-8')
            cfg['metamodel']['optimize_every'] = 10
            cfg['max_true_calls'] = 8
            cfg_path.write_text(json.dumps(cfg), encoding='utf-8')
            run_ssis.main(['--config', str(cfg_path), '--output', str(out), '--mode', 'reference', '--resume'])
            eval_rows = [json.loads(l) for l in (ref_dir / 'evaluation.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
            learning_rows = [r for r in eval_rows if r.get('phase') == 'learning']
            self.assertTrue(learning_rows[-1]['training_log']['optimization_skipped'])
            self.assertEqual(learning_rows[-1]['training_log']['optimizer_evaluations'], 0)
            summary = json.loads((ref_dir / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['n_true_calls'], 8)

            # Also verify resuming when saved calls already exceed lowered max_true_calls (e.g. 547 > 500)
            (ref_dir / 'summary.json').unlink()
            cfg['max_true_calls'] = 7
            cfg_path.write_text(json.dumps(cfg), encoding='utf-8')
            run_ssis.main(['--config', str(cfg_path), '--output', str(out), '--mode', 'reference', '--resume'])
            summary2 = json.loads((ref_dir / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary2['n_true_calls'], 8)
            self.assertEqual(summary2['stop_reason'], 'max_true_calls')

    def test_all_100d_configs_have_optimize_every_10_and_validate(self):
        root = Path(__file__).resolve().parent.parent
        configs_100d = sorted((root / 'configs' / 'rastrigin_100d').glob('*Rastrigin_100*.yaml'))
        self.assertGreaterEqual(len(configs_100d), 10)
        for path in configs_100d:
            cfg = read_config(path)
            self.assertEqual(cfg['metamodel'].get('optimize_every'), 10, f'{path.name} missing optimize_every=10')


if __name__ == '__main__':
    unittest.main()
