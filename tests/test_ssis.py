import tempfile
import unittest
import random
import contextlib
import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

from adaptive_ssis import ErrorPortfolio, entropy_h, fneif
from experiments import observations
from g import Problem
from initial_design import initial_design
from pipeline import read_config
from run_ssis import main as main_ssis, run_one, validate
from run import main as main_common
from sampling_ssis import conditional_samples, importance_estimate
from stop.SSIS import Stop


class LinearSurrogate:
    def predict_moments(self, points):
        points = np.asarray(points)
        return points[:, 0]+1, np.full(len(points), .01)


class SSISTests(unittest.TestCase):
    def test_budget_only_keeps_final_level_running(self):
        stopper = Stop({'budget_only': True, 'strict_error': 100.})
        final = stopper.evaluate(-1., np.array([-1., 1.]), np.array([.01, .01]))
        self.assertFalse(final['stop'])
        self.assertEqual(final['reason'], 'continue')
        stopper.prediction_errors = [0., 0., 0.]
        intermediate = stopper.evaluate(1., np.array([0., 2.]), np.array([.01, .01]))
        self.assertTrue(intermediate['stop'])

    def test_completed_ssis_source_extends_into_budget_run(self):
        cfg = read_config('configs/rastrigin_2d/ABSVR-SSIS-LS.yaml')
        cfg['repetitions'] = 1
        cfg['sampling'].update(level_size=1000, p0=.01, is_size=100, kde_centers=30)
        cfg['metamodel']['optimize'] = False
        cfg['max_true_calls'] = 13
        cfg['acquisition']['reward_sample_size'] = 50
        old = json.loads(json.dumps(cfg))
        old['stop'].pop('budget_only')
        with tempfile.TemporaryDirectory(dir='.') as directory, contextlib.redirect_stdout(io.StringIO()):
            source, target = Path(directory)/'old', Path(directory)/'budget'
            old_path, new_path = Path(directory)/'old.json', Path(directory)/'new.json'
            old_path.write_text(json.dumps(old), encoding='utf-8')
            new_path.write_text(json.dumps(cfg), encoding='utf-8')
            main_ssis(['--config', str(old_path), '--output', str(source), '--mode', 'reference'])
            original = (source/'rep_001/reference/g_calls.jsonl').read_bytes()
            main_ssis(['--config', str(new_path), '--output', str(target),
                       '--mode', 'reference', '--resume-from', str(source)])
            summary = json.loads((target/'rep_001/reference/summary.json').read_text())
            self.assertEqual(summary['n_true_calls'], 13)
            self.assertEqual(summary['stop_reason'], 'max_true_calls')
            self.assertEqual(summary['fast_resumed_true_calls'], len(observations(
                source/'rep_001/reference/g_calls.jsonl')))
            self.assertEqual((source/'rep_001/reference/g_calls.jsonl').read_bytes(), original)

    def test_pseudo_kkt_failure_uses_boundary_candidate_and_records_it(self):
        class Trained:
            cfg = {'loss': 'epsilon_squared'}
            training_log = {'replay_parameters': {'optimize': False}}

        class BrokenPseudo:
            def __init__(self, cfg):
                pass

            def fit(self, X, Y):
                raise RuntimeError('Bayesian epsilon-SVR MAP failed KKT validation')

        portfolio = ErrorPortfolio({'reward_sample_size': 3})
        candidates = np.array([[-1.], [0.], [1.]])
        with patch('adaptive_ssis.create_metamodel', BrokenPseudo):
            chosen, info = portfolio.select(
                Trained(), np.array([[2.]]), np.array([2.]), candidates,
                np.array([-1., 0., 1.]), np.ones(3), 0., np.random.default_rng(1))
        self.assertEqual(chosen, 1)
        self.assertTrue(info['reward_fallback'])
        self.assertEqual(info['pseudo_fit_failures'], ['U', 'FNEIF', 'H'])
        self.assertEqual(info['pseudo_errors'], [None, None, None])

    def test_infinite_pseudo_error_keeps_existing_reward_history(self):
        class Trained:
            cfg = {'loss': 'epsilon_squared'}
            training_log = {'replay_parameters': {'optimize': False}}

        class SafePseudo:
            def __init__(self, cfg):
                pass

            def fit(self, X, Y):
                pass

            def predict_moments(self, X):
                return np.ones(len(X)), np.ones(len(X))

        portfolio = ErrorPortfolio({'reward_sample_size': 3})
        candidates = np.array([[-1.], [0.], [1.]])
        with patch('adaptive_ssis.create_metamodel', SafePseudo):
            _, info = portfolio.select(
                Trained(), np.array([[2.]]), np.array([2.]), candidates,
                np.array([-1., 0., 1.]), np.ones(3), 0., np.random.default_rng(1))
        self.assertFalse(info['reward_fallback'])
        self.assertEqual(info['rewards'], [-1e6]*3)

    def test_original_fneif_and_h_scores(self):
        sigma = np.array([.5, 1., 2.])
        mean = np.array([-.3, 0., 3.])
        np.testing.assert_allclose(fneif(mean+4, sigma, 4), fneif(mean, sigma))
        np.testing.assert_allclose(entropy_h(mean+4, sigma, 4), entropy_h(mean, sigma))
        folded_mean = np.sqrt(2/np.pi)
        width = 2*np.sqrt(1-2/np.pi)
        expected = (width*(norm.cdf(width)-norm.cdf(-width))
                    + folded_mean*(2*norm.cdf(folded_mean)-1
                                   -norm.cdf(width)+norm.cdf(-width)-1)
                    + 2*norm.pdf(folded_mean))
        self.assertAlmostEqual(float(fneif(0., 1.)), expected)
        for m in (0., 1., 3.):
            folded_mean = 2*norm.pdf(m)+m*(2*norm.cdf(m)-1)
            width = 2*np.sqrt(m*m+1-folded_mean**2)
            improvement = lambda z: (width-z if z < folded_mean or width < folded_mean
                                     else width-folded_mean)
            direct = quad(lambda z: improvement(z)*(norm.pdf(z, m)+norm.pdf(-z, m)),
                          0, width, points=[folded_mean] if folded_mean < width else None)[0]
            self.assertAlmostEqual(float(fneif(m, 1.)), direct, places=10)
        for m, s in zip(mean, sigma):
            lower, upper = -2*s, 2*s
            direct = abs(quad(lambda value: -norm.pdf(value, m, s)
                              *norm.logpdf(value, m, s), lower, upper)[0])
            self.assertAlmostEqual(float(entropy_h(m, s)), direct, places=10)
        self.assertTrue(np.isfinite(fneif(mean, sigma)).all())
        grid = np.linspace(-12, 12, 10001)
        values = fneif(grid, np.ones_like(grid))
        self.assertGreaterEqual(float(values.min()), -1e-12)
        np.testing.assert_allclose(values, values[::-1], atol=1e-12)
        self.assertLess(abs(float(fneif(1.88, 1.))-float(fneif(1.89, 1.))), .01)
        self.assertEqual(ErrorPortfolio.names, ('U', 'FNEIF', 'H'))

    def test_common_runner_accepts_paired_ssis(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            main_common(['--config', 'configs/rastrigin_2d/ABSVR-SSIS-Epsilon.yaml',
                         '--mode', 'paired', '--check-config'])
        self.assertEqual(json.loads(output.getvalue())['modes'], ['reference', 'nh'])

    def test_chebyshev_error_and_hierarchical_stop(self):
        mean = np.r_[np.full(50, -2.), np.full(50, 2.)]
        variance = np.full(100, .01)
        self.assertLess(ErrorPortfolio.error(mean, variance), .001)
        stop = Stop({'intermediate_tolerance': .05})
        for _ in range(3):
            self.assertFalse(stop.evaluate(1., mean, variance)['stop'])
            stop.record_prediction(1., 1.01)
        self.assertTrue(stop.evaluate(1., mean, variance)['stop'])
        self.assertEqual(stop.evaluate(-1., mean, variance)['reason'], 'strict_error')

    def test_conditional_samples_respect_failure_region(self):
        rng = np.random.default_rng(4)
        surrogate = LinearSurrogate()
        seeds = rng.normal(loc=-2, scale=.2, size=(30, 1))
        draws = conditional_samples(surrogate, seeds, 0., 3000, rng)
        self.assertEqual(draws.shape, (3000, 1))
        self.assertTrue(np.all(draws[:, 0] <= -1.))
        self.assertAlmostEqual(float(draws.mean()), -1.53, delta=.2)

    def test_importance_weights_recover_known_probability(self):
        rng = np.random.default_rng(8)
        failures = rng.normal(size=(3000, 1))
        failures = failures[failures[:, 0] <= -1.]
        estimate = importance_estimate(LinearSurrogate(), failures, 3000, rng,
                                       max_centers=128)
        self.assertAlmostEqual(estimate['pf'], norm.cdf(-1), delta=.035)
        self.assertGreater(estimate['effective_sample_size'], 0)

    def test_config_and_small_end_to_end_run(self):
        cfg = read_config('configs/rastrigin_2d/ABSVR-SSIS-LS.yaml')
        self.assertEqual(validate(cfg).kind, 'rastrigin')
        cfg['sampling'].update(level_size=1000, p0=.01, is_size=300, kde_centers=50)
        cfg['metamodel']['optimize'] = False
        cfg['max_true_calls'] = 14
        cfg['acquisition']['reward_sample_size'] = 100
        with tempfile.TemporaryDirectory(dir='.') as directory:
            run_dir = Path(directory)/'run'
            summary = run_one(cfg, run_dir)
            self.assertEqual(summary['n_true_calls'], 14)
            self.assertFalse(summary['converged'])
            self.assertIsNotNone(summary['estimate'])
            rows = [json.loads(line) for line in (run_dir/'evaluation.jsonl').read_text().splitlines()]
            self.assertEqual(rows[0]['phase'], 'learning')
            self.assertEqual(rows[0]['pf_estimator'], 'original_normal_mc')
            self.assertEqual(rows[0]['population_size'], 1000)
            self.assertIn('training_log', rows[0])
            self.assertIn('model_snapshot', rows[0])
            self.assertGreaterEqual(rows[0]['fit_seconds'], 0)
            self.assertEqual(rows[-1]['phase'], 'final_is')
            self.assertEqual(rows[-1]['pf_surrogate'], summary['estimate']['pf'])
            self.assertTrue((run_dir/'selection.jsonl').exists())

    def test_epsilon_config_and_small_end_to_end_run(self):
        cfg = read_config('configs/rastrigin_2d/ABSVR-SSIS-Epsilon.yaml')
        baseline = read_config('configs/rastrigin_2d/AK-MCS-U.yaml')
        self.assertEqual(cfg['seed'], baseline['seed'])
        self.assertEqual(cfg['repetitions'], baseline['repetitions'])
        self.assertEqual(cfg['problem'], baseline['problem'])
        self.assertEqual(cfg['initial_design']['size'], baseline['initial_design']['size'])
        self.assertEqual(cfg['initial_design']['seed'], baseline['initial_design']['seed'])
        self.assertEqual(cfg['sampling']['level_size'], baseline['sampling']['pool_size'])
        problem = Problem(cfg['problem'])
        self.assertEqual(initial_design(cfg['initial_design'], problem, cfg['seed'], [])[0],
                         initial_design(baseline['initial_design'], problem, baseline['seed'], [])[0])
        self.assertEqual(problem.sample(random.Random(cfg['seed']+55), 5),
                         problem.sample(random.Random(baseline['seed']+55), 5, search=True))
        self.assertEqual(validate(cfg).kind, 'rastrigin')
        self.assertEqual(cfg['metamodel']['loss'], 'epsilon_squared')
        cfg['sampling'].update(level_size=1000, p0=.01, is_size=300, kde_centers=50)
        cfg['metamodel']['optimize'] = False
        cfg['max_true_calls'] = 13
        cfg['acquisition']['reward_sample_size'] = 100
        with tempfile.TemporaryDirectory(dir='.') as directory:
            run_dir = Path(directory)/'run'
            summary = run_one(cfg, run_dir)
            self.assertEqual(summary['method'], 'ABSVR-SSIS-Epsilon')
            self.assertEqual(summary['n_true_calls'], 13)
            rows = [json.loads(line) for line in (run_dir/'evaluation.jsonl').read_text().splitlines()]
            self.assertEqual(rows[0]['training_log']['loss'], 'epsilon_squared')
            self.assertEqual(rows[-1]['phase'], 'final_is')
            self.assertEqual(rows[-1]['pf_surrogate'],
                             summary['estimate']['pf'] if summary['estimate'] else None)
            self.assertTrue((run_dir/'selection.jsonl').exists())

    def test_paired_resume_adopts_legacy_and_replays_observations(self):
        cfg = read_config('configs/rastrigin_2d/ABSVR-SSIS-LS.yaml')
        cfg['repetitions'] = 1
        cfg['sampling'].update(level_size=1000, p0=.01, is_size=100, kde_centers=30)
        cfg['metamodel']['optimize'] = False
        cfg['max_true_calls'] = 13
        cfg['acquisition']['reward_sample_size'] = 50
        cfg['nh'].update(steps=1, max_paths=1, max_depth=0)
        with tempfile.TemporaryDirectory(dir='.') as directory:
            root = Path(directory)/'runs'
            root.mkdir()
            legacy = root/'rep_001'
            run_one(cfg, legacy)
            original_calls = [json.loads(line) for line in (legacy/'g_calls.jsonl').read_text().splitlines()]
            (legacy/'summary.json').unlink()
            evaluations = (legacy/'evaluation.jsonl').read_text().splitlines()
            (legacy/'evaluation.jsonl').write_text('\n'.join(evaluations[:-1])+'\n')
            config = Path(directory)/'config.json'
            config.write_text(json.dumps(cfg), encoding='utf-8')
            with contextlib.redirect_stdout(io.StringIO()):
                main_ssis(['--config', str(config), '--output', str(root),
                           '--mode', 'paired', '--resume'])
            reference = root/'rep_001'/'reference'
            nh = root/'rep_001'/'nh'
            self.assertEqual([json.loads(line) for line in
                              (reference/'g_calls.jsonl').read_text().splitlines()], original_calls)
            self.assertEqual(json.loads((reference/'summary.json').read_text())
                             ['fast_resumed_true_calls'], len(original_calls))
            self.assertTrue((nh/'summary.json').exists())
            selected = [json.loads(line) for line in (nh/'selection.jsonl').read_text().splitlines()]
            self.assertEqual(selected[0]['mode'], 'nh')
            self.assertIsNotNone(selected[0]['nh_diagnostics'])
            with contextlib.redirect_stdout(io.StringIO()):
                main_ssis(['--config', str(config), '--output', str(root),
                           '--mode', 'paired', '--resume'])

    def test_fast_resume_continues_after_pending_evaluation(self):
        cfg = read_config('configs/rastrigin_2d/ABSVR-SSIS-Epsilon.yaml')
        cfg['sampling'].update(level_size=1000, p0=.01, is_size=100, kde_centers=30)
        cfg['metamodel']['optimize'] = False
        cfg['max_true_calls'] = 13
        cfg['acquisition']['reward_sample_size'] = 50
        original_select = ErrorPortfolio.select
        attempts = [0]

        def interrupt_second(self, *args):
            attempts[0] += 1
            if attempts[0] == 2:
                raise RuntimeError('simulated interruption')
            return original_select(self, *args)

        with tempfile.TemporaryDirectory(dir='.') as directory:
            root = Path(directory)
            clean = root/'clean'
            run_one(cfg, clean)
            source = root/'interrupted'
            with patch.object(ErrorPortfolio, 'select', interrupt_second):
                with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                    run_one(cfg, source)
            replay = observations(source/'g_calls.jsonl')
            resumed = root/'resumed'
            summary = run_one(cfg, resumed, replay=replay, resume_from=source)
            self.assertEqual(summary['fast_resumed_true_calls'], len(replay))
            self.assertEqual(
                [(row['x'], row['y']) for row in observations(clean/'g_calls.jsonl')],
                [(row['x'], row['y']) for row in observations(resumed/'g_calls.jsonl')])

    def test_nh_fast_resume_restores_random_stream(self):
        cfg = read_config('configs/rastrigin_2d/ABSVR-SSIS-Epsilon.yaml')
        cfg['sampling'].update(level_size=300, p0=.02, is_size=50)
        cfg['metamodel']['optimize'] = False
        cfg['nh'].update(steps=2, max_paths=2, max_depth=0)
        cfg['max_true_calls'] = 12
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_one(cfg, root/'prefix', mode='nh')
            replay = observations(root/'prefix/g_calls.jsonl')
            cfg['max_true_calls'] = 14
            run_one(cfg, root/'full', mode='nh')
            run_one(cfg, root/'resume', mode='nh', replay=replay, resume_from=root/'prefix')
            for name in ('g_calls.jsonl', 'nh_rng.json'):
                if name == 'nh_rng.json':
                    self.assertEqual((root/'full'/name).read_bytes(), (root/'resume'/name).read_bytes())
                else:
                    self.assertEqual([r['x'] for r in observations(root/'full'/name)],
                                     [r['x'] for r in observations(root/'resume'/name)])

    def test_negative_quantile_threshold_is_clamped_to_zero_for_selection_and_nh(self):
        cfg = read_config('configs/rastrigin_2d/ABSVR-SSIS-Epsilon-fixed.yaml')
        cfg['problem'].update(type='linear_normal', beta=0.5)
        cfg['sampling'].update(level_size=1000, p0=.05, is_size=100, kde_centers=30)
        cfg['metamodel']['optimize'] = False
        cfg['max_true_calls'] = 12
        cfg['acquisition']['reward_sample_size'] = 50
        cfg['nh'].update(steps=1, max_paths=1, max_depth=0)
        seen_select_thresholds = []
        seen_nh_thresholds = []
        raw_quantiles = []
        original_select = ErrorPortfolio.select
        from adaptive_ssis import SSISLearningFunction as OrigLF

        def spy_select(self, model, X, Y, candidates, mean, variance, threshold, rng):
            raw_quantiles.append(float(np.quantile(mean, cfg['sampling']['p0'])))
            seen_select_thresholds.append(threshold)
            return original_select(self, model, X, Y, candidates, mean, variance, threshold, rng)

        def spy_lf(model, name, threshold):
            seen_nh_thresholds.append(threshold)
            return OrigLF(model, name, threshold)

        with tempfile.TemporaryDirectory(dir='.') as directory:
            run_dir = Path(directory)/'nh_clamped'
            with patch.object(ErrorPortfolio, 'select', spy_select), \
                 patch('run_ssis.SSISLearningFunction', spy_lf):
                run_one(cfg, run_dir, mode='nh')
            rows = [json.loads(line) for line in (run_dir/'evaluation.jsonl').read_text().splitlines()]
            learning_thresholds = [r['threshold'] for r in rows if r['phase'] == 'learning']
            self.assertTrue(any(q < 0.0 for q in raw_quantiles))
            self.assertTrue(learning_thresholds and all(t >= 0.0 for t in learning_thresholds))
            self.assertEqual(seen_select_thresholds, [max(0.0, q) for q in raw_quantiles])
            self.assertEqual(seen_nh_thresholds, [max(0.0, q) for q in raw_quantiles])

    def test_completed_paired_ssis_source_fast_resumes_both_modes_into_budget_run(self):
        cfg = read_config('configs/rastrigin_2d/ABSVR-SSIS-Epsilon-final.yaml')
        cfg['repetitions'] = 1
        cfg['sampling'].update(level_size=1000, p0=.01, is_size=100, kde_centers=30)
        cfg['metamodel']['optimize'] = False
        cfg['max_true_calls'] = 14
        cfg['acquisition']['reward_sample_size'] = 50
        cfg['nh'].update(steps=1, max_paths=1, max_depth=0)
        old = json.loads(json.dumps(cfg))
        old['stop'].pop('budget_only')
        with tempfile.TemporaryDirectory(dir='.') as directory, contextlib.redirect_stdout(io.StringIO()):
            source, target = Path(directory)/'old', Path(directory)/'budget'
            old_path, new_path = Path(directory)/'old.json', Path(directory)/'new.json'
            old_path.write_text(json.dumps(old), encoding='utf-8')
            new_path.write_text(json.dumps(cfg), encoding='utf-8')
            orig_eval = Stop.evaluate
            def stop_after_one(self, threshold, mean, variance):
                res = orig_eval(self, threshold, mean, variance)
                if not self.budget_only and len(self.probabilities) >= 2:
                    res.update(stop=True, reason='stable_error')
                return res
            with patch.object(Stop, 'evaluate', stop_after_one):
                main_ssis(['--config', str(old_path), '--output', str(source), '--mode', 'paired'])
                main_ssis(['--config', str(new_path), '--output', str(target),
                           '--mode', 'paired', '--resume-from', str(source)])
            for mode in ('reference', 'nh'):
                src_calls = observations(source/'rep_001'/mode/'g_calls.jsonl')
                dst_calls = observations(target/'rep_001'/mode/'g_calls.jsonl')
                summary = json.loads((target/'rep_001'/mode/'summary.json').read_text(encoding='utf-8'))
                self.assertEqual(len(src_calls), 11)
                self.assertEqual(summary['n_true_calls'], 14)
                self.assertEqual(summary['stop_reason'], 'max_true_calls')
                self.assertEqual(summary['fast_resumed_true_calls'], 11)
                self.assertEqual(dst_calls[:11], src_calls)


if __name__ == '__main__':
    unittest.main()
