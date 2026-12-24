import contextlib
import importlib
import io
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.special import ndtr

from adaptive import ABSVRERFAcquisition
from evaluation import PluginMCEvaluation
from experiments import observations, repeat
from g import NormalLHSProblem
from g import Problem
from metamodels.bayesian_svr import BayesianSVR
from pipeline import ROOT, execute, prepare, read_config
from replay import load_iteration_replay

Stop = importlib.import_module('stop.ABSVR').Stop


class ABSVRTests(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(-2, 2, 12)[:, None]
        self.y = 2+np.sin(self.x[:, 0]*2)

    def test_ls_block_system_evidence_and_fixed_normalization(self):
        m = BayesianSVR({'optimize': False, 'theta': .7, 'lambda': 40})
        m.fit(self.x, self.y)
        K = np.exp(-.7*(self.x-self.x.T)**2)+np.eye(12)*m.jitter
        A = K+np.eye(12)/40
        block = np.block([[np.zeros((1, 1)), np.ones((1, 12))],
                          [np.ones((12, 1)), A]])
        expected = np.linalg.solve(block, np.r_[0, self.y/self.y.mean()])
        np.testing.assert_allclose(np.r_[m.bias, m.coef], expected, atol=1e-11)
        centered = self.y/self.y.mean()-m.bias
        evidence = .5*centered@np.linalg.solve(A, centered)+.5*np.linalg.slogdet(A)[1]+6*np.log(2*np.pi)
        self.assertAlmostEqual(m.training_log['negative_log_evidence'], evidence, places=9)
        old = m.response_scale
        m.fit(np.r_[self.x, [[3]]], np.r_[self.y, 9])
        self.assertEqual(m.response_scale, old)

    def test_epsilon_kkt_sparse_variance_and_zero_tube_limit(self):
        m = BayesianSVR({'loss': 'epsilon_squared', 'epsilon': .1,
                         'lambda': 30, 'optimize': False})
        m.fit(self.x, self.y)
        K = m._kernel(self.x, self.x, m.theta)+np.eye(len(self.x))*m.jitter
        residual = self.y/m.response_scale-K@m.coef-m.bias
        expected = m.regularization*np.sign(residual)*np.maximum(np.abs(residual)-m.epsilon, 0)
        np.testing.assert_allclose(m.coef, expected, atol=2e-5)
        self.assertLess(abs(m.training_log['map_duality_gap']), 1e-6)
        self.assertAlmostEqual(m.coef.sum(), 0, places=9)
        self.assertLess(len(m.support_X), len(self.x))
        q = [[.31]]
        k = m._kernel(q, m.support_X, m.theta)
        A = m._kernel(m.support_X, m.support_X, m.theta)+np.eye(len(m.support_X))*(1/m.regularization+m.jitter)
        variance = (1-k@np.linalg.solve(A, k.T))*m.response_scale**2
        self.assertAlmostEqual(m.predict(q[0]).epistemic_variance, variance.item(), places=10)
        ls = BayesianSVR({'optimize': False, 'lambda': 30})
        near = BayesianSVR({'loss': 'epsilon_squared', 'epsilon': 1e-8,
                            'epsilon_bounds': [1e-10, .5], 'lambda': 30, 'optimize': False})
        ls.fit(self.x, self.y); near.fit(self.x, self.y)
        np.testing.assert_allclose(near.predict_moments(q), ls.predict_moments(q), atol=1e-7)

    def test_epsilon_active_set_rechecks_tube_membership(self):
        # The first exact solve moves one point across the epsilon boundary.
        rng = np.random.default_rng(115)
        x = rng.normal(size=(10, 2))
        y = np.sin(3*x[:, 0]) + np.cos(5*x[:, 1])
        m = BayesianSVR({'loss': 'epsilon_squared', 'theta': [4., 4.],
                         'lambda': 1.26e6, 'epsilon': 1e-5,
                         'response_scale': 1., 'optimize': False})
        m.fit(x, y)
        K = m._kernel(x, x, m.theta) + np.eye(len(x))*m.jitter
        residual = y-K@m.coef-m.bias
        expected = m.regularization*np.sign(residual)*np.maximum(np.abs(residual)-m.epsilon, 0)
        np.testing.assert_allclose(m.coef, expected, atol=2e-5, rtol=2e-5)
        self.assertEqual(m.training_log['support_vectors'], 10)

    def test_epsilon_damped_active_set_resolves_kkt_cycle(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(40, 2))
        y = 3+np.sin(3*x[:, 0])+np.cos(3*x[:, 1])
        m = BayesianSVR({'loss': 'epsilon_squared', 'epsilon': .001,
                         'theta': [1.5, 1.5], 'lambda': 1e6,
                         'response_scale': 3., 'optimize': False})
        m.fit(x, y)
        K = m._kernel(x, x, m.theta)+np.eye(len(x))*m.jitter
        residual = y/m.response_scale-K@m.coef-m.bias
        expected = m.regularization*np.sign(residual)*np.maximum(np.abs(residual)-m.epsilon, 0)
        np.testing.assert_allclose(m.coef, expected, atol=2e-5, rtol=2e-5)
        self.assertLess(abs(m.training_log['map_duality_gap']), 1e-6)
        self.assertLess(m.training_log['support_vectors'], len(x))

    def test_epsilon_full_active_set_skips_nonlinear_solver(self):
        m = BayesianSVR({'loss': 'epsilon_squared', 'epsilon': 1e-8,
                         'lambda': 30, 'optimize': False})
        with patch('metamodels.bayesian_svr.minimize',
                   side_effect=AssertionError('unneeded nonlinear solve')):
            m.fit(self.x, self.y)
        self.assertEqual(m.training_log['support_vectors'], len(self.x))

    def test_epsilon_retries_configured_start_after_warm_start_kkt_failure(self):
        m = BayesianSVR({'loss': 'epsilon_squared', 'epsilon': .1,
                         'lambda': 30, 'optimizer_maxfev': 1})
        m._previous_parameters = np.log([2., 50., .2])
        m.regularization = 1e7  # A prior fit must not overwrite configured starts.
        m.epsilon = 1e-5
        actual = m._fit_parameters
        starts = []

        def reject_warm_start(parameters, y):
            starts.append(parameters.copy())
            if len(starts) == 1:
                raise RuntimeError('Bayesian epsilon-SVR MAP failed KKT validation')
            return actual(parameters, y)

        with patch.object(m, '_fit_parameters', side_effect=reject_warm_start):
            m.fit(self.x, self.y)
        np.testing.assert_allclose(starts[0], np.log([2., 50., .2]))
        np.testing.assert_allclose(starts[1], np.log([1., 30., .1]))
        self.assertTrue(m.training_log['warm_start_rejected'])

    def test_prediction_and_printed_erf_gradients(self):
        for loss in ('least_squares', 'epsilon_squared'):
            m = BayesianSVR({'loss': loss, 'optimize': False})
            m.fit(self.x, self.y)
            a = ABSVRERFAcquisition(m)
            q, h = [.37], 1e-6
            pred = m.predict(q, gradient=True)
            for value, gradient in [('mean', 'mean_gradient'), ('epistemic_variance', 'epistemic_variance_gradient')]:
                numeric = (getattr(m.predict([q[0]+h]), value)-getattr(m.predict([q[0]-h]), value))/(2*h)
                self.assertAlmostEqual(getattr(pred, gradient)[0], numeric, delta=1e-6)
            numeric = (a.energy([q[0]+h])-a.energy([q[0]-h]))/(2*h)
            self.assertAlmostEqual(a.energy_gradient(q)[0], numeric, delta=1e-6)
            np.testing.assert_allclose(a.score_many(self.x), [a.score(p) for p in self.x])
            score = a._terms(np.array([0., 1.]), np.ones(2))[0]*m.response_scale
            np.testing.assert_allclose(score, [1/np.sqrt(2*np.pi), ndtr(-1)+np.exp(-.5)/np.sqrt(2*np.pi)])

    def test_stop_interval_order_zero_pf_and_combined(self):
        class Model:
            def predict_moments(self, points):
                return np.array([-2., 2.]), np.array([.001, .001])
        class Acquisition:
            def score_many(self, points):
                return np.array([.01, .02])
        args = Model(), Acquisition(), [[0], [1]]
        result = Stop({}).evaluate(*args, {'pf_surrogate': .5})
        self.assertTrue(result['converged'])
        self.assertIsNone(result['population_max_erf'])
        self.assertEqual((result['pf_lower'], result['pf_upper']), (.5, .5))
        self.assertFalse(Stop({'criterion': 'combined'}).evaluate(*args, {'pf_surrogate': .5})['converged'])
        self.assertFalse(Stop({}).evaluate(*args, {'pf_surrogate': 0})['converged'])
        holdout = Stop({'population_mode': 'holdout'})
        self.assertTrue(holdout.requires_independent_population)
        self.assertFalse(holdout.requires_shared_population)
        self.assertEqual(holdout.evaluate(*args, {'pf_surrogate': .5})['population_mode'], 'holdout')

    def test_absvr_evaluation_reuses_population_predictions(self):
        class Model:
            capabilities = frozenset({'mean', 'epistemic_variance'})
            calls = 0
            def predict_moments(self, points):
                self.calls += 1
                return np.array([-2., 2.]), np.array([.001, .001])
        class Acquisition:
            kind = 'absvr_erf'
        model = Model()
        evaluator = PluginMCEvaluation({
            'max_true_calls': 10, 'population_increment': 2, 'max_population_size': 2,
            'stop': {'factory': 'stop.ABSVR:Stop', 'criterion': 'ci'}},
            [[0], [1]], [])
        result = evaluator.evaluate(model, Acquisition(), 2)
        self.assertEqual(model.calls, 1)
        self.assertEqual(result['pf_surrogate'], .5)
        self.assertEqual((result['pf_lower'], result['pf_upper']), (.5, .5))

    def test_budget_only_ignores_absvr_convergence(self):
        class Model:
            capabilities = frozenset({'mean', 'epistemic_variance'})
            def predict_moments(self, points):
                return np.array([-2., 2.]), np.array([.001, .001])
        class Acquisition:
            kind = 'absvr_erf'
        evaluator = PluginMCEvaluation({
            'max_true_calls': 12, 'population_increment': 2, 'max_population_size': 2,
            'stop': {'factory': 'stop.ABSVR:Stop', 'criterion': 'ci',
                     'budget_only': True}}, [[0], [1]], [])
        early = evaluator.evaluate(Model(), Acquisition(), 10)
        final = evaluator.evaluate(Model(), Acquisition(), 12)
        self.assertFalse(early['stop'])
        self.assertEqual(final['stop_reason'], 'budget_exhausted')
        self.assertFalse(final['converged'])

    def test_lhs_and_both_config_pipelines(self):
        p = NormalLHSProblem({'type': 'rastrigin', 'search_bound': None})
        samples = p.sample(random.Random(7), 100)
        np.testing.assert_array_equal(np.sort(np.floor(ndtr(samples)*100), axis=0),
                                      np.repeat(np.arange(100)[:, None], 2, axis=1))
        self.assertEqual(samples, p.sample(random.Random(7), 100))
        for name in ('LS', 'Epsilon'):
            cfg = read_config(ROOT/f'configs/rastrigin_2d/ABSVR-{name}.yaml')
            self.assertEqual(cfg['problem']['factory'], 'g:Problem')
            self.assertIsNone(cfg['problem']['search_bound'])
            self.assertEqual(cfg['initial_design']['method'], 'optimal_lhd')
            self.assertEqual(cfg['initial_design']['size'], 10)
            self.assertEqual(cfg['sampling']['population'], 'independent')
            self.assertEqual(cfg['sampling']['pool_size'], 60000)
            self.assertEqual(cfg['evaluation']['integration_size'], 60000)
            self.assertEqual(cfg['evaluation']['stop']['population_mode'], 'holdout')
            cfg['sampling']['pool_size'] = 64
            cfg['evaluation'].update(integration_size=64, max_true_calls=12)
            cfg['evaluation']['stop']['epsilon2'] = 1e-12
            cfg['metamodel']['optimize'] = False
            cfg['nh'].update(steps=1, max_paths=1, max_depth=0)
            pipeline = prepare(cfg, 'reference')
            self.assertIsInstance(pipeline.problem, Problem)
            self.assertEqual(len(pipeline.initial_points), 10)
            self.assertIsNotNone(pipeline.adaptive_population)
            self.assertEqual(len(pipeline.adaptive_population), 64)
            self.assertEqual(len(pipeline.integration), 64)
            self.assertFalse(set(map(tuple, pipeline.adaptive_population)) &
                             set(map(tuple, pipeline.integration)))
            np.testing.assert_array_equal(
                np.sort(np.floor(ndtr(pipeline.initial_points)*10), axis=0),
                np.repeat(np.arange(10)[:, None], 2, axis=1))
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                result = execute(cfg, 'paired', Path(tmp)/'run')
            for summary in result.values():
                self.assertEqual(summary['n_true_calls'], 12)
                self.assertEqual(summary['final']['stop_reason'], 'budget_exhausted')

    def test_bme_improves_and_invalid_normalization_rejected(self):
        for loss in ('least_squares', 'epsilon_squared'):
            m = BayesianSVR({'loss': loss, 'optimizer_maxfev': 30})
            m.fit(self.x, self.y)
            self.assertLessEqual(m.training_log['negative_log_evidence'],
                                 m.training_log['initial_negative_log_evidence'])
        with self.assertRaisesRegex(ValueError, 'positive initial mean'):
            BayesianSVR({}).fit(self.x, -self.y)

    def test_replay_restores_fitted_hyperparameters_and_initial_mean(self):
        for name in ('LS', 'Epsilon'):
            cfg = read_config(ROOT/f'configs/rastrigin_2d/ABSVR-{name}.yaml')
            cfg['sampling']['pool_size'] = 32
            cfg['evaluation'].update(integration_size=32, max_true_calls=12)
            cfg['evaluation']['stop']['epsilon2'] = 1e-12
            cfg['metamodel']['optimizer_maxfev'] = 30
            pipeline = prepare(cfg, 'reference')
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                out = Path(tmp)/'run'
                pipeline.run(out)
                restored = load_iteration_replay(out, 2)
                np.testing.assert_allclose(restored.model.predict_moments([[.3, -.2], [1., 1.]]),
                                           pipeline.model.predict_moments([[.3, -.2], [1., 1.]]), atol=1e-9)

    def test_interrupted_absvr_resumes_after_last_completed_iteration(self):
        cfg = read_config(ROOT/'configs/rastrigin_2d/ABSVR-Epsilon.yaml')
        cfg['repetitions'] = 1
        cfg['initial_design'].update(restarts=1, iterations=10)
        cfg['sampling']['pool_size'] = 32
        cfg['evaluation'].update(integration_size=32, max_true_calls=13)
        cfg['evaluation']['stop']['epsilon2'] = 1e-12
        cfg['metamodel']['optimize'] = False
        original = BayesianSVR.fit
        def interrupt(model, X, Y):
            if len(X) == 12:
                raise RuntimeError('interrupt after a complete iteration')
            return original(model, X, Y)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)/'run'
            with patch.object(BayesianSVR, 'fit', interrupt), self.assertRaisesRegex(RuntimeError, 'interrupt'):
                repeat(cfg, 'reference', out)
            fitted_sizes = []
            def record(model, X, Y):
                fitted_sizes.append(len(X))
                return original(model, X, Y)
            with patch.object(BayesianSVR, 'fit', record):
                results = repeat(cfg, 'reference', out, resume=True)
            self.assertEqual(fitted_sizes, [12, 13])
            self.assertEqual(results[0]['summary']['fast_resumed_true_calls'], 12)
            self.assertEqual(len(observations(out/'rep_001/reference/g_calls.jsonl')), 13)

    def test_underfit_and_periodic_configured_restart_and_lbfgs_cap(self):
        cfg = {
            'loss': 'epsilon_squared',
            'theta': [1.0],
            'lambda': 1000.0,
            'lambda_bounds': [1.0, 1.0e6],
            'epsilon': 0.01,
            'epsilon_bounds': [1e-5, 0.5],
            'optimizer_maxfev': 80,
            'map_lbfgs_maxiter': [200, 500],
            'restart_on_underfit': True,
            'restart_every': 0,
        }
        m = BayesianSVR(cfg)
        m.response_scale = float(self.y.mean())
        # Inject a flat underfitting warm-start (small theta, small lambda, large epsilon).
        m._previous_parameters = np.log([0.04, 4.0, 0.25])
        m.fit(self.x, self.y)
        self.assertTrue(m.training_log['configured_restart_used'])
        self.assertLessEqual(m.training_log['negative_log_evidence'],
                             m.training_log['initial_negative_log_evidence'])

        # Periodic restart triggers deterministically when len(x) % restart_every == 0.
        m_per = BayesianSVR(dict(cfg, restart_on_underfit=False, restart_every=len(self.x)))
        m_per.response_scale = float(self.y.mean())
        m_per._previous_parameters = np.log([2.0, 500.0, 0.005])
        m_per.fit(self.x, self.y)
        self.assertTrue(m_per.training_log['configured_restart_used'])


if __name__ == '__main__':
    unittest.main()
