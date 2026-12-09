"""Regression checks for the workflow-independent Analyze notebook helpers."""
import ast
import importlib
import json
import os
import random
import unittest
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from metamodels import create_metamodel
from metamodels.contracts import CompatibilityError, Prediction


NOTEBOOK = Path(os.environ.get('ANALYZE_NOTEBOOK', Path(__file__).resolve().parents[1] / 'notebooks' / 'Analyze.ipynb'))
namespace = dict(np=np, ndtr=ndtr, importlib=importlib, random=random,
                 create_metamodel=create_metamodel, CompatibilityError=CompatibilityError)
notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
helpers = {'create_problem', 'sample_inputs', 'replay_models', 'predict_for_analysis', 'classification_metrics'}
for cell in notebook['cells']:
    if cell['cell_type'] != 'code':
        continue
    source = ''.join(cell['source'])
    tree = ast.parse(source)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in helpers]
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(NOTEBOOK), 'exec'), namespace)


class AnalyzeTests(unittest.TestCase):
    def test_all_standard_model_plugins_share_classification_metrics(self):
        x = np.linspace(-2, 2, 16).reshape(-1, 1)
        y = .4 - x[:, 0]
        configurations = [
            {'factory': 'metamodels.ordinary_kriging:OrdinaryKriging', 'theta': [1.3], 'optimize': False},
            {'plugin': 'gp', 'optimize': False},
            {'plugin': 'svm', 'C': 100},
            {'plugin': 'pce', 'degree': 1, 'bootstrap_members': 0},
            {'plugin': 'bnn', 'hidden_units': 3, 'epochs': 8, 'posterior_samples': 4},
        ]
        for cfg in configurations:
            with self.subTest(config=cfg):
                model = create_metamodel(dict(cfg, seed=42))
                model.fit(x, y)
                predicted, diagnostic = namespace['predict_for_analysis'](model, x, batch_size=3)
                field = 'mean' if 'mean' in model.capabilities else 'decision_function'
                expected = np.array([model.predict(p).require(field) <= 0 for p in x])
                np.testing.assert_array_equal(predicted, expected)
                metrics = namespace['classification_metrics'](y <= 0, predicted)
                self.assertAlmostEqual(metrics['region_error'], float(np.mean(expected != (y <= 0))))
                if 'epistemic_variance' in model.capabilities:
                    self.assertTrue(0 <= diagnostic <= .5)
                else:
                    self.assertIsNone(diagnostic)

    def test_zero_variance_and_missing_capabilities_are_explicit(self):
        class Exact:
            capabilities = {'mean', 'epistemic_variance'}

            def predict(self, point):
                return Prediction(mean=point[0], epistemic_variance=0)

        _, diagnostic = namespace['predict_for_analysis'](Exact(), [[-1], [0], [1]])
        self.assertAlmostEqual(diagnostic, 1 / 6)
        with self.assertRaises(CompatibilityError):
            namespace['predict_for_analysis'](type('Unsupported', (), {'capabilities': set()})(), [[1]])

    def test_saved_kriging_theta_is_used_instead_of_initial_theta(self):
        x = np.array([[-2.], [-.5], [.5], [2.]])
        y = x[:, 0] ** 2 - .5
        cfg = {'factory': 'metamodels.ordinary_kriging:OrdinaryKriging', 'theta': [1.1], 'optimize': True}
        saved_model = create_metamodel(dict(cfg, theta=[3.7], optimize=False))
        saved_model.fit(x, y)
        record = dict(iteration=0, n_true_calls=4, training_log=saved_model.training_log)
        run = dict(config={'metamodel': cfg}, evaluations=[record], by_call={4: record},
                   calls=[dict(x=a.tolist(), y=float(b)) for a, b in zip(x, y)], folder=Path('test'))
        _, fitted = next(namespace['replay_models'](run, [4]))
        np.testing.assert_allclose(fitted.training_log['theta'], [3.7])
        np.testing.assert_allclose(fitted.predict_moments(x)[0], saved_model.predict_moments(x)[0])

    def test_saved_svm_gamma_skips_intermediate_iterations_and_cv(self):
        x = np.array([[-2.0, -1.0], [-1.5, -0.5], [-0.5, 0.2], [0.5, -0.2], [1.5, 0.5], [2.0, 1.0]])
        y = np.array([-1.0, -0.5, -0.2, 0.3, 0.8, 1.2])
        cfg = {'factory': 'metamodels.svm:SVMClassifier', 'C': 100.0, 'gamma': 'cv', 'cv_folds': 2, 'seed': 7}
        saved_model = create_metamodel(dict(cfg, gamma=1.25))
        saved_model.fit(x, y)
        rec_early = dict(iteration=0, n_true_calls=4, training_log=dict(saved_model.training_log, n_samples=4))
        rec_target = dict(iteration=2, n_true_calls=6, training_log=saved_model.training_log)
        run = dict(config={'metamodel': cfg}, evaluations=[rec_early, rec_target],
                   by_call={4: rec_early, 6: rec_target},
                   calls=[dict(x=a.tolist(), y=float(b)) for a, b in zip(x, y)], folder=Path('test'))
        replayed = list(namespace['replay_models'](run, [6]))
        self.assertEqual(len(replayed), 1)
        _, fitted = replayed[0]
        self.assertEqual(fitted.gamma, 1.25)
        np.testing.assert_allclose(fitted.training_log['gamma'], 1.25)
        np.testing.assert_allclose(fitted.predict_decision_function(x), saved_model.predict_decision_function(x))

    def test_stateful_plugin_replays_history_once_per_iteration(self):
        class Stateful:
            def __init__(self):
                self.fits = []

            def fit(self, x, y):
                self.fits.append(len(x))
                self.training_log = {'n_samples': len(x)}

        records = [dict(iteration=i, n_true_calls=n, training_log={'n_samples': n})
                   for i, n in [(0, 2), (0, 2), (1, 3), (2, 4), (2, 4)]]
        run = dict(config={'metamodel': {'plugin': 'stateful'}}, evaluations=records,
                   by_call={r['n_true_calls']: r for r in records},
                   calls=[{'x': [i], 'y': i} for i in range(4)], folder=Path('test'))
        model = Stateful()
        original = namespace['create_metamodel']
        namespace['create_metamodel'] = lambda cfg: model
        try:
            output = list(namespace['replay_models'](run, [4]))
        finally:
            namespace['create_metamodel'] = original
        self.assertEqual(model.fits, [2, 3, 4])
        self.assertEqual(len(output), 1)

    def test_problem_sampler_and_metrics_edge_cases(self):
        problem = namespace['create_problem']({'factory': 'g:Problem', 'type': 'linear_normal', 'dimension': 2})
        a = namespace['sample_inputs'](problem, 42, 10)
        np.testing.assert_array_equal(a, namespace['sample_inputs'](problem, 42, 10))
        self.assertEqual(a.shape, (10, 2))
        self.assertIsNone(namespace['classification_metrics']([False, False], [False, True])['failure_miss_rate'])
        metrics = namespace['classification_metrics']([True, True, False, False], [False, True, True, False])
        self.assertEqual(metrics['pf_relative_error_same_set'], 0)
        self.assertEqual(metrics['region_error'], .5)

    def test_run_without_selected_checkpoints_does_not_fit(self):
        self.assertEqual(list(namespace['replay_models']({}, [])), [])


if __name__ == '__main__':
    unittest.main()
