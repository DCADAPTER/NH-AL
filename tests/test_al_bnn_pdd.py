"""Unit and integration tests for P31 AL-BNN-PDD modular components."""
import contextlib
import importlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
import numpy as np

from adaptive import BNNUncertaintyAcquisition
from evaluation import PluginMCEvaluation
from metamodels.bnn import BayesianNeuralNetwork
from metamodels.bnn_citation import BayesianNeuralNetwork as CitationBayesianNeuralNetwork
from pipeline import ROOT, execute, prepare, prepare_runs, read_config
from g import Problem

ALBNNPDDStop = importlib.import_module("stop.AL-BNN-PDD").Stop


class ALBNNPDDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(20261031)
        cls.X = rng.normal(size=(24, 2))
        cls.Y = np.asarray(
            [10.0 - sum(v * v - 5.0 * math.cos(2.0 * math.pi * v) for v in row) for row in cls.X],
            dtype=float,
        )
        cls.model = BayesianNeuralNetwork({
            "hidden_units": 10,
            "epochs": 200,
            "train_samples": 3,
            "posterior_samples": 32,
            "batch_size": 7,
            "pdd_order": 3,
            "pdd_sobol_size": 64,
            "seed": 42,
        })
        cls.model.fit(cls.X, cls.Y)

    def test_predict_moments_matches_single_point_predict(self):
        test_pts = np.random.default_rng(99).normal(size=(19, 2))
        means, variances = self.model.predict_moments(test_pts)
        self.assertEqual(means.shape, (19,))
        self.assertEqual(variances.shape, (19,))
        for i, pt in enumerate(test_pts):
            pred = self.model.predict(pt)
            self.assertAlmostEqual(means[i], pred.mean, places=11)
            self.assertAlmostEqual(variances[i], pred.epistemic_variance, places=11)

    def test_pdd_legendre_basis_and_moments(self):
        # Check exact Legendre orthonormality on [-1, 1] under uniform density 1/2
        nodes, weights = np.polynomial.legendre.leggauss(8)
        basis = BayesianNeuralNetwork._compute_basis_legendre(nodes[:, None], order=3)
        self.assertEqual(basis.shape, (8, 4))
        gram = 0.5 * (basis.T * weights) @ basis
        np.testing.assert_allclose(gram, np.eye(4), atol=1e-14)

        pdd_mean, pdd_var, coeffs = self.model.estimate_pdd_moments()
        self.assertEqual(len(coeffs), 1 + 2 * 3)
        self.assertAlmostEqual(pdd_mean, float(coeffs[0]), places=12)
        self.assertAlmostEqual(pdd_var, float(np.sum(coeffs[1:] ** 2)), places=12)
        self.assertIn("pdd_mean", self.model.training_log)
        self.assertIn("pdd_variance", self.model.training_log)

    def test_pre_retrain_relative_error_and_snapshot_determinism(self):
        cfg = {
            "hidden_units": 6,
            "epochs": 80,
            "train_samples": 2,
            "posterior_samples": 16,
            "seed": 19,
        }
        seq_model = BayesianNeuralNetwork(cfg)
        seq_model.fit(self.X[:10], self.Y[:10])
        self.assertIsNone(seq_model.last_pre_retrain_rel_error)
        self.assertEqual(len(seq_model.pre_retrain_error_history), 0)

        pred_10, _ = seq_model.predict_moments(self.X[10:11])
        expected_err = float(abs(pred_10[0] - self.Y[10]) / max(abs(self.Y[10]), 1e-8))
        seq_model.fit(self.X[:11], self.Y[:11])
        self.assertAlmostEqual(seq_model.last_pre_retrain_rel_error, expected_err, places=11)
        self.assertEqual(len(seq_model.pre_retrain_error_history), 1)

        direct_model = BayesianNeuralNetwork(cfg)
        direct_model.fit(self.X[:11], self.Y[:11])
        self.assertEqual(seq_model.snapshot, direct_model.snapshot)

    def test_bnn_uncertainty_acquisition_scores_and_analytic_gradient(self):
        acq = BNNUncertaintyAcquisition(self.model)
        pts = np.asarray([[0.25, -0.4], [-0.7, 0.3], [1.1, -0.8]], dtype=float)
        batch_scores = acq.score_many(pts)
        for i, pt in enumerate(pts):
            single = acq.score(pt)
            self.assertAlmostEqual(batch_scores[i], single, places=11)
            self.assertAlmostEqual(acq.energy(pt), -(single ** 2), places=11)
            grad = acq.energy_gradient(pt)
            h = 1e-5
            for j in range(2):
                hi = pt.copy()
                lo = pt.copy()
                hi[j] += h
                lo[j] -= h
                num_grad = (acq.energy(hi) - acq.energy(lo)) / (2.0 * h)
                self.assertAlmostEqual(grad[j], num_grad, delta=1e-4 * max(1.0, abs(num_grad)))

    def test_citation_bnn_reuses_tuned_parameters_and_predicts_frozen_posterior(self):
        config = {
            "initial_epochs": 4,
            "adaptive_epochs": 3,
            "posterior_samples": 8,
            "prediction_batch_size": 5,
            "hidden_dim1": 8,
            "hidden_dim2": 6,
            "training_batch_size": 8,
            "pdd_sobol_size": 8,
            "hyperparameter_search": {"enabled": False},
            "seed": 77,
        }
        model = CitationBayesianNeuralNetwork(config)
        model.fit(self.X[:12], self.Y[:12])
        first_hyperparameters = dict(model.best_bnn_params)
        means, variances = model.predict_moments(self.X[12:16])
        self.assertEqual(means.shape, (4,))
        self.assertTrue(np.all(variances > 0))
        acquisition = BNNUncertaintyAcquisition(model)
        point = self.X[12].copy()
        analytic = np.asarray(acquisition.energy_gradient(point))
        numerical = np.empty_like(point)
        step = 1e-4
        for dimension in range(len(point)):
            delta = np.zeros_like(point)
            delta[dimension] = step
            numerical[dimension] = (
                acquisition.energy(point + delta) - acquisition.energy(point - delta)
            ) / (2 * step)
        np.testing.assert_allclose(analytic, numerical, rtol=2e-2, atol=2e-3)

        model.fit(self.X[:13], self.Y[:13])
        self.assertEqual(model.best_bnn_params, first_hyperparameters)
        self.assertEqual(model.training_log["epochs_requested"], config["adaptive_epochs"])
        self.assertEqual(model.training_log["n_samples"], 13)

    def test_citation_bnn_runs_bayesian_hyperparameter_search(self):
        model = CitationBayesianNeuralNetwork({
            "initial_epochs": 2,
            "adaptive_epochs": 2,
            "posterior_samples": 8,
            "prediction_batch_size": 8,
            "pdd_sobol_size": 8,
            "hyperparameter_search": {
                "enabled": True,
                "calls": 2,
                "initial_points": 2,
                "epochs": 2,
                "folds": 2,
            },
            "seed": 81,
        })
        model.fit(self.X[:12], self.Y[:12])
        self.assertEqual(model.training_log["hyperparameter_search_calls"], 2)
        self.assertEqual(model.training_log["optimizer"], "AdamW")
        self.assertEqual(model.training_log["scheduler"], "CosineAnnealingLR")
        self.assertEqual(model.training_log["epochs_requested"], 2)
        json.dumps(model.training_log, allow_nan=False)
        self.assertIn(model.training_log["activation"], {
            "relu", "elu", "leaky_relu", "gelu"
        })

    def test_al_bnn_pdd_stop_plugin_decisions(self):
        class DummyModel:
            X = [[0.0, 0.0]]
            pre_retrain_error_history = [0.25, 0.08, 0.05]
            last_pre_retrain_rel_error = 0.05
            pdd_mean = 4.2
            pdd_std = 1.5
            pdd_moment_history = [(4.0, 1.6), (4.2, 1.5)]

        class DummyAcq:
            kind = "bnn_std"
            score_calls = 0
            def score_many(self, points):
                self.score_calls += len(points)
                return np.full(len(points), 0.3, dtype=float)

        stop = ALBNNPDDStop({
            "population_mode": "holdout",
            "error_threshold": 0.10,
            "min_window": 2,
            "max_mc_cov": 0.05,
        })
        res = stop.evaluate(DummyModel(), DummyAcq(), [[1.0, 1.0], [2.0, 2.0]], {"mc_cov": 0.03})
        self.assertTrue(res["learning_converged"])
        self.assertTrue(res["mc_precision_met"])
        self.assertTrue(res["converged"])
        self.assertTrue(res["stop"])
        self.assertFalse(res["expand_population"])
        self.assertEqual(res["stop_reason"], "converged_holdout_al_bnn_pdd")
        self.assertAlmostEqual(res["window_max_rel_error"], 0.08, places=12)
        self.assertEqual(res["bnn_scored_points"], 0)
        self.assertIsNone(res["population_max_bnn_std"])
        self.assertIsNone(res["population_mean_bnn_std"])
        self.assertEqual(DummyAcq.score_calls, 0)

        # When learning converged but CoV > max_mc_cov, expand_population must be True
        res_expand = stop.evaluate(DummyModel(), DummyAcq(), [[1.0, 1.0]], {"mc_cov": 0.09})
        self.assertTrue(res_expand["learning_converged"])
        self.assertFalse(res_expand["converged"])
        self.assertTrue(res_expand["expand_population"])

        thresholded_stop = ALBNNPDDStop({
            "population_mode": "holdout",
            "error_threshold": 0.10,
            "min_window": 2,
            "max_mc_cov": 0.05,
            "max_std_threshold": 0.5,
        })
        thresholded_acquisition = DummyAcq()
        thresholded = thresholded_stop.evaluate(
            DummyModel(), thresholded_acquisition,
            [[1.0, 1.0], [2.0, 2.0]], {"mc_cov": 0.03},
        )
        self.assertEqual(thresholded["bnn_scored_points"], 2)
        self.assertEqual(thresholded_acquisition.score_calls, 2)

    def test_truncated_normal_problem_and_initial_design(self):
        cfg = read_config(ROOT / "configs/rastrigin_2d/AL-BNN-PDD.yaml")
        problem = Problem(cfg["problem"])
        self.assertEqual(problem.input_distribution,
                         "truncated_standard_normal_independent")
        self.assertEqual(problem.bound, 3.0)
        points = problem.sample(__import__("random").Random(7), 2000)
        self.assertTrue(all(abs(v) <= 3.0 for x in points for v in x))

        pipeline = prepare(cfg, "reference")
        self.assertTrue(all(problem.admissible(x) for x in pipeline.initial_points))
        self.assertIn("|X_i|<=3.0", problem.target)
        self.assertEqual(len(pipeline.initial_points), 500)
        self.assertEqual(pipeline.initial_metadata["criterion"],
                         "maximin_euclidean_in_physical_domain")
        unit_points = (np.asarray(pipeline.initial_points) + 3.0) / 6.0
        physical_points = np.asarray(pipeline.initial_points)
        pairwise_distances = np.linalg.norm(
            physical_points[:, None, :] - physical_points[None, :, :], axis=2
        )
        np.fill_diagonal(pairwise_distances, np.inf)
        self.assertAlmostEqual(
            float(pairwise_distances.min()),
            pipeline.initial_metadata["min_distance"],
            places=12,
        )
        expected_strata = np.arange(500)
        for dimension in range(2):
            np.testing.assert_array_equal(
                np.sort(np.floor(unit_points[:, dimension] * 500).astype(int)),
                expected_strata,
            )

    def test_config_and_paired_pipeline_execution(self):
        cfg = read_config(ROOT / "configs/rastrigin_2d/AL-BNN-PDD.yaml")
        self.assertEqual(cfg["problem"]["type"], "rastrigin")
        self.assertEqual(cfg["problem"]["dimension"], 2)
        self.assertEqual(cfg["problem"]["truncation_sigma"], 3.0)
        self.assertEqual(cfg["initial_design"]["method"], "maximin_lhs")
        self.assertEqual(cfg["initial_design"]["size"], 500)
        self.assertEqual(cfg["evaluation"]["stop"]["error_threshold"], 0.05)
        self.assertEqual(cfg["sampling"]["pool_size"], 10000)
        self.assertEqual(cfg["evaluation"]["integration_size"], 10000)
        self.assertEqual(cfg["evaluation"]["population_increment"], 10000)

        # Fast smoke test for paired Reference + NH execution
        cfg["initial_design"].update(size=4, restarts=1, iterations=10)
        cfg["metamodel"].update(
            initial_epochs=60,
            adaptive_epochs=60,
            posterior_samples=16,
            prediction_batch_size=32,
            hidden_dim1=8,
            hidden_dim2=6,
        )
        cfg["metamodel"]["hyperparameter_search"]["enabled"] = False
        cfg["sampling"]["pool_size"] = 24
        cfg["evaluation"].update(integration_size=30, max_true_calls=6)
        cfg["nh"].update(steps=2, max_paths=1)
        cfg["nh"]["child"].update(maxiter=5, maxfun=15)

        runs = prepare_runs(cfg, "paired")
        self.assertIn("reference", runs)
        self.assertIn("nh", runs)

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp) / "al_bnn_pdd_paired"
            result = execute(cfg, "paired", out)
            for mode in ("reference", "nh"):
                self.assertEqual(result[mode]["n_true_calls"], 6)
                eval_rows = [
                    json.loads(line)
                    for line in (out / mode / "evaluation.jsonl").read_text(encoding="utf-8").splitlines()
                ]
                self.assertEqual(len(eval_rows), 3)
                self.assertIsNone(eval_rows[0]["pre_retrain_rel_error"])
                self.assertIsNotNone(eval_rows[1]["pre_retrain_rel_error"])
                self.assertIsNotNone(eval_rows[1]["pdd_mean"])
                self.assertIsNotNone(eval_rows[1]["pdd_std"])


if __name__ == "__main__":
    unittest.main()
