"""Unit and integration tests for P16 ASVM-MCS methodology.

Validates:
1. ASVMAcquisition score, score_many, margin filtering, and analytical gradients.
2. stop.ASVM-MCS:Stop ratio calculation, exponential curve fitting, and convergence rules.
3. SVMClassifier vectorized decision function and cross-validation options.
4. End-to-end pipeline execution in Reference and NH modes.
"""
import contextlib
import io
import math
import random
import tempfile
import unittest
from pathlib import Path
import numpy as np

from adaptive import ASVMAcquisition, BatchedPoolSelector
from g import Problem
from metamodels import CompatibilityError, create_metamodel, validate_pipeline
from metamodels.contracts import Prediction
from metamodels.svm import SVMClassifier
from nh import NestedHamiltonianPrototype
from pipeline import ROOT, execute, prepare, prepare_runs, read_config, run
import stop


class ASVMMCSTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem = Problem({"type": "four_branch", "dimension": 2, "k": 6.0})
        # Generate small dataset containing both safe and failure points
        rng = np.random.default_rng(42)
        u = rng.uniform(-3.5, 3.5, size=(24, 2))
        y = np.asarray([cls.problem.g(x) for x in u])
        cls.X = u
        cls.Y = y
        cls.svm = SVMClassifier({"kernel": "rbf", "C": 1000.0, "gamma": "scale", "seed": 42})
        cls.svm.fit(cls.X, cls.Y)

    def test_svm_vectorized_decision_function(self):
        pts = self.problem.sample(random.Random(10), 30)
        vec_scores = self.svm.predict_decision_function(pts)
        self.assertEqual(len(vec_scores), len(pts))
        for i, pt in enumerate(pts):
            single = self.svm.predict(pt).decision_function
            self.assertAlmostEqual(vec_scores[i], single, places=7)

    def test_svm_gamma_cv_option(self):
        model_cv = SVMClassifier({"kernel": "rbf", "C": 100.0, "gamma": "cv", "cv_folds": 3, "seed": 7})
        model_cv.fit(self.X, self.Y)
        self.assertIn("gamma", model_cv.training_log)
        self.assertGreater(model_cv.training_log["gamma"], 0)

    def test_asvm_acquisition_contracts_and_scoring(self):
        acq = ASVMAcquisition(self.svm)
        self.assertEqual(acq.direction, "min")
        self.assertEqual(acq.kind, "asvm")
        self.assertIn("decision_function", acq.required_capabilities)
        self.assertIn("decision_gradient", acq.gradient_required_capabilities)

        candidates = self.problem.sample(random.Random(20), 50)
        scores = acq.score_many(candidates)
        self.assertEqual(len(scores), len(candidates))
        self.assertTrue(np.all(np.isfinite(scores)))

        # Individual score should be consistent
        single = acq.score(candidates[0])
        self.assertAlmostEqual(scores[0], single, places=6)

    def test_asvm_acquisition_prefers_points_inside_margin(self):
        acq = ASVMAcquisition(self.svm)
        candidates = self.problem.sample(random.Random(33), 100)
        scores = acq.score_many(candidates)
        dec_vals = np.abs(self.svm.predict_decision_function(candidates))
        in_margin = dec_vals < 1.0

        if np.any(in_margin) and np.any(~in_margin):
            min_inside = np.min(scores[in_margin])
            min_outside = np.min(scores[~in_margin])
            self.assertLess(min_inside, min_outside)
            self.assertGreaterEqual(min_outside, acq.penalty)

    def test_asvm_acquisition_energy_gradient(self):
        acq = ASVMAcquisition(self.svm)
        candidates = self.problem.sample(random.Random(15), 40)
        acq.score_many(candidates)

        test_points = [[0.5, 0.5], [-1.0, 1.2], [1.5, -0.8]]
        h = 1e-6
        for pt in test_points:
            grad = acq.energy_gradient(pt)
            for j in range(2):
                hi = list(pt)
                lo = list(pt)
                hi[j] += h
                lo[j] -= h
                numerical = (acq.energy(hi) - acq.energy(lo)) / (2 * h)
                self.assertAlmostEqual(grad[j], numerical, delta=2e-4 * max(1.0, abs(numerical)))

    def test_stop_plugin_evaluation_and_exponential_fit(self):
        import importlib
        StopClass = importlib.import_module("stop.ASVM-MCS").Stop
        stop_plugin = StopClass({
            "epsilon1": 0.05,
            "epsilon2": 0.05,
            "max_mc_cov": 0.1,
            "min_history": 3,
        })
        self.assertTrue(stop_plugin.requires_shared_population)
        self.assertFalse(stop_plugin.requires_independent_population)

        pop = self.problem.sample(random.Random(5), 100)
        metrics = {"mc_cov": 0.04, "pf_surrogate": 0.01}

        # Mock history to simulate exponential decay
        stop_plugin.delta_history = [0.20, 0.08]
        # Evaluate step 3 with small delta
        class MockModel:
            capabilities = frozenset({"decision_function"})
            def predict_decision_function(self, pts):
                # Return decision functions far outside margin (e.g. 5.0) except 1 point
                vals = np.full(len(pts), 5.0)
                vals[0] = 0.1
                return vals

        res = stop_plugin.evaluate(MockModel(), None, pop, metrics)
        self.assertEqual(res["delta"], 0.01)
        self.assertIsNotNone(res["delta_fitted"])
        self.assertIsNotNone(res["delta_slope"])
        self.assertTrue(res["learning_converged"])
        self.assertTrue(res["mc_precision_met"])
        self.assertTrue(res["converged"])
        self.assertEqual(res["stop_reason"], "converged_asvm_mcs")

    def test_stop_plugin_requests_population_expansion_on_poor_precision(self):
        import importlib
        StopClass = importlib.import_module("stop.ASVM-MCS").Stop
        stop_plugin = StopClass({
            "epsilon1": 0.1,
            "epsilon2": 0.1,
            "max_mc_cov": 0.02,
            "min_history": 2,
        })
        pop = self.problem.sample(random.Random(5), 50)
        # mc_cov = 0.08 > max_mc_cov = 0.02
        metrics = {"mc_cov": 0.08, "pf_surrogate": 0.01}
        stop_plugin.delta_history = [0.05]

        class MockModel:
            capabilities = frozenset({"decision_function"})
            def predict_decision_function(self, pts):
                return np.full(len(pts), 10.0)  # 0 points in margin

        res = stop_plugin.evaluate(MockModel(), None, pop, metrics)
        self.assertTrue(res["learning_converged"])
        self.assertFalse(res["mc_precision_met"])
        self.assertFalse(res["converged"])
        self.assertTrue(res["expand_population"])

    def test_pipeline_validation_and_compatibility(self):
        cfg = read_config(ROOT / "configs/rastrigin_2d/ASVM-MCS.yaml")
        pair = prepare_runs(cfg, "paired")
        self.assertIn("reference", pair)
        self.assertIn("nh", pair)

        # Incompatible metamodel without decision_function must raise CompatibilityError
        cfg_bad = dict(cfg)
        cfg_bad["metamodel"] = {"plugin": "gp"}
        with self.assertRaises(CompatibilityError):
            prepare(cfg_bad, "reference")

    def test_asvm_mcs_full_paired_execution(self):
        cfg = read_config(ROOT / "configs/rastrigin_2d/ASVM-MCS.yaml")
        cfg["initial_design"]["size"] = 16
        cfg["sampling"]["pool_size"] = 300
        cfg["evaluation"]["integration_size"] = 300
        cfg["evaluation"]["max_true_calls"] = 18
        cfg["evaluation"]["stop"]["min_history"] = 2
        cfg["nh"]["steps"] = 3
        cfg["nh"]["max_paths"] = 2

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp) / "asvm_run"
            summaries = execute(cfg, "paired", out)
            for mode in ("reference", "nh"):
                summary = summaries[mode]
                self.assertEqual(summary["n_true_calls"], 18)
                self.assertEqual(summary["final"]["stop_reason"], "budget_exhausted")
                self.assertIn("delta", summary["final"])
                output_dir = out / mode
                self.assertTrue((output_dir / "summary.json").exists())
                self.assertTrue((output_dir / "selection.jsonl").exists())
                self.assertTrue((output_dir / "evaluation.jsonl").exists())


if __name__ == "__main__":
    unittest.main()

