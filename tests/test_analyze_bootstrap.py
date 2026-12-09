"""Check paired resampling, absolute-error improvement and endpoint selection."""
import ast
import json
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import bootstrap


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "Analyze_bootstrap.ipynb"
namespace = dict(np=np, pd=pd, json=json, warnings=warnings, bootstrap=bootstrap)
helpers = {"problem_label", "build_pairs", "build_terminal_pairs", "improvement_statistic", "paired_bootstrap"}
for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
    if cell["cell_type"] == "code":
        functions = [node for node in ast.parse("".join(cell["source"])).body
                     if isinstance(node, ast.FunctionDef) and node.name in helpers]
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(NOTEBOOK), "exec"), namespace)


class AnalyzeBootstrapTests(unittest.TestCase):
    def test_absolute_value_is_applied_before_averaging(self):
        result, draws = namespace["paired_bootstrap"]([-.9, .9], [.1, -.1], 100, seed=7)
        self.assertAlmostEqual(result["mean_improvement_scaled"], 80.)
        self.assertEqual(result["mean_reference_scaled"], 0)
        np.testing.assert_allclose(draws, 80.)

    def test_resampling_preserves_run_pairs(self):
        result, draws = namespace["paired_bootstrap"]([1, 2, 3, 4], [0, 1, 2, 3], 100, seed=42)
        np.testing.assert_array_equal(draws, np.full(100, 100.))
        self.assertEqual(result["ci_low_scaled"], 100.)
        self.assertEqual(result["ci_high_scaled"], 100.)
        self.assertIn("degenerate", result["status"])

    def test_nonconstant_interval_matches_scipy_paired_bootstrap(self):
        reference = np.array([-.8, .4, .2, -.5, .9])
        proposed = np.array([.4, -.3, .5, .1, -.4])
        actual, draws = namespace["paired_bootstrap"](reference, proposed, 400, .95, 12, "BCa")
        expected = bootstrap((reference, proposed),
                             lambda a, b, axis: np.mean(np.abs(a) - np.abs(b), axis=axis),
                             paired=True, vectorized=True, n_resamples=400, batch=512,
                             confidence_level=.95, method="BCa", rng=np.random.default_rng(12))
        np.testing.assert_allclose(draws, 100 * expected.bootstrap_distribution)
        self.assertAlmostEqual(actual["ci_low_scaled"], 100 * expected.confidence_interval.low)
        self.assertAlmostEqual(actual["ci_high_scaled"], 100 * expected.confidence_interval.high)

    def test_invalid_inference_inputs_are_rejected(self):
        for reference, proposed in [([1], [0]), ([1, 2], [1]), ([np.nan, 1], [0, 0])]:
            with self.assertRaises(ValueError):
                namespace["paired_bootstrap"](reference, proposed, 100)

    def test_pair_construction_excludes_incomplete_metrics_and_duplicates(self):
        rows = [dict(problem="p", experiment="A", repetition=rep, n_true_calls=100,
                     mode=mode, metric=metric, error=value, evaluation_id="same-test")
                for rep in ["r1", "r2"] for mode in ["reference", "nh"]
                for metric, value in [("pf", -.5), ("mis", .6)]]
        frame = pd.DataFrame(rows[:-1])  # r2 has no proposed misclassification metric.
        pairs, missing = namespace["build_pairs"](frame, ["pf", "mis"])
        self.assertEqual(pairs.repetition.tolist(), ["r1"])
        self.assertEqual(missing.repetition.tolist(), ["r2"])
        with self.assertRaisesRegex(ValueError, "중복"):
            namespace["build_pairs"](pd.concat([frame, frame.iloc[:1]]), ["pf", "mis"])


    def test_negative_infinity_pf_is_kept_for_metric_specific_exclusion(self):
        rows = [dict(problem="p", experiment="A", repetition=rep, n_true_calls=100,
                     mode=mode, metric=metric, error=value, pf_test_prediction=pf,
                     evaluation_id="same-test")
                for rep in ["r1", "r2"] for mode in ["reference", "nh"]
                for metric, value, pf in [("pf", -np.inf if rep == "r1" else -.5,
                                            0.0 if rep == "r1" else .1), ("mis", .8, .1)]]
        paired, missing = namespace["build_terminal_pairs"](pd.DataFrame(rows), ["pf", "mis"])
        self.assertEqual(len(paired), 2)
        self.assertTrue(missing.empty)
        self.assertTrue(np.isneginf(paired.loc[paired.repetition.eq("r1"), "reference__pf"]).all())
        self.assertEqual(np.isfinite(paired["reference__mis"]).sum(), 2)

    def test_terminal_pair_uses_each_modes_own_final_call(self):
        rows = [dict(problem="p", experiment="A", repetition=rep, n_true_calls=calls,
                     mode=mode, metric=metric, error=value, pf_test_prediction=.1,
                     evaluation_id="same-test")
                for rep in ["r1", "r2"]
                for mode, calls in [("reference", 600), ("nh", 529 if rep == "r1" else 400)]
                for metric, value in [("pf", -.5), ("mis", .6)]]
        paired, missing = namespace["build_terminal_pairs"](pd.DataFrame(rows), ["pf", "mis"])
        self.assertEqual(len(paired), 2)
        self.assertTrue(missing.empty)
        self.assertEqual(paired.reference_final_calls.tolist(), [600, 600])
        self.assertEqual(paired.nh_final_calls.tolist(), [529, 400])
        with self.assertRaisesRegex(ValueError, "중복"):
            namespace["build_terminal_pairs"](pd.concat([pd.DataFrame(rows), pd.DataFrame(rows[:1])]),
                                              ["pf", "mis"])



if __name__ == "__main__":
    unittest.main()
