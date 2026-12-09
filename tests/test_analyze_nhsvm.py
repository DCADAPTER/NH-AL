"""Check the notebook's Prob6 reference against the actual legacy sources."""
import ast
import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from g import Problem


ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT.parent / "NHSVM"
namespace = dict(np=np, pd=pd, json=json)
notebook = json.loads((ROOT / "notebooks" / "Analyze_NHSVM.ipynb").read_text(encoding="utf-8"))
for cell in notebook["cells"]:
    if cell["cell_type"] == "code":
        tree = ast.parse("".join(cell["source"]))
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in {"rastrigin_response", "estimate_reference_pf", "xadd_history"}]
        exec(compile(ast.Module(body=functions, type_ignores=[]), "notebook", "exec"), namespace)


class AnalyzeNHSVMTests(unittest.TestCase):
    def test_xadd_history_excludes_current_and_future_rows(self):
        frame = pd.DataFrame(dict(Ntrain=[10, 11, 12],
                                  Xadd=['[[1, 2]]', '[[3, 4]]', '[[5, 6]]']))
        points = namespace["xadd_history"](frame, 12, 10)
        np.testing.assert_array_equal(points, [[1, 2], [3, 4]])
        self.assertEqual(namespace["xadd_history"](frame, 10, 10).shape, (0, 2))
        with self.assertRaisesRegex(ValueError, "이력 불완전"):
            namespace["xadd_history"](frame.drop(index=1), 12, 10)

    @unittest.skipUnless((LEGACY / "obj.py").is_file(), "NHSVM legacy code not available")
    def test_response_and_distribution_match_actual_prob6_sources(self):
        # Execute only the legacy Problem class, avoiding its training-module imports.
        tree = ast.parse((LEGACY / "obj.py").read_text(encoding="utf-8"))
        problem_class = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                             and node.name == "Problem")
        legacy_namespace = dict(np=np, List=list)
        exec(compile(ast.Module(body=[problem_class], type_ignores=[]), "obj.py", "exec"), legacy_namespace)
        main_tree = ast.parse((LEGACY / "Main_module.py").read_text(encoding="utf-8"))
        main = next(node for node in main_tree.body if isinstance(node, ast.FunctionDef) and node.name == "HSVM")
        prob6 = next(case for node in ast.walk(main) if isinstance(node, ast.Match)
                     for case in node.cases if isinstance(case.pattern, ast.MatchValue)
                     and isinstance(case.pattern.value, ast.Constant) and case.pattern.value.value == "6")
        assignments = [node for node in prob6.body if isinstance(node, ast.Assign)]
        settings = {}
        exec(compile(ast.Module(body=assignments, type_ignores=[]), "Prob6", "exec"), settings)
        self.assertEqual(settings["p"], 2)
        legacy_problem = legacy_namespace["Problem"](
            "6", settings["dist"], settings["p"], settings["mean"], settings["deviation"], 0, 0)
        points = np.vstack([[[0., 0.], [.5, .5], [1., 1.]], np.random.default_rng(9).normal(size=(100, 2))])
        np.testing.assert_allclose(namespace["rastrigin_response"](points, 10), legacy_problem.g(points))
        nhal_problem = Problem(dict(type="rastrigin", dimension=2, search_bound=None))
        np.testing.assert_allclose(namespace["rastrigin_response"](points, 5), [nhal_problem.g(x) for x in points])
        self.assertNotEqual(legacy_problem.g(points[:1])[0], nhal_problem.g(points[0]))

        spec = importlib.util.spec_from_file_location("legacy_sampling", LEGACY / "Sampling.py")
        sampling = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sampling)
        with patch.object(sampling.qmc, "LatinHypercube") as sampler:
            sampler.return_value.random.return_value = np.array([[.25, .75]])
            actual = sampling.LHS(1, settings["p"], settings["dist"])
        np.testing.assert_allclose(actual, 2 * sampling.norm.ppf([[.25, .75]]))

    def test_reference_mc_counts_match_independent_calculation(self):
        seed, count = 31, 100_001  # Also exercise the second evaluation batch.
        table = namespace["estimate_reference_pf"](count, seed)
        z = np.random.default_rng(seed).normal(size=(count, 2))
        for row in table.itertuples():
            x = row.input_sd * z
            g = 10 - (x * x - row.amplitude * np.cos(2 * np.pi * x)).sum(axis=1)
            expected = np.count_nonzero(g <= 0)
            self.assertEqual(row.failures, expected)
            self.assertEqual(row.pf, expected / count)
            self.assertLess(row.mc95_low, row.pf)
            self.assertGreater(row.mc95_high, row.pf)


if __name__ == "__main__":
    unittest.main()
