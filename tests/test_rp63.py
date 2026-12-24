"""Tests for RP63 (Depina 2016) problem definition and its 5 method configs."""
import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from g import ArrayNormalProblem, Problem
from pipeline import ROOT, read_config
from run import main as run_main


class RP63Tests(unittest.TestCase):
    def test_rp63_formula_and_validation(self):
        p = Problem({"type": "rp63", "dimension": 100, "search_bound": None})
        self.assertEqual(p.d, 100)
        self.assertIsNone(p.exact_pf())
        self.assertAlmostEqual(p.g([0.0] * 100), -4.5)
        self.assertAlmostEqual(p.g([1.0] + [0.0] * 99), -5.5)
        self.assertAlmostEqual(p.g([1.0] * 100), 0.1 * 99 - 1.0 - 4.5)
        x = np.random.default_rng(2026).normal(size=100)
        expected = 0.1 * float(np.sum(x[1:] ** 2)) - float(x[0]) - 4.5
        self.assertAlmostEqual(p.g(x), expected)

        arr_p = ArrayNormalProblem({"type": "rp63", "dimension": 100, "search_bound": None})
        self.assertAlmostEqual(arr_p.g(x), expected)

        with self.assertRaises(ValueError):
            Problem({"type": "rp63", "dimension": 1})

    def test_rp63_reference_failure_probability(self):
        p = Problem({"type": "rp63", "dimension": 100, "search_bound": None})
        rng = np.random.default_rng(12345)
        samples = rng.standard_normal((200_000, 100))
        values = 0.1 * np.sum(samples[:, 1:] ** 2, axis=1) - samples[:, 0] - 4.5
        self.assertAlmostEqual(p.g(samples[0]), float(values[0]))
        pf = float(np.mean(values <= 0))
        self.assertAlmostEqual(pf, 3.79e-4, delta=1.5e-4)

    def test_all_five_rp63_configs_preflight_paired(self):
        methods = ("AK-MCS-U", "AK-MCS-EFF", "AK-MCS-C2", "ABSVR-Epsilon", "ABSVR-SSIS-Epsilon")
        cfg_dir = ROOT / "configs" / "rp63"
        for method in methods:
            path = cfg_dir / f"{method}.yaml"
            with self.subTest(method=method):
                self.assertTrue(path.is_file(), f"Missing {path}")
                cfg = read_config(path)
                self.assertEqual(cfg["problem"]["factory"], "g:ArrayNormalProblem")
                self.assertEqual(cfg["problem"]["type"], "rp63")
                self.assertEqual(cfg["problem"]["dimension"], 100)
                self.assertIsNone(cfg["problem"]["search_bound"])
                self.assertEqual(cfg["sample_storage"], "seeded_problem_sample")
                self.assertEqual(cfg["initial_design"]["input_file"], "designs/rastrigin100d_olhd30.npz")
                self.assertEqual(cfg["metamodel"]["kernel"], "additive")
                self.assertTrue(cfg["metamodel"]["isotropic"])
                self.assertEqual(cfg["metamodel"]["kernel_device"], "cpu")
                self.assertEqual(cfg["metamodel"]["optimize_every"], 10)
                self.assertTrue(cfg["evaluation"]["stop"]["budget_only"])
                small = copy.deepcopy(cfg)
                small["initial_design"].update(size=6, restarts=1, iterations=2, input_file=None)
                if "pool_size" in small["sampling"]:
                    small["sampling"]["pool_size"] = 32
                if "level_size" in small["sampling"]:
                    small["sampling"].update(level_size=64, is_size=32, p0=0.1)
                if "evaluation" in small:
                    small["evaluation"]["integration_size"] = 32
                    if "population_increment" in small["evaluation"]:
                        small["evaluation"].update(population_increment=32, max_population_size=64)
                buf = io.StringIO()
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_cfg = Path(tmp) / f"{method}.json"
                    tmp_cfg.write_text(json.dumps(small), encoding="utf-8")
                    with contextlib.redirect_stdout(buf), patch("g.Problem.g") as oracle:
                        run_main(["--config", str(tmp_cfg), "--mode", "paired", "--check-config"])
                        oracle.assert_not_called()
                parsed = json.loads(buf.getvalue())
                self.assertTrue(parsed["valid"])


if __name__ == "__main__":
    unittest.main()
