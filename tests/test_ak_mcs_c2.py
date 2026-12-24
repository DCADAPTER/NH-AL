import contextlib
import copy
import importlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np

from adaptive import C2Acquisition, C2MinMaxAcquisition
from g import Problem
from metamodels import CompatibilityError
from metamodels.ordinary_kriging import OrdinaryKriging
from pipeline import ROOT, execute, prepare, prepare_runs, read_config

AKMCSC2Stop = importlib.import_module("stop.AK-MCS-C2").Stop


class AKMCSC2Tests(unittest.TestCase):
    def setUp(self):
        self.problem = Problem({"type": "rastrigin", "dimension": 2})
        rng = random.Random(20261015)
        self.X = np.asarray(self.problem.sample(rng, 12), dtype=float)
        self.Y = np.asarray([self.problem.g(x.tolist()) for x in self.X], dtype=float)
        self.model = OrdinaryKriging({
            "theta": [1.0, 1.0],
            "theta_bounds": [1e-3, 1e3],
            "nugget": 1e-10,
            "optimize": True,
            "optimizer_restarts": 1,
            "conformal_alpha": 0.1,
            "conformal_variant": "J+GP",
            "conformal_varepsilon": 1e-12,
        })
        self.model.fit(self.X, self.Y)

    def test_closed_form_loo_matches_direct_submatrix_inversion(self):
        # Verify Eqs. (12)-(14) against brute-force leave-one-out GP inversion
        # with fixed covariance parameters and constant GLS trend m0.
        n = len(self.X)
        m0 = self.model.y_center + self.model.y_scale * self.model.beta
        s0_sq = (self.model.y_scale ** 2) * self.model.sigma2
        z_train = self.model.z
        theta = self.model.theta

        diff = z_train[:, None, :] - z_train[None, :, :]
        R_full = np.exp(-np.sum(theta * (diff ** 2), axis=-1))
        R_full.flat[:: n + 1] += self.model.nugget
        K_full = s0_sq * R_full
        K_inv = np.linalg.inv(K_full)
        alpha_paper = K_inv @ (self.Y - m0)

        # Eq. (12) at training locations
        np.testing.assert_allclose(
            self.model.loo_mean_shift,
            alpha_paper / np.diag(K_inv),
            rtol=1e-6,
            atol=1e-8,
        )
        np.testing.assert_allclose(
            self.model.loo_var_scale,
            1.0 / np.diag(K_inv),
            rtol=1e-6,
            atol=1e-8,
        )

        # Brute-force leave-one-out at test points for Eq. (13)
        x_test = np.asarray([[0.35, -0.75], [-1.1, 0.8], [0.0, 0.2]], dtype=float)
        z_test = (x_test - self.model.x_center) / self.model.x_scale
        mu, raw, _, solved, _ = self.model._moments(z_test)
        closed_loo_means = mu[:, None] - solved * self.model.loo_mean_shift[None, :]

        for i in range(n):
            keep = [j for j in range(n) if j != i]
            R_sub = R_full[np.ix_(keep, keep)]
            y_sub = self.Y[keep]
            d_test = z_test[:, None, :] - z_train[keep][None, :, :]
            r_test_sub = np.exp(-np.sum(theta * (d_test ** 2), axis=-1))
            mu_loo_i = m0 + r_test_sub @ np.linalg.solve(R_sub, y_sub - m0)
            np.testing.assert_allclose(
                closed_loo_means[:, i],
                mu_loo_i,
                rtol=1e-5,
                atol=1e-7,
            )

    def test_conformal_intervals_variants_and_ordering(self):
        rng = random.Random(99)
        pts = np.asarray(self.problem.sample(rng, 25), dtype=float)

        lo_j, hi_j = self.model.conformal_intervals(pts, variant="J+GP")
        lo_mm, hi_mm = self.model.conformal_intervals(pts, variant="J-minmax-GP")

        self.assertTrue(np.all(lo_j <= hi_j))
        self.assertTrue(np.all(lo_mm <= hi_mm))
        # J-minmax-GP is at least as conservative as J+GP (Eqs. 16 vs 17)
        self.assertTrue(np.all(lo_mm <= lo_j + 1e-10))
        self.assertTrue(np.all(hi_mm >= hi_j - 1e-10))

        for idx in (0, 7, 19):
            s_lo, s_hi = self.model.conformal_interval(pts[idx], variant="J+GP")
            self.assertAlmostEqual(s_lo, float(lo_j[idx]), places=10)
            self.assertAlmostEqual(s_hi, float(hi_j[idx]), places=10)

            m_lo, m_hi = self.model.conformal_interval(pts[idx], variant="J-minmax-GP")
            self.assertAlmostEqual(m_lo, float(lo_mm[idx]), places=10)
            self.assertAlmostEqual(m_hi, float(hi_mm[idx]), places=10)

    def test_c2_acquisition_scores_and_gradients(self):
        for acq_cls in (C2Acquisition, C2MinMaxAcquisition):
            acq = acq_cls(self.model)
            pts = np.asarray([
                [0.2, -0.3],
                [1.4, 1.1],
                [-2.8, 2.9],
                [0.0, 0.0],
            ], dtype=float)
            batch_scores = acq.score_many(pts)
            single_scores = np.asarray([acq.score(p) for p in pts], dtype=float)
            np.testing.assert_allclose(batch_scores, single_scores, rtol=1e-9, atol=1e-9)
            self.assertTrue(np.all(batch_scores >= 0.0))

            lo, hi = acq.conformal_bounds(pts)
            for idx in range(len(pts)):
                if lo[idx] <= 0.0 <= hi[idx]:
                    self.assertAlmostEqual(
                        batch_scores[idx],
                        0.5 * (hi[idx] - lo[idx]),
                        places=9,
                    )
                else:
                    self.assertEqual(batch_scores[idx], 0.0)

            # Verify piecewise analytical energy_gradient against central finite differences
            eps = 1e-6
            for x in ([0.37, -0.62], [1.85, -1.42], [-2.55, 2.65]):
                grad = np.asarray(acq.energy_gradient(x), dtype=float)
                num_grad = np.zeros_like(grad)
                for j in range(len(x)):
                    xp = list(x)
                    xm = list(x)
                    xp[j] += eps
                    xm[j] -= eps
                    num_grad[j] = (acq.energy(xp) - acq.energy(xm)) / (2.0 * eps)
                np.testing.assert_allclose(grad, num_grad, rtol=1e-4, atol=1e-5)

    def test_ak_mcs_c2_stop_bounds_and_convergence(self):
        rng = random.Random(1234)
        pop = self.problem.sample(rng, 200)
        acq = C2Acquisition(self.model)

        stop_tight = AKMCSC2Stop({
            "population_mode": "holdout",
            "epsilon_stop": 1e-6,
            "max_mc_cov": 0.05,
        })
        res_tight = stop_tight.evaluate(self.model, acq, pop, {"mc_cov": 0.03})
        self.assertGreaterEqual(res_tight["pf_lower_bound"], 0.0)
        self.assertLessEqual(res_tight["pf_lower_bound"], res_tight["pf_upper_bound"])
        self.assertLessEqual(res_tight["pf_upper_bound"], 1.0)
        self.assertAlmostEqual(
            res_tight["pf_certified_gap"],
            res_tight["pf_upper_bound"] - res_tight["pf_lower_bound"],
            places=12,
        )

        # Loose epsilon_stop triggers learning convergence
        stop_loose = AKMCSC2Stop({
            "population_mode": "holdout",
            "epsilon_stop": 1.0,
            "max_mc_cov": 0.05,
        })
        res_conv = stop_loose.evaluate(self.model, acq, pop, {"mc_cov": 0.03})
        self.assertTrue(res_conv["learning_converged"])
        self.assertTrue(res_conv["mc_precision_met"])
        self.assertTrue(res_conv["stop"])
        self.assertFalse(res_conv["expand_population"])
        self.assertEqual(res_conv["stop_reason"], "converged_holdout_c2")

        res_expand = stop_loose.evaluate(self.model, acq, pop, {"mc_cov": 0.12})
        self.assertTrue(res_expand["learning_converged"])
        self.assertFalse(res_expand["mc_precision_met"])
        self.assertFalse(res_expand["stop"])
        self.assertTrue(res_expand["expand_population"])
        self.assertEqual(res_expand["stop_reason"], "continue")

    def test_ak_mcs_c2_config_preflight_and_paired_run(self):
        cfg_path = ROOT / "configs/rastrigin_2d/AK-MCS-C2.yaml"
        self.assertTrue(cfg_path.is_file())
        cfg = read_config(cfg_path)
        self.assertEqual(cfg["problem"]["type"], "rastrigin")
        self.assertEqual(cfg["problem"]["dimension"], 2)
        self.assertEqual(cfg["initial_design"]["size"], 10)
        self.assertEqual(cfg["initial_design"]["method"], "optimal_lhd")
        self.assertEqual(cfg["sampling"]["pool_size"], 60000)
        self.assertEqual(cfg["evaluation"]["integration_size"], 60000)
        self.assertEqual(cfg["repetitions"], 100)
        pair = prepare_runs(cfg, "paired")
        self.assertIn("reference", pair)
        self.assertIn("nh", pair)

        # Incompatible metamodel without epistemic_variance must raise CompatibilityError
        cfg_bad = copy.deepcopy(cfg)
        cfg_bad["metamodel"] = {"factory": "metamodels.svm:SVMClassifier"}
        with self.assertRaises(CompatibilityError):
            prepare(cfg_bad, "reference")

        test_cfg = copy.deepcopy(cfg)
        test_cfg["initial_design"]["restarts"] = 2
        test_cfg["initial_design"]["iterations"] = 50
        test_cfg["sampling"]["pool_size"] = 250
        test_cfg["evaluation"]["integration_size"] = 250
        test_cfg["evaluation"]["max_true_calls"] = 12
        test_cfg["evaluation"]["population_increment"] = 100
        test_cfg["evaluation"]["max_population_size"] = 500
        test_cfg["nh"]["steps"] = 3
        test_cfg["nh"]["max_paths"] = 2

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out_dir = Path(tmp) / "ak_mcs_c2_run"
            summaries = execute(test_cfg, "paired", out_dir)
            self.assertIn("reference", summaries)
            self.assertIn("nh", summaries)
            for mode in ("reference", "nh"):
                ev_path = out_dir / mode / "evaluation.jsonl"
                self.assertTrue(ev_path.is_file())
                rows = [json.loads(line) for line in ev_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                self.assertGreaterEqual(len(rows), 1)
                self.assertIn("pf_lower_bound", rows[-1])
                self.assertIn("pf_upper_bound", rows[-1])
                self.assertIn("pf_certified_gap", rows[-1])


if __name__ == "__main__":
    unittest.main()
