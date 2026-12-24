import unittest
from pathlib import Path
import numpy as np

from metamodels.bayesian_svr import BayesianSVR
from metamodels.ordinary_kriging import OrdinaryKriging
from pipeline import read_config


class AdditiveKernelTests(unittest.TestCase):
    def _data(self, n=18, d=4):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(n, d))
        Y = 12.0 - np.sum(X**2 - 2.0 * np.cos(2 * np.pi * X), axis=1)
        return X, Y

    def test_invalid_kernel_rejected(self):
        with self.assertRaises(ValueError):
            BayesianSVR({'kernel': 'matern'})
        with self.assertRaises(ValueError):
            OrdinaryKriging({'kernel': 'matern'})

    def test_bayesian_svr_additive_gradients_and_isotropic(self):
        X, Y = self._data(18, 4)
        model = BayesianSVR({
            'loss': 'epsilon_squared', 'kernel': 'additive', 'isotropic': True,
            'theta': 3.0, 'theta_bounds': [0.5, 50.0],
            'lambda': 50.0, 'lambda_bounds': [1.0, 1e5],
            'epsilon': 0.01, 'epsilon_bounds': [1e-5, 0.5],
            'optimize': True, 'optimizer_maxfev': 100,
        })
        model.fit(X, Y)
        self.assertEqual(model.training_log['kernel'], 'additive')
        self.assertTrue(model.training_log['isotropic'])
        # All isotropic theta coordinates must be identical
        self.assertTrue(np.allclose(model.theta, model.theta[0]))

        # Central finite-difference gradient verification (needed for NH mode)
        x0 = np.array([0.31, -0.42, 0.17, -0.25])
        pred = model.predict(x0, gradient=True)
        dm = np.asarray(pred.require('mean_gradient'))
        dv = np.asarray(pred.require('epistemic_variance_gradient'))
        eps = 1e-6
        fd_m = np.zeros_like(x0)
        fd_v = np.zeros_like(x0)
        for j in range(len(x0)):
            step = np.zeros_like(x0)
            step[j] = eps
            p_plus = model.predict(x0 + step)
            p_minus = model.predict(x0 - step)
            fd_m[j] = (p_plus.mean - p_minus.mean) / (2 * eps)
            fd_v[j] = (p_plus.epistemic_variance - p_minus.epistemic_variance) / (2 * eps)
        self.assertTrue(np.allclose(dm, fd_m, rtol=1e-4, atol=1e-5))
        self.assertTrue(np.allclose(dv, fd_v, rtol=1e-4, atol=1e-5))

        # Replay parameters reproduce exact predictions with optimize=False
        replay_cfg = dict(model.cfg, **model.training_log['replay_parameters'])
        replayed = BayesianSVR(replay_cfg)
        replayed.fit(X, Y)
        p1 = model.predict(x0)
        p2 = replayed.predict(x0)
        self.assertAlmostEqual(p1.mean, p2.mean, places=10)
        self.assertAlmostEqual(p1.epistemic_variance, p2.epistemic_variance, places=10)

    def test_ordinary_kriging_additive_gradients_and_conformal(self):
        X, Y = self._data(18, 4)
        model = OrdinaryKriging({
            'kernel': 'additive', 'isotropic': True,
            'theta': 5.0, 'theta_bounds': [0.5, 50.0], 'nugget': 1e-6,
            'optimize': True, 'optimizer_restarts': 1,
        })
        model.fit(X, Y)
        self.assertEqual(model.training_log['kernel'], 'additive')
        self.assertTrue(model.training_log['isotropic'])
        self.assertTrue(np.allclose(model.theta, model.theta[0]))

        x0 = np.array([0.23, -0.51, 0.37, -0.14])
        pred = model.predict(x0, gradient=True)
        dm = np.asarray(pred.require('mean_gradient'))
        dv = np.asarray(pred.require('epistemic_variance_gradient'))
        eps = 1e-6
        fd_m = np.zeros_like(x0)
        fd_v = np.zeros_like(x0)
        for j in range(len(x0)):
            step = np.zeros_like(x0)
            step[j] = eps
            p_plus = model.predict(x0 + step)
            p_minus = model.predict(x0 - step)
            fd_m[j] = (p_plus.mean - p_minus.mean) / (2 * eps)
            fd_v[j] = (p_plus.epistemic_variance - p_minus.epistemic_variance) / (2 * eps)
        self.assertTrue(np.allclose(dm, fd_m, rtol=1e-4, atol=1e-5))
        self.assertTrue(np.allclose(dv, fd_v, rtol=1e-4, atol=1e-5))

        # Conformal interval gradient check (for AK-MCS-C2 NH mode)
        lo, hi, dlo, dhi = model.conformal_interval(x0, gradient=True)
        fd_lo = np.zeros_like(x0)
        fd_hi = np.zeros_like(x0)
        for j in range(len(x0)):
            step = np.zeros_like(x0)
            step[j] = eps
            lo_p, hi_p = model.conformal_interval(x0 + step)
            lo_m, hi_m = model.conformal_interval(x0 - step)
            fd_lo[j] = (lo_p - lo_m) / (2 * eps)
            fd_hi[j] = (hi_p - hi_m) / (2 * eps)
        self.assertTrue(np.allclose(dlo, fd_lo, rtol=1e-3, atol=1e-4))
        self.assertTrue(np.allclose(dhi, fd_hi, rtol=1e-3, atol=1e-4))

    def test_all_100d_rastrigin_configs_use_additive_isotropic(self):
        root = Path(__file__).resolve().parent.parent
        configs_100d = sorted((root / 'configs' / 'rastrigin_100d').glob('*Rastrigin_100*.yaml'))
        self.assertEqual(len(configs_100d), 10)
        for path in configs_100d:
            cfg = read_config(path)
            m = cfg['metamodel']
            self.assertEqual(m.get('kernel'), 'additive', path.name)
            self.assertTrue(m.get('isotropic'), path.name)
            self.assertEqual(m.get('optimize_every'), 10, path.name)
            self.assertGreaterEqual(m.get('theta'), 10.0, path.name)


if __name__ == '__main__':
    unittest.main()
